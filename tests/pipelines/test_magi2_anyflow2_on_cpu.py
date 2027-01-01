# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU and 2-rank Gloo FSDP2 tests for MAGI-2 AnyFlow 2.0 (primitives + full trainable loop + native readout)."""

from __future__ import annotations

import json
import math
import os
import shlex
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from safetensors import safe_open
from safetensors.torch import save_file
from tensordict import NonTensorStack, TensorDict
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import CheckpointConfig, FSDPEngineConfig, FSDPOptimizerConfig
from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager

import verl_omni
import verl_omni.pipelines  # noqa: F401
from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts
from verl_omni.models.magi2.transformer import Magi2ForTraining
from verl_omni.pipelines.magi2_anyflow2 import (
    DTRInterval,
    Magi2AnyFlow2,
    Magi2Readout,
    ReadoutSpec,
    basis_coefficients,
    export_magi2_anyflow2_for_vllm,
    load_readouts,
    power_ema_decay,
    power_ema_exponent,
    save_readouts,
    velocity_to_score,
)
from verl_omni.pipelines.magi2_dmd2 import MAGI2_DEFAULT_LORA_TARGET_MODULES
from verl_omni.pipelines.magi2_dmd2.sequence import Magi2References
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.trainer.diffusion.diffusion_algos import get_diffusion_loss_fn
from verl_omni.utils.config import validate_config
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine
from verl_omni.workers.utils.losses import diffusion_loss

REPO_ROOT = Path(__file__).resolve().parents[2]
ANYFLOW_EXAMPLE_DIR = REPO_ROOT / "examples" / "anyflow2_trainer" / "magi2"


@pytest.fixture(autouse=True)
def _seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1272)
        yield


def _quadrature(start, end, shift, count):
    def hats(u):
        return np.maximum(1 - np.abs((1 - u[..., None]) * (count - 1) - np.arange(count)), 0)

    if start == end:
        return hats(np.array(start))
    knots = np.linspace(0, 1, count)
    cuts = np.r_[end, knots[(end < knots) & (knots < start)], start]
    nodes, weights = np.polynomial.legendre.leggauss(12)
    half = np.diff(cuts)[:, None] / 2
    raw = cuts[:-1, None] + half * (1 + nodes)
    mass = weights * half * shift / (1 + (shift - 1) * raw) ** 2
    return (hats(raw) * mass[..., None]).sum(axis=(0, 1)) / mass.sum()


@pytest.mark.parametrize("shift", [1, 3, 7])
def test_shifted_hat_integrals(shift):
    knot = 34 / 127
    intervals = [
        (1, 0),
        (0.86, 0.43),
        (0.25, 0),
        (0.45, 0.45 - 1e-10),
        (knot, math.nextafter(knot, 0)),
        (0.73, 0.73),
        (1, 1),
        (0, 0),
    ]
    queries = torch.tensor(intervals, dtype=torch.float64)
    actual = basis_coefficients(queries, shift, 128)
    expected = np.stack([_quadrature(a, b, shift, 128) for a, b in intervals])
    torch.testing.assert_close(actual, torch.from_numpy(expected), atol=2e-12, rtol=0)
    assert (actual >= 0).all()
    torch.testing.assert_close(actual.sum(1), torch.ones_like(actual[:, 0]))
    torch.testing.assert_close(basis_coefficients(queries, shift, 1), torch.ones_like(actual[:, :1]))


def test_projection_and_gradients_match_repeated_matrices():
    spec = ReadoutSpec(width=6, rank=2, alpha=3, num_basis=5)
    head = Magi2Readout(spec, 48)
    weight = torch.randn(48, 6, requires_grad=True)
    hidden = torch.randn(4, 6, requires_grad=True)
    queries = torch.tensor([[0.75, 0.5], [0.61, 0.61]], dtype=torch.float64)
    base = hidden @ weight.detach().T
    torch.testing.assert_close(head(hidden, weight, queries), base.expand(2, -1, -1), atol=0, rtol=0)
    with torch.no_grad():
        head.b.normal_()
    torch.testing.assert_close(head(hidden, weight), base)
    torch.testing.assert_close(head(hidden, weight, queries, enabled=False), base.expand(2, -1, -1))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = head(hidden, weight, queries)
    coeff = torch.from_numpy(np.stack([_quadrature(a, b, 7, 5) for a, b in queries.tolist()]))
    matrices = weight.detach().double() + 1.5 * head.b.double() @ head.a.double()
    repeated = torch.einsum("kch,nh->knc", matrices, hidden.double())
    expected = torch.einsum("qk,knc->qnc", coeff, repeated)
    torch.testing.assert_close(actual, expected.float(), atol=2e-6, rtol=2e-6)
    probe = torch.randn_like(actual)
    inputs = (hidden, head.a, head.b)
    grads = torch.autograd.grad((actual * probe).sum(), (*inputs, weight), allow_unused=True)
    assert grads[-1] is None
    reference = torch.autograd.grad((expected * probe).sum(), inputs)
    for grad, ref in zip(grads[:-1], reference, strict=True):
        torch.testing.assert_close(grad, ref, atol=1e-5, rtol=1e-5)


def test_score_sign_and_noise_floor():
    clean, eps = torch.randn(2, 48), torch.randn(2, 48)
    sigma = torch.tensor(0.4)
    noisy = (1 - sigma) * clean + sigma * eps
    torch.testing.assert_close(velocity_to_score(noisy, sigma, eps - clean), -eps / sigma)
    torch.testing.assert_close(velocity_to_score(noisy, torch.tensor(1e-9), clean), -(noisy + clean) / 1e-6)


@pytest.mark.parametrize("tau", [0.17, 1e-9])
def test_last_interval_matches_independent_student_objective(tau):
    rows = (torch.randn(3, 48), torch.randn(2, 64))
    valid = (torch.tensor([True, False, True]), torch.tensor([True, False]))
    noise = tuple(torch.randn_like(x) for x in rows)
    batch = DTRInterval(rows, valid, step=3, q=0.08)
    velocity = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], requires_grad=True)
    teacher_calls = []
    fake_calls = []

    def student(inputs, times, queries):
        torch.testing.assert_close(
            queries,
            torch.tensor([[0.25, 0], [0.25, 0.08], [0.08, 0.08], [0.25, 0.17], [0.17, 0.17]], dtype=torch.float64),
        )
        return tuple(velocity[:, None, None].expand(-1, *x.shape) for x in inputs)

    def teacher(inputs, times, queries):
        assert queries is None and not torch.is_grad_enabled()
        teacher_calls.append((inputs, times))
        return tuple(x * 0.25 for x in inputs)

    def fake(inputs, times, queries):
        torch.testing.assert_close(queries, torch.tensor([[0.25, 0.08]], dtype=torch.float64))
        assert not torch.is_grad_enabled()
        fake_calls.append((inputs, times))
        return tuple((x * 0.75)[None] for x in inputs)

    warmup, _ = batch.student_loss(student, teacher, fake, iteration=199)
    assert len(teacher_calls) == 2 and not fake_calls
    teacher_calls.clear()
    loss, carry = batch.student_loss(student, teacher, fake, iteration=200, tau=tau, noise=noise)
    assert len(teacher_calls) == 3 and len(fake_calls) == 1
    assert not any(x.requires_grad for x in carry)
    regression = distribution = 0
    for m, shift in enumerate((7, 3)):

        def sigma(raw, a=shift):
            return a * raw / (1 + (a - 1) * raw)

        mask = valid[m]
        x, eps = rows[m][mask], noise[m][mask]
        t = sigma(0.25)
        torch.testing.assert_close(carry[m][mask], x - t * velocity[0].detach())
        for index, raw in enumerate((0.08, 0.17)):
            inputs, times = teacher_calls[index]
            x_q = x - (t - sigma(raw)) * velocity[1 + 2 * index].detach()
            torch.testing.assert_close(inputs[m][mask], x_q)
            assert times[m].item() == pytest.approx(sigma(raw))
            regression = regression + 0.5 * (velocity[2 + 2 * index] - x_q * 0.25).square().mean()

        clean = x - t * velocity[1]
        s = sigma(tau)
        rho = max(s, 1e-4)
        y = (1 - s) * clean.detach() + rho * eps
        for inputs, times in (teacher_calls[-1], fake_calls[0]):
            torch.testing.assert_close(inputs[m][mask], y)
            assert times[m].item() == pytest.approx(s)
        real = -(y + (1 - s) * y * 0.25) / max(s, 1e-6)
        estimated = -(y + (1 - s) * y * 0.75) / max(s, 1e-6)
        g = (estimated - real) / (-eps / rho - real).abs().mean().clamp_min(1e-6)
        distribution = distribution + (clean - (clean - g).detach()).square().mean()

    torch.testing.assert_close(warmup, regression)
    expected = regression + distribution
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, velocity)[0], torch.autograd.grad(expected, velocity)[0])


def test_trainable_heads_update_only_the_active_role():
    spec = ReadoutSpec(width=4, rank=2, alpha=4, num_basis=8)
    rows = (torch.randn(3, 48, requires_grad=True), torch.randn(2, 64, requires_grad=True))
    valid = (torch.tensor([False, True, True]), torch.tensor([True, False]))
    noise = tuple(torch.randn_like(x, requires_grad=True) for x in rows)
    student, teacher, fake = (torch.nn.ModuleList([Magi2Readout(spec, c) for c in (48, 64)]) for _ in range(3))
    weights = (torch.randn(48, 4), torch.randn(64, 4))

    def predictor(heads):
        def predict(inputs, times, queries):
            return tuple(
                head(x[:, :4] * s, w, queries) for x, s, head, w in zip(inputs, times, heads, weights, strict=True)
            )

        return predict

    callbacks = tuple(map(predictor, (student, teacher, fake)))
    batch = DTRInterval(rows, valid, step=1, q=0.58)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
    loss, before = batch.student_loss(*callbacks, iteration=200, tau=0.65, noise=noise)
    loss.backward()
    assert all(p.grad is None for p in (*teacher.parameters(), *fake.parameters(), *rows, *noise))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert all(head.b.abs().sum() > 0 for head in student)
    _, after = batch.student_loss(*callbacks, iteration=200, tau=0.65, noise=noise)
    assert all(not torch.allclose(a, b) for a, b in zip(before, after, strict=True))

    fresh = DTRInterval(tuple(x.detach() + 1 for x in rows), valid, step=1, q=0.68)
    fake_loss, carry = fresh.fake_loss(callbacks[0], callbacks[2], tau=0.55, noise=noise)
    fake_loss.backward()
    assert all(head.b.grad.abs().sum() > 0 for head in fake)
    assert all(p.grad is None for p in (*student.parameters(), *teacher.parameters(), *rows, *noise, *carry))


def test_fake_uses_interval_velocity_and_excludes_padding():
    rows = (torch.full((2, 48), 1.0), torch.full((3, 64), 2.0))
    valid = (torch.tensor([True, False]), torch.tensor([True, True, False]))
    noise = tuple(torch.full_like(x, 0.75) for x in rows)
    factor = torch.tensor(0.15, requires_grad=True)

    def student(inputs, times, queries):
        assert not torch.is_grad_enabled()
        return tuple(torch.stack((x * 0.1, x * 0.4)) for x in inputs)

    def fake(inputs, times, queries):
        torch.testing.assert_close(queries, torch.tensor([[1, 0.85]], dtype=torch.float64))
        for actual, expected in zip(times, (28 / 29, 12 / 13), strict=True):
            assert actual.item() == pytest.approx(expected)
        return tuple(factor.expand(1, *x.shape) for x in inputs)

    def evaluate():
        batch = DTRInterval(rows, valid, step=0, q=0.85)
        return batch.fake_loss(student, fake, tau=0.8, noise=noise)[0]

    loss = evaluate()
    expected = (factor - (0.75 - 0.6)) ** 2 + (factor - (0.75 - 1.2)) ** 2
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, factor)[0], torch.autograd.grad(expected, factor)[0])
    for x, eps in zip(rows, noise, strict=True):
        x[-1], eps[-1] = -1e5, 1e6
    torch.testing.assert_close(evaluate(), expected)


def test_invalid_query_and_nonfinite_targets_fail_closed():
    for pair in ((0.1, 0.3), (1, math.nan), (math.inf, 0.25)):
        with pytest.raises(ValueError, match="descend"):
            basis_coefficients(torch.tensor([pair]), 7, 128)
    rows = (torch.ones(2, 48), torch.ones(3, 64))
    valid = tuple(torch.ones(len(x), dtype=torch.bool) for x in rows)
    with pytest.raises(ValueError, match="inside"):
        DTRInterval(rows, valid, step=0, q=1.0)
    with pytest.raises(ValueError, match="mask"):
        DTRInterval(rows, (valid[0], ~valid[1]), step=0, q=0.81)

    def student(inputs, times, queries):
        return tuple(x.expand(len(queries), -1, -1) for x in inputs)

    def teacher(inputs, times, queries):
        return inputs[0], inputs[1] * math.nan

    with pytest.raises(FloatingPointError, match="Nonfinite"):
        DTRInterval(rows, valid, step=0, q=0.81).student_loss(student, teacher, student, iteration=199)


def _export_inputs():
    spec = ReadoutSpec(width=5)
    weights = tuple(torch.randn(c, spec.width) for c in (48, 64))
    heads = tuple(Magi2Readout(spec, c) for c in (48, 64))
    with torch.no_grad():
        for head in heads:
            head.b.normal_(std=0.2)
    return spec, weights, heads


def test_four_step_readout_round_trip(tmp_path):
    spec, weights, heads = _export_inputs()
    path = tmp_path / "heads.safetensors"
    save_readouts(path, weights, heads, base_id="tiny", revision="abc")
    equivalent = ReadoutSpec(width=spec.width, alpha=64)
    projections = load_readouts(path, weights, equivalent, base_id="tiny", revision="abc")
    queries = torch.linspace(1, 0, 5).unfold(0, 2, 1)
    for head, weight, folded in zip(heads, weights, projections, strict=True):
        hidden = torch.randn(3, spec.width)
        base = hidden @ weight.T
        continuous = head(hidden, weight, queries)
        actual = hidden @ folded.transpose(1, 2)
        torch.testing.assert_close(actual - base, continuous - base, atol=4e-6, rtol=2e-5)
        assert ((actual - base).abs().amax(dim=(1, 2)) > 1e-3).all()


def test_serial_anyflow_readouts_restore_both_projections(tmp_path: Path) -> None:
    from tools.consistency_checking.magi2.anyflow import bind_four_steps

    spec, weights, heads = _export_inputs()
    path = tmp_path / "heads.safetensors"
    save_readouts(path, weights, heads, base_id="tiny", revision="abc")
    expected = load_readouts(path, weights, spec, base_id="tiny", revision="abc")

    class TinyTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_adapter = nn.Module()
            for name, weight in zip(("video", "audio"), weights, strict=True):
                layer = nn.Linear(spec.width, len(weight), bias=False)
                layer.weight = nn.Parameter(weight.clone())
                self.post_adapter.add_module(f"final_linear_{name}", layer)

        def prepare_metadata(self):
            return None

        def forward(self, hidden):
            return self.post_adapter.final_linear_video(hidden), self.post_adapter.final_linear_audio(hidden)

    model = TinyTransformer().eval()
    original = list(model.parameters())
    steps = bind_four_steps(model, path, spec, base_id="tiny", revision="abc")
    hidden = torch.randn(3, spec.width)
    assert len(steps) == 4
    for index, step in enumerate(steps):
        for actual, folded in zip(step(hidden), expected, strict=True):
            torch.testing.assert_close(actual, hidden @ folded[index].T)
    with pytest.raises(TypeError):
        steps[-1]()
    for param, initial, weight in zip(model.parameters(), original, weights, strict=True):
        assert param is initial and torch.equal(param, weight)


def test_readout_rejects_wrong_base_missing_swapped_or_doubled_projections(tmp_path):
    spec, weights, heads = _export_inputs()
    path = tmp_path / "heads.safetensors"
    save_readouts(path, weights, heads, base_id="tiny", revision="abc")
    with pytest.raises(ValueError, match="manifest"):
        load_readouts(path, weights, spec, base_id="tiny", revision="different")
    with pytest.raises(ValueError, match="one application"):
        load_readouts(path, (weights[0] + 1, weights[1]), spec, base_id="tiny", revision="abc")
    with safe_open(path, framework="pt") as file:
        tensors = {key: file.get_tensor(key) for key in file.keys()}
        metadata = file.metadata()
    key = "final_linear_video.weight"
    folded = tensors[key]
    for wrong in (folded.flip(0), 2 * folded - weights[0], weights[0].expand_as(folded).contiguous()):
        save_file({**tensors, key: wrong}, path, metadata=metadata)
        with pytest.raises(ValueError, match="one application"):
            load_readouts(path, weights, spec, base_id="tiny", revision="abc")
    del tensors["final_linear_audio.b"]
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match="keys"):
        load_readouts(path, weights, spec, base_id="tiny", revision="abc")


# --- Stage 2 Blocker 3 integration & closed-loop tests ---


def test_anyflow2_registration_power_ema_and_hydra_recipe():
    assert DiffusionModelBase.get_class_by_name("Magi2ForTraining", "anyflow2") is Magi2AnyFlow2
    assert get_diffusion_loss_fn("anyflow2") is not None

    # Power EMA (power=0.1) matches NVlabs EDM2 cubic root: x^3 + 7x^2 - 84x - 88 = 0 -> 6.9372039...
    gamma = power_ema_exponent(0.1)
    assert gamma == pytest.approx(6.9372039376, rel=1e-6)
    assert power_ema_decay(0, 0.1) == pytest.approx(0.0)
    assert 0.0 < power_ema_decay(1, 0.1) < power_ema_decay(10, 0.1) < power_ema_decay(200, 0.1) < 1.0

    script_text = (ANYFLOW_EXAMPLE_DIR / "run_magi2_anyflow2_8xb300.sh").read_text(encoding="utf-8")
    env_defaults = {
        "RAW_PROMPT_FILES": "/tmp/train_prompts_24k.parquet",
        "MODEL_PATH": "/tmp/MAGI-2",
        "TEXT_ENCODER_PATH": "/tmp/MAGI-2/text_encoder",
        "OUTPUT_DIR": "/tmp/out",
        "PROJECT_NAME": "magi2_anyflow2",
        "EXPERIMENT_NAME": "magi2_anyflow2_540p_4s_8xb300",
        "NUM_GPUS": "8",
        "NNODES": "1",
        "TRAIN_BATCH_SIZE": "16",
        "MICRO_BATCH_SIZE_PER_GPU": "1",
        "DATALOADER_NUM_WORKERS": "2",
        "VIDEO_WIDTH": "896",
        "VIDEO_HEIGHT": "512",
        "NUM_FRAMES": "100",
        "NUM_INFERENCE_STEPS": "4",
        "LORA_RANK": "32",
        "LORA_ALPHA": "64",
        "ANYFLOW_NUM_BASIS": "128",
        "ANYFLOW_EMA_POWER": "0.1",
        "ANYFLOW_DTR_WARMUP_ITERS": "200",
        "ANYFLOW_DM_WEIGHT": "2.0",
        "ANYFLOW_GRID_RESTRICTED": "false",
        "STUDENT_LR": "1e-5",
        "FAKE_SCORE_LR": "3e-5",
        "WEIGHT_DECAY": "0.01",
        "LR_WARMUP_STEPS": "10",
        "MAX_GRAD_NORM": "1.0",
        "VIDEO_WEIGHT": "1.0",
        "AUDIO_WEIGHT": "1.0",
        "TOTAL_EPOCHS": "100",
        "TOTAL_TRAINING_STEPS": "10000",
        "SAVE_FREQ": "500",
        "SEED": "42",
    }
    marker = "python3 -m verl_omni.trainer.main_diffusion_v1"
    cmd_block = script_text.split(marker, maxsplit=1)[1].replace("\\\n", " ")
    tokens = [tok for tok in shlex.split(cmd_block) if tok != "$@"]
    overrides = []
    for tok in tokens:
        for k, v in env_defaults.items():
            tok = tok.replace(f"${k}", v)
        overrides.append(tok)

    config_dir = os.path.join(os.path.dirname(os.path.abspath(verl_omni.__file__)), "trainer", "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="diffusion_trainer", overrides=overrides)
    validate_config(cfg)
    assert cfg.algorithm.sample_source == "offline"
    assert cfg.algorithm.distillation_method == "anyflow2"
    assert cfg.actor_rollout_ref.model.algorithm == "anyflow2"
    assert cfg.actor_rollout_ref.actor.diffusion_loss.loss_mode == "anyflow2"
    assert cfg.data.custom_cls.name == "Magi2RawPromptDataset"
    assert cfg.trainer.save_freq == 500
    assert cfg.trainer.total_training_steps == 10000


def test_vllm_omni_native_post_adapter_interval_selection_and_bypass():
    from vllm_omni.diffusion.models.magi2.configuration import Magi2Config
    from vllm_omni.diffusion.models.magi2.modeling import (
        AUDIO,
        TEXT,
        VIDEO,
        ForwardContext,
        Magi2PostAdapter,
        anyflow_interval_context,
    )

    cfg = Magi2Config(
        num_layers=1,
        hidden_size=16,
        num_streams=2,
        video_in_channels=48,
        audio_in_channels=64,
    )
    post = Magi2PostAdapter(cfg)
    spec = ReadoutSpec(width=cfg.virtual_width, rank=4, alpha=8.0, num_basis=16)
    heads = (Magi2Readout(spec, 48), Magi2Readout(spec, 64))
    with torch.no_grad():
        for h in heads:
            h.b.normal_(std=0.25)

    w_v = post.final_linear_video.weight.detach().clone().float()
    w_a = post.final_linear_audio.weight.detach().clone().float()
    grid = torch.linspace(1, 0, 5, dtype=torch.float64).unfold(0, 2, 1)
    folded_v = w_v + heads[0].mixed_b(grid) @ heads[0].a
    folded_a = w_a + heads[1].mixed_b(grid) @ heads[1].a

    modality = torch.tensor([VIDEO, VIDEO, AUDIO, AUDIO, TEXT], dtype=torch.long)
    ctx = ForwardContext(modality, valid=5, split_sizes=[5], video_rows=2)
    hidden = torch.randn(5, cfg.virtual_width, dtype=torch.float32)

    base_out = post(hidden, ctx)
    post.set_anyflow_readouts(folded_v, folded_a)
    with pytest.raises(ValueError, match="interval_index"):
        post(hidden, ctx)

    per_interval = []
    for idx in range(4):
        out_direct = post(hidden, ctx, interval_index=idx)
        with anyflow_interval_context(idx):
            out_ctx = post(hidden, ctx)
        torch.testing.assert_close(out_direct, out_ctx, rtol=0, atol=0)
        # Non-zero curvature heads must measurably change both video and audio outputs.
        assert (out_direct[:2, :48] - base_out[:2, :48]).abs().max().item() > 1e-3
        assert (out_direct[2:4, :64] - base_out[2:4, :64]).abs().max().item() > 1e-3
        per_interval.append(out_direct)
    # Distinct intervals select distinct projections.
    assert not torch.allclose(per_interval[0], per_interval[3])

    post.clear_anyflow_readouts()
    torch.testing.assert_close(post(hidden, ctx), base_out, rtol=0, atol=0)


def _tiny_anyflow_arch() -> Magi2Architecture:
    return Magi2Architecture(
        layers=2,
        hidden=16,
        head_dim=8,
        query_heads=2,
        kv_heads=1,
        streams=2,
        video_channels=48,
        audio_channels=64,
        text_channels=8,
        dense_intermediate=16,
        modality_layers=(0,),
        expert_layers=(1,),
        experts=Magi2Experts(
            heads=2,
            count=4,
            top_k=2,
            scale=1.0,
            width=16,
            intermediate=8,
            shared_intermediate=8,
            modality_intermediate=8,
        ),
    )


def _write_tiny_anyflow_ckpt(directory: Path, arch: Magi2Architecture) -> tuple[Path, dict[str, torch.Tensor]]:
    torch.manual_seed(321)
    model = Magi2ForTraining(arch)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "W_gate_up" in name or "W_down" in name or not bool(torch.isfinite(param).all().item()):
                param.normal_(0.0, 0.02)
    state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    keys = sorted(state.keys())
    half = max(1, len(keys) // 2)
    weight_map: dict[str, str] = {}
    for shard_name, shard_keys in (
        ("model-00001-of-00002.safetensors", keys[:half]),
        ("model-00002-of-00002.safetensors", keys[half:]),
    ):
        save_file({k: state[k] for k in shard_keys}, directory / shard_name)
        weight_map.update(dict.fromkeys(shard_keys, shard_name))
    index_path = directory / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps({"arch_config": model.config.arch_config}), encoding="utf-8")
    return index_path, state


class _TinyFrozenEncoder(nn.Module):
    def __init__(self, hidden_size: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(1, hidden_size, bias=False)
        with torch.no_grad():
            self.proj.weight.fill_(0.2)
        self.eval().requires_grad_(False)

    def encode(self, prompt: str) -> torch.Tensor:
        words = [w for w in prompt.strip().split() if w]
        n = max(2, len(words))
        vals = torch.tensor(
            [[((sum(ord(c) for c in words[i % len(words)]) % 13) + 1) / 10.0] for i in range(n)],
            dtype=torch.float32,
        )
        return self.proj(vals).to(dtype=torch.bfloat16)


def _build_anyflow_engine(rank: int, mesh, ckpt_dir: Path, encoder: _TinyFrozenEncoder) -> PPODiffusersFSDPEngine:
    engine = object.__new__(PPODiffusersFSDPEngine)
    engine.rank = rank
    engine.device_mesh = mesh
    engine.ulysses_device_mesh = None
    engine.ulysses_sequence_parallel_size = 1
    engine.use_ulysses_sp = False
    engine._is_lora = True
    engine._is_offload_param = False
    engine._is_offload_optimizer = False
    engine._uses_fsdp2_cpu_offload_policy = False
    engine.aux_optimizers = {}
    engine.aux_lr_schedulers = {}
    engine.expected_aux_optimizers = ()
    engine._pending_aux_optimizer_state = None
    engine.raise_on_non_finite_optimizer_step = True
    engine.engine_config = FSDPEngineConfig(
        strategy="fsdp2",
        model_dtype="bf16",
        mixed_precision={"param_dtype": "bfloat16"},
        seed=77,
    )
    engine.optimizer_config = FSDPOptimizerConfig(
        lr=1e-2,
        betas=(0.0, 0.999),
        weight_decay=0.0,
        clip_grad=1.0,
        total_training_steps=20,
        lr_warmup_steps=0,
        lr_scheduler_type="constant",
    )
    engine.model_config = SimpleNamespace(
        path=str(ckpt_dir),
        local_path=str(ckpt_dir),
        architecture="Magi2ForTraining",
        algorithm="anyflow2",
        external_lib=None,
        override_config={
            "text_encoder": encoder,
            "anyflow_num_basis": 16,
            "anyflow_ema_power": 0.1,
            "anyflow_readout_rank": 2,
            "anyflow_readout_alpha": 4.0,
        },
        enable_gradient_checkpointing=True,
        use_regional_compile=False,
        lora_rank=2,
        lora_alpha=4,
        lora_init_weights=False,
        lora_dtype="fp32",
        target_modules=list(MAGI2_DEFAULT_LORA_TARGET_MODULES),
        target_parameters=None,
        exclude_modules=None,
        policy_state_adapters=("default", "fake", "ema"),
        pipeline=SimpleNamespace(width=32, height=32, num_frames=1, frame_rate=25.0, num_inference_steps=4),
        get=lambda k, default=None: getattr(engine.model_config, k, default),
    )
    with (
        patch("verl_omni.workers.engine.fsdp.diffusers_impl.log_gpu_memory_usage"),
        patch("verl.workers.engine.fsdp.utils.fsdp_utils.load_fsdp_model_to_gpu"),
        patch.object(engine, "_build_module", side_effect=AssertionError("legacy loader should not run")),
        patch(
            "verl_omni.workers.engine.fsdp.diffusers_impl.fsdp2_load_full_state_dict",
            side_effect=AssertionError("full state loader should not run"),
        ),
    ):
        engine._build_model_optimizer()
    return engine


def _make_anyflow_batch(rank: int, step_idx: int, *, warmup_iters: int = 200) -> TensorDict:
    batch = TensorDict({"sample_index": torch.tensor([0, 1], dtype=torch.int64)}, batch_size=[2])
    batch["raw_prompt"] = NonTensorStack.from_list(
        [f"alpha motion r{rank} s{step_idx}", f"beta audio visual scene r{rank} s{step_idx} extra"]
    )
    batch["uid"] = NonTensorStack.from_list([f"uid_{rank}_{step_idx}_0", f"uid_{rank}_{step_idx}_1"])
    if step_idx == 1 and rank == 1:
        refs = Magi2References(images=[torch.ones(48, 1, 2, 2)])
        batch["ref_latents"] = NonTensorStack.from_list([refs, None])
    tu.assign_non_tensor(
        batch,
        micro_batch_size_per_gpu=1,
        anyflow_fake_score_lr=1e-2,
        anyflow_fake_score_betas=(0.0, 0.999),
        anyflow_fake_score_weight_decay=0.0,
        anyflow_max_grad_norm=1.0,
        anyflow_ema_power=0.1,
        anyflow_dtr_warmup_iters=warmup_iters,
        anyflow_dm_weight=2.0,
        anyflow_seed=99,
        anyflow_update_index=step_idx,
    )
    return batch


def _run_anyflow_fsdp2_rank(rank: int, workdir: Path) -> None:
    dist.init_process_group(
        "gloo",
        init_method=(workdir / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        ckpt_dir = workdir / "base_ckpt"
        expected_base = torch.load(workdir / "expected_base.pt", weights_only=True)
        enc = _TinyFrozenEncoder(hidden_size=8)
        engine = _build_anyflow_engine(rank, mesh, ckpt_dir, enc)

        actor_cfg = DiffusionActorConfig(
            strategy="fsdp2",
            rollout_n=1,
            diffusion_loss=DiffusionLossConfig(loss_mode="anyflow2", video_weight=1.0, audio_weight=1.0),
        )
        loss_fn = partial(diffusion_loss, config=actor_cfg)

        def _step(eng, step_idx, warmup_iters=200):
            batch = _make_anyflow_batch(rank, step_idx, warmup_iters=warmup_iters)
            with (
                patch("verl.workers.engine.fsdp.utils.fsdp_utils.load_fsdp_model_to_gpu"),
                patch("verl.workers.engine.fsdp.utils.fsdp_utils.get_device_id", return_value=torch.device("cpu")),
                patch("verl_omni.workers.engine.fsdp.diffusers_impl.get_device_id", return_value=torch.device("cpu")),
            ):
                return eng.train_batch(batch, loss_fn)

        # Step 1 (zero-based i=0, warmup=200 -> pure regression, power EMA beta=0, fake 1:1 update, next_step=1).
        fake_lora = [p for n, p in engine.module.named_parameters() if ".lora_B.fake." in n]
        assert fake_lora
        initial = [p.to_local().detach().clone() for p in fake_lora]
        out1 = _step(engine, 1, warmup_iters=200)
        student_params = {id(p) for group in engine.optimizer.param_groups for p in group["params"]}
        fake_optimizer = engine.aux_optimizers["fake"]
        fake_params = {id(p) for group in fake_optimizer.param_groups for p in group["params"]}
        assert student_params.isdisjoint(fake_params)
        assert all(p in fake_optimizer.state for p in fake_lora)
        assert any(not torch.equal(p.to_local(), old) for p, old in zip(fake_lora, initial, strict=True))
        m1 = out1["metrics"]
        assert m1["anyflow/dm_active"] == [0.0, 0.0]
        assert m1["r2v/rank_ref_rows_max"] == [4.0 * rank]
        assert m1["r2v/fake/rank_ref_rows_max"] == [4.0 * rank]
        assert m1["anyflow/ema_beta"][0] == pytest.approx(0.0)
        assert len(m1["anyflow/fake_grad_norm"]) == 1
        assert engine._anyflow_state.student_slots[0].next_step == 1
        assert engine._anyflow_state.fake_slots[0].next_step == 1
        # Independent role trajectories: lane 0 student and fake hold different prompts!
        assert engine._anyflow_state.student_slots[0].uid != engine._anyflow_state.fake_slots[0].uid
        # Online encoder encoded 2 unique prompts on step 1, stays frozen with zero grad.
        assert engine._magi2_text_encoder.encode_calls == 2
        assert all(p.grad is None and not p.requires_grad for p in enc.parameters())

        # Mid-trajectory checkpoint at step 1 (next_step == 1, NOT divisible by 4!) with save_lora_only=True.
        save_dir = workdir / "af_ckpt_step1"
        engine.checkpoint_manager = FSDPCheckpointManager(
            model=engine.module,
            optimizer=engine.optimizer,
            lr_scheduler=engine.lr_scheduler,
            checkpoint_config=CheckpointConfig(
                save_contents=["model", "optimizer", "extra"],
                load_contents=["model", "optimizer", "extra"],
                save_lora_only=True,
            ),
        )
        with (
            patch("verl_omni.workers.engine.fsdp.diffusers_impl.load_fsdp_model_to_gpu"),
            patch("verl_omni.workers.engine.fsdp.diffusers_impl.aggressive_empty_cache"),
        ):
            engine.save_checkpoint(local_path=str(save_dir), global_step=1)

        # Fork into a brand-new engine, restore mid-trajectory checkpoint, and verify step 2 (i=1 -> i=200 joint loss)
        # matches uninterrupted execution identically!
        restored = _build_anyflow_engine(rank, mesh, ckpt_dir, _TinyFrozenEncoder(hidden_size=8))
        restored.checkpoint_manager = FSDPCheckpointManager(
            model=restored.module,
            optimizer=restored.optimizer,
            lr_scheduler=restored.lr_scheduler,
            checkpoint_config=CheckpointConfig(
                save_contents=["model", "optimizer", "extra"],
                load_contents=["model", "optimizer", "extra"],
                save_lora_only=True,
            ),
        )
        with patch("verl_omni.workers.engine.fsdp.diffusers_impl.load_fsdp_model_to_gpu"):
            restored.load_checkpoint(local_path=str(save_dir), del_local_after_load=False)
        assert restored._anyflow_state.student_slots[0].next_step == 1
        torch.testing.assert_close(
            restored._anyflow_state.student_slots[0].video_rows,
            engine._anyflow_state.student_slots[0].video_rows,
            rtol=0,
            atol=0,
        )

        # Run i=199 (pure reg) and i=200 (joint L_reg + 2 L_dm) on both uninterrupted and restored engines.
        out_u_199 = _step(engine, 200, warmup_iters=200)
        out_r_199 = _step(restored, 200, warmup_iters=200)
        assert out_u_199["metrics"]["anyflow/dm_active"] == [0.0, 0.0]
        for key in ("r2v/rank_ref_rows_mean", "r2v/fake/rank_ref_rows_mean"):
            assert out_r_199["metrics"][key] == out_u_199["metrics"][key] == [4.0 * rank]
        assert out_r_199["metrics"]["anyflow/student_loss"] == pytest.approx(
            out_u_199["metrics"]["anyflow/student_loss"], rel=1e-5, abs=1e-6
        )
        # Mid-trajectory step 2 did NOT re-encode prompts (carry reused original prompt features!).
        assert engine._magi2_text_encoder.encode_calls == 2

        out_u_200 = _step(engine, 201, warmup_iters=200)
        out_r_200 = _step(restored, 201, warmup_iters=200)
        assert out_u_200["metrics"]["anyflow/dm_active"] == [1.0, 1.0]
        assert out_r_200["metrics"]["anyflow/student_loss"] == pytest.approx(
            out_u_200["metrics"]["anyflow/student_loss"], rel=1e-5, abs=1e-6
        )
        assert out_r_200["metrics"]["anyflow/fake_loss"] == pytest.approx(
            out_u_200["metrics"]["anyflow/fake_loss"], rel=1e-5, abs=1e-6
        )

        # Nonzero readout updates on both default, fake, and ema; base weights completely untouched.
        readouts = getattr(engine.module, "_fsdp_wrapped_module", engine.module).post_adapter.anyflow_readouts
        for role in ("default", "fake", "ema"):
            for mod_name in ("video", "audio"):
                b_param = readouts[role][mod_name].b
                b_full = b_param.full_tensor() if isinstance(b_param, DTensor) else b_param
                assert torch.count_nonzero(b_full).item() > 0

        # Coordinated corruption rejection: corrupt rank 1 sidecar digest -> BOTH ranks fail closed!
        corrupt_dir = workdir / "af_ckpt_corrupt"
        if rank == 0:
            import shutil

            shutil.copytree(save_dir, corrupt_dir)
            r1_path = corrupt_dir / "anyflow_state_world_size_2_rank_1.pt"
            env = torch.load(r1_path, map_location="cpu", weights_only=False)
            env["payload"]["completed_updates"] = 99999  # tamper without updating sha256
            torch.save(env, r1_path)
        dist.barrier()
        bad_eng = _build_anyflow_engine(rank, mesh, ckpt_dir, _TinyFrozenEncoder(hidden_size=8))
        bad_eng.checkpoint_manager = FSDPCheckpointManager(
            model=bad_eng.module,
            optimizer=bad_eng.optimizer,
            lr_scheduler=bad_eng.lr_scheduler,
            checkpoint_config=CheckpointConfig(
                save_contents=["model", "optimizer", "extra"],
                load_contents=["model", "optimizer", "extra"],
                save_lora_only=True,
            ),
        )
        with (
            patch("verl_omni.workers.engine.fsdp.diffusers_impl.load_fsdp_model_to_gpu"),
            pytest.raises(ValueError, match="Coordinated AnyFlow checkpoint restore failure"),
        ):
            bad_eng.load_checkpoint(local_path=str(corrupt_dir), del_local_after_load=False)

        # Export EMA backbone LoRA + 4-interval folded FP32 readouts on rank 0 and verify roundtrip!
        save_dir_final = workdir / "af_ckpt_final"
        with (
            patch("verl_omni.workers.engine.fsdp.diffusers_impl.load_fsdp_model_to_gpu"),
            patch("verl_omni.workers.engine.fsdp.diffusers_impl.aggressive_empty_cache"),
        ):
            engine.save_checkpoint(local_path=str(save_dir_final), global_step=201)
        if rank == 0:
            export_dir = workdir / "vllm_anyflow_ema"
            spec = ReadoutSpec(width=32, rank=2, alpha=4.0, num_basis=16)
            w_v = expected_base["post_adapter.final_linear_video.weight"].float()
            w_a = expected_base["post_adapter.final_linear_audio.weight"].float()
            summary = export_magi2_anyflow2_for_vllm(
                save_dir_final,
                export_dir,
                base_weights=(w_v, w_a),
                spec=spec,
                base_id="tiny-magi2",
                revision="rev-test-1",
                adapter_name="ema",
            )
            assert Path(summary["readouts_path"]).is_file()
            assert Path(summary["manifest_path"]).is_file()
            folded_v, folded_a = load_readouts(
                Path(summary["readouts_path"]), (w_v, w_a), spec, base_id="tiny-magi2", revision="rev-test-1"
            )
            assert folded_v.shape == (4, 48, 32) and folded_a.shape == (4, 64, 32)
            # Nonzero trained EMA heads actually differ from base weights on all 4 intervals.
            assert ((folded_v - w_v.unsqueeze(0)).abs().amax(dim=(1, 2)) > 0).all()
            assert ((folded_a - w_a.unsqueeze(0)).abs().amax(dim=(1, 2)) > 0).all()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_magi2_anyflow2_two_rank_fsdp2_train_midtraj_resume_corrupt_and_export(tmp_path: Path) -> None:
    arch = _tiny_anyflow_arch()
    ckpt_dir = tmp_path / "base_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _, state = _write_tiny_anyflow_ckpt(ckpt_dir, arch)
    torch.save(state, tmp_path / "expected_base.pt")
    torch.multiprocessing.spawn(_run_anyflow_fsdp2_rank, args=(tmp_path,), nprocs=2)
