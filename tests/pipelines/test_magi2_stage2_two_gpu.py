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
"""2-GPU NCCL + FSDP2 end-to-end smoke for MAGI-2 Stage 2 (DMD2 and AnyFlow 2.0):
train -> save_lora_only -> fresh subprocess restore -> next update parity -> vLLM export -> native readout check.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from tensordict import NonTensorStack, TensorDict
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import CheckpointConfig, FSDPEngineConfig, FSDPOptimizerConfig
from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager

import verl_omni.pipelines  # noqa: F401
from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts
from verl_omni.models.magi2.transformer import Magi2ForTraining
from verl_omni.pipelines.magi2_anyflow2 import (
    ReadoutSpec,
    export_magi2_anyflow2_for_vllm,
    load_readouts,
)
from verl_omni.pipelines.magi2_dmd2 import (
    MAGI2_DEFAULT_LORA_TARGET_MODULES,
    MAGI2_VLLM_LORA_PREFIX,
    export_magi2_fsdp_lora_for_vllm,
)
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine
from verl_omni.workers.utils.losses import diffusion_loss

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires >= 2 CUDA GPUs",
)


def _gpu_tiny_arch() -> Magi2Architecture:
    return Magi2Architecture(
        layers=2,
        hidden=128,
        head_dim=64,
        query_heads=2,
        kv_heads=1,
        streams=2,
        video_channels=48,
        audio_channels=64,
        text_channels=16,
        dense_intermediate=64,
        modality_layers=(0,),
        expert_layers=(1,),
        experts=Magi2Experts(
            heads=2,
            count=4,
            top_k=2,
            scale=1.0,
            width=64,
            intermediate=32,
            shared_intermediate=32,
            modality_intermediate=32,
        ),
    )


def _write_tiny_ckpt(directory: Path, arch: Magi2Architecture) -> tuple[Path, dict[str, torch.Tensor]]:
    torch.manual_seed(2026)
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


class _TinyGpuFrozenEncoder(nn.Module):
    def __init__(self, hidden_size: int = 16, device: torch.device | str = "cuda") -> None:
        super().__init__()
        self.proj = nn.Linear(1, hidden_size, bias=False).to(device)
        with torch.no_grad():
            self.proj.weight.fill_(0.15)
        self.eval().requires_grad_(False)

    def encode(self, prompt: str) -> torch.Tensor:
        dev = self.proj.weight.device
        words = [w for w in prompt.strip().split() if w]
        n = max(2, len(words))
        vals = torch.tensor(
            [[((sum(ord(c) for c in words[i % len(words)]) % 19) + 1) / 10.0] for i in range(n)],
            dtype=torch.float32,
            device=dev,
        )
        return self.proj(vals).to(dtype=torch.bfloat16)


def _build_gpu_engine(
    rank: int,
    ckpt_dir: Path,
    algorithm: str,
    encoder: _TinyGpuFrozenEncoder,
) -> PPODiffusersFSDPEngine:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    mesh = init_device_mesh("cuda", (2,))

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
        seed=55,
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
    override: dict = {"text_encoder": encoder}
    if algorithm == "anyflow2":
        override.update({"anyflow_num_basis": 16, "anyflow_ema_power": 0.1})
    engine.model_config = SimpleNamespace(
        path=str(ckpt_dir),
        local_path=str(ckpt_dir),
        architecture="Magi2ForTraining",
        algorithm=algorithm,
        external_lib=None,
        override_config=override,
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
    with patch("verl_omni.workers.engine.fsdp.diffusers_impl.log_gpu_memory_usage"):
        engine._build_model_optimizer()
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
    return engine


def _make_batch(rank: int, step_idx: int, algorithm: str) -> TensorDict:
    batch = TensorDict({"sample_index": torch.tensor([0, 1], dtype=torch.int64)}, batch_size=[2])
    batch["raw_prompt"] = NonTensorStack.from_list(
        [
            f"gpu {algorithm} red ball rolling down ramp r{rank} s{step_idx}",
            f"gpu {algorithm} crisp clap with dialogue and stereo sound r{rank} s{step_idx} extra",
        ]
    )
    batch["uid"] = NonTensorStack.from_list([f"{algorithm}_{rank}_{step_idx}_0", f"{algorithm}_{rank}_{step_idx}_1"])
    if algorithm == "dmd2":
        tu.assign_non_tensor(
            batch,
            micro_batch_size_per_gpu=1,
            dmd_fake_update_ratio=3,
            dmd_fake_score_lr=3e-3,
            dmd_fake_score_betas=(0.0, 0.999),
            dmd_fake_score_weight_decay=0.0,
            dmd_max_grad_norm=1.0,
            dmd_teacher_guidance_scale=1.0,
            dmd_cfg_norm="none",
            dmd_normalization_epsilon=1e-6,
            dmd_video_timestep_shift=7.0,
            dmd_audio_timestep_shift=3.0,
            dmd_score_timestep_mode="teacher_grid",
            dmd_teacher_num_inference_steps=16,
            dmd_backward_sim_steps=4,
            dmd_backward_sim_step_sampling="fixed_last",
            dmd_ema_decay=0.999,
            dmd_ema_start_step=0,
            dmd_seed=42,
            dmd_update_index=step_idx,
        )
    else:
        tu.assign_non_tensor(
            batch,
            micro_batch_size_per_gpu=1,
            anyflow_fake_score_lr=3e-3,
            anyflow_fake_score_betas=(0.0, 0.999),
            anyflow_fake_score_weight_decay=0.0,
            anyflow_max_grad_norm=1.0,
            anyflow_ema_power=0.1,
            anyflow_dtr_warmup_iters=1,  # step 1 (i=0) reg-only, step 2 (i=1) joint L_reg + 2 L_dm
            anyflow_dm_weight=2.0,
            anyflow_seed=42,
            anyflow_update_index=step_idx,
        )
    return batch


def _worker_entry(rank: int, workdir: Path, algorithm: str, phase: str) -> None:
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=(workdir / f"rendezvous_{algorithm}_{phase}").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    try:
        ckpt_dir = workdir / "base_ckpt"
        save_dir = workdir / f"saved_{algorithm}_step1"
        encoder = _TinyGpuFrozenEncoder(hidden_size=16, device=f"cuda:{rank}")
        engine = _build_gpu_engine(rank, ckpt_dir, algorithm, encoder)
        actor_cfg = DiffusionActorConfig(
            strategy="fsdp2",
            rollout_n=1,
            diffusion_loss=DiffusionLossConfig(loss_mode=algorithm, video_weight=1.0, audio_weight=1.0),
        )
        loss_fn = partial(diffusion_loss, config=actor_cfg)

        if phase == "train_and_save":
            out1 = engine.train_batch(_make_batch(rank, 1, algorithm), loss_fn)
            assert all(p.grad is None and not p.requires_grad for p in encoder.parameters())
            engine.save_checkpoint(local_path=str(save_dir), global_step=1)
            # Also run uninterrupted step 2 and record reference loss + EMA digest.
            out2 = engine.train_batch(_make_batch(rank, 2, algorithm), loss_fn)
            loss_key = "dmd/loss" if algorithm == "dmd2" else "anyflow/student_loss"
            if rank == 0:
                ref = {"step1_metrics": out1["metrics"], "step2_loss": out2["metrics"][loss_key]}
                (workdir / f"ref_{algorithm}.json").write_text(json.dumps(ref), encoding="utf-8")
        elif phase == "fresh_resume_and_export":
            engine.load_checkpoint(local_path=str(save_dir), del_local_after_load=False)
            out2_resumed = engine.train_batch(_make_batch(rank, 2, algorithm), loss_fn)
            loss_key = "dmd/loss" if algorithm == "dmd2" else "anyflow/student_loss"
            save_step2 = workdir / f"saved_{algorithm}_step2"
            engine.save_checkpoint(local_path=str(save_step2), global_step=2)
            if rank == 0:
                ref = json.loads((workdir / f"ref_{algorithm}.json").read_text(encoding="utf-8"))
                # Fresh-process resumed step 2 matches uninterrupted step 2 loss closely on NCCL/BF16!
                torch.testing.assert_close(
                    torch.tensor(out2_resumed["metrics"][loss_key], dtype=torch.float32),
                    torch.tensor(ref["step2_loss"], dtype=torch.float32),
                    rtol=1e-4,
                    atol=1e-4,
                )
                export_dir = workdir / f"export_{algorithm}"
                if algorithm == "dmd2":
                    summary = export_magi2_fsdp_lora_for_vllm(
                        save_step2, export_dir, adapter_name="ema", dtype=torch.float32
                    )
                    assert summary["adapter_tensors"] > 0
                    with safe_open(export_dir / "adapter_model.safetensors", framework="pt", device="cpu") as f:
                        assert all(k.startswith(MAGI2_VLLM_LORA_PREFIX) for k in f.keys())
                else:
                    expected_base = torch.load(workdir / "expected_base.pt", weights_only=True)
                    w_v = expected_base["post_adapter.final_linear_video.weight"].float()
                    w_a = expected_base["post_adapter.final_linear_audio.weight"].float()
                    spec = ReadoutSpec(width=256, rank=2, alpha=4.0, num_basis=16)
                    summary = export_magi2_anyflow2_for_vllm(
                        save_step2,
                        export_dir,
                        base_weights=(w_v, w_a),
                        spec=spec,
                        base_id="tiny-gpu-magi2",
                        revision="rev-gpu-1",
                        adapter_name="ema",
                    )
                    folded_v, folded_a = load_readouts(
                        Path(summary["readouts_path"]), (w_v, w_a), spec, base_id="tiny-gpu-magi2", revision="rev-gpu-1"
                    )
                    # Exercise native vLLM-Omni Magi2PostAdapter on CUDA with the exported 4-interval projections!
                    from vllm_omni.diffusion.models.magi2.configuration import Magi2Config
                    from vllm_omni.diffusion.models.magi2.modeling import (
                        AUDIO,
                        TEXT,
                        VIDEO,
                        ForwardContext,
                        Magi2PostAdapter,
                    )

                    post = Magi2PostAdapter(
                        Magi2Config(
                            num_layers=1, hidden_size=128, num_streams=2, video_in_channels=48, audio_in_channels=64
                        )
                    ).to("cuda:0")
                    with torch.no_grad():
                        post.final_linear_video.weight.copy_(w_v.to("cuda:0"))
                        post.final_linear_audio.weight.copy_(w_a.to("cuda:0"))
                    mod = torch.tensor([VIDEO, VIDEO, AUDIO, AUDIO, TEXT], device="cuda:0")
                    ctx = ForwardContext(mod, valid=5, split_sizes=[5], video_rows=2)
                    hid = torch.randn(5, 256, device="cuda:0", dtype=torch.float32)
                    base_out = post(hid, ctx)
                    post.set_anyflow_readouts(folded_v, folded_a)
                    af_out0 = post(hid, ctx, interval_index=0)
                    af_out3 = post(hid, ctx, interval_index=3)
                    assert (af_out0[:2, :48] - base_out[:2, :48]).abs().max().item() > 0
                    assert not torch.allclose(af_out0, af_out3)
                    post.clear_anyflow_readouts()
                    torch.testing.assert_close(post(hid, ctx), base_out, rtol=0, atol=0)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _spawn_phase(workdir: Path, algorithm: str, phase: str) -> None:
    # Run each phase in a completely fresh Python subprocess so restore truly tests fresh-process state!
    code = (
        f"import pathlib, torch.multiprocessing as mp; "
        f"from tests.pipelines.test_magi2_stage2_two_gpu import _worker_entry; "
        f"mp.spawn(_worker_entry, args=(pathlib.Path({str(workdir)!r}), {algorithm!r}, {phase!r}), nprocs=2)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(
            f"Subprocess {algorithm}/{phase} failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


@pytest.mark.parametrize("algorithm", ["dmd2", "anyflow2"])
def test_magi2_stage2_two_gpu_nccl_fsdp2_save_fresh_resume_and_export(tmp_path: Path, algorithm: str) -> None:
    ckpt_dir = tmp_path / "base_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _, state = _write_tiny_ckpt(ckpt_dir, _gpu_tiny_arch())
    torch.save(state, tmp_path / "expected_base.pt")
    _spawn_phase(tmp_path, algorithm, "train_and_save")
    _spawn_phase(tmp_path, algorithm, "fresh_resume_and_export")
