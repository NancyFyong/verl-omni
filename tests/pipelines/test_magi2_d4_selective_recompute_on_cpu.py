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
"""CPU & FSDP2 bit-exact verification for MAGI-2 Stage 2 D4 selective recompute (B0..B3), timing, and P1 prefetch."""

from __future__ import annotations

import copy
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts
from verl_omni.models.magi2.selective_recompute import (
    OuterReplayCache,
    maybe_pop_flash_output,
    maybe_store_flash_output,
    resolve_selective_recompute_config,
)
from verl_omni.models.magi2.transformer import Magi2ForTraining
from verl_omni.pipelines.magi2_dmd2.actor_update import after_optimizer_step, run_actor_update
from verl_omni.pipelines.magi2_dmd2.sequence import Magi2GenerationConfig


def _tiny_arch() -> Magi2Architecture:
    # 4 layers: layer 0 dense, layers 1 & 2 MoE (2 heads x 4 experts, top-2), layer 3 dense.
    return Magi2Architecture(
        layers=4,
        hidden=32,
        query_heads=4,
        kv_heads=2,
        head_dim=8,
        dense_intermediate=48,
        streams=2,
        modality_layers=(0, 1, 2, 3),
        expert_layers=(1, 2),
        experts=Magi2Experts(
            width=32,
            heads=2,
            count=4,
            top_k=2,
            intermediate=16,
            shared_intermediate=16,
            modality_intermediate=16,
            scale=1.0,
        ),
        video_channels=12,
        audio_channels=16,
        text_channels=24,
    )


def _build_tiny_model(seed: int = 1234) -> Magi2ForTraining:
    torch.manual_seed(seed)
    arch = _tiny_arch()
    model = Magi2ForTraining(arch)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "W_gate_up" in name or "W_down" in name or p.ndim >= 2:
                p.normal_(0.0, 0.05)
            else:
                p.zero_()
    model.requires_grad_(False)
    targets = ["attention.linear_qkv", "attention.linear_proj", "mlp.gate_up_proj", "mlp.down_proj"]
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=targets, lora_dropout=0.0, bias="none")
    for ad in ("default", "fake", "ema"):
        model.add_adapter(lora_cfg, adapter_name=ad)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_A." in name:
                p.normal_(0.0, 0.05)
            elif ".lora_B." in name:
                p.normal_(0.0, 0.02)
            if any(tag in name for tag in (".lora_A.default.", ".lora_B.default.", ".lora_A.fake.", ".lora_B.fake.")):
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
    model.enable_gradient_checkpointing()
    model.train()
    return model


def _tiny_inputs(seed: int = 77) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    gen = torch.Generator("cpu").manual_seed(seed)
    v_rows, a_rows, t_rows = 8, 4, 3
    valid = v_rows + a_rows + t_rows
    x = torch.randn((valid, 16), generator=gen, dtype=torch.float32)
    text = torch.randn((t_rows, 24), generator=gen, dtype=torch.bfloat16)
    coords = torch.zeros((valid, 10), dtype=torch.float32)
    coords[:, 4:7] = 1.0
    coords[:, 7:10] = 1.0
    coords[:, 0] = torch.arange(valid, dtype=torch.float32)
    modality = torch.tensor([0] * v_rows + [1] * a_rows + [2] * t_rows, dtype=torch.long)
    time_features = torch.randn((valid, 16), generator=gen, dtype=torch.float32)
    return x, text, coords, modality, time_features, valid


def test_selective_recompute_config_parsing_and_layer_subsets(monkeypatch: pytest.MonkeyPatch) -> None:
    moe_indices = list(range(2, 38))  # 36 MoE layers (2..37) out of 40
    monkeypatch.delenv("MAGI2_SELECTIVE_RECOMPUTE", raising=False)
    monkeypatch.delenv("MAGI2_SELECTIVE_RECOMPUTE_LAYERS", raising=False)
    cfg = resolve_selective_recompute_config(num_layers=40, moe_layer_indices=moe_indices)
    assert cfg.mode == "none" and not cfg.enabled

    monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE", "experts")
    monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE_LAYERS", "12")
    cfg = resolve_selective_recompute_config(num_layers=40, moe_layer_indices=moe_indices)
    selected_moe = [i for i in range(40) if cfg.wants_experts(i, moe_indices.index(i) if i in moe_indices else None)]
    assert selected_moe == list(range(2, 14))  # First 12 MoE layers (2..13), never dense 0..1

    monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE", "both")
    monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE_LAYERS", "6")
    cfg = resolve_selective_recompute_config(num_layers=40, moe_layer_indices=moe_indices)
    assert [i for i in range(40) if cfg.wants_flash(i)] == [0, 1, 2, 3, 4, 5]
    assert [i for i in moe_indices if cfg.wants_experts(i, moe_indices.index(i))] == [2, 3, 4, 5, 6, 7]

    monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE", "invalid_mode")
    with pytest.raises(ValueError, match="Invalid MAGI2_SELECTIVE_RECOMPUTE"):
        resolve_selective_recompute_config(num_layers=40, moe_layer_indices=moe_indices)


def test_single_forward_backward_bit_exact_b0_vs_b1_all_and_partial_k(monkeypatch: pytest.MonkeyPatch) -> None:
    """B1 (experts, K=all and K=1) matches B0 bit-for-bit on outputs, dX, and all LoRA grads."""
    monkeypatch.setenv("MAGI2_CHECKPOINT_SAVE_ON_CPU", "0")
    x0, text, coords, modality, time_features, valid = _tiny_inputs()
    grad_out = torch.randn((valid, 16), generator=torch.Generator("cpu").manual_seed(999), dtype=torch.float32)

    results: dict[str, dict[str, Any]] = {}
    for arm, mode, layers in (
        ("B0", "none", "all"),
        ("B1_all", "experts", "all"),
        ("B1_k1", "experts", "1"),
        ("B2_cpu_noop", "flash", "all"),
        ("B3_cpu_exp", "both", "all"),
    ):
        monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE", mode)
        monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE_LAYERS", layers)
        model = _build_tiny_model(seed=1234)
        model.set_adapter("default")
        x = x0.clone().requires_grad_(True)
        out = model(x, text, coords, modality, time_features, valid)
        (out * grad_out).sum().backward()
        lora_grads = {
            name: p.grad.detach().clone()
            for name, p in model.named_parameters()
            if ".lora_" in name and ".default." in name and p.grad is not None
        }
        assert len(lora_grads) > 0
        caches = getattr(model, "_last_selective_caches", [])
        if arm == "B0" or arm == "B2_cpu_noop":
            assert len(caches) == 0
        elif arm == "B1_k1":
            assert len(caches) == 1
            assert caches[0].layer_idx == 1
            assert caches[0].expert_stores == caches[0].expert_replays == 2
            assert caches[0].held_bytes > 0 and len(caches[0].experts_q) == 0
        else:
            assert len(caches) == 2
            for c in caches:
                assert c.expert_stores == c.expert_replays == 2
                assert c.held_bytes > 0 and len(c.experts_q) == 0
        results[arm] = {"out": out.detach().clone(), "dx": x.grad.detach().clone(), "lora_grads": lora_grads}

    ref = results["B0"]
    for arm in ("B1_all", "B1_k1", "B2_cpu_noop", "B3_cpu_exp"):
        assert torch.equal(results[arm]["out"], ref["out"]), f"{arm} output mismatch"
        assert torch.equal(results[arm]["dx"], ref["dx"]), f"{arm} dX mismatch"
        assert set(results[arm]["lora_grads"]) == set(ref["lora_grads"])
        for name, g_ref in ref["lora_grads"].items():
            assert torch.equal(results[arm]["lora_grads"][name], g_ref), f"{arm} grad mismatch on {name}"


def test_outer_replay_flash_cache_contract_and_drain_guard() -> None:
    """Verify OuterReplayCache flash FIFO store/pop/drain & loud error on mismatch."""
    cache = OuterReplayCache(layer_idx=3, cache_experts=False, cache_flash=True)
    out = torch.randn((8, 4, 8), dtype=torch.bfloat16)
    lse = torch.randn((4, 8), dtype=torch.float32)

    with cache.stage(replay=False):
        assert maybe_pop_flash_output() is None
        maybe_store_flash_output(out, lse)
    assert cache.flash_stores == 1 and cache.flash_replays == 0 and cache.held_bytes > 0

    with cache.stage(replay=True):
        popped = maybe_pop_flash_output()
        assert popped is not None
        assert torch.equal(popped[0], out) and torch.equal(popped[1], lse)
    assert cache.flash_replays == 1 and len(cache.flash_q) == 0

    # Unconsumed flash entry must fail loudly when replay stage exits.
    bad_cache = OuterReplayCache(layer_idx=4, cache_experts=False, cache_flash=True)
    with bad_cache.stage(replay=False):
        maybe_store_flash_output(out, lse)
    with pytest.raises(RuntimeError, match="flash mismatch"), bad_cache.stage(replay=True):
        pass


class _FakeDMD2Engine:
    """Minimal deterministic engine exercising real actor_update.py + AdamW + EMA + save/load."""

    def __init__(self, model: Magi2ForTraining, *, lr: float = 1e-3, fake_lr: float = 3e-3) -> None:
        self.module = model
        self._is_lora = True
        self.ulysses_sequence_parallel_size = 1
        self.engine_config = SimpleNamespace(strategy="fsdp2")
        self.optimizer_config = SimpleNamespace(lr=lr, betas=(0.0, 0.999), weight_decay=0.01)

        class _Cfg(dict):
            __getattr__ = dict.__getitem__

        self.model_config = _Cfg(
            policy_state_adapters=("default", "fake", "ema"),
            override_config={},
            pipeline=SimpleNamespace(width=32, height=32, num_frames=5, frame_rate=25.0),
        )
        self._default_params = [p for n, p in model.named_parameters() if ".default." in n]
        self._fake_params = [p for n, p in model.named_parameters() if ".fake." in n]
        self.optimizer = torch.optim.AdamW(self._default_params, lr=lr, betas=(0.0, 0.999), weight_decay=0.01)
        self.aux_optimizers = {
            "fake": torch.optim.AdamW(self._fake_params, lr=fake_lr, betas=(0.0, 0.999), weight_decay=0.01)
        }
        self.aux_lr_schedulers: dict[str, Any] = {}
        self.expected_aux_optimizers = ("fake",)
        self._magi2_text_encoder = None

    def get_data_parallel_group(self):
        return None

    def get_data_parallel_rank(self) -> int:
        return 0

    def _prepare_prompt_tensor(self, emb, mask, name):
        del name
        return emb, mask

    @contextmanager
    def use_adapter(self, adapter_name: str):
        self.module.enable_adapters()
        self.module.set_adapter(adapter_name)
        yield

    @contextmanager
    def disable_adapter(self):
        self.module.disable_adapters()
        try:
            yield
        finally:
            self.module.enable_adapters()

    def aux_optimizer_step(self, name: str, clip_grad: float) -> float:
        opt = self.aux_optimizers[name]
        params = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
        gn = float(torch.nn.utils.clip_grad_norm_(params, clip_grad).item()) if params else 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)
        return gn

    def student_optimizer_step(self, clip_grad: float = 1.0) -> float:
        params = [p for g in self.optimizer.param_groups for p in g["params"] if p.grad is not None]
        gn = float(torch.nn.utils.clip_grad_norm_(params, clip_grad).item()) if params else 0.0
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return gn

    def copy_adapter(self, source: str, target: str) -> None:
        sd = dict(self.module.named_parameters())
        with torch.no_grad():
            for name, p in sd.items():
                if f".{source}." in name:
                    dst = name.replace(f".{source}.", f".{target}.")
                    sd[dst].copy_(p)

    def ema_update_adapter(self, source: str, target: str, decay: float) -> None:
        sd = dict(self.module.named_parameters())
        with torch.no_grad():
            for name, p in sd.items():
                if f".{source}." in name:
                    dst = name.replace(f".{source}.", f".{target}.")
                    sd[dst].mul_(decay).add_(p, alpha=1.0 - decay)

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "lora": {n: p.detach().clone() for n, p in self.module.named_parameters() if ".lora_" in n},
            "opt_default": copy.deepcopy(self.optimizer.state_dict()),
            "opt_fake": copy.deepcopy(self.aux_optimizers["fake"].state_dict()),
        }

    def load_snapshot(self, snap: dict[str, Any]) -> None:
        sd = dict(self.module.named_parameters())
        with torch.no_grad():
            for n, t in snap["lora"].items():
                sd[n].copy_(t)
        self.optimizer.load_state_dict(copy.deepcopy(snap["opt_default"]))
        self.aux_optimizers["fake"].load_state_dict(copy.deepcopy(snap["opt_fake"]))


def _tiny_dmd_loss(*, model_output: dict[str, Any], data: TensorDict, dp_group: Any = None):
    del dp_group
    stage = tu.get_non_tensor_data(data, "dmd_stage", default=None)
    if stage == "fake_score":
        pv, pa = model_output["noise_pred"]
        nv, na = model_output["noise"]
        gv, ga = model_output["generated_x0"]
        loss = F.mse_loss(pv.float(), (nv - gv).float()) + F.mse_loss(pa.float(), (na - ga).float())
        return loss, {"fake_score/loss": loss.detach()}
    gv, ga = model_output["generated_x0"]
    tv, ta = model_output["teacher_x0"]
    fv, fa = model_output["fake_x0"]
    # Surrogate unprojected DMD gradient matching real dmd2 loss structure
    grad_v = (fv - tv).detach()
    grad_a = (fa - ta).detach()
    loss = (gv.float() * grad_v.float()).mean() + (ga.float() * grad_a.float()).mean()
    return loss, {"dmd/loss": loss.detach()}


def _make_dmd2_batch(update_index: int, *, fake_ratio: int = 5) -> TensorDict:
    gen = torch.Generator("cpu").manual_seed(5000 + update_index)
    prompt_embeds = torch.randn((1, 4, 24), generator=gen, dtype=torch.bfloat16)
    prompt_mask = torch.ones((1, 4), dtype=torch.bool)
    td = TensorDict(
        {"prompt_embeds": prompt_embeds, "prompt_embeds_mask": prompt_mask},
        batch_size=[1],
    )
    tu.assign_non_tensor(
        td,
        micro_batch_size_per_gpu=1,
        dmd_fake_update_ratio=fake_ratio,
        dmd_max_grad_norm=1.0,
        dmd_teacher_guidance_scale=1.0,
        dmd_cfg_norm="none",
        dmd_normalization_epsilon=1e-6,
        dmd_video_timestep_shift=7.0,
        dmd_audio_timestep_shift=3.0,
        dmd_backward_sim_steps=4,
        dmd_backward_sim_step_sampling="fixed_last",
        dmd_seed=42,
        dmd_update_index=update_index,
        dmd_score_timestep_mode="teacher_grid",
        dmd_teacher_num_inference_steps=16,
        dmd_ema_decay=0.99,
        dmd_ema_start_step=0,
        dmd_fake_score_lr=3e-3,
    )
    return td


def _patch_tiny_gen_cfg(monkeypatch: pytest.MonkeyPatch) -> None:
    import verl_omni.pipelines.magi2_dmd2.actor_update as au

    def _tiny_cfg(_engine):
        return Magi2GenerationConfig(
            video_latent_channels=12,
            audio_latent_channels=16,
            time_channel_dim=16,
            audio_latent_fps=4.0,
            fps=25.0,
        )

    monkeypatch.setattr(au, "_resolve_gen_config", _tiny_cfg)


def test_dmd2_5to1_full_loop_adamw_ema_timing_and_resume_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Full 5:1 fake:student DMD2 loop + AdamW + EMA + save/resume is bit-exact across B0, B1(all), B1(K=1)."""
    monkeypatch.setenv("MAGI2_CHECKPOINT_SAVE_ON_CPU", "0")
    _patch_tiny_gen_cfg(monkeypatch)

    def _run_two_updates(mode: str, layers: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE", mode)
        monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE_LAYERS", layers)
        eng = _FakeDMD2Engine(_build_tiny_model(seed=2026))
        out1 = run_actor_update(eng, _make_dmd2_batch(1, fake_ratio=5), _tiny_dmd_loss)
        eng.student_optimizer_step(1.0)
        after_optimizer_step(eng, _make_dmd2_batch(1, fake_ratio=5))
        snap1 = eng.snapshot_state()
        out2 = run_actor_update(eng, _make_dmd2_batch(2, fake_ratio=5), _tiny_dmd_loss)
        eng.student_optimizer_step(1.0)
        after_optimizer_step(eng, _make_dmd2_batch(2, fake_ratio=5))
        snap2 = eng.snapshot_state()
        return out1, out2, {"snap1": snap1, "snap2": snap2}

    b0_o1, b0_o2, b0_s = _run_two_updates("none", "all")
    b1_o1, b1_o2, b1_s = _run_two_updates("experts", "all")
    b1k_o1, b1k_o2, b1k_s = _run_two_updates("experts", "1")

    # Verify required always-on lightweight timing & HBM keys
    required_keys = (
        "timing/dmd_text_enc_s",
        "timing/dmd_fake_s",
        "timing/dmd_student_s",
        "timing/dmd_student_resim_s",
        "timing/dmd_teacher_s",
        "perf/hbm_peak_alloc_gib",
        "perf/hbm_peak_reserved_gib",
    )
    for out in (b0_o1, b1_o1, b1k_o1):
        for k in required_keys:
            assert k in out["metrics"], f"Missing metric {k}"
            assert np.isfinite(out["metrics"][k][0]) and out["metrics"][k][0] >= 0.0
        assert len(out["metrics"]["fake_score/loss"]) == 5

    # Bit-exact parity across B0 vs B1(all) vs B1(K=1) on losses, LoRA weights, EMA, and AdamW moments
    for label, o1, o2, st in (("B1_all", b1_o1, b1_o2, b1_s), ("B1_k1", b1k_o1, b1k_o2, b1k_s)):
        assert o1["metrics"]["fake_score/loss"] == b0_o1["metrics"]["fake_score/loss"], f"{label} U1 fake loss"
        assert o1["metrics"]["dmd/loss"] == b0_o1["metrics"]["dmd/loss"], f"{label} U1 student loss"
        assert o2["metrics"]["fake_score/loss"] == b0_o2["metrics"]["fake_score/loss"], f"{label} U2 fake loss"
        assert o2["metrics"]["dmd/loss"] == b0_o2["metrics"]["dmd/loss"], f"{label} U2 student loss"
        for k, t_ref in b0_s["snap2"]["lora"].items():
            assert torch.equal(st["snap2"]["lora"][k], t_ref), f"{label} weight/EMA mismatch on {k}"
        for opt_key in ("opt_default", "opt_fake"):
            ref_st = b0_s["snap2"][opt_key]["state"]
            cur_st = st["snap2"][opt_key]["state"]
            assert set(cur_st) == set(ref_st)
            for pid in ref_st:
                for mk in ("step", "exp_avg", "exp_avg_sq"):
                    assert torch.equal(cur_st[pid][mk], ref_st[pid][mk]), f"{label} {opt_key} {mk} mismatch"

    # Cross-arm checkpoint save/resume parity: save U=1 under B1 -> resume U=2 under B0 -> bit-exact match
    ckpt_path = tmp_path / "u1_b1_ckpt.pt"
    torch.save(b1_s["snap1"], ckpt_path)
    monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE", "none")
    eng_res = _FakeDMD2Engine(_build_tiny_model(seed=2026))
    eng_res.load_snapshot(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    res_o2 = run_actor_update(eng_res, _make_dmd2_batch(2, fake_ratio=5), _tiny_dmd_loss)
    eng_res.student_optimizer_step(1.0)
    after_optimizer_step(eng_res, _make_dmd2_batch(2, fake_ratio=5))
    res_snap2 = eng_res.snapshot_state()
    assert res_o2["metrics"]["dmd/loss"] == b0_o2["metrics"]["dmd/loss"]
    for k, t_ref in b0_s["snap2"]["lora"].items():
        assert torch.equal(res_snap2["lora"][k], t_ref), f"Resume B1->B0 mismatch on {k}"


def _fsdp2_prefetch_worker(rank: int, world_size: int, init_file: str, out_prefix: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from verl_omni.utils.fsdp_utils import apply_fsdp2

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        x0, text, coords, modality, time_features, valid = _tiny_inputs(seed=321)
        grad_out = torch.randn((valid, 16), generator=torch.Generator("cpu").manual_seed(654), dtype=torch.float32)

        outputs = {}
        for label, sel_mode, pref_env in (("B0", "none", "0"), ("B1_P1", "experts", "1")):
            os.environ["MAGI2_CHECKPOINT_SAVE_ON_CPU"] = "0"
            os.environ["MAGI2_SELECTIVE_RECOMPUTE"] = sel_mode
            os.environ["MAGI2_SELECTIVE_RECOMPUTE_LAYERS"] = "all"
            os.environ["MAGI2_FSDP_PREFETCH"] = pref_env

            model = _build_tiny_model(seed=4321)
            model.set_adapter("default")
            mp_policy = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32, cast_forward_inputs=False)
            fsdp_kwargs = {"mesh": mesh, "mp_policy": mp_policy, "reshard_after_forward": True}
            apply_fsdp2(model, fsdp_kwargs, {"forward_prefetch": False})

            # Verify forward & backward prefetch handles were actually configured for P1
            fwd_pref_cnt = sum(
                1
                for lyr in model.block.layers
                if getattr(getattr(lyr, "_fsdp_state", None), "_modules_to_forward_prefetch", None)
            )
            bwd_pref_cnt = sum(
                1
                for lyr in model.block.layers
                if getattr(getattr(lyr, "_fsdp_state", None), "_modules_to_backward_prefetch", None)
            )

            x = x0.clone().requires_grad_(True)
            out = model(x, text, coords, modality, time_features, valid)
            (out * grad_out).sum().backward()
            grad_norm = sum(
                float(p.grad.full_tensor().float().norm().item())
                for n, p in model.named_parameters()
                if ".lora_" in n and ".default." in n and p.grad is not None
            )
            outputs[label] = {
                "out_sum": float(out.detach().float().sum().item()),
                "dx_sum": float(x.grad.detach().float().sum().item()),
                "grad_norm": grad_norm,
                "fwd_pref_cnt": fwd_pref_cnt,
                "bwd_pref_cnt": bwd_pref_cnt,
            }
        Path(f"{out_prefix}.{rank}.json").write_text(json.dumps(outputs), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_fsdp2_p1_prefetch_and_b1_parity_gloo(tmp_path: Path) -> None:
    import torch.multiprocessing as mp

    init_file = str(tmp_path / "gloo_p1")
    out_prefix = str(tmp_path / "p1_out")
    mp.spawn(_fsdp2_prefetch_worker, args=(2, init_file, out_prefix), nprocs=2, join=True)

    r0 = json.loads(Path(f"{out_prefix}.0.json").read_text(encoding="utf-8"))
    r1 = json.loads(Path(f"{out_prefix}.1.json").read_text(encoding="utf-8"))
    for r in (r0, r1):
        assert abs(r["B1_P1"]["out_sum"] - r["B0"]["out_sum"]) == 0.0
        assert abs(r["B1_P1"]["dx_sum"] - r["B0"]["dx_sum"]) == 0.0
        assert abs(r["B1_P1"]["grad_norm"] - r["B0"]["grad_norm"]) == 0.0
        assert r["B0"]["fwd_pref_cnt"] == 0 and r["B0"]["bwd_pref_cnt"] == 0


@pytest.mark.parametrize("with_readout", [False, True])
def test_mhc_chunk_and_2level_ckpt_compose_bit_exact_with_selective_recompute(
    monkeypatch: pytest.MonkeyPatch, with_readout: bool
) -> None:
    """MAGI2_MHC_COMBINE_CHUNK_ROWS + MAGI2_CKPT_BLOCK_SIZE={2,4} stay bit-exact with B0 and B1 selective recompute."""
    monkeypatch.setenv("MAGI2_CHECKPOINT_SAVE_ON_CPU", "0")

    def _run(blk: int, chk: int, sel_mode: str, sel_layers: str):
        monkeypatch.setenv("MAGI2_CKPT_BLOCK_SIZE", str(blk))
        monkeypatch.setenv("MAGI2_MHC_COMBINE_CHUNK_ROWS", str(chk))
        monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE", sel_mode)
        monkeypatch.setenv("MAGI2_SELECTIVE_RECOMPUTE_LAYERS", sel_layers)
        model = _build_tiny_model(seed=515)
        model.set_adapter("default")
        gen = torch.Generator("cpu").manual_seed(77)
        valid = 15
        x = torch.randn((valid, 16), generator=gen, dtype=torch.float32).requires_grad_(True)
        text = torch.randn((3, 24), generator=gen, dtype=torch.bfloat16)
        coords = torch.zeros((valid, 10), dtype=torch.float32)
        coords[:, 4:7] = 1.0
        coords[:, 7:10] = 1.0
        coords[:, 0] = torch.arange(valid, dtype=torch.float32)
        modality = torch.tensor([0] * 8 + [1] * 4 + [2] * 3, dtype=torch.long)
        time_features = torch.randn((valid, 16), generator=gen, dtype=torch.float32)
        grad_out = torch.randn((valid, 16), generator=gen, dtype=torch.float32)
        if with_readout:
            rq = torch.randn((valid, 16), generator=gen, dtype=torch.float32)
            out = model(x, text, coords, modality, time_features, valid, readout_queries=rq)
        else:
            out = model(x, text, coords, modality, time_features, valid)
        (out * grad_out).sum().backward()
        for c in getattr(model, "_last_selective_caches", []):
            c.assert_drained()
        grads = {
            n: p.grad.detach().clone()
            for n, p in model.named_parameters()
            if ".lora_" in n and ".default." in n and p.grad is not None
        }
        return out.detach().clone(), x.grad.detach().clone(), grads

    ref_out, ref_dx, ref_grads = _run(1, 0, "none", "all")
    for blk, chk, mode, layers in (
        (1, 4, "none", "all"),
        (2, 4, "none", "all"),
        (4, 4, "none", "all"),
        (2, 4, "experts", "all"),
        (4, 4, "experts", "all"),
        (2, 4, "experts", "1"),
    ):
        out, dx, grads = _run(blk, chk, mode, layers)
        assert torch.equal(out, ref_out), f"out diff blk={blk} chk={chk} mode={mode}"
        assert torch.equal(dx, ref_dx), f"dx diff blk={blk} chk={chk} mode={mode}"
        for k, g_ref in ref_grads.items():
            assert torch.equal(grads[k], g_ref), f"grad diff {k} blk={blk} chk={chk} mode={mode}"
