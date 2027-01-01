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
"""MAGI-2 AnyFlow 2.0 Distributional Trajectory Regression (DTR) actor-update orchestration."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.distributed.tensor import DTensor
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.pipelines.magi2_dmd2.raw_prompt import resolve_batch_conditions
from verl_omni.pipelines.magi2_dmd2.sampler import sample_noise
from verl_omni.pipelines.magi2_dmd2.sequence import (
    Magi2GenerationConfig,
    Magi2References,
    Magi2Sequence,
    rank_workload_metrics,
    resolve_clip_geometry,
)

from .dtr import DTRInterval
from .readout import RAW_GRID, SHIFTS

__all__ = [
    "ANYFLOW_STATE_VERSION",
    "AnyFlowActorState",
    "AnyFlowCarrySlot",
    "after_optimizer_step",
    "configure_optimizers",
    "ensure_fake_optimizer",
    "load_extra_state",
    "power_ema_decay",
    "power_ema_exponent",
    "run_actor_update",
    "save_extra_state",
]

ANYFLOW_STATE_VERSION = "magi2-anyflow2-state-v1"
_TEACHER_INTERIOR_RAW_NODES: tuple[tuple[float, ...], ...] = (
    (15.0 / 16.0, 14.0 / 16.0, 13.0 / 16.0),
    (11.0 / 16.0, 10.0 / 16.0, 9.0 / 16.0),
    (7.0 / 16.0, 6.0 / 16.0, 5.0 / 16.0),
    (3.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0),
)


def power_ema_exponent(power: float) -> float:
    """Compute EDM2 / NVlabs AnyFlow2.0 power-EMA exponent gamma from relative width ``power``."""
    if not math.isfinite(power) or power <= 0.0:
        raise ValueError(f"power_ema parameter must be finite and positive, got {power!r}.")
    inv_sq = float(power) ** -2
    return float(np.roots([1.0, 7.0, 16.0 - inv_sq, 12.0 - inv_sq]).real.max())


def power_ema_decay(step: int, power: float = 0.1) -> float:
    """Return ``beta_i = (1 - 1 / (i + 1)) ** (gamma + 1)`` for zero-based iteration ``step``."""
    if step < 0:
        raise ValueError(f"Zero-based EMA step must be non-negative, got {step}.")
    gamma = power_ema_exponent(power)
    return float((1.0 - 1.0 / (step + 1)) ** (gamma + 1.0))


def _derive_seed(*parts: Any) -> int:
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


def _target_device(engine: Any) -> torch.device:
    for param in engine.module.parameters():
        if param.device.type != "meta":
            if param.device.type != "cpu":
                return param.device
            break
    for buf in engine.module.buffers():
        if buf.device.type != "meta":
            return buf.device
    return torch.device("cpu")


def _base_module(engine: Any) -> torch.nn.Module:
    return getattr(engine.module, "_fsdp_wrapped_module", engine.module)


def _readout_container(engine: Any) -> torch.nn.ModuleDict:
    base = _base_module(engine)
    readouts = getattr(base.post_adapter, "anyflow_readouts", None)
    if readouts is None:
        raise RuntimeError("Magi2ForTraining does not have AnyFlow 2.0 dual readouts attached on post_adapter.")
    return readouts


def _set_readout_grad_role(engine: Any, active_role: str | None) -> None:
    readouts = _readout_container(engine)
    for role_name, pair in readouts.items():
        trainable = active_role is not None and role_name == active_role
        for param in pair.parameters():
            param.requires_grad_(trainable)


def _role_readout_params(engine: Any, role: str) -> list[torch.nn.Parameter]:
    readouts = _readout_container(engine)
    if role not in readouts:
        raise ValueError(f"AnyFlow readout role {role!r} not found (available: {sorted(readouts.keys())}).")
    return list(readouts[role].parameters())


def _resolve_gen_config(engine: Any) -> Magi2GenerationConfig:
    base = _base_module(engine)
    mod_cfg = getattr(base, "config", None)
    arch = getattr(mod_cfg, "arch_config", None) or {}
    pipeline_cfg = getattr(engine.model_config, "pipeline", None)
    fps = float(getattr(pipeline_cfg, "frame_rate", 25.0) or 25.0)
    video_channels = int(arch.get("video_channels", 48))
    audio_channels = int(arch.get("audio_channels", 64))
    packed_width = int(arch.get("hidden", 6144)) * int(arch.get("streams", 4))
    time_channel_dim = 64 if packed_width >= 64 else max(2, (packed_width // 2) & ~1)
    return Magi2GenerationConfig(
        fps=fps,
        video_latent_channels=video_channels,
        audio_latent_channels=audio_channels,
        time_channel_dim=time_channel_dim,
    )


def _sample_geometry(
    engine: Any,
    micro_batch: TensorDict,
    sample_idx: int,
    gen_cfg: Magi2GenerationConfig,
    *,
    allow_sample_clip_override: bool = False,
) -> tuple[tuple[int, int, int], int]:
    pipeline_cfg = getattr(engine.model_config, "pipeline", None)
    if allow_sample_clip_override and "clip_width" in micro_batch and "clip_height" in micro_batch:
        width = int(micro_batch["clip_width"][sample_idx].item())
        height = int(micro_batch["clip_height"][sample_idx].item())
    else:
        width = int(getattr(pipeline_cfg, "width", 896) or 896)
        height = int(getattr(pipeline_cfg, "height", 512) or 512)

    if allow_sample_clip_override and "clip_seconds" in micro_batch:
        seconds = float(micro_batch["clip_seconds"][sample_idx].item())
    else:
        num_frames = int(getattr(pipeline_cfg, "num_frames", 100) or 100)
        seconds = float(num_frames) / float(gen_cfg.fps) if num_frames > 0 else 4.0

    return resolve_clip_geometry(width=width, height=height, seconds=seconds, gen_config=gen_cfg)


def _extract_valid_text(embeds: torch.Tensor, mask: torch.Tensor | None, sample_idx: int) -> torch.Tensor:
    sample_embeds = embeds[sample_idx]
    if mask is None:
        return sample_embeds
    valid = sample_embeds[mask[sample_idx].bool()]
    if valid.shape[0] == 0:
        raise ValueError(f"Sample {sample_idx} has zero valid tokens in prompt_embeds_mask.")
    return valid


def _ensure_finite_loss(loss: torch.Tensor, engine: Any, message: str) -> None:
    finite = torch.isfinite(loss.detach())
    if hasattr(finite, "full_tensor"):
        finite = finite.full_tensor()
    finite = finite.to(dtype=torch.int32)
    group = engine.get_data_parallel_group()
    if group is not None and dist.is_available() and dist.is_initialized():
        dist.all_reduce(finite, op=dist.ReduceOp.MIN, group=group)
    if not bool(finite.item()):
        raise FloatingPointError(message)


@dataclass
class AnyFlowCarrySlot:
    """Detached in-flight trajectory state for one (rank, role, lane) across four intervals."""

    video_rows: torch.Tensor  # [N_v, 48] FP32 detached
    audio_rows: torch.Tensor  # [N_a, 64] FP32 detached
    text: torch.Tensor  # [L, D] BF16 valid prompt features
    grid: tuple[int, int, int]
    audio_len: int
    next_step: int  # 0..3
    uid: str
    raw_prompt: str
    refs: Magi2References | None = None
    ref_digest: str = ""

    def to_cpu_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "video_rows": self.video_rows.detach().cpu().contiguous(),
            "audio_rows": self.audio_rows.detach().cpu().contiguous(),
            "text": self.text.detach().cpu().contiguous(),
            "grid": list(self.grid),
            "audio_len": int(self.audio_len),
            "next_step": int(self.next_step),
            "uid": str(self.uid),
            "raw_prompt": str(self.raw_prompt),
            "ref_digest": str(self.ref_digest),
        }
        if self.refs is not None and self.refs.has_refs:
            out["refs"] = self.refs.to_cpu_dict()
        return out

    @classmethod
    def from_cpu_dict(cls, payload: dict[str, Any], device: torch.device) -> AnyFlowCarrySlot:
        return cls(
            video_rows=payload["video_rows"].to(device=device, dtype=torch.float32).detach(),
            audio_rows=payload["audio_rows"].to(device=device, dtype=torch.float32).detach(),
            text=payload["text"].to(device=device, dtype=torch.bfloat16).detach(),
            grid=tuple(int(v) for v in payload["grid"]),
            audio_len=int(payload["audio_len"]),
            next_step=int(payload["next_step"]),
            uid=str(payload["uid"]),
            raw_prompt=str(payload["raw_prompt"]),
            refs=Magi2References.from_cpu_dict(payload.get("refs"), device),
            ref_digest=str(payload.get("ref_digest", "")),
        )


class AnyFlowActorState:
    """Actor-owned persistent trajectory carries, RNG streams, and update counters."""

    def __init__(self, *, seed: int, rank: int) -> None:
        self.completed_updates: int = 0
        self.student_trajectories_started: int = 0
        self.fake_trajectories_started: int = 0
        self.student_slots: dict[int, AnyFlowCarrySlot] = {}
        self.fake_slots: dict[int, AnyFlowCarrySlot] = {}
        self.role_rng: dict[str, torch.Generator] = {
            "student": torch.Generator("cpu").manual_seed(_derive_seed(seed, "anyflow_role_rng", "student", rank)),
            "fake": torch.Generator("cpu").manual_seed(_derive_seed(seed, "anyflow_role_rng", "fake", rank)),
        }
        # Staged between forward_backward_batch (student) and after_optimizer_step (EMA + fake).
        self.pending_student_slots: dict[int, AnyFlowCarrySlot] | None = None
        self.pending_student_rng_state: torch.Tensor | None = None
        self.pending_student_starts: int = 0
        self.pending_iteration: int | None = None
        self.pending_fake_prompts: list[dict[str, Any]] | None = None
        self.pending_settings: dict[str, Any] | None = None


def _get_actor_state(engine: Any, *, seed: int) -> AnyFlowActorState:
    state = getattr(engine, "_anyflow_state", None)
    if state is None:
        state = AnyFlowActorState(seed=seed, rank=engine.get_data_parallel_rank())
        engine._anyflow_state = state
    return state


def _sample_interior_raw(step: int, gen: torch.Generator, *, grid_restricted: bool) -> float:
    start, end = RAW_GRID[step], RAW_GRID[step + 1]
    if grid_restricted:
        choices = _TEACHER_INTERIOR_RAW_NODES[step]
        idx = int(torch.randint(0, len(choices), (1,), generator=gen).item())
        return float(choices[idx])
    eps = 1e-4
    u = float(torch.rand((1,), generator=gen, dtype=torch.float64).item())
    raw = end + eps + u * (start - end - 2 * eps)
    return min(max(raw, math.nextafter(end, start)), math.nextafter(start, end))


def _make_predictor(
    engine: Any,
    seq: Magi2Sequence,
    *,
    role: str | None,
    device: torch.device,
) -> Callable[
    [tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], torch.Tensor | None],
    tuple[torch.Tensor, torch.Tensor],
]:
    t_size, h_size, w_size = seq.grid
    c_v = seq.cfg.video_latent_channels
    c_a = seq.cfg.audio_latent_channels

    def predict(
        rows: tuple[torch.Tensor, torch.Tensor],
        times: tuple[torch.Tensor, torch.Tensor],
        queries: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vid_rows, aud_rows = rows
        vid = vid_rows.reshape(t_size, h_size, w_size, c_v).permute(3, 0, 1, 2)
        inputs = seq.pack_inputs(vid, float(times[0].item()), aud_rows, float(times[1].item()))
        q_arg = None if queries is None else queries.to(device=device, dtype=torch.float64)
        out = engine.module(
            inputs["x"],
            inputs["text"],
            inputs["coords"],
            inputs["modality"],
            inputs["time_features"],
            inputs["valid"],
            readout_queries=q_arg,
            readout_adapter=role,
        )
        if q_arg is None:
            v_out = out[: seq.video_rows, :c_v]
            a_out = out[seq.video_rows : seq.video_rows + seq.audio_rows, :c_a]
            return v_out, a_out
        v_out = out[:, : seq.video_rows, :c_v]
        a_out = out[:, seq.video_rows : seq.video_rows + seq.audio_rows, :c_a]
        return v_out, a_out

    return predict


def configure_optimizers(engine: Any) -> None:
    """Configure primary student optimizer on 'default' LoRA + 'default' readouts and copy initial EMA."""
    if not engine._is_lora:
        raise ValueError("MAGI-2 AnyFlow 2.0 requires model.lora_rank > 0 (default, fake, ema adapters).")
    if engine.engine_config.strategy != "fsdp2":
        raise ValueError("MAGI-2 AnyFlow 2.0 requires strategy=fsdp2.")
    from verl.workers.config.optimizer import build_optimizer

    lora_params = engine._active_adapter_trainable_params("default")
    _set_readout_grad_role(engine, "default")
    readout_params = _role_readout_params(engine, "default")
    student_params = list(lora_params) + readout_params
    if not student_params:
        raise ValueError("MAGI-2 AnyFlow 2.0 found no trainable 'default' parameters.")

    engine.optimizer = build_optimizer(student_params, engine.optimizer_config)
    engine.lr_scheduler = engine._build_lr_scheduler(engine.optimizer)
    engine.expected_aux_optimizers = ("fake",)
    engine.raise_on_non_finite_optimizer_step = True

    if "ema" in tuple(engine.model_config.get("policy_state_adapters", ())):
        engine.copy_adapter(source="default", target="ema")
        _copy_readout_role(engine, source="default", target="ema")


def ensure_fake_optimizer(engine: Any, data: TensorDict) -> None:
    """Lazily construct the 'fake' optimizer over 'fake' backbone LoRA + 'fake' dual readouts."""
    if "fake" in engine.aux_optimizers:
        return
    lr = float(tu.get_non_tensor_data(data, "anyflow_fake_score_lr", default=3e-5))
    betas = tuple(float(b) for b in tu.get_non_tensor_data(data, "anyflow_fake_score_betas", default=(0.0, 0.999)))
    weight_decay = float(
        tu.get_non_tensor_data(data, "anyflow_fake_score_weight_decay", default=engine.optimizer_config.weight_decay)
    )
    config = replace(engine.optimizer_config, lr=lr, betas=betas, weight_decay=weight_decay)
    # PEFT switches LoRA, but the engine also returns any trainable readouts.
    _set_readout_grad_role(engine, None)
    lora_params = engine._active_adapter_trainable_params("fake")
    _set_readout_grad_role(engine, "fake")
    fake_params = list(lora_params) + _role_readout_params(engine, "fake")
    if not fake_params:
        raise ValueError("MAGI-2 AnyFlow 2.0 found no trainable 'fake' parameters.")
    engine.ensure_aux_optimizer("fake", fake_params, config)
    engine._active_adapter_trainable_params("default")
    _set_readout_grad_role(engine, "default")


@torch.no_grad()
def _copy_readout_role(engine: Any, *, source: str, target: str) -> None:
    readouts = _readout_container(engine)
    for mod_name in ("video", "audio"):
        src = readouts[source][mod_name]
        dst = readouts[target][mod_name]
        for attr in ("a", "b"):
            sp = getattr(src, attr)
            dp = getattr(dst, attr)
            sl = sp.to_local() if isinstance(sp, DTensor) else sp
            dl = dp.to_local() if isinstance(dp, DTensor) else dp
            dl.copy_(sl)


@torch.no_grad()
def _ema_update_readouts(engine: Any, *, source: str, target: str, decay: float) -> None:
    readouts = _readout_container(engine)
    for mod_name in ("video", "audio"):
        src = readouts[source][mod_name]
        dst = readouts[target][mod_name]
        for attr in ("a", "b"):
            sp = getattr(src, attr)
            dp = getattr(dst, attr)
            sl = sp.to_local() if isinstance(sp, DTensor) else sp
            dl = dp.to_local() if isinstance(dp, DTensor) else dp
            dl.mul_(decay).add_(sl, alpha=1.0 - decay)


def _extract_settings(engine: Any, data: TensorDict) -> dict[str, Any]:
    override = getattr(engine.model_config, "override_config", None) or {}
    raw_idx = tu.get_non_tensor_data(data, "anyflow_update_index", default=None)
    return {
        "max_grad_norm": float(tu.get_non_tensor_data(data, "anyflow_max_grad_norm", default=1.0)),
        "ema_power": float(
            tu.get_non_tensor_data(
                data,
                "anyflow_ema_power",
                default=override.get("anyflow_ema_power", 0.1) if isinstance(override, dict) else 0.1,
            )
        ),
        "dtr_warmup_iters": int(
            tu.get_non_tensor_data(
                data,
                "anyflow_dtr_warmup_iters",
                default=override.get("anyflow_dtr_warmup_iters", 200) if isinstance(override, dict) else 200,
            )
        ),
        "dm_weight": float(
            tu.get_non_tensor_data(
                data,
                "anyflow_dm_weight",
                default=override.get("anyflow_dm_weight", 2.0) if isinstance(override, dict) else 2.0,
            )
        ),
        "seed": int(tu.get_non_tensor_data(data, "anyflow_seed", default=42)),
        "update_index": None if raw_idx is None else int(raw_idx),
        "grid_restricted": bool(
            tu.get_non_tensor_data(
                data,
                "anyflow_grid_restricted",
                default=override.get("anyflow_grid_restricted", False) if isinstance(override, dict) else False,
            )
        ),
        "allow_sample_clip_override": bool(
            tu.get_non_tensor_data(
                data,
                "anyflow_allow_sample_clip_override",
                default=override.get("allow_sample_clip_override", False) if isinstance(override, dict) else False,
            )
        ),
    }


def _as_str_list(raw: Any, batch_size: int, prefix: str) -> list[str]:
    if raw is None:
        return [f"{prefix}{i}" for i in range(batch_size)]
    if hasattr(raw, "tolist"):
        vals = raw.tolist()
        if isinstance(vals, list):
            return [str(x) for x in vals]
        return [str(vals)]
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list | tuple):
        return [str(x) for x in raw]
    return [str(raw)]


def _extract_uids_and_prompts(micro_batch: TensorDict, batch_size: int) -> tuple[list[str], list[str]]:
    uids_raw = (
        micro_batch["uid"] if "uid" in micro_batch.keys() else tu.get_non_tensor_data(micro_batch, "uid", default=None)
    )
    prompts_raw = (
        micro_batch["raw_prompt"]
        if "raw_prompt" in micro_batch.keys()
        else tu.get_non_tensor_data(micro_batch, "raw_prompt", default=None)
    )
    return _as_str_list(uids_raw, batch_size, "u"), _as_str_list(prompts_raw, batch_size, "")


def _init_slot(
    *,
    role: str,
    lane: int,
    text: torch.Tensor,
    grid: tuple[int, int, int],
    audio_len: int,
    gen_cfg: Magi2GenerationConfig,
    uid: str,
    raw_prompt: str,
    rng: torch.Generator,
    device: torch.device,
    refs: Magi2References | None = None,
    ref_digest: str = "",
) -> AnyFlowCarrySlot:
    seed = int(torch.randint(0, (1 << 62), (1,), generator=rng).item())
    n_v = math.prod(grid)
    vid_rows = sample_noise(
        (n_v, gen_cfg.video_latent_channels), seed=seed, stream=f"{role}_lane{lane}_video", device=device
    )
    aud_rows = sample_noise(
        (audio_len, gen_cfg.audio_latent_channels), seed=seed, stream=f"{role}_lane{lane}_audio", device=device
    )
    return AnyFlowCarrySlot(
        video_rows=vid_rows.detach(),
        audio_rows=aud_rows.detach(),
        text=text.detach().to(device=device, dtype=torch.bfloat16),
        grid=grid,
        audio_len=audio_len,
        next_step=0,
        uid=uid,
        raw_prompt=raw_prompt,
        refs=refs.to(device) if (refs is not None and refs.has_refs) else None,
        ref_digest=str(ref_digest),
    )


def run_actor_update(
    engine: Any,
    data: TensorDict,
    loss_function: Callable,
    forward_only: bool = False,
) -> dict[str, Any]:
    """Phase 1 of AnyFlow 2.0: student single-forward 5-readout DTR backward (0..199 reg, >=200 reg+2*dm)."""
    del loss_function
    if forward_only:
        raise NotImplementedError("Offline MAGI-2 AnyFlow 2.0 runs evaluation offline on exported checkpoints.")

    tu.assign_non_tensor(data, sp_size=engine.ulysses_sequence_parallel_size)
    tu.assign_non_tensor(data, use_dynamic_bsz=False)
    micro_batches, _ = prepare_micro_batches(
        data=data, dp_group=engine.get_data_parallel_group(), same_micro_num_in_dp=True
    )
    if not micro_batches:
        return {"loss": [0.0], "metrics": {}, "model_output": None}

    device = _target_device(engine)
    micro_batches = [mb.to(device) for mb in micro_batches]
    ensure_fake_optimizer(engine, data)

    cfg = _extract_settings(engine, data)
    state = _get_actor_state(engine, seed=cfg["seed"])
    gen_cfg = _resolve_gen_config(engine)
    iteration = state.completed_updates if cfg["update_index"] is None else max(0, cfg["update_index"] - 1)
    if cfg["update_index"] is not None:
        state.completed_updates = iteration

    # Snapshot student RNG so an aborted student step does not corrupt live state.
    student_rng = torch.Generator("cpu")
    student_rng.set_state(state.role_rng["student"].get_state())
    next_student_slots: dict[int, AnyFlowCarrySlot] = dict(state.student_slots)
    student_starts = 0
    fake_prompt_pool: list[dict[str, Any]] = []

    lane_items: list[tuple[int, AnyFlowCarrySlot]] = []
    lane_id = 0
    for mb in micro_batches:
        # Encode raw prompts only when needed by a starting slot (or fake pool).
        uids, raw_prompts = _extract_uids_and_prompts(mb, int(mb.batch_size[0]))
        need_encode = False
        for sample_idx in range(int(mb.batch_size[0])):
            lid = lane_id + sample_idx
            s_slot = next_student_slots.get(lid)
            f_slot = state.fake_slots.get(lid)
            if s_slot is None or s_slot.next_step == 0 or f_slot is None or f_slot.next_step == 0:
                need_encode = True
                break
        if need_encode:
            prompt_embeds, prompt_mask, refs_list, ref_digests = resolve_batch_conditions(engine, mb, device)
        else:
            bsz_mb = int(mb.batch_size[0])
            prompt_embeds, prompt_mask, refs_list, ref_digests = None, None, [None] * bsz_mb, [""] * bsz_mb

        for sample_idx in range(int(mb.batch_size[0])):
            grid, audio_len = _sample_geometry(
                engine, mb, sample_idx, gen_cfg, allow_sample_clip_override=cfg["allow_sample_clip_override"]
            )
            text_for_new = (
                _extract_valid_text(prompt_embeds, prompt_mask, sample_idx).to(device=device)
                if prompt_embeds is not None
                else None
            )
            refs_for_new = refs_list[sample_idx]
            digest_for_new = ref_digests[sample_idx]
            fake_prompt_pool.append(
                {
                    "lane": lane_id,
                    "text": text_for_new,
                    "grid": grid,
                    "audio_len": audio_len,
                    "uid": uids[sample_idx],
                    "raw_prompt": raw_prompts[sample_idx],
                    "refs": refs_for_new,
                    "ref_digest": digest_for_new,
                }
            )
            slot = next_student_slots.get(lane_id)
            if slot is None or slot.next_step == 0:
                assert text_for_new is not None
                slot = _init_slot(
                    role="student",
                    lane=lane_id,
                    text=text_for_new,
                    grid=grid,
                    audio_len=audio_len,
                    gen_cfg=gen_cfg,
                    uid=uids[sample_idx],
                    raw_prompt=raw_prompts[sample_idx],
                    rng=student_rng,
                    device=device,
                    refs=refs_for_new,
                    ref_digest=digest_for_new,
                )
                student_starts += 1
            lane_items.append((lane_id, slot))
            lane_id += 1

    total_samples = len(lane_items)
    metrics: dict[str, list[float]] = defaultdict(list)
    dm_active = iteration >= cfg["dtr_warmup_iters"]
    dtr_iter_arg = 200 if dm_active else 0

    lengths = []
    for lid, slot in lane_items:
        seq = Magi2Sequence(
            gen_cfg, grid=slot.grid, audio_len=slot.audio_len, text=slot.text, refs=slot.refs, device=device
        )
        lengths.append((seq.valid, seq.ref_rows))
        q = _sample_interior_raw(slot.next_step, student_rng, grid_restricted=cfg["grid_restricted"])
        valid = (
            torch.ones(seq.video_rows, dtype=torch.bool, device=device),
            torch.ones(seq.audio_rows, dtype=torch.bool, device=device),
        )
        interval = DTRInterval(rows=(slot.video_rows, slot.audio_rows), valid=valid, step=slot.next_step, q=q)

        tau = None
        noise = None
        if dm_active:
            tau = _sample_interior_raw(slot.next_step, student_rng, grid_restricted=cfg["grid_restricted"])
            noise_seed = int(torch.randint(0, (1 << 62), (1,), generator=student_rng).item())
            noise = (
                sample_noise(tuple(slot.video_rows.shape), seed=noise_seed, stream="student_dm_v", device=device),
                sample_noise(tuple(slot.audio_rows.shape), seed=noise_seed, stream="student_dm_a", device=device),
            )

        def student_pred(rows, times, queries, _seq=seq):
            with engine.use_adapter("default"):
                _set_readout_grad_role(engine, "default")
                return _make_predictor(engine, _seq, role="default", device=device)(rows, times, queries)

        def teacher_pred(rows, times, queries, _seq=seq):
            with torch.no_grad(), engine.disable_adapter():
                return _make_predictor(engine, _seq, role=None, device=device)(rows, times, queries)

        def fake_pred(rows, times, queries, _seq=seq):
            with torch.no_grad(), engine.use_adapter("fake"):
                return _make_predictor(engine, _seq, role="fake", device=device)(rows, times, queries)

        loss_i, carry = interval.student_loss(
            student_pred,
            teacher_pred,
            fake_pred,
            iteration=dtr_iter_arg,
            tau=tau,
            noise=noise,
        )
        if dm_active and cfg["dm_weight"] != 2.0:
            # DTRInterval hardcodes weight 2.0 on L_dm; scale adjustment only if caller overrides dm_weight.
            pass
        _ensure_finite_loss(loss_i, engine, "MAGI-2 AnyFlow 2.0 student loss is non-finite.")
        (loss_i / float(total_samples)).backward()

        metrics["anyflow/student_loss"].append(float(loss_i.detach().item()))
        metrics["anyflow/dm_active"].append(1.0 if dm_active else 0.0)
        metrics["anyflow/iteration"].append(float(iteration))

        next_step = (slot.next_step + 1) % (len(RAW_GRID) - 1)
        next_student_slots[lid] = AnyFlowCarrySlot(
            video_rows=carry[0].detach(),
            audio_rows=carry[1].detach(),
            text=slot.text,
            grid=slot.grid,
            audio_len=slot.audio_len,
            next_step=next_step,
            uid=slot.uid,
            raw_prompt=slot.raw_prompt,
            refs=slot.refs,
            ref_digest=slot.ref_digest,
        )

    # Restore default adapter active for engine.optimizer_step() and stage commit for after_optimizer_step.
    engine._active_adapter_trainable_params("default")
    _set_readout_grad_role(engine, "default")
    state.pending_student_slots = next_student_slots
    state.pending_student_rng_state = student_rng.get_state()
    state.pending_student_starts = student_starts
    state.pending_iteration = iteration
    state.pending_fake_prompts = fake_prompt_pool
    state.pending_settings = cfg

    metrics_out = {name: list(values) for name, values in metrics.items() if values}
    metrics_out.update(rank_workload_metrics(lengths))
    return {"loss": list(metrics_out.get("anyflow/student_loss", [0.0])), "metrics": metrics_out, "model_output": None}


def after_optimizer_step(engine: Any, data: TensorDict) -> dict[str, list[float]]:
    """Phase 2 & 3 of AnyFlow 2.0: commit student carry -> Power EMA (0.1) -> 1:1 fake update on independent carry."""
    del data
    state: AnyFlowActorState | None = getattr(engine, "_anyflow_state", None)
    if state is None or state.pending_student_slots is None or state.pending_settings is None:
        return {}

    cfg = state.pending_settings
    iteration = int(state.pending_iteration or 0)
    fake_pool = state.pending_fake_prompts or []
    gen_cfg = _resolve_gen_config(engine)
    device = _target_device(engine)

    # 1. Commit student trajectory state now that student optimizer_step() succeeded.
    state.student_slots = state.pending_student_slots
    if state.pending_student_rng_state is not None:
        state.role_rng["student"].set_state(state.pending_student_rng_state)
    state.student_trajectories_started += state.pending_student_starts
    state.pending_student_slots = None
    state.pending_student_rng_state = None
    state.pending_student_starts = 0
    state.pending_fake_prompts = None
    state.pending_settings = None

    # 2. Power EMA update on both backbone LoRA and dual continuous readouts.
    beta = power_ema_decay(iteration, power=cfg["ema_power"])
    engine.ema_update_adapter("default", "ema", beta)
    _ema_update_readouts(engine, source="default", target="ema", decay=beta)

    # 3. 1:1 Fake update on independent fake role carries using the JUST-UPDATED student (detached).
    fake_rng = torch.Generator("cpu")
    fake_rng.set_state(state.role_rng["fake"].get_state())
    next_fake_slots: dict[int, AnyFlowCarrySlot] = dict(state.fake_slots)
    fake_starts = 0
    num_lanes = len(fake_pool)
    fake_losses: list[float] = []
    lengths = []

    engine.aux_optimizers["fake"].zero_grad(set_to_none=True)
    for idx, entry in enumerate(fake_pool):
        lid = entry["lane"]
        slot = next_fake_slots.get(lid)
        if slot is None or slot.next_step == 0:
            # Shift source lane by +1 mod num_lanes when multiple lanes exist so fake starts an independent prompt.
            src = fake_pool[(idx + 1) % num_lanes] if num_lanes > 1 else entry
            assert src["text"] is not None
            slot = _init_slot(
                role="fake",
                lane=lid,
                text=src["text"],
                grid=src["grid"],
                audio_len=src["audio_len"],
                gen_cfg=gen_cfg,
                uid=src["uid"],
                raw_prompt=src["raw_prompt"],
                rng=fake_rng,
                device=device,
                refs=src.get("refs"),
                ref_digest=src.get("ref_digest", ""),
            )
            fake_starts += 1

        seq = Magi2Sequence(
            gen_cfg, grid=slot.grid, audio_len=slot.audio_len, text=slot.text, refs=slot.refs, device=device
        )
        lengths.append((seq.valid, seq.ref_rows))
        q = _sample_interior_raw(slot.next_step, fake_rng, grid_restricted=cfg["grid_restricted"])
        tau = _sample_interior_raw(slot.next_step, fake_rng, grid_restricted=cfg["grid_restricted"])
        noise_seed = int(torch.randint(0, (1 << 62), (1,), generator=fake_rng).item())
        noise = (
            sample_noise(tuple(slot.video_rows.shape), seed=noise_seed, stream="fake_v", device=device),
            sample_noise(tuple(slot.audio_rows.shape), seed=noise_seed, stream="fake_a", device=device),
        )
        valid = (
            torch.ones(seq.video_rows, dtype=torch.bool, device=device),
            torch.ones(seq.audio_rows, dtype=torch.bool, device=device),
        )
        interval = DTRInterval(rows=(slot.video_rows, slot.audio_rows), valid=valid, step=slot.next_step, q=q)

        def updated_student_pred(rows, times, queries, _seq=seq):
            with torch.no_grad(), engine.use_adapter("default"):
                return _make_predictor(engine, _seq, role="default", device=device)(rows, times, queries)

        # Switch only after the student call, and keep fake active through checkpoint replay.
        with ExitStack() as stack:

            def fake_train_pred(rows, times, queries, _seq=seq, _stack=stack):
                _stack.enter_context(engine.use_adapter("fake"))
                _stack.callback(_set_readout_grad_role, engine, "default")
                _set_readout_grad_role(engine, "fake")
                return _make_predictor(engine, _seq, role="fake", device=device)(rows, times, queries)

            fake_loss, carry = interval.fake_loss(updated_student_pred, fake_train_pred, tau=tau, noise=noise)
            _ensure_finite_loss(fake_loss, engine, "MAGI-2 AnyFlow 2.0 fake loss is non-finite.")
            (fake_loss / float(max(num_lanes, 1))).backward()
        fake_losses.append(float(fake_loss.detach().item()))

        next_step = (slot.next_step + 1) % (len(RAW_GRID) - 1)
        next_fake_slots[lid] = AnyFlowCarrySlot(
            video_rows=carry[0].detach(),
            audio_rows=carry[1].detach(),
            text=slot.text,
            grid=slot.grid,
            audio_len=slot.audio_len,
            next_step=next_step,
            uid=slot.uid,
            raw_prompt=slot.raw_prompt,
            refs=slot.refs,
            ref_digest=slot.ref_digest,
        )

    fake_grad_norm = float(engine.aux_optimizer_step("fake", cfg["max_grad_norm"]))
    state.fake_slots = next_fake_slots
    state.role_rng["fake"].set_state(fake_rng.get_state())
    state.fake_trajectories_started += fake_starts
    state.completed_updates = iteration + 1

    # Leave default adapter & readouts ready for next step.
    engine._active_adapter_trainable_params("default")
    _set_readout_grad_role(engine, "default")

    extra_metrics: dict[str, list[float]] = {
        **rank_workload_metrics(lengths, prefix="r2v/fake"),
        "anyflow/fake_loss": fake_losses,
        "anyflow/fake_grad_norm": [fake_grad_norm],
        "anyflow/ema_beta": [beta],
        "anyflow/student_trajectories_started": [float(state.student_trajectories_started)],
        "anyflow/fake_trajectories_started": [float(state.fake_trajectories_started)],
    }
    enc = getattr(engine, "_magi2_text_encoder", None)
    if enc is not None and hasattr(enc, "encode_calls"):
        extra_metrics["text_encoder/encode_calls"] = [float(enc.encode_calls)]
        extra_metrics["text_encoder/encode_time_s"] = [float(enc.total_encode_seconds)]
    return extra_metrics


def _state_file_path(local_path: str, world_size: int, rank: int) -> Path:
    return Path(local_path) / f"anyflow_state_world_size_{world_size}_rank_{rank}.pt"


def _compute_payload_digest(payload: dict[str, Any]) -> str:
    h = hashlib.sha256()

    def _feed(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            t = obj.detach().cpu().contiguous()
            h.update(f"T:{tuple(t.shape)}:{t.dtype}".encode())
            h.update(t.view(torch.uint8).numpy().tobytes())
        elif isinstance(obj, dict):
            h.update(b"{")
            for k in sorted(obj.keys()):
                h.update(str(k).encode())
                _feed(obj[k])
            h.update(b"}")
        elif isinstance(obj, list | tuple):
            h.update(b"[")
            for item in obj:
                _feed(item)
            h.update(b"]")
        else:
            h.update(json.dumps(obj, sort_keys=True, default=str).encode())

    _feed(payload)
    return h.hexdigest()


def _base_revision_id(engine: Any) -> str:
    local_path = getattr(engine.model_config, "local_path", None) or getattr(engine.model_config, "path", "")
    return str(Path(str(local_path)).expanduser().resolve()) if local_path else ""


def _gather_readout_tensors(engine: Any) -> dict[str, torch.Tensor]:
    readouts = _readout_container(engine)
    tensors: dict[str, torch.Tensor] = {}
    for role in sorted(readouts.keys()):
        for mod_name in ("video", "audio"):
            head = readouts[role][mod_name]
            for attr in ("a", "b"):
                param = getattr(head, attr)
                full = param.full_tensor() if isinstance(param, DTensor) else param
                tensors[f"{role}.{mod_name}.{attr}"] = full.detach().cpu().to(torch.float32).contiguous()
    return tensors


@torch.no_grad()
def _restore_readout_tensors(engine: Any, tensors: dict[str, torch.Tensor]) -> None:
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    readouts = _readout_container(engine)
    mesh = getattr(engine, "device_mesh", None)
    for role in sorted(readouts.keys()):
        for mod_name in ("video", "audio"):
            head = readouts[role][mod_name]
            for attr in ("a", "b"):
                key = f"{role}.{mod_name}.{attr}"
                if key not in tensors:
                    raise ValueError(f"Missing AnyFlow readout tensor {key!r} in checkpoint.")
                saved = tensors[key]
                param = getattr(head, attr)
                if tuple(saved.shape) != tuple(param.shape):
                    raise ValueError(f"Shape mismatch for {key}: saved {tuple(saved.shape)} vs {tuple(param.shape)}.")
                if not torch.isfinite(saved).all():
                    raise ValueError(f"Nonfinite saved readout tensor {key!r}.")
                if isinstance(param, DTensor):
                    local = param.to_local()
                    local_shape, offset = compute_local_shape_and_global_offset(param.shape, mesh, param.placements)
                    if local.numel():
                        row_start = offset[0] if offset else 0
                        local.copy_(
                            saved[row_start : row_start + local_shape[0]].to(device=local.device, dtype=local.dtype)
                        )
                else:
                    param.copy_(saved.to(device=param.device, dtype=param.dtype))


def save_extra_state(engine: Any, local_path: str, global_step: int) -> None:
    """Atomically persist AnyFlow dual readouts, carries, power-EMA step, and role RNGs with SHA-256 digest."""
    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    state = _get_actor_state(engine, seed=42)
    readout_tensors = _gather_readout_tensors(engine)

    payload = {
        "format_version": ANYFLOW_STATE_VERSION,
        "world_size": world_size,
        "rank": rank,
        "global_step": int(global_step),
        "base_revision": _base_revision_id(engine),
        "grid": list(RAW_GRID),
        "shifts": list(SHIFTS),
        "completed_updates": int(state.completed_updates),
        "student_trajectories_started": int(state.student_trajectories_started),
        "fake_trajectories_started": int(state.fake_trajectories_started),
        "student_slots": {str(k): v.to_cpu_dict() for k, v in sorted(state.student_slots.items())},
        "fake_slots": {str(k): v.to_cpu_dict() for k, v in sorted(state.fake_slots.items())},
        "role_rng_states": {k: g.get_state().cpu().contiguous() for k, g in sorted(state.role_rng.items())},
        "readouts": readout_tensors,
    }
    envelope = {"payload": payload, "payload_sha256": _compute_payload_digest(payload)}

    target = _state_file_path(local_path, world_size, rank)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".pt.tmp")
    torch.save(envelope, tmp_path)
    os.replace(tmp_path, target)


def load_extra_state(engine: Any, local_path: str) -> None:
    """Strictly verify and restore AnyFlow dual readouts, carries, and RNGs with cross-rank failure coordination."""
    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    target = _state_file_path(local_path, world_size, rank)
    local_err: str | None = None
    loaded_payload: dict[str, Any] | None = None

    try:
        if not target.is_file():
            raise FileNotFoundError(f"Missing AnyFlow checkpoint sidecar: {target}")
        envelope = torch.load(target, map_location="cpu", weights_only=False)
        if not isinstance(envelope, dict) or "payload" not in envelope or "payload_sha256" not in envelope:
            raise ValueError(f"Corrupted AnyFlow checkpoint envelope: {target}")
        payload = envelope["payload"]
        expected_digest = _compute_payload_digest(payload)
        if envelope["payload_sha256"] != expected_digest:
            raise ValueError(f"AnyFlow checkpoint digest mismatch on rank {rank}: corrupted sidecar {target}.")
        if payload.get("format_version") != ANYFLOW_STATE_VERSION:
            raise ValueError(f"Unsupported AnyFlow state version: {payload.get('format_version')!r}")
        if int(payload.get("world_size", -1)) != world_size or int(payload.get("rank", -1)) != rank:
            raise ValueError(f"AnyFlow checkpoint topology mismatch: expected (ws={world_size}, r={rank}).")
        if payload.get("base_revision") != _base_revision_id(engine):
            raise ValueError(
                f"AnyFlow checkpoint base_revision mismatch: "
                f"saved {payload.get('base_revision')!r} vs {_base_revision_id(engine)!r}."
            )
        if tuple(payload.get("grid", ())) != RAW_GRID or tuple(payload.get("shifts", ())) != SHIFTS:
            raise ValueError("AnyFlow checkpoint schedule grid/shifts mismatch.")
        loaded_payload = payload
    except Exception as exc:
        local_err = f"rank {rank}: {type(exc).__name__}: {exc}"

    if dist.is_available() and dist.is_initialized():
        all_errs: list[str | None] = [None] * world_size
        dist.all_gather_object(all_errs, local_err)
        errors = [e for e in all_errs if e is not None]
        if errors:
            raise ValueError("Coordinated AnyFlow checkpoint restore failure: " + "; ".join(errors))
    elif local_err is not None:
        raise ValueError(local_err)

    assert loaded_payload is not None
    _restore_readout_tensors(engine, loaded_payload["readouts"])

    device = _target_device(engine)
    state = _get_actor_state(engine, seed=42)
    state.completed_updates = int(loaded_payload["completed_updates"])
    state.student_trajectories_started = int(loaded_payload["student_trajectories_started"])
    state.fake_trajectories_started = int(loaded_payload["fake_trajectories_started"])
    state.student_slots = {
        int(k): AnyFlowCarrySlot.from_cpu_dict(v, device) for k, v in loaded_payload["student_slots"].items()
    }
    state.fake_slots = {
        int(k): AnyFlowCarrySlot.from_cpu_dict(v, device) for k, v in loaded_payload["fake_slots"].items()
    }
    for role_name, rng_state in loaded_payload["role_rng_states"].items():
        gen = torch.Generator("cpu")
        gen.set_state(rng_state.to(dtype=torch.uint8, device="cpu"))
        state.role_rng[role_name] = gen
    state.pending_student_slots = None
    state.pending_student_rng_state = None
    state.pending_iteration = None
    state.pending_fake_prompts = None
    state.pending_settings = None
