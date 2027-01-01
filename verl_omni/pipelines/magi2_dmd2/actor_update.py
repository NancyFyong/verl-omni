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
"""MAGI-2 dual-modality unprojected DMD2 actor-update orchestration for FSDP2 LoRA."""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from dataclasses import replace
from typing import Any, Callable

import torch
from tensordict import TensorDict
from verl.utils.logger.metric import Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.trainer.diffusion.distillation.utils import standard_cfg, velocity_to_x0

from .raw_prompt import resolve_batch_conditions
from .sampler import Magi2EulerSchedule, sample_noise, sample_score_timesteps
from .sequence import Magi2GenerationConfig, Magi2Sequence, resolve_clip_geometry

__all__ = [
    "after_optimizer_step",
    "configure_optimizers",
    "ensure_fake_optimizer",
    "run_actor_update",
]


def _required_dmd(data: TensorDict, key: str) -> Any:
    value = tu.get_non_tensor_data(data, key, default=None)
    if value is None:
        raise KeyError(f"MAGI-2 DMD2 training batch is missing required metadata {key!r}.")
    return value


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


def _ensure_finite_loss(loss: torch.Tensor, engine: Any, message: str) -> None:
    finite = torch.isfinite(loss.detach())
    if hasattr(finite, "full_tensor"):
        finite = finite.full_tensor()
    finite = finite.to(dtype=torch.int32)
    group = engine.get_data_parallel_group()
    if group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN, group=group)
    if not bool(finite.item()):
        raise FloatingPointError(message)


def _assert_no_active_dropout(module: torch.nn.Module) -> None:
    for submodule in module.modules():
        if isinstance(submodule, torch.nn.Dropout) and submodule.p > 0:
            raise ValueError(
                "MAGI-2 DMD2 requires zero LoRA dropout so detached backward-simulation targets "
                "match differentiable student forwards and Magi2ForTraining merged projections."
            )


def _apply_video_cfg(
    cond: torch.Tensor,
    uncond: torch.Tensor,
    guidance_scale: float,
    cfg_norm: str,
) -> torch.Tensor:
    """Apply ``standard_cfg`` over the channel axis of ``[C_v, T, H, W]`` video velocity."""
    guided = standard_cfg(
        cond.permute(1, 2, 3, 0),
        uncond.permute(1, 2, 3, 0),
        guidance_scale,
        cfg_norm=cfg_norm,
    )
    return guided.permute(3, 0, 1, 2)


def configure_optimizers(engine: Any) -> None:
    """Configure primary student optimizer on 'default' adapter and register 'fake' aux optimizer."""
    if not engine._is_lora:
        raise ValueError("MAGI-2 DMD2 requires model.lora_rank > 0 (default, fake, and optional ema adapters).")
    if engine.engine_config.strategy != "fsdp2":
        raise ValueError("MAGI-2 DMD2 requires strategy=fsdp2 for sharded loading and auxiliary optimizers.")
    from verl.workers.config.optimizer import build_optimizer

    student_params = engine._active_adapter_trainable_params("default")
    if not student_params:
        raise ValueError("MAGI-2 DMD2 found no trainable 'default' adapter parameters.")
    engine.optimizer = build_optimizer(student_params, engine.optimizer_config)
    engine.lr_scheduler = engine._build_lr_scheduler(engine.optimizer)
    engine.expected_aux_optimizers = ("fake",)
    engine.raise_on_non_finite_optimizer_step = True
    if "ema" in tuple(engine.model_config.get("policy_state_adapters", ())):
        engine.copy_adapter(source="default", target="ema")


def ensure_fake_optimizer(engine: Any, data: TensorDict) -> None:
    """Lazily construct the 'fake' critic optimizer on first batch and restore 'default' adapter."""
    if "fake" in engine.aux_optimizers:
        return
    lr = float(_required_dmd(data, "dmd_fake_score_lr"))
    betas = tuple(float(b) for b in _required_dmd(data, "dmd_fake_score_betas"))
    weight_decay = float(
        tu.get_non_tensor_data(data, "dmd_fake_score_weight_decay", default=engine.optimizer_config.weight_decay)
    )
    config = replace(engine.optimizer_config, lr=lr, betas=betas, weight_decay=weight_decay)
    params = engine._active_adapter_trainable_params("fake")
    if not params:
        raise ValueError("MAGI-2 DMD2 found no trainable 'fake' adapter parameters.")
    engine.ensure_aux_optimizer("fake", params, config)
    engine._active_adapter_trainable_params("default")


def _resolve_gen_config(engine: Any) -> Magi2GenerationConfig:
    base_module = getattr(engine.module, "_fsdp_wrapped_module", engine.module)
    mod_cfg = getattr(base_module, "config", None)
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


def _select_backward_step(step_sampling: str, num_steps: int, step_seed: int) -> int:
    if step_sampling == "fixed_last":
        return num_steps - 1
    if step_sampling == "uniform":
        step_gen = torch.Generator("cpu").manual_seed(step_seed)
        return int(torch.randint(0, num_steps, (1,), generator=step_gen).item())
    raise ValueError(f"Unsupported backward_sim_step_sampling: {step_sampling!r}")


def _simulate_prefix_no_grad(
    engine: Any,
    seq: Magi2Sequence,
    schedule: Magi2EulerSchedule,
    *,
    grid: tuple[int, int, int],
    audio_len: int,
    gen_cfg: Magi2GenerationConfig,
    k_idx: int,
    sample_seed: int,
    video_stream: str,
    audio_stream: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Run ``k_idx`` no-grad Euler steps from fresh noise under the ``default`` student adapter."""
    cur_v = sample_noise((gen_cfg.video_latent_channels, *grid), seed=sample_seed, stream=video_stream, device=device)
    cur_a = sample_noise(
        (audio_len, gen_cfg.audio_latent_channels), seed=sample_seed, stream=audio_stream, device=device
    )
    with torch.no_grad(), engine.use_adapter("default"):
        for step_i in range(k_idx):
            v_v, v_a = seq.forward(
                engine.module,
                cur_v,
                float(schedule.video_ts[step_i].item()),
                cur_a,
                float(schedule.audio_ts[step_i].item()),
            )
            cur_v = cur_v - v_v * schedule.video_delta[step_i]
            cur_a = cur_a - v_a * schedule.audio_delta[step_i]
    return cur_v, cur_a, float(schedule.video_ts[k_idx].item()), float(schedule.audio_ts[k_idx].item())


def _prepare_microbatch(
    engine: Any,
    micro_batch: TensorDict,
    *,
    schedule: Magi2EulerSchedule,
    step_sampling: str,
    guidance_scale: float,
    gen_cfg: Magi2GenerationConfig,
    seed_base: int,
    rank: int,
    update_index: int,
    micro_idx: int,
    device: torch.device,
    allow_sample_clip_override: bool,
    phase_timings: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    # Encode raw prompts + optional R2V refs once per microbatch (shared by critic, student, teacher).
    t_enc0 = time.perf_counter()
    prompt_embeds, prompt_mask, refs_list, ref_digests = resolve_batch_conditions(engine, micro_batch, device)
    if phase_timings is not None:
        phase_timings["dmd_text_enc_s"] = phase_timings.get("dmd_text_enc_s", 0.0) + (time.perf_counter() - t_enc0)
    neg_embeds, neg_mask = engine._prepare_prompt_tensor(
        tu.get(micro_batch, "negative_prompt_embeds"),
        tu.get(micro_batch, "negative_prompt_embeds_mask"),
        "negative_prompt_embeds",
    )
    if guidance_scale != 1.0 and neg_embeds is None:
        raise ValueError(f"MAGI-2 teacher_guidance_scale={guidance_scale} != 1.0 requires 'negative_prompt_embeds'.")

    batch_size = int(prompt_embeds.shape[0])
    num_steps = int(schedule.video_delta.numel())
    prepared: list[dict[str, Any]] = []

    with torch.no_grad(), engine.use_adapter("default"):
        for sample_idx in range(batch_size):
            text = _extract_valid_text(prompt_embeds, prompt_mask, sample_idx).to(device=device)
            grid, audio_len = _sample_geometry(
                engine,
                micro_batch,
                sample_idx,
                gen_cfg,
                allow_sample_clip_override=allow_sample_clip_override,
            )
            sample_refs = refs_list[sample_idx]
            seq = Magi2Sequence(gen_cfg, grid=grid, audio_len=audio_len, text=text, refs=sample_refs, device=device)

            neg_seq = None
            if guidance_scale != 1.0 and neg_embeds is not None:
                neg_text = _extract_valid_text(neg_embeds, neg_mask, sample_idx).to(device=device)
                neg_seq = Magi2Sequence(
                    gen_cfg, grid=grid, audio_len=audio_len, text=neg_text, refs=sample_refs, device=device
                )

            critic_seed = _derive_seed(seed_base, "critic_rollout", rank, update_index, micro_idx, sample_idx)
            step_seed = _derive_seed(seed_base, "k_idx", update_index, micro_idx, sample_idx)
            k_idx = _select_backward_step(step_sampling, num_steps, step_seed)

            cur_v, cur_a, t_k_v, t_k_a = _simulate_prefix_no_grad(
                engine,
                seq,
                schedule,
                grid=grid,
                audio_len=audio_len,
                gen_cfg=gen_cfg,
                k_idx=k_idx,
                sample_seed=critic_seed,
                video_stream="critic_video",
                audio_stream="critic_audio",
                device=device,
            )
            v_last_v, v_last_a = seq.forward(engine.module, cur_v, t_k_v, cur_a, t_k_a)
            prepared.append(
                {
                    "seq": seq,
                    "neg_seq": neg_seq,
                    "grid": grid,
                    "audio_len": audio_len,
                    "k_idx": k_idx,
                    "x0_det_v": velocity_to_x0(cur_v, v_last_v, t_k_v),
                    "x0_det_a": velocity_to_x0(cur_a, v_last_a, t_k_a),
                    "sample_idx": sample_idx,
                    "is_r2v": bool(sample_refs is not None and sample_refs.has_refs),
                    "ref_digest": ref_digests[sample_idx],
                }
            )
    return prepared


def _sample_score_pair_from_x0(
    x0_v: torch.Tensor,
    x0_a: torch.Tensor,
    *,
    score_cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator("cpu").manual_seed(_derive_seed(seed, "t"))
    t_v_batch, t_a_batch = sample_score_timesteps(
        1,
        mode=score_cfg["mode"],
        teacher_steps=score_cfg["teacher_steps"],
        video_shift=score_cfg["video_shift"],
        audio_shift=score_cfg["audio_shift"],
        sigma_min=score_cfg["sigma_min"],
        sigma_max=score_cfg["sigma_max"],
        generator=gen,
        device=device,
    )
    t_v, t_a = t_v_batch[0], t_a_batch[0]
    x0_vf = x0_v.detach().float()
    x0_af = x0_a.detach().float()
    eps_v = sample_noise(tuple(x0_vf.shape), seed=seed, stream="score_video", device=device)
    eps_a = sample_noise(tuple(x0_af.shape), seed=seed, stream="score_audio", device=device)
    return t_v, t_a, eps_v, eps_a, (1.0 - t_v) * x0_vf + t_v * eps_v, (1.0 - t_a) * x0_af + t_a * eps_a


def _record_metrics(metrics: dict[str, list[float]], raw_metrics: dict[str, Any]) -> None:
    for key, value in raw_metrics.items():
        if isinstance(value, Metric):
            metrics[key].append(float(value.aggregate()))
        elif isinstance(value, torch.Tensor):
            metrics[key].append(float(value.detach().item()))
        else:
            metrics[key].append(float(value))


def _fake_phase(
    engine: Any,
    samples: list[dict[str, Any]],
    loss_function: Callable,
    metrics: dict[str, list[float]],
    *,
    total_samples: int,
    score_cfg: dict[str, Any],
    seed_base: int,
    rank: int,
    update_index: int,
    fake_step: int,
    micro_idx: int,
    device: torch.device,
) -> None:
    sp_size = engine.ulysses_sequence_parallel_size
    with engine.use_adapter("fake"):
        for sample in samples:
            seed = _derive_seed(seed_base, "fake", rank, update_index, fake_step, micro_idx, sample["sample_idx"])
            t_v, t_a, eps_v, eps_a, x_t_v, x_t_a = _sample_score_pair_from_x0(
                sample["x0_det_v"],
                sample["x0_det_a"],
                score_cfg=score_cfg,
                seed=seed,
                device=device,
            )
            v_pred_v, v_pred_a = sample["seq"].forward(
                engine.module, x_t_v, float(t_v.item()), x_t_a, float(t_a.item())
            )
            loss_data = tu.get_tensordict({})
            tu.assign_non_tensor(
                loss_data,
                dmd_stage="fake_score",
                gradient_accumulation_steps=total_samples,
                sp_size=sp_size,
            )
            loss_fake, fake_metrics = loss_function(
                model_output={
                    "noise_pred": (v_pred_v.unsqueeze(0), v_pred_a.unsqueeze(0)),
                    "noise": (eps_v.unsqueeze(0), eps_a.unsqueeze(0)),
                    "generated_x0": (
                        sample["x0_det_v"].detach().unsqueeze(0),
                        sample["x0_det_a"].detach().unsqueeze(0),
                    ),
                },
                data=loss_data,
                dp_group=engine.get_data_parallel_group(),
            )
            _ensure_finite_loss(loss_fake, engine, "MAGI-2 fake-score loss is non-finite.")
            loss_fake.backward()
            _record_metrics(metrics, fake_metrics)


def _teacher_endpoints(
    engine: Any,
    sample: dict[str, Any],
    x_t_v: torch.Tensor,
    t_v: float,
    x_t_a: torch.Tensor,
    t_a: float,
    guidance_scale: float,
    cfg_norm: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad(), engine.disable_adapter():
        v_teacher_v, v_teacher_a = sample["seq"].forward(engine.module, x_t_v, t_v, x_t_a, t_a)
        if guidance_scale != 1.0:
            neg_seq = sample["neg_seq"]
            if neg_seq is None:
                raise ValueError("MAGI-2 teacher CFG requires negative prompt embeddings.")
            v_uncond_v, v_uncond_a = neg_seq.forward(engine.module, x_t_v, t_v, x_t_a, t_a)
            v_teacher_v = _apply_video_cfg(v_teacher_v, v_uncond_v, guidance_scale, cfg_norm)
            v_teacher_a = standard_cfg(v_teacher_a, v_uncond_a, guidance_scale, cfg_norm=cfg_norm)
        return velocity_to_x0(x_t_v, v_teacher_v, t_v), velocity_to_x0(x_t_a, v_teacher_a, t_a)


def _student_phase(
    engine: Any,
    samples: list[dict[str, Any]],
    loss_function: Callable,
    metrics: dict[str, list[float]],
    *,
    schedule: Magi2EulerSchedule,
    gen_cfg: Magi2GenerationConfig,
    total_samples: int,
    score_cfg: dict[str, Any],
    guidance_scale: float,
    cfg_norm: str,
    norm_eps: float,
    seed_base: int,
    rank: int,
    update_index: int,
    micro_idx: int,
    device: torch.device,
    phase_timings: dict[str, float] | None = None,
) -> None:
    sp_size = engine.ulysses_sequence_parallel_size
    for sample in samples:
        # Re-simulate a fresh student trajectory with independent noise (RFC #1256 §2.3);
        # earlier k-1 steps stay no_grad and only the selected k-th step keeps gradients.
        student_rollout_seed = _derive_seed(
            seed_base, "student_rollout", rank, update_index, micro_idx, sample["sample_idx"]
        )
        t_resim0 = time.perf_counter()
        cur_v, cur_a, t_k_v, t_k_a = _simulate_prefix_no_grad(
            engine,
            sample["seq"],
            schedule,
            grid=sample["grid"],
            audio_len=sample["audio_len"],
            gen_cfg=gen_cfg,
            k_idx=sample["k_idx"],
            sample_seed=student_rollout_seed,
            video_stream="student_video",
            audio_stream="student_audio",
            device=device,
        )
        if phase_timings is not None:
            phase_timings["dmd_student_resim_s"] = phase_timings.get("dmd_student_resim_s", 0.0) + (
                time.perf_counter() - t_resim0
            )

        with engine.use_adapter("default"):
            v_student_v, v_student_a = sample["seq"].forward(engine.module, cur_v, t_k_v, cur_a, t_k_a)
            student_x0_v = velocity_to_x0(cur_v, v_student_v, t_k_v)
            student_x0_a = velocity_to_x0(cur_a, v_student_a, t_k_a)

        # Evaluate frozen teacher and fake on the SAME detached noisy inputs derived from fresh student x_g.
        score_seed = _derive_seed(seed_base, "student_score", rank, update_index, micro_idx, sample["sample_idx"])
        t_v, t_a, _, _, x_t_v, x_t_a = _sample_score_pair_from_x0(
            student_x0_v,
            student_x0_a,
            score_cfg=score_cfg,
            seed=score_seed,
            device=device,
        )
        t_v_scalar, t_a_scalar = float(t_v.item()), float(t_a.item())

        t_teach0 = time.perf_counter()
        teacher_x0_v, teacher_x0_a = _teacher_endpoints(
            engine, sample, x_t_v, t_v_scalar, x_t_a, t_a_scalar, guidance_scale, cfg_norm
        )
        if phase_timings is not None:
            phase_timings["dmd_teacher_s"] = phase_timings.get("dmd_teacher_s", 0.0) + (
                time.perf_counter() - t_teach0
            )
        with torch.no_grad(), engine.use_adapter("fake"):
            v_fake_v, v_fake_a = sample["seq"].forward(engine.module, x_t_v, t_v_scalar, x_t_a, t_a_scalar)
            fake_x0_v = velocity_to_x0(x_t_v, v_fake_v, t_v_scalar)
            fake_x0_a = velocity_to_x0(x_t_a, v_fake_a, t_a_scalar)

        with engine.use_adapter("default"):
            loss_data = tu.get_tensordict({})
            tu.assign_non_tensor(
                loss_data,
                dmd_stage="student",
                dmd_normalization_epsilon=norm_eps,
                gradient_accumulation_steps=total_samples,
                sp_size=sp_size,
            )
            loss_student, student_metrics = loss_function(
                model_output={
                    "generated_x0": (student_x0_v.unsqueeze(0), student_x0_a.unsqueeze(0)),
                    "teacher_x0": (teacher_x0_v.unsqueeze(0), teacher_x0_a.unsqueeze(0)),
                    "fake_x0": (fake_x0_v.unsqueeze(0), fake_x0_a.unsqueeze(0)),
                },
                data=loss_data,
                dp_group=engine.get_data_parallel_group(),
            )
            _ensure_finite_loss(loss_student, engine, "MAGI-2 student distillation loss is non-finite.")
            loss_student.backward()
        _record_metrics(metrics, student_metrics)


def after_optimizer_step(engine: Any, data: TensorDict) -> None:
    """Apply EMA update from 'default' to 'ema' adapter once update_index reaches ema_start_step."""
    decay = tu.get_non_tensor_data(data, "dmd_ema_decay", default=None)
    if decay is None or float(decay) <= 0.0:
        return
    if "ema" not in tuple(engine.model_config.get("policy_state_adapters", ())):
        raise ValueError("dmd.ema_decay > 0 requires the 'ema' policy-state adapter.")
    update_index = int(tu.get_non_tensor_data(data, "dmd_update_index", default=0))
    ema_start_step = int(tu.get_non_tensor_data(data, "dmd_ema_start_step", default=0))
    if update_index < ema_start_step:
        return
    if ema_start_step > 0 and update_index == ema_start_step:
        engine.copy_adapter(source="default", target="ema")
    else:
        engine.ema_update_adapter("default", "ema", float(decay))


def _extract_update_settings(data: TensorDict) -> dict[str, Any]:
    raw_mode = str(_required_dmd(data, "dmd_score_timestep_mode"))
    teacher_steps = int(_required_dmd(data, "dmd_teacher_num_inference_steps"))
    if raw_mode == "discrete":
        discrete_steps = int(tu.get_non_tensor_data(data, "dmd_score_discrete_steps", default=0))
        score_mode = "teacher_grid"
        if discrete_steps >= 2:
            teacher_steps = discrete_steps
    else:
        score_mode = raw_mode
    video_shift = float(_required_dmd(data, "dmd_video_timestep_shift"))
    audio_shift = float(_required_dmd(data, "dmd_audio_timestep_shift"))
    return {
        "fake_update_ratio": int(_required_dmd(data, "dmd_fake_update_ratio")),
        "clip_grad": float(_required_dmd(data, "dmd_max_grad_norm")),
        "guidance_scale": float(_required_dmd(data, "dmd_teacher_guidance_scale")),
        "cfg_norm": str(tu.get_non_tensor_data(data, "dmd_cfg_norm", default="none")),
        "norm_eps": float(tu.get_non_tensor_data(data, "dmd_normalization_epsilon", default=1e-6)),
        "video_shift": video_shift,
        "audio_shift": audio_shift,
        "sim_steps": int(_required_dmd(data, "dmd_backward_sim_steps")),
        "step_sampling": str(_required_dmd(data, "dmd_backward_sim_step_sampling")),
        "seed_base": int(_required_dmd(data, "dmd_seed")),
        "update_index": int(_required_dmd(data, "dmd_update_index")),
        "allow_sample_clip_override": bool(
            tu.get_non_tensor_data(data, "dmd_allow_sample_clip_override", default=False)
        ),
        "score_cfg": {
            "mode": score_mode,
            "teacher_steps": teacher_steps,
            "video_shift": video_shift,
            "audio_shift": audio_shift,
            "sigma_min": float(tu.get_non_tensor_data(data, "dmd_score_sigma_min", default=0.02)),
            "sigma_max": float(tu.get_non_tensor_data(data, "dmd_score_sigma_max", default=0.98)),
        },
    }


def run_actor_update(
    engine: Any,
    data: TensorDict,
    loss_function: Callable,
    forward_only: bool = False,
) -> dict[str, Any]:
    """Run one MAGI-2 unprojected DMD2 cycle: R critic steps -> fresh student re-sim & step."""
    if forward_only:
        raise NotImplementedError("Offline MAGI-2 DMD2 runs validation offline on exported checkpoints.")
    _assert_no_active_dropout(engine.module)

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

    cfg = _extract_update_settings(data)
    override_cfg = getattr(engine.model_config, "override_config", None) or {}
    allow_clip_override = cfg["allow_sample_clip_override"] or bool(
        override_cfg.get("allow_sample_clip_override", False) if isinstance(override_cfg, dict) else False
    )

    rank = engine.get_data_parallel_rank()
    gen_cfg = _resolve_gen_config(engine)
    schedule = Magi2EulerSchedule.create(
        steps=cfg["sim_steps"], video_shift=cfg["video_shift"], audio_shift=cfg["audio_shift"], device=device
    )

    is_cuda = device.type == "cuda" and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    phase_timings: dict[str, float] = {
        "dmd_text_enc_s": 0.0,
        "dmd_fake_s": 0.0,
        "dmd_student_s": 0.0,
        "dmd_student_resim_s": 0.0,
        "dmd_teacher_s": 0.0,
    }

    _t_prep0 = time.perf_counter()
    prepared_per_mb = [
        _prepare_microbatch(
            engine,
            mb,
            schedule=schedule,
            step_sampling=cfg["step_sampling"],
            guidance_scale=cfg["guidance_scale"],
            gen_cfg=gen_cfg,
            seed_base=cfg["seed_base"],
            rank=rank,
            update_index=cfg["update_index"],
            micro_idx=micro_idx,
            device=device,
            allow_sample_clip_override=allow_clip_override,
            phase_timings=phase_timings,
        )
        for micro_idx, mb in enumerate(micro_batches)
    ]
    prep_s = time.perf_counter() - _t_prep0
    if rank == 0 and is_cuda:
        print(
            f"[DMD2] update={cfg['update_index']} prepare_mb done in {prep_s:.1f}s "
            f"(text_enc={phase_timings['dmd_text_enc_s']:.1f}s) "
            f"hbm_alloc={torch.cuda.memory_allocated(device) / 1024**3:.1f}GiB "
            f"peak={torch.cuda.max_memory_allocated(device) / 1024**3:.1f}GiB",
            flush=True,
        )
    total_samples = sum(len(samples) for samples in prepared_per_mb)
    metrics: dict[str, list[float]] = defaultdict(list)
    r2v_samples = sum(1 for samples in prepared_per_mb for s in samples if s.get("is_r2v"))
    if r2v_samples:
        metrics["r2v/batch_r2v_samples"].append(float(r2v_samples))
        metrics["r2v/batch_t2va_samples"].append(float(total_samples - r2v_samples))

    for fake_step in range(cfg["fake_update_ratio"]):
        _t_f0 = time.perf_counter()
        for micro_idx, samples in enumerate(prepared_per_mb):
            _fake_phase(
                engine,
                samples,
                loss_function,
                metrics,
                total_samples=total_samples,
                score_cfg=cfg["score_cfg"],
                seed_base=cfg["seed_base"],
                rank=rank,
                update_index=cfg["update_index"],
                fake_step=fake_step,
                micro_idx=micro_idx,
                device=device,
            )
        fake_gn = float(engine.aux_optimizer_step("fake", cfg["clip_grad"]))
        fake_dt = time.perf_counter() - _t_f0
        phase_timings["dmd_fake_s"] += fake_dt
        metrics["fake_score/grad_norm"].append(fake_gn)
        if rank == 0 and is_cuda:
            print(
                f"[DMD2] update={cfg['update_index']} fake_step={fake_step+1}/{cfg['fake_update_ratio']} "
                f"in {fake_dt:.1f}s fake_gn={fake_gn:.4f} "
                f"peak={torch.cuda.max_memory_allocated(device)/1024**3:.1f}GiB",
                flush=True,
            )

    _t_s0 = time.perf_counter()
    for micro_idx, samples in enumerate(prepared_per_mb):
        _student_phase(
            engine,
            samples,
            loss_function,
            metrics,
            schedule=schedule,
            gen_cfg=gen_cfg,
            total_samples=total_samples,
            score_cfg=cfg["score_cfg"],
            guidance_scale=cfg["guidance_scale"],
            cfg_norm=cfg["cfg_norm"],
            norm_eps=cfg["norm_eps"],
            seed_base=cfg["seed_base"],
            rank=rank,
            update_index=cfg["update_index"],
            micro_idx=micro_idx,
            device=device,
            phase_timings=phase_timings,
        )
    phase_timings["dmd_student_s"] = time.perf_counter() - _t_s0
    peak_alloc_gib = float(torch.cuda.max_memory_allocated(device) / (1024**3)) if is_cuda else 0.0
    peak_resv_gib = float(torch.cuda.max_memory_reserved(device) / (1024**3)) if is_cuda else 0.0
    metrics["timing/dmd_text_enc_s"].append(float(phase_timings["dmd_text_enc_s"]))
    metrics["timing/dmd_fake_s"].append(float(phase_timings["dmd_fake_s"]))
    metrics["timing/dmd_student_s"].append(float(phase_timings["dmd_student_s"]))
    metrics["timing/dmd_student_resim_s"].append(float(phase_timings["dmd_student_resim_s"]))
    metrics["timing/dmd_teacher_s"].append(float(phase_timings["dmd_teacher_s"]))
    metrics["perf/hbm_peak_alloc_gib"].append(peak_alloc_gib)
    metrics["perf/hbm_peak_reserved_gib"].append(peak_resv_gib)
    if rank == 0 and is_cuda:
        print(
            f"[DMD2] update={cfg['update_index']} student_phase done in {phase_timings['dmd_student_s']:.1f}s "
            f"(resim={phase_timings['dmd_student_resim_s']:.1f}s teacher={phase_timings['dmd_teacher_s']:.1f}s) "
            f"fake_total={phase_timings['dmd_fake_s']:.1f}s "
            f"peak_alloc={peak_alloc_gib:.2f}GiB peak_resv={peak_resv_gib:.2f}GiB",
            flush=True,
        )

    enc = getattr(engine, "_magi2_text_encoder", None)
    if enc is not None and hasattr(enc, "encode_calls"):
        metrics["text_encoder/encode_calls"].append(float(enc.encode_calls))
        metrics["text_encoder/encode_time_s"].append(float(enc.total_encode_seconds))

    metrics_out = {name: list(values) for name, values in metrics.items() if values}
    losses = [float(value) for value in metrics_out.get("dmd/loss", [0.0])]
    return {"loss": losses, "metrics": metrics_out, "model_output": None}
