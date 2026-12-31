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
"""MAGI-2 training adapter for offline continuous-time AnyFlow 2.0 (DTR) distillation."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from typing import Optional

import torch
from diffusers import ModelMixin, SchedulerMixin
from tensordict import TensorDict
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from verl_omni.models.magi2.transformer import Magi2ForTraining
from verl_omni.pipelines.magi2_dmd2.diffusers_training_adapter import (
    Magi2DMD2,
    _init_sharded_lora_weights,
    resolve_magi2_architecture,
    resolve_magi2_index_path,
)
from verl_omni.pipelines.magi2_dmd2.sampler import Magi2Scheduler
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.tools.fsdp2_shard_loading import FSDP2LoadPlan, load_indexed_safetensors
from verl_omni.workers.config.diffusion.model import DiffusionModelConfig

from .readout import ReadoutSpec

__all__ = ["Magi2AnyFlow2"]


def _anyflow_checkpoint_destinations(module: nn.Module) -> dict[str, torch.Tensor]:
    destinations: dict[str, torch.Tensor] = {}
    for key, tensor in module.state_dict().items():
        if ".lora_" in key or key.startswith("lora_") or ".anyflow_readouts." in key or "anyflow_readouts." in key:
            continue
        clean = key.replace("_fsdp_wrapped_module.", "").replace(".base_layer.", ".")
        destinations[clean] = tensor
    return destinations


def _init_sharded_anyflow_readouts(module: nn.Module, mesh: DeviceMesh, seed: int) -> None:
    """Deterministically initialize sharded AnyFlow readout factors (Kaiming a, zero b, ema=default)."""
    base = getattr(module, "_fsdp_wrapped_module", module)
    readouts = getattr(base.post_adapter, "anyflow_readouts", None)
    if readouts is None:
        return
    with torch.no_grad():
        for role in sorted(readouts.keys()):
            if role == "ema":
                continue
            for mod_name in ("video", "audio"):
                head = readouts[role][mod_name]
                # Zero b
                b_local = head.b.to_local() if isinstance(head.b, DTensor) else head.b
                b_local.zero_()
                # Kaiming uniform a (matching Magi2Readout.__init__)
                digest = hashlib.sha256(f"{seed}:anyflow_a:{role}:{mod_name}".encode()).digest()
                gen = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
                full = torch.empty(tuple(head.a.shape), dtype=torch.float32, device="cpu")
                nn.init.kaiming_uniform_(full, a=math.sqrt(5), generator=gen)
                if isinstance(head.a, DTensor):
                    local = head.a.to_local()
                    local_shape, offset = compute_local_shape_and_global_offset(head.a.shape, mesh, head.a.placements)
                    if local.numel():
                        row_start = offset[0] if offset else 0
                        local.copy_(
                            full[row_start : row_start + local_shape[0]].to(dtype=local.dtype, device=local.device)
                        )
                else:
                    head.a.copy_(full.to(dtype=head.a.dtype, device=head.a.device))

        if "ema" in readouts and "default" in readouts:
            for mod_name in ("video", "audio"):
                for attr in ("a", "b"):
                    sp = getattr(readouts["default"][mod_name], attr)
                    dp = getattr(readouts["ema"][mod_name], attr)
                    sl = sp.to_local() if isinstance(sp, DTensor) else sp
                    dl = dp.to_local() if isinstance(dp, DTensor) else dp
                    dl.copy_(sl)


@DiffusionModelBase.register("Magi2ForTraining", algorithm="anyflow2")
class Magi2AnyFlow2(DiffusionModelBase):
    """Training adapter pairing ``Magi2ForTraining`` + 128-basis dual readouts with offline AnyFlow 2.0."""

    @classmethod
    def fsdp2_load_plan(cls, model_config: DiffusionModelConfig) -> FSDP2LoadPlan:
        local_path = getattr(model_config, "local_path", None) or model_config.path
        index_path = resolve_magi2_index_path(local_path)
        architecture = resolve_magi2_architecture(model_config)
        override_cfg = getattr(model_config, "override_config", None) or {}
        is_override_map = isinstance(override_cfg, Mapping)
        num_basis = int(override_cfg.get("anyflow_num_basis", 128)) if is_override_map else 128
        readout_rank = int(override_cfg.get("anyflow_readout_rank", 32)) if is_override_map else 32
        readout_alpha = float(override_cfg.get("anyflow_readout_alpha", 64.0)) if is_override_map else 64.0
        adapters = tuple(
            getattr(model_config, "policy_state_adapters", ("default", "fake", "ema")) or ("default", "fake", "ema")
        )
        spec = ReadoutSpec(
            width=architecture.hidden * architecture.streams,
            rank=readout_rank,
            alpha=readout_alpha,
            num_basis=num_basis,
        )

        def _build_module(_torch_dtype: torch.dtype) -> nn.Module:
            model = Magi2ForTraining(architecture)
            model.attach_anyflow_readouts(spec, adapter_names=adapters)
            return model

        def _load_local_state(module: nn.Module, mesh: DeviceMesh, seed: int) -> None:
            destinations = _anyflow_checkpoint_destinations(module)
            load_indexed_safetensors(index_path, destinations, mesh)
            base_module = getattr(module, "_fsdp_wrapped_module", module)
            if hasattr(base_module, "reset_buffers"):
                base_module.reset_buffers()
            _init_sharded_lora_weights(module, mesh, seed)
            _init_sharded_anyflow_readouts(module, mesh, seed)

        return FSDP2LoadPlan(build_module=_build_module, load_local_state=_load_local_state)

    @classmethod
    def validate_lora_config(cls, model_config: DiffusionModelConfig) -> None:
        Magi2DMD2.validate_lora_config(model_config)

    @classmethod
    def build_scheduler(cls, model_config: DiffusionModelConfig) -> SchedulerMixin:
        pipeline = getattr(model_config, "pipeline", None)
        num_steps = int(getattr(pipeline, "num_inference_steps", 4) or 4)
        return Magi2Scheduler(num_inference_steps=num_steps)

    @classmethod
    def set_timesteps(cls, scheduler: SchedulerMixin, model_config: DiffusionModelConfig, device: str):
        Magi2DMD2.set_timesteps(scheduler, model_config, device)

    @classmethod
    def configure_optimizers(cls, engine) -> None:
        from .actor_update import configure_optimizers

        configure_optimizers(engine)

    @classmethod
    def forward_backward_batch(cls, engine, data, loss_function, forward_only=False):
        from .actor_update import run_actor_update

        return run_actor_update(engine, data, loss_function, forward_only)

    @classmethod
    def after_optimizer_step(cls, engine, data):
        from .actor_update import after_optimizer_step

        return after_optimizer_step(engine, data)

    @classmethod
    def save_extra_state(cls, engine, local_path: str, global_step: int) -> None:
        from .actor_update import save_extra_state

        save_extra_state(engine, local_path, global_step)

    @classmethod
    def load_extra_state(cls, engine, local_path: str) -> None:
        from .actor_update import load_extra_state

        load_extra_state(engine, local_path)

    @classmethod
    def prepare_model_inputs(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        negative_prompt_embeds: torch.Tensor,
        negative_prompt_embeds_mask: torch.Tensor,
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict, Optional[dict]]:
        raise NotImplementedError("MAGI-2 AnyFlow 2.0 runs through Magi2AnyFlow2.forward_backward_batch.")

    @classmethod
    def forward_and_sample_previous_step(
        cls,
        module: ModelMixin,
        scheduler: SchedulerMixin,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, torch.Tensor],
        negative_model_inputs: Optional[dict[str, torch.Tensor]],
        scheduler_inputs: Optional[TensorDict | dict[str, torch.Tensor]],
        step: int,
    ):
        raise NotImplementedError("MAGI-2 AnyFlow 2.0 runs through Magi2AnyFlow2.forward_backward_batch.")
