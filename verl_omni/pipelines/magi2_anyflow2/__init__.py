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
"""MAGI-2 AnyFlow 2.0 continuous-time DTR distillation pipeline."""

from .diffusers_training_adapter import Magi2AnyFlow2
from .export import export_magi2_anyflow2_for_vllm, load_readouts, save_readouts
from .readout import RAW_GRID, SHIFTS, Magi2Readout, ReadoutSpec, basis_coefficients

__all__ = [
    "ANYFLOW_STATE_VERSION",
    "RAW_GRID",
    "SHIFTS",
    "AnyFlowActorState",
    "AnyFlowCarrySlot",
    "DTRInterval",
    "Magi2AnyFlow2",
    "Magi2Readout",
    "ReadoutSpec",
    "basis_coefficients",
    "export_magi2_anyflow2_for_vllm",
    "load_readouts",
    "power_ema_decay",
    "power_ema_exponent",
    "save_readouts",
    "velocity_to_score",
]


def __getattr__(name: str):
    if name in {"DTRInterval", "velocity_to_score"}:
        from . import dtr

        return getattr(dtr, name)
    if name in {
        "ANYFLOW_STATE_VERSION",
        "AnyFlowActorState",
        "AnyFlowCarrySlot",
        "power_ema_decay",
        "power_ema_exponent",
    }:
        from . import actor_update

        return getattr(actor_update, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
