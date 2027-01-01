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

"""Offline only: one dedicated, serial Stage 1 MAGI-2 transformer, already on the intended backbone."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.func import functional_call

from verl_omni.pipelines.magi2_anyflow2 import (
    RAW_GRID,
    SHIFTS,
    ReadoutSpec,
    load_readouts,
)

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.magi2.data_proxy import Magi2Sequence
    from vllm_omni.diffusion.models.magi2.modeling import Magi2Transformer


class _Interval:
    def __init__(self, transformer: Magi2Transformer, weights: dict[str, torch.Tensor]) -> None:
        self.model = transformer
        self.prepare_metadata = transformer.prepare_metadata
        self.weights = weights

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        return functional_call(self.model, self.weights, args, kwargs, tie_weights=False)


def bind_four_steps(
    transformer: Magi2Transformer, path: Path, spec: ReadoutSpec, *, base_id: str, revision: str
) -> tuple[_Interval, ...]:
    """Bind an already exported readout without merging it twice. Never share this worker with other requests."""
    if transformer.training:
        raise ValueError("Use an eval-mode transformer on a dedicated worker.")
    names = ("post_adapter.final_linear_video.weight", "post_adapter.final_linear_audio.weight")
    original = tuple(transformer.get_parameter(name) for name in names)
    if any(w.dtype != torch.float32 or w.device != original[0].device for w in original):
        raise ValueError("The original final projections must be colocated FP32 tensors.")
    heads = load_readouts(path, tuple(w.detach().cpu() for w in original), spec, base_id=base_id, revision=revision)
    heads = tuple(h.to(original[0].device) for h in heads)
    return tuple(
        _Interval(transformer, {name: head[i] for name, head in zip(names, heads, strict=True)})
        for i in range(len(RAW_GRID) - 1)
    )


@torch.no_grad()
def run_four_steps(
    sequence: Magi2Sequence, steps: tuple[_Interval, ...], video: torch.Tensor, audio: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance video [48, T, H, W] and audio [A, 64] latents using the native Euler schedule."""
    from vllm_omni.diffusion.models.magi2.sampler import Magi2EulerSchedule

    if len(steps) != 4 or (sequence.cfg.shift, sequence.cfg.audio_shift) != SHIFTS:
        raise ValueError("Expected four intervals and the exported video/audio shifts.")
    schedule = Magi2EulerSchedule.create(len(steps), *SHIFTS, video.device)
    for i, model in enumerate(steps):
        video, audio = schedule.advance(partial(sequence.forward, model), i, video, audio, first_frame=None)
    return video, audio
