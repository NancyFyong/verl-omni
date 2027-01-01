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
"""Outer-checkpoint-replay selective recomputation for MAGI-2 (B1/B2/B3).

Retains exact routed-expert chunk outputs and/or FlashAttention (out, lse) ONLY
between a layer's outer checkpoint forward and that SAME layer's outer checkpoint
replay inside backward. Never reuses tensors across steps, samples, or roles.
Inner checkpoints and backward kernels still compute exact dX and LoRA gradients.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass

import torch

VALID_MODES = ("none", "experts", "flash", "both")

_TLS = threading.local()


@dataclass(frozen=True)
class SelectiveRecomputeConfig:
    """Resolved per-forward selective recomputation policy."""

    mode: str = "none"
    expert_layers: frozenset[int] | None = None  # None means all eligible MoE layers when mode enables experts
    flash_layers: frozenset[int] | None = None  # None means all eligible layers when mode enables flash

    @property
    def enabled(self) -> bool:
        return self.mode != "none"

    def wants_experts(self, layer_idx: int, moe_rank: int | None) -> bool:
        if self.mode not in ("experts", "both") or moe_rank is None:
            return False
        if self.expert_layers is None:
            return True
        return layer_idx in self.expert_layers

    def wants_flash(self, layer_idx: int) -> bool:
        if self.mode not in ("flash", "both"):
            return False
        if self.flash_layers is None:
            return True
        return layer_idx in self.flash_layers


def _parse_layer_spec(
    spec: str, *, use_moe_rank: bool, num_eligible: int, explicit_indices: list[int]
) -> frozenset[int] | None:
    raw = (spec or "all").strip().lower()
    if raw in ("", "all", "-1"):
        return None
    if "," in raw:
        indices = frozenset(int(tok.strip()) for tok in raw.split(",") if tok.strip())
        if any(i < 0 for i in indices):
            raise ValueError(f"Selective recompute layer indices must be non-negative, got {spec!r}")
        return indices
    count = int(raw)
    if count < 0:
        raise ValueError(f"Selective recompute layer count must be >= 0 or 'all', got {spec!r}")
    if count == 0:
        return frozenset()
    if use_moe_rank:
        # Select the first `count` eligible MoE layers by their actual layer indices.
        return frozenset(explicit_indices[:count])
    return frozenset(range(min(count, num_eligible)))


def resolve_selective_recompute_config(
    *,
    num_layers: int,
    moe_layer_indices: list[int],
) -> SelectiveRecomputeConfig:
    """Parse ``MAGI2_SELECTIVE_RECOMPUTE`` and layer-budget env vars."""
    mode = os.environ.get("MAGI2_SELECTIVE_RECOMPUTE", "none").strip().lower() or "none"
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid MAGI2_SELECTIVE_RECOMPUTE={mode!r}; expected one of {VALID_MODES}.")
    if mode == "none":
        return SelectiveRecomputeConfig(mode="none")

    base_spec = os.environ.get("MAGI2_SELECTIVE_RECOMPUTE_LAYERS", "all")
    exp_spec = os.environ.get("MAGI2_SELECTIVE_RECOMPUTE_EXPERT_LAYERS", base_spec)
    fla_spec = os.environ.get("MAGI2_SELECTIVE_RECOMPUTE_FLASH_LAYERS", base_spec)

    expert_layers = (
        _parse_layer_spec(
            exp_spec, use_moe_rank=True, num_eligible=len(moe_layer_indices), explicit_indices=moe_layer_indices
        )
        if mode in ("experts", "both")
        else frozenset()
    )
    flash_layers = (
        _parse_layer_spec(
            fla_spec, use_moe_rank=False, num_eligible=num_layers, explicit_indices=list(range(num_layers))
        )
        if mode in ("flash", "both")
        else frozenset()
    )
    return SelectiveRecomputeConfig(mode=mode, expert_layers=expert_layers, flash_layers=flash_layers)


class OuterReplayCache:
    """Per-layer FIFO stash active strictly between outer forward and outer replay."""

    def __init__(self, *, layer_idx: int, cache_experts: bool, cache_flash: bool) -> None:
        self.layer_idx = layer_idx
        self.cache_experts = bool(cache_experts)
        self.cache_flash = bool(cache_flash)
        self.experts_q: deque[torch.Tensor] = deque()
        self.flash_q: deque[tuple[torch.Tensor, torch.Tensor]] = deque()
        self.expert_stores = 0
        self.expert_replays = 0
        self.flash_stores = 0
        self.flash_replays = 0
        self.held_bytes = 0

    def _storage_bytes(self, *tensors: torch.Tensor) -> int:
        return sum(int(t.untyped_storage().nbytes()) for t in tensors)

    def store_expert(self, out: torch.Tensor) -> None:
        saved = out.detach().requires_grad_(out.requires_grad)
        self.experts_q.append(saved)
        self.expert_stores += 1
        self.held_bytes += self._storage_bytes(saved)

    def pop_expert(self) -> torch.Tensor:
        if not self.experts_q:
            raise RuntimeError(
                f"OuterReplayCache(layer={self.layer_idx}) expert queue underflow during outer replay "
                f"(stores={self.expert_stores}, replays={self.expert_replays})."
            )
        self.expert_replays += 1
        return self.experts_q.popleft()

    def store_flash(self, out: torch.Tensor, lse: torch.Tensor) -> None:
        saved_out = out.detach().requires_grad_(out.requires_grad)
        saved_lse = lse.detach().requires_grad_(lse.requires_grad)
        self.flash_q.append((saved_out, saved_lse))
        self.flash_stores += 1
        self.held_bytes += self._storage_bytes(saved_out, saved_lse)

    def pop_flash(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.flash_q:
            raise RuntimeError(
                f"OuterReplayCache(layer={self.layer_idx}) flash queue underflow during outer replay "
                f"(stores={self.flash_stores}, replays={self.flash_replays})."
            )
        self.flash_replays += 1
        return self.flash_q.popleft()

    def assert_drained(self) -> None:
        if self.experts_q or self.expert_stores != self.expert_replays:
            raise RuntimeError(
                f"OuterReplayCache(layer={self.layer_idx}) expert mismatch after outer replay: "
                f"stores={self.expert_stores}, replays={self.expert_replays}, leftover={len(self.experts_q)}."
            )
        if self.flash_q or self.flash_stores != self.flash_replays:
            raise RuntimeError(
                f"OuterReplayCache(layer={self.layer_idx}) flash mismatch after outer replay: "
                f"stores={self.flash_stores}, replays={self.flash_replays}, leftover={len(self.flash_q)}."
            )

    @contextmanager
    def stage(self, *, replay: bool):
        prev_cache = getattr(_TLS, "cache", None)
        prev_replay = getattr(_TLS, "replay", False)
        _TLS.cache = self
        _TLS.replay = bool(replay)
        try:
            yield
        finally:
            _TLS.cache = prev_cache
            _TLS.replay = prev_replay
            if replay:
                try:
                    self.assert_drained()
                finally:
                    self.experts_q.clear()
                    self.flash_q.clear()

    def context_fn(self):
        return self.stage(replay=False), self.stage(replay=True)


def get_active_replay_state() -> tuple[OuterReplayCache | None, bool]:
    return getattr(_TLS, "cache", None), bool(getattr(_TLS, "replay", False))


def maybe_pop_expert_output() -> torch.Tensor | None:
    cache, replay = get_active_replay_state()
    if cache is not None and replay and cache.cache_experts:
        return cache.pop_expert()
    return None


def maybe_store_expert_output(out: torch.Tensor) -> None:
    cache, replay = get_active_replay_state()
    if cache is not None and not replay and cache.cache_experts:
        cache.store_expert(out)


def maybe_pop_flash_output() -> tuple[torch.Tensor, torch.Tensor] | None:
    cache, replay = get_active_replay_state()
    if cache is not None and replay and cache.cache_flash:
        return cache.pop_flash()
    return None


def maybe_store_flash_output(out: torch.Tensor, lse: torch.Tensor) -> None:
    cache, replay = get_active_replay_state()
    if cache is not None and not replay and cache.cache_flash:
        cache.store_flash(out, lse)
