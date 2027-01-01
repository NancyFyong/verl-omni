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
"""Clip geometry and differentiable single-stream sequence packing for MAGI-2.

Targets :class:`verl_omni.models.magi2.transformer.Magi2ForTraining` using the
released ``sand-ai/MAGI-2`` layout ``[video, audio, text, ref_audios, ref_images,
ref_videos, pad]`` with unpadded text rows matching ``order.counts[2]`` and
out-of-place tensor ops so autograd flows cleanly through generated video
``[C_v, T, H, W]`` and audio ``[A, C_a]`` while static reference rows remain
untouched at ``t=0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

VIDEO, AUDIO, TEXT = 0, 1, 2
REFERENCE_VIDEO_FPS = 12.5

MAGI2_SIZES_BY_RESOLUTION: dict[str, dict[str, tuple[int, int]]] = {
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}

__all__ = [
    "AUDIO",
    "MAGI2_SIZES_BY_RESOLUTION",
    "REFERENCE_VIDEO_FPS",
    "TEXT",
    "VIDEO",
    "Magi2GenerationConfig",
    "Magi2References",
    "Magi2Sequence",
    "get_coords",
    "rank_workload_metrics",
    "resolve_clip_geometry",
    "sinusoidal_embedding_1d",
    "to_4axis",
    "tokens",
]


@dataclass
class Magi2References:
    """Reference latents for one R2V sample, matching vLLM-Omni ``data_proxy.Magi2References``.

    ``audio_parents[k]`` is the index of the reference video whose soundtrack audio ``k``
    belongs to, or ``-1`` for a standalone reference audio.
    """

    audios: list[torch.Tensor] = field(default_factory=list)  # [T, 64]
    images: list[torch.Tensor] = field(default_factory=list)  # [C, 1, h, w]
    videos: list[torch.Tensor] = field(default_factory=list)  # [C, t, h, w]
    audio_parents: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.audio_parents) != len(self.audios):
            if not self.audio_parents and not self.audios:
                return
            raise ValueError(
                f"Magi2References audio_parents length ({len(self.audio_parents)}) "
                f"must match audios length ({len(self.audios)})."
            )
        for parent in self.audio_parents:
            if parent != -1 and not (0 <= parent < len(self.videos)):
                raise ValueError(f"Magi2References audio_parent {parent} out of range for {len(self.videos)} video(s).")

    @property
    def has_refs(self) -> bool:
        return bool(self.audios or self.images or self.videos)

    def to(self, device: torch.device | str) -> Magi2References:
        return Magi2References(
            audios=[t.detach().to(device=device, dtype=torch.float32) for t in self.audios],
            images=[t.detach().to(device=device, dtype=torch.float32) for t in self.images],
            videos=[t.detach().to(device=device, dtype=torch.float32) for t in self.videos],
            audio_parents=list(self.audio_parents),
        )

    def to_cpu_dict(self) -> dict[str, Any]:
        return {
            "audios": [t.detach().cpu().to(torch.float32).contiguous() for t in self.audios],
            "images": [t.detach().cpu().to(torch.float32).contiguous() for t in self.images],
            "videos": [t.detach().cpu().to(torch.float32).contiguous() for t in self.videos],
            "audio_parents": [int(p) for p in self.audio_parents],
        }

    @classmethod
    def from_cpu_dict(cls, payload: dict[str, Any] | None, device: torch.device | str) -> Magi2References | None:
        if payload is None:
            return None
        refs = cls(
            audios=[t.to(device=device, dtype=torch.float32).detach() for t in payload.get("audios", [])],
            images=[t.to(device=device, dtype=torch.float32).detach() for t in payload.get("images", [])],
            videos=[t.to(device=device, dtype=torch.float32).detach() for t in payload.get("videos", [])],
            audio_parents=[int(p) for p in payload.get("audio_parents", [])],
        )
        return refs if refs.has_refs else None


@dataclass(frozen=True)
class Magi2GenerationConfig:
    """Clip geometry and schedule constants matching ``sand-ai/MAGI-2``."""

    fps: float = 25.0
    video_vae_stride: tuple[int, int, int] = (4, 16, 16)
    video_latent_channels: int = 48
    audio_latent_channels: int = 64
    audio_sample_rate: int = 44_100
    audio_hop_length: int = 1024
    # Sinusoidal diffusion-time prefix dimension from released configs/magi2.json.
    time_channel_dim: int = 64
    # Released configs/magi2.json rounds 44100 / 1024 to three decimals.
    audio_latent_fps: float = 43.066
    time_pos_fps: float = 5.0

    @property
    def latent_row_channels(self) -> int:
        return max(self.video_latent_channels, self.audio_latent_channels)

    @property
    def tail_frames(self) -> int:
        return 1 if self.fps == 25.0 else 0

    def decoded_frames(self, video_latents: int) -> int:
        return 1 + self.video_vae_stride[0] * (video_latents - 1)

    def output_frames(self, video_latents: int) -> int:
        return self.decoded_frames(video_latents) + self.tail_frames

    def latent_lengths(self, seconds: float) -> tuple[int, int]:
        """Return ``(T_video_latents, L_audio_latents)`` for ``seconds``."""
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"MAGI-2 duration must be positive and finite, got {seconds}.")
        frames = seconds * self.fps
        if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6):
            frames = round(frames)
        video_t = max(1, math.ceil((frames - 1 - self.tail_frames) / self.video_vae_stride[0]) + 1)
        clip_seconds = self.output_frames(video_t) / self.fps
        audio_len = max(1, math.ceil(clip_seconds * self.audio_sample_rate / self.audio_hop_length))
        return video_t, audio_len


def resolve_clip_geometry(
    *,
    width: int | None = None,
    height: int | None = None,
    resolution: str = "540p",
    aspect_ratio: str = "16:9",
    seconds: float = 4.0,
    gen_config: Magi2GenerationConfig | None = None,
) -> tuple[tuple[int, int, int], int]:
    """Return ``((T_v, H_v, W_v), audio_len)`` for a MAGI-2 training or evaluation clip."""
    cfg = gen_config or Magi2GenerationConfig()
    if width is None or height is None:
        res = resolution.strip().lower()
        if res not in MAGI2_SIZES_BY_RESOLUTION:
            raise ValueError(
                f"Unsupported resolution {resolution!r}; expected one of {sorted(MAGI2_SIZES_BY_RESOLUTION)}."
            )
        sizes = MAGI2_SIZES_BY_RESOLUTION[res]
        if aspect_ratio not in sizes:
            raise ValueError(f"Unsupported aspect_ratio {aspect_ratio!r} for {res}; expected one of {sorted(sizes)}.")
        width, height = sizes[aspect_ratio]
    if height % cfg.video_vae_stride[1] or width % cfg.video_vae_stride[2]:
        raise ValueError(
            f"Clip height={height}, width={width} must be divisible by video_vae_stride={cfg.video_vae_stride[1:]}."
        )
    video_t, audio_len = cfg.latent_lengths(seconds)
    return (video_t, height // cfg.video_vae_stride[1], width // cfg.video_vae_stride[2]), audio_len


def tokens(latent: torch.Tensor) -> torch.Tensor:
    """Flatten ``[C, T, H, W]`` video latents to ``[T * H * W, C]`` token rows."""
    return latent.flatten(1).transpose(0, 1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """FP32 sinusoidal diffusion-time embedding matching SandAI / vLLM-Omni MAGI-2."""
    pos = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=pos.device) / half)
    args = pos[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def get_coords(
    shape: tuple[int, int, int],
    ref_shape: tuple[int, int, int],
    time_positions: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build ``[T * H * W, 9]`` coordinates ``(t, h, w, T, H, W, ref_T, ref_H, ref_W)``."""
    t_size, h_size, w_size = shape
    t = torch.arange(t_size, device=device, dtype=torch.float32) if time_positions is None else time_positions.float()
    grid = torch.meshgrid(
        t,
        torch.arange(h_size, device=device, dtype=torch.float32),
        torch.arange(w_size, device=device, dtype=torch.float32),
        indexing="ij",
    )
    flat = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([t_size, h_size, w_size, *ref_shape], device=device, dtype=torch.float32)
    return torch.cat([flat, meta.expand(flat.shape[0], -1)], dim=-1)


def to_4axis(coords: torch.Tensor, text_pos: torch.Tensor, zero_thw: bool = False) -> torch.Tensor:
    """Prepend the text-order axis to 9-dim coordinates to form MAGI-2's 10-col layout."""
    thw = torch.zeros_like(coords[:, :3]) if zero_thw else coords[:, :3]
    return torch.cat([text_pos[:, None].float(), thw, coords[:, 3:]], dim=-1)


def _video_time_positions(
    cfg: Magi2GenerationConfig, latent_t: int, seconds: float, device: torch.device | str
) -> torch.Tensor:
    zero = torch.zeros(1, device=device, dtype=torch.float32)
    if latent_t == 1:
        return zero
    chunk = (seconds - 1.0 / cfg.fps) / (latent_t - 1)
    index = torch.arange(latent_t - 1, device=device, dtype=torch.float32)
    return torch.cat([zero, 1.0 / cfg.fps + chunk * (index + 0.5)]) * cfg.time_pos_fps


def _audio_time_positions(
    cfg: Magi2GenerationConfig, audio_len: int, seconds: float, device: torch.device | str
) -> torch.Tensor:
    index = torch.arange(audio_len, device=device, dtype=torch.float32)
    step = seconds / audio_len
    return (index + 0.5) * step * cfg.time_pos_fps


class _Clock:
    """Shared time-axis helper matching vLLM-Omni ``data_proxy._Clock``."""

    def __init__(self, cfg: Magi2GenerationConfig, stride: int, device: torch.device | str) -> None:
        self.cfg, self.stride, self.device = cfg, stride, device

    def video_seconds(self, latent_t: int, fps: float) -> float:
        if latent_t <= 0:
            return 0.0
        return (1.0 + (latent_t - 1) * self.stride) / fps

    def audio_seconds(self, count: int) -> float:
        return count / self.cfg.audio_latent_fps if count > 0 else 0.0

    def video_positions(self, latent_t: int, fps: float, seconds: float | None = None) -> torch.Tensor:
        seconds = self.video_seconds(latent_t, fps) if seconds is None else seconds
        zero = torch.zeros(1, device=self.device, dtype=torch.float32)
        if latent_t == 1:
            return zero
        chunk = (seconds - 1.0 / fps) / (latent_t - 1)
        index = torch.arange(latent_t - 1, device=self.device, dtype=torch.float32)
        return torch.cat([zero, 1.0 / fps + chunk * (index + 0.5)]) * self.cfg.time_pos_fps

    def audio_positions(self, count: int, start: float, seconds: float | None = None) -> torch.Tensor:
        index = torch.arange(count, device=self.device, dtype=torch.float32)
        step = 1.0 / self.cfg.audio_latent_fps if seconds is None else seconds / count
        return start + (index + 0.5) * step * self.cfg.time_pos_fps


def _build_t2va_coords(
    cfg: Magi2GenerationConfig,
    grid: tuple[int, int, int],
    audio_len: int,
    text_len: int,
    device: torch.device | str,
) -> list[torch.Tensor]:
    t_size, h_size, w_size = grid
    video_sec = (1.0 + (t_size - 1) * cfg.video_vae_stride[0]) / cfg.fps if t_size > 0 else 0.0
    audio_sec = audio_len / cfg.audio_latent_fps if audio_len > 0 else 0.0
    seconds = max(video_sec, audio_sec)

    coords: list[torch.Tensor] = []
    cursor = 0
    v_coords = get_coords(
        (t_size, h_size, w_size), (t_size, h_size, w_size), _video_time_positions(cfg, t_size, seconds, device), device
    )
    coords.append(to_4axis(v_coords, torch.full((v_coords.shape[0],), cursor, device=device)))
    cursor += 1
    if audio_len:
        a_coords = get_coords(
            (audio_len, 1, 1), (audio_len, 1, 1), _audio_time_positions(cfg, audio_len, seconds, device), device
        )
        coords.append(to_4axis(a_coords, torch.full((audio_len,), cursor, device=device)))
        cursor += 1
    if text_len:
        t_coords = get_coords((text_len, 1, 1), (1, 1, 1), device=device)
        coords.append(to_4axis(t_coords, torch.arange(cursor, cursor + text_len, device=device), zero_thw=True))
    return coords


def _build_multimodal_coords(
    cfg: Magi2GenerationConfig,
    grid: tuple[int, int, int],
    audio_len: int,
    text_len: int,
    refs: Magi2References,
    device: torch.device | str,
) -> list[torch.Tensor]:
    """Build grouped 4-axis coords matching vLLM-Omni ``data_proxy._coords`` bit-for-bit."""
    stride = cfg.video_vae_stride[0]
    clock, tpf, ref_fps = _Clock(cfg, stride, device), cfg.time_pos_fps, REFERENCE_VIDEO_FPS
    t_size, h_size, w_size = grid
    seconds = max(clock.video_seconds(t_size, cfg.fps), clock.audio_seconds(audio_len))
    coords: list[torch.Tensor] = []
    cursor = 0

    def add(value: torch.Tensor, group: int, text: bool = False) -> None:
        count = value.shape[0]
        axis = torch.arange(group, group + count, device=device) if text else torch.full((count,), group, device=device)
        coords.append(to_4axis(value, axis, zero_thw=text))

    add(
        get_coords(
            (t_size, h_size, w_size), (t_size, h_size, w_size), clock.video_positions(t_size, cfg.fps, seconds), device
        ),
        cursor,
    )
    cursor += 1
    if audio_len:
        audio_t = clock.audio_positions(audio_len, 0.0, seconds)
        add(get_coords((audio_len, 1, 1), (audio_len, 1, 1), audio_t, device), cursor)
        cursor += 1
    if text_len:
        add(get_coords((text_len, 1, 1), (1, 1, 1), device=device), cursor, text=True)
        cursor += text_len + 1

    paired = {parent: k for k, parent in enumerate(refs.audio_parents) if parent != -1}
    slots: list[tuple[tuple[str, int], float]] = [
        (("audio", k), clock.audio_seconds(audio.shape[0]))
        for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents, strict=True))
        if parent == -1
    ]
    slots += [(("image", k), 0.0) for k in range(len(refs.images))]
    for k, video in enumerate(refs.videos):
        span = clock.video_seconds(video.shape[1], ref_fps)
        if k in paired:
            span = max(span, clock.audio_seconds(refs.audios[paired[k]].shape[0]))
        slots.append((("video", k), span))

    where: dict[tuple[str, int], tuple[int, float]] = {}
    start = (seconds + 1.0) * tpf
    for key, span in slots:
        where[key] = (cursor, start)
        cursor += 1
        start += (span + 1.0) * tpf

    for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents, strict=True)):
        group, t0 = where[("audio", k) if parent == -1 else ("video", parent)]
        count = audio.shape[0]
        add(get_coords((count, 1, 1), (count, 1, 1), clock.audio_positions(count, t0), device), group)
    for k, image in enumerate(refs.images):
        group, t0 = where[("image", k)]
        h, w = image.shape[-2:]
        add(get_coords((1, h, w), (1, h, w), torch.tensor([t0], device=device), device), group)
    for k, video in enumerate(refs.videos):
        group, t0 = where[("video", k)]
        t, h, w = video.shape[1:]
        add(get_coords((t, h, w), (t, h, w), t0 + clock.video_positions(t, ref_fps), device), group)
    return coords


def rank_workload_metrics(lengths: list[tuple[int, int]], prefix: str = "r2v") -> dict[str, list[float]]:
    """Summarize (valid, reference) row counts for one DP rank before the existing metrics gather."""
    r2v = sum(ref > 0 for _, ref in lengths)
    metrics = {
        f"{prefix}/batch_r2v_samples": [float(r2v)],
        f"{prefix}/batch_t2va_samples": [float(len(lengths) - r2v)],
    }
    # Each sequence runs separately. The attention proxy is sum(L_i**2), not sum(L_i)**2.
    for name, value in (
        ("rows", sum(valid for valid, _ in lengths)),
        ("ref_rows", sum(ref for _, ref in lengths)),
        ("attention_pairs", sum(valid * valid for valid, _ in lengths)),
    ):
        metrics[f"{prefix}/rank_{name}_mean"] = [float(value)]
        metrics[f"{prefix}/rank_{name}_max"] = [float(value)]
    return metrics


class Magi2Sequence:
    """Single-stream metadata and differentiable packing for :class:`Magi2ForTraining`."""

    def __init__(
        self,
        cfg: Magi2GenerationConfig,
        *,
        grid: tuple[int, int, int],
        audio_len: int,
        text: torch.Tensor,
        refs: Magi2References | None = None,
        device: torch.device | str | None = None,
        pad_multiple: int = 1,
    ) -> None:
        if pad_multiple <= 0:
            raise ValueError(f"pad_multiple must be positive, got {pad_multiple}.")
        device = text.device if device is None else device
        self.cfg = cfg
        self.grid = grid
        self.device = device
        self.video_rows = math.prod(grid)
        self.audio_rows = audio_len
        self.text_len = int(text.shape[0])
        self.row_channels = cfg.latent_row_channels
        self.refs = refs if (refs is not None and refs.has_refs) else None

        if self.refs is None:
            sizes = [self.video_rows, self.audio_rows, self.text_len]
            self.ref_rows = 0
            self.valid = sum(sizes)
            self.total = math.ceil(self.valid / pad_multiple) * pad_multiple
            self.pad = self.total - self.valid

            self.modality = torch.repeat_interleave(
                torch.tensor([VIDEO, AUDIO, TEXT, TEXT], device=device, dtype=torch.long),
                torch.tensor(sizes + [self.pad], device=device, dtype=torch.long),
            )
            coord_parts = _build_t2va_coords(cfg, grid, audio_len, self.text_len, device)
            if self.pad:
                pad_coords = get_coords((self.pad, 1, 1), (self.pad, 1, 1), device=device)
                coord_parts.append(to_4axis(pad_coords, torch.zeros(self.pad, device=device), zero_thw=True))
            self.coords = torch.cat(coord_parts, dim=0)

            # Static zero rows for [text, pad] in x; Magi2ForTraining reads text directly from self.text.
            suffix_len = self.total - self.video_rows - self.audio_rows
            self.suffix_x = torch.zeros(suffix_len, self.row_channels, device=device, dtype=torch.float32)
        else:
            chunks: list[tuple[int, torch.Tensor]] = [(AUDIO, audio) for audio in self.refs.audios]
            chunks += [(VIDEO, tokens(image)) for image in self.refs.images]
            chunks += [(VIDEO, tokens(video)) for video in self.refs.videos]
            ref_sizes = [int(rows.shape[0]) for _, rows in chunks]
            sizes = [self.video_rows, self.audio_rows, self.text_len] + ref_sizes
            self.ref_rows = sum(ref_sizes)
            self.valid = sum(sizes)
            self.total = math.ceil(self.valid / pad_multiple) * pad_multiple
            self.pad = self.total - self.valid

            modality_kinds = [VIDEO, AUDIO, TEXT] + [kind for kind, _ in chunks] + [TEXT]
            self.modality = torch.repeat_interleave(
                torch.tensor(modality_kinds, device=device, dtype=torch.long),
                torch.tensor(sizes + [self.pad], device=device, dtype=torch.long),
            )
            coord_parts = _build_multimodal_coords(cfg, grid, audio_len, self.text_len, self.refs, device)
            if self.pad:
                pad_coords = get_coords((self.pad, 1, 1), (self.pad, 1, 1), device=device)
                coord_parts.append(to_4axis(pad_coords, torch.zeros(self.pad, device=device), zero_thw=True))
            self.coords = torch.cat(coord_parts, dim=0)

            # Static rows for [text(zeros), ref_audios, ref_images, ref_videos, pad(zeros)].
            suffix_len = self.total - self.video_rows - self.audio_rows
            suffix_x = torch.zeros(suffix_len, self.row_channels, device=device, dtype=torch.float32)
            offset = self.text_len
            for _, rows in chunks:
                n_rows = int(rows.shape[0])
                n_ch = int(rows.shape[1])
                if n_ch > self.row_channels:
                    raise ValueError(f"Reference latent channels {n_ch} exceed row_channels {self.row_channels}.")
                suffix_x[offset : offset + n_rows, :n_ch] = rows.detach().to(device=device, dtype=torch.float32)
                offset += n_rows
            self.suffix_x = suffix_x

        # Keep strictly unpadded valid text rows matching order.counts[2] in Magi2ForTraining.forward.
        self.text = text.to(device=device)

    def _pad_channels(self, rows: torch.Tensor) -> torch.Tensor:
        if rows.shape[1] < self.row_channels:
            return F.pad(rows, (0, self.row_channels - rows.shape[1]))
        return rows

    def _build_time_features(self, video_t: torch.Tensor | float, audio_t: torch.Tensor | float) -> torch.Tensor:
        vt = torch.as_tensor(video_t, device=self.device, dtype=torch.float32).reshape(-1)
        if self.video_rows % vt.numel() != 0:
            raise ValueError(f"video_t length {vt.numel()} does not divide video_rows {self.video_rows}.")
        t_parts = [vt.repeat_interleave(self.video_rows // vt.numel())]
        if self.audio_rows:
            at = torch.as_tensor(audio_t, device=self.device, dtype=torch.float32).reshape(-1)
            if at.numel() == 1:
                t_parts.append(at.expand(self.audio_rows))
            elif at.numel() == self.audio_rows:
                t_parts.append(at)
            else:
                raise ValueError(f"audio_t length {at.numel()} must be 1 or audio_rows={self.audio_rows}.")
        # Text, static reference rows, and pad rows all use raw_t=0.0 before valid masking.
        t_parts.append(torch.zeros(self.total - self.video_rows - self.audio_rows, device=self.device))
        raw_t = torch.cat(t_parts, dim=0)
        time_features = sinusoidal_embedding_1d(self.cfg.time_channel_dim, raw_t)
        if self.pad:
            valid_mask = torch.arange(self.total, device=self.device) < self.valid
            time_features = torch.where(valid_mask[:, None], time_features, torch.zeros_like(time_features))
        return time_features

    def pack_inputs(
        self,
        video: torch.Tensor,
        video_t: torch.Tensor | float,
        audio: torch.Tensor,
        audio_t: torch.Tensor | float,
    ) -> dict[str, torch.Tensor | int]:
        """Pack video ``[C_v, T, H, W]`` and audio ``[A, C_a]`` out-of-place for ``Magi2ForTraining``."""
        parts = [self._pad_channels(tokens(video).float())]
        if self.audio_rows:
            parts.append(self._pad_channels(audio.float()))
        parts.append(self.suffix_x)
        return {
            "x": torch.cat(parts, dim=0),
            "text": self.text,
            "coords": self.coords,
            "modality": self.modality,
            "time_features": self._build_time_features(video_t, audio_t),
            "valid": self.valid,
        }

    def unpack_outputs(self, out: torch.Tensor, video_channels: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Slice FP32 ``[L, max(C_v, C_a)]`` output back into ``(video [C_v, T, H, W], audio [A, C_a])``."""
        c_v = self.cfg.video_latent_channels if video_channels is None else video_channels
        t_size, h_size, w_size = self.grid
        video_v = out[: self.video_rows, :c_v].reshape(t_size, h_size, w_size, c_v).permute(3, 0, 1, 2)
        audio_v = out[self.video_rows : self.video_rows + self.audio_rows, : self.cfg.audio_latent_channels]
        return video_v, audio_v

    def forward(
        self,
        model: torch.nn.Module,
        video: torch.Tensor,
        video_t: torch.Tensor | float,
        audio: torch.Tensor,
        audio_t: torch.Tensor | float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one differentiable velocity forward on ``model``."""
        inputs = self.pack_inputs(video, video_t, audio, audio_t)
        out = model(
            inputs["x"],
            inputs["text"],
            inputs["coords"],
            inputs["modality"],
            inputs["time_features"],
            inputs["valid"],
        )
        return self.unpack_outputs(out, video_channels=video.shape[0])
