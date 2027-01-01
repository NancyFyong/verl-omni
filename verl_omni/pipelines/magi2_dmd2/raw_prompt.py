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
"""Raw-prompt & R2V dataset, global 70/30 mixer, and on-demand frozen encoders for MAGI-2 Stage 2."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from tensordict import TensorDict
from torch import nn
from torch.utils.data import Dataset, Sampler
from verl.utils.distributed.device import get_device_name, get_torch_device, is_cuda_available
from verl.utils.tensor import tensordict_utils as tu

from .sequence import Magi2References

__all__ = [
    "MAGI2_QWEN_FEATURE_DIM",
    "MAGI2_QWEN_FEATURE_LAYER",
    "Magi2GlobalRatioMixerSampler",
    "Magi2OnlineTextEncoder",
    "Magi2RawPromptDataset",
    "Magi2ReferenceVAEEncoder",
    "canonicalize_ref_spec",
    "get_or_init_magi2_ref_vae_encoder",
    "get_or_init_magi2_text_encoder",
    "magi2_raw_prompt_collate_fn",
    "resolve_batch_conditions",
    "resolve_batch_prompt_embeds",
]

MAGI2_QWEN_FEATURE_LAYER = 61
MAGI2_QWEN_FEATURE_DIM = 5120
_PROMPT_KEYS: tuple[str, ...] = (
    "raw_prompt",
    "prompt",
    "prompt_av",
    "text",
    "caption",
    "video_caption",
    "av_caption",
    "description",
)
_UID_KEYS: tuple[str, ...] = ("uid", "sample_id", "id", "prompt_id")


def _cfg_get(config: DictConfig | Mapping[str, Any] | None, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _expand_input_paths(data_files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> list[Path]:
    raw_items = [data_files] if isinstance(data_files, str | os.PathLike) else list(data_files)
    if not raw_items:
        raise ValueError("Magi2RawPromptDataset requires at least one raw prompt file or directory.")
    resolved: list[Path] = []
    for raw in raw_items:
        path = Path(os.path.expanduser(str(raw)))
        if path.is_dir():
            candidates = sorted(
                p
                for p in path.iterdir()
                if p.is_file() and p.suffix.lower() in {".parquet", ".jsonl", ".json", ".csv", ".txt"}
            )
            if not candidates:
                raise ValueError(f"No supported prompt files (.parquet/.jsonl/.json/.csv/.txt) found in {path}.")
            resolved.extend(candidates)
        elif path.is_file():
            resolved.append(path)
        else:
            raise FileNotFoundError(f"Raw prompt input does not exist: {path}")
    return resolved


def _read_rows_from_file(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        return table.to_pylist()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [row for row in payload if isinstance(row, dict)]
        if isinstance(payload, dict):
            for key in ("data", "rows", "records", "prompts"):
                if isinstance(payload.get(key), list):
                    return [row for row in payload[key] if isinstance(row, dict)]
        raise ValueError(f"Unsupported JSON prompt structure in {path}.")
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if suffix == ".txt":
        rows = []
        with path.open(encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                text = line.strip()
                if text:
                    rows.append({"uid": f"{path.stem}_{idx:06d}", "prompt": text})
        return rows
    raise ValueError(f"Unsupported raw prompt file format: {path.suffix!r} ({path}).")


def _extract_prompt(row: Mapping[str, Any], prompt_key: str | None) -> str:
    keys = (prompt_key,) + _PROMPT_KEYS if prompt_key else _PROMPT_KEYS
    for key in keys:
        if not key or key not in row:
            continue
        val = row[key]
        if isinstance(val, str) and val.strip():
            return val
    raise ValueError(f"Row is missing a nonempty raw prompt string (checked {keys}): {list(row.keys())}")


def _extract_uid(row: Mapping[str, Any], fallback_idx: int) -> str:
    for key in _UID_KEYS:
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return f"prompt_{fallback_idx:06d}"


def _as_media_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            parsed = json.loads(stripped)
            if not isinstance(parsed, list):
                raise ValueError(f"Expected JSON list for reference media field, got {type(parsed).__name__}.")
            return parsed
        return [stripped]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list | tuple):
        return [x for x in value if x is not None and str(x).strip() != ""]
    return [value]


def _parse_reference_groups(value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        parsed = json.loads(stripped)
        if not isinstance(parsed, list):
            raise ValueError("reference_groups JSON must decode to a list.")
        return parsed
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list):
        return value
    raise ValueError(f"Unsupported reference_groups type: {type(value).__name__}.")


def _resolve_media_items(items: list[Any], media_root: Path | None) -> list[Any]:
    if media_root is None:
        return items
    resolved: list[Any] = []
    for item in items:
        if isinstance(item, str) and item and not os.path.isabs(item):
            resolved.append(str(media_root / item))
        else:
            resolved.append(item)
    return resolved


def _omni_r2v_inputs(row: Mapping[str, Any], prompt: str) -> tuple[dict[str, Any], str]:
    """Map Omni-R2V assets in input order; Figure/Video indices are one-based within each kind."""
    sample = row.get("sample_id")
    paths: dict[str, list[str]] = {"image": [], "video": []}
    groups = []
    for group in row.get("inputs") or []:
        assets = group.get("assets") if isinstance(group, Mapping) else None
        if not assets:
            raise ValueError(f"Omni-R2V sample {sample!r} has an empty reference group.")
        for asset in assets:
            if not isinstance(asset, Mapping):
                raise ValueError(f"Omni-R2V sample {sample!r} has an invalid asset.")
            kind = asset.get("modality")
            path = asset.get("rel_path")
            if kind not in paths or not isinstance(path, str) or not path.strip():
                raise ValueError(f"Omni-R2V sample {sample!r} requires image/video assets with rel_path.")
            rel = Path(path)
            if rel.is_absolute() or ".." in rel.parts or rel == Path(row.get("target") or ""):
                raise ValueError(f"Omni-R2V sample {sample!r} has an invalid or target reference: {path!r}.")
            groups.append({kind: len(paths[kind])})
            paths[kind].append(path)
    if not groups:
        raise ValueError(f"Omni-R2V sample {sample!r} has no reference assets.")

    def slot(match: re.Match[str]) -> str:
        name, index = match[1].lower(), int(match[2])
        if not 1 <= index <= len(paths["image" if name == "figure" else "video"]):
            raise ValueError(f"Omni-R2V sample {sample!r} references a missing slot {match[0]}.")
        return f"{name}_{index}"

    refs = {"images": paths["image"], "videos": paths["video"], "reference_groups": groups}
    return refs, re.sub(r"<(Figure|Video)\s+(\d+)>", slot, prompt)


def canonicalize_ref_spec(row: Mapping[str, Any], *, media_root: Path | None = None) -> tuple[str, str]:
    """Extract canonical JSON ``(ref_spec, ref_digest)`` from a dataset row; empty strings for T2VA."""
    existing_spec = row.get("ref_spec")
    if isinstance(existing_spec, str) and existing_spec.strip():
        payload = json.loads(existing_spec)
        if not isinstance(payload, dict):
            raise ValueError("ref_spec JSON must decode to a dict.")
        raw_images = _as_media_list(payload.get("images"))
        raw_videos = _as_media_list(payload.get("videos"))
        raw_audios = _as_media_list(payload.get("audios"))
        ref_groups = _parse_reference_groups(payload.get("reference_groups"))
    else:
        raw_images = _as_media_list(row.get("images"))
        raw_videos = _as_media_list(row.get("videos"))
        raw_audios = _as_media_list(row.get("audios"))
        ref_groups = _parse_reference_groups(row.get("reference_groups"))

    if not (raw_images or raw_videos or raw_audios):
        if str(row.get("modality_mode", "") or "").strip().lower() == "r2v":
            raise ValueError(f"Row marked modality_mode='r2v' has empty images/videos/audios: uid={row.get('uid')!r}")
        return "", ""

    portable_obj = {
        "images": raw_images,
        "videos": raw_videos,
        "audios": raw_audios,
        "reference_groups": ref_groups,
    }
    portable_json = json.dumps(portable_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    explicit_digest = str(row.get("ref_digest", "") or "").strip()
    digest = explicit_digest if explicit_digest else hashlib.sha256(portable_json.encode("utf-8")).hexdigest()

    spec_obj = {
        "images": _resolve_media_items(raw_images, media_root),
        "videos": _resolve_media_items(raw_videos, media_root),
        "audios": _resolve_media_items(raw_audios, media_root),
        "reference_groups": ref_groups,
    }
    spec_json = json.dumps(spec_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return spec_json, digest


class Magi2RawPromptDataset(Dataset):
    """Raw-text + optional R2V dataset for MAGI-2 Stage 2 on-demand encoding.

    Reads ``.parquet``, ``.jsonl``, ``.json``, ``.csv``, or ``.txt`` prompt manifests directly
    without requiring any precomputed text-embedding cache. Supports optional ``r2v_train_files``
    in ``config`` (or mixed T2VA/R2V rows in ``data_files``). For native Omni-R2V JSONL,
    set ``r2v_media_root`` to the extracted dataset root and ``prompt_key`` to ``prompt_en``
    (default) or ``prompt_cn``. Only input assets are used. Tracks ``t2va_indices`` /
    ``r2v_indices`` for :class:`Magi2GlobalRatioMixerSampler`.
    """

    def __init__(
        self,
        data_files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        tokenizer: Any = None,
        processor: Any = None,
        config: DictConfig | Mapping[str, Any] | None = None,
        max_samples: int = -1,
    ) -> None:
        del tokenizer, processor
        self.config = config
        prompt_key = _cfg_get(config, "prompt_key", None)
        self.emit_sample_clip_geometry = bool(_cfg_get(config, "emit_sample_clip_geometry", False))
        r2v_files = _cfg_get(config, "r2v_train_files", None) or _cfg_get(config, "r2v_files", None)
        raw_media_root = _cfg_get(config, "r2v_media_root", None)
        media_root = Path(os.path.expanduser(str(raw_media_root))).resolve() if raw_media_root else None

        all_paths = _expand_input_paths(data_files)
        ref_paths = _expand_input_paths(r2v_files) if r2v_files else []

        records: list[dict[str, Any]] = []
        t2va_indices: list[int] = []
        r2v_indices: list[int] = []
        for path in all_paths + ref_paths:
            requires_refs = path in ref_paths
            for row in _read_rows_from_file(path):
                uid = _extract_uid(row, len(records))
                if "inputs" in row and ("prompt_en" in row or "prompt_cn" in row) and not row.get("ref_spec"):
                    language = "prompt_en" if row.get("prompt_en") else "prompt_cn"
                    prompt = _extract_prompt(row, prompt_key if prompt_key in row else language)
                    media, prompt = _omni_r2v_inputs(row, prompt)
                else:
                    prompt = _extract_prompt(row, prompt_key)
                    media = row
                ref_spec, ref_digest = canonicalize_ref_spec(media, media_root=media_root)
                if requires_refs and not ref_spec:
                    raise ValueError(f"Missing reference media in r2v_train_files: {path}, uid={uid!r}.")
                modality_mode = "r2v" if ref_spec else "t2va"
                entry: dict[str, Any] = {
                    "raw_prompt": prompt,
                    "uid": uid,
                    "task": str(row.get("task") or row.get("subtask") or ""),
                    "source": str(row.get("source", "") or row.get("source_dataset", "") or ""),
                    "modality_mode": modality_mode,
                    "ref_spec": ref_spec,
                    "ref_digest": ref_digest,
                }
                if self.emit_sample_clip_geometry:
                    for src_key, dst_key in (
                        ("width", "clip_width"),
                        ("height", "clip_height"),
                        ("seconds", "clip_seconds"),
                    ):
                        if row.get(src_key) is not None and str(row.get(src_key)).strip() != "":
                            entry[dst_key] = row[src_key]
                idx = len(records)
                records.append(entry)
                if modality_mode == "r2v":
                    r2v_indices.append(idx)
                else:
                    t2va_indices.append(idx)
                if max_samples is not None and int(max_samples) > 0 and len(records) >= int(max_samples):
                    break
            if max_samples is not None and int(max_samples) > 0 and len(records) >= int(max_samples):
                break

        if not records:
            raise ValueError(f"Magi2RawPromptDataset found zero valid raw prompts in {data_files!r}.")
        self._records = records
        self.t2va_indices = t2va_indices
        self.r2v_indices = r2v_indices

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self._records[index]
        item: dict[str, Any] = {
            "sample_index": torch.tensor(index, dtype=torch.int64),
            "raw_prompt": rec["raw_prompt"],
            "uid": rec["uid"],
            "task": rec["task"],
            "source": rec["source"],
            "modality_mode": rec["modality_mode"],
            "ref_spec": rec["ref_spec"],
            "ref_digest": rec["ref_digest"],
        }
        if self.emit_sample_clip_geometry:
            for key, dtype in (
                ("clip_width", torch.int64),
                ("clip_height", torch.int64),
                ("clip_seconds", torch.float32),
            ):
                if key in rec:
                    val = float(rec[key]) if dtype == torch.float32 else int(rec[key])
                    item[key] = torch.tensor(val, dtype=dtype)
        return item


def magi2_raw_prompt_collate_fn(features: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate raw-prompt/R2V records into a batch with ``sample_index`` tensor and metadata."""
    if not features:
        raise ValueError("magi2_raw_prompt_collate_fn received an empty batch.")
    batch: dict[str, Any] = {
        "sample_index": torch.stack([f["sample_index"] for f in features], dim=0),
        "raw_prompt": np.array([f["raw_prompt"] for f in features], dtype=object),
        "uid": np.array([f["uid"] for f in features], dtype=object),
        "task": np.array([f.get("task", "") for f in features], dtype=object),
        "source": np.array([f.get("source", "") for f in features], dtype=object),
    }
    if any("ref_spec" in f or "modality_mode" in f for f in features):
        batch["modality_mode"] = np.array([f.get("modality_mode", "t2va") for f in features], dtype=object)
        batch["ref_spec"] = np.array([f.get("ref_spec", "") for f in features], dtype=object)
        batch["ref_digest"] = np.array([f.get("ref_digest", "") for f in features], dtype=object)
    for scalar_key in ("clip_width", "clip_height", "clip_seconds"):
        present = [scalar_key in f for f in features]
        if any(present):
            if not all(present):
                raise ValueError(f"Either all or none of the samples in a batch must provide {scalar_key!r}.")
            batch[scalar_key] = torch.stack([f[scalar_key] for f in features], dim=0)
    return batch


class Magi2GlobalRatioMixerSampler(Sampler[int]):
    """Resumable global T2VA / R2V stream mixer without per-microbatch rounding (§4.1).

    Maintains independent shuffled cursors over ``t2va_indices`` and ``r2v_indices``, a
    bounded ratio credit remainder ``r2v_credit`` in ``(-1, 1)``, and an explicit CPU RNG
    so ``state_dict()`` / ``load_state_dict()`` reproduces the exact subsequent sample stream
    across restarts (persisted automatically by ``StatefulDataLoader`` into ``data.pt``).
    """

    def __init__(
        self,
        data_source: Magi2RawPromptDataset,
        data_config: DictConfig | Mapping[str, Any] | None = None,
        *,
        r2v_ratio: float | None = None,
        seed: int | None = None,
        num_samples: int | None = None,
    ) -> None:
        self.data_source = data_source
        cfg_ratio = _cfg_get(data_config, "r2v_ratio", 0.3) if r2v_ratio is None else r2v_ratio
        self.r2v_ratio = float(cfg_ratio)
        if not (0.0 <= self.r2v_ratio <= 1.0):
            raise ValueError(f"r2v_ratio must lie in [0, 1], got {self.r2v_ratio!r}.")
        if seed is None:
            seed = _cfg_get(data_config, "seed", None)
        self.seed = 42 if seed is None else int(seed)

        self.t2va_pool = list(getattr(data_source, "t2va_indices", []))
        self.r2v_pool = list(getattr(data_source, "r2v_indices", []))
        if self.r2v_ratio < 1.0 and not self.t2va_pool:
            raise ValueError("Magi2GlobalRatioMixerSampler requires a non-empty T2VA pool when r2v_ratio < 1.0.")
        if self.r2v_ratio > 0.0 and not self.r2v_pool:
            raise ValueError(
                "Magi2GlobalRatioMixerSampler requires a non-empty R2V pool when r2v_ratio > 0.0 "
                "(§4.1 forbids silently falling back to T2VA-only)."
            )

        self._num_samples = int(num_samples) if num_samples is not None else len(data_source)
        if self._num_samples <= 0:
            raise ValueError(f"Sampler num_samples must be positive, got {self._num_samples}.")

        self._rng = torch.Generator("cpu").manual_seed(self.seed)
        self._t2va_epoch = 0
        self._r2v_epoch = 0
        self._t2va_cursor = 0
        self._r2v_cursor = 0
        self._t2va_order: list[int] = self._shuffled_pool(self.t2va_pool, "t2va", 0)
        self._r2v_order: list[int] = self._shuffled_pool(self.r2v_pool, "r2v", 0)
        self._r2v_credit: float = 0.0
        self._t2va_draws: int = 0
        self._r2v_draws: int = 0
        self._yielded_in_iter: int = 0

    def _shuffled_pool(self, pool: list[int], tag: str, epoch: int) -> list[int]:
        if not pool:
            return []
        digest = hashlib.sha256(f"{self.seed}:{tag}:{epoch}".encode()).digest()
        pool_seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
        gen = torch.Generator("cpu").manual_seed(pool_seed)
        perm = torch.randperm(len(pool), generator=gen).tolist()
        return [pool[i] for i in perm]

    def _draw_from_pool(self, is_r2v: bool) -> int:
        if is_r2v:
            if self._r2v_cursor >= len(self._r2v_order):
                self._r2v_epoch += 1
                self._r2v_order = self._shuffled_pool(self.r2v_pool, "r2v", self._r2v_epoch)
                self._r2v_cursor = 0
            idx = self._r2v_order[self._r2v_cursor]
            self._r2v_cursor += 1
            self._r2v_draws += 1
            return idx
        if self._t2va_cursor >= len(self._t2va_order):
            self._t2va_epoch += 1
            self._t2va_order = self._shuffled_pool(self.t2va_pool, "t2va", self._t2va_epoch)
            self._t2va_cursor = 0
        idx = self._t2va_order[self._t2va_cursor]
        self._t2va_cursor += 1
        self._t2va_draws += 1
        return idx

    def _next_index(self) -> int:
        if self.r2v_ratio <= 0.0:
            choose_r2v = False
        elif self.r2v_ratio >= 1.0:
            choose_r2v = True
        elif self._r2v_credit >= 1.0 - 1e-12:
            choose_r2v = True
        elif self._r2v_credit <= -1.0 + 1e-12:
            choose_r2v = False
        else:
            u = float(torch.rand((1,), generator=self._rng, dtype=torch.float64).item())
            choose_r2v = u < self.r2v_ratio
        self._r2v_credit += self.r2v_ratio - (1.0 if choose_r2v else 0.0)
        return self._draw_from_pool(choose_r2v)

    def __len__(self) -> int:
        return self._num_samples

    def __iter__(self) -> Iterator[int]:
        if self._yielded_in_iter >= self._num_samples:
            self._yielded_in_iter = 0
        while self._yielded_in_iter < self._num_samples:
            idx = self._next_index()
            self._yielded_in_iter += 1
            yield idx
        self._yielded_in_iter = 0

    def stats(self) -> dict[str, Any]:
        total = self._t2va_draws + self._r2v_draws
        return {
            "t2va_pool_size": len(self.t2va_pool),
            "r2v_pool_size": len(self.r2v_pool),
            "t2va_draws": self._t2va_draws,
            "r2v_draws": self._r2v_draws,
            "observed_r2v_ratio": (self._r2v_draws / total) if total > 0 else 0.0,
            "t2va_epoch": self._t2va_epoch,
            "r2v_epoch": self._r2v_epoch,
            "r2v_credit": self._r2v_credit,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "r2v_ratio": self.r2v_ratio,
            "seed": self.seed,
            "num_samples": self._num_samples,
            "t2va_epoch": self._t2va_epoch,
            "r2v_epoch": self._r2v_epoch,
            "t2va_cursor": self._t2va_cursor,
            "r2v_cursor": self._r2v_cursor,
            "t2va_draws": self._t2va_draws,
            "r2v_draws": self._r2v_draws,
            "r2v_credit": self._r2v_credit,
            "yielded_in_iter": self._yielded_in_iter,
            "rng_state": self._rng.get_state().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state.get("version", -1)) != 1:
            raise ValueError(f"Unsupported Magi2GlobalRatioMixerSampler state version: {state.get('version')!r}")
        if abs(float(state["r2v_ratio"]) - self.r2v_ratio) > 1e-9:
            raise ValueError(f"Mixer r2v_ratio mismatch on resume: {state['r2v_ratio']} vs {self.r2v_ratio}.")
        self._t2va_epoch = int(state["t2va_epoch"])
        self._r2v_epoch = int(state["r2v_epoch"])
        self._t2va_cursor = int(state["t2va_cursor"])
        self._r2v_cursor = int(state["r2v_cursor"])
        self._t2va_draws = int(state["t2va_draws"])
        self._r2v_draws = int(state["r2v_draws"])
        self._r2v_credit = float(state["r2v_credit"])
        self._yielded_in_iter = int(state.get("yielded_in_iter", 0))
        self._t2va_order = self._shuffled_pool(self.t2va_pool, "t2va", self._t2va_epoch)
        self._r2v_order = self._shuffled_pool(self.r2v_pool, "r2v", self._r2v_epoch)
        self._rng.set_state(state["rng_state"].to(dtype=torch.uint8, device="cpu"))


def _assert_frozen_eval(module: Any) -> None:
    if isinstance(module, nn.Module):
        if module.training:
            raise RuntimeError("MAGI-2 online encoder must stay in eval() mode.")
        trainable = [name for name, p in module.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(f"MAGI-2 online encoder must be frozen; found trainable params: {trainable[:4]}")


class Magi2OnlineTextEncoder:
    """Frozen on-demand text/multimodal encoder yielding BF16 ``[1, L, D]`` features and bool ``[1, L]`` masks.

    Wraps native ``vllm_omni.diffusion.models.magi2.text_encoder.Magi2TextEncoder`` (Qwen3.5-27B,
    ``FEATURE_LAYER=61``, ``FEATURE_DIM=5120``) for both T2VA and R2V (ordered ``groups``),
    keying intra-batch deduplication by ``(prompt, ref_digest)`` so R2V never collides with
    same-text T2VA prompts.
    """

    def __init__(
        self,
        encoder: Any,
        *,
        feature_layer: int = MAGI2_QWEN_FEATURE_LAYER,
        dtype: torch.dtype = torch.bfloat16,
        offload_to_cpu: bool = False,
        node_local_group: Any = None,
        node_src_rank: int | None = None,
        is_node_encoder_owner: bool = True,
    ) -> None:
        if isinstance(encoder, nn.Module):
            encoder.eval().requires_grad_(False)
        self.encoder = encoder
        self.feature_layer = int(feature_layer)
        self.dtype = dtype
        self.offload_to_cpu = bool(offload_to_cpu)
        self._node_local_group = node_local_group
        self._node_src_rank = node_src_rank
        self._is_node_encoder_owner = bool(is_node_encoder_owner)
        self.encode_calls = 0
        self.unique_prompts_encoded = 0
        self.total_encode_seconds = 0.0

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = True,
    ) -> Magi2OnlineTextEncoder:
        from vllm_omni.diffusion.models.magi2.text_encoder import FEATURE_LAYER, Magi2TextEncoder

        if FEATURE_LAYER != MAGI2_QWEN_FEATURE_LAYER:
            raise RuntimeError(f"Expected native MAGI-2 FEATURE_LAYER={MAGI2_QWEN_FEATURE_LAYER}, got {FEATURE_LAYER}.")
        native = Magi2TextEncoder(str(model_path), dtype=dtype, local_files_only=local_files_only)
        native.eval().requires_grad_(False)
        native.to(device=device)
        return cls(native, feature_layer=FEATURE_LAYER, dtype=dtype)

    def _encode_one_uncached(
        self,
        prompt: str,
        device: torch.device,
        groups: list[dict[str, Any]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _assert_frozen_eval(self.encoder)
        t0 = time.perf_counter()
        with torch.no_grad():
            if hasattr(self.encoder, "encode"):
                raw = self.encoder.encode(prompt, groups) if groups else self.encoder.encode(prompt)
            elif callable(self.encoder):
                raw = self.encoder(prompt, groups) if groups else self.encoder(prompt)
            else:
                raise TypeError(f"Unsupported MAGI-2 text encoder object: {type(self.encoder)!r}")

            if isinstance(raw, tuple) and len(raw) == 2:
                feat, mask = raw
            else:
                feat, mask = raw, None

            if not isinstance(feat, torch.Tensor):
                raise TypeError(f"Text encoder must return a Tensor, got {type(feat)!r}.")
            if feat.ndim == 2:
                feat = feat.unsqueeze(0)
            if feat.ndim != 3 or feat.shape[0] != 1 or feat.shape[1] == 0:
                raise ValueError(f"Expected single-prompt features of shape [1, L, D] (L>0), got {tuple(feat.shape)}.")
            # Clone out of any inference_mode tensor so downstream differentiable DiT forwards can save inputs.
            feat = feat.detach().clone().to(device=device, dtype=self.dtype)
            if not torch.isfinite(feat).all():
                raise FloatingPointError("MAGI-2 online text encoder returned nonfinite features.")
            if mask is None:
                mask_t = torch.ones((1, feat.shape[1]), dtype=torch.bool, device=device)
            else:
                mask_t = mask.detach().clone().to(device=device, dtype=torch.bool)
                if mask_t.ndim == 1:
                    mask_t = mask_t.unsqueeze(0)
                if mask_t.shape != (1, feat.shape[1]) or not mask_t.any():
                    raise ValueError(
                        f"Invalid prompt mask shape {tuple(mask_t.shape)} for features {tuple(feat.shape)}."
                    )
        self.encode_calls += 1
        self.total_encode_seconds += time.perf_counter() - t0
        return feat, mask_t

    def _encode_unique_items_with_offload(
        self,
        unique_items: list[tuple[tuple[str, str], list[dict[str, Any]] | None]],
        dev: torch.device,
    ) -> dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]]:
        out: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}
        on_gpu = is_cuda_available and dev.type == get_device_name()
        moved = False
        if self.offload_to_cpu and isinstance(self.encoder, nn.Module) and on_gpu:
            self.encoder.to(dev)
            moved = True
        try:
            for key, groups in unique_items:
                text, _ = key
                self.unique_prompts_encoded += 1
                feat, mask = self._encode_one_uncached(text, dev, groups=groups)
                out[key] = (feat.cpu(), mask.cpu()) if self._node_local_group is not None else (feat, mask)
        finally:
            if moved:
                self.encoder.to("cpu")
                get_torch_device().empty_cache()
        return out

    def _encode_list(
        self,
        prompts: Sequence[str],
        dev: torch.device,
        groups_list: Sequence[list[dict[str, Any]] | None] | None = None,
        digests: Sequence[str] | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        texts = [str(p) for p in prompts]
        norm_groups: list[list[dict[str, Any]] | None] = (
            list(groups_list) if groups_list is not None else [None] * len(texts)
        )
        norm_digests = [str(d) for d in digests] if digests is not None else [""] * len(texts)
        keys = list(zip(texts, norm_digests, strict=True))

        if self._node_local_group is not None:
            import torch.distributed as dist

            world_local = dist.get_world_size(self._node_local_group)
            local_payload = list(zip(keys, norm_groups, strict=True))
            gathered: list[list[tuple[tuple[str, str], list[dict[str, Any]] | None]] | None] = [None] * world_local
            dist.all_gather_object(gathered, local_payload, group=self._node_local_group)
            if self._is_node_encoder_owner:
                uniq: list[tuple[tuple[str, str], list[dict[str, Any]] | None]] = []
                seen: set[tuple[str, str]] = set()
                for group_items in gathered:
                    for key, grp in group_items or ():
                        if key not in seen:
                            seen.add(key)
                            uniq.append((key, grp))
                encoded_map = self._encode_unique_items_with_offload(uniq, dev)
            else:
                encoded_map = None
            box = [encoded_map]
            dist.broadcast_object_list(box, src=self._node_src_rank, group=self._node_local_group)
            shared_map: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = box[0]
            return [
                (
                    shared_map[k][0].to(device=dev, dtype=self.dtype),
                    shared_map[k][1].to(device=dev, dtype=torch.bool),
                )
                for k in keys
            ]

        uniq_local: list[tuple[tuple[str, str], list[dict[str, Any]] | None]] = []
        seen_local: set[tuple[str, str]] = set()
        for key, grp in zip(keys, norm_groups, strict=True):
            if key not in seen_local:
                seen_local.add(key)
                uniq_local.append((key, grp))
        local_map = self._encode_unique_items_with_offload(uniq_local, dev)
        return [local_map[k] for k in keys]

    def encode_single(
        self,
        prompt: str,
        device: torch.device | str,
        *,
        groups: list[dict[str, Any]] | None = None,
        ref_digest: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one raw prompt (with optional R2V groups) into BF16 ``[1, L, D]`` and bool ``[1, L]``."""
        dev = torch.device(device)
        return self._encode_list([prompt], dev, groups_list=[groups], digests=[ref_digest])[0]

    def encode_batch(
        self,
        prompts: Sequence[str],
        device: torch.device | str,
        *,
        groups_list: Sequence[list[dict[str, Any]] | None] | None = None,
        digests: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of prompts, deduplicating identical ``(prompt, ref_digest)`` pairs within the batch."""
        if not prompts:
            raise ValueError("Cannot encode an empty prompt batch.")
        dev = torch.device(device)
        encoded = self._encode_list(prompts, dev, groups_list=groups_list, digests=digests)

        hidden = encoded[0][0].shape[-1]
        max_len = max(item[0].shape[1] for item in encoded)
        padded = torch.zeros((len(encoded), max_len, hidden), dtype=self.dtype, device=dev)
        padded_mask = torch.zeros((len(encoded), max_len), dtype=torch.bool, device=dev)
        for idx, (feat, mask) in enumerate(encoded):
            if feat.shape[-1] != hidden:
                raise ValueError(f"Inconsistent text feature widths in batch: {feat.shape[-1]} vs {hidden}.")
            seq_len = feat.shape[1]
            padded[idx, :seq_len] = feat[0]
            padded_mask[idx, :seq_len] = mask[0]
        return padded, padded_mask


class Magi2ReferenceVAEEncoder:
    """Frozen on-demand Wan2.2 + EAR VAE encoder for R2V reference media (§4.1).

    Matches ``vllm_omni.diffusion.models.magi2.pipeline.Magi2Pipeline._encode_conditions``
    (Wan2.2 latent scale via ``_use_reference_latent_scale``, ``use_sample=False``, and
    EAR VAE audio latent encoding) with optional node-0 CPU-offload and node-local broadcast.
    """

    def __init__(
        self,
        *,
        image_vae: Any = None,
        audio_vae: Any = None,
        custom_encoder: Any = None,
        offload_to_cpu: bool = False,
        node_local_group: Any = None,
        node_src_rank: int | None = None,
        is_node_encoder_owner: bool = True,
    ) -> None:
        for mod in (image_vae, audio_vae):
            if isinstance(mod, nn.Module):
                mod.eval().requires_grad_(False)
        self.image_vae = image_vae
        self.audio_vae = audio_vae
        self.custom_encoder = custom_encoder
        self.offload_to_cpu = bool(offload_to_cpu)
        self._node_local_group = node_local_group
        self._node_src_rank = node_src_rank
        self._is_node_encoder_owner = bool(is_node_encoder_owner)
        self.encode_calls = 0
        self.total_encode_seconds = 0.0

    @classmethod
    def from_pretrained(
        cls,
        model_root: str | Path,
        *,
        device: torch.device | str = "cpu",
        offload_to_cpu: bool = False,
        node_local_group: Any = None,
        node_src_rank: int | None = None,
        is_node_encoder_owner: bool = True,
    ) -> Magi2ReferenceVAEEncoder:
        if not is_node_encoder_owner:
            return cls(
                offload_to_cpu=offload_to_cpu,
                node_local_group=node_local_group,
                node_src_rank=node_src_rank,
                is_node_encoder_owner=False,
            )
        from vllm_omni.diffusion.models.lance.wan_vae import LanceWanVAE
        from vllm_omni.diffusion.models.magi2.ear_vae import Magi2EarVAE
        from vllm_omni.diffusion.models.magi2.pipeline import _use_reference_latent_scale

        root = Path(model_root).expanduser().resolve()
        wan_candidates = (root / "vae" / "Wan2.2_VAE.pth", root.parent / "vae" / "Wan2.2_VAE.pth")
        wan_ckpt = next((c for c in wan_candidates if c.is_file()), None)
        ear_dir = next((p for p in (root / "ear_vae", root.parent / "ear_vae") if p.is_dir()), None)
        stats_path = next(
            (
                p
                for p in (
                    root / "audio_latent_stats.safetensors",
                    root / "base" / "audio_latent_stats.safetensors",
                    root.parent / "base" / "audio_latent_stats.safetensors",
                )
                if p.is_file()
            ),
            None,
        )
        if wan_ckpt is None:
            raise FileNotFoundError(f"MAGI-2 R2V requires Wan2.2 VAE checkpoint under {root} or {root.parent}.")
        if ear_dir is None:
            raise FileNotFoundError(f"MAGI-2 R2V requires EAR VAE directory under {root} or {root.parent}.")
        if stats_path is None:
            raise FileNotFoundError(
                f"MAGI-2 R2V requires audio_latent_stats.safetensors under {root} or {root.parent}."
            )

        image_vae = LanceWanVAE(str(wan_ckpt), dtype=torch.float32, device="cpu")
        _use_reference_latent_scale(image_vae)
        image_vae.retain_encoder_only()
        image_vae.eval().requires_grad_(False)
        if str(device) != "cpu":
            image_vae.to(device)

        audio_vae = Magi2EarVAE(ear_dir, stats_path, device=device)
        audio_vae.retain_encoder_only()
        audio_vae.eval().requires_grad_(False)
        return cls(
            image_vae=image_vae,
            audio_vae=audio_vae,
            offload_to_cpu=offload_to_cpu,
            node_local_group=node_local_group,
            node_src_rank=node_src_rank,
            is_node_encoder_owner=True,
        )

    def _encode_one_uncached(self, spec_obj: dict[str, Any], dev: torch.device) -> Magi2References:
        t0 = time.perf_counter()
        if self.custom_encoder is not None:
            refs = self.custom_encoder(spec_obj, dev)
            if not isinstance(refs, Magi2References):
                raise TypeError(f"custom ref_vae_encoder must return Magi2References, got {type(refs)!r}.")
            self.encode_calls += 1
            self.total_encode_seconds += time.perf_counter() - t0
            return refs.to(dev)

        from vllm_omni.diffusion.models.magi2.references import (
            build_reference_groups,
            load_reference_audio,
            prepare_reference_image,
            prepare_reference_video,
            split_groups,
        )

        groups = build_reference_groups(
            spec_obj.get("images") or [],
            spec_obj.get("videos") or [],
            spec_obj.get("audios") or [],
            spec_obj.get("reference_groups"),
        )
        images, videos, audios, parents, own_track = split_groups(groups)

        ref_images: list[torch.Tensor] = []
        ref_videos: list[torch.Tensor] = []
        ref_audios: list[torch.Tensor] = []

        on_gpu = is_cuda_available and dev.type == get_device_name()
        with torch.no_grad():
            if images or videos:
                _assert_frozen_eval(self.image_vae)
                moved = False
                if self.offload_to_cpu and isinstance(self.image_vae, nn.Module) and on_gpu:
                    self.image_vae.to(dev)
                    moved = True
                try:
                    vae_dev = next(self.image_vae.parameters()).device if isinstance(self.image_vae, nn.Module) else dev
                    for img in images:
                        frames = prepare_reference_image(img)
                        pixels = torch.as_tensor(frames, device=vae_dev).permute(3, 0, 1, 2).unsqueeze(0)
                        pixels = pixels.to(torch.float32).div_(127.5).sub_(1.0)
                        lat = self.image_vae.encode_video(pixels, use_sample=False)[0].detach().clone().float()
                        if not torch.isfinite(lat).all():
                            raise FloatingPointError("Wan2.2 VAE returned nonfinite ref_image latent.")
                        ref_images.append(lat)
                    for vid in videos:
                        frames = prepare_reference_video(vid)
                        pixels = torch.as_tensor(frames, device=vae_dev).permute(3, 0, 1, 2).unsqueeze(0)
                        pixels = pixels.to(torch.float32).div_(127.5).sub_(1.0)
                        lat = self.image_vae.encode_video(pixels, use_sample=False)[0].detach().clone().float()
                        if not torch.isfinite(lat).all():
                            raise FloatingPointError("Wan2.2 VAE returned nonfinite ref_video latent.")
                        ref_videos.append(lat)
                finally:
                    if moved:
                        self.image_vae.to("cpu")
                        get_torch_device().empty_cache()

            if audios:
                _assert_frozen_eval(self.audio_vae)
                moved = False
                if self.offload_to_cpu and isinstance(self.audio_vae, nn.Module) and on_gpu:
                    self.audio_vae.to(dev)
                    moved = True
                try:
                    for path, own in zip(audios, own_track, strict=True):
                        wav = load_reference_audio(path, own_track=own)
                        lat = self.audio_vae.encode(torch.from_numpy(wav).to(dev)).detach().clone().float()
                        if not torch.isfinite(lat).all():
                            raise FloatingPointError("EAR VAE returned nonfinite ref_audio latent.")
                        ref_audios.append(lat)
                finally:
                    if moved:
                        self.audio_vae.to("cpu")
                        get_torch_device().empty_cache()

        self.encode_calls += 1
        self.total_encode_seconds += time.perf_counter() - t0
        return Magi2References(audios=ref_audios, images=ref_images, videos=ref_videos, audio_parents=parents).to(dev)

    def encode_batch(
        self,
        specs: Sequence[tuple[str, dict[str, Any] | None]],
        device: torch.device | str,
    ) -> list[Magi2References | None]:
        """Encode reference latents for a batch, deduplicating by ``ref_digest`` within the batch."""
        dev = torch.device(device)
        if self._node_local_group is not None:
            import torch.distributed as dist

            world_local = dist.get_world_size(self._node_local_group)
            gathered: list[list[tuple[str, dict[str, Any] | None]] | None] = [None] * world_local
            dist.all_gather_object(gathered, list(specs), group=self._node_local_group)
            if self._is_node_encoder_owner:
                encoded_cpu: dict[str, dict[str, Any]] = {}
                for rank_specs in gathered:
                    for digest, spec_obj in rank_specs or ():
                        if spec_obj is not None and digest not in encoded_cpu:
                            encoded_cpu[digest] = self._encode_one_uncached(spec_obj, dev).to_cpu_dict()
            else:
                encoded_cpu = None
            box = [encoded_cpu]
            dist.broadcast_object_list(box, src=self._node_src_rank, group=self._node_local_group)
            shared_cpu: dict[str, dict[str, Any]] = box[0]
            return [
                (Magi2References.from_cpu_dict(shared_cpu[digest], dev) if spec_obj is not None else None)
                for digest, spec_obj in specs
            ]

        local_map: dict[str, Magi2References] = {}
        out: list[Magi2References | None] = []
        for digest, spec_obj in specs:
            if spec_obj is None:
                out.append(None)
                continue
            if digest not in local_map:
                local_map[digest] = self._encode_one_uncached(spec_obj, dev)
            out.append(local_map[digest])
        return out


def _resolve_text_encoder_path(model_config: Any) -> Path | None:
    override_cfg = getattr(model_config, "override_config", None) or {}
    if isinstance(override_cfg, Mapping) and override_cfg.get("text_encoder_path"):
        return Path(str(override_cfg["text_encoder_path"])).expanduser().resolve()
    local_path = getattr(model_config, "local_path", None) or getattr(model_config, "path", None)
    if local_path:
        root = Path(str(local_path)).expanduser().resolve()
        for rel in ("text_encoder", "../text_encoder"):
            candidate = (root / rel).resolve()
            if (candidate / "config.json").is_file():
                return candidate
    return None


def _init_node_local_group_if_needed() -> tuple[Any, int | None, bool]:
    import torch.distributed as dist

    if not dist.is_initialized():
        return None, None, True
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    # Ray workers inherit the launcher task's Slurm IDs, not the GPU worker's local rank.
    local_size = int(
        os.environ.get("RAY_LOCAL_WORLD_SIZE")
        or os.environ.get("LOCAL_WORLD_SIZE")
        or os.environ.get("SLURM_NTASKS_PER_NODE", "1")
    )
    if local_size < 1:
        raise ValueError("MAGI-2 node-local encoder requires a positive local world size.")
    node_group = None
    node_src = rank // local_size * local_size
    for start in range(0, world_size, local_size):
        group = dist.new_group(ranks=list(range(start, min(world_size, start + local_size))))
        if start == node_src:
            node_group = group
    return node_group, node_src, rank == node_src


def _encoder_group(engine: Any) -> tuple[Any, int | None, bool]:
    if not hasattr(engine, "_magi2_encoder_group"):
        engine._magi2_encoder_group = _init_node_local_group_if_needed()
    return engine._magi2_encoder_group


def get_or_init_magi2_text_encoder(engine: Any, device: torch.device) -> Magi2OnlineTextEncoder:
    """Return the actor-owned frozen on-demand text encoder, initializing it lazily if needed."""
    existing = getattr(engine, "_magi2_text_encoder", None)
    if existing is not None:
        if isinstance(existing, Magi2OnlineTextEncoder):
            return existing
        wrapped = Magi2OnlineTextEncoder(existing)
        engine._magi2_text_encoder = wrapped
        return wrapped

    override_cfg = getattr(engine.model_config, "override_config", None) or {}
    if isinstance(override_cfg, Mapping) and override_cfg.get("text_encoder") is not None:
        enc_obj = override_cfg["text_encoder"]
        wrapped = enc_obj if isinstance(enc_obj, Magi2OnlineTextEncoder) else Magi2OnlineTextEncoder(enc_obj)
        engine._magi2_text_encoder = wrapped
        return wrapped

    encoder_path = _resolve_text_encoder_path(engine.model_config)
    if encoder_path is None:
        raise FileNotFoundError(
            "MAGI-2 on-demand raw-prompt encoding could not locate Qwen3.5-27B text_encoder; "
            "set actor_rollout_ref.model.override_config.text_encoder_path or provide <model_path>/text_encoder."
        )
    raw_te_dev = (
        str(override_cfg["text_encoder_device"])
        if isinstance(override_cfg, Mapping) and override_cfg.get("text_encoder_device")
        else None
    )
    if raw_te_dev == "cuda_offload_node0":
        node_group, node_src, is_owner = _encoder_group(engine)
        if node_group is not None:
            enc_mod = (
                Magi2OnlineTextEncoder.from_pretrained(encoder_path, device="cpu", dtype=torch.bfloat16).encoder
                if is_owner
                else None
            )
            wrapped = Magi2OnlineTextEncoder(
                enc_mod,
                offload_to_cpu=True,
                node_local_group=node_group,
                node_src_rank=node_src,
                is_node_encoder_owner=is_owner,
            )
        else:
            base_wrap = Magi2OnlineTextEncoder.from_pretrained(encoder_path, device="cpu", dtype=torch.bfloat16)
            base_wrap.offload_to_cpu = True
            wrapped = base_wrap
    elif raw_te_dev == "cuda_offload":
        wrapped = Magi2OnlineTextEncoder.from_pretrained(encoder_path, device="cpu", dtype=torch.bfloat16)
        wrapped.offload_to_cpu = True
    else:
        encoder_device = torch.device(raw_te_dev) if raw_te_dev else device
        wrapped = Magi2OnlineTextEncoder.from_pretrained(encoder_path, device=encoder_device, dtype=torch.bfloat16)
    engine._magi2_text_encoder = wrapped
    return wrapped


def get_or_init_magi2_ref_vae_encoder(engine: Any, device: torch.device) -> Magi2ReferenceVAEEncoder:
    """Return the actor-owned frozen on-demand R2V reference VAE encoder, initializing lazily if needed."""
    existing = getattr(engine, "_magi2_ref_vae_encoder", None)
    if existing is not None:
        return existing

    override_cfg = getattr(engine.model_config, "override_config", None) or {}
    if isinstance(override_cfg, Mapping) and override_cfg.get("ref_vae_encoder") is not None:
        enc_obj = override_cfg["ref_vae_encoder"]
        wrapped = (
            enc_obj
            if isinstance(enc_obj, Magi2ReferenceVAEEncoder)
            else Magi2ReferenceVAEEncoder(custom_encoder=enc_obj)
        )
        engine._magi2_ref_vae_encoder = wrapped
        return wrapped

    model_root = getattr(engine.model_config, "local_path", None) or getattr(engine.model_config, "path", None)
    if not model_root:
        raise FileNotFoundError("MAGI-2 R2V reference encoding requires actor_rollout_ref.model.path.")
    raw_dev = (
        str(override_cfg["text_encoder_device"])
        if isinstance(override_cfg, Mapping) and override_cfg.get("text_encoder_device")
        else None
    )
    if raw_dev == "cuda_offload_node0":
        te = getattr(engine, "_magi2_text_encoder", None)
        if te is not None and te._node_local_group is not None:
            node_group, node_src, is_owner = te._node_local_group, te._node_src_rank, te._is_node_encoder_owner
        else:
            node_group, node_src, is_owner = _encoder_group(engine)
        wrapped = Magi2ReferenceVAEEncoder.from_pretrained(
            model_root,
            device="cpu",
            offload_to_cpu=True,
            node_local_group=node_group,
            node_src_rank=node_src,
            is_node_encoder_owner=is_owner,
        )
    elif raw_dev == "cuda_offload":
        wrapped = Magi2ReferenceVAEEncoder.from_pretrained(model_root, device="cpu", offload_to_cpu=True)
    else:
        target_dev = torch.device(raw_dev) if raw_dev else device
        wrapped = Magi2ReferenceVAEEncoder.from_pretrained(model_root, device=target_dev, offload_to_cpu=False)
    engine._magi2_ref_vae_encoder = wrapped
    return wrapped


def _extract_non_tensor_list(micro_batch: TensorDict | Mapping[str, Any], key: str) -> list[Any] | None:
    raw = None
    if isinstance(micro_batch, TensorDict):
        if key in micro_batch.keys():
            raw = micro_batch[key]
        else:
            raw = tu.get_non_tensor_data(micro_batch, key, default=None)
    else:
        raw = micro_batch.get(key)
    if raw is None:
        return None
    if hasattr(raw, "tolist"):
        vals = raw.tolist()
        return vals if isinstance(vals, list) else [vals]
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, Sequence):
        return list(raw)
    return [raw]


def _extract_raw_prompts_from_batch(micro_batch: TensorDict | Mapping[str, Any]) -> list[str] | None:
    vals = _extract_non_tensor_list(micro_batch, "raw_prompt")
    if vals is None:
        return None
    prompts = [str(x) for x in vals]
    if isinstance(micro_batch, TensorDict) and micro_batch.batch_size:
        expected = int(micro_batch.batch_size[0])
        if len(prompts) != expected:
            raise ValueError(
                f"Per-sample 'raw_prompt' length ({len(prompts)}) does not match micro-batch size ({expected}); "
                "store per-sample prompts via DataProto.non_tensor_batch or NonTensorStack."
            )
    return prompts


def resolve_batch_prompt_embeds(
    engine: Any,
    micro_batch: TensorDict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Resolve ``(prompt_embeds, prompt_embeds_mask)`` by on-demand encoding raw prompts or reading existing embeds."""
    prompt_embeds, prompt_mask = engine._prepare_prompt_tensor(
        tu.get(micro_batch, "prompt_embeds"),
        tu.get(micro_batch, "prompt_embeds_mask"),
        "prompt_embeds",
    )
    if prompt_embeds is not None:
        return prompt_embeds.to(device=device), (prompt_mask.to(device=device) if prompt_mask is not None else None)

    raw_prompts = _extract_raw_prompts_from_batch(micro_batch)
    if not raw_prompts:
        raise KeyError(
            "MAGI-2 micro-batch requires 'raw_prompt' for on-demand Qwen3.5-27B encoding "
            "(or pre-supplied 'prompt_embeds')."
        )
    encoder = get_or_init_magi2_text_encoder(engine, device)
    return encoder.encode_batch(raw_prompts, device=device)


def resolve_batch_conditions(
    engine: Any,
    micro_batch: TensorDict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, list[Magi2References | None], list[str]]:
    """Resolve text embeddings plus optional per-sample R2V ``Magi2References`` and digests.

    Zero-overhead off-path for T2VA-only nodes/batches: when no rank sharing a
    ``node_local_group`` carries a non-empty ``ref_spec``, reference VAEs are never
    initialized or invoked. When mixed T2VA/R2V ranks share ``node_local_group``,
    all ranks in that node participate synchronously in the node-local VAE collective
    so no rank can deadlock.
    """
    pre_refs = _extract_non_tensor_list(micro_batch, "ref_latents")
    raw_specs = _extract_non_tensor_list(micro_batch, "ref_spec")
    raw_digests = _extract_non_tensor_list(micro_batch, "ref_digest")

    has_spec = raw_specs is not None and any(isinstance(s, str) and s.strip() for s in raw_specs)
    override_cfg = getattr(engine.model_config, "override_config", None) or {}

    parsed_specs: list[tuple[str, dict[str, Any] | None]] = []
    groups_list: list[list[dict[str, Any]] | None] = []
    digests_out: list[str] = []

    if has_spec:
        assert raw_specs is not None
        use_custom_vae = isinstance(override_cfg, Mapping) and override_cfg.get("ref_vae_encoder") is not None
        build_groups_fn = None
        for idx, raw_s in enumerate(raw_specs):
            s = str(raw_s).strip() if raw_s is not None else ""
            if not s:
                parsed_specs.append(("", None))
                groups_list.append(None)
                digests_out.append("")
                continue
            spec_obj = json.loads(s)
            digest = (
                str(raw_digests[idx]).strip()
                if (raw_digests is not None and idx < len(raw_digests) and str(raw_digests[idx]).strip())
                else hashlib.sha256(s.encode("utf-8")).hexdigest()
            )
            parsed_specs.append((digest, spec_obj))
            digests_out.append(digest)
            if use_custom_vae:
                # Lightweight CPU test encoders pass structured groups directly without filesystem ffmpeg probes.
                groups_list.append(spec_obj.get("reference_groups") or [spec_obj])
            else:
                if build_groups_fn is None:
                    from vllm_omni.diffusion.models.magi2.references import build_reference_groups

                    build_groups_fn = build_reference_groups
                groups_list.append(
                    build_groups_fn(
                        spec_obj.get("images") or [],
                        spec_obj.get("videos") or [],
                        spec_obj.get("audios") or [],
                        spec_obj.get("reference_groups"),
                    )
                )

    prompt_embeds, prompt_mask = engine._prepare_prompt_tensor(
        tu.get(micro_batch, "prompt_embeds"),
        tu.get(micro_batch, "prompt_embeds_mask"),
        "prompt_embeds",
    )
    if prompt_embeds is not None:
        te_encoder = getattr(engine, "_magi2_text_encoder", None)
        embeds = prompt_embeds.to(device=device)
        mask = prompt_mask.to(device=device) if prompt_mask is not None else None
    else:
        raw_prompts = _extract_raw_prompts_from_batch(micro_batch)
        if not raw_prompts:
            raise KeyError("MAGI-2 micro-batch requires 'raw_prompt' (or pre-supplied 'prompt_embeds').")
        te_encoder = get_or_init_magi2_text_encoder(engine, device)
        if has_spec:
            embeds, mask = te_encoder.encode_batch(
                raw_prompts, device=device, groups_list=groups_list, digests=digests_out
            )
        else:
            embeds, mask = te_encoder.encode_batch(raw_prompts, device=device)

    bsz = int(embeds.shape[0])
    if not parsed_specs:
        parsed_specs = [("", None)] * bsz
        digests_out = [str(d) for d in raw_digests[:bsz]] if raw_digests is not None else [""] * bsz

    cached = pre_refs if pre_refs is not None else [None] * bsz
    pending = [
        ("", None) if isinstance(ref, Magi2References) and ref.has_refs else spec
        for ref, spec in zip(cached, parsed_specs, strict=True)
    ]
    local_needs_vae = any(spec is not None for _, spec in pending)
    node_needs_vae = local_needs_vae
    node_group = getattr(te_encoder, "_node_local_group", None)
    if node_group is None and _cfg_get(override_cfg, "text_encoder_device", None) == "cuda_offload_node0":
        node_group, _, _ = _encoder_group(engine)
    if node_group is not None:
        import torch.distributed as dist

        world_local = dist.get_world_size(node_group)
        flags: list[bool] = [False] * world_local
        dist.all_gather_object(flags, local_needs_vae, group=node_group)
        node_needs_vae = any(flags)

    # Even ranks with only cached references must join the owner's gather and broadcast.
    refs_list = [None] * bsz
    if node_needs_vae:
        vae_enc = get_or_init_magi2_ref_vae_encoder(engine, device)
        refs_list = vae_enc.encode_batch(pending, device=device)
    for idx, ref in enumerate(cached):
        if isinstance(ref, Magi2References) and ref.has_refs:
            refs_list[idx] = ref.to(device)

    return embeds, mask, refs_list, digests_out
