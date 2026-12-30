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
"""Raw-prompt dataset and on-demand frozen Qwen3.5-27B text encoder for MAGI-2 Stage 2."""

from __future__ import annotations

import csv
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from tensordict import TensorDict
from torch import nn
from torch.utils.data import Dataset
from verl.utils.tensor import tensordict_utils as tu

__all__ = [
    "MAGI2_QWEN_FEATURE_DIM",
    "MAGI2_QWEN_FEATURE_LAYER",
    "Magi2OnlineTextEncoder",
    "Magi2RawPromptDataset",
    "get_or_init_magi2_text_encoder",
    "magi2_raw_prompt_collate_fn",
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


class Magi2RawPromptDataset(Dataset):
    """Raw-text prompt dataset for MAGI-2 Stage 2 on-demand Qwen3.5-27B encoding.

    Reads ``.parquet``, ``.jsonl``, ``.json``, ``.csv``, or ``.txt`` prompt manifests directly
    without requiring any precomputed text-embedding cache.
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

        records: list[dict[str, Any]] = []
        for path in _expand_input_paths(data_files):
            for row in _read_rows_from_file(path):
                prompt = _extract_prompt(row, prompt_key)
                uid = _extract_uid(row, len(records))
                entry: dict[str, Any] = {
                    "raw_prompt": prompt,
                    "uid": uid,
                    "task": str(row.get("task", "") or ""),
                    "source": str(row.get("source", "") or ""),
                }
                if self.emit_sample_clip_geometry:
                    for src_key, dst_key in (
                        ("width", "clip_width"),
                        ("height", "clip_height"),
                        ("seconds", "clip_seconds"),
                    ):
                        if row.get(src_key) is not None and str(row.get(src_key)).strip() != "":
                            entry[dst_key] = row[src_key]
                records.append(entry)
                if max_samples is not None and int(max_samples) > 0 and len(records) >= int(max_samples):
                    break
            if max_samples is not None and int(max_samples) > 0 and len(records) >= int(max_samples):
                break

        if not records:
            raise ValueError(f"Magi2RawPromptDataset found zero valid raw prompts in {data_files!r}.")
        self._records = records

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
    """Collate raw-prompt records into a batch with ``sample_index`` tensor and ``raw_prompt``/``uid``."""
    if not features:
        raise ValueError("magi2_raw_prompt_collate_fn received an empty batch.")
    batch: dict[str, Any] = {
        "sample_index": torch.stack([f["sample_index"] for f in features], dim=0),
        "raw_prompt": np.array([f["raw_prompt"] for f in features], dtype=object),
        "uid": np.array([f["uid"] for f in features], dtype=object),
        "task": np.array([f.get("task", "") for f in features], dtype=object),
        "source": np.array([f.get("source", "") for f in features], dtype=object),
    }
    for scalar_key in ("clip_width", "clip_height", "clip_seconds"):
        present = [scalar_key in f for f in features]
        if any(present):
            if not all(present):
                raise ValueError(f"Either all or none of the samples in a batch must provide {scalar_key!r}.")
            batch[scalar_key] = torch.stack([f[scalar_key] for f in features], dim=0)
    return batch


def _assert_frozen_eval(module: Any) -> None:
    if isinstance(module, nn.Module):
        if module.training:
            raise RuntimeError("MAGI-2 online text encoder must stay in eval() mode.")
        trainable = [name for name, p in module.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(f"MAGI-2 online text encoder must be frozen; found trainable params: {trainable[:4]}")


class Magi2OnlineTextEncoder:
    """Frozen on-demand text encoder yielding BF16 ``[1, L, D]`` features and bool ``[1, L]`` masks.

    Wraps native ``vllm_omni.diffusion.models.magi2.text_encoder.Magi2TextEncoder`` (Qwen3.5-27B,
    ``FEATURE_LAYER=61``, ``FEATURE_DIM=5120``) for real training, or accepts a lightweight frozen
    encoder module/callable for deterministic CPU and multi-GPU smoke tests.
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

    def _encode_one_uncached(self, prompt: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        _assert_frozen_eval(self.encoder)
        t0 = time.perf_counter()
        with torch.no_grad():
            if hasattr(self.encoder, "encode"):
                raw = self.encoder.encode(prompt)
            elif callable(self.encoder):
                raw = self.encoder(prompt)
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

    def _encode_unique_texts_with_offload(
        self, unique_texts: list[str], dev: torch.device
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        # Stage frozen Qwen3.5-27B onto GPU only for the encode burst, then immediately return to CPU.
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        moved = False
        if self.offload_to_cpu and isinstance(self.encoder, nn.Module) and dev.type == "cuda":
            self.encoder.to(dev)
            moved = True
        try:
            for text in unique_texts:
                self.unique_prompts_encoded += 1
                feat, mask = self._encode_one_uncached(text, dev)
                out[text] = (feat.cpu(), mask.cpu()) if self._node_local_group is not None else (feat, mask)
        finally:
            if moved:
                self.encoder.to("cpu")
                torch.cuda.empty_cache()
        return out

    def _encode_list(self, prompts: Sequence[str], dev: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
        texts = [str(p) for p in prompts]
        if self._node_local_group is not None:
            import torch.distributed as dist

            world_local = dist.get_world_size(self._node_local_group)
            gathered_prompts: list[list[str] | None] = [None] * world_local
            dist.all_gather_object(gathered_prompts, texts, group=self._node_local_group)
            if self._is_node_encoder_owner:
                uniq: list[str] = []
                seen: set[str] = set()
                for group_texts in gathered_prompts:
                    for t in group_texts or ():
                        if t not in seen:
                            seen.add(t)
                            uniq.append(t)
                encoded_map = self._encode_unique_texts_with_offload(uniq, dev)
            else:
                encoded_map = None
            box = [encoded_map]
            dist.broadcast_object_list(box, src=self._node_src_rank, group=self._node_local_group)
            shared_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = box[0]
            return [
                (shared_map[t][0].to(device=dev, dtype=self.dtype), shared_map[t][1].to(device=dev, dtype=torch.bool))
                for t in texts
            ]

        uniq_local = list(dict.fromkeys(texts))
        local_map = self._encode_unique_texts_with_offload(uniq_local, dev)
        return [local_map[t] for t in texts]

    def encode_single(self, prompt: str, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one raw prompt into non-inference BF16 ``[1, L, D]`` and bool ``[1, L]``."""
        dev = torch.device(device)
        return self._encode_list([prompt], dev)[0]

    def encode_batch(self, prompts: Sequence[str], device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of raw prompts, deduplicating identical prompts within the batch only."""
        if not prompts:
            raise ValueError("Cannot encode an empty prompt batch.")
        dev = torch.device(device)
        encoded = self._encode_list(prompts, dev)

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
        import os
        import torch.distributed as dist

        if dist.is_initialized():
            world_size = dist.get_world_size()
            rank = dist.get_rank()
            local_world_size = int(os.environ.get("SLURM_NTASKS_PER_NODE", os.environ.get("LOCAL_WORLD_SIZE", "1")))
            local_rank = int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", str(rank % max(1, local_world_size)))))
            num_nodes = max(1, world_size // max(1, local_world_size))
            my_node = rank // max(1, local_world_size)
            node_group = None
            node_src = my_node * local_world_size
            for n_idx in range(num_nodes):
                ranks = list(range(n_idx * local_world_size, min(world_size, (n_idx + 1) * local_world_size)))
                grp = dist.new_group(ranks=ranks)
                if n_idx == my_node:
                    node_group = grp
            is_owner = local_rank == 0
            if is_owner:
                base_wrap = Magi2OnlineTextEncoder.from_pretrained(encoder_path, device="cpu", dtype=torch.bfloat16)
                enc_mod = base_wrap.encoder
            else:
                enc_mod = None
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


def _extract_raw_prompts_from_batch(micro_batch: TensorDict | Mapping[str, Any]) -> list[str] | None:
    raw = None
    if isinstance(micro_batch, TensorDict):
        if "raw_prompt" in micro_batch.keys():
            raw = micro_batch["raw_prompt"]
        else:
            raw = tu.get_non_tensor_data(micro_batch, "raw_prompt", default=None)
    else:
        raw = micro_batch.get("raw_prompt")
    if raw is None:
        return None
    if hasattr(raw, "tolist"):
        prompts = [str(x) for x in raw.tolist()]
    elif isinstance(raw, str):
        prompts = [raw]
    elif isinstance(raw, Sequence):
        prompts = [str(x) for x in raw]
    else:
        prompts = [str(raw)]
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
