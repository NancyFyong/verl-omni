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
"""CLI to export MAGI-2 AnyFlow 2.0 EMA backbone LoRA + 4-interval folded FP32 readouts for vLLM-Omni."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors import safe_open

from verl_omni.pipelines.magi2_anyflow2 import ReadoutSpec, export_magi2_anyflow2_for_vllm
from verl_omni.pipelines.magi2_dmd2.diffusers_training_adapter import resolve_magi2_index_path


def _load_base_output_weights(model_dir: Path):
    index_path = resolve_magi2_index_path(model_dir)
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    v_key = "post_adapter.final_linear_video.weight"
    a_key = "post_adapter.final_linear_audio.weight"
    weights = []
    for key in (v_key, a_key):
        shard = index_path.parent / weight_map[key]
        with safe_open(shard, framework="pt", device="cpu") as f:
            weights.append(f.get_tensor(key).float())
    return weights[0], weights[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MAGI-2 AnyFlow 2.0 EMA + 4-interval readouts.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--base-id", type=str, default="sand-ai/MAGI-2")
    parser.add_argument("--revision", type=str, required=True)
    parser.add_argument("--adapter-name", type=str, default="ema")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=64.0)
    parser.add_argument("--num-basis", type=int, default=128)
    args = parser.parse_args()

    w_v, w_a = _load_base_output_weights(args.model_dir)
    spec = ReadoutSpec(width=int(w_v.shape[1]), rank=args.rank, alpha=args.alpha, num_basis=args.num_basis)
    summary = export_magi2_anyflow2_for_vllm(
        args.input_dir,
        args.output_dir,
        base_weights=(w_v, w_a),
        spec=spec,
        base_id=args.base_id,
        revision=args.revision,
        adapter_name=args.adapter_name,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
