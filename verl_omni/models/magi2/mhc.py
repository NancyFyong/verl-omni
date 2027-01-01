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
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""No-grad BF16 stream mixing, adapted from vLLM-Omni's MAGI-2 deterministic pre-mix.
https://github.com/aoshen02/vllm-omni/blob/164cba871694c42b8db5818aa7229be337cc1208/vllm_omni/diffusion/models/magi2/layers/cuda/exact_det_kernels.py
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pre_kernel(x, weights, out, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * block + tl.arange(0, block)
    acc = tl.zeros((block,), dtype=tl.float32)
    for i in tl.static_range(4):
        weight = tl.load(weights + row * 4 + i).to(tl.float32)
        value = tl.load(x + (row * 4 + i) * width + col).to(tl.float32)
        acc += weight * value
    tl.store(out + row * width + col, acc.to(tl.bfloat16))


@triton.jit
def _post_kernel(residual, branch, post, out, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * block + tl.arange(0, block)
    value = tl.load(branch + row * width + col).to(tl.float32)
    for i in tl.static_range(4):
        offset = (row * 4 + i) * width + col
        weight = tl.load(post + row * 4 + i).to(tl.float32)
        result = tl.load(residual + offset) + weight * value
        tl.store(out + offset, result.to(tl.bfloat16))


def pre_mix(streams: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Contract contiguous BF16 [rows, 4, 6144] streams with one set of weights per row."""
    rows, n, width = streams.shape
    if (n, width) != (4, 6144) or not streams.is_contiguous() or weights.shape != (rows, n):
        raise ValueError("Expected contiguous MAGI-2 streams and four weights per row")
    result = streams.new_empty((rows, width))
    _pre_kernel[(rows, width // 1024)](streams, weights.contiguous(), result, width, 1024, num_warps=4)
    return result


def post_mix(residual: torch.Tensor, branch: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    """Add the weighted BF16 branch to the FP32 bmm result and cast once to BF16."""
    rows, n, width = residual.shape
    if (
        (n, width) != (4, 6144)
        or not residual.is_contiguous()
        or branch.shape != (rows, width)
        or post.shape != (rows, n)
    ):
        raise ValueError("Expected the MAGI-2 residual layout, one branch and four weights per row")
    result = torch.empty_like(residual, dtype=torch.bfloat16)
    _post_kernel[(rows, width // 1024)](
        residual, branch.contiguous(), post.contiguous(), result, width, 1024, num_warps=4, enable_fp_fusion=False
    )
    return result
