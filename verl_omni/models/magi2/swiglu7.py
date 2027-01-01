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

"""Opt-in MAGI-2 BF16 SwiGLU7 with a training backward and eager FP32 operation order.

The forward adapts vLLM-Omni's _swiglu7_exact_kernel from
https://github.com/aoshen02/vllm-omni/blob/164cba871694c42b8db5818aa7229be337cc1208/vllm_omni/diffusion/models/magi2/layers/cuda/exact_det_kernels.py
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _swiglu7_kernel(x, grad, out, width: tl.constexpr, backward: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * block + tl.arange(0, block)
    mask = col < width
    source = row * (2 * width) + col
    dest = row * width + col
    g = tl.load(x + source, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x + source + width, mask=mask, other=0.0).to(tl.float32)
    gate = tl.where(g > 7.0, 7.0, g)
    up = tl.where(u > 7.0, 7.0, tl.where(u < -7.0, -7.0, u)) + 1.0
    sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-1.702 * gate))
    if backward:
        dy = tl.load(grad + dest, mask=mask, other=0.0).to(tl.float32)
        inner = dy * up
        ds = ((inner * gate) * (1.0 - sig)) * sig
        # The tested stack gives zero clamp gradients exactly at either endpoint.
        dg = tl.where(g < 7.0, inner * sig + 1.702 * ds, 0.0)
        du = tl.where((u > -7.0) & (u < 7.0), dy * (gate * sig), 0.0)
        tl.store(out + source, dg, mask=mask)
        tl.store(out + source + width, du, mask=mask)
    else:
        tl.store(out + dest, (gate * sig) * up, mask=mask)


class _SwiGLU7(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        n, channels = x.shape
        width = channels // 2
        result = x.new_empty((n, width))
        _swiglu7_kernel[(n, triton.cdiv(width, 1024))](
            x, None, result, width, False, 1024, num_warps=4, enable_fp_fusion=False
        )
        ctx.save_for_backward(x)
        return result

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        n, width = grad.shape
        _swiglu7_kernel[(n, triton.cdiv(width, 1024))](
            x, grad.contiguous(), dx, width, True, 1024, num_warps=4, enable_fp_fusion=False
        )
        return dx


def fused_swiglu7(gate_up: torch.Tensor) -> torch.Tensor:
    """Map contiguous BF16 [rows, 2 * width] to [rows, width] without storing FP32 gates."""
    if not (gate_up.is_cuda and gate_up.dtype == torch.bfloat16 and gate_up.is_contiguous()):
        raise ValueError("Fused SwiGLU7 requires contiguous BF16 GPU inputs")
    if gate_up.ndim != 2 or not gate_up.numel() or gate_up.size(1) % 2:
        raise ValueError("Fused SwiGLU7 expects nonempty [rows, 2 * width] inputs")
    if torch.__version__.split("+", 1)[0] != "2.14.0":
        raise RuntimeError("MAGI2_FUSED_SWIGLU requires torch 2.14.0; verify clamp boundary gradients before porting")
    return _SwiGLU7.apply(gate_up)
