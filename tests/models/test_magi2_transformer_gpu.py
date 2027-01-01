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

from unittest.mock import patch

import pytest
import torch
from verl.utils.distributed.device import get_device_name

from tests.models.test_magi2_transformer_on_cpu import _check_sink_attention, _check_trainable_velocity
from tests.utils.gpu_test_topology import enabled_gpu_count
from verl_omni.models.magi2.attention import attention_with_sinks

pytestmark = pytest.mark.skipif(
    get_device_name() != "cuda" or not enabled_gpu_count(), reason="MAGI-2 uses vLLM's CUDA FlashAttention"
)


def test_flash_attention_sink_gradients() -> None:
    _check_sink_attention(torch.device(get_device_name()))


def test_flash_attention_rejects_trainable_sinks() -> None:
    device = torch.device(get_device_name())
    qkv = torch.randn(16, 2, 128, device=device, dtype=torch.bfloat16)
    sinks = torch.zeros(2, device=device, requires_grad=True)
    output = attention_with_sinks(qkv, qkv, qkv, sinks)
    with pytest.raises(NotImplementedError, match="frozen"):
        output.sum().backward()


def test_magi2_checkpointed_lora_update() -> None:
    _check_trainable_velocity(torch.device(get_device_name()))


def test_fused_swiglu7_matches_eager_at_clamp_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    from verl_omni.models.magi2 import swiglu7
    from verl_omni.models.magi2.transformer import _swiglu

    device = torch.device(get_device_name())
    edges = torch.tensor([-9, -7, -6.96875, -1, -0.0, 0, 1, 6.96875, 7, 9], dtype=torch.bfloat16, device=device)
    pairs = torch.cartesian_prod(edges, edges)
    # Include a masked tail and a noncontiguous upstream gradient.
    inputs = pairs.repeat_interleave(1025, dim=1).contiguous().requires_grad_()
    grad = torch.randn(1025, len(pairs), dtype=inputs.dtype, device=device).T
    monkeypatch.delenv("MAGI2_FUSED_SWIGLU", raising=False)
    expected = _swiglu(inputs)
    ref_grad = torch.autograd.grad(expected, inputs, grad)[0]

    monkeypatch.setenv("MAGI2_FUSED_SWIGLU", "1")
    if torch.__version__.split("+", 1)[0] != "2.14.0":
        with pytest.raises(RuntimeError, match="clamp boundary"):
            _swiglu(inputs)
        return
    with patch.object(swiglu7, "fused_swiglu7", wraps=swiglu7.fused_swiglu7) as dispatch:
        actual = _swiglu(inputs)
        dispatch.assert_called_once()
    actual_grad = torch.autograd.grad(actual, inputs, grad)[0]
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(actual_grad.view(torch.int16), ref_grad.view(torch.int16))


def test_mhc_preserves_native_reduction_and_gradient_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from verl_omni.models.magi2 import mhc
    from verl_omni.models.magi2.config import Magi2Architecture
    from verl_omni.models.magi2.transformer import _HyperConnection, _ModalityOrder

    device = torch.device(get_device_name())
    layer = _HyperConnection(Magi2Architecture(), 1).to(device)
    streams = torch.randn(128, 4, 6144, device=device, dtype=torch.bfloat16, requires_grad=True)
    order = _ModalityOrder.from_labels(torch.zeros(128, device=device, dtype=torch.long))
    monkeypatch.setenv("MAGI2_MHC_COMBINE_CHUNK_ROWS", "0")
    monkeypatch.setenv("MAGI2_CKPT_BLOCK_SIZE", "1")
    monkeypatch.delenv("MAGI2_FUSED_MHC", raising=False)

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        combined, post, mix = layer(streams, order)
        return combined, layer.combine(streams, combined, post, mix)

    with torch.no_grad():
        expected = run()
    monkeypatch.setenv("MAGI2_FUSED_MHC", "1")
    with (
        patch.object(mhc, "pre_mix", wraps=mhc.pre_mix) as pre,
        patch.object(mhc, "post_mix", wraps=mhc.post_mix) as post,
    ):
        with torch.no_grad():
            for actual, ref in zip(run(), expected, strict=True):
                assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
        pre.assert_called_once()
        post.assert_called_once()
        (grad,) = torch.autograd.grad(run()[1].float().sum(), streams)
        assert torch.isfinite(grad).all() and grad.count_nonzero()
        monkeypatch.setenv("MAGI2_CKPT_BLOCK_SIZE", "2")
        with torch.no_grad():
            run()
        assert pre.call_count == post.call_count == 1
