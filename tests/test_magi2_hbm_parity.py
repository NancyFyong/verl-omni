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
"""CPU bit-exact verification for MAGI2_MHC_COMBINE_CHUNK_ROWS and MAGI2_CKPT_BLOCK_SIZE (A4 HBM fix)."""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig

from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts
from verl_omni.models.magi2.transformer import Magi2ForTraining


def _tiny_8layer_arch() -> Magi2Architecture:
    return Magi2Architecture(
        layers=8,
        hidden=32,
        query_heads=2,
        kv_heads=1,
        head_dim=16,
        dense_intermediate=48,
        streams=4,
        modality_layers=(0, 1, 2, 3, 4, 5, 6, 7),
        expert_layers=(1, 2, 3, 4, 5, 6),
        experts=Magi2Experts(
            width=32,
            heads=2,
            count=4,
            top_k=2,
            intermediate=24,
            shared_intermediate=24,
            modality_intermediate=24,
            scale=1.0,
        ),
        video_channels=12,
        audio_channels=16,
        text_channels=24,
    )


def _build_model(seed: int = 123) -> Magi2ForTraining:
    torch.manual_seed(seed)
    model = Magi2ForTraining(_tiny_8layer_arch())
    with torch.no_grad():
        for _name, p in model.named_parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.02)
            else:
                p.zero_()
    model.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["attention.linear_qkv", "attention.linear_proj", "mlp.gate_up_proj", "mlp.down_proj"],
        lora_dropout=0.0,
        bias="none",
    )
    model.add_adapter(lora_cfg, adapter_name="default")
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_A." in name:
                p.normal_(0.0, 0.05)
            elif ".lora_B." in name:
                p.normal_(0.0, 0.02)
            p.requires_grad_(".lora_A.default." in name or ".lora_B.default." in name)
    model.set_adapter("default")
    model.enable_gradient_checkpointing()
    model.train()
    return model


def _run_once(
    monkeypatch: pytest.MonkeyPatch, *, block_size: int, chunk_rows: int, with_readout: bool
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    monkeypatch.setenv("MAGI2_CHECKPOINT_SAVE_ON_CPU", "0")
    monkeypatch.setenv("MAGI2_CKPT_BLOCK_SIZE", str(block_size))
    monkeypatch.setenv("MAGI2_MHC_COMBINE_CHUNK_ROWS", str(chunk_rows))
    model = _build_model(seed=409)
    gen = torch.Generator("cpu").manual_seed(99)
    valid = 15
    x = torch.randn((valid, 16), generator=gen, dtype=torch.float32).requires_grad_(True)
    text = torch.randn((3, 24), generator=gen, dtype=torch.bfloat16)
    coords = torch.zeros((valid, 10), dtype=torch.float32)
    coords[:, 4:7] = 1.0
    coords[:, 7:10] = 1.0
    coords[:, 0] = torch.arange(valid, dtype=torch.float32)
    modality = torch.tensor([0] * 8 + [1] * 4 + [2] * 3, dtype=torch.long)
    time_features = torch.randn((valid, 16), generator=gen, dtype=torch.float32)
    grad_out = torch.randn((valid, 16), generator=gen, dtype=torch.float32)

    if with_readout:
        rq = torch.randn((valid, 16), generator=gen, dtype=torch.float32)
        out = model(x, text, coords, modality, time_features, valid, readout_queries=rq)
    else:
        out = model(x, text, coords, modality, time_features, valid)
    (out * grad_out).sum().backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    assert grads and all(torch.isfinite(g).all() for g in grads.values())
    return out.detach().clone(), x.grad.detach().clone(), grads


@pytest.mark.parametrize("with_readout", [False, True])
def test_mhc_chunk_and_2level_ckpt_bit_exact(monkeypatch: pytest.MonkeyPatch, with_readout: bool) -> None:
    """Bit-exact torch.equal across block_size in {1,2,4} and chunk_rows in {0,4,6} (both DMD2 and AnyFlow2 readout)."""
    ref_out, ref_dx, ref_grads = _run_once(monkeypatch, block_size=1, chunk_rows=0, with_readout=with_readout)
    for blk, chk in ((1, 4), (1, 6), (2, 0), (2, 4), (4, 0), (4, 4), (4, 6)):
        out, dx, grads = _run_once(monkeypatch, block_size=blk, chunk_rows=chk, with_readout=with_readout)
        assert torch.equal(out, ref_out), f"out mismatch blk={blk} chk={chk} max={(out - ref_out).abs().max()}"
        assert torch.equal(dx, ref_dx), f"dx mismatch blk={blk} chk={chk} max={(dx - ref_dx).abs().max()}"
        for k, g_ref in ref_grads.items():
            assert torch.equal(grads[k], g_ref), f"grad mismatch {k} blk={blk} chk={chk}"


def test_2level_ckpt_with_frozen_input_x(monkeypatch: pytest.MonkeyPatch) -> None:
    """When x.requires_grad=False (e.g. DMD2 fake_phase / AnyFlow2), LoRA grads stay bit-exact with block_size=4."""
    def _run_frozen(blk: int, chk: int):
        monkeypatch.setenv("MAGI2_CHECKPOINT_SAVE_ON_CPU", "0")
        monkeypatch.setenv("MAGI2_CKPT_BLOCK_SIZE", str(blk))
        monkeypatch.setenv("MAGI2_MHC_COMBINE_CHUNK_ROWS", str(chk))
        model = _build_model(seed=409)
        gen = torch.Generator("cpu").manual_seed(99)
        valid = 15
        x = torch.randn((valid, 16), generator=gen, dtype=torch.float32)  # requires_grad=False!
        text = torch.randn((3, 24), generator=gen, dtype=torch.bfloat16)
        coords = torch.zeros((valid, 10), dtype=torch.float32)
        coords[:, 4:7] = 1.0
        coords[:, 7:10] = 1.0
        coords[:, 0] = torch.arange(valid, dtype=torch.float32)
        modality = torch.tensor([0] * 8 + [1] * 4 + [2] * 3, dtype=torch.long)
        time_features = torch.randn((valid, 16), generator=gen, dtype=torch.float32)
        grad_out = torch.randn((valid, 16), generator=gen, dtype=torch.float32)
        out = model(x, text, coords, modality, time_features, valid)
        (out * grad_out).sum().backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        return out.detach().clone(), grads

    ref_out, ref_grads = _run_frozen(1, 0)
    out4, grads4 = _run_frozen(4, 4)
    assert torch.equal(out4, ref_out)
    for k, g_ref in ref_grads.items():
        assert torch.equal(grads4[k], g_ref), f"frozen-x grad diff on {k}"
