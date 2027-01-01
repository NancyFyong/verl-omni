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
"""CPU tests for Stage 2 R64/128, AnyFlow 32/64 readout, R2V parity, 70/30 mixer, and §7 recovery."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import NonTensorStack, TensorDict
from torchdata.stateful_dataloader import StatefulDataLoader
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts, magi2_lora_targets
from verl_omni.models.magi2.transformer import Magi2ForTraining
from verl_omni.pipelines.magi2_anyflow2.actor_update import (
    AnyFlowCarrySlot,
    _compute_payload_digest,
)
from verl_omni.pipelines.magi2_anyflow2.diffusers_training_adapter import Magi2AnyFlow2
from verl_omni.pipelines.magi2_dmd2.actor_update import run_actor_update as dmd2_run_update
from verl_omni.pipelines.magi2_dmd2.raw_prompt import (
    Magi2GlobalRatioMixerSampler,
    Magi2OnlineTextEncoder,
    Magi2RawPromptDataset,
    Magi2ReferenceVAEEncoder,
    magi2_raw_prompt_collate_fn,
)
from verl_omni.pipelines.magi2_dmd2.sequence import (
    Magi2GenerationConfig,
    Magi2References,
    Magi2Sequence,
)
from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1


def _tiny_arch() -> Magi2Architecture:
    return Magi2Architecture(
        layers=4,
        hidden=16,
        head_dim=8,
        query_heads=2,
        kv_heads=1,
        streams=2,
        video_channels=48,
        audio_channels=64,
        text_channels=32,
        dense_intermediate=32,
        modality_layers=(0, 3),
        expert_layers=(1, 2),
        experts=Magi2Experts(
            heads=2,
            count=4,
            top_k=2,
            scale=1.0,
            width=16,
            intermediate=8,
            shared_intermediate=8,
            modality_intermediate=8,
        ),
    )


def test_rank64_482b_lora_param_count_and_anyflow_readout_decoupling(tmp_path: Path):
    """Verify exact 482B rank=64 param count (122,683,392 = 468 MiB) & AnyFlow readout stays 32/64."""
    targets = magi2_lora_targets()
    assert len(targets) == 88

    arch = Magi2Architecture()
    q_w = arch.query_heads * arch.head_dim
    kv_w = arch.kv_heads * arch.head_dim
    total_r64 = 0
    for layer in range(arch.layers):
        groups = 3 if layer in arch.modality_layers else 1
        # attention.linear_qkv: [groups*(q_w+2*kv_w), hidden]
        total_r64 += 64 * (arch.hidden + groups * (q_w + 2 * kv_w))
        # attention.linear_proj: [groups*hidden, q_w]
        total_r64 += 64 * (q_w + groups * arch.hidden)
        if layer in arch.modality_layers:
            # mlp.gate_up_proj: [groups*2*dense_intermediate, hidden]
            total_r64 += 64 * (arch.hidden + groups * 2 * arch.dense_intermediate)
            # mlp.down_proj: [groups*hidden, dense_intermediate]
            total_r64 += 64 * (arch.dense_intermediate + groups * arch.hidden)
    assert total_r64 == 122_683_392
    assert total_r64 * 4 == 468 * 1024 * 1024

    # Verify backbone lora_rank=64/alpha=128 keeps default AnyFlow readout at 32/64.
    idx_file = tmp_path / "model.safetensors.index.json"
    idx_file.write_text(json.dumps({"metadata": {}, "weight_map": {}}), encoding="utf-8")
    tiny = _tiny_arch()
    model_cfg = SimpleNamespace(
        path=str(tmp_path),
        local_path=str(tmp_path),
        lora_rank=64,
        lora_alpha=128,
        policy_state_adapters=("default", "fake", "ema"),
        override_config={
            "arch_config": {
                "layers": tiny.layers,
                "hidden": tiny.hidden,
                "head_dim": tiny.head_dim,
                "query_heads": tiny.query_heads,
                "kv_heads": tiny.kv_heads,
                "streams": tiny.streams,
                "video_channels": tiny.video_channels,
                "audio_channels": tiny.audio_channels,
                "text_channels": tiny.text_channels,
                "dense_intermediate": tiny.dense_intermediate,
                "modality_layers": list(tiny.modality_layers),
                "expert_layers": list(tiny.expert_layers),
                "experts": {
                    "heads": tiny.experts.heads,
                    "count": tiny.experts.count,
                    "top_k": tiny.experts.top_k,
                    "scale": tiny.experts.scale,
                    "width": tiny.experts.width,
                    "intermediate": tiny.experts.intermediate,
                    "shared_intermediate": tiny.experts.shared_intermediate,
                    "modality_intermediate": tiny.experts.modality_intermediate,
                },
            },
            "anyflow_num_basis": 16,
        },
    )
    plan = Magi2AnyFlow2.fsdp2_load_plan(model_cfg)
    model = plan.build_module(torch.bfloat16)
    readouts = model.post_adapter.anyflow_readouts
    for role in ("default", "fake", "ema"):
        for mod in ("video", "audio"):
            spec = readouts[role][mod].spec
            assert spec.rank == 32
            assert spec.alpha == 64.0
            assert spec.num_basis == 16


def test_r2v_sequence_packing_bit_exact_with_vllm_omni_data_proxy():
    """Synthetic R2V packing matches vllm-omni data_proxy.py bit-for-bit across all modalities."""
    from vllm_omni.diffusion.models.magi2.configuration import Magi2GenerationConfig as VllmGenConfig
    from vllm_omni.diffusion.models.magi2.data_proxy import (
        Magi2References as VllmRefs,
    )
    from vllm_omni.diffusion.models.magi2.data_proxy import (
        Magi2Sequence as VllmSeq,
    )

    gen = torch.Generator("cpu").manual_seed(2026)
    grid = (2, 3, 4)
    audio_len = 11
    text = torch.randn((7, 32), generator=gen, dtype=torch.bfloat16)
    video = torch.randn((48, *grid), generator=gen, dtype=torch.float32)
    audio = torch.randn((audio_len, 64), generator=gen, dtype=torch.float32)
    video_t = torch.tensor([0.85], dtype=torch.float32)
    audio_t = 0.65

    ref_img1 = torch.randn((48, 1, 2, 3), generator=gen, dtype=torch.float32)
    ref_img2 = torch.randn((48, 1, 3, 2), generator=gen, dtype=torch.float32)
    ref_vid = torch.randn((48, 2, 2, 2), generator=gen, dtype=torch.float32)
    ref_aud_standalone = torch.randn((5, 64), generator=gen, dtype=torch.float32)
    ref_aud_paired = torch.randn((6, 64), generator=gen, dtype=torch.float32)

    train_refs = Magi2References(
        audios=[ref_aud_standalone, ref_aud_paired],
        images=[ref_img1, ref_img2],
        videos=[ref_vid],
        audio_parents=[-1, 0],
    )
    vllm_refs = VllmRefs(
        audios=[ref_aud_standalone, ref_aud_paired],
        images=[ref_img1, ref_img2],
        videos=[ref_vid],
        audio_parents=[-1, 0],
    )

    pad_multiple = 4
    train_seq = Magi2Sequence(
        Magi2GenerationConfig(),
        grid=grid,
        audio_len=audio_len,
        text=text,
        refs=train_refs,
        device="cpu",
        pad_multiple=pad_multiple,
    )
    vllm_seq = VllmSeq(
        VllmGenConfig(),
        grid=grid,
        audio_len=audio_len,
        text=text,
        refs=vllm_refs,
        device="cpu",
        world_size=pad_multiple,
    )

    captured_vllm: dict[str, torch.Tensor | int] = {}

    def _capture_model(x, text_in, coords, modality, time_features, valid):
        captured_vllm["x"] = x.clone()
        captured_vllm["text"] = text_in.clone()
        captured_vllm["coords"] = coords.clone()
        captured_vllm["modality"] = modality.clone()
        captured_vllm["time_features"] = time_features.clone()
        captured_vllm["valid"] = int(valid)
        return torch.zeros_like(x)

    vllm_seq.forward(_capture_model, video, video_t, audio, audio_t)
    train_inputs = train_seq.pack_inputs(video, video_t, audio, audio_t)

    assert train_inputs["valid"] == captured_vllm["valid"]
    assert torch.equal(train_inputs["modality"], captured_vllm["modality"])
    assert (train_inputs["x"] - captured_vllm["x"]).abs().max().item() == 0.0
    assert (train_inputs["coords"] - captured_vllm["coords"]).abs().max().item() == 0.0
    assert (train_inputs["time_features"] - captured_vllm["time_features"]).abs().max().item() == 0.0
    assert torch.equal(train_inputs["text"], captured_vllm["text"][: text.shape[0]])


def _tiny_model() -> Magi2ForTraining:
    model = Magi2ForTraining(_tiny_arch())
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("W_gate_up", "W_down")):
                param.normal_(std=0.02)
    return model


def test_r2v_reference_swap_changes_velocity_and_keeps_autograd_on_generated_rows():
    """Swapping reference media at fixed text/noise/t changes velocity; gradients flow only to generated rows."""
    torch.manual_seed(11)
    arch = _tiny_arch()
    model = _tiny_model().eval()
    cfg = Magi2GenerationConfig(time_channel_dim=16)

    grid = (1, 2, 2)
    audio_len = 3
    text = torch.randn((4, arch.text_channels), dtype=torch.bfloat16)
    video = torch.randn((48, *grid), dtype=torch.float32, requires_grad=True)
    audio = torch.randn((audio_len, 64), dtype=torch.float32, requires_grad=True)

    refs_a = Magi2References(images=[torch.ones((48, 1, 2, 2), dtype=torch.float32) * 0.5])
    refs_b = Magi2References(images=[torch.ones((48, 1, 2, 2), dtype=torch.float32) * -1.5])
    seq_a = Magi2Sequence(cfg, grid=grid, audio_len=audio_len, text=text, refs=refs_a, device="cpu")
    seq_b = Magi2Sequence(cfg, grid=grid, audio_len=audio_len, text=text, refs=refs_b, device="cpu")

    v_a, a_a = seq_a.forward(model, video, 0.75, audio, 0.5)
    v_b, a_b = seq_b.forward(model, video, 0.75, audio, 0.5)
    assert (v_a - v_b).abs().max().item() > 1e-4
    assert (a_a - a_b).abs().max().item() > 1e-4

    loss = v_a.square().mean() + a_a.square().mean()
    loss.backward()
    assert video.grad is not None and torch.isfinite(video.grad).all() and video.grad.abs().max().item() > 0
    assert audio.grad is not None and torch.isfinite(audio.grad).all() and audio.grad.abs().max().item() > 0
    assert not refs_a.images[0].requires_grad


def test_r2v_online_text_encoder_dedup_by_prompt_and_ref_digest():
    """Same text with different ref_digest must NOT collide in intra-batch dedup cache."""
    calls: list[tuple[str, object]] = []

    def fake_enc(prompt: str, groups=None):
        calls.append((prompt, groups))
        val = 1.0 if groups is None else float(len(groups) + 1)
        return torch.full((1, 4, 8), val, dtype=torch.bfloat16)

    enc = Magi2OnlineTextEncoder(fake_enc)
    embeds, mask = enc.encode_batch(
        ["same prompt", "same prompt", "same prompt"],
        device="cpu",
        groups_list=[None, [{"image": 0}], [{"image": 0}]],
        digests=["", "digest_img0", "digest_img0"],
    )
    assert len(calls) == 2  # (t2va) + (r2v digest_img0 deduplicated across idx 1 and 2)
    assert embeds[0, 0, 0].item() == pytest.approx(1.0)
    assert embeds[1, 0, 0].item() == pytest.approx(2.0)
    assert torch.equal(embeds[1], embeds[2])
    assert mask.all()


def test_omni_r2v_slots_follow_input_order_and_never_use_the_target(tmp_path: Path) -> None:
    row = {
        "sample_id": "r2v_content_000001",
        "subtask": "content",
        "prompt_en": "<Subject 1> in <Figure 2> follows <Video 1> with <Figure 1>",
        "prompt_cn": "让 <Figure 2> 模仿 <Video 1>",
        "inputs": [
            {"role": "subject", "assets": [{"modality": "image", "rel_path": "assets/a.jpg"}]},
            {"role": "motion", "assets": [{"modality": "video", "rel_path": "assets/b.mp4"}]},
            {"role": "subject", "assets": [{"modality": "image", "rel_path": "assets/c.jpg"}]},
        ],
        "target": "assets/target.mp4",
    }
    path = tmp_path / "omni.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    ds = Magi2RawPromptDataset(path, config={"r2v_media_root": str(tmp_path)})
    assert ds.r2v_indices == [0] and not ds.t2va_indices
    assert ds[0]["task"] == "content"
    assert ds[0]["raw_prompt"] == "<Subject 1> in figure_2 follows video_1 with figure_1"
    assert ds[0]["uid"] == row["sample_id"]
    assert json.loads(ds[0]["ref_spec"]) == {
        "images": [str(tmp_path / "assets/a.jpg"), str(tmp_path / "assets/c.jpg")],
        "videos": [str(tmp_path / "assets/b.mp4")],
        "audios": [],
        "reference_groups": [{"image": 0}, {"video": 0}, {"image": 1}],
    }
    cn = Magi2RawPromptDataset(path, config={"prompt_key": "prompt_cn"})
    assert cn[0]["raw_prompt"] == "让 figure_2 模仿 video_1"
    assert cn[0]["ref_digest"] == ds[0]["ref_digest"]
    for bad in ({"inputs": []}, {"prompt_en": "<Video 2>"}, {"target": "assets/b.mp4"}):
        path.write_text(json.dumps(row | bad) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Omni-R2V"):
            Magi2RawPromptDataset(path)


def test_dedicated_reference_file_cannot_silently_add_t2va(tmp_path: Path) -> None:
    text = tmp_path / "text.txt"
    text.write_text("Text only\n", encoding="utf-8")
    refs = tmp_path / "references.jsonl"
    refs.write_text('{"uid":"missing","prompt":"Missing image"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        Magi2RawPromptDataset(text, config={"r2v_train_files": str(refs)})


def test_global_70_30_mixer_ratio_loud_empty_guard_and_stateful_dataloader_resume(tmp_path: Path):
    """Verify global 70/30 ratio without microbatch rounding, loud empty R2V refusal, and data.pt resume."""
    t2va_file = tmp_path / "t2va.jsonl"
    r2v_file = tmp_path / "r2v.jsonl"
    with t2va_file.open("w", encoding="utf-8") as fh:
        for i in range(70):
            fh.write(json.dumps({"uid": f"t2va_{i}", "prompt": f"text prompt {i}"}) + "\n")
    with r2v_file.open("w", encoding="utf-8") as fh:
        for i in range(30):
            fh.write(
                json.dumps(
                    {
                        "uid": f"r2v_{i}",
                        "prompt": f"r2v prompt {i} referencing ref_1",
                        "images": [f"/fake/img_{i}.png"],
                        "reference_groups": [{"image": 0}],
                    }
                )
                + "\n"
            )

    # Loud refusal when R2V pool is empty and r2v_ratio > 0 (§4.1 forbids fallback to T2VA-only).
    t2va_only_ds = Magi2RawPromptDataset(t2va_file)
    with pytest.raises(ValueError, match="non-empty R2V pool"):
        Magi2GlobalRatioMixerSampler(t2va_only_ds, r2v_ratio=0.3, seed=42)

    from omegaconf import OmegaConf

    from verl_omni.utils.dataset.rl_dataset import create_rl_dataset, create_rl_sampler

    module = "pkg://verl_omni.pipelines.magi2_dmd2.raw_prompt"
    config = OmegaConf.create(
        {
            "seed": None,
            "r2v_train_files": str(r2v_file),
            "custom_cls": {"path": module, "name": "Magi2RawPromptDataset"},
            "sampler": {"class_path": module, "class_name": "Magi2GlobalRatioMixerSampler"},
        }
    )
    mixed_ds = create_rl_dataset([str(t2va_file)], config, tokenizer=None, processor=None)
    mixed_sampler = create_rl_sampler(config, mixed_ds)
    assert isinstance(mixed_sampler, Magi2GlobalRatioMixerSampler)
    assert list(mixed_sampler) == list(Magi2GlobalRatioMixerSampler(mixed_ds, seed=42))
    assert len(mixed_ds.t2va_indices) == 70
    assert len(mixed_ds.r2v_indices) == 30

    sampler_full = Magi2GlobalRatioMixerSampler(mixed_ds, r2v_ratio=0.3, seed=42, num_samples=200)
    dl_full = StatefulDataLoader(
        mixed_ds,
        batch_size=4,
        sampler=sampler_full,
        collate_fn=magi2_raw_prompt_collate_fn,
        drop_last=True,
    )
    all_batches = list(dl_full)
    assert len(all_batches) == 50
    all_modes = [m for b in all_batches for m in b["modality_mode"].tolist()]
    r2v_count = sum(1 for m in all_modes if m == "r2v")
    assert abs(r2v_count - 60) <= 1  # Exact 30% of 200 global draws within ±1.
    # Confirm non-rounded microbatch variety (not every batch of 4 has identical R2V count).
    per_batch_r2v = {sum(1 for m in b["modality_mode"].tolist() if m == "r2v") for b in all_batches}
    assert len(per_batch_r2v) >= 2

    # Save StatefulDataLoader state at batch 17 and verify exact resume for remaining 33 batches.
    sampler_a = Magi2GlobalRatioMixerSampler(mixed_ds, r2v_ratio=0.3, seed=42, num_samples=200)
    dl_a = StatefulDataLoader(
        mixed_ds, batch_size=4, sampler=sampler_a, collate_fn=magi2_raw_prompt_collate_fn, drop_last=True
    )
    it_a = iter(dl_a)
    for _ in range(17):
        next(it_a)
    ckpt_path = tmp_path / "data.pt"
    torch.save(dl_a.state_dict(), ckpt_path)

    sampler_b = Magi2GlobalRatioMixerSampler(mixed_ds, r2v_ratio=0.3, seed=42, num_samples=200)
    dl_b = StatefulDataLoader(
        mixed_ds, batch_size=4, sampler=sampler_b, collate_fn=magi2_raw_prompt_collate_fn, drop_last=True
    )
    dl_b.load_state_dict(torch.load(ckpt_path, weights_only=False))
    resumed_batches = list(dl_b)
    assert len(resumed_batches) == 33
    for b_exp, b_got in zip(all_batches[17:], resumed_batches, strict=True):
        assert b_exp["uid"].tolist() == b_got["uid"].tolist()
        assert b_exp["ref_digest"].tolist() == b_got["ref_digest"].tolist()


def test_dmd2_fake_update_ratio_5_and_r2v_carry_digest():
    """Verify exact 5:1 fake optimizer step count in DMD2 and SHA-256 tamper rejection on AnyFlow R2V carry."""
    from contextlib import nullcontext

    arch = _tiny_arch()
    model = _tiny_model()
    aux_step_calls: list[str] = []

    class _MockEngine:
        def __init__(self) -> None:
            self.module = model
            self.ulysses_sequence_parallel_size = 1
            self.aux_optimizers = {"fake": object()}
            self.model_config = SimpleNamespace(
                pipeline=SimpleNamespace(width=32, height=32, num_frames=1, frame_rate=25.0, num_inference_steps=4),
                override_config={
                    "text_encoder": lambda p, g=None: torch.ones((1, 3, arch.text_channels), dtype=torch.bfloat16)
                    * (2.0 if g else 1.0),
                    "ref_vae_encoder": Magi2ReferenceVAEEncoder(
                        custom_encoder=lambda spec, dev: Magi2References(
                            images=[torch.ones((48, 1, 2, 2), device=dev, dtype=torch.float32)]
                        )
                    ),
                },
            )

        def get_data_parallel_group(self):
            return None

        def get_data_parallel_rank(self):
            return 0

        def _prepare_prompt_tensor(self, emb, mask, name):
            return None, None

        def use_adapter(self, name):
            return nullcontext()

        def disable_adapter(self):
            return nullcontext()

        def aux_optimizer_step(self, name, clip_grad):
            aux_step_calls.append(name)
            return 0.1

    def _dummy_loss(model_output, data, dp_group=None):
        stage = tu.get_non_tensor_data(data, "dmd_stage", default=None)
        if stage == "fake_score":
            pred_v, pred_a = model_output["noise_pred"]
            loss = pred_v.square().mean() + pred_a.square().mean()
            return loss, {"fake_score/loss": loss.detach()}
        gen_v, gen_a = model_output["generated_x0"]
        loss = gen_v.square().mean() + gen_a.square().mean()
        return loss, {"dmd/loss": loss.detach()}

    engine = _MockEngine()
    batch = TensorDict({"sample_index": torch.tensor([0], dtype=torch.int64)}, batch_size=[1])
    batch["raw_prompt"] = NonTensorStack.from_list(["r2v clip with ref_1"])
    batch["ref_spec"] = NonTensorStack.from_list(
        [json.dumps({"images": ["/fake/a.png"], "videos": [], "audios": [], "reference_groups": [{"image": 0}]})]
    )
    batch["ref_digest"] = NonTensorStack.from_list(["digest_a"])
    tu.assign_non_tensor(
        batch,
        micro_batch_size_per_gpu=1,
        dmd_score_timestep_mode="teacher_grid",
        dmd_teacher_num_inference_steps=16,
        dmd_video_timestep_shift=7.0,
        dmd_audio_timestep_shift=3.0,
        dmd_fake_update_ratio=5,
        dmd_max_grad_norm=1.0,
        dmd_teacher_guidance_scale=1.0,
        dmd_backward_sim_steps=4,
        dmd_backward_sim_step_sampling="fixed_last",
        dmd_seed=42,
        dmd_update_index=0,
    )
    out = dmd2_run_update(engine, batch, _dummy_loss)
    assert aux_step_calls == ["fake"] * 5
    assert out["metrics"]["r2v/batch_r2v_samples"] == [1.0]
    assert out["metrics"]["r2v/rank_ref_rows_max"] == [4.0]
    batch["ref_spec"] = NonTensorStack.from_list([""])
    batch["ref_digest"] = NonTensorStack.from_list([""])
    plain = dmd2_run_update(engine, batch, _dummy_loss)
    assert plain["metrics"]["r2v/batch_r2v_samples"] == [0.0]
    assert plain["metrics"]["r2v/batch_t2va_samples"] == [1.0]
    assert plain["metrics"]["r2v/rank_ref_rows_mean"] == [0.0]
    assert out["metrics"]["r2v/rank_rows_max"][0] == plain["metrics"]["r2v/rank_rows_max"][0] + 4

    # Verify AnyFlowCarrySlot serializes refs + ref_digest cleanly and changes SHA-256 on tampering.
    refs = Magi2References(images=[torch.randn((48, 1, 2, 2))], audios=[torch.randn((4, 64))], audio_parents=[-1])
    slot = AnyFlowCarrySlot(
        video_rows=torch.randn((4, 48)),
        audio_rows=torch.randn((3, 64)),
        text=torch.randn((3, 32), dtype=torch.bfloat16),
        grid=(1, 2, 2),
        audio_len=3,
        next_step=2,
        uid="u1",
        raw_prompt="p1",
        refs=refs,
        ref_digest="dig_123",
    )
    d = slot.to_cpu_dict()
    restored = AnyFlowCarrySlot.from_cpu_dict(d, torch.device("cpu"))
    assert restored.ref_digest == "dig_123"
    assert restored.refs is not None and torch.equal(restored.refs.images[0], refs.images[0])
    sig_ok = _compute_payload_digest(d)
    d["refs"]["images"][0] = d["refs"]["images"][0] + 0.01
    assert _compute_payload_digest(d) != sig_ok


def test_section7_recovery_checkpoint_sentinel_and_resume_precedence(tmp_path: Path):
    """Verify §7 temp recovery ckpt (interval + SIGTERM), COMPLETED.json sentinel, and auto-resume."""

    class _ConcreteTrainer(PolicyGradientDiffusionTrainerV1):
        def on_step_end(self):
            return

        def on_sample_end(self):
            return

    trainer = _ConcreteTrainer.__new__(_ConcreteTrainer)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(
            default_local_dir=str(tmp_path),
            default_hdfs_dir=None,
            save_freq=100,
            max_actor_ckpt_to_keep=None,
            del_local_ckpt_after_load=False,
            resume_mode="auto",
            resume_from_path=None,
            get=lambda k, default=None: {
                "max_actor_ckpt_to_keep": None,
                "recovery_save_interval_s": 10,
                "recovery_enable_signal_trap": True,
            }.get(k, default),
        )
    )
    saved_calls: list[tuple[str, int]] = []
    loaded_calls: list[str] = []

    class _FakeWG:
        def save_checkpoint(self, local_path, remote_path, global_step, max_ckpt_to_keep=None):
            Path(local_path).mkdir(parents=True, exist_ok=True)
            (Path(local_path) / "marker.txt").write_text(f"step={global_step}", encoding="utf-8")
            saved_calls.append((local_path, global_step))

        def load_checkpoint(self, local_path, del_local_after_load=False):
            loaded_calls.append(local_path)

    class _FakeDL:
        def state_dict(self):
            return {"step": trainer.global_steps}

    trainer.actor_rollout_wg = _FakeWG()
    trainer.streaming_dataloader = None
    trainer.train_dataloader = _FakeDL()
    trainer._init_recovery_checkpoint_state()

    # 1. Save formal checkpoint at U=100 -> writes global_step_100/COMPLETED.json (trigger_eval=True).
    trainer.global_steps = 100
    trainer._save_checkpoint(kind="formal")
    formal_sentinel = json.loads((tmp_path / "global_step_100" / "COMPLETED.json").read_text(encoding="utf-8"))
    assert formal_sentinel["kind"] == "formal"
    assert formal_sentinel["trigger_eval"] is True
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text(encoding="utf-8").strip() == "100"

    # 2. Interval expiry at U=137 saves recovery_step_137 without altering formal latest pointer.
    trainer.global_steps = 137
    trainer._last_checkpoint_monotonic = time.monotonic() - 20.0
    assert trainer._should_save_recovery_checkpoint(did_save_formal=False) is True
    assert trainer._should_save_recovery_checkpoint(did_save_formal=True) is False  # Coincident formal reuses!
    trainer._save_checkpoint(kind="recovery")
    rec_sentinel = json.loads((tmp_path / "recovery_step_137" / "COMPLETED.json").read_text(encoding="utf-8"))
    assert rec_sentinel["kind"] == "recovery"
    assert rec_sentinel["trigger_eval"] is False
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text(encoding="utf-8").strip() == "100"
    assert (tmp_path / "latest_recovery_checkpoint.txt").read_text(encoding="utf-8").strip() == "137"

    # 3. Signal trap sets clean boundary flag without raising mid-step.
    trainer._handle_recovery_signal(signal.SIGTERM, None)
    assert trainer._recovery_signal_requested is True
    assert trainer._should_save_recovery_checkpoint(did_save_formal=False) is True

    # 4. Auto-resume picks verified recovery_step_137 (> global_step_100), ignoring incomplete recovery_step_150.
    (tmp_path / "recovery_step_150" / "actor").mkdir(parents=True, exist_ok=True)
    trainer._load_checkpoint()
    assert trainer.global_steps == 137
    assert loaded_calls[-1].endswith(os.path.join("recovery_step_137", "actor"))


def _gloo_mixed_t2va_r2v_worker(rank: int, world_size: int, init_file: str, out_path: str) -> None:
    import numpy as np
    import torch.distributed as dist

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        from tensordict import TensorDict
        from verl.utils.logger.metric import reduce_metrics
        from verl.utils.tensor.torch_functional import allgather_dict_into_dict

        from verl_omni.pipelines.magi2_dmd2.raw_prompt import (
            Magi2OnlineTextEncoder,
            Magi2ReferenceVAEEncoder,
            _init_node_local_group_if_needed,
            resolve_batch_conditions,
        )
        from verl_omni.pipelines.magi2_dmd2.sequence import Magi2References, rank_workload_metrics

        os.environ.update(RAY_LOCAL_WORLD_SIZE=str(world_size), SLURM_NTASKS_PER_NODE="1", SLURM_LOCALID="0")
        node_group, src, is_owner = _init_node_local_group_if_needed()
        assert dist.get_world_size(node_group) == world_size and src == 0 and is_owner == (rank == 0)

        class _NodeTextEnc:
            def encode(self, prompt: str, groups=None):
                base = float(len(prompt)) + (100.0 if groups else 0.0)
                return torch.full((1, 4, 8), base, dtype=torch.bfloat16)

        def _custom_vae(spec_obj, dev):
            n_img = len(spec_obj.get("images") or [])
            return Magi2References(images=[torch.full((4, 1, 2, 2), float(n_img + 1), device=dev)])

        class _DummyEngine:
            def __init__(self):
                self.model_config = SimpleNamespace(override_config={"ref_vae_encoder": _custom_vae})
                self._magi2_text_encoder = Magi2OnlineTextEncoder(
                    _NodeTextEnc() if is_owner else None,
                    dtype=torch.bfloat16,
                    node_local_group=node_group,
                    node_src_rank=0,
                    is_node_encoder_owner=is_owner,
                )
                self._magi2_ref_vae_encoder = Magi2ReferenceVAEEncoder(
                    custom_encoder=_custom_vae if is_owner else None,
                    node_local_group=node_group,
                    node_src_rank=0,
                    is_node_encoder_owner=is_owner,
                )

            def _prepare_prompt_tensor(self, emb, mask, name):
                del name
                return emb, mask

        engine = _DummyEngine()
        if rank == 0:
            # Rank 0 receives a pure T2VA sample (no ref_spec).
            mb = TensorDict(
                {
                    "sample_index": torch.tensor([0]),
                    "raw_prompt": np.array(["plain t2va prompt"], dtype=object),
                    "ref_spec": np.array([""], dtype=object),
                    "ref_digest": np.array([""], dtype=object),
                },
                batch_size=[1],
            )
        else:
            # Rank 1 on the SAME node receives an R2V sample.
            spec = json.dumps({"images": ["fake.jpg"], "videos": [], "audios": [], "reference_groups": [{"image": 0}]})
            mb = TensorDict(
                {
                    "sample_index": torch.tensor([1]),
                    "raw_prompt": np.array(["r2v prompt"], dtype=object),
                    "ref_spec": np.array([spec], dtype=object),
                    "ref_digest": np.array(["dig_r1"], dtype=object),
                },
                batch_size=[1],
            )

        embeds, mask, refs_list, digests = resolve_batch_conditions(engine, mb, torch.device("cpu"))
        result = {
            "rank": rank,
            "embed_val": float(embeds[0, 0, 0].item()),
            "has_ref": refs_list[0] is not None,
            "ref_val": float(refs_list[0].images[0].mean().item()) if refs_list[0] is not None else 0.0,
            "digest": digests[0],
        }
        seq = Magi2Sequence(
            Magi2GenerationConfig(), grid=(1, 1, 1), audio_len=1, text=embeds[0], refs=refs_list[0], device="cpu"
        )
        local = rank_workload_metrics([(seq.valid, seq.ref_rows), (6, 0)])
        reduced = reduce_metrics(allgather_dict_into_dict(local, group=node_group))
        assert reduced["r2v/batch_r2v_samples"] == 0.5
        assert reduced["r2v/batch_t2va_samples"] == 1.5
        assert reduced["r2v/rank_ref_rows_mean"] == 2 and reduced["r2v/rank_ref_rows_max"] == 4
        assert reduced["r2v/rank_rows_mean"] == 14 and reduced["r2v/rank_rows_max"] == 16
        assert reduced["r2v/rank_attention_pairs_mean"] == 104
        assert reduced["r2v/rank_attention_pairs_max"] == 136

        # A cached rank must still join the VAE collective for its uncached neighbor.
        if rank == 0:
            cached = Magi2References(images=[torch.ones(4, 1, 2, 2)])
            mb["ref_latents"] = NonTensorStack.from_list([cached])
        _, _, mixed, _ = resolve_batch_conditions(engine, mb, torch.device("cpu"))
        assert mixed[0].images[0].mean().item() == float(rank + 1)
        Path(f"{out_path}.{rank}.json").write_text(json.dumps(result), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_mixed_t2va_r2v_node_local_group_no_deadlock(tmp_path: Path) -> None:
    import torch.multiprocessing as mp

    init_file = str(tmp_path / "gloo_init")
    out_prefix = str(tmp_path / "rank_out")
    mp.spawn(_gloo_mixed_t2va_r2v_worker, args=(2, init_file, out_prefix), nprocs=2, join=True)

    r0 = json.loads(Path(f"{out_prefix}.0.json").read_text(encoding="utf-8"))
    r1 = json.loads(Path(f"{out_prefix}.1.json").read_text(encoding="utf-8"))
    assert r0["has_ref"] is False and r0["digest"] == ""
    assert r1["has_ref"] is True and r1["digest"] == "dig_r1" and abs(r1["ref_val"] - 2.0) < 1e-5
    assert r1["embed_val"] >= 100.0 and r0["embed_val"] < 100.0


def test_r2v_media_root_portable_digest(tmp_path: Path) -> None:
    from verl_omni.pipelines.magi2_dmd2.raw_prompt import Magi2RawPromptDataset

    jpath = tmp_path / "r2v.jsonl"
    row = {
        "uid": "r2v_portable_1",
        "encoded_input_text": "figure_1 waves",
        "images": ["sources/ref10k_nc/images/aa/test.jpg"],
        "videos": [],
        "audios": [],
        "reference_groups": [{"image": 0}],
    }
    jpath.write_text(json.dumps(row) + "\n", encoding="utf-8")
    ds_a = Magi2RawPromptDataset(
        [str(jpath)], config={"prompt_key": "encoded_input_text", "r2v_media_root": "/cluster_a/r2v"}
    )
    ds_b = Magi2RawPromptDataset(
        [str(jpath)], config={"prompt_key": "encoded_input_text", "r2v_media_root": "/cluster_b/r2v"}
    )
    assert ds_a[0]["ref_digest"] == ds_b[0]["ref_digest"]
    assert json.loads(ds_a[0]["ref_spec"])["images"] == ["/cluster_a/r2v/sources/ref10k_nc/images/aa/test.jpg"]
    assert json.loads(ds_b[0]["ref_spec"])["images"] == ["/cluster_b/r2v/sources/ref10k_nc/images/aa/test.jpg"]
