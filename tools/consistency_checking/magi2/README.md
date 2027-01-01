# MAGI-2 Stage 2: H20 checks and offline AnyFlow replay

Last updated: 01/01/2027

These are development checks on top of `aoshen02/verl-omni@0218bcaa`, not
40-layer training, a convergence result, or a serving benchmark. A4 denotes
four-step AnyFlow 2.0 and D4 four-step DMD2.

## Before running

- A4 keeps the fake adapter active through backward and checkpoint replay.
  Student readouts must not enter the fake optimizer. Inspect parameter
  identities and Adam state before reusing old checkpoints. A checkpoint with
  the old overlapping parameter groups is not a drop-in resume.
- Both kernel switches default to off. The measured pair used
  `MAGI2_FUSED_SWIGLU=1 MAGI2_FUSED_MHC=1 MAGI2_CKPT_BLOCK_SIZE=1` with
  `MAGI2_MHC_COMBINE_CHUNK_ROWS=0`. The BF16 SwiGLU path requires PyTorch
  2.14.0 for its clamp gradients. The partial mHC path requires no-grad,
  no autocast, block size one and eligible contiguous BF16 streams. It keeps
  the FP32 residual bmm: a fully fused reduction changed intermediate BF16
  values on a 282-row input. Chunked paths still take precedence.
- For the raw-prompt recipes, keep `RAW_PROMPT_FILES` as the text-only pool
  and pass these example overrides with your own authorized, extracted
  [Omni-R2V](https://huggingface.co/datasets/wxli318/Omni-R2V) files:

```text
data.sampler.class_path=pkg://verl_omni.pipelines.magi2_dmd2.raw_prompt
data.sampler.class_name=Magi2GlobalRatioMixerSampler
+data.r2v_train_files=[/data/omni/meta/example.jsonl]
+data.r2v_media_root=/data/omni
+data.r2v_ratio=0.30
```

Only input assets are references. Figure and Video indices are one-based
within their respective modalities. Dedicated R2V files must supply references.
Node-local shared encoding assumes contiguous ranks per node and a consistent
local world size. Cached ranks must participate when a peer needs the VAE.

Compare `actor/r2v/rank_rows_{max,mean}`, `rank_ref_rows_{max,mean}` and
`rank_attention_pairs_{max,mean}` over the same updates. A4 also reports
`actor/r2v/fake/` for its active critic trajectories. Zero-reference ranks
count toward the mean. Attention work is estimated as the sum of squared
valid sequence lengths, not measured seconds. With one sample per rank,
permuting the same batch cannot shorten the longest sequence.

## Offline A4 check

Use a dedicated, serial, eager eval worker. The tested native implementation
was [Stage 1](https://github.com/aoshen02/vllm-omni/tree/164cba871694c42b8db5818aa7229be337cc1208)
with vLLM 0.36.0, TP1, FA2, deterministic mode, 4096-row grouped MoE and
`MAGI2_EXACT_DET_KERNELS=0`. That revision lacks the native AnyFlow interval
context. This helper does **not** provide that API or modify the installation.

Verify the backbone LoRA and readout hashes in `anyflow_manifest.json` and
load the matching backbone LoRA separately. Given that transformer, its
original FP32 final projections and a native MAGI-2 sequence:

```python
from tools.consistency_checking.magi2.anyflow import bind_four_steps, run_four_steps

steps = bind_four_steps(
    transformer.eval(), export_dir / "anyflow_readouts.safetensors", spec,
    base_id=base_id, revision=revision,
)
video, audio = run_four_steps(sequence, steps, video_noise, audio_noise)
```

The four projections per modality are **absolute**, not additive deltas.
Rebind after changing the backbone or adapter. Do not share the transformer
across requests: each functional call temporarily replaces its two weights.
Do not use these readouts for D4 or a plain base model.

## Measurements and limits

The fixture used the first two dense blocks, the first MoE block and the
input/output layers of `sand-ai/MAGI-2@b2622a9d6c127c66ca73d28a73fdd7050f9e171c`,
cached Qwen embeddings, PyTorch 2.14.0+cu130 and FA2 on H20-3e. References
were synthetic latents, not the gated media. No quality scores were measured.

- Two-rank FSDP2, 512x288, 50 frames, one example per rank, LoRA rank 64,
  alpha 128. Both arms included the A4 fix. Toggle the two kernels together
  in complementary ABBA/BAAB runs from the same initialization. Compare
  median slow-rank actor wall time including critic, backward, optimizers and
  EMA, excluding loading, encoding, Ray, checkpointing and evaluation.
  A4 (1:1, joint phase, no selective recompute) went from 6.575 to 5.484 s
  over 8 pairs after 4 warmups. D4 (5:1, selective recompute on both paths)
  went from 15.032 to 12.654 s over 6 pairs after 2 warmups. Recorded losses,
  gradient norms, adapter, Adam and EMA digests matched. These timings do not
  isolate either kernel or predict multi-node throughput.
- Single-GPU A4 four-step T2VA at 896x512, 4 s: 18.419 to 16.371 s with
  fusion over 4 pairs, identical final latents. The separate native replay
  with nonzero test readouts passed 32 same-state comparisons (4 inputs,
  4 intervals, 2 modalities; cosine > 0.999). Independent trajectories
  were not bitwise equal. Do not add the two paths' speedups.
- In a separate profile, attention across all three layers occupied about
  31% of actor time at 512x288, 2 s and 67% at 896x512, 4 s for both A4 and
  D4. Within the first routed expert forward at the longer length, grouped
  matrix multiplies took about 75% of replay time. Sorting issued 4224 of
  9041 GPU kernels but took only 4.2% of the native GPU time span. Profile
  exposed wait and input skew before attributing a stall to the network.

Run from the repository root in a compatible environment:

```bash
uv run --active --no-project python -m pytest -q tests/models/test_magi2_transformer_on_cpu.py tests/pipelines/test_magi2*_on_cpu.py
uv run --active --no-project python -m pytest -q tests/models/test_magi2_transformer_gpu.py
```

The existing native post-adapter test requires a vLLM-Omni build exposing
`anyflow_interval_context` and the readout setters. The offline binding test
does not replace that integration test.
