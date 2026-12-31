# FlowGRPO Trainer

Last updated: 12/27/2026

FlowGRPO uses rewards to train a diffusion model to follow prompts. This guide
prepares the OCR data and models for Qwen-Image. For your first run, choose
[Qwen-Image LoRA on four GPUs](../../docs/examples/qwen_image/flowgrpo_trainer_qwen_image.md#quick-start)
or the [three-GPU SD3.5 quickstart](../../docs/start/flowgrpo_quickstart.md).
See [Flow-GRPO](../../docs/algo/flowgrpo.md) for the algorithm and rule-based rewards.

## Quick start

### Prerequisites

Use four 80 GB CUDA GPUs on one node for Qwen-Image LoRA with V1 sync.
For SD3.5 on three GPUs, use the [SD3.5 quickstart](../../docs/start/flowgrpo_quickstart.md) instead.

1. Follow [Installation](#installation) and enable the OCR extra.
2. [Convert the OCR prompts](#prepare-the-dataset) to `train.parquet` and
   `test.parquet` under `$WORKSPACE/data/ocr/qwen_image`.
3. Make sure workers can access [both checkpoints](#prepare-the-models):
   Qwen-Image generates images and Qwen3-VL reads the rendered text.

### Run

From the repository root, run one training step:

```bash
bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh \
  trainer.total_training_steps=1 trainer.resume_mode=disable \
  trainer.val_before_train=false trainer.test_freq=-1 \
  trainer.save_freq=-1 'trainer.logger=[console]'
```

### Verify

Look for OCR scores and a finite `actor/ratio_mean` after the first
update. If the rollout runs out of memory, first identify which worker
failed using the [OOM guide](../../docs/start/flowgrpo_quickstart.md#faq-tuning-oom-related-parameters).

To run the full recipe, remove the smoke-test overrides. See the
[Qwen-Image script list](../../docs/examples/qwen_image/flowgrpo_trainer_qwen_image.md#recipe-support-matrix)
for NPU, VeOmni and multi-node variants. The table below also lists SD3.5 launchers.

## Recipe support matrix

| Platform | Training engine | Trainer | Tuning | Devices | Status | Entry point |
| --- | --- | --- | --- | ---: | --- | --- |
| CUDA | FSDP | V1 sync | LoRA | 4 | Available | [Qwen-Image OCR](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh) |
| CUDA | FSDP2 | V1 sync | LoRA | 2 + 1 | Available | [SD3.5 OCR](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh) |
| CUDA | FSDP2 | V0 | LoRA | 2 + 1 | Available | [SD3.5 OCR](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora.sh) |
| CUDA | FSDP2 | V1 colocate async | LoRA | 2 + 1 | Available | [SD3.5 OCR](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1_colocate_async.sh) |
| CUDA | FSDP2 | V1 separate async | LoRA | 2 + 2 + 1 | Available | [SD3.5 OCR](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1_separate_async.sh) |
| CUDA | FSDP2 | V1 separate async | Full | 2 + 2 + 1 | Available | [SD3.5 with delta sync](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_v1_separate_async_delta.sh) |
| CUDA | FSDP2 | V0 | LoRA | 7 + 1 | Available | [SD3.5 latent DRM](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/sd35/run_sd35_medium_drm_lora.sh) |

**Available** means a launcher or implementation exists, not a verified hardware run.
Device counts are defaults, not minimums. Counts separated by `+` are distinct device pools.

## Feature support matrix

| Feature | Scope | Status | Evidence or limitation |
| --- | --- | --- | --- |
| Separate rollout | SD3.5 V1 | Available | Reserve two actor, two standalone rollout and one OCR reward GPU for the default separate-async topology. |
| Engine and device variants | Qwen-Image | Available | Use the [model matrix](../../docs/examples/qwen_image/flowgrpo_trainer_qwen_image.md#recipe-support-matrix) for ROCm, Ascend and VeOmni. |

## Benchmarks and tools

- [Reward override helper](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/reward_overrides.sh)
- [SD3.5 profiler](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/sd35/profile_sd35_medium_ocr_lora_v1.sh)

## Installation

Follow the [installation guide](../../docs/start/install.md) to set up the base environment, then install the FlowGRPO-specific dependency:

```bash
uv pip install -e ".[ocr]"
```

## Prepare the dataset

Obtain the raw OCR dataset from the original Flow-GRPO repository:

- https://github.com/yifan123/flow_grpo/tree/main/dataset/ocr

Place the raw dataset under `$WORKSPACE/data/ocr` (where `WORKSPACE` defaults to `$HOME`), then preprocess it into parquet files:

```bash
export WORKSPACE=${WORKSPACE:-$HOME}
python3 examples/flowgrpo_trainer/data_process/qwenimage_ocr.py \
  --input_dir "$WORKSPACE/data/ocr" \
  --output_dir "$WORKSPACE/data/ocr/qwen_image"
```

This produces:

- `$WORKSPACE/data/ocr/qwen_image/train.parquet`
- `$WORKSPACE/data/ocr/qwen_image/test.parquet`

## Prepare the models

The Qwen-Image LoRA scripts load the policy (`Qwen/Qwen-Image`) and OCR judge
(`Qwen/Qwen3-VL-8B-Instruct`) from the Hugging Face Hub by default. To use local
weights, append these overrides to the launch command instead of editing the script:

- Policy: `actor_rollout_ref.model.path=/path/to/Qwen-Image`.
- V1 OCR judge: `reward.models.ocr.model_path=/path/to/Qwen3-VL-8B-Instruct`.
- V0 OCR judge: `reward.reward_model.model_path=/path/to/Qwen3-VL-8B-Instruct`.

## Run training

Follow the [Qwen-Image quick start](../../docs/examples/qwen_image/flowgrpo_trainer_qwen_image.md#quick-start)
to run and verify one V1 sync update. For optional KL regularization, append
`actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001`.

## Logging

The regular CUDA LoRA run logs to the console and W&B. Authenticate with W&B
before launch or append `'trainer.logger=[console]'` for local logging. Override
`trainer.project_name` and `trainer.experiment_name` to separate runs.

### Diffusion-specific metrics

See the [Metrics Documentation](../../docs/start/metrics.md) for a full description of all diffusion-specific training metrics.

## Variants

### Qwen-Image

For text-to-image OCR training, choose an engine, platform and device count
in the [recipe support matrix](../../docs/examples/qwen_image/flowgrpo_trainer_qwen_image.md#recipe-support-matrix).
Check the [feature support matrix](../../docs/examples/qwen_image/flowgrpo_trainer_qwen_image.md#feature-support-matrix)
before combining options such as sequence parallelism and timestep staging.

### Stable Diffusion 3.5 Medium

| Variant | Script | GPUs | Notes |
|---------|--------|------|-------|
| LoRA | `examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora.sh` | 3×GPU | 2 actor+rollout, 1 reward pool |
| LoRA (V1 sync — default) | `examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh` | 3×GPU | V1 trainer, 2 actor+rollout, 1 reward pool |
| LoRA (V1 colocate_async) | `examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1_colocate_async.sh` | 3×GPU | Delegates to the V1 sync script with `trainer_mode=colocate_async` and FSDP offload |
| LoRA (V1 separate_async) | `examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1_separate_async.sh` | 5×GPU | 2 actor+rollout, 2 standalone rollout, 1 reward |
| Full (V1 separate_async, delta shards) | `examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_v1_separate_async_delta.sh` | 5×GPU | Full weight with the `omni_delta_sharded` checkpoint engine; not yet GPU-verified, covered by CPU tests only |
| LoRA with DiNa-LRM | `examples/flowgrpo_trainer/sd35/run_sd35_medium_drm_lora.sh` | 8×GPU | 7 actor+rollout, 1 latent-reward server; v0 trainer — see [SD3.5 FlowGRPO with a latent reward model](../../docs/examples/flowgrpo_trainer_sd35_drm.md) |
| Profiling (V1 sync) | `examples/flowgrpo_trainer/sd35/profile_sd35_medium_ocr_lora_v1.sh` | 3×GPU | Runs the V1 sync recipe under the profiler — see [Profiling](../../docs/perf/profiler.md) |

### LTX-2.3

| Variant | Script | GPUs | Notes |
|---------|--------|------|-------|
| T2AV LoRA (V1 Sync) | `examples/flowgrpo_trainer/ltx2/run_ltx2_3_t2av_lora_v1.sh` | 8×GPU | V1 sync trainer with TransferQueue + ReplayBuffer |
| T2AV LoRA | `examples/flowgrpo_trainer/ltx2/run_ltx2_3_t2av_lora.sh` | 8×GPU | Joint audio-video CPS, CLAP + ImageBind rewards |
| T2AV LoRA (NPU) | `examples/flowgrpo_trainer/ltx2/run_ltx2_3_t2av_lora_npu.sh` | 16×NPU | Ascend NPU, rollout TP 4 |
| TI2VA LoRA (V1 sync) | `examples/flowgrpo_trainer/ltx2/run_ltx2_3_ti2va_lora_v1.sh` | 8×GPU | First-frame-conditioned joint audio-video CPS with TransferQueue + ReplayBuffer |
| TI2VA LoRA | `examples/flowgrpo_trainer/ltx2/run_ltx2_3_ti2va_lora.sh` | 8×GPU | First-frame-conditioned joint audio-video CPS |

### BAGEL

| Variant | Script | GPUs | Notes |
|---------|--------|------|-------|
| LoRA (OCR) | `examples/flowgrpo_trainer/bagel/run_bagel_ocr_lora.sh` | 4×GPU | OCR reward (Qwen3-VL) |
| LoRA (PickScore) | `examples/flowgrpo_trainer/bagel/run_bagel_pickscore_lora.sh` | 4×GPU | CLIP-based image-text alignment |

### Other models

Sibling directories with their own READMEs:

- [`boogu_image/`](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/boogu_image/README.md) — Boogu-Image text-to-image and editing
- [`cosmos3/`](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/cosmos3/README.md) — Cosmos3-Edge (4B) text-to-image and first-frame image-to-video
- [`minimax_h3/`](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/minimax_h3/README.md) — MiniMax-H3 T2VA, FL2VA and Ref2VA audio-video on GPU, NPU and MLU
- [`minimax_h3_image/`](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/minimax_h3_image/README.md) — MiniMax-H3-Image text-to-image
- [`qwen_image_edit/`](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image_edit/README.md) — Qwen-Image-Edit-2511 instruction editing

### Engine backends

See [engine setup](../../docs/start/engine_backends.md) for installation and
the Qwen-Image notes for [FSDP and FSDP2](../../docs/examples/qwen_image/flowgrpo_trainer_qwen_image.md#fsdp-and-fsdp2)
or [VeOmni](../../docs/examples/qwen_image/flowgrpo_trainer_qwen_image.md#veomni).

## Performance

> All experiments were conducted on *NVIDIA H800* GPUs using the OCR reward.

The experiment settings and throughputs are shown in the table below.

| Script | Model | Algorithm | Hybrid Engine | # Cards | Reward Fn | # GPUs for Actor | # GPUs for Rollout | # GPUs for Async Reward | Batch Size | `rollout.n` | lr   | # Val Samples | Training Samples per Step | `ppo_micro_batch_size_per_gpu` | Throughput (Samples / GPU / Seconds) | Time per Step (Seconds) |
| --- | --- | --- | --- | --- | --- | --- | --- |-------------------------| --- | --- |------| --- | --- | --- |------------------------------| --------------------------------|
| `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora.sh` | Qwen-Image | Flow-GRPO | True | 4 | qwenvl-ocr-vllm | 4 | 4 | 0 (sync)                | 32 | 16 | 3e-4 | 1k (full set) | 32×16=512 | 16 | 0.305                        | 420 |
| `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_async_reward.sh` | Qwen-Image | Flow-GRPO | True | 5 | qwenvl-ocr-vllm | 4 | 4 | 1                       | 32 | 16 | 3e-4 | 1k (full set) | 32×16=512 | 16 | 0.280                        | 360 |

- Validation reward curve (evaluated with `trainer.val_before_train=True`):

<div align="center">
<img width="600" alt="2p_comparison" src="https://github.com/user-attachments/assets/1094beaf-fed9-4661-8a6a-1c3983150648" />
<br>
qwen_image_ocr_lora: corresponding with the script `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora.sh`; 
<br>
qwen_image_ocr_lora_async_reward: corresponding with the script `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_async_reward.sh`.
</div>

> **Note:** Reward curves may differ from the references above mainly due to rollout-side stochasticity: diffusion rollouts sample random latents/noise, and the example scripts do not fix the data seed, so prompt ordering can vary between runs.


## Further Reading
For more examples of FlowGRPO training other models, see
- Stable Diffusion: [Quickstart: FlowGRPO training on OCR dataset](../../docs/start/flowgrpo_quickstart.md)
- Image-to-image model: [Examples - Qwen-Image-Edit-2511 FlowGRPO training](https://verl-omni.readthedocs.io/en/latest/examples/qwen_image_edit/flowgrpo_trainer_qwen_image_edit.html)
- Unified image understanding and generation model: [Examples - BAGEL-7B-MoT FlowGRPO training](https://verl-omni.readthedocs.io/en/latest/examples/bagel/flowgrpo_trainer_bagel.html)

To train a model with a latent reward model, see [Examples - SD3.5 FlowGRPO training with a latent reward model](../../docs/examples/flowgrpo_trainer_sd35_drm.md).