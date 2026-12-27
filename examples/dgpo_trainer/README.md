# DGPO Trainer

Last updated: 12/27/2026

This example post-trains `stabilityai/stable-diffusion-3.5-medium` with
[DGPO](../../docs/algo/dgpo.md) on the OCR task, using `vllm-omni` rollout and
`Qwen/Qwen2.5-VL-3B-Instruct` as the OCR reward model.

DGPO is an online direct-preference algorithm: rollouts are deterministic, the
actor trains from the final clean latents with a group-level preference weight,
and an `old` LoRA adapter serves as the rollout policy while the `default`
adapter is updated.

## Quick start

### Prerequisites

Use three CUDA GPUs (two for the actor and rollout, one for OCR scoring).
Follow the [SD3.5 setup](../../docs/start/flowgrpo_quickstart.md) through
model access and data preparation. The launcher reads `train.parquet` and
`test.parquet` from `$OCR_WORKSPACE/data/ocr/sd3`. Set the root to the
workspace used for conversion:

```bash
export OCR_WORKSPACE="${OCR_WORKSPACE:-${WORKSPACE:-$HOME}}"
```

### Run

From the repository root, run one training step:

```bash
bash examples/dgpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh \
  trainer.total_training_steps=1 trainer.resume_mode=disable \
  trainer.val_before_train=false trainer.test_freq=-1 \
  trainer.save_freq=-1 'trainer.logger=[console]'
```

### Verify

Check for a finite `actor/dsm_loss` and `actor/ref_dsm_loss` on the first
update. If the trainer rejects a partial prompt group, check the batch
constraints below before changing the number of GPUs.

## Recipe support matrix

| Platform | Training engine | Trainer | Tuning | Devices | Status | Entry point |
| --- | --- | --- | --- | ---: | --- | --- |
| CUDA | FSDP2 | V1 sync | LoRA | 2 + 1 | Available | [OCR](https://github.com/verl-project/verl-omni/blob/main/examples/dgpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh) |
| CUDA | FSDP2 | V1 sync | LoRA | 1 + 1 | Available | [Shared judge](https://github.com/verl-project/verl-omni/blob/main/examples/dgpo_trainer/sd35/run_sd35_medium_ocr_shared_judge.sh) |

**Available** means a launcher or implementation exists, not a verified hardware run.
Device counts are defaults, not minimums. Counts separated by `+` are distinct device pools.

## Feature support matrix

| Feature | Scope | Status | Evidence or limitation |
| --- | --- | --- | --- |
| Shared judge | SD3.5 | Available | The second launcher routes multiple reward functions to one Qwen2.5-VL instance. |
| Grouped updates | OCR | Available | Keep whole prompt groups together when resizing the micro batch. |

## Installation

Follow the [installation guide](../../docs/start/install.md), then install the
OCR reward dependency:

```bash
uv pip install -e ".[ocr]"
```

The script defaults to one node with 2 actor/rollout GPUs and 1 reward GPU
(`NUM_GPUS_ACTOR_ROLLOUT`, `NUM_GPUS_REWARD`).

## Prepare the dataset

Get the raw OCR prompts from the original Flow-GRPO repository
(https://github.com/yifan123/flow_grpo/tree/main/dataset/ocr), place them under
`$WORKSPACE/data/ocr` (`WORKSPACE` defaults to `$HOME`), and convert them:

```bash
python3 examples/flowgrpo_trainer/data_process/sd3_ocr.py \
  --input_dir $WORKSPACE/data/ocr \
  --output_dir $WORKSPACE/data/ocr/sd3
```

## DGPO training

```bash
bash examples/dgpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh
```

Every rollout group must fit in one actor micro batch on one rank, so keep
`actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu` a multiple of
`actor_rollout_ref.rollout.n` and `actor_rollout_ref.actor.ppo_mini_batch_size`
divisible by the number of actor GPUs. The trainer checks both at start.

## Tested configuration

Historical validation environment (Diffusers 0.40.0; recorded before the project raised its
minimum to 0.43.0).

- 2x NVIDIA A800 80GB PCIe (no NVLink) with an Intel Xeon Gold 6336Y, Linux, BF16
- Python 3.12, vllm 0.30.0, vllm-omni 0.30.1.dev29+g12e928001, torch 2.13.0+cu132,
  diffusers 0.40.0, transformers 5.14.1
- `NUM_GPUS_ACTOR_ROLLOUT=1 NUM_GPUS_REWARD=1`, attention `native` with rollout
  `TORCH_SDPA`, and `actor_rollout_ref.rollout.free_cache_engine=False` (keeps the
  rollout pipeline resident instead of offloading it to pinned host memory)
- A 20-step run of `sd35/run_sd35_medium_ocr_lora_v1.sh` in this setup, validating
  on 128 test prompts at steps 0, 10 and 20, took 62.6 s per training step; the
  OCR validation reward went from 0.721 at step 0 to 0.807 at step 10 and 0.840 at
  step 20
