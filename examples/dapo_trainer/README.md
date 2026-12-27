# Qwen3-Omni Thinker DAPO Trainer

Last updated: 12/27/2026

This example provides the first Qwen3-Omni Thinker DAPO milestone on the V1
omni trainer: GPU LoRA training on multimodal AVQA with clip-higher,
token-level policy gradient, GRPO advantages, and the AVQA choice reward.

The Phase 1 launcher intentionally disables dynamic sampling:

```text
algorithm.filter_groups.enable=false
```

It also does not enable the overlong reward buffer. Those components are kept
out of this baseline so the token-level DAPO policy path can be validated
independently. In this Phase 1 recipe, DAPO refers to vanilla token-level
policy loss with asymmetric clipping, GRPO advantages, and no KL penalty. The
registered naive reward manager calls the AVQA `choice_reward`; the reward
manager name alone does not select the optimization algorithm.

## Quick start

### Prerequisites

Use four CUDA GPUs and the [omni environment](../../docs/start/install.md).
Put the Qwen3-Omni checkpoint in `~/models/Qwen/Qwen3-Omni-30B-A3B-Instruct`
or set `MODEL_PATH`. Install `.[audio]` on every Ray worker and convert
[AVQA-R1-6K](../../docs/examples/gspo_trainer.md#training-with-avqa-r1-6k)
from the repository root:

```bash
uv pip install -e ".[audio]"
python examples/gspo_trainer/data_process/avqa.py \
    --input_dir /path/to/raw/AVQA_R1 \
    --output_dir ~/data/avqa_r1_6k
```

The converted parquet stores absolute image and audio paths. Every Ray worker
must mount the converted dataset and its media files at the same absolute path
used during conversion.

### Run

From the repository root, run one training step:

```bash
bash examples/dapo_trainer/qwen3_omni/run_qwen3_omni_thinker_dapo_lora_v1.sh \
  trainer.total_training_steps=1 trainer.resume_mode=disable \
  trainer.val_before_train=true trainer.test_freq=-1 \
  trainer.save_freq=-1 'trainer.logger=[console]'
```

### Verify

Check `val-core/avqa_r1_6k/reward/mean@1` in the initial validation,
then confirm a Thinker update completes. If media loading fails, check
the absolute paths from a worker, not just the head node.

## Recipe support matrix

| Platform | Training engine | Trainer | Tuning | Devices | Status | Entry point |
| --- | --- | --- | --- | ---: | --- | --- |
| CUDA | FSDP2 | V1 sync | LoRA | 4 | Available | [AVQA](https://github.com/verl-project/verl-omni/blob/main/examples/dapo_trainer/qwen3_omni/run_qwen3_omni_thinker_dapo_lora_v1.sh) |

**Available** means a launcher or implementation exists, not a verified hardware run.
Device counts are defaults, not minimums.

## Feature support matrix

| Feature | Scope | Status | Evidence or limitation |
| --- | --- | --- | --- |
| DAPO loss | AVQA | Available | The actor selects the objective. Changing the reward manager alone does not change the loss. |
| Overlong reward buffer | AVQA | Not verified | The baseline leaves the buffer disabled. |

## Data preparation and training

Download and extract the AVQA-R1-6K data, then convert it from the repository
root:

```bash
python examples/gspo_trainer/data_process/avqa.py \
    --input_dir /path/to/raw/AVQA_R1 \
    --output_dir ~/data/avqa_r1_6k
```

The converted parquet stores absolute image and audio paths. Every Ray worker
must mount the converted dataset and its media files at the same absolute path
used during conversion.

Install the audio dependencies on every Ray worker, then launch:

```bash
uv pip install -e ".[audio]"
```

```bash
bash examples/dapo_trainer/qwen3_omni/run_qwen3_omni_thinker_dapo_lora_v1.sh
```

The default model is `~/models/Qwen/Qwen3-Omni-30B-A3B-Instruct`. Override the
model, data, or any Hydra setting without editing the script:

```bash
MODEL_PATH=/path/to/Qwen3-Omni-30B-A3B-Instruct \
TRAIN_FILE=/path/to/train.parquet \
VAL_FILE=/path/to/validation.parquet \
bash examples/dapo_trainer/qwen3_omni/run_qwen3_omni_thinker_dapo_lora_v1.sh \
    trainer.total_training_steps=2
```

Validation runs once before training and every 10 steps by default. It uses
greedy decoding (`n=1`, `do_sample=false`, `temperature=0`, `top_p=1`,
`top_k=-1`) over the full validation split. Plot
`val-core/avqa_r1_6k/reward/mean@1` against the trainer step for the directly
comparable in-trainer validation curve.

Only the Thinker LoRA adapters are trained. Talker, code2wav, code predictor,
visual projection, and audio-tower modules are excluded, and the vision tower
is frozen, matching the existing GSPO V1 baseline.
