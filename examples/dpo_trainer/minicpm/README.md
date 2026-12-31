# MiniCPM Offline DPO

Last updated: 12/27/2026

This example trains MiniCPM multimodal understanding with offline DPO through
`verl_omni.trainer.main_omni`.  It uses turn-based preference rows and keeps the
training path simplex: vision/audio understanding modules and the AR language
model can be trained, while audio generation modules such as talker, codec,
TTS, audio decoder, and code2wav are excluded by default.

## Quick start

### Prerequisites

Use four CUDA GPUs with the [omni dependencies](../../../docs/start/install.md).
[Convert Omni-Preference](#data) into separate image and audio parquet
splits under `$HOME/Omni-Preference/parquet_dpo`. This recipe trains
`openbmb/MiniCPM-o-4_5` with FSDP2.

### Run

From the repository root, run one training step:

```bash
DATA_DIR="$HOME/Omni-Preference/parquet_dpo" \
bash examples/dpo_trainer/minicpm/run_minicpm_omni_preference_lora.sh \
  trainer.total_training_steps=1 trainer.resume_mode=disable \
  trainer.val_before_train=false trainer.test_freq=-1 \
  trainer.save_freq=-1 'trainer.logger=[console]'
```

### Verify

Look for a finite DPO loss on the first update. If the processor rejects
a batch, check that it contains only images or only audio, never both.
Offline DPO does not need a rollout server.

## Recipe support matrix

| Platform | Training engine | Trainer | Tuning | Devices | Status | Entry point |
| --- | --- | --- | --- | ---: | --- | --- |
| CUDA | FSDP2 | V0 | LoRA | 4 | Available | [Omni-Preference](https://github.com/verl-project/verl-omni/blob/main/examples/dpo_trainer/minicpm/run_minicpm_omni_preference_lora.sh) |

**Available** means a launcher or implementation exists, not a verified hardware run.
Device counts are defaults, not minimums.

## Feature support matrix

| Feature | Scope | Status | Evidence or limitation |
| --- | --- | --- | --- |
| Image and audio | MiniCPM-o | Available | Keep one modality per batch. See [supported batch kinds](#supported-batch-kinds) for the input layout. |
| Online sampling | Offline DPO | N/A | Both responses are in the preference data; the trainer does not generate candidates. |

## Supported batch kinds

MiniCPM's remote-code processor supports two training batch types only:

1. **Image-only** batches from `image/*.parquet` rows.
2. **Audio-only** batches from `audio/*.parquet` rows with standalone `audios`
   paths and `<audio>` prompt placeholders.


## Data

Prepare Omni-Preference parquet files by following
[`omni_preference_dpo_dataset.md`](https://github.com/verl-project/verl-omni/blob/main/examples/dpo_trainer/data_process/omni_preference_dpo_dataset.md).

Convert Omni-Preference into the offline MLLM DPO parquet schema:

```bash
python examples/dpo_trainer/data_process/omni_preference_dpo_multisource.py \
  --dataset_root "$HOME/Omni-Preference" \
  --output_dir "$HOME/Omni-Preference/parquet_dpo" \
  --modalities image audio
```

The generated parquet schema is model-agnostic. MiniCPM-specific behavior is
handled later by `data.base_transform=minicpm` in the dataset transform, not by a
separate Omni-Preference converter.

Parquet prompts should keep compact semantic markers (`<image>`, `<audio>`).
The MiniCPM transform rewrites them to processor slots (`<image>./</image>`,
`<audio>./</audio>`) before calling `MiniCPMOProcessor`.

## Training

```bash
DATASET_ROOT="$HOME/Omni-Preference"
DATA_DIR="$DATASET_ROOT/parquet_dpo" \
MODEL_PATH=openbmb/MiniCPM-o-4_5 \
bash examples/dpo_trainer/minicpm/run_minicpm_omni_preference_lora.sh
```

`OmniFSDPEngine._build_module` loads MiniCPM-o through
`MiniCPMThinkerAdapter.auto_model_class` (`architectures[0]` is `MiniCPMO`). The launch script sets `init_tts=false` through the
Hugging Face config override so the inference-only TTS module is not initialized
for training.

Key defaults in the launch script:

- `data.train_files`: image + audio parquet only
- `ModalityGroupedBatchSampler` weights: `{image, audio}` only
- `actor_rollout_ref.model.exclude_modules`: skip LoRA on `vpm` / `apm` and
  generation-only modules.
- `actor_rollout_ref.actor.strategy=fsdp2`: required. `get_fsdp_ignored_module_names`
  returns `["apm", "vpm", "resampler"]`, and the engine rejects a non-empty ignore
  list under `strategy=fsdp`. The Whisper encoder adds its `embed_positions` to
  `inputs_embeds`, which errors once that tensor is a DTensor, so `apm` is passed
  as root `ignored_params` and stays unsharded; the frozen vision towers ride
  along so an unsharded forward cannot desync the ranks. Ignored parameters must
  stay frozen, which is why `apm` and `vpm` are also LoRA-excluded.
