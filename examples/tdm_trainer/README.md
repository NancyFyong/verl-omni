# TDM Trainer

Last updated: 12/27/2026

This example runs TDM (Trajectory Distribution Matching) few-step diffusion
distillation on SD3.5-Medium with LoRA. TDM is reward-free and prompt-only:
the frozen base checkpoint is the teacher (all LoRA adapters disabled), while
the student (`default`) and fake-score (`fake`) adapters are trained with
independent optimizers. The student rollout is deterministic and produces the
`K`-step trajectory states consumed by the TDM actor update.

## Quick start

### Prerequisites

Use one CUDA GPU and follow the [SD3.5 setup](../../docs/start/flowgrpo_quickstart.md)
through checkpoint access and prompt conversion. Set `OCR_WORKSPACE` to the
root containing `data/ocr/sd3/{train,test}.parquet`, or supply `TDM_TRAIN_PATH`
and `TDM_TEST_PATH` for another prompt set.

### Run

From the repository root, run one training step:

```bash
bash examples/tdm_trainer/sd35/run_sd35_medium_ocr_tdm.sh \
  trainer.total_training_steps=1 trainer.resume_mode=disable \
  trainer.val_before_train=false trainer.test_freq=-1 \
  trainer.save_freq=-1 'trainer.logger=[console]'
```

### Verify

Look for finite `tdm/loss` and `tdm/fake_score_loss` after one update.
The default rollout uses four denoising steps per sample, not four optimizer steps.

## Recipe support matrix

| Platform | Training engine | Trainer | Tuning | Devices | Status | Entry point |
| --- | --- | --- | --- | ---: | --- | --- |
| CUDA | FSDP2 | V1 sync | LoRA | 1 | Available | [SD3.5 four-step student](https://github.com/verl-project/verl-omni/blob/main/examples/tdm_trainer/sd35/run_sd35_medium_ocr_tdm.sh) |

**Available** means a launcher or implementation exists, not a verified hardware run.
Device counts are defaults, not minimums.

## Feature support matrix

| Feature | Scope | Status | Evidence or limitation |
| --- | --- | --- | --- |
| Auxiliary optimizer | Fake-score adapter | Available | The fake adapter has separate optimizer state. Keep the auxiliary files when resuming. |
| Reward scoring | TDM | N/A | The frozen teacher and fake-score adapter supply the training signal; no OCR judge is needed. |

## Recipe

[`sd35/run_sd35_medium_ocr_tdm.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/tdm_trainer/sd35/run_sd35_medium_ocr_tdm.sh) trains the
4-step student on the OCR prompt dataset by default. Pass a prompt-only
parquet via `TDM_TRAIN_PATH`/`TDM_TEST_PATH` for a general text-to-image run.
The recipe defaults match the 500-step SD3.5-Medium run
(`student_lr=2e-5`, `fake_score_lr=1e-4`, fake-score betas `[0.0, 0.95]`,
`weight_decay=0.01`, 512px); override `TOTAL_TRAINING_STEPS` for a short smoke
run.

The recipe selects `tdm.objective_variant=demo` (unscaled clean target,
elementwise Huber, teacher-gap normalization, and fake-score importance
weighting). The config default is `norm_huber`: norm-form Pseudo-Huber on the
same unscaled clean target, without the demo gap normalizer or importance
weighting.

## Requirements

- Install the repository dependencies from [`docs/start/install.md`](../../docs/start/install.md).
- Use an SD3.5-Medium-compatible checkpoint (`MODEL_PATH`, default
  `stabilityai/stable-diffusion-3.5-medium`).
- LoRA adapters `default`, `fake`, and `ema` are registered through
  `actor_rollout_ref.model.policy_state_adapters`.
- `data.train_batch_size` equals `actor_rollout_ref.actor.ppo_mini_batch_size`
  and `ppo_epochs=1`, so each global step performs one TDM actor update.

## Longer runs

```bash
OCR_WORKSPACE=/path/to/workspace \
MODEL_PATH=/path/to/sd35-medium \
TOTAL_TRAINING_STEPS=10 \
bash examples/tdm_trainer/sd35/run_sd35_medium_ocr_tdm.sh
```

The trainer writes student and auxiliary optimizer/scheduler checkpoints under
`trainer.default_local_dir` (the auxiliary state uses the generic
`aux_optim_world_size_*_rank_*.pt` side-car). Merge or export LoRA checkpoints
with the existing model merger / LoRA export path.

Rollout and validation weight sync updates the student `default` adapter, not
the optional `ema` adapter; evaluate EMA checkpoints by explicitly selecting
or exporting the `ema` adapter.
