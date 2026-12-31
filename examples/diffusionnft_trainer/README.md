# DiffusionNFT Trainer

Last updated: 12/27/2026

This example shows how to post-train `Qwen-Image` with DiffusionNFT on an OCR-style image generation task using `vllm-omni` rollout and a visual generative reward model (`Qwen3-VL-8B-Instruct` in this example).

DiffusionNFT is a direct-preference / forward-process algorithm. Unlike PPO-style FlowGRPO training, this example trains from final clean latents and uses an `old` LoRA adapter as the rollout policy while updating the `default` adapter.

## Quick start

### Prerequisites

Use four CUDA GPUs for Qwen-Image OCR. Follow [Installation](#installation)
and [convert the prompts](#prepare-the-dataset). Unlike the FlowGRPO recipe,
DiffusionNFT looks for both parquet splits directly in `$WORKSPACE/data/ocr`,
not its `qwen_image/` subdirectory. The worker needs access to Qwen-Image
and Qwen3-VL-8B-Instruct.

### Run

From the repository root, run one training step:

```bash
bash examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh \
  trainer.total_training_steps=1 trainer.resume_mode=disable \
  trainer.val_before_train=false trainer.test_freq=-1 \
  trainer.save_freq=-1 'trainer.logger=[console]'
```

### Verify

Look for finite `actor/positive_loss` and `actor/negative_loss` on the
first update. This confirms that both terms were computed, not that
the delayed `old` adapter refresh has run.

## Recipe support matrix

| Platform | Training engine | Trainer | Tuning | Devices | Status | Entry point |
| --- | --- | --- | --- | ---: | --- | --- |
| CUDA | FSDP | V1 sync | LoRA | 4 | Available | [Qwen-Image OCR](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh) |
| CUDA | FSDP | V0 | LoRA | 4 | Available | [Legacy OCR](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora.sh) |
| Ascend NPU | FSDP | V0 | LoRA | 16 | Available | [Legacy OCR](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh) |

**Available** means a launcher or implementation exists, not a verified hardware run.
Device counts are defaults, not minimums.

## Feature support matrix

| Feature | Scope | Status | Evidence or limitation |
| --- | --- | --- | --- |
| Adapter updates | Qwen-Image | Available | The old adapter generates samples and the default adapter learns from clean latents. |
| Reference editing | Qwen-Image 2.1 | Available | Use the [2.1 recipe](../../docs/examples/qwen_image_21/diffusionnft_trainer_qwen_image_21.md) for ordered input images. |

## Other models

For model-specific data and weights, see [Boogu-Image](../../docs/examples/boogu_image/diffusionnft_trainer_boogu_image.md),
[MiniMax H3 audio-video](../../docs/examples/minimax_h3/diffusionnft_trainer_minimax_h3.md),
[MiniMax H3 Image](../../docs/examples/minimax_h3_image/diffusionnft_trainer_minimax_h3_image.md)
or [Qwen-Image 2.1](../../docs/examples/qwen_image_21/diffusionnft_trainer_qwen_image_21.md).
For algorithm integration, see the [direct-preference guide](../../docs/contributing/integrating_a_new_direct_preference_algorithm_for_diffusion_model.md).

## Installation

For optional Qwen-Image timestep input staging, use
`actor_rollout_ref.actor.enable_timestep_staging=true` and follow the
[shared staging contract](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/README.md#optional-timestep-input-staging).
This validation scope is Qwen-Image with FSDP/FSDP2 on GPU, SP=1; it does not
extend to the MiniMax H3 recipes above.

Follow the [installation guide](../../docs/start/install.md) to set up the base environment, then install the OCR reward dependency:

```bash
uv pip install -e ".[ocr]"
```

The provided script is configured for a single node with `4` GPUs.

## Prepare the dataset

Obtain the raw OCR dataset from the original Flow-GRPO repository:

- https://github.com/yifan123/flow_grpo/tree/main/dataset/ocr

Place the raw dataset under `$WORKSPACE/data/ocr` (where `WORKSPACE` defaults to `$HOME`), then preprocess it into parquet files:

```bash
export WORKSPACE=${WORKSPACE:-$HOME}
python3 examples/flowgrpo_trainer/data_process/qwenimage_ocr.py \
  --input_dir "$WORKSPACE/data/ocr" \
  --output_dir "$WORKSPACE/data/ocr"
```

The script reads:

```bash
ocr_train_path=$WORKSPACE/data/ocr/train.parquet
ocr_test_path=$WORKSPACE/data/ocr/test.parquet
```

This produces:

- `$WORKSPACE/data/ocr/train.parquet`
- `$WORKSPACE/data/ocr/test.parquet`

The launcher reads the `WORKSPACE` set in the preparation step:

```bash
bash examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh
```

## Prepare the models

**Policy model (Qwen-Image):** the script uses the Hugging Face Hub ID `Qwen/Qwen-Image` directly, so no manual download is required. Hugging Face will cache the weights automatically on first run. To use a local copy instead, edit the `model_name` variable in the script directly.

**Reward model (Qwen3-VL-8B-Instruct):** the script defaults to the Hugging Face Hub ID `Qwen/Qwen3-VL-8B-Instruct`, so no manual download is required. Hugging Face will cache it automatically on first run. To use a local copy instead, edit the `reward_model_name` variable in the script directly.

## Run training

### NVIDIA GPU

Launch the example from the repository root. The default is the V1 script
(TransferQueue and ReplayBuffer, synchronous trainer):

```bash
bash examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh
```

It selects `verl_omni.trainer.main_diffusion_v1`, `trainer.use_v1=true`, and
`trainer.v1.trainer_mode=sync`. Its experiment name is `qwen_image_ocr_lora_v1`.
The model, reward model, four-GPU layout, optimizer, and NFT settings match the
V0 recipe: train the `default` adapter, sample with `old`, disable rollout
log-probabilities, and refresh `old` every two steps using
`delayed_linear_to_0_999`. This schedule starts with copies and begins EMA
updates after step 75.

Hydra overrides are forwarded in the same way as in V0. For a configuration
check without launching training:

```bash
bash examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh --cfg job --resolve
```

The legacy v0 script is **deprecated**. Keep it for matched comparisons with
the Qwen-Image OCR v0 rows in the performance table below. Those measurements
do not establish V1 convergence or throughput. The Boogu Pick-a-Pic row
launches `main_diffusion_v1` and is a separate measurement, not V1 convergence
evidence. A tiny-checkpoint smoke also does not reproduce the full OCR setup.

```bash
bash examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora.sh
```

### NPU

For Huawei Ascend NPUs, use the NPU-optimized script:

```bash
bash examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh
```

This script uses a 16-NPU global distribution strategy with:
- `actor_rollout_ref.model.attn_backend='_native_npu'`
- `actor_rollout_ref.rollout.tensor_model_parallel_size=2`
- `reward.reward_model.rollout.tensor_model_parallel_size=4`
- `trainer.n_gpus_per_node=16`

The deprecated v0 script accepts normal Hydra overrides after the command:

```bash
bash examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora.sh trainer.total_training_steps=100
```

The deprecated v0 script runs `python3 -m verl_omni.trainer.main_diffusion` with DiffusionNFT-specific settings:

- `actor_rollout_ref.model.algorithm=diffusion_nft`
- `algorithm.trainer_type=direct_preference`
- `actor_rollout_ref.actor.diffusion_loss.loss_mode=diffusion_nft`
- `actor_rollout_ref.model.policy_state_adapters='["default","old"]'`
- `actor_rollout_ref.rollout.calculate_log_probs=False`
- `actor_rollout_ref.rollout.rollout_adapter=old`
- `actor_rollout_ref.rollout.n=16`
- `algorithm.timestep_fraction=1.0`
- `algorithm.old_policy_decay_schedule=delayed_linear_to_0_999`
- `algorithm.old_policy_update_interval=2`
- `algorithm.adv_mode=continuous`
- `actor_rollout_ref.actor.diffusion_loss.mix_beta=0.1`
- `actor_rollout_ref.actor.diffusion_loss.ref_kl_coef=0.0001`
- `trainer.n_gpus_per_node=4`

The policy LoRA uses:

- `actor_rollout_ref.model.lora_rank=64`
- `actor_rollout_ref.model.lora_alpha=128`

## Logging

W&B logging is enabled by default in the example script:

```bash
export WANDB_API_KEY=<your_wandb_api_key>
```

The script sets:

```bash
trainer.logger='["console", "wandb"]'
trainer.project_name=diffusion_nft
trainer.experiment_name=qwen_image_ocr_lora
```

Override these values on the command line if you want to log under a different project or run name.

### Diffusion-specific metrics

See the [Metrics Documentation](../../docs/start/metrics.md) for a full description of diffusion-specific training metrics.

## Performance

> All experiments were conducted on *NVIDIA H200* GPUs using the OCR reward, unless a row states otherwise. NPU experiments use *16× Ascend NPUs*.

| Script | Model | Algorithm | Hybrid Engine | # Cards | Reward Fn | # Cards for Actor | # Cards for Rollout | # Cards for Async Reward | Batch Size | `rollout.n` | lr   | # Val Samples | Training Samples per Step | `ppo_micro_batch_size_per_gpu` | Throughput (Samples / Card / Seconds) | Time per Step (Seconds) |
| --- | --- | --- | --- | --- | --- | --- | --- |-------------------------| --- | --- |------| --- | --- | --- |------------------------------| --------------------------------|
| `examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora.sh` | Qwen-Image | DiffusionNFT | True | 4 (NVIDIA) | qwenvl-ocr-vllm | 4 | 4 | 0 (sync)                | 24 | 16 | 3e-4 | 1k (full set) | 24×16=384 | 12 | 0.166                        | 570 |
| `examples/diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh` | Qwen-Image | DiffusionNFT | True | 16 (NPU) | qwenvl-ocr-vllm | 16 | 16 | 0 (sync)               | 24 | 16 | 3e-4 | 1k (full set) | 24×16=384 | 12 | 0.049                      | 490 |
| `examples/diffusionnft_trainer/boogu_image/run_boogu_image_ocr_lora.sh` | Boogu-Image | DiffusionNFT | True | 4 (H800) | qwenvl-ocr-vllm | 4 | 4 | 0 (sync)                | 24 | 16 | 1e-4 | 256 (subset) | 24×16=384 | 12 | 0.114                      | 839 |
| `examples/diffusionnft_trainer/boogu_image/run_boogu_image_pickapic_preference_lora_v1.sh` | Boogu-Image | DiffusionNFT | True | 4 (L20X) | HPSv2.1 + PickScore + CLIPScore | 4 | 4 | 0 (sync)                | 24 | 16 | 3e-4 | 256 (subset) | 24×16=384 | 12 | 0.239                      | 402 |

<table align="center" style="border: none;">
  <tr style="border: none;">
    <td style="text-align: center; border: none; padding: 10px;">
      <h5 style="margin-bottom: 5px;">Validation Performance</h5>
      <img width="400" alt="nft_val" src="https://github.com/user-attachments/assets/915b717d-5fb7-4a67-89f9-b6a4193aad2c" />
    </td>
    <td style="text-align: center; border: none; padding: 10px;">
      <h5 style="margin-bottom: 5px;">Training Progression</h5>
      <img width="400" alt="nft_critic" src="https://github.com/user-attachments/assets/e9f62bbe-2ebd-41ae-85b3-403f163c7da6" />
    </td>
  </tr>
</table>

> **Note:** Reward curves may differ from the references above mainly due to rollout-side stochasticity: diffusion rollouts sample random latents/noise, and the example scripts do not fix the data seed, so prompt ordering can vary between runs.
