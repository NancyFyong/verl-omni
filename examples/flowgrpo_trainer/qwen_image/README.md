# Qwen-Image FlowGRPO

Last updated: 12/26/2026

Train Qwen-Image to render text in images. Qwen3-VL scores the generated text against
each OCR prompt. Start with **FSDP LoRA on CUDA, V1 sync**. For other devices or
training engines, see the [recipe support matrix](#recipe-support-matrix).

## Quick start

### Prerequisites

- One node with four 80 GB GPUs. Follow the [CUDA installation](../../../docs/start/install.md)
  with the `gpu` and `ocr` extras and [Flash Attention 3](../../../docs/start/install.md#flash-attention-3).
  Allow about 220 GB of pinned host memory for the four sleeping rollout replicas, in
  addition to the rest of the job.
- Access to `Qwen/Qwen-Image` and `Qwen/Qwen3-VL-8B-Instruct`. For local weights,
  see [model paths](../../../docs/examples/flowgrpo_trainer.md#prepare-the-models).
- [Prepare the OCR dataset](../../../docs/examples/flowgrpo_trainer.md#prepare-the-dataset).
  Check for `train.parquet` and `test.parquet` in `$WORKSPACE/data/ocr/qwen_image/`.
  `WORKSPACE` defaults to `$HOME`. Use a path without spaces for the V1 launcher.

### Run

From the repository root, run one update with console logging, no checkpoint
resume or save, and no validation:

```bash
bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh \
  trainer.total_training_steps=1 trainer.resume_mode=disable \
  trainer.val_before_train=false trainer.test_freq=-1 \
  trainer.save_freq=-1 'trainer.logger=[console]'
```

### Verify

Look for `training/global_step` reaching `1` in the console and a clean exit.
Loading the model alone does not exercise the reward or actor update. One step
shortens the run but does not reduce its peak memory requirement.

For regular training, remove the overrides after the script name. Keep
`'trainer.logger=[console]'` if you do not use W&B. The default checkpoint
directory is `checkpoints/flow_grpo/qwen_image_ocr_lora_v1`.

## Recipe support matrix

All entries use vLLM-Omni for rollout. The engine column describes **training**.
Device counts are launcher defaults, not minimum requirements. The V0 trainer
is deprecated, but the [Ascend quickstart](../../../docs/start/flowgrpo_quickstart_npu.md)
still uses it.

| Platform | Training engine | Trainer | Tuning | Devices | Status | Entry point |
| --- | --- | --- | --- | ---: | --- | --- |
| CUDA | FSDP | V1 sync | LoRA | 4 | Available | [Recommended first run](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh) |
| ROCm | FSDP | V1 sync | LoRA | 4 | Available | [V1 script](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh) + [native/SDPA](#platform-settings) |
| CUDA | FSDP | V0 | LoRA | 4 | Available | [Legacy base](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora.sh) |
| Ascend NPU | FSDP | V0 | LoRA | 8 | Available | [Ascend launcher](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh) |
| CUDA | FSDP2 | V0 | LoRA | 4 | Available | [FSDP2 with FA3](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_fsdp2_fa3.sh) |
| CUDA | VeOmni | V0 | LoRA | 8 | Available | [VeOmni LoRA](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_veomni.sh) |
| CUDA | FSDP | V0 | LoRA | 4 | Available | [Sequence parallelism (SP = 2)](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_sp2.sh) |
| CUDA | FSDP | V0 | LoRA | 2 × 4 | Available | [Multi-node](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_multi_node.sh) |
| CUDA | FSDP | V0 | LoRA | 4 + 1 | Available | [Async reward](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_async_reward.sh) |
| CUDA | FSDP | V0 | LoRA | 4 | Experimental | [Rollout correction](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_rollout_corr.sh) |
| CUDA | FSDP | V0 | Full | 4 H200 | Available | [Full weights](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr.sh) |
| Ascend NPU | FSDP | V0 | Full | 16 | Available | [Ascend full weights](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_npu.sh) |
| CUDA | FSDP2 | V0 | Full | 8 × 8 | Available | [FSDP2 at scale](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_fsdp2_64cards.sh) |
| CUDA | VeOmni | V0 | Full | 4 | Available | [VeOmni full weights](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_veomni.sh) |
| CUDA | VeOmni | V0 | Full | 8 × 8 | Available | [VeOmni at scale](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_veomni_64cards.sh) |
| CUDA | FSDP | V0 | Full | 4 | Available | [OCR + JPEG rewards](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_multi_reward.sh) |
| CUDA | FSDP | V0 | Full | 4 | Available | [HTTP reward server](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_reward_server.sh) |

In both tables, **Available** means there is an implementation or command, not
a hardware test result. **Experimental** flags a recipe with known limitations
that may need tuning. **Unsupported** means the configuration is explicitly
rejected. **Not verified** means compatibility is unknown. Omitted combinations
make no claim.

## Feature support matrix

| Feature | Scope | Status | Evidence or limitation |
| --- | --- | --- | --- |
| Multi-node LoRA | CUDA / FSDP / V0 | Available | [Start Ray on both nodes](../../../docs/start/multi_node_training.md#how-to-run) before launching on the head node. |
| Async reward | CUDA / FSDP / V0 LoRA | Available | Four training GPUs and one dedicated reward GPU. This does not switch to an async trainer. |
| Rollout correction | CUDA / FSDP / V0 LoRA | Experimental | [Bypass mode](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_rollout_corr.sh) skips old-log-prob recomputation. Monitor the rejection rate when tuning the threshold. |
| Regional compilation | CUDA / FSDP2 / SP = 1 | Available | [FA3 benchmark settings](#regional-compilation) allow graph breaks. |
| Timestep staging | GPU / FSDP or FSDP2 / SP = 1 | Available | [Off by default](#optional-timestep-input-staging). Trades device memory for host transfers. |
| Timestep staging with SP = 2 | FSDP or FSDP2 | Unsupported | [Config validation](https://github.com/verl-project/verl-omni/blob/main/verl_omni/utils/config.py#L543-L546) requires SP = 1. |
| LoRA on V1 | CUDA / VeOmni | Not verified | The [VeOmni LoRA recipe](#veomni-lora) and tiny smoke use V0. |
| `all-linear` LoRA targets | VeOmni / new adapter | Unsupported | [Specify the target modules explicitly](https://github.com/verl-project/verl-omni/blob/main/verl_omni/workers/engine/veomni/diffusion_impl.py#L224-L236). |

The multi-reward and HTTP recipes read local weights from `MODEL_PATH`. For
multi-reward, also set `REWARD_MODEL_PATH`. For HTTP, prepare
`$WORKSPACE/data/ocr_http/` with the [HTTP data processor](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/data_process/qwenimage_ocr_http_service.py)
and start the scorer at `OCR_REWARD_SERVER_URL` before training.

## Platform settings

**ROCm:** follow the [ROCm guide](../../../docs/start/install_rocm.md#attention-backend).
Append both overrides to the V1 command instead of using the CUDA FA3 defaults:

```bash
bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_v1.sh \
  actor_rollout_ref.model.attn_backend=native \
  actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
```

**Ascend:** after [NPU setup](../../../docs/start/install_npu.md), set
`ASCEND_HOME_PATH` to the CANN directory if it differs from the launcher default.
The eight-NPU LoRA command is:

```bash
bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_npu.sh
```

## FSDP and FSDP2

The V1 command uses synchronous updates. To reduce the microbatch sizes, set
`PPO_MICRO_BATCH_SIZE` (default 16) and `LOG_PROB_MICRO_BATCH_SIZE` (default 32)
before launching.

### V0 LoRA defaults

The Ascend wrapper calls the shared V0 base, not the V1 script. Both accept
trailing Hydra overrides. For topology, set the environment variables **before**
launching: Bash computes worker counts before Hydra sees the command line.

- `NUM_GPUS_ACTOR_ROLLOUT_REWARD` defaults to 4 on CUDA and 8 on Ascend.
  `ROLLOUT_TP` defaults to 1 and 2 respectively, giving four rollout workers on
  either device. `REWARD_TP` defaults to 4, giving one and two reward workers.
  Both tensor parallel degrees must divide the device count.
- CUDA uses actor microbatch 16, clip ratio `1e-5` and request packing. Ascend
  uses microbatch 4, inherits the trainer clip ratio (`1e-4`) and does not set
  request packing overrides.

### Regional compilation

For FSDP2 with `ulysses_sequence_parallel_size=1`, regional compilation can
compile the repeated Qwen-Image transformer blocks to improve training
performance. The benchmark recipe enables the configuration validated with
FA3:

```bash
bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_fsdp2_benchmark.sh
```

Set `actor_rollout_ref.model.use_regional_compile=true` to enable the feature.
The benchmark uses `fullgraph=false` because the current FA3 path requires a
graph break, and `dynamic=true` for prompt-dependent input shapes. Append
`actor_rollout_ref.model.use_regional_compile=false` to the benchmark command
to compare against eager execution. Other compiler options can be customized
through `actor_rollout_ref.model.regional_compile_options`; see the
[configuration reference](../../../docs/examples/config.md#actor_rollout_refmodel--diffusionmodelconfig)
for all defaults and current constraints.

### Optional timestep input staging

For Qwen-Image (`QwenImagePipeline`) FlowGRPO or DiffusionNFT with FSDP/FSDP2 on
GPU and `ulysses_sequence_parallel_size=1`, the default-off actor option can
reduce the number of trajectory inputs resident on the device:

```bash
bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora.sh \
  actor_rollout_ref.actor.enable_timestep_staging=true
```

The same override works with the
[Qwen-Image DiffusionNFT recipe](../../../docs/examples/diffusionnft_trainer.md).
It keeps the caller's trajectory on CPU, copies shared prompt conditions once
per micro-batch, and transfers one timestep's inputs at a time by default.
With staging enabled, set `actor_rollout_ref.actor.timestep_staging_chunk_size`
(default `1`) to transfer multiple consecutive timesteps together. For
example, append `actor_rollout_ref.actor.timestep_staging_chunk_size=3` to
the command above. Larger chunks make fewer transfers and hold more inputs
on the device at once. Forward and backward still run one timestep at a time.

FlowGRPO stages the current and next latents and matching loss fields. With
larger chunks it reuses the latent endpoint shared by adjacent chunks.
DiffusionNFT keeps the clean latent and shared noise on device and stages
per-step noise when present. Consumed tensor inputs must be on CPU without
gradients.

Qwen-Image FlowGRPO/DiffusionNFT on GPU with FSDP/FSDP2 and SP=1 is the validated
scope. Other models, algorithms and backends are not covered by this feature's
validation; there is no model-name or device allowlist in the shared engine.
The trainer's config validation rejects staging with sequence parallelism.
Inference does not stage inputs. Training outputs remain discarded after
backward unless explicitly requested.

Transfers are synchronous, without prefetch or an overlap guarantee. Full CPU
trajectory storage is unchanged. Measure both peak memory and update time:
this trades device memory for transfers, not a guaranteed throughput gain.
See [output lifetime and staging details](../../../docs/algo/performance.md#diffusion-actor-output-retention).

## VeOmni

Use `diffusion/model_engine=veomni_diffusion` and `actor_rollout_ref.actor.strategy=veomni`.
The actor and reference read `veomni_config`, not `fsdp_config`. For sequence
parallelism, use `veomni_config.ulysses_parallel_size` instead of
`fsdp_config.ulysses_sequence_parallel_size`.

### VeOmni LoRA

The recipes use VeOmni 0.1.14 for native LoRA injection and adapter-to-rollout synchronization. Install it
as described in [Installing VeOmni alongside vLLM](../../../docs/start/engine_backends.md#installing-veomni-alongside-vllm):

```bash
bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_veomni.sh
```

This recipe uses eight GPUs by default, compared with four for the V0 FSDP LoRA recipe.
It keeps vLLM-Omni for rollout and uses explicit LoRA target modules because VeOmni does not support the
`all-linear` shorthand. It runs the legacy (v0) trainer; VeOmni LoRA has not been validated with the V1 trainer.
With VeOmni, actor and reference attention come from `veomni_config.attn_implementation`, not
`model.attn_backend`. The VeOmni engine accepts `eager`, `flash_attention_2_hub`, and
`flash_attention_3_hub` for every model (the recipe uses `flash_attention_3_hub`, matching the rollout's
`FLASH_ATTN_3_HUB`).

The tiny LoRA smoke runs in `ci-e2e-diffusion` and can also be run locally.
Set `MODEL_PATH` to reuse a tiny checkpoint. Otherwise, the script builds one offline.

```bash
NUM_GPUS=2 BACKEND=veomni bash tests/special_e2e/run_flowgrpo_qwen_image_veomni_lora.sh
# Check the existing FSDP2 export/binding path with the same smoke:
NUM_GPUS=2 BACKEND=fsdp2 bash tests/special_e2e/run_flowgrpo_qwen_image_veomni_lora.sh
```

## Benchmarks and tools

- [FSDP2 throughput benchmark](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_fsdp2_benchmark.sh): eight 80 GB GPUs, full weights and regional compilation.
- [Nsight Systems profile](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_fsdp2_benchmark_nsys.sh): run the same benchmark for at least four steps.
- [H200 MFU recipe](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_h200_mfu_optimized.sh): four H200 GPUs with a device-specific FLOPS setting.
- [V0 LoRA results](../../../docs/examples/flowgrpo_trainer.md#performance) compare synchronous and asynchronous reward on H800 GPUs.
