#!/usr/bin/env bash
# Qwen-Image DiffusionNFT OCR LoRA on Ascend (V0).
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy

export QWEN_IMAGE_NPU_WRAPPER=1
export NUM_GPUS_ACTOR_ROLLOUT_REWARD=${NUM_GPUS_ACTOR_ROLLOUT_REWARD:-16}
export ROLLOUT_TP=${ROLLOUT_TP:-2}

npu_args=(
    actor_rollout_ref.model.attn_backend=_native_npu
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
    reward.reward_model.rollout.enforce_eager=False
    'trainer.logger=["console", "tensorboard"]'
)

exec bash "$SCRIPT_DIR/run_qwen_image_ocr_lora.sh" "${npu_args[@]}" "$@"
