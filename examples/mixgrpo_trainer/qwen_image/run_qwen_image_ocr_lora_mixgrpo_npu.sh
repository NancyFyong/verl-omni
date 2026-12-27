#!/usr/bin/env bash
# Qwen-Image MixGRPO OCR LoRA on Ascend (V0).
set -eo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy
ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}
source "$ASCEND_HOME_PATH/set_env.sh"
source "$ASCEND_HOME_PATH/../nnal/atb/set_env.sh"
set -u

export QWEN_IMAGE_NPU_WRAPPER=1
export NUM_GPUS_ACTOR_ROLLOUT_REWARD=${NUM_GPUS_ACTOR_ROLLOUT_REWARD:-8}
export ROLLOUT_TP=${ROLLOUT_TP:-2}

npu_args=(
    trainer.device=npu
    actor_rollout_ref.model.attn_backend=_native_npu
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
)

exec bash "$SCRIPT_DIR/run_qwen_image_ocr_lora_mixgrpo.sh" "${npu_args[@]}" "$@"
