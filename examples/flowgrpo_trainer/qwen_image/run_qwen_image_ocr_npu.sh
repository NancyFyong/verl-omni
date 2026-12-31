#!/usr/bin/env bash
# Full-weight Qwen-Image OCR on 16 Ascend NPUs (Atlas A3).
set -eo pipefail

export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy
ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}
source "$ASCEND_HOME_PATH/set_env.sh"
source "$ASCEND_HOME_PATH/../nnal/atb/set_env.sh"
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export FLOWGRPO_DEVICE=npu
export RAY_memory_usage_threshold=0.98
export NUM_GPUS=16
export NUM_NODES=1

npu_args=(
    trainer.device=npu
    actor_rollout_ref.model.attn_backend='_native_npu'
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32
)
exec bash "$SCRIPT_DIR/run_qwen_image_ocr.sh" "${npu_args[@]}" "$@"
