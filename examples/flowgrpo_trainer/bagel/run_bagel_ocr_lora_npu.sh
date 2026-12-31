#!/usr/bin/env bash
# BAGEL OCR LoRA on Ascend. Merged LoRA sync is not yet validated on NPU.
set -eo pipefail

export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy
ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}
source "$ASCEND_HOME_PATH/set_env.sh"
source "$ASCEND_HOME_PATH/../nnal/atb/set_env.sh"
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export FLOWGRPO_DEVICE=npu
export NUM_GPUS_ACTOR_ROLLOUT_REWARD=${NUM_GPUS_ACTOR_ROLLOUT_REWARD:-8}
echo "WARNING: BAGEL LoRA on vllm-omni >= 0.24 needs actor_rollout_ref.model.lora.merge=True (NPU validation pending); reward may stay flat without it" >&2

npu_args=(
    trainer.device=npu
    actor_rollout_ref.model.attn_backend='_native_npu'
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
    trainer.logger='["console", "tensorboard"]'
)
exec bash "$SCRIPT_DIR/run_bagel_ocr_lora.sh" "${npu_args[@]}" "$@"
