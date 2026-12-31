#!/usr/bin/env bash
# LTX-2.3 text-to-audio-video LoRA FlowGRPO recipe (Ascend NPU).
set -eo pipefail

export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy
ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit}
source "$ASCEND_HOME_PATH/set_env.sh"
source "$ASCEND_HOME_PATH/../nnal/atb/set_env.sh"
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export FLOWGRPO_DEVICE=npu
export REWARD_DEVICE=${REWARD_DEVICE:-npu}
export NUM_GPUS=${NUM_GPUS:-16}
export ROLLOUT_TP=${ROLLOUT_TP:-4}
export FLOWGRPO_SCRIPT_NAME="$(basename "$0" .sh)"

npu_args=(
    trainer.device=npu
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    trainer.project_name=flow_grpo_npu
    trainer.experiment_name=ltx2_3_t2av_lora_npu
    trainer.resume_mode=disable
)
exec bash "$SCRIPT_DIR/run_ltx2_3_t2av_lora.sh" "${npu_args[@]}" "$@"
