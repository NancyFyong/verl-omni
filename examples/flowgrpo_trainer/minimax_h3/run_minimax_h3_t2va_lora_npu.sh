#!/usr/bin/env bash
# MiniMax H3 T2VA LoRA FlowGRPO with CLAP and ImageBind rewards (Ascend NPU).
# Defaults below are 16 NPUs with ROLLOUT_TP=4. On Atlas A5, NUM_GPUS=8 and
# ROLLOUT_TP=2 is enough; TEXT_ENCODER_TP follows ROLLOUT_TP.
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
# The NPU recipe uses TP only.
export ACTOR_SP=1 ROLLOUT_USP=1 ROLLOUT_RING=1
export FLOWGRPO_SCRIPT_NAME="$(basename "$0" .sh)"

npu_args=(
    trainer.device=npu
    actor_rollout_ref.model.attn_backend=_native_npu
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
    actor_rollout_ref.rollout.max_num_seqs=1
    actor_rollout_ref.rollout.layered_summon=True
    trainer.project_name=flow_grpo_npu
    trainer.experiment_name=minimax_h3_t2va_lora_npu
)
exec bash "$SCRIPT_DIR/run_minimax_h3_t2va_lora.sh" "${npu_args[@]}" "$@"
