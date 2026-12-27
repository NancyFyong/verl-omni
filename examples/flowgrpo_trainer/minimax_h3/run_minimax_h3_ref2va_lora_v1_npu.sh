#!/usr/bin/env bash
# MiniMax H3 REF2VA LoRA FlowGRPO on Ascend NPU (V1 sync trainer).
# Task settings follow the GPU recipe; NPU settings follow the T2VA NPU recipe.
# Defaults below are 16 NPUs with ROLLOUT_TP=4. On Atlas A5, N_GPUS=8 and
# ROLLOUT_TP=2 is enough; TEXT_ENCODER_TP follows ROLLOUT_TP.
set -eo pipefail

export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy
ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit}
source "$ASCEND_HOME_PATH/set_env.sh"
source "$ASCEND_HOME_PATH/../nnal/atb/set_env.sh"
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export FLOWGRPO_DEVICE=npu
export REWARD_DEVICE=${REWARD_DEVICE:-npu}
export NUM_GPUS=${N_GPUS:-16}
export ROLLOUT_TP=${ROLLOUT_TP:-4}
export WANDB_MODE=${WANDB_MODE:-offline}
export FLOWGRPO_SCRIPT_NAME="$(basename "$0" .sh)"
ACTOR_ATTN_BACKEND=${ACTOR_ATTN_BACKEND:-_native_npu}
ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-TORCH_SDPA}
TEXT_ENCODER_TP=${TEXT_ENCODER_TP:-$ROLLOUT_TP}

npu_args=(
    trainer.device=npu
    algorithm.trainer_type=policy_gradient
    algorithm.sample_source=online
    actor_rollout_ref.model.attn_backend="$ACTOR_ATTN_BACKEND"
    actor_rollout_ref.actor.diffusion_loss.loss_mode=flow_grpo
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.rollout.max_num_seqs=1
    actor_rollout_ref.rollout.rollout_attn_backend="$ROLLOUT_ATTN_BACKEND"
    actor_rollout_ref.rollout.text_encoder_tp_size="$TEXT_ENCODER_TP"
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.enable_layerwise_offload=True
    actor_rollout_ref.rollout.layered_summon=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.pipeline.frame_rate=24.0
    trainer.project_name=flow_grpo_npu
    trainer.experiment_name=minimax_h3_ref2va_lora_v1_npu
)
exec bash "$SCRIPT_DIR/run_minimax_h3_ref2va_lora_v1.sh" "${npu_args[@]}" "$@"
