#!/usr/bin/env bash
# DEPRECATED (v0): superseded by run_minimax_h3_t2va_lora_v1_mlu.sh (V1 sync, the default since v0.3.0).
# MiniMax H3 T2VA LoRA FlowGRPO with CLAP and ImageBind rewards (Cambricon MLU).
# Defaults to one node with 8 MLU devices and V0 trainer.
set -eo pipefail

export VERL_PLATFORM=${VERL_PLATFORM:-cambricon}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export FLOWGRPO_DEVICE=mlu
export REWARD_DEVICE=${REWARD_DEVICE:-mlu}
export FLOWGRPO_SCRIPT_NAME="$(basename "$0" .sh)"

mlu_args=(
    trainer.device=mlu
    actor_rollout_ref.model.attn_backend=native
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
    trainer.project_name=flow_grpo_mlu
    trainer.experiment_name=minimax_h3_t2va_lora_mlu
)
exec bash "$SCRIPT_DIR/run_minimax_h3_t2va_lora.sh" "${mlu_args[@]}" "$@"
