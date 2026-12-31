#!/usr/bin/env bash
# Ascend graph capture settings for the MMK12 GSPO recipe.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MMK12_NPU_WRAPPER=1
npu_args=(
    'actor_rollout_ref.rollout.cudagraph_capture_sizes=[1,2,4,16,64,128,512,1024,2048,3072,4096]'
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.additional_config.weight_nz_mode=0
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.compilation_config.cudagraph_mode=PIECEWISE
    'trainer.logger=["console","tensorboard"]'
    trainer.n_gpus_per_node=16
    "reward.custom_reward_function.path=${REWARD_FUNCTION_PATH:-verl_omni/utils/reward_score/mmk12_reward.py}"
)

exec bash "$SCRIPT_DIR/run_qwen3_omni_thinker_gspo_lora_mmk12_v1.sh" "${npu_args[@]}" "$@"
