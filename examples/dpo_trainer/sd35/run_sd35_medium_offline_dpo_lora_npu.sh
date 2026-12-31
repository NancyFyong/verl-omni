#!/usr/bin/env bash
# SD3.5 offline DPO on Ascend uses the same paired dataset and loss as CUDA.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TORCH_COMPILE_DISABLE=1
export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy

export SD35_NPU_WRAPPER=1
exec bash "$SCRIPT_DIR/run_sd35_medium_offline_dpo_lora.sh" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    reward.reward_model.enable=False \
    trainer.resume_mode=auto \
    trainer.logger='["console", "tensorboard"]' \
    trainer.test_freq=-1 \
    trainer.nnodes=1 \
    "$@"
