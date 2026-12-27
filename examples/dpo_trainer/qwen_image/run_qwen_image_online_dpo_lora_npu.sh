#!/usr/bin/env bash
# Qwen-Image online DPO on Ascend (V0).
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy
export QWEN_IMAGE_NPU_WRAPPER=1
export NUM_GPUS_ACTOR_ROLLOUT_REWARD=${NUM_GPUS_ACTOR_ROLLOUT_REWARD:-16}
export ROLLOUT_TP=${ROLLOUT_TP:-2}

npu_args=(
    actor_rollout_ref.model.attn_backend=_native_npu
    actor_rollout_ref.actor.ppo_mini_batch_size=32
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4
    'trainer.logger=["console", "tensorboard"]'
    trainer.save_freq=30
    trainer.test_freq=30
)

exec bash "$SCRIPT_DIR/run_qwen_image_online_dpo_lora.sh" "${npu_args[@]}" "$@"
