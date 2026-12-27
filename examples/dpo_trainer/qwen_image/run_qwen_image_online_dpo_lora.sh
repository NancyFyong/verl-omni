#!/usr/bin/env bash
# Legacy V0 online DPO. For CUDA V1 sync use run_qwen_image_online_dpo_lora_v1.sh.
set -euo pipefail

# Set WORKSPACE to any writable directory; defaults to $HOME.
WORKSPACE=${WORKSPACE:-$HOME}

ocr_train_path=$WORKSPACE/data/ocr/qwen_image/train.parquet
ocr_test_path=$WORKSPACE/data/ocr/qwen_image/test.parquet

model_name=Qwen/Qwen-Image
reward_model_name=Qwen/Qwen3-VL-8B-Instruct
reward_function_path=verl_omni/utils/reward_score/genrm_ocr.py

num_devices=${NUM_GPUS_ACTOR_ROLLOUT_REWARD:-4}
ROLLOUT_TP=${ROLLOUT_TP:-1}
REWARD_TP=${REWARD_TP:-4}
if ! [[ $num_devices =~ ^[1-9][0-9]*$ && $ROLLOUT_TP =~ ^[1-9][0-9]*$ && $REWARD_TP =~ ^[1-9][0-9]*$ ]] ||
    (( num_devices % ROLLOUT_TP || num_devices % REWARD_TP )); then
    echo "NUM_GPUS_ACTOR_ROLLOUT_REWARD must be a positive multiple of both ROLLOUT_TP and REWARD_TP." >&2
    exit 1
fi

recipe_args=(trainer.use_v1=false)
# Ascend inherits the reward engine's eager setting from the trainer config.
if [[ ${QWEN_IMAGE_NPU_WRAPPER:-0} != 1 ]]; then
    recipe_args+=(
        actor_rollout_ref.actor.ppo_mini_batch_size=16
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8
        reward.reward_model.rollout.enforce_eager=False
        'trainer.logger=["console", "wandb"]'
        trainer.save_freq=20
        trainer.test_freq=20
    )
fi

python3 -m verl_omni.trainer.main_diffusion \
    "${recipe_args[@]}" \
    algorithm.trainer_type=direct_preference \
    algorithm.sample_source=online \
    algorithm.paired_preference=true \
    "data.train_files=$ocr_train_path" \
    "data.val_files=$ocr_test_path" \
    data.train_batch_size=32 \
    data.max_prompt_length=256 \
    "actor_rollout_ref.model.path=$model_name" \
    actor_rollout_ref.model.algorithm=dpo \
    actor_rollout_ref.model.model_type=diffusion_dpo_model \
    actor_rollout_ref.model.external_lib=verl_omni.pipelines.qwen_image_dpo \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=128 \
    actor_rollout_ref.model.target_modules="['to_q','to_k','to_v','to_out.0','add_q_proj','add_k_proj','add_v_proj','to_add_out','img_mlp.net.0.proj','img_mlp.net.2','txt_mlp.net.0.proj','txt_mlp.net.2']" \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=dpo \
    actor_rollout_ref.actor.diffusion_loss.dpo_beta=100.0 \
    actor_rollout_ref.actor.optim.lr=3e-4 \
    actor_rollout_ref.actor.optim.weight_decay=0.0001 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.calculate_log_probs=false \
    actor_rollout_ref.rollout.agent.num_workers=$((num_devices / ROLLOUT_TP)) \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=35 \
    actor_rollout_ref.rollout.pipeline.true_cfg_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=256 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=50 \
    reward.num_workers=$((num_devices / REWARD_TP)) \
    reward.reward_model.enable=True \
    "reward.reward_model.model_path=$reward_model_name" \
    reward.reward_model.rollout.name=vllm \
    reward.reward_model.rollout.tensor_model_parallel_size=$REWARD_TP \
    "reward.custom_reward_function.path=$reward_function_path" \
    reward.custom_reward_function.name=compute_score_ocr \
    trainer.project_name=online_dpo \
    trainer.experiment_name=qwen_image_online_dpo_lora \
    trainer.log_val_generations=8 \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$num_devices \
    trainer.nnodes=1 \
    trainer.total_epochs=15 \
    trainer.total_training_steps=300 \
    "$@"
