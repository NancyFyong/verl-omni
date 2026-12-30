#!/usr/bin/env bash
# MAGI-2 482B MoE offline continuous-time AnyFlow 2.0 (DTR) distillation on 8x B300 (540p 4s baseline).
#
# Input contract:
#   - Reads raw prompt Parquet/JSONL/CSV/TXT directly via Magi2RawPromptDataset.
#   - Frozen Qwen3.5-27B encodes prompts on demand when a trajectory starts and caches within the 4-interval trajectory.
#   - Order: student (5 readouts, Mirror Query) -> power EMA (0.1) -> 1:1 fake; i=0..199 pure L_reg, i>=200 L_reg + 2 L_dm.
set -euo pipefail
set -x

WORKSPACE=${WORKSPACE:-$HOME}
MODEL_PATH=${MODEL_PATH:-$WORKSPACE/models/MAGI-2}
TEXT_ENCODER_PATH=${TEXT_ENCODER_PATH:-$MODEL_PATH/text_encoder}
RAW_PROMPT_FILES=${RAW_PROMPT_FILES:-$WORKSPACE/data/magi2_stage2/train_prompts_24k.parquet}
OUTPUT_DIR=${OUTPUT_DIR:-$WORKSPACE/checkpoints/magi2_anyflow2_540p_4s_8xb300}

NUM_GPUS=${NUM_GPUS:-8}
NNODES=${NNODES:-1}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU:-1}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-2}

VIDEO_WIDTH=${VIDEO_WIDTH:-896}
VIDEO_HEIGHT=${VIDEO_HEIGHT:-512}
NUM_FRAMES=${NUM_FRAMES:-100}
NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS:-4}

LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
ANYFLOW_NUM_BASIS=${ANYFLOW_NUM_BASIS:-128}
ANYFLOW_EMA_POWER=${ANYFLOW_EMA_POWER:-0.1}
ANYFLOW_DTR_WARMUP_ITERS=${ANYFLOW_DTR_WARMUP_ITERS:-200}
ANYFLOW_DM_WEIGHT=${ANYFLOW_DM_WEIGHT:-2.0}
ANYFLOW_GRID_RESTRICTED=${ANYFLOW_GRID_RESTRICTED:-false}

STUDENT_LR=${STUDENT_LR:-1e-5}
FAKE_SCORE_LR=${FAKE_SCORE_LR:-3e-5}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-10}
MAX_GRAD_NORM=${MAX_GRAD_NORM:-1.0}
VIDEO_WEIGHT=${VIDEO_WEIGHT:-1.0}
AUDIO_WEIGHT=${AUDIO_WEIGHT:-1.0}

TOTAL_EPOCHS=${TOTAL_EPOCHS:-100}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-10000}
SAVE_FREQ=${SAVE_FREQ:-500}
SEED=${SEED:-42}
PROJECT_NAME=${PROJECT_NAME:-magi2_anyflow2}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-magi2_anyflow2_540p_4s_8xb300}

python3 -m verl_omni.trainer.main_diffusion_v1 \
    data.train_files="$RAW_PROMPT_FILES" \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.dataloader_num_workers=$DATALOADER_NUM_WORKERS \
    data.custom_cls.path=pkg://verl_omni.pipelines.magi2_dmd2.raw_prompt \
    data.custom_cls.name=Magi2RawPromptDataset \
    data.custom_cls.collate_fn=magi2_raw_prompt_collate_fn \
    data.seed=$SEED \
    algorithm.trainer_type=distillation \
    algorithm.distillation_method=anyflow2 \
    algorithm.sample_source=offline \
    actor_rollout_ref.model.architecture=Magi2ForTraining \
    actor_rollout_ref.model.algorithm=anyflow2 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    +actor_rollout_ref.model.override_config.text_encoder_path="$TEXT_ENCODER_PATH" \
    +actor_rollout_ref.model.override_config.anyflow_num_basis=$ANYFLOW_NUM_BASIS \
    +actor_rollout_ref.model.override_config.anyflow_ema_power=$ANYFLOW_EMA_POWER \
    +actor_rollout_ref.model.override_config.anyflow_dtr_warmup_iters=$ANYFLOW_DTR_WARMUP_ITERS \
    +actor_rollout_ref.model.override_config.anyflow_dm_weight=$ANYFLOW_DM_WEIGHT \
    +actor_rollout_ref.model.override_config.anyflow_grid_restricted=$ANYFLOW_GRID_RESTRICTED \
    actor_rollout_ref.model.load_tokenizer=false \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.pipeline.width=$VIDEO_WIDTH \
    actor_rollout_ref.model.pipeline.height=$VIDEO_HEIGHT \
    actor_rollout_ref.model.pipeline.num_frames=$NUM_FRAMES \
    actor_rollout_ref.model.pipeline.frame_rate=25.0 \
    actor_rollout_ref.model.pipeline.num_inference_steps=$NUM_INFERENCE_STEPS \
    actor_rollout_ref.model.lora_rank=$LORA_RANK \
    actor_rollout_ref.model.lora_alpha=$LORA_ALPHA \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.target_modules='["attention.linear_qkv","attention.linear_proj","mlp.gate_up_proj","mlp.down_proj"]' \
    actor_rollout_ref.model.policy_state_adapters='[default,fake,ema]' \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=anyflow2 \
    actor_rollout_ref.actor.diffusion_loss.video_weight=$VIDEO_WEIGHT \
    actor_rollout_ref.actor.diffusion_loss.audio_weight=$AUDIO_WEIGHT \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO_BATCH_SIZE_PER_GPU \
    actor_rollout_ref.actor.data_loader_seed=$SEED \
    actor_rollout_ref.actor.optim.lr=$STUDENT_LR \
    actor_rollout_ref.actor.optim.betas='[0.0,0.999]' \
    actor_rollout_ref.actor.optim.weight_decay=$WEIGHT_DECAY \
    actor_rollout_ref.actor.optim.lr_warmup_steps=$LR_WARMUP_STEPS \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
    actor_rollout_ref.actor.fsdp_config.offload_policy=false \
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=true \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.checkpoint.save_lora_only=true \
    actor_rollout_ref.actor.checkpoint.save_contents='[model,optimizer,extra]' \
    actor_rollout_ref.actor.checkpoint.load_contents='[model,optimizer,extra]' \
    dmd.student_lr=$STUDENT_LR \
    dmd.fake_score_optim.lr=$FAKE_SCORE_LR \
    dmd.fake_score_optim.betas='[0.0,0.999]' \
    dmd.fake_score_optim.weight_decay=$WEIGHT_DECAY \
    dmd.fake_update_ratio=1 \
    dmd.max_grad_norm=$MAX_GRAD_NORM \
    dmd.teacher_guidance_scale=1.0 \
    dmd.cfg_norm=none \
    dmd.video_timestep_shift=7.0 \
    dmd.audio_timestep_shift=3.0 \
    dmd.ema_decay=0.1 \
    dmd.ema_start_step=0 \
    dmd.export_role=student_ema \
    distillation.enabled=false \
    reward.reward_model.enable=false \
    trainer.logger='["console"]' \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.default_local_dir="$OUTPUT_DIR" \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=$NNODES \
    trainer.save_freq=$SAVE_FREQ \
    trainer.max_actor_ckpt_to_keep=null \
    trainer.del_local_ckpt_after_load=false \
    trainer.val_before_train=false \
    trainer.test_freq=-1 \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.total_training_steps=$TOTAL_TRAINING_STEPS \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    "$@"
