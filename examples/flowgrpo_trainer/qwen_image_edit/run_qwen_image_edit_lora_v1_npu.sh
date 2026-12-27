#!/usr/bin/env bash
# Qwen-Image-Edit-2511 LoRA RL with PickScore reward.
# Run local PickScore reward workers on Ray-assigned NPU resources.
set -eo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export FLOWGRPO_DEVICE=npu
export VLLM_ASCEND_ENABLE_NZ=0
export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy
export NUM_GPUS_ACTOR_ROLLOUT_REWARD=${NUM_GPUS_ACTOR_ROLLOUT_REWARD:-16}
export ROLLOUT_TP=${ROLLOUT_TP:-4}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
pickscore_model_path=${PICKSCORE_MODEL_PATH:?PICKSCORE_MODEL_PATH must be set}
# Parent-pool bundle indices. Each entry loads one complete PickScore model;
# these are not physical NPU IDs and are not tensor-parallel ranks.
NATIVE_REWARD_DEVICES=${NATIVE_REWARD_DEVICES:-"[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]"}
REWARD_OFFLOAD=${REWARD_OFFLOAD:-true}

legacy_pickscore_args=()
# Keep existing flat overrides working without configuring both sections.
for override in "$@"; do
    key=${override%%=*}
    key=${key#++}
    key=${key#+}
    key=${key#"~"}
    case "$key" in
        reward.reward_functions|reward.reward_functions.*)
            legacy_pickscore_args=(
                reward.scorers=null
                +reward.reward_functions.pickscore.path=pkg://verl_omni.utils.reward_score.pickscore_reward
                +reward.reward_functions.pickscore.name=compute_score_pickscore_native
            )
            break
            ;;
    esac
done

npu_args=(
    actor_rollout_ref.actor.ppo_mini_batch_size=8
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4
    actor_rollout_ref.rollout.max_num_seqs=1
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.model.attn_backend='_native_npu'
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
    trainer.device=npu
    trainer.use_v1=True
    actor_rollout_ref.rollout.cudagraph_capture_sizes="[1,2,4,8,16,32,64,128,256,384,512,640,768,896,1024]"
    actor_rollout_ref.rollout.enforce_eager=False
    reward.reward_model.rollout.enforce_eager=True
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4
    reward.reward_manager.name=MultiVisualRewardManager
    +reward.models.pickscore.backend=native
    "+reward.models.pickscore.offload=$REWARD_OFFLOAD"
    "+reward.models.pickscore.model_path=$pickscore_model_path"
    +reward.models.pickscore.placement.devices="$NATIVE_REWARD_DEVICES"
    +reward.models.pickscore.executor.model=verl_omni.utils.reward_score.pickscore_reward:PickScoreNativeModel
    +reward.scorers.pickscore.path=pkg://verl_omni.utils.reward_score.pickscore_reward
    +reward.scorers.pickscore.name=compute_score_pickscore_native
    "${legacy_pickscore_args[@]}"
    trainer.logger='["console", "tensorboard"]'
    trainer.experiment_name=qwen_image_edit_lora_pickscore
    trainer.save_freq=-1
    trainer.test_freq=-1
)
exec bash "$SCRIPT_DIR/run_qwen_image_edit_lora_v1.sh" "${npu_args[@]}" "$@"
