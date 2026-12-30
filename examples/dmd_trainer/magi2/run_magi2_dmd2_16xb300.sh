#!/usr/bin/env bash
# MAGI-2 482B MoE offline unprojected DMD2 distillation on 16x B300 (2 nodes x 8 GPUs, 540p 4s baseline).
#
# Override VIDEO_WIDTH / VIDEO_HEIGHT / NUM_FRAMES for 540p 6s (150 frames) or 720p 4s (1280x720, 100 frames).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export NUM_GPUS=${NUM_GPUS:-8}
export NNODES=${NNODES:-2}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
export VIDEO_WIDTH=${VIDEO_WIDTH:-896}
export VIDEO_HEIGHT=${VIDEO_HEIGHT:-512}
export NUM_FRAMES=${NUM_FRAMES:-100}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-magi2_dmd2_540p_4s_16xb300}
export OUTPUT_DIR=${OUTPUT_DIR:-${WORKSPACE:-$HOME}/checkpoints/magi2_dmd2_540p_4s_16xb300}

exec bash "$SCRIPT_DIR/run_magi2_dmd2_8xb300.sh" "$@"
