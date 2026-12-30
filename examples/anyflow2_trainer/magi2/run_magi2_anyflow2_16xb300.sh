#!/usr/bin/env bash
# MAGI-2 482B MoE offline continuous-time AnyFlow 2.0 (DTR) distillation on 16x B300 (540p 4s baseline).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export NUM_GPUS=${NUM_GPUS:-8}
export NNODES=${NNODES:-2}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
export VIDEO_WIDTH=${VIDEO_WIDTH:-896}
export VIDEO_HEIGHT=${VIDEO_HEIGHT:-512}
export NUM_FRAMES=${NUM_FRAMES:-100}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-magi2_anyflow2_540p_4s_16xb300}
export OUTPUT_DIR=${OUTPUT_DIR:-${WORKSPACE:-$HOME}/checkpoints/magi2_anyflow2_540p_4s_16xb300}

exec bash "$SCRIPT_DIR/run_magi2_anyflow2_8xb300.sh" "$@"
