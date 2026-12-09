#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${LUNA_DATA_DIR:-/kaggle/input/datasets/avc0706/luna16}"
RUN_DIR="${RUN_DIR:-/kaggle/working/runs/luna_classification}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$RUN_DIR/checkpoints}"
CACHE_DIR="${LUNA_CACHE_DIR:-/kaggle/working/luna-cache}"
GPU_COUNT="${GPU_COUNT:-2}"
BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-32}"
NUM_WORKERS_PER_GPU="${NUM_WORKERS_PER_GPU:-2}"
EPOCHS="${EPOCHS:-20}"

if [[ ! -d "$DATA_DIR" ]]; then
    echo "LUNA data directory not found: $DATA_DIR" >&2
    exit 1
fi
if [[ ! -f "$DATA_DIR/annotations.csv" || ! -f "$DATA_DIR/candidates.csv" ]]; then
    echo "Expected annotations.csv and candidates.csv under: $DATA_DIR" >&2
    exit 1
fi
if ! find "$DATA_DIR" \
    -path '*/subset[0-9]*/*.mhd' \
    \( -type f -o -type l \) \
    -print -quit | grep -q .; then
    echo "No subset*/*.mhd scans found under: $DATA_DIR" >&2
    exit 1
fi

mkdir -p "$RUN_DIR" "$CACHE_DIR"
export LUNA_DATA_DIR="$DATA_DIR"
export LUNA_CACHE_DIR="$CACHE_DIR"
export LUNA_CACHE_SIZE_GB="${LUNA_CACHE_SIZE_GB:-20}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

TRAIN_ARGS=(
    --num-workers "$NUM_WORKERS_PER_GPU"
    --batch-size "$BATCH_SIZE_PER_GPU"
    --epochs "$EPOCHS"
    --tb-prefix "$RUN_DIR"
    --checkpoint-dir "$CHECKPOINT_DIR"
    --balanced
    --augmented
)
if [[ "${USE_TORCH_COMPILE:-0}" == "1" ]]; then
    TRAIN_ARGS+=(--compile)
fi

cd "$PROJECT_ROOT"
uv run --directory "$PROJECT_ROOT" --no-sync torchrun \
    --standalone \
    --nproc_per_node="$GPU_COUNT" \
    src/lung_nodule_detection_luna16/training.py \
    "${TRAIN_ARGS[@]}"
