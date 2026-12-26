#!/bin/bash
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$PROJECT_ROOT"

export WANDB_MODE=offline
export NCCL_DEBUG=WARN

MODE=${BASELINE_MODE:-job}
WARMUP_STEPS=${WARMUP_STEPS:-20}
ACTIVE_STEPS=${ACTIVE_STEPS:-30}
MAX_STEPS=$((WARMUP_STEPS + ACTIVE_STEPS))
SEED=${SEED:-20260731}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-logs/bidirectional_camera/checkpoint_model_002000/model.pt}
OUTPUT_ROOT=${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/minWM_profiling}
RUN_ID=${RUN_ID:-stage0_${MODE}}
MASTER_PORT=${MASTER_PORT:-29700}
PROFILE_PHASES=${PROFILE_PHASES:-0}
NSIGHT_CAPTURE_STEP=${NSIGHT_CAPTURE_STEP:-0}
DISABLE_GRADIENT_CHECKPOINTING=${DISABLE_GRADIENT_CHECKPOINTING:-0}
GRADIENT_CHECKPOINTING_INTERVAL=${GRADIENT_CHECKPOINTING_INTERVAL:-1}
SELECTIVE_CHECKPOINT_FLASH_ATTENTION=${SELECTIVE_CHECKPOINT_FLASH_ATTENTION:-0}
TORCH_PROFILER_PATH=${TORCH_PROFILER_PATH:-}
BENCHMARK_DISABLE_PROPE=${BENCHMARK_DISABLE_PROPE:-0}
LOCAL_BATCH_SIZE=${LOCAL_BATCH_SIZE:-}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-}
QUALITY_SIGNATURE_PATH=${QUALITY_SIGNATURE_PATH:-}

if ! [[ "$NSIGHT_CAPTURE_STEP" =~ ^[0-9]+$ ]]; then
  echo "NSIGHT_CAPTURE_STEP must be a non-negative integer" >&2
  exit 2
fi
if (( NSIGHT_CAPTURE_STEP > MAX_STEPS )); then
  echo "NSIGHT_CAPTURE_STEP must be <= MAX_STEPS ($MAX_STEPS)" >&2
  exit 2
fi

case "$MODE" in
  job)
    MODE_ARGS=()
    ;;
  core)
    MODE_ARGS=(--benchmark-core)
    ;;
  *)
    echo "BASELINE_MODE must be job or core, got: $MODE" >&2
    exit 2
    ;;
esac

if [[ -n "$TORCH_PROFILER_PATH" ]]; then
  MODE_ARGS+=(--torch-profiler-path "$TORCH_PROFILER_PATH")
fi

if [[ -n "$LOCAL_BATCH_SIZE" ]]; then
  MODE_ARGS+=(--batch-size "$LOCAL_BATCH_SIZE")
fi

if [[ -n "$GRAD_ACCUM_STEPS" ]]; then
  MODE_ARGS+=(--grad-accum-steps "$GRAD_ACCUM_STEPS")
fi


if [[ -n "$QUALITY_SIGNATURE_PATH" ]]; then
  MODE_ARGS+=(--quality-signature-path "$QUALITY_SIGNATURE_PATH")
fi

case "$BENCHMARK_DISABLE_PROPE" in
  0)
    ;;
  1)
    MODE_ARGS+=(--benchmark-disable-prope)
    ;;
  *)
    echo "BENCHMARK_DISABLE_PROPE must be 0 or 1, got: $BENCHMARK_DISABLE_PROPE" >&2
    exit 2
    ;;
esac

case "$DISABLE_GRADIENT_CHECKPOINTING" in
  0)
    ;;
  1)
    MODE_ARGS+=(--disable-gradient-checkpointing)
    ;;
  *)
    echo "DISABLE_GRADIENT_CHECKPOINTING must be 0 or 1, got: $DISABLE_GRADIENT_CHECKPOINTING" >&2
    exit 2
    ;;
esac

case "$SELECTIVE_CHECKPOINT_FLASH_ATTENTION" in
  0)
    ;;
  1)
    MODE_ARGS+=(--selective-checkpoint-flash-attention)
    ;;
  *)
    echo "SELECTIVE_CHECKPOINT_FLASH_ATTENTION must be 0 or 1, got: $SELECTIVE_CHECKPOINT_FLASH_ATTENTION" >&2
    exit 2
    ;;
esac

case "$PROFILE_PHASES" in
  0)
    ;;
  1)
    MODE_ARGS+=(--profile-phases)
    ;;
  *)
    echo "PROFILE_PHASES must be 0 or 1, got: $PROFILE_PHASES" >&2
    exit 2
    ;;
esac

mkdir -p "$OUTPUT_ROOT"

torchrun \
  --master_addr=localhost \
  --master_port="$MASTER_PORT" \
  --nproc_per_node=8 \
  --nnodes=1 \
  --node_rank=0 \
  Wan21/wan_train.py \
  --config_path Wan21/configs/bidirectional_camera.yaml \
  --logdir logs/bidirectional_camera_baseline \
  --sp_size 1 \
  --max-steps "$MAX_STEPS" \
  --metrics-warmup-steps "$WARMUP_STEPS" \
  --metrics-active-steps "$ACTIVE_STEPS" \
  --metrics-path "$OUTPUT_ROOT/${RUN_ID}_metrics.json" \
  --nsight-capture-step "$NSIGHT_CAPTURE_STEP" \
  --seed "$SEED" \
  --generator-ckpt "$CHECKPOINT_PATH" \
  --gradient-checkpointing-interval "$GRADIENT_CHECKPOINTING_INTERVAL" \
  "${MODE_ARGS[@]}"
