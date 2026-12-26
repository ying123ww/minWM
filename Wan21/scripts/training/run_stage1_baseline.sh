#!/bin/bash
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$PROJECT_ROOT"

export WANDB_MODE=offline
export NCCL_DEBUG=WARN

MODE=${BASELINE_MODE:-core}
WARMUP_STEPS=${WARMUP_STEPS:-2}
ACTIVE_STEPS=${ACTIVE_STEPS:-3}
MAX_STEPS=$((WARMUP_STEPS + ACTIVE_STEPS))
SEED=${SEED:-20260801}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-logs/bidirectional_camera/checkpoint_model_002000/model.pt}
OUTPUT_ROOT=${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/minWM_profiling}
RUN_ID=${RUN_ID:-stage1_${MODE}}
MASTER_PORT=${MASTER_PORT:-29760}
SP_SIZE=${SP_SIZE:-1}
PROFILE_PHASES=${PROFILE_PHASES:-0}
NSIGHT_CAPTURE_STEP=${NSIGHT_CAPTURE_STEP:-0}
TORCH_PROFILER_PATH=${TORCH_PROFILER_PATH:-}
DISABLE_GRADIENT_CHECKPOINTING=${DISABLE_GRADIENT_CHECKPOINTING:-0}
PACKED_TF_FLASH_ATTENTION=${PACKED_TF_FLASH_ATTENTION:-1}
SELECTIVE_CHECKPOINT_FLASH_ATTENTION=${SELECTIVE_CHECKPOINT_FLASH_ATTENTION:-0}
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

if [[ "$PROFILE_PHASES" == 1 ]]; then
  MODE_ARGS+=(--profile-phases)
elif [[ "$PROFILE_PHASES" != 0 ]]; then
  echo "PROFILE_PHASES must be 0 or 1, got: $PROFILE_PHASES" >&2
  exit 2
fi

if [[ -n "$TORCH_PROFILER_PATH" ]]; then
  MODE_ARGS+=(--torch-profiler-path "$TORCH_PROFILER_PATH")
fi

if [[ "$DISABLE_GRADIENT_CHECKPOINTING" == 1 ]]; then
  MODE_ARGS+=(--disable-gradient-checkpointing)
elif [[ "$DISABLE_GRADIENT_CHECKPOINTING" != 0 ]]; then
  echo "DISABLE_GRADIENT_CHECKPOINTING must be 0 or 1" >&2
  exit 2
fi

if [[ "$PACKED_TF_FLASH_ATTENTION" == 1 ]]; then
  MODE_ARGS+=(--packed-tf-flash-attention)
elif [[ "$PACKED_TF_FLASH_ATTENTION" == 0 ]]; then
  MODE_ARGS+=(--no-packed-tf-flash-attention)
else
  echo "PACKED_TF_FLASH_ATTENTION must be 0 or 1" >&2
  exit 2
fi

if [[ "$SELECTIVE_CHECKPOINT_FLASH_ATTENTION" == 1 ]]; then
  MODE_ARGS+=(--selective-checkpoint-flash-attention)
elif [[ "$SELECTIVE_CHECKPOINT_FLASH_ATTENTION" == 0 ]]; then
  MODE_ARGS+=(--no-selective-checkpoint-flash-attention)
else
  echo "SELECTIVE_CHECKPOINT_FLASH_ATTENTION must be 0 or 1" >&2
  exit 2
fi

if [[ -n "$LOCAL_BATCH_SIZE" ]]; then
  if (( LOCAL_BATCH_SIZE < 1 )); then
    echo "LOCAL_BATCH_SIZE must be >= 1" >&2
    exit 2
  fi
  MODE_ARGS+=(--batch-size "$LOCAL_BATCH_SIZE")
fi

if [[ -n "$GRAD_ACCUM_STEPS" ]]; then
  if (( GRAD_ACCUM_STEPS < 1 )); then
    echo "GRAD_ACCUM_STEPS must be >= 1" >&2
    exit 2
  fi
  MODE_ARGS+=(--grad-accum-steps "$GRAD_ACCUM_STEPS")
fi

if [[ -n "$QUALITY_SIGNATURE_PATH" ]]; then
  MODE_ARGS+=(--quality-signature-path "$QUALITY_SIGNATURE_PATH")
fi

mkdir -p "$OUTPUT_ROOT"

torchrun \
  --master_addr=localhost \
  --master_port="$MASTER_PORT" \
  --nproc_per_node=8 \
  --nnodes=1 \
  --node_rank=0 \
  Wan21/wan_train.py \
  --config_path Wan21/configs/ar_camera_tf.yaml \
  --logdir logs/ar_camera_tf_baseline \
  --sp_size "$SP_SIZE" \
  --max-steps "$MAX_STEPS" \
  --metrics-warmup-steps "$WARMUP_STEPS" \
  --metrics-active-steps "$ACTIVE_STEPS" \
  --metrics-path "$OUTPUT_ROOT/${RUN_ID}_metrics.json" \
  --nsight-capture-step "$NSIGHT_CAPTURE_STEP" \
  --seed "$SEED" \
  --generator-ckpt "$CHECKPOINT_PATH" \
  "${MODE_ARGS[@]}"
