#!/bin/bash
set -e
PROJECT_ROOT="$(cd "$(dirname "$0")"; while [ "$PWD" != "/" ] && [ ! -f "requirements.txt" ]; do cd ..; done; pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PWD/Wan21:$PWD/shared:$PYTHONPATH"
export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=false

# =============================================================================
# User Input (MUST set before running)
# =============================================================================
# Wan2.1 VAE checkpoint
VAE_PATH="Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
# preencode_input.json (same format as HY15 camera: caption + pose_str per sample)
INPUT_JSON="./dataset/preencode_input.json"
# Directory containing generated videos: {idx:06d}_{pose_suffix}/gen.mp4
VIDEO_DIR="./dataset/videos"

# =============================================================================
# Intermediate / Output Paths
# =============================================================================
OUTPUT_DIR="./dataset/Wan21/Action2V"

# =============================================================================
# Resources
# =============================================================================
NUM_GPUS_PER_NODE=8
NNODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-29700}

# Profiled defaults for A100-80GB. Compute remains FP32; COMPILE_VAE=1 uses
# validated operator fusion, while COMPILE_VAE=0 selects the strict eager path.
# Set VAE_PRECISION=bf16 only after passing downstream latent quality checks.
VAE_BATCH_SIZE=${VAE_BATCH_SIZE:-1}
DECODE_WORKERS=${DECODE_WORKERS:-2}
PREFETCH_DEPTH=${PREFETCH_DEPTH:-4}
LMDB_COMMIT_INTERVAL=${LMDB_COMMIT_INTERVAL:-32}
VAE_PRECISION=${VAE_PRECISION:-fp32}
COMPILE_VAE=${COMPILE_VAE:-1}
COMPILE_VAE_ARGS=()
if [ "$COMPILE_VAE" = "1" ]; then
    COMPILE_VAE_ARGS+=(--compile_vae)
fi

echo "=== Wan Camera LMDB Build ==="
echo "  INPUT_JSON: $INPUT_JSON"
echo "  VIDEO_DIR:  $VIDEO_DIR"
echo "  OUTPUT_DIR: $OUTPUT_DIR"
echo "  NNODES: $NNODES, NODE_RANK: $NODE_RANK"
echo "  TOTAL_GPUS: $((NUM_GPUS_PER_NODE * NNODES))"
echo "  VAE_BATCH_SIZE: $VAE_BATCH_SIZE"
echo "  DECODE_WORKERS: $DECODE_WORKERS, PREFETCH_DEPTH: $PREFETCH_DEPTH"
echo "  LMDB_COMMIT_INTERVAL: $LMDB_COMMIT_INTERVAL"
echo "  VAE_PRECISION: $VAE_PRECISION"
echo "  COMPILE_VAE: $COMPILE_VAE"
echo "=============================="

torchrun \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    --nproc_per_node=$NUM_GPUS_PER_NODE \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    Wan21/scripts/data_preprocessing/build_worldplaygen_lmdb.py \
    --input_json "$INPUT_JSON" \
    --video_dir "$VIDEO_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --vae_path "$VAE_PATH" \
    --batch_size "$VAE_BATCH_SIZE" \
    --decode_workers "$DECODE_WORKERS" \
    --prefetch_depth "$PREFETCH_DEPTH" \
    --lmdb_commit_interval "$LMDB_COMMIT_INTERVAL" \
    --precision "$VAE_PRECISION" \
    "${COMPILE_VAE_ARGS[@]}"

echo "Done. Output: $OUTPUT_DIR"
