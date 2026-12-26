#!/bin/bash
# torchrun launcher for Wan2.1 Action2V Phase-2 Stage 1 — teacher-forcing AR
# diffusion (`configs/wan21/action2v/train/stage1_ar_tf.py`).
#
# This is the minwm-engine equivalent of the legacy
# `Wan21/scripts/training/run_stage1_ar_camera.sh` (Wan21/ legacy tree is not on
# main): same job (8 GPUs, global batch, seed, nframes), but the entry point is
# tools/train_mwm.py + --config-file + dotlist overrides instead of wan_train.py
# + YAML flags.
#
# Usage on the GPU node (torchrun is launched here, no job scheduler needed):
#
#   bash scripts/train_stage1_wan_action2v.sh                 # defaults below
#   SP_SIZE=2 BATCH_SIZE=1 bash scripts/train_stage1_wan_action2v.sh
#   OUT_DIR=outputs/tf_run2 MAX_STEPS=20000 bash scripts/train_stage1_wan_action2v.sh
#   bash scripts/train_stage1_wan_action2v.sh training.log_interval=1   # extra dotlist
#
# Multi-node: WORLD_SIZE / RANK / MASTER_ADDR / MASTER_PORT are read from the
# environment, so one invocation per node with RANK=node index works unchanged.
#
# Python env: pinned to the minwm29 conda env (py3.12 + torch 2.9.1+cu128, built
# from requirements/base.txt). Set MINWM_PYTHON=/path/to/python to run against a
# different interpreter, or MINWM_ENV=<name> to use another conda env.
set -euo pipefail

# ---- python env -------------------------------------------------------------
# `conda activate` is a shell function, so a non-interactive `bash script.sh`
# does not inherit it: source conda's own hook first. MINWM_PYTHON is set as
# well, because that is what _env.sh actually reads — so the env stays pinned
# even where activation is unavailable (cluster image, read-only shell, ...).
MINWM_ENV=${MINWM_ENV:-minwm29}
MINWM_ENV_DIR=${MINWM_ENV_DIR:-$HOME/.conda/envs/$MINWM_ENV}
_CONDA_SH=${CONDA_SH:-$HOME/.conda/etc/profile.d/conda.sh}
if [ -f "$_CONDA_SH" ]; then
  source "$_CONDA_SH"
elif command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
fi
if command -v conda >/dev/null 2>&1; then
  conda activate "$MINWM_ENV" || echo "warning: 'conda activate $MINWM_ENV' failed" >&2
fi
if [ -z "${MINWM_PYTHON:-}" ] && [ -x "$MINWM_ENV_DIR/bin/python" ]; then
  export MINWM_PYTHON="$MINWM_ENV_DIR/bin/python"
fi

source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$_PROJECT_ROOT"

# ---- machine paths (this checkout's data/weights) ---------------------------
BASE_MODEL_DIR=${BASE_MODEL_DIR:-$HOME/Models/Wan2.1-T2V-1.3B}
LMDB_DIR=${LMDB_DIR:-$HOME/data/minWM/Wan21/Action2V/data}
SFT_CKPT=${SFT_CKPT:-$_PROJECT_ROOT/ckpts/Wan21/Action2V/bidirectional/model.pt}

# The config hardcodes the repo-relative defaults (./ckpts/Wan2.1-T2V-1.3B,
# ./dataset/Wan21/Action2V/data, ./ckpts/Wan21/Action2V/stage0_bi_sft/model.pt).
# Point them at this machine's copies with symlinks; ckpts/ and dataset/ are
# gitignored, and every link below is idempotent.
[ -e "$BASE_MODEL_DIR" ] || { echo "missing base model dir: $BASE_MODEL_DIR" >&2; exit 2; }
[ -e "$LMDB_DIR/lock.mdb" ] || { echo "missing LMDB (need data.mdb + lock.mdb): $LMDB_DIR" >&2; exit 2; }
[ -e "$SFT_CKPT" ] || { echo "missing SFT checkpoint: $SFT_CKPT" >&2; exit 2; }
mkdir -p ckpts/Wan21/Action2V/stage0_bi_sft dataset/Wan21/Action2V
ln -sfnT "$BASE_MODEL_DIR" ckpts/Wan2.1-T2V-1.3B
ln -sfnT "$LMDB_DIR" dataset/Wan21/Action2V/data
ln -sfn "$SFT_CKPT" ckpts/Wan21/Action2V/stage0_bi_sft/model.pt

# ---- training knobs ---------------------------------------------------------
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
SP_SIZE=${SP_SIZE:-1}                 # total GPUs = sp_size x DP ; global batch = DP x BATCH_SIZE
BATCH_SIZE=${BATCH_SIZE:-1}
MAX_STEPS=${MAX_STEPS:-20000}
CKPT_INTERVAL=${CKPT_INTERVAL:-2500}
LOG_INTERVAL=${LOG_INTERVAL:-10}
SEED=${SEED:-20260801}
OUT_DIR=${OUT_DIR:-outputs/wan_action2v_tf}
RESUME=${RESUME:-0}

NNODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29702}
TOTAL_GPUS=$((NPROC_PER_NODE * NNODES))
DP=$((TOTAL_GPUS / SP_SIZE))

if (( TOTAL_GPUS % SP_SIZE != 0 )); then
  echo "NPROC_PER_NODE x WORLD_SIZE must be divisible by SP_SIZE" >&2
  exit 2
fi

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
# keep wandb offline unless the caller wires an API key (see README 0.5)
export WANDB_MODE=${WANDB_MODE:-offline}

RESUME_ARGS=()
if [[ "$RESUME" == 1 ]]; then RESUME_ARGS+=(--resume); fi

echo "=== Stage 1: Wan2.1 Action2V teacher-forcing AR (stage1_ar_tf) ==="
echo "  python:            $PYTHON  ($("$PYTHON" -c 'import torch; print("torch", torch.__version__)' 2>/dev/null || echo "torch ?"))"
echo "  nnodes/node_rank:  $NNODES / $NODE_RANK   master: $MASTER_ADDR:$MASTER_PORT"
echo "  gpus:              $TOTAL_GPUS (nproc_per_node=$NPROC_PER_NODE)"
echo "  sp_size/DP:        $SP_SIZE / $DP"
echo "  global batch:      $((DP * BATCH_SIZE))  (local batch $BATCH_SIZE x DP $DP)"
echo "  max_steps:         $MAX_STEPS   ckpt_interval: $CKPT_INTERVAL"
echo "  lmdb:              $LMDB_DIR"
echo "  sft ckpt:          $SFT_CKPT"
echo "  output_dir:        $OUT_DIR"

"$PYTHON" -m torch.distributed.run \
    --nnodes="$NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    tools/train_mwm.py \
    --config-file configs/wan21/action2v/train/stage1_ar_tf.py \
    --output-dir "$OUT_DIR" \
    ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
    training.sp_size="$SP_SIZE" \
    training.max_steps="$MAX_STEPS" \
    training.ckpt_interval="$CKPT_INTERVAL" \
    training.log_interval="$LOG_INTERVAL" \
    training.seed="$SEED" \
    data.batch_size="$BATCH_SIZE" \
    "$@"
