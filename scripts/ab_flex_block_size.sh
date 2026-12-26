#!/bin/bash
# A/B: attention implementation for Wan2.1 Action2V stage-1 (TF) training.
#
# Two geometries are varied independently (see minwm/modeling/wan21/flex_config.py):
#
#   sparse geometry  = BlockMask granularity, (Q_BLOCK, KV_BLOCK), via MINWM_FLEX_BLOCK_SIZE
#   compute geometry = Triton tiles (BLOCK_M, BLOCK_N), via MINWM_FLEX_KERNEL_BLOCK
#
#   case  sparse     compute   isolates
#   A     128x128    128x64    upstream baseline
#   B     128x64     128x64    KV refinement at the *default* compute tile
#   C     128x128    64x64     compute-tile effect alone
#   D     64x64      64x64     geometry refinement at the *same* compute tile as C
#   P     (ignored)  (ignored) packed FlashAttention-varlen (MINWM_TF_ATTN=packed)
#
# B vs A and D vs C are the two controlled one-variable contrasts; C vs A prices
# the compute tile on its own. P vs A compares the *implementation*: the flex
# path (BlockMask + Triton) against the packed lowering of the same mask (one
# un-masked varlen call, see minwm/modeling/wan21/packed_tf.py), which is what
# the flex geometry knobs cannot reach — the measured cost sits in the backward.
# All cases run the *same* launcher (scripts/train_stage1_wan_action2v.sh) with
# the same seed / batch / data / step count.
#
# Usage on the GPU node (the launcher runs torchrun itself):
#
#   bash scripts/ab_flex_block_size.sh                    # A B C D, 60 steps each
#   CASES="A P" bash scripts/ab_flex_block_size.sh        # flex vs packed
#   CASES="A C" bash scripts/ab_flex_block_size.sh        # subset
#   CASES="A B" STEPS=100 WARMUP=40 bash scripts/ab_flex_block_size.sh
#   CASES="C C" bash scripts/ab_flex_block_size.sh        # repeat a case (caseC2)
#   bash scripts/ab_flex_block_size.sh data.batch_size=2  # extra args go to every case
#
# The case table below is overridable (CASE_A_SPARSE / CASE_C_KERNEL /
# CASE_P_ATTN / ...); an empty value means "leave unset", i.e. upstream. Each
# case writes to $ROOT/<case>/{logs/log.txt,console.log}; directories of a
# previous invocation are moved aside, never deleted.
#
# The summary uses only steps > WARMUP and aborts with a non-zero exit if any
# case's log shows anything other than what that case asked for: the marker is
# "flex attention block size: sparse=AxB kernel=MxN" for the flex cases (P asks
# for no such line) and "packed TF attention: N segments" for P.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_PROJECT_ROOT="$(cd "$_SCRIPT_DIR/.." && pwd)"
cd "$_PROJECT_ROOT"

# ---- interpreter (same resolution order as the launcher / _env.sh) -----------
_MINWM_ENV_DIR=${MINWM_ENV_DIR:-$HOME/.conda/envs/${MINWM_ENV:-minwm29}}
if [ -z "${MINWM_PYTHON:-}" ] && [ -x "$_MINWM_ENV_DIR/bin/python" ]; then
  export MINWM_PYTHON="$_MINWM_ENV_DIR/bin/python"
fi
source "$_SCRIPT_DIR/_env.sh"

# ---- knobs and the case table ------------------------------------------------
STEPS=${STEPS:-60}                 # training steps per case (max_steps)
WARMUP=${WARMUP:-20}               # discarded: mask build, flex/kernel compile, cudnn warmup
LOG_INTERVAL=${LOG_INTERVAL:-5}    # must divide WARMUP so whole log windows are dropped
CASES=${CASES:-"A B C D"}          # space-separated case letters, repeats allowed
SEED=${SEED:-20260801}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
SP_SIZE=${SP_SIZE:-1}
BATCH_SIZE=${BATCH_SIZE:-1}
ROOT=${ROOT:-$_PROJECT_ROOT/outputs/flex_block_ab}

SPARSE_VAR=MINWM_FLEX_BLOCK_SIZE
KERNEL_VAR=MINWM_FLEX_KERNEL_BLOCK
ATTN_VAR=MINWM_TF_ATTN
CASE_A_SPARSE=${CASE_A_SPARSE:-}       ; CASE_A_KERNEL=${CASE_A_KERNEL:-} ; CASE_A_ATTN=${CASE_A_ATTN:-}
CASE_B_SPARSE=${CASE_B_SPARSE:-128x64} ; CASE_B_KERNEL=${CASE_B_KERNEL:-} ; CASE_B_ATTN=${CASE_B_ATTN:-}
CASE_C_SPARSE=${CASE_C_SPARSE:-128}    ; CASE_C_KERNEL=${CASE_C_KERNEL:-64x64} ; CASE_C_ATTN=${CASE_C_ATTN:-}
CASE_D_SPARSE=${CASE_D_SPARSE:-64x64}  ; CASE_D_KERNEL=${CASE_D_KERNEL:-64x64} ; CASE_D_ATTN=${CASE_D_ATTN:-}
# P ignores both geometry knobs (the packed path builds and reads no BlockMask).
CASE_P_SPARSE=${CASE_P_SPARSE:-}       ; CASE_P_KERNEL=${CASE_P_KERNEL:-} ; CASE_P_ATTN=${CASE_P_ATTN:-packed}

if (( WARMUP % LOG_INTERVAL != 0 )); then
  echo "WARMUP ($WARMUP) must be a multiple of LOG_INTERVAL ($LOG_INTERVAL)" >&2
  exit 2
fi

# Resolve a case's geometry the same way the trainer will, so a typo in the table
# fails here instead of 20 GPU-minutes later.
_GEOMETRY_PY='
from minwm.modeling.wan21.flex_config import geometry
(sparse_q, sparse_kv), (tile_m, tile_n) = geometry()
print(f"sparse={sparse_q}x{sparse_kv} kernel={tile_m}x{tile_n}")
'
_geometry() {  # $1 sparse value ("" = leave unset), $2 compute tile value ("" = leave unset)
  # Options must precede assignments for env(1), hence the two lists; the +"${a[@]}"
  # idiom keeps empty arrays legal under `set -u` on bash 4.2.
  local opts=() vars=()
  if [ -n "$1" ]; then vars+=("$SPARSE_VAR=$1"); else opts+=(-u "$SPARSE_VAR"); fi
  if [ -n "$2" ]; then vars+=("$KERNEL_VAR=$2"); else opts+=(-u "$KERNEL_VAR"); fi
  env ${opts[@]+"${opts[@]}"} ${vars[@]+"${vars[@]}"} "$PYTHON" -c "$_GEOMETRY_PY"
}

# What this case must show up in the log: the resolved flex geometry, or the
# packed marker (whose numbers depend on the data config, so only its presence
# is checked here — the table prints what the run actually reported).
_expect() {  # $1 attn value ("" = flex), $2 sparse, $3 kernel
  if [ "${1:-}" = "packed" ]; then echo "packed TF attention:"; else _geometry "$2" "$3"; fi
}

echo "=== attention A/B: cases $CASES ==="
echo "  python:  $PYTHON"
echo "  steps:   $STEPS per case (first $WARMUP discarded, log every $LOG_INTERVAL)"
echo "  gpus:    $NPROC_PER_NODE x nproc, sp_size=$SP_SIZE, batch=$BATCH_SIZE, seed=$SEED"
echo "  out:     $ROOT"
for _case in $CASES; do
  _svar="CASE_${_case}_SPARSE"; _kvar="CASE_${_case}_KERNEL"; _avar="CASE_${_case}_ATTN"
  echo "  case $_case:  $(_expect "${!_avar}" "${!_svar}" "${!_kvar}")"
done
echo

# ---- build the run list (repeating a case -> caseA2, caseB2, ...) ------------
declare -A _seen=()
declare -a RUN_NAMES=() RUN_LETTERS=() RUN_SPARSE=() RUN_KERNEL=() RUN_ATTN=() RUN_EXPECT=()
for _case in $CASES; do
  _svar="CASE_${_case}_SPARSE"; _kvar="CASE_${_case}_KERNEL"; _avar="CASE_${_case}_ATTN"
  _sparse=${!_svar}; _kernel=${!_kvar}; _attn=${!_avar}
  case "$_case" in
    A|B|C|D|P) ;;
    *) echo "unknown case '$_case' (expected one of A B C D P)" >&2; exit 2 ;;
  esac
  _n=$(( ${_seen[$_case]:-0} + 1 )); _seen[$_case]=$_n
  _name="case$_case"; (( _n > 1 )) && _name="$_name$_n"
  RUN_NAMES+=("$_name"); RUN_LETTERS+=("$_case")
  RUN_SPARSE+=("$_sparse"); RUN_KERNEL+=("$_kernel"); RUN_ATTN+=("$_attn")
  RUN_EXPECT+=("$(_expect "$_attn" "$_sparse" "$_kernel")")
done

mkdir -p "$ROOT"
_failed=0
for _i in "${!RUN_NAMES[@]}"; do
  _name=${RUN_NAMES[$_i]}; _sparse=${RUN_SPARSE[$_i]}; _kernel=${RUN_KERNEL[$_i]}
  _attn=${RUN_ATTN[$_i]}
  _dir="$ROOT/$_name"
  # Never silently reuse a directory: a stale log.txt would be parsed as this run.
  if [ -e "$_dir/logs/log.txt" ]; then
    _stale="$_dir.prev.$(date +%Y%m%d_%H%M%S)"
    mv "$_dir" "$_stale"
    echo "note: previous $_name moved to $_stale"
  fi
  mkdir -p "$_dir"

  # env(1) parses options before assignments: keep -u flags in their own list.
  _opts=(); _vars=()
  if [ -n "$_sparse" ]; then _vars+=("$SPARSE_VAR=$_sparse"); else _opts+=(-u "$SPARSE_VAR"); fi
  if [ -n "$_kernel" ]; then _vars+=("$KERNEL_VAR=$_kernel"); else _opts+=(-u "$KERNEL_VAR"); fi
  if [ -n "$_attn" ]; then _vars+=("$ATTN_VAR=$_attn"); else _opts+=(-u "$ATTN_VAR"); fi

  echo "=== $_name: ${RUN_EXPECT[$_i]} -> $_dir ==="
  if env ${_opts[@]+"${_opts[@]}"} ${_vars[@]+"${_vars[@]}"} \
        OUT_DIR="$_dir" MAX_STEPS="$STEPS" CKPT_INTERVAL=0 LOG_INTERVAL="$LOG_INTERVAL" \
        SEED="$SEED" NPROC_PER_NODE="$NPROC_PER_NODE" SP_SIZE="$SP_SIZE" BATCH_SIZE="$BATCH_SIZE" \
        bash "$_SCRIPT_DIR/train_stage1_wan_action2v.sh" "$@" 2>&1 | tee "$_dir/console.log"; then
    echo "--- $_name done ---"
  else
    echo "!!! $_name FAILED (see $_dir/console.log) !!!" >&2
    _failed=1
  fi
done

# ---- summary ----------------------------------------------------------------
# Parses logs/log.txt (rank 0 only; MetricsProcessor.log runs on the main process
# and writes "step N ... ms/step: X" there every log_interval steps).
_specs=()
for _i in "${!RUN_NAMES[@]}"; do
  _specs+=("${RUN_NAMES[$_i]}|${RUN_LETTERS[$_i]}|${RUN_ATTN[$_i]}|${RUN_EXPECT[$_i]}")
done

set +e
"$PYTHON" - "$ROOT" "$WARMUP" "${_specs[@]}" <<'PY'
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root, warmup = Path(sys.argv[1]), int(sys.argv[2])
runs = [a.split("|") for a in sys.argv[3:]]

STEP_RE = re.compile(r"\bstep\s+(\d+)\b")
MS_RE = re.compile(r"\bms/step:\s*([0-9.eE+-]+)")
SPS_RE = re.compile(r"\bsteps/sec:\s*([0-9.eE+-]+)")
MEM_RE = re.compile(r"memory/max_reserved\(GiB\):\s*([0-9.eE+-]+)")
MARK_RE = re.compile(r"flex attention block size: sparse=(\d+x\d+) kernel=(\d+x\d+)")
PACK_RE = re.compile(r"packed TF attention: (\d+) segments,.*?kv_tokens=(\d+)")

bad = False
by_case: dict[str, list[float]] = defaultdict(list)
print()
print(f"{'case':<8} {'attn':>7} {'geometry':<34} {'steps':>6} {'ms/step':>9} {'median':>9} "
      f"{'min':>8} {'steps/s':>8} {'peak_GiB':>9}  note")
print("-" * 118)
for name, letter, attn, expected in runs:
    log = root / name / "logs" / "log.txt"
    ms, sps, mem, flex_marks, packed_marks = [], [], [], set(), set()
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            if (m := MARK_RE.search(line)):
                flex_marks.add((m.group(1), m.group(2)))
            if (m := PACK_RE.search(line)):
                packed_marks.add((m.group(1), m.group(2)))
            if not (sm := STEP_RE.search(line)) or int(sm.group(1)) <= warmup:
                continue
            if (mm := MS_RE.search(line)):
                ms.append(float(mm.group(1)))
            if (g := SPS_RE.search(line)):
                sps.append(float(g.group(1)))
            if (g := MEM_RE.search(line)):
                mem.append(float(g.group(1)))

    packed = attn == "packed"
    flex_mark = sorted(flex_marks)[0] if flex_marks else None
    pack_mark = sorted(packed_marks)[0] if packed_marks else None
    if packed:
        geometry = f"segments={pack_mark[0]} kv={pack_mark[1]}" if pack_mark else ""
    else:
        geometry = f"sparse={flex_mark[0]} kernel={flex_mark[1]}" if flex_mark else ""

    note = ""
    if packed and not pack_mark:
        note = "!! no packed marker: MINWM_TF_ATTN=packed never reached tf_geometry"
        bad = True
    elif packed and flex_mark:
        note = (
            f"!! packed case also built a BlockMask "
            f"(sparse={flex_mark[0]} kernel={flex_mark[1]})"
        )
        bad = True
    elif not packed and not flex_mark:
        note = "!! no flex geometry marker in the log (case never reached the mask build?)"
        bad = True
    elif not packed and geometry != expected:
        note = f"!! asked {expected}, log says {geometry}"
        bad = True
    elif not ms:
        note = f"!! no steady-state steps logged (need max_steps > WARMUP={warmup})"
        bad = True
    if ms:
        by_case[letter].append(statistics.fmean(ms))

    print(
        f"{name:<8} {attn or 'flex':>7} {geometry:<34} {len(ms):>6} "
        f"{statistics.fmean(ms) if ms else float('nan'):>9.1f} "
        f"{statistics.median(ms) if ms else float('nan'):>9.1f} "
        f"{min(ms) if ms else float('nan'):>8.1f} "
        f"{statistics.fmean(sps) if sps else float('nan'):>8.3f} "
        f"{max(mem) if mem else float('nan'):>9.1f}  {note}"
    )

print("-" * 118)
mean = {c: statistics.fmean(v) for c, v in by_case.items()}
for letter in sorted(mean):
    geom = next((e for n, l, a, e in runs if l == letter), "?")
    print(f"case {letter} ({geom}): {len(by_case[letter])} run(s), mean {mean[letter]:.1f} ms/step")

base = mean.get("A")
if base:
    print(f"\nvs baseline A ({base:.1f} ms/step):")
    for letter in ("B", "C", "D", "P"):
        if letter in mean:
            tail = "   <- packed vs flex" if letter == "P" else ""
            print(f"  {letter}: {mean[letter] / base:.3f}x  "
                  f"({100 * (mean[letter] / base - 1):+.1f}%){tail}")
    if "D" in mean and "C" in mean:
        print(f"  C -> D (same 64x64 compute tile): {mean['D'] / mean['C']:.3f}x  "
              f"({100 * (mean['D'] / mean['C'] - 1):+.1f}%)   <- sparse-geometry effect alone")
    print("\nB/A isolates the KV axis at the default compute tile; D/C isolates the "
          "sparse geometry at a\nfixed 64x64 tile; C/A prices the compute tile alone "
          "(expect it to be a loss: the A100\nforward tile wants 128x64). P/A is the "
          "only one that swaps the kernel rather than the\ntiling, and it is the one "
          "the backward time is expected to move on.")
elif not bad:
    print('only one case present: run at least "A" and one other for a comparison')
sys.exit(1 if bad else 0)
PY
_exit=$?
set -e

if (( _failed )); then
  echo "at least one case failed; see the console logs under $ROOT" >&2
  exit 1
fi
exit "$_exit"
