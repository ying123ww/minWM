#!/bin/bash
# A/B: main (upstream flex + BlockMask) vs the packed teacher-forcing attention.
#
# This is the end-to-end number a PR has to show: the *whole* stage-1 step, both
# arms on the same GPUs, same seed / data / batch / step count, so the only
# difference between the two runs is the attention implementation.
#
#   arm      revision                             attention
#   base     BASE_REF   (default main)            upstream: flex_attention + BlockMask
#   packed   PACKED_REF (default this branch)     MINWM_TF_ATTN=packed: one un-masked
#                                                 flash_attn_varlen_func per layer
#
# PACKED_REF defaults to the branch this script is run from: the work branch is the
# experiment (packed + the default-off flex knobs), and the PR commit has the same
# packed code. To measure the PR revision itself instead:
#
#   BASE_REF=main PACKED_REF=feat/packed-tf-attention bash scripts/ab_main_vs_packed.sh
#
# The two arms are checked out in this working tree, one after the other (git
# worktree does not exist on this cluster: git 1.8.3.1). Everything else the run
# needs - the untracked launcher, the gitignored ckpts/ dataset/ symlinks, the
# data - stays where it is. The branch that was checked out on entry is restored
# on exit, including on Ctrl-C.
#
# Usage on the GPU node (the launcher starts torchrun itself, no scheduler):
#
#   bash scripts/ab_main_vs_packed.sh                  # 60 steps/arm, 20 discarded
#   STEPS=4 WARMUP=0 LOG_INTERVAL=1 bash scripts/ab_main_vs_packed.sh   # smoke run
#   NPROC_PER_NODE=4 SP_SIZE=2 bash scripts/ab_main_vs_packed.sh        # 4 GPUs, sp2
#   bash scripts/ab_main_vs_packed.sh data.batch_size=2                 # extra dotlist
#
# Expect ~30 min (base, 60 steps) + ~20 min (packed) + ~5 min of startup. Each arm
# writes a ~17 GB checkpoint at the end of max_steps; KEEP_CKPT=1 keeps it.
# The summary parses $ROOT/<arm>/logs/log.txt (rank 0) and refuses to print a
# verdict if an arm did not run the path it was asked for: the packed arm must log
# "packed TF attention:", the base arm must not.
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

# ---- knobs -------------------------------------------------------------------
STEPS=${STEPS:-60}                 # training steps per arm (max_steps)
WARMUP=${WARMUP:-20}               # discarded: mask build, flex/kernel compile, cudnn warmup
LOG_INTERVAL=${LOG_INTERVAL:-5}    # must divide WARMUP so whole log windows are dropped
SEED=${SEED:-20260801}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
SP_SIZE=${SP_SIZE:-1}
BATCH_SIZE=${BATCH_SIZE:-1}
BASE_REF=${BASE_REF:-main}
PACKED_REF=${PACKED_REF:-$(git rev-parse --abbrev-ref HEAD)}   # before any checkout
ATTN_VAR=MINWM_TF_ATTN
ROOT=${ROOT:-$_PROJECT_ROOT/outputs/ab_main_vs_packed}
LAUNCHER="$_SCRIPT_DIR/train_stage1_wan_action2v.sh"

if (( WARMUP % LOG_INTERVAL != 0 )); then
  echo "WARMUP ($WARMUP) must be a multiple of LOG_INTERVAL ($LOG_INTERVAL)" >&2
  exit 2
fi
# Both arms come from committed revisions, so a dirty tree would mean measuring
# code that is in neither of them.
_git() { git --no-pager "$@"; }
[ -f "$LAUNCHER" ] || { echo "missing launcher: $LAUNCHER" >&2; exit 2; }
[ -z "$(_git status --porcelain --untracked-files=no)" ] || {
  echo "$_PROJECT_ROOT has uncommitted changes; commit or stash them first" >&2; exit 2; }

# torchrun's rendezvous is one TCP port. A leftover run holding it does not fail
# fast: the next arm trains until it reaches the bind and then dies with
# EADDRINUSE, halfway through the A/B, so both checks below are hard stops.
_running=$(pgrep -af 'train_stage1_wan_action2v.sh|torch.distributed.run' || true)
[ -z "$_running" ] || {
  echo "another training run is live on this node:" >&2; echo "$_running" >&2; exit 2; }
_port_free() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null && { exec 3>&-; return 1; }; return 0; }
_pick_port() { for _p in $(seq 29702 29720); do _port_free "$_p" && { echo "$_p"; return 0; }; done; return 1; }
MASTER_PORT=${MASTER_PORT:-$(_pick_port)} || {
  echo "no free rendezvous port in 29702-29720" >&2; exit 2; }

_ORIG_REF="$(_git rev-parse --abbrev-ref HEAD)"
# The baseline checkout has no tracked launcher. Keep a sibling copy so
# that it still resolves _env.sh and the repository root for both runs.
_saved_launcher=$(mktemp "$_SCRIPT_DIR/.train_stage1.XXXXXXXX")
_restore() {
  rm -f -- "$_saved_launcher"
  cd "$_PROJECT_ROOT"
  _git checkout --quiet "$_ORIG_REF" || {
    echo "!!! could not restore $_ORIG_REF - do it by hand: git checkout $_ORIG_REF" >&2; return; }
  echo "(working tree restored to $_ORIG_REF)"
}
trap _restore EXIT
cp -- "$LAUNCHER" "$_saved_launcher"
LAUNCHER=$_saved_launcher
# A fatal signal (Ctrl-C, a closed terminal, `... | head` hanging up) must not
# leave the tree on an arm's revision: turn each into a normal exit so EXIT runs.
for _sig in INT TERM HUP PIPE; do trap 'exit 1' "$_sig"; done

# ---- the two arms ------------------------------------------------------------
ARM_NAMES=(base packed)
ARM_REFS=("$BASE_REF" "$PACKED_REF")
# What the log must show. main has no packed module at all, so the file check below
# is what keeps a mis-checkout from being measured; the marker checks the same
# thing one level deeper, in the run itself.
ARM_MARKS=("" "packed TF attention:")
ARM_SHAS=("" "")

echo "=== main vs packed: end-to-end stage-1 A/B ==="
echo "  python:  $PYTHON"
echo "  steps:   $STEPS per arm (first $WARMUP discarded, log every $LOG_INTERVAL)"
echo "  gpus:    $NPROC_PER_NODE x nproc, sp_size=$SP_SIZE, batch=$BATCH_SIZE, seed=$SEED"
echo "  out:     $ROOT"
echo "  port:    $MASTER_PORT (torchrun rendezvous)"
echo "  base:    $BASE_REF"
echo "  packed:  $PACKED_REF"
echo

mkdir -p "$ROOT"
_failed=0
for _i in "${!ARM_NAMES[@]}"; do
  _arm=${ARM_NAMES[$_i]}; _ref=${ARM_REFS[$_i]}; _mark=${ARM_MARKS[$_i]}
  _dir="$ROOT/$_arm"
  echo "=== $_arm: $_ref -> $_dir ==="
  _git checkout --quiet "$_ref"
  ARM_SHAS[$_i]="$(_git rev-parse --short HEAD)"
  echo "  commit:  ${ARM_SHAS[$_i]} $(_git log -1 --format=%s)"

  case "$_arm" in
    packed) [ -f minwm/modeling/wan21/packed_tf.py ] || {
      echo "!!! $_ref has no packed_tf.py - wrong revision for the packed arm" >&2
      _failed=1; continue; } ;;
    base)   [ ! -f minwm/modeling/wan21/packed_tf.py ] || {
      echo "!!! $_ref already contains packed_tf.py - BASE_REF is not a main-like revision" >&2
      _failed=1; continue; } ;;
  esac

  # Never let a log from an earlier invocation stand in for this run.
  mkdir -p "$_dir"
  rm -f "$_dir/logs/log.txt"

  _env=(OUT_DIR="$_dir" MAX_STEPS="$STEPS" CKPT_INTERVAL=0 LOG_INTERVAL="$LOG_INTERVAL"
        SEED="$SEED" NPROC_PER_NODE="$NPROC_PER_NODE" SP_SIZE="$SP_SIZE"
        BATCH_SIZE="$BATCH_SIZE" MASTER_PORT="$MASTER_PORT")
  _envopts=()                       # `env` only takes options before the assignments
  if [ -n "$_mark" ]; then
    _env+=("$ATTN_VAR=packed")
  else
    _envopts+=(-u "$ATTN_VAR")      # the base arm must not inherit a packed setting
  fi

  if env "${_envopts[@]+"${_envopts[@]}"}" "${_env[@]}" bash "$LAUNCHER" "$@" \
        2>&1 | tee "$_dir/console.log"; then
    echo "--- $_arm done ---"
  else
    echo "!!! $_arm FAILED (see $_dir/console.log) !!!" >&2
    _failed=1
  fi
  # The trainer always saves once at the end of max_steps (~17 GB for this model,
  # after the last step is logged). Nothing in this A/B reads it, and two arms
  # would leave 35 GB behind, so it goes unless it is asked for.
  if [ "${KEEP_CKPT:-0}" = 1 ]; then
    echo "  kept the end-of-run checkpoint: $_dir/ckpts"
  elif [ -d "$_dir/ckpts" ]; then
    echo "  dropped the end-of-run checkpoint ($(du -sh "$_dir/ckpts" | cut -f1)) - KEEP_CKPT=1 keeps it"
    rm -rf "$_dir/ckpts"
  fi
  echo
done

# ---- summary ----------------------------------------------------------------
# rank 0 (the main process) writes "step N ... ms/step: X ... steps/sec: Y" and
# "memory/max_reserved(GiB): Z" to $OUT_DIR/logs/log.txt every log_interval steps.
set +e
"$PYTHON" - "$ROOT" "$WARMUP" \
    "${ARM_NAMES[0]}" "${ARM_REFS[0]}" "${ARM_SHAS[0]}" \
    "${ARM_NAMES[1]}" "${ARM_REFS[1]}" "${ARM_SHAS[1]}" <<'PY'
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
warmup = int(sys.argv[2])
arms = [tuple(sys.argv[3:6]), tuple(sys.argv[6:9])]

STEP_RE = re.compile(r"\bstep\s+(\d+)\b")
MS_RE = re.compile(r"\bms/step:\s*([0-9.eE+-]+)")
SPS_RE = re.compile(r"\bsteps/sec:\s*([0-9.eE+-]+)")
MEM_RE = re.compile(r"memory/max_reserved\(GiB\):\s*([0-9.eE+-]+)")
PACK_RE = re.compile(r"packed TF attention: \d+ segments")
FLEX_RE = re.compile(r"flex attention block size")

bad = False
stats = {}
print()
print(f"{'arm':<7} {'revision':<34} {'steps':>5} {'ms/step':>10} {'s/step':>8} "
      f"{'steps/s':>8} {'peak_GiB':>9}  path")
print("-" * 102)
for arm, ref, sha in arms:
    log = root / arm / "logs" / "log.txt"
    ms, sps, mem, packed_marks, flex_marks = [], [], [], 0, 0
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            packed_marks += bool(PACK_RE.search(line))
            flex_marks += bool(FLEX_RE.search(line))
            sm = STEP_RE.search(line)
            if not sm or int(sm.group(1)) <= warmup:
                continue
            if mm := MS_RE.search(line):
                ms.append(float(mm.group(1)))
            if g := SPS_RE.search(line):
                sps.append(float(g.group(1)))
            if g := MEM_RE.search(line):
                mem.append(float(g.group(1)))

    if not log.exists():
        note = f"!! no log at {log}"; bad = True
    elif arm == "packed" and not packed_marks:
        note = "!! packed arm never logged 'packed TF attention:' - wrong path?"; bad = True
    elif arm == "base" and packed_marks:
        note = "!! base arm logged the packed marker - wrong path?"; bad = True
    elif not ms:
        note = f"!! no steady-state steps logged (need more than WARMUP={warmup})"; bad = True
    else:
        note = "packed" if packed_marks else "flex+BlockMask"
    stats[arm] = (
        statistics.fmean(ms) if ms else float("nan"),
        statistics.fmean(sps) if sps else float("nan"),
        max(mem) if mem else float("nan"),
    )
    m_ms, m_sps, m_mem = stats[arm]
    print(f"{arm:<7} {ref + ' @ ' + sha:<34} {len(ms):>5} {m_ms:>10.1f} "
          f"{m_ms / 1e3:>8.2f} {m_sps:>8.4f} {m_mem:>9.1f}  {note}")
print("-" * 102)

if not bad:
    b, p = stats["base"], stats["packed"]
    print(f"\npacked / base: {p[0] / b[0]:.3f}x step time ({100 * (p[0] / b[0] - 1):+.1f}%),  "
          f"{b[1] / p[1]:.3f}x throughput ({p[1] / b[1] - 1:+.1%} steps/s),  "
          f"peak memory {p[2] - b[2]:+.1f} GiB")
    print(f"per step: {b[0] / 1e3:.2f} s -> {p[0] / 1e3:.2f} s, {b[0] / 1e3 - p[0] / 1e3:.2f} s saved")
    print("\nBoth arms: same seed, data, global batch and step count, same node and GPUs;")
    print(f"first {warmup} steps discarded; ms/step is the mean over the logged steps.")
    print("The only difference between the arms is the attention implementation, so the")
    print("ratio is the step-level effect of the packed lowering.")
else:
    print("incomplete: see the notes above")
sys.exit(1 if bad else 0)
PY
_exit=$?
set -e

if (( _failed )); then
  echo "at least one arm failed; see the console logs under $ROOT" >&2
  exit 1
fi
exit "$_exit"
