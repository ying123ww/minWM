#!/usr/bin/env python
"""Microbenchmark: flex+BlockMask vs packed FlashAttention-varlen, TF geometry.

The stage-1 teacher-forcing step is dominated by attention, and the question this
answers is *by how much* the packed lowering (`MINWM_TF_ATTN=packed`, see
``minwm/modeling/wan21/packed_tf.py``) beats the current flex path — before any
of it is used for training.

Three arms, all the same mask and the same shapes:

  flex        torch.compile(flex_attention) + the real BlockMask, padded to 128
  flex-bwd64  same, plus ``bwd_BLOCK_M/N=64`` kernel overrides (5-line change)
  packed      one flash_attn_varlen_func over the lowered segments, unpadded

Each is timed forward and backward separately on one layer (the table
reports that layer and the same number times ``--layers``), and ``--check``
also compares flex vs packed numerically on the same inputs.

Run on an *idle* GPU node (a training job on the same GPUs invalidates this):

    python scripts/bench_packed_tf_attention.py
    python scripts/bench_packed_tf_attention.py --check --repeats 20
"""

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minwm.modeling.wan21 import packed_tf  # noqa: E402
from minwm.modeling.wan21.blocks import _get_flex_attention  # noqa: E402
from minwm.modeling.wan21.causal import CausalWan21Model  # noqa: E402


def build_inputs(batch, clean_tokens, heads, head_dim, device, pad_to):
    total = 2 * clean_tokens
    length = pad_to if pad_to else total
    q = torch.randn(batch, length, heads, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    return q[:, :total], k[:, :total], v[:, :total]


def pad(x, total, length):
    """The trainer's 128-alignment, zero-copy when nothing is needed."""
    extra = length - total
    if not extra:
        return x
    zeros = x.new_zeros(x.shape[0], extra, *x.shape[2:])
    return torch.cat([x, zeros], dim=1)


def mask_pairs(clean_tokens, block_tokens):
    """Exact (q, kv) pairs the teacher-forcing mask leaves unmasked.

    Clean block ``b`` sees ``(b+1)*B`` keys and noisy block ``b`` sees ``b*B``
    (clean prefix) plus its own ``B``: both sum to ``B^2 * N(N+1)/2``, so the
    whole sequence is ``N(N+1)*B^2`` pairs. The BlockMask's non-empty tiles add
    ~1% (partial 128-tiles) on top of this.
    """
    blocks = clean_tokens // block_tokens
    return blocks * (blocks + 1) * block_tokens**2


def ideal_flops(clean_tokens, block_tokens, heads, head_dim):
    """Forward FLOPs (QK^T + PV, no softmax) of :func:`mask_pairs`."""
    return 4 * mask_pairs(clean_tokens, block_tokens) * heads * head_dim


def time_arm(fn, repeats, warmup=3):
    """Median ms and peak GiB of ``fn`` (which must return a differentiable out)."""
    for _ in range(warmup):
        out = fn()
        out.sum().backward()
        del out
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        fwd = (time.perf_counter() - start) * 1e3
        out.sum().backward()
        torch.cuda.synchronize()
        times.append(((time.perf_counter() - start) * 1e3, fwd))
        del out
    peak = torch.cuda.max_memory_allocated() / 2**30
    total = statistics.median(t for t, _ in times)
    return (
        total,
        statistics.median(f for _, f in times),
        total - statistics.median(f for _, f in times),
        peak,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--frame-seqlen", type=int, default=1560)
    ap.add_argument("--nfpb", type=int, default=4, help="num_frame_per_block")
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--layers", type=int, default=30, help="layers to extrapolate to")
    ap.add_argument("--check", action="store_true", help="also compare flex vs packed outputs")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        sys.exit("needs a GPU: flex varlen/FlashAttention are CUDA-only")
    clean = args.frames * args.frame_seqlen
    block = args.nfpb * args.frame_seqlen
    total, padded = 2 * clean, math.ceil(2 * clean / 128) * 128
    flops = ideal_flops(clean, block, args.heads, args.head_dim)
    scale = 1.0 / math.sqrt(args.head_dim)
    print(
        f"geometry: clean={clean} block={block} total={total} padded={padded} "
        f"B={args.batch} H={args.heads} D={args.head_dim}"
        f" | ideal work {flops / 1e12:.1f} TFLOP/layer"
    )

    mask = CausalWan21Model._prepare_teacher_forcing_mask(
        device=device,
        num_frames=args.frames,
        frame_seqlen=args.frame_seqlen,
        num_frame_per_block=args.nfpb,
    )
    geom = packed_tf.tf_geometry(
        clean_tokens=clean, block_tokens=block, batch=args.batch, device=device
    )
    print(f"packed kv buffer: {geom.kv_tokens} rows ({geom.kv_tokens / total:.1f}x the sequence)")
    # Backward keeps each layer's k/v until that layer's own backward runs, so the
    # row count is also what the lowering adds to the step's activation memory.
    item = 2  # bfloat16
    flex_kv = 2 * padded * args.heads * args.head_dim * item
    packed_kv = 2 * geom.kv_tokens * args.heads * args.head_dim * item
    print(
        f"backward-retained k/v: {flex_kv / 2**30:.2f} GiB/layer (flex, padded) vs "
        f"{packed_kv / 2**30:.2f} GiB/layer (packed, {packed_kv / flex_kv:.1f}x) -> "
        f"{args.layers * (packed_kv - flex_kv) / 2**30:+.1f} GiB across {args.layers} layers\n"
    )

    q, k, v = build_inputs(args.batch, clean, args.heads, args.head_dim, device, padded)
    qp, kp, vp = pad(q, total, padded), pad(k, total, padded), pad(v, total, padded)

    def make_inputs(requires_grad=True):
        tensors = []
        for base in (q, k, v):
            t = base.detach().clone().requires_grad_(requires_grad)
            tensors.append(t)
        return tensors

    flex = _get_flex_attention()

    def run_flex(kernel_options):
        def fn():
            qq, kk, vv = make_inputs()
            return flex(
                pad(qq, total, padded).transpose(2, 1),
                pad(kk, total, padded).transpose(2, 1),
                pad(vv, total, padded).transpose(2, 1),
                block_mask=mask,
                **({"kernel_options": kernel_options} if kernel_options else {}),
            )

        return fn

    def run_packed():
        def fn():
            qq, kk, vv = make_inputs()
            return packed_tf.packed_tf_attention(qq, kk, vv, geom)

        return fn

    arms = [
        ("flex", run_flex(None)),
        ("flex-bwd64", run_flex({"bwd_BLOCK_M": 64, "bwd_BLOCK_N": 64})),
        ("packed", run_packed()),
    ]

    print(
        f"{'arm':<12} {'total ms':>9} {'fwd ms':>8} {'bwd ms':>9} "
        f"{'fwd TF/s':>9} {'bwd TF/s':>9} {'x30 layers s':>13} {'peak GiB':>9}"
    )
    print("-" * 86)
    for name, fn in arms:
        total_ms, fwd_ms, bwd_ms, peak = time_arm(fn, args.repeats)
        print(
            f"{name:<12} {total_ms:>9.1f} {fwd_ms:>8.1f} {bwd_ms:>9.1f} "
            f"{flops / (fwd_ms * 1e-3) / 1e12:>9.1f} "
            f"{2 * flops / (bwd_ms * 1e-3) / 1e12:>9.1f} "
            f"{total_ms * args.layers / 1e3:>13.1f} {peak:>9.2f}"
        )
    print(
        "  TFLOP/s of each phase: forward-phase FLOPs (4*D per unmasked q/kv pair) "
        "counted once for\n  fwd and twice for bwd (the usual backward=x2 convention); "
        "one attention call per layer."
    )

    # The packing itself: one pass over the run table per K/V, the only work the
    # lowering adds.
    ks = k.detach().clone()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.repeats):
        _ = packed_tf._pack_kv(ks, geom)
    torch.cuda.synchronize()
    print(
        f"\npacking one K/V buffer: {(time.perf_counter() - start) / args.repeats * 1e3:.2f} ms "
        f"(2 per attention call, x2 calls with prope)"
    )

    if args.check:
        with torch.no_grad():
            # [B, H, L, D] -> [B, L, H, D] like the packed call returns.
            ref = flex(qp.transpose(2, 1), kp.transpose(2, 1), vp.transpose(2, 1), block_mask=mask)
            ref = ref[:, :, :total].transpose(2, 1)
            got = packed_tf.packed_tf_attention(q, k, v, geom)
        diff = (got.float() - ref.float()).abs()
        print(
            f"\nflex vs packed output: max|d|={diff.max().item():.4g} "
            f"mean|d|={diff.mean().item():.4g} |ref|={ref.float().abs().mean().item():.3g} "
            f"scale={scale:.4g}"
        )


if __name__ == "__main__":
    main()
