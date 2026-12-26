#!/usr/bin/env python
"""Minimal Stage 1 FlexAttention forward/backward compatibility probe."""

import argparse
import json
import statistics
import time

import torch
from torch.nn.attention.flex_attention import flex_attention as raw_flex_attention

from wan.modules.causal_model import CausalWanModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=("eager", "compiled", "max-autotune", "explicit"),
        required=True,
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--active", type=int, default=3)
    args = parser.parse_args()

    block_mask = CausalWanModel._prepare_teacher_forcing_mask(
        "cuda",
        num_frames=20,
        frame_seqlen=1560,
        num_frame_per_block=4,
    )
    shape = (1, 12, 62464, 128)
    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    if args.variant == "eager":
        attention = raw_flex_attention
        kernel_options = None
    elif args.variant == "compiled":
        attention = torch.compile(
            raw_flex_attention, dynamic=False, mode="default"
        )
        kernel_options = None
    elif args.variant == "max-autotune":
        attention = torch.compile(
            raw_flex_attention,
            dynamic=False,
            mode="max-autotune-no-cudagraphs",
        )
        kernel_options = None
    else:
        attention = torch.compile(
            raw_flex_attention, dynamic=False, mode="default"
        )
        kernel_options = {
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "BLOCK_M1": 32,
            "BLOCK_N1": 32,
            "BLOCK_M2": 32,
            "BLOCK_N2": 32,
        }

    kernel_options = dict(kernel_options or {})

    records = []

    def attention_forward(q_arg, k_arg, v_arg):
        return attention(
            q_arg,
            k_arg,
            v_arg,
            block_mask=block_mask,
            kernel_options=kernel_options,
        )

    torch.cuda.reset_peak_memory_stats()
    for iteration in range(args.warmup + args.active):
        q.grad = k.grad = v.grad = None
        forward_start = torch.cuda.Event(enable_timing=True)
        forward_end = torch.cuda.Event(enable_timing=True)
        backward_end = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        forward_start.record()
        output = attention_forward(q, k, v)
        loss = output.square().mean()
        forward_end.record()
        loss.backward()
        backward_end.record()
        torch.cuda.synchronize()
        if iteration >= args.warmup:
            records.append(
                {
                    "forward_ms": forward_start.elapsed_time(forward_end),
                    "backward_ms": forward_end.elapsed_time(backward_end),
                    "total_wall_s": time.perf_counter() - wall_start,
                    "loss": loss.item(),
                }
            )

    result = {
        "variant": args.variant,
        "warmup": args.warmup,
        "active": args.active,
        "forward_ms_mean": statistics.mean(r["forward_ms"] for r in records),
        "backward_ms_mean": statistics.mean(r["backward_ms"] for r in records),
        "total_wall_s_mean": statistics.mean(
            r["total_wall_s"] for r in records
        ),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
        "loss": records[-1]["loss"],
        "records": records,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
