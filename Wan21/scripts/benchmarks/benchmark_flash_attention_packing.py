#!/usr/bin/env python3
"""Compare mathematically equivalent FlashAttention self-attention layouts."""

import statistics

import torch
import flash_attn


TOKENS = 31_200
HEADS = 12
HEAD_DIM = 128
WARMUP = 3
REPEATS = 10


def _cu_seqlens(paths, device):
    return torch.arange(
        0,
        (paths + 1) * TOKENS,
        TOKENS,
        device=device,
        dtype=torch.int32,
    )


def _separate(qs, ks, vs):
    cu = _cu_seqlens(1, qs[0].device)
    return tuple(
        flash_attn.flash_attn_varlen_func(
            q,
            k,
            v,
            cu,
            cu,
            TOKENS,
            TOKENS,
            dropout_p=0.0,
            causal=False,
        )
        for q, k, v in zip(qs, ks, vs)
    )


def _packed_separate(qs, ks, vs):
    cu = _cu_seqlens(1, qs[0].device)
    return tuple(
        flash_attn.flash_attn_varlen_qkvpacked_func(
            torch.stack((q, k, v), dim=1),
            cu,
            TOKENS,
            dropout_p=0.0,
            causal=False,
        )
        for q, k, v in zip(qs, ks, vs)
    )


def _packed_combined(qs, ks, vs):
    qkv = torch.cat(
        [torch.stack((q, k, v), dim=1) for q, k, v in zip(qs, ks, vs)],
        dim=0,
    )
    cu = _cu_seqlens(2, qkv.device)
    output = flash_attn.flash_attn_varlen_qkvpacked_func(
        qkv,
        cu,
        TOKENS,
        dropout_p=0.0,
        causal=False,
    )
    return output[:TOKENS], output[TOKENS:]


def _fixed_two_calls(qs, ks, vs):
    return tuple(
        flash_attn.flash_attn_func(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            dropout_p=0.0,
            causal=False,
        ).squeeze(0)
        for q, k, v in zip(qs, ks, vs)
    )


def _run_once(fn, base_inputs, output_grads):
    inputs = tuple(
        tuple(value.detach().clone().requires_grad_(True) for value in path)
        for path in base_inputs
    )
    qs, ks, vs = zip(*inputs)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    outputs = fn(qs, ks, vs)
    torch.autograd.backward(outputs, output_grads)
    end.record()
    end.synchronize()
    grads = tuple(tuple(value.grad.detach() for value in path) for path in inputs)
    return start.elapsed_time(end), tuple(value.detach() for value in outputs), grads


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(20260731)
    device = torch.device("cuda")
    base_inputs = tuple(
        tuple(
            torch.randn(
                TOKENS,
                HEADS,
                HEAD_DIM,
                device=device,
                dtype=torch.bfloat16,
            )
            for _ in range(3)
        )
        for _ in range(2)
    )
    output_grads = tuple(
        torch.randn(
            TOKENS,
            HEADS,
            HEAD_DIM,
            device=device,
            dtype=torch.bfloat16,
        )
        for _ in range(2)
    )

    variants = {
        "separate_qkv": _separate,
        "packed_two_calls": _packed_separate,
        "packed_one_call": _packed_combined,
        "fixed_two_calls": _fixed_two_calls,
    }
    reference_outputs = None
    reference_grads = None
    for name, fn in variants.items():
        timings = []
        outputs = grads = None
        for index in range(WARMUP + REPEATS):
            elapsed, outputs, grads = _run_once(fn, base_inputs, output_grads)
            if index >= WARMUP:
                timings.append(elapsed)
        if reference_outputs is None:
            reference_outputs = outputs
            reference_grads = grads
            exact = True
        else:
            exact = all(
                torch.equal(left, right)
                for left, right in zip(reference_outputs, outputs)
            ) and all(
                torch.equal(left, right)
                for left_path, right_path in zip(reference_grads, grads)
                for left, right in zip(left_path, right_path)
            )
        print(
            f"{name}: mean={statistics.mean(timings):.3f} ms, "
            f"p50={statistics.median(timings):.3f} ms, exact={exact}"
        )


if __name__ == "__main__":
    main()
