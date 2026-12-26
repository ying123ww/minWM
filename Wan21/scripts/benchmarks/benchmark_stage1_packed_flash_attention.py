#!/usr/bin/env python
"""Benchmark an exact packed-FlashAttention form of the Stage 1 TF mask."""

import argparse
import json
import math
import statistics

import flash_attn
import torch

from wan.modules.causal_model import (
    CausalWanModel,
    flex_attention,
    packed_teacher_forcing_flash_attention,
)


_INDEX_CACHE = {}


def _packed_indices(q, num_blocks, block_tokens):
    key = (
        q.device.type,
        q.device.index,
        q.shape[0],
        q.shape[1],
        num_blocks,
        block_tokens,
    )
    if key in _INDEX_CACHE:
        return _INDEX_CACHE[key]

    sequence_tokens = q.shape[1]
    clean_tokens = num_blocks * block_tokens
    q_indices = []
    k_indices = []
    k_lengths = []
    for batch_index in range(q.shape[0]):
        base = batch_index * sequence_tokens
        for block_index in range(num_blocks):
            start = block_index * block_tokens
            end = start + block_tokens
            noisy_start = clean_tokens + start
            noisy_end = noisy_start + block_tokens
            q_indices.extend(
                [
                    torch.arange(base + start, base + end, device=q.device),
                    torch.arange(
                        base + noisy_start, base + noisy_end, device=q.device
                    ),
                ]
            )
            k_indices.extend(
                [
                    torch.arange(base, base + end, device=q.device),
                    torch.cat(
                        [
                            torch.arange(base, base + start, device=q.device),
                            torch.arange(
                                base + noisy_start,
                                base + noisy_end,
                                device=q.device,
                            ),
                        ]
                    ),
                ]
            )
            k_lengths.extend([end, end])

    q_indices = torch.cat(q_indices).long()
    k_indices = torch.cat(k_indices).long()
    inverse_q_indices = torch.empty_like(q_indices)
    inverse_q_indices[q_indices] = torch.arange(
        q_indices.numel(), device=q.device
    )
    q_lengths = torch.full(
        (q.shape[0] * 2 * num_blocks,),
        block_tokens,
        dtype=torch.int32,
        device=q.device,
    )
    k_lengths = torch.tensor(k_lengths, dtype=torch.int32, device=q.device)
    cu_q = torch.cat([q_lengths.new_zeros(1), q_lengths]).cumsum(
        0, dtype=torch.int32
    )
    cu_k = torch.cat([k_lengths.new_zeros(1), k_lengths]).cumsum(
        0, dtype=torch.int32
    )
    result = q_indices, k_indices, inverse_q_indices, cu_q, cu_k
    _INDEX_CACHE[key] = result
    return result


def indexed_teacher_forcing_attention(
    q, k, v, num_blocks, block_tokens, deterministic=False
):
    """Same packed layout using cached token indices instead of many cats."""
    q_indices, k_indices, inverse_q_indices, cu_q, cu_k = _packed_indices(
        q, num_blocks, block_tokens
    )
    flat_shape = (-1, q.shape[2], q.shape[3])
    packed_q = q.reshape(flat_shape).index_select(0, q_indices)
    packed_k = k.reshape(flat_shape).index_select(0, k_indices)
    packed_v = v.reshape(flat_shape).index_select(0, k_indices)
    packed_output = flash_attn.flash_attn_varlen_func(
        q=packed_q,
        k=packed_k,
        v=packed_v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=block_tokens,
        max_seqlen_k=num_blocks * block_tokens,
        dropout_p=0.0,
        softmax_scale=1.0 / math.sqrt(q.shape[-1]),
        causal=False,
        deterministic=deterministic,
    )
    return packed_output.index_select(0, inverse_q_indices).view_as(q)


def segmented_teacher_forcing_attention(
    q, k, v, num_blocks, block_tokens, deterministic=False
):
    """Same mask using ten direct FlashAttention calls and fewer K/V copies."""
    clean_tokens = num_blocks * block_tokens
    clean_outputs = []
    noisy_outputs = []
    for block_index in range(num_blocks):
        start = block_index * block_tokens
        end = start + block_tokens
        noisy_start = clean_tokens + start
        noisy_end = noisy_start + block_tokens
        clean_outputs.append(
            flash_attn.flash_attn_func(
                q[:, start:end],
                k[:, :end],
                v[:, :end],
                dropout_p=0.0,
                softmax_scale=1.0 / math.sqrt(q.shape[-1]),
                causal=False,
                deterministic=deterministic,
            )
        )
        noisy_k = torch.cat(
            [k[:, :start], k[:, noisy_start:noisy_end]], dim=1
        )
        noisy_v = torch.cat(
            [v[:, :start], v[:, noisy_start:noisy_end]], dim=1
        )
        noisy_outputs.append(
            flash_attn.flash_attn_func(
                q[:, noisy_start:noisy_end],
                noisy_k,
                noisy_v,
                dropout_p=0.0,
                softmax_scale=1.0 / math.sqrt(q.shape[-1]),
                causal=False,
                deterministic=deterministic,
            )
        )
    return torch.cat(
        [torch.cat(clean_outputs, dim=1), torch.cat(noisy_outputs, dim=1)],
        dim=1,
    )


def flex_teacher_forcing_attention(q, k, v, num_blocks, block_tokens):
    valid_tokens = q.shape[1]
    padded_tokens = math.ceil(valid_tokens / 128) * 128
    padding = padded_tokens - valid_tokens
    if padding:
        q = torch.cat([q, q.new_zeros(q.shape[0], padding, *q.shape[2:])], dim=1)
        k = torch.cat([k, k.new_zeros(k.shape[0], padding, *k.shape[2:])], dim=1)
        v = torch.cat([v, v.new_zeros(v.shape[0], padding, *v.shape[2:])], dim=1)
    block_mask = CausalWanModel._prepare_teacher_forcing_mask(
        q.device,
        num_frames=4 * num_blocks,
        frame_seqlen=block_tokens // 4,
        num_frame_per_block=4,
    )
    output = flex_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        block_mask=block_mask,
    ).transpose(1, 2)
    return output[:, :valid_tokens]


def tensor_comparison(reference, candidate):
    reference = reference.float()
    candidate = candidate.float()
    delta = candidate - reference
    reference_norm = torch.linalg.vector_norm(reference)
    return {
        "max_abs": delta.abs().max().item(),
        "mean_abs": delta.abs().mean().item(),
        "relative_l2": (
            torch.linalg.vector_norm(delta) / reference_norm.clamp_min(1e-30)
        ).item(),
        "cosine": torch.nn.functional.cosine_similarity(
            reference.flatten(), candidate.flatten(), dim=0
        ).item(),
    }


def check_reference(
    q,
    k,
    v,
    num_blocks,
    block_tokens,
    candidate_attention,
    deterministic=False,
):
    probe = torch.randn_like(q)
    reference_output = flex_teacher_forcing_attention(
        q, k, v, num_blocks=num_blocks, block_tokens=block_tokens
    )
    reference_loss = (reference_output.float() * probe.float()).mean()
    reference_loss.backward()
    reference_grads = [tensor.grad.detach().clone() for tensor in (q, k, v)]
    output_comparison_source = reference_output.detach().clone()

    q.grad = k.grad = v.grad = None
    del reference_output
    candidate_output = candidate_attention(
        q,
        k,
        v,
        num_blocks=num_blocks,
        block_tokens=block_tokens,
        deterministic=deterministic,
    )
    candidate_loss = (candidate_output.float() * probe.float()).mean()
    candidate_loss.backward()
    candidate_grads = [tensor.grad.detach() for tensor in (q, k, v)]
    torch.cuda.synchronize()

    return {
        "reference_loss": reference_loss.item(),
        "candidate_loss": candidate_loss.item(),
        "output": tensor_comparison(
            output_comparison_source, candidate_output.detach()
        ),
        "q_grad": tensor_comparison(reference_grads[0], candidate_grads[0]),
        "k_grad": tensor_comparison(reference_grads[1], candidate_grads[1]),
        "v_grad": tensor_comparison(reference_grads[2], candidate_grads[2]),
    }


def enforce_reference_tolerances(comparison, min_cosine, max_relative_l2):
    failures = []
    for name in ("output", "q_grad", "k_grad", "v_grad"):
        metrics = comparison[name]
        if not all(math.isfinite(value) for value in metrics.values()):
            failures.append(f"{name} contains NaN/Inf: {metrics}")
        if metrics["cosine"] < min_cosine:
            failures.append(
                f"{name} cosine={metrics['cosine']:.8f} < {min_cosine}"
            )
        if metrics["relative_l2"] > max_relative_l2:
            failures.append(
                f"{name} relative_l2={metrics['relative_l2']:.8f} > "
                f"{max_relative_l2}"
            )
    if failures:
        raise RuntimeError("reference gate failed:\n" + "\n".join(failures))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--implementation",
        choices=("packed", "compiled", "indexed", "segmented"),
        default="packed",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--active", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260801)
    parser.add_argument("--check-reference", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--max-relative-l2", type=float, default=0.01)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    num_blocks = 5
    block_tokens = 4 * 1560
    shape = (1, 2 * num_blocks * block_tokens, 12, 128)
    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    candidate_attention = {
        "packed": packed_teacher_forcing_flash_attention,
        "indexed": indexed_teacher_forcing_attention,
        "segmented": segmented_teacher_forcing_attention,
    }.get(args.implementation)
    if args.implementation == "compiled":
        candidate_attention = torch.compile(
            packed_teacher_forcing_flash_attention,
            dynamic=False,
            mode="max-autotune-no-cudagraphs",
        )

    comparison = None
    if args.check_reference:
        comparison = check_reference(
            q,
            k,
            v,
            num_blocks=num_blocks,
            block_tokens=block_tokens,
            candidate_attention=candidate_attention,
            deterministic=args.deterministic,
        )
        enforce_reference_tolerances(
            comparison,
            min_cosine=args.min_cosine,
            max_relative_l2=args.max_relative_l2,
        )
        q.grad = k.grad = v.grad = None

    records = []
    torch.cuda.reset_peak_memory_stats()
    for iteration in range(args.warmup + args.active):
        q.grad = k.grad = v.grad = None
        forward_start = torch.cuda.Event(enable_timing=True)
        forward_end = torch.cuda.Event(enable_timing=True)
        backward_end = torch.cuda.Event(enable_timing=True)
        forward_start.record()
        output = candidate_attention(
            q,
            k,
            v,
            num_blocks=num_blocks,
            block_tokens=block_tokens,
            deterministic=args.deterministic,
        )
        loss = output.float().square().mean()
        forward_end.record()
        loss.backward()
        backward_end.record()
        torch.cuda.synchronize()
        if iteration >= args.warmup:
            records.append(
                {
                    "forward_ms": forward_start.elapsed_time(forward_end),
                    "backward_ms": forward_end.elapsed_time(backward_end),
                    "loss": loss.item(),
                }
            )

    print(
        json.dumps(
            {
                "warmup": args.warmup,
                "active": args.active,
                "implementation": args.implementation,
                "deterministic": args.deterministic,
                "forward_ms_mean": statistics.mean(
                    record["forward_ms"] for record in records
                ),
                "backward_ms_mean": statistics.mean(
                    record["backward_ms"] for record in records
                ),
                "total_ms_mean": statistics.mean(
                    record["forward_ms"] + record["backward_ms"]
                    for record in records
                ),
                "peak_allocated_gib": torch.cuda.max_memory_allocated()
                / (1024**3),
                "loss": records[-1]["loss"],
                "records": records,
                "reference_comparison": comparison,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
