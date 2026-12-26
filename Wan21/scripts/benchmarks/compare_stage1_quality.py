#!/usr/bin/env python
"""Gate Stage 1 short-run loss/gradient signatures against a baseline."""

import argparse
import json
import math


def relative_delta(reference, candidate):
    return abs(candidate - reference) / max(abs(reference), 1e-30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--max-loss-relative", type=float, default=0.001)
    parser.add_argument("--max-grad-relative", type=float, default=0.001)
    args = parser.parse_args()

    with open(args.baseline, encoding="utf-8") as handle:
        baseline = json.load(handle)
    with open(args.candidate, encoding="utf-8") as handle:
        candidate = json.load(handle)
    if len(baseline) != len(candidate):
        raise RuntimeError(
            f"rank count differs: baseline={len(baseline)}, "
            f"candidate={len(candidate)}"
        )

    loss_deltas = []
    grad_deltas = []
    for rank, (reference, current) in enumerate(zip(baseline, candidate)):
        for key in ("generator_loss", "generator_grad_norm"):
            if key not in reference or key not in current:
                raise RuntimeError(f"rank {rank} is missing {key}")
            if not math.isfinite(reference[key]) or not math.isfinite(current[key]):
                raise RuntimeError(f"rank {rank} {key} contains NaN/Inf")
        loss_deltas.append(
            relative_delta(reference["generator_loss"], current["generator_loss"])
        )
        grad_deltas.append(
            relative_delta(
                reference["generator_grad_norm"],
                current["generator_grad_norm"],
            )
        )

    result = {
        "rank_count": len(baseline),
        "loss_max_relative": max(loss_deltas, default=0.0),
        "loss_mean_relative": (
            sum(loss_deltas) / len(loss_deltas) if loss_deltas else 0.0
        ),
        "grad_norm_max_relative": max(grad_deltas, default=0.0),
        "max_loss_relative": args.max_loss_relative,
        "max_grad_relative": args.max_grad_relative,
    }
    print(json.dumps(result, indent=2, sort_keys=True))

    failures = []
    if result["loss_max_relative"] > args.max_loss_relative:
        failures.append(
            f"loss {result['loss_max_relative']:.8f} > "
            f"{args.max_loss_relative}"
        )
    if result["grad_norm_max_relative"] > args.max_grad_relative:
        failures.append(
            f"grad norm {result['grad_norm_max_relative']:.8f} > "
            f"{args.max_grad_relative}"
        )
    if failures:
        raise RuntimeError("quality signature gate failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
