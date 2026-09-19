# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Flex-attention block geometry, read from the environment (opt-in A/B knobs).

Two independent geometries decide how a flex-attention step is executed, and the
whole point of the knobs is that they can be varied separately:

* the **sparse geometry** — the ``BlockMask`` granularity built by
  ``create_block_mask``, as ``(Q_BLOCK, KV_BLOCK)`` (upstream: ``128x128``). It
  only decides which ``mask_mod`` evaluations can be amortized: a sparse block
  that is entirely visible becomes a "full" block whose mask is skipped, an
  entirely masked one becomes "empty". The attention math is identical either
  way, so the sparse geometry is a pure efficiency knob: a finer KV axis buys
  mask accuracy (fewer masked-out tiles wasted, more skipped), a coarser one
  buys smaller index tensors.
* the **compute geometry** — the Triton tile ``(BLOCK_M, BLOCK_N)`` the generated
  kernel iterates with (upstream: ``128x64`` forward, ``16x16`` backward, from
  torch's ``FlexConfig`` heuristics). Unlike the sparse geometry this one changes
  the arithmetic density of the kernel itself: it decides how much of the sparse
  mask is loaded at once and thus how well K/V reuse in shared memory pays off.

They are *not* independent: torch's flex kernel selection enforces
``SPARSE_KV % BLOCK_N == 0`` and ``SPARSE_Q % BLOCK_M == 0``, and because the
non-autotuned heuristic list holds a single config, a violation raises
``ValueError`` rather than falling back. :func:`kernel_options` therefore derives
a compute geometry that divides the sparse one (``min(sparse, 128)`` for M,
``min(sparse, 64)`` for N — which reproduces the upstream heuristic for the
default sparse geometry), and :func:`kernel_block_size` validates any explicit
override against the same rule.

Knobs, both ``N`` or ``AxB``, both read once per process:

* ``MINWM_FLEX_BLOCK_SIZE``  — sparse geometry, e.g. ``32``, ``128x64``, ``64x64``
* ``MINWM_FLEX_KERNEL_BLOCK`` — compute geometry, e.g. ``64x64``, ``128x64``

Left unset the call sites take the exact code path they took before this module
existed: upstream sparse geometry, and no ``kernel_options`` argument at all, so
the compiled flex graph is unchanged.
"""

import os

from minwm.utils.logger import init_logger

__all__ = [
    "DEFAULT_KERNEL_BLOCK",
    "DEFAULT_SPARSE_BLOCK",
    "describe",
    "geometry",
    "kernel_block_size",
    "kernel_options",
    "sparse_block_size",
]

logger = init_logger(__name__)

SPARSE_ENV_VAR = "MINWM_FLEX_BLOCK_SIZE"
KERNEL_ENV_VAR = "MINWM_FLEX_KERNEL_BLOCK"

Pair = tuple[int, int]

#: Upstream ``create_block_mask`` geometry, and the upper bound of both knobs:
#: the sequence-length padding in ``causal.py`` / ``blocks.py`` stays
#: 128-aligned, so a larger block would not divide it.
DEFAULT_SPARSE_BLOCK: Pair = (128, 128)

#: Upstream forward Triton tiles (``FlexConfig(128, 64, 3, 4)`` for bf16 /
#: head_dim <= 256 on A100). Passing exactly these is a no-op, so they are never
#: passed: see :func:`kernel_options`.
DEFAULT_KERNEL_BLOCK: Pair = (128, 64)

#: Lower bound of both knobs. The backward heuristic tile is ``16x16`` and its
#: config filter is evaluated against *that* tile, not against an override, so a
#: geometry with an axis below 16 leaves the backward kernel without a config.
MIN_BLOCK = 16

_sparse: Pair | None = None
_kernel: Pair | None = None
_options: dict[str, int] | None = None
_announced = False


def _parse_pair(raw: str, var: str) -> Pair:
    """Parse ``"N"`` or ``"AxB"`` into a validated ``(A, B)`` power-of-two pair."""
    parts = raw.lower().replace(" ", "").split("x")
    if len(parts) not in (1, 2):
        raise ValueError(f"{var}={raw!r} is not an integer or an AxB pair")
    axes = []
    for part in parts if len(parts) == 2 else parts * 2:
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(f"{var}={raw!r} is not an integer or an AxB pair") from exc
        if value < MIN_BLOCK or value > DEFAULT_SPARSE_BLOCK[0] or value & (value - 1):
            raise ValueError(
                f"{var}={raw!r}: each axis must be a power of two in "
                f"[{MIN_BLOCK}, {DEFAULT_SPARSE_BLOCK[0]}]"
            )
        axes.append(value)
    return axes[0], axes[1]


def _sparse_pair() -> Pair:
    global _sparse
    if _sparse is None:
        raw = os.environ.get(SPARSE_ENV_VAR, "").strip()
        _sparse = _parse_pair(raw, SPARSE_ENV_VAR) if raw else DEFAULT_SPARSE_BLOCK
        _announce()
    return _sparse


def sparse_block_size() -> int | tuple[int, int]:
    """Sparse ``BlockMask`` geometry, for ``create_block_mask(BLOCK_SIZE=...)``.

    Returns:
        int | tuple[int, int]: ``N`` for a square geometry (so the default call
        site stays literally ``BLOCK_SIZE=128``), else ``(Q_BLOCK, KV_BLOCK)``
        — ``create_block_mask`` accepts either form.
    """
    q, kv = _sparse_pair()
    return q if q == kv else (q, kv)


def kernel_block_size() -> Pair:
    """Forward compute geometry ``(BLOCK_M, BLOCK_N)`` actually in effect.

    ``$MINWM_FLEX_KERNEL_BLOCK`` if set, else the upstream heuristic capped at the
    sparse geometry so it always divides.

    Returns:
        tuple[int, int]: the Triton tiles the forward flex kernel is built with.

    Raises:
        ValueError: if the requested tile does not divide the sparse geometry.
    """
    global _kernel
    if _kernel is None:
        q, kv = _sparse_pair()
        raw = os.environ.get(KERNEL_ENV_VAR, "").strip()
        _kernel = (
            _parse_pair(raw, KERNEL_ENV_VAR)
            if raw
            else (min(q, DEFAULT_KERNEL_BLOCK[0]), min(kv, DEFAULT_KERNEL_BLOCK[1]))
        )
        m, n = _kernel
        if q % m or kv % n:
            raise ValueError(
                f"{KERNEL_ENV_VAR}='{m}x{n}' must divide the sparse geometry "
                f"{q}x{kv}: torch requires SPARSE_Q % BLOCK_M == 0 and "
                f"SPARSE_KV % BLOCK_N == 0 and raises instead of falling back"
            )
    return _kernel


def kernel_options() -> dict[str, int] | None:
    """Triton tile overrides matching :func:`kernel_block_size`.

    The ``fwd_`` prefix is torch's own routing convention: prefixed options are
    un-prefixed for the forward kernel and dropped for the backward one.

    Returns:
        dict[str, int] | None: extra ``flex_attention`` keyword arguments, or
        ``None`` when the compute geometry is already the upstream heuristic —
        i.e. the caller passes nothing and the compiled graph stays identical to
        the pre-knob one. Holds for the default *and* for sparse geometries whose
        derived tile is still ``128x64`` (e.g. ``128x64`` sparse).
    """
    global _options
    if _options is None:
        m, n = kernel_block_size()
        _options = {} if (m, n) == DEFAULT_KERNEL_BLOCK else {"fwd_BLOCK_M": m, "fwd_BLOCK_N": n}
    return _options or None


def geometry() -> tuple[Pair, Pair]:
    """``(sparse, compute)`` as pairs, for launch scripts and the log marker."""
    return _sparse_pair(), kernel_block_size()


def describe() -> str:
    """One-line summary of the resolved geometries, for launch scripts and logs."""
    (q, kv), (m, n) = geometry()
    source = "torch default" if kernel_options() is None else KERNEL_ENV_VAR
    return (
        f"sparse {q}x{kv} (BlockMask), compute {m}x{n} (BLOCK_M x BLOCK_N, {source}), "
        f"{SPARSE_ENV_VAR}={os.environ.get(SPARSE_ENV_VAR, '<unset>')} "
        f"{KERNEL_ENV_VAR}={os.environ.get(KERNEL_ENV_VAR, '<unset>')}"
    )


def _reset_cache() -> None:
    """Forget the per-process cache and re-read the env vars on the next call.

    Only for tests: production code reads the env once per process, so an
    override cannot be applied halfway through a run.
    """
    global _sparse, _kernel, _options, _announced
    _sparse = None
    _kernel = None
    _options = None
    _announced = False


def _announce() -> None:
    """Log the resolved geometries once per process (rank > 0 file logs included).

    The exact ``sparse=AxB kernel=MxN`` wording is parsed by
    ``scripts/ab_flex_block_size.sh`` to prove that a run really used the
    geometry it asked for.
    """
    global _announced
    if _announced:
        return
    _announced = True
    (q, kv), (m, n) = geometry()
    logger.info(
        "flex attention block size: sparse=%dx%d kernel=%dx%d kernel_options=%s",
        q,
        kv,
        m,
        n,
        kernel_options() or f"torch default ({DEFAULT_KERNEL_BLOCK[0]}, {DEFAULT_KERNEL_BLOCK[1]})",
    )
