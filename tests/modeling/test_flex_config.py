"""Unit tests for the flex block-geometry knobs.

Two knobs, both env-gated: ``MINWM_FLEX_BLOCK_SIZE`` (sparse ``BlockMask``
geometry) and ``MINWM_FLEX_KERNEL_BLOCK`` (Triton compute tile). The rules they
have to get right are the divisibility ones torch's flex kernel selection
enforces, and the "unset means upstream" one. CPU-only throughout.
"""

import pytest

from minwm.modeling.wan21 import flex_config

# Upstream torch heuristics: forward FlexConfig(128, 64, 3, 4) for bf16 /
# head_dim <= 256 on A100, backward FlexConfig(16, 16, 1, 4).
FWD_TILE = (128, 64)

# The four geometries of scripts/ab_flex_block_size.sh:
#   case, sparse env, kernel env, resolved sparse, resolved tile, kernel_options
AB_CASES = [
    ("A", None, None, 128, FWD_TILE, None),
    ("B", "128x64", None, (128, 64), FWD_TILE, None),
    ("C", "128", "64x64", 128, (64, 64), {"fwd_BLOCK_M": 64, "fwd_BLOCK_N": 64}),
    ("D", "64x64", "64x64", 64, (64, 64), {"fwd_BLOCK_M": 64, "fwd_BLOCK_N": 64}),
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Every test starts from both knobs unset and no cached values."""
    for var in (flex_config.SPARSE_ENV_VAR, flex_config.KERNEL_ENV_VAR):
        monkeypatch.delenv(var, raising=False)
    flex_config._reset_cache()
    yield
    flex_config._reset_cache()


def _set(monkeypatch, sparse=None, kernel=None):
    for var, value in ((flex_config.SPARSE_ENV_VAR, sparse), (flex_config.KERNEL_ENV_VAR, kernel)):
        if value is None:
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, value)
    flex_config._reset_cache()


class TestDefaults:
    def test_unset_is_upstream(self):
        assert flex_config.sparse_block_size() == 128
        assert flex_config.kernel_block_size() == FWD_TILE
        # None (not an empty dict): callers pass no kernel_options at all, so the
        # compiled flex graph is unchanged from before the knobs existed.
        assert flex_config.kernel_options() is None

    def test_explicit_defaults_are_upstream(self, monkeypatch):
        _set(monkeypatch, sparse="128", kernel="128x64")
        assert flex_config.sparse_block_size() == 128
        assert flex_config.kernel_options() is None

    def test_blank_is_unset(self, monkeypatch):
        _set(monkeypatch, sparse="  ", kernel="")
        assert flex_config.sparse_block_size() == 128
        assert flex_config.kernel_options() is None


class TestAbCases:
    """The four geometries the A/B script runs, resolved as documented."""

    @pytest.mark.parametrize("case,sparse,kernel,exp_sparse,exp_tile,exp_options", AB_CASES)
    def test_case_resolves_as_tabulated(
        self, monkeypatch, case, sparse, kernel, exp_sparse, exp_tile, exp_options
    ):
        _set(monkeypatch, sparse, kernel)
        assert flex_config.sparse_block_size() == exp_sparse, case
        assert flex_config.kernel_block_size() == exp_tile, case
        assert flex_config.kernel_options() == exp_options, case

    def test_square_geometry_keeps_the_int_form(self, monkeypatch):
        """``BLOCK_SIZE=128`` stays an int so case A/C masks are literally upstream."""
        _set(monkeypatch, sparse="128")
        assert isinstance(flex_config.sparse_block_size(), int)
        _set(monkeypatch, sparse="128x64")
        assert flex_config.sparse_block_size() == (128, 64)


class TestDerivedComputeTile:
    @pytest.mark.parametrize("sparse", ["16", "32", "64", "16x64", "64x128", "32x64"])
    def test_derived_tile_divides_the_sparse_geometry(self, monkeypatch, sparse):
        _set(monkeypatch, sparse)
        q, kv = flex_config.geometry()[0]
        m, n = flex_config.kernel_block_size()
        assert (q % m, kv % n) == (0, 0)
        assert m <= FWD_TILE[0] and n <= FWD_TILE[1]  # never above the heuristic

    @pytest.mark.parametrize("sparse", ["128x64", "64x128", "64x64"])
    def test_tile_follows_the_smaller_axis(self, monkeypatch, sparse):
        _set(monkeypatch, sparse)
        q, kv = flex_config.geometry()[0]
        assert flex_config.kernel_block_size() == (min(q, 128), min(kv, 64))

    @pytest.mark.parametrize(
        "sparse,kernel,expected",
        [
            ("128", "16", (16, 16)),
            ("64x64", "32x32", (32, 32)),
            ("128x64", "64x32", (64, 32)),
            ("128x128", "32x128", (32, 128)),
        ],
    )
    def test_explicit_tile_override_is_honoured(self, monkeypatch, sparse, kernel, expected):
        _set(monkeypatch, sparse, kernel)
        assert flex_config.kernel_block_size() == expected


class TestValidation:
    @pytest.mark.parametrize("value", ["0", "-32", "3", "8", "48", "96", "256", "128x8"])
    def test_rejects_non_power_of_two_or_out_of_range(self, monkeypatch, value):
        _set(monkeypatch, sparse=value)
        with pytest.raises(ValueError, match="power of two"):
            flex_config.sparse_block_size()

    @pytest.mark.parametrize("value", ["abc", "64x", "64x64x64", "1e2", "x64"])
    def test_rejects_unparsable_values(self, monkeypatch, value):
        _set(monkeypatch, sparse=value)
        with pytest.raises(ValueError, match="not an integer"):
            flex_config.sparse_block_size()

    def test_kernel_tile_must_divide_the_sparse_geometry(self, monkeypatch):
        _set(monkeypatch, sparse="64x64", kernel="128x64")
        with pytest.raises(ValueError, match="must divide the sparse geometry"):
            flex_config.kernel_block_size()

    def test_kernel_tile_validated_before_any_options_are_returned(self, monkeypatch):
        _set(monkeypatch, sparse="32", kernel="32x128")
        with pytest.raises(ValueError, match="must divide the sparse geometry"):
            flex_config.kernel_options()


def test_describe_names_both_geometries(monkeypatch):
    assert "sparse 128x128" in flex_config.describe()
    assert "compute 128x64" in flex_config.describe()
    assert "torch default" in flex_config.describe()
    _set(monkeypatch, sparse="128x64", kernel="64x64")
    assert "sparse 128x64" in flex_config.describe()
    assert "compute 64x64" in flex_config.describe()


class TestWiring:
    """The knobs must reach both consumers: the mask builders and the flex call."""

    def _mask_builders(self, monkeypatch, seen):
        import torch

        from minwm.modeling.wan21 import causal

        # Identity compile: the TF builder builds its mask under
        # torch.compile(create_block_mask), which would trace the recorder.
        monkeypatch.setattr(torch, "compile", lambda fn, *a, **kw: fn)
        monkeypatch.setattr(
            causal, "create_block_mask", lambda *a, **kw: seen.append(kw["BLOCK_SIZE"])
        )
        return causal.CausalWan21Model

    def test_default_reaches_all_three_mask_builders(self, monkeypatch):
        seen = []
        model = self._mask_builders(monkeypatch, seen)
        model._prepare_blockwise_causal_attn_mask("cpu", num_frames=2, frame_seqlen=8)
        model._prepare_teacher_forcing_mask(
            "cpu", num_frames=2, frame_seqlen=8, num_frame_per_block=1
        )
        model._prepare_blockwise_causal_attn_mask_i2v("cpu", num_frames=2, frame_seqlen=8)
        assert seen == [128, 128, 128]

    def test_geometry_reaches_all_three_mask_builders(self, monkeypatch):
        _set(monkeypatch, sparse="128x64")
        seen = []
        model = self._mask_builders(monkeypatch, seen)
        model._prepare_blockwise_causal_attn_mask("cpu", num_frames=2, frame_seqlen=8)
        model._prepare_teacher_forcing_mask(
            "cpu", num_frames=2, frame_seqlen=8, num_frame_per_block=1
        )
        model._prepare_blockwise_causal_attn_mask_i2v("cpu", num_frames=2, frame_seqlen=8)
        assert seen == [(128, 64)] * 3

    def test_sequence_length_is_unchanged_by_the_knobs(self, monkeypatch):
        """All four cases must keep the same token count; only the tiling differs."""
        import torch

        from minwm.modeling.wan21 import causal

        seen: list[int] = []
        monkeypatch.setattr(torch, "compile", lambda fn, *a, **kw: fn)
        monkeypatch.setattr(causal, "create_block_mask", lambda *a, **kw: seen.append(kw["Q_LEN"]))
        for _, sparse, kernel, _, _, _ in AB_CASES:
            _set(monkeypatch, sparse, kernel)
            causal.CausalWan21Model._prepare_blockwise_causal_attn_mask(
                "cpu", num_frames=20, frame_seqlen=1560
            )
            causal.CausalWan21Model._prepare_teacher_forcing_mask(
                "cpu", num_frames=20, frame_seqlen=1560, num_frame_per_block=4
            )
        # 20 frames * 1560 tokens padded to 128, and clean|noisy doubled.
        assert seen == [31232, 62464] * len(AB_CASES)

    def test_flex_call_gets_kernel_options_only_when_the_tile_changes(self, monkeypatch):
        from minwm.modeling.wan21 import blocks

        assert blocks._flex_extra_kwargs() == {}
        _set(monkeypatch, sparse="128x64")  # case B: sparse only, tiles unchanged
        assert blocks._flex_extra_kwargs() == {}
        _set(monkeypatch, sparse="128", kernel="64x64")  # case C
        assert blocks._flex_extra_kwargs() == {
            "kernel_options": {"fwd_BLOCK_M": 64, "fwd_BLOCK_N": 64}
        }


_ARCH = dict(
    model_type="t2v",
    dim=64,
    ffn_dim=128,
    freq_dim=64,
    text_len=8,
    text_dim=64,
    num_heads=4,
    num_layers=2,
    in_dim=16,
    out_dim=16,
)


def _teacher_forcing_forward(sparse, kernel, monkeypatch):
    """One teacher-forcing forward of a tiny causal model at a given geometry."""
    import torch

    from minwm.modeling.wan21.causal import CausalWan21Model

    _set(monkeypatch, sparse, kernel)

    torch.manual_seed(0)
    model = CausalWan21Model(**_ARCH, use_prope=True, num_frame_per_block=1).eval()
    # head.head and prope_o are zero-init (the latter on purpose), which would
    # make the whole forward — and so the comparison — trivially zero.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("head.head.weight", "prope_o.weight")):
                param.add_(0.1)

    num_frames, h, w = 2, 8, 8
    frame_seqlen = (h // 2) * (w // 2)
    viewmats = torch.eye(4).view(1, 1, 4, 4).repeat(1, num_frames, 1, 1)
    Ks = torch.eye(3).view(1, 1, 3, 3).repeat(1, num_frames, 1, 1)
    with torch.no_grad():
        return model(
            x=[torch.randn(16, num_frames, h, w)],
            t=torch.tensor([[0.3, 0.4]]),
            context=[torch.randn(8, 64)],
            seq_len=num_frames * frame_seqlen,
            clean_x=[torch.randn(16, num_frames, h, w)],
            viewmats=viewmats,
            Ks=Ks,
        )


class TestTeacherForcingForward:
    """End to end: the TF forward must not depend on either geometry.

    Covers all of it at once — the mask builder, both flex call sites (self
    attention and PRoPE) with the compute tiles routed to the forward kernel, and
    the padding. Forward only: the CPU flex backward is not implemented, and the
    CUDA backward tile is left at torch's 16x16 heuristic, which divides every
    geometry the knobs accept.
    """

    @pytest.mark.parametrize("case,sparse,kernel,_s,_t,_o", AB_CASES)
    def test_attention_output_matches_the_baseline(
        self, monkeypatch, case, sparse, kernel, _s, _t, _o
    ):
        import torch

        baseline = _teacher_forcing_forward(None, None, monkeypatch)
        assert float(baseline.norm()) > 1e-3  # non-trivial, so the check means something
        torch.testing.assert_close(
            _teacher_forcing_forward(sparse, kernel, monkeypatch), baseline, atol=1e-5, rtol=1e-4
        )
