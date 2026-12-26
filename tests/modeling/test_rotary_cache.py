"""CPU parity checks for cached rotary tables and Wan cache-only refreshes."""

import copy
from types import SimpleNamespace

import pytest
import torch

import minwm.modeling.hy15.causal as hy_causal
import minwm.modeling.wan21.causal as wan_causal
from minwm.modeling.wan21.adapter import Wan21Adapter
from minwm.modeling.wan21.layers.rope import (
    causal_rope_apply,
    prepare_causal_rope_freqs,
    rope_params,
)


def _original_wan_rope(x, grid, freqs, start):
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (f, h, w) in enumerate(grid.tolist()):
        seq_len = f * h * w
        values = torch.view_as_complex(x[i, :seq_len].double().reshape(seq_len, n, -1, 2))
        table = torch.cat(
            [
                freqs[0][start : start + f].view(f, 1, 1, -1).expand(f, h, w, -1),
                freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(seq_len, 1, -1)
        rotated = torch.view_as_real(values * table).flatten(2)
        output.append(torch.cat([rotated, x[i, seq_len:]]))
    return torch.stack(output).type_as(x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_prepared_wan_rope_preserves_fp64_math_and_gradients(dtype):
    torch.manual_seed(81)
    grid = torch.tensor([[2, 1, 3], [1, 2, 2]])
    freqs = rope_params(16, 16)
    x = torch.randn(2, 8, 2, 16, dtype=dtype, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    prepared = prepare_causal_rope_freqs(grid, freqs, 16, start_frame=3)
    assert all(table.dtype == torch.complex128 for table in prepared)
    actual = causal_rope_apply(x, grid, freqs, start_frame=3, rotary_freqs=prepared)
    expected = _original_wan_rope(ref_x, grid, freqs, start=3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(causal_rope_apply(x, grid, freqs, 3), expected, rtol=0, atol=0)
    weights = torch.randn_like(actual)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)


def _wan_model():
    model = wan_causal.CausalWan21Model(
        dim=32,
        ffn_dim=64,
        freq_dim=32,
        text_len=4,
        text_dim=16,
        num_heads=2,
        num_layers=2,
        in_dim=4,
        out_dim=4,
        use_prope=True,
    ).eval()
    torch.nn.init.normal_(model.head.head.weight, std=0.1)
    for block in model.blocks:
        torch.nn.init.normal_(block.self_attn.prope_o.weight, std=0.1)
    return model


def _wan_cache(model):
    return Wan21Adapter(causal=True, dtype="float32").rollout_init_cache(
        model,
        batch_size=1,
        num_frames=3,
        frame_seqlen=2,
        seq_len=6,
        dtype=torch.float32,
        device=torch.device("cpu"),
        cond={},
    )


def _wan_inputs(start=0):
    return dict(
        x=[torch.randn(4, 1, 2, 4)],
        t=torch.full((1, 1), 300.0),
        context=[torch.randn(3, 16)],
        seq_len=6,
        current_start=start * 2,
        viewmats=torch.eye(4).reshape(1, 1, 4, 4),
        Ks=torch.eye(3).reshape(1, 1, 3, 3),
    )


def _assert_wan_caches_equal(actual, expected):
    for name in ("kv_cache", "crossattn_cache", "prope_kv_cache"):
        for layer, ref_layer in zip(actual[name], expected[name]):
            assert layer.keys() == ref_layer.keys()
            for key, value in layer.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, ref_layer[key], rtol=0, atol=0)
                else:
                    assert value == ref_layer[key]


def test_wan_rotary_cache_and_cache_only_refresh_match_full_forward(monkeypatch):
    torch.manual_seed(82)
    model = _wan_model()
    reference = copy.deepcopy(model)
    cache, ref_cache = _wan_cache(model), _wan_cache(reference)
    counts = {"prepare": 0, "head": 0, "unpatchify": 0}
    prepare = wan_causal.prepare_causal_rope_freqs
    unpatchify = model.unpatchify

    def record_prepare(*args, **kwargs):
        counts["prepare"] += 1
        return prepare(*args, **kwargs)

    def record_unpatchify(*args, **kwargs):
        counts["unpatchify"] += 1
        return unpatchify(*args, **kwargs)

    def record_head(*args):
        counts["head"] += 1

    monkeypatch.setattr(wan_causal, "prepare_causal_rope_freqs", record_prepare)
    monkeypatch.setattr(model, "unpatchify", record_unpatchify)
    head_hook = model.head.register_forward_hook(record_head)
    with torch.no_grad():
        for start in range(3):
            rotary_cache = {}
            for refresh in (False, False, True):
                kwargs = _wan_inputs(start)
                kwargs["viewmats"][..., 0, 3] = start * 0.2
                actual = model(**kwargs, **cache, rotary_cache=rotary_cache, cache_only=refresh)
                expected = reference(**kwargs, **ref_cache)
                if refresh:
                    assert actual is None
                else:
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    assert actual.abs().max() > 0
                _assert_wan_caches_equal(cache, ref_cache)
            assert counts["prepare"] == start + 1
            rotary_cache.clear()
    head_hook.remove()
    assert counts == {"prepare": 3, "head": 6, "unpatchify": 6}


def test_wan_grad_path_ignores_rotary_cache_and_rejects_cache_only():
    torch.manual_seed(83)
    model = _wan_model()
    cache = _wan_cache(model)
    kwargs = _wan_inputs()
    marker = object()
    rotary_cache = {"wan_rotary": marker}
    with pytest.raises(ValueError, match="no-grad"):
        model(**kwargs, **cache, cache_only=True)
    kwargs["x"][0].requires_grad_()
    actual = model(**kwargs, **cache, rotary_cache=rotary_cache)
    actual.square().sum().backward()
    assert kwargs["x"][0].grad.abs().max() > 0
    assert rotary_cache["wan_rotary"] is marker


def _hy_model():
    model = hy_causal.ARHunyuanVideo_1_5_DiffusionTransformer(
        patch_size=[1, 2, 2],
        in_channels=4,
        concat_condition=False,
        hidden_size=32,
        heads_num=4,
        mm_double_blocks_depth=2,
        mm_single_blocks_depth=0,
        rope_dim_list=[2, 2, 4],
        text_projection="linear",
        text_states_dim=16,
        text_states_dim_2=16,
        attn_mode="torch",
        use_prope=False,
    ).eval()
    torch.nn.init.normal_(model.final_layer.linear.weight, std=0.1)
    for block in model.double_blocks:
        torch.nn.init.normal_(block.img_mod.linear.weight, std=0.1)
    return model


def _hy_text_cache(model):
    with torch.no_grad():
        return model.forward_txt(
            timestep_txt=torch.zeros(1),
            text_states=torch.randn(1, 3, 16),
            encoder_attention_mask=torch.ones(1, 3, dtype=torch.bool),
            cache_txt=True,
        )


def test_hy_rotary_cache_matches_fresh_tables_and_explicit_tables(monkeypatch):
    torch.manual_seed(84)
    model = _hy_model()
    cache = _hy_text_cache(model)
    calls = []
    prepare = model.get_rotary_pos_embed

    def record_prepare(*args, **kwargs):
        calls.append(1)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(model, "get_rotary_pos_embed", record_prepare)
    with torch.no_grad():
        for start in (0, 2):
            rotary_cache = {}
            kwargs = dict(
                hidden_states=torch.randn(1, 4, 2, 4, 4),
                timestep=torch.full((2,), 300.0),
                kv_cache=cache,
                rope_temporal_size=start + 2,
                start_rope_start_idx=start,
            )
            for iteration, refresh in enumerate((False, False, True)):
                before = len(calls)
                actual = model.forward_vision(
                    **kwargs, cache_vision=refresh, rotary_cache=rotary_cache
                )
                assert len(calls) - before == (1 if iteration == 0 else 0)
                expected = model.forward_vision(**kwargs, cache_vision=refresh)
                if refresh:
                    for layer, ref_layer in zip(actual, expected):
                        for key in ("k_vision", "v_vision"):
                            torch.testing.assert_close(layer[key], ref_layer[key], rtol=0, atol=0)
                    cache = actual
                else:
                    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
                    assert actual[0].abs().max() > 0
            cos, sin = prepare((start + 2, 2, 2))
            cos, sin = cos[start * 4 : (start + 2) * 4], sin[start * 4 : (start + 2) * 4]
            rotary_cache["hy_rotary"] = object()
            before = len(calls)
            explicit = model.forward_vision(
                **kwargs, freqs_cos=cos, freqs_sin=sin, rotary_cache=rotary_cache
            )
            expected = model.forward_vision(**kwargs, freqs_cos=cos, freqs_sin=sin)
            assert len(calls) == before
            torch.testing.assert_close(explicit[0], expected[0], rtol=0, atol=0)


def test_hy_grad_path_ignores_rotary_cache():
    torch.manual_seed(85)
    model = _hy_model()
    marker = object()
    rotary_cache = {"hy_rotary": marker}
    hidden = torch.randn(1, 4, 1, 4, 4, requires_grad=True)
    actual, _ = model.forward_vision(
        hidden_states=hidden,
        timestep=torch.zeros(1),
        kv_cache=_hy_text_cache(model),
        rope_temporal_size=1,
        rotary_cache=rotary_cache,
    )
    actual.square().sum().backward()
    assert hidden.grad.abs().max() > 0
    assert rotary_cache["hy_rotary"] is marker


@pytest.mark.parametrize("family", ["wan", "hy"])
def test_rotary_cache_preserves_each_familys_sp_token_layout(monkeypatch, family):
    """Inspect tables at the real block boundary, before distributed collectives."""
    ps = SimpleNamespace(sp_enabled=True, sp=2, sp_rank=1)
    seen = []

    class _AtBlock(Exception):
        pass

    def inspect(module, args, kwargs):
        seen.append(kwargs)
        raise _AtBlock

    rotary_cache = {}
    if family == "wan":
        model = _wan_model()
        cache, kwargs = _wan_cache(model), _wan_inputs()
        monkeypatch.setattr(wan_causal, "get_parallel_state", lambda: ps)
        hook = model.blocks[0].register_forward_pre_hook(inspect, with_kwargs=True)

        def call():
            return model(**kwargs, **cache, rotary_cache=rotary_cache)

    else:
        model = _hy_model()
        monkeypatch.setattr(hy_causal, "get_parallel_state", lambda: ps)
        hook = model.double_blocks[0].register_forward_pre_hook(inspect, with_kwargs=True)

        def call():
            return model.forward_vision(
                hidden_states=torch.randn(1, 4, 2, 4, 4),
                timestep=torch.zeros(2),
                kv_cache=[],
                rope_temporal_size=4,
                start_rope_start_idx=2,
                rotary_cache=rotary_cache,
            )

    with torch.no_grad():
        for _ in range(2):
            with pytest.raises(_AtBlock):
                call()
    hook.remove()
    if family == "wan":
        # Wan applies RoPE after all-to-all restores the full sequence.
        assert seen[0]["rotary_freqs"][0].shape == (2, 1, 8)
        assert seen[0]["rotary_freqs"] is seen[1]["rotary_freqs"]
    else:
        # HY applies RoPE before all-to-all, on the rank-local sequence slice.
        cos, sin = model.get_rotary_pos_embed((4, 2, 2))
        for captured in seen:
            for actual, expected in zip(captured["freqs_cis"], (cos[12:16], sin[12:16])):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert captured["img"].shape[1] == 4
