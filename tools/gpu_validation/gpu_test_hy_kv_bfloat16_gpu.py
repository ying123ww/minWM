"""HY cached attention assembles text, history and current K/V without intermediate copies."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

attention_module = importlib.import_module("minwm.modeling.hy15.layers.attention.attention")


def _inputs(with_history, noncontiguous, mask_kind):
    torch.manual_seed(128)
    batch, tokens, heads, dim = 2, 3, 2, 4

    def tensor(*shape):
        if noncontiguous:
            value = torch.randn(*shape[:-1], shape[-1] * 2, dtype=torch.bfloat16, device="cuda")[..., ::2]
        else:
            value = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
        return value.requires_grad_()

    q, k, v = [tensor(batch, tokens, heads, dim) for _ in range(3)]
    cache = {
        "k_txt": tensor(batch, heads, 5, dim),
        "v_txt": tensor(batch, heads, 5, dim),
        "k_vision": tensor(batch, heads, 4, dim) if with_history else None,
        "v_vision": tensor(batch, heads, 4, dim) if with_history else None,
    }
    if mask_kind != "none":
        mask = torch.ones(batch, 5, dtype=torch.bool, device="cuda")
        if mask_kind == "padded":
            mask[0, 2:] = False
            mask[1, 4:] = False
        cache["text_mask"] = mask
    return q, k, v, cache


def _original_attention(q, k, v, cache):
    query, key, value = [tensor.transpose(1, 2) for tensor in (q, k, v)]
    if cache["k_vision"] is not None:
        key = torch.cat([cache["k_vision"], key], dim=2)
        value = torch.cat([cache["v_vision"], value], dim=2)
    key = torch.cat([cache["k_txt"], key], dim=2)
    value = torch.cat([cache["v_txt"], value], dim=2)
    mask = cache.get("text_mask")
    if mask is not None:
        mask = F.pad(mask, (0, key.shape[2] - mask.shape[1]), value=True)[:, None, None, :]
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=0.0)
    return out.transpose(1, 2).flatten(2)


@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.parametrize("noncontiguous", [False, True])
@pytest.mark.parametrize("mask_kind", ["none", "full", "padded"])
@pytest.mark.parametrize("cache_vision", [False, True])
def test_single_assembly_matches_original_outputs_gradients_and_current_cache(
    monkeypatch, with_history, noncontiguous, mask_kind, cache_vision
):
    """One K/V concatenation preserves padding, all input gradients and current-only cache."""
    q, k, v, cache = _inputs(with_history, noncontiguous, mask_kind)
    expected = _original_attention(q, k, v, cache)
    original_cache = dict(cache)
    original_cat = torch.cat
    concatenations = []

    def counted_cat(tensors, dim=0, **kwargs):
        concatenations.append((len(tensors), dim))
        return original_cat(tensors, dim=dim, **kwargs)

    monkeypatch.setattr(attention_module, "get_infer_state", lambda: None)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "cat", counted_cat)
        actual, current = attention_module.sequence_parallel_attention_vision(
            q, k, v, block_idx=0, kv_cache=[cache], cache_vision=cache_vision
        )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert concatenations == [(3 if with_history else 2, 2)] * 2
    for name, tensor in original_cache.items():
        assert cache[name] is tensor

    weight = torch.randn_like(actual)
    actual_loss = (actual * weight).sum()
    expected_loss = (expected * weight).sum()
    if cache_vision:
        assert set(current) == {"k_vision", "v_vision"}
        for name, tensor in (("k_vision", k), ("v_vision", v)):
            expected_current = tensor.transpose(1, 2)
            torch.testing.assert_close(current[name], expected_current, rtol=0, atol=0)
            assert current[name].untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
            current_weight = torch.randn_like(expected_current)
            actual_loss = actual_loss + (current[name] * current_weight).sum()
            expected_loss = expected_loss + (expected_current * current_weight).sum()
    else:
        assert current == {}

    inputs = (q, k, v, cache["k_txt"], cache["v_txt"])
    if with_history:
        inputs += (cache["k_vision"], cache["v_vision"])
    actual_grads = torch.autograd.grad(actual_loss, inputs, retain_graph=True)
    expected_grads = torch.autograd.grad(expected_loss, inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.parametrize("mask_kind", ["full", "padded"])
def test_single_assembly_preserves_sage_mask_dispatch(monkeypatch, with_history, mask_kind):
    q, k, v, cache = _inputs(with_history, noncontiguous=True, mask_kind=mask_kind)
    reference_cache = {**cache, "text_mask": None} if mask_kind == "full" else cache
    expected = _original_attention(q, k, v, reference_cache)
    calls = []
    sage_module = ModuleType("sageattention")

    def sageattn(query, key, value, *, tensor_layout, is_causal):
        assert mask_kind == "full", "Padded text must retain masked SDPA"
        assert tensor_layout == "HND"
        assert not is_causal
        calls.append(key.shape[2])
        return F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)

    sage_module.sageattn = sageattn
    monkeypatch.setitem(sys.modules, "sageattention", sage_module)
    monkeypatch.setattr(
        attention_module,
        "get_infer_state",
        lambda: SimpleNamespace(enable_sageattn=True, sage_blocks_range=range(1)),
    )
    actual, _ = attention_module.sequence_parallel_attention_vision(
        q, k, v, block_idx=0, kv_cache=[cache]
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(calls) == (1 if mask_kind == "full" else 0)
