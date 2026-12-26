"""CPU checks for skipping unused text projection in cached Wan T2V inference."""

import copy

import pytest
import torch

from minwm.modeling.wan21.adapter import Wan21Adapter
from minwm.modeling.wan21.causal import CausalWan21Model


def _model(model_type="t2v"):
    model = CausalWan21Model(
        model_type=model_type,
        dim=32,
        ffn_dim=64,
        freq_dim=32,
        text_len=4,
        text_dim=16,
        num_heads=2,
        num_layers=2,
        in_dim=8 if model_type == "i2v" else 4,
        out_dim=4,
    ).eval()
    torch.nn.init.normal_(model.head.head.weight, std=0.1)
    return model


def _cache(model, batch_size=2):
    return Wan21Adapter(causal=True, dtype="float32").rollout_init_cache(
        model,
        batch_size=batch_size,
        num_frames=3,
        frame_seqlen=2,
        seq_len=6,
        dtype=torch.float32,
        device=torch.device("cpu"),
        cond={},
    )


def _forward(model, cache, noisy, context, frame=0, **kwargs):
    return model(
        x=list(noisy.unbind()),
        t=torch.full((noisy.shape[0], 1), 400.0),
        context=context,
        seq_len=6,
        current_start=frame * 2,
        **cache,
        **kwargs,
    )


def _reset_text_cache(cache):
    for layer in cache["crossattn_cache"]:
        layer["is_init"] = False


def test_warm_text_cache_matches_reprojection_across_frames():
    """Repeated denoising and clean refresh use the first projected text K/V."""
    torch.manual_seed(31)
    model = _model()
    reference = copy.deepcopy(model)
    cache, ref_cache = _cache(model), _cache(reference)
    context = [torch.randn(2, 16), torch.randn(3, 16)]
    calls = []
    hook = model.text_embedding.register_forward_hook(lambda *args: calls.append(1))
    with torch.no_grad():
        for frame in (0, 0, 0, 1, 1, 2):
            noisy = torch.randn(2, 4, 1, 2, 4)
            _reset_text_cache(ref_cache)
            expected = _forward(reference, ref_cache, noisy, context, frame)
            actual = _forward(model, cache, noisy, context, frame)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert actual.abs().max() > 0
        # Initialized T2V attention consumes only cached K/V, including when the
        # original context is unavailable; padding and stacking must be skipped.
        cached = _forward(model, cache, noisy, None, frame)
        torch.testing.assert_close(cached, actual, rtol=0, atol=0)
    hook.remove()
    assert len(calls) == 1


def test_text_cache_is_per_cfg_branch_and_new_prompt():
    """Interleaved CFG streams and subsequent prompts must not share projected text."""
    torch.manual_seed(32)
    model = _model()
    reference = copy.deepcopy(model)
    caches = [_cache(model) for _ in range(3)]
    ref_caches = [_cache(reference) for _ in range(3)]
    contexts = [[torch.randn(2, 16), torch.randn(3, 16)] for _ in range(3)]
    noisy = torch.randn(2, 4, 1, 2, 4)
    calls, outputs = [], {}
    hook = model.text_embedding.register_forward_hook(lambda *args: calls.append(1))
    with torch.no_grad():
        for branch in (0, 1, 0, 1, 2, 2):
            _reset_text_cache(ref_caches[branch])
            expected = _forward(reference, ref_caches[branch], noisy, contexts[branch])
            actual = _forward(model, caches[branch], noisy, contexts[branch])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            outputs[branch] = actual
    hook.remove()
    assert len(calls) == 3
    assert not torch.allclose(outputs[0], outputs[1])
    assert not torch.allclose(outputs[0], outputs[2])
    for left, right in zip(caches, caches[1:]):
        for a, b in zip(left["crossattn_cache"], right["crossattn_cache"]):
            assert a["k"].data_ptr() != b["k"].data_ptr()


@pytest.mark.parametrize("missing_layer", [False, True])
def test_partial_text_cache_reprojects_context(missing_layer):
    """A layer lacking cached K/V must receive fully projected text context."""
    torch.manual_seed(33)
    model = _model()
    cache = _cache(model)
    context = [torch.randn(2, 16), torch.randn(3, 16)]
    noisy = torch.randn(2, 4, 1, 2, 4)
    calls = []
    hook = model.text_embedding.register_forward_hook(lambda *args: calls.append(1))
    with torch.no_grad():
        expected = _forward(model, cache, noisy, context)
        if missing_layer:
            cache["crossattn_cache"][1] = None
        else:
            cache["crossattn_cache"][1]["is_init"] = False
        actual = _forward(model, cache, noisy, context)
    hook.remove()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(calls) == 2


@pytest.mark.parametrize("warm_cache", [False, True])
def test_grad_enabled_text_preparation_is_preserved(warm_cache):
    """Inference optimization must preserve text projection and gradients in rollout training."""
    torch.manual_seed(34)
    model = _model()
    cache = _cache(model)
    context = [torch.randn(2, 16), torch.randn(3, 16)]
    noisy = torch.randn(2, 4, 1, 2, 4)
    if warm_cache:
        with torch.no_grad():
            _forward(model, cache, noisy, context)
    calls = []
    hook = model.text_embedding.register_forward_hook(lambda *args: calls.append(1))
    noisy.requires_grad_()
    actual = _forward(model, cache, noisy, context)
    actual.square().sum().backward()
    hook.remove()
    assert len(calls) == 1
    assert noisy.grad is not None and noisy.grad.abs().max() > 0
    if warm_cache:
        assert all(p.grad is None for p in model.text_embedding.parameters())
    else:
        assert all(p.grad is not None for p in model.text_embedding.parameters())
        assert model.text_embedding[0].weight.grad.abs().max() > 0


def test_i2v_still_projects_text_and_image_context():
    """Image-context preparation must remain active even with initialized cache flags."""
    torch.manual_seed(35)
    model = _model("i2v")
    cache = _cache(model)
    for layer in cache["crossattn_cache"]:
        layer["is_init"] = True
    context = [torch.randn(2, 16), torch.randn(3, 16)]
    noisy = torch.randn(2, 4, 1, 2, 4)
    clip_fea = torch.randn(2, 257, 1280)
    calls, contexts = [], []

    class _ContextReady(Exception):
        pass

    def capture_context(module, args, kwargs):
        contexts.append(kwargs["context"])
        # I2V cross-attention does not implement the causal cache keyword. Stop
        # at the block boundary to inspect the unchanged preparation contract.
        raise _ContextReady

    text_hook = model.text_embedding.register_forward_hook(lambda *args: calls.append(1))
    block_hook = model.blocks[0].register_forward_pre_hook(capture_context, with_kwargs=True)
    with torch.no_grad():
        for _ in range(2):
            with pytest.raises(_ContextReady):
                _forward(
                    model,
                    cache,
                    noisy,
                    context,
                    clip_fea=clip_fea,
                    y=[torch.zeros_like(sample) for sample in noisy],
                )
    text_hook.remove()
    block_hook.remove()
    assert len(calls) == 2
    assert contexts[0].shape == (2, 257 + model.text_len, model.dim)
    torch.testing.assert_close(contexts[0], contexts[1], rtol=0, atol=0)
