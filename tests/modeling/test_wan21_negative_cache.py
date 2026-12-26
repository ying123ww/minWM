"""CPU checks for frozen negative-prompt reuse and lazy text K/V allocation."""

import copy
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from minwm.modeling.wan21.adapter import Wan21Adapter
from minwm.modeling.wan21.causal import CausalWan21Model
from minwm.modeling.wan21.text_encoder import Wan21TextEncoder


class _TinyText(nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.embedding = nn.Embedding(32, 8, dtype=dtype)
        self.dropout = nn.Dropout(0.5)
        self.calls = 0

    def forward(self, ids, mask):
        self.calls += 1
        return self.dropout(self.embedding(ids)) * mask[..., None]


class _Tokenizer:
    def __init__(self, name, seq_len, clean):
        self.seq_len = seq_len

    def __call__(self, prompts, **kwargs):
        ids = torch.zeros(len(prompts), self.seq_len, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for index, prompt in enumerate(prompts):
            tokens = [ord(c) % 31 + 1 for c in prompt[: self.seq_len]]
            ids[index, : len(tokens)] = torch.tensor(tokens)
            mask[index, : len(tokens)] = 1
        return ids, mask


@pytest.fixture
def make_encoder(monkeypatch, tmp_path):
    """Exercise the real wrapper without downloading UMT5 or optional tokenizers."""
    monkeypatch.setitem(
        sys.modules,
        "minwm.modeling.wan21.t5",
        SimpleNamespace(umt5_xxl=lambda **kwargs: _TinyText(kwargs["dtype"])),
    )
    monkeypatch.setitem(
        sys.modules,
        "minwm.modeling.wan21.tokenizers",
        SimpleNamespace(HuggingfaceTokenizer=_Tokenizer),
    )
    path = tmp_path / "encoder.pt"
    torch.save(_TinyText().state_dict(), path)

    def make(cls=Wan21TextEncoder):
        return cls(str(path), "unused", text_len=6, dtype="float32")

    return make


def _adapter(encoder):
    return Wan21Adapter(
        text_encoder=encoder, text_len=6, text_dim=8, negative_prompt="bad", dtype="float32"
    )


def _negative(adapter, batch_size=2):
    return adapter.null_conditioning({}, batch_size, torch.device("cpu"))["context"]


def test_fixed_negative_matches_encoding_and_isolates_returned_aliases(make_encoder):
    """One frozen encoding serves repeated calls, but no caller can mutate its storage."""
    encoder = make_encoder()
    assert not any(module.training for module in encoder.modules())
    assert not any(parameter.requires_grad for parameter in encoder.parameters())
    adapter = _adapter(encoder)
    reference = encoder(["bad", "bad"])
    encoder.text_encoder.calls = 0
    first = _negative(adapter)
    first[0].zero_()
    first.pop()
    second = _negative(adapter)
    for value, expected in zip(second, reference):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    second[1].add_(100)
    third = _negative(adapter)
    assert len(third) == 2
    for value, expected in zip(third, reference):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    assert encoder.text_encoder.calls == 1
    # Conditional prompts are never cached and do not evict this negative entry.
    adapter.encode_text(["cat", "dog"], 2, torch.device("cpu"))
    _negative(adapter)
    assert encoder.text_encoder.calls == 2


@pytest.mark.parametrize(
    "change",
    ["setter", "prompt", "batch", "output_dtype", "weight_dtype", "device", "tokenizer"],
)
def test_negative_cache_key_changes_reencode(make_encoder, change):
    """Prompt, batch, output dtype and encoder configuration cannot reuse stale text."""
    encoder = make_encoder()
    adapter = _adapter(encoder)
    _negative(adapter)
    batch_size = 2
    if change == "setter":
        adapter.set_negative_prompt("bad")
    elif change == "prompt":
        adapter.negative_prompt = "good"
    elif change == "batch":
        batch_size = 1
    elif change == "output_dtype":
        adapter.dtype = torch.bfloat16
    elif change == "weight_dtype":
        encoder.to(dtype=torch.float64)
    elif change == "device":
        encoder.to(torch.device("cpu"))
    else:
        encoder.tokenizer = _Tokenizer("replacement", 4, "whitespace")
    actual = _negative(adapter, batch_size)
    assert encoder.text_encoder.calls == 2
    expected = encoder([adapter.negative_prompt] * batch_size)
    for value, ref in zip(actual, expected):
        torch.testing.assert_close(value, ref.to(adapter.dtype), rtol=0, atol=0)
    _negative(adapter, batch_size)
    assert encoder.text_encoder.calls == 3


@pytest.mark.parametrize("change", ["train", "inner_train", "requires_grad", "inner_grad"])
def test_dynamic_or_trainable_encoder_bypasses_cache(make_encoder, change):
    """Both wrapper and inner module mode/trainability disable frozen reuse."""
    encoder = make_encoder()
    adapter = _adapter(encoder)
    _negative(adapter)
    target = encoder.text_encoder if change.startswith("inner") else encoder
    if "grad" in change:
        target.requires_grad_(True)
    else:
        target.train()
    _negative(adapter)
    _negative(adapter)
    assert encoder.text_encoder.calls == 3
    target.eval().requires_grad_(False)
    _negative(adapter)
    _negative(adapter)
    assert encoder.text_encoder.calls == 4


@pytest.mark.parametrize("change", ["mode_cycle", "grad_cycle", "load", "parent_load"])
def test_encoder_lifecycle_invalidates_frozen_entry(make_encoder, change):
    """Lifecycle transitions invalidate even if eval/frozen is restored before reuse."""
    encoder = make_encoder()
    adapter = _adapter(encoder)
    original = _negative(adapter)
    if change == "mode_cycle":
        encoder.train().eval()
    elif change == "grad_cycle":
        encoder.requires_grad_(True).requires_grad_(False)
    else:
        parent = nn.Sequential(encoder) if change == "parent_load" else encoder
        state = {key: value + 1 for key, value in parent.state_dict().items()}
        parent.load_state_dict(state)
    actual = _negative(adapter)
    assert encoder.text_encoder.calls == 2
    for value, before in zip(actual, original):
        torch.testing.assert_close(value, before + (1 if "load" in change else 0))
    _negative(adapter)
    assert encoder.text_encoder.calls == 2


def test_encoder_replacement_and_zero_fallback(make_encoder):
    """Replacing an encoder on the same device must move it and discard the old entry."""
    first, second = make_encoder(), make_encoder()
    adapter = _adapter(first)
    _negative(adapter)
    with torch.no_grad():
        second.text_encoder.embedding.weight.add_(1)
    adapter.text_encoder = second
    revision = second._cache_revision
    actual = _negative(adapter)
    assert second._cache_revision > revision
    assert first.text_encoder.calls == second.text_encoder.calls == 1
    torch.testing.assert_close(actual[0], first(["bad"])[0] + 1)
    adapter.negative_prompt = None
    zeros = _negative(adapter)
    assert all(value.shape == (6, 8) and value.count_nonzero() == 0 for value in zeros)
    adapter.negative_prompt = "bad"
    _negative(adapter)
    assert second.text_encoder.calls == 2


def test_inference_filled_cache_can_feed_trainable_projection(make_encoder):
    """Cached inference tensors are cloned into ordinary tensors for later training."""
    encoder = make_encoder()
    adapter = _adapter(encoder)
    with torch.inference_mode():
        _negative(adapter)
    context = _negative(adapter)
    assert not any(value.is_inference() for value in context)
    projection = nn.Linear(8, 4)
    projection(torch.stack(context)).square().sum().backward()
    assert projection.weight.grad.abs().max() > 0
    assert encoder.text_encoder.calls == 1


def test_autocast_changes_reencode_at_the_requested_precision(make_encoder):
    """Outer autocast changes T5 linear arithmetic even when output is cast back to fp32."""

    class LinearText(_TinyText):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(8, 8)

        def forward(self, ids, mask):
            return self.projection(super().forward(ids, mask))

    encoder = make_encoder()
    encoder.text_encoder = LinearText().eval().requires_grad_(False)
    adapter = _adapter(encoder)
    full_precision = _negative(adapter)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        low_precision = _negative(adapter)
        _negative(adapter)
        assert encoder.text_encoder.calls == 2
        reference = encoder(["bad", "bad"])
    for actual, expected in zip(low_precision, reference):
        torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)
    assert not torch.equal(low_precision[0], full_precision[0])
    restored = _negative(adapter)
    torch.testing.assert_close(restored[0], full_precision[0], rtol=0, atol=0)
    assert encoder.text_encoder.calls == 4


def test_custom_encoder_remains_dynamic_and_differentiable():
    """An arbitrary encoder is never assumed frozen, even when its mode is eval."""

    class CustomEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))
            self.calls = 0

        def forward(self, prompts):
            self.calls += 1
            return [self.weight * torch.ones(len(prompt), 8) for prompt in prompts]

    encoder = CustomEncoder().eval()
    adapter = _adapter(encoder)
    for _ in range(2):
        sum(value.sum() for value in _negative(adapter)).backward()
    assert encoder.calls == 2
    torch.testing.assert_close(encoder.weight.grad, torch.tensor(96.0))
    encoder.requires_grad_(False)
    _negative(adapter)
    _negative(adapter)
    assert encoder.calls == 4


def test_builtin_subclasses_are_not_assumed_constant(make_encoder):
    """A subclass can override prompt behavior, so exact built-in type is required."""

    class DynamicEncoder(Wan21TextEncoder):
        def forward(self, prompts):
            return [value + self.text_encoder.calls for value in super().forward(prompts)]

    encoder = make_encoder(DynamicEncoder)
    adapter = _adapter(encoder)
    first, second = _negative(adapter), _negative(adapter)
    assert encoder.text_encoder.calls == 2
    torch.testing.assert_close(second[0], first[0] + 1)


@pytest.mark.parametrize("with_grad", [False, True])
def test_lazy_text_cache_matches_preallocated_cache(monkeypatch, with_grad):
    """No text buffers are zeroed; first use populates equivalent K/V and model gradients."""
    torch.manual_seed(42)
    model = CausalWan21Model(
        dim=32,
        ffn_dim=64,
        freq_dim=32,
        text_len=4,
        text_dim=16,
        num_heads=2,
        num_layers=2,
        in_dim=4,
        out_dim=4,
    ).eval()
    nn.init.normal_(model.head.head.weight, std=0.1)
    reference = copy.deepcopy(model)
    adapter = Wan21Adapter(causal=True, dtype="float32")
    calls = []
    original_zeros = torch.zeros

    def counted_zeros(*shape, **kwargs):
        calls.append(shape)
        return original_zeros(*shape, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "zeros", counted_zeros)
        cache = adapter.rollout_init_cache(
            model,
            batch_size=2,
            num_frames=2,
            frame_seqlen=2,
            seq_len=4,
            dtype=torch.float32,
            device=torch.device("cpu"),
            cond={},
        )
    assert len(calls) == 2 * len(model.blocks)
    assert all(entry == {"is_init": False} for entry in cache["crossattn_cache"])
    reference_cache = copy.deepcopy(cache)
    for entry in reference_cache["crossattn_cache"]:
        entry.update(k=torch.zeros(2, 512, 2, 16), v=torch.zeros(2, 512, 2, 16))
    context = [torch.randn(2, 16), torch.randn(3, 16)]
    noisy = torch.randn(2, 4, 1, 2, 4).requires_grad_(with_grad)
    ref_noisy = noisy.detach().clone().requires_grad_(with_grad)

    def forward(net, buffers, value):
        return net(
            x=list(value.unbind()),
            t=torch.full((2, 1), 400.0),
            context=context,
            seq_len=4,
            current_start=0,
            **buffers,
        )

    with torch.set_grad_enabled(with_grad):
        actual = forward(model, cache, noisy)
        expected = forward(reference, reference_cache, ref_noisy)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for entry, ref_entry in zip(cache["crossattn_cache"], reference_cache["crossattn_cache"]):
        assert entry["is_init"]
        for key in ("k", "v"):
            torch.testing.assert_close(entry[key], ref_entry[key], rtol=0, atol=0)
    if with_grad:
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(noisy.grad, ref_noisy.grad, rtol=0, atol=0)
        for parameter, ref in zip(model.parameters(), reference.parameters()):
            assert (parameter.grad is None) == (ref.grad is None)
            if parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, ref.grad, rtol=0, atol=0)
