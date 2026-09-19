"""Tests for :class:`Wan21TextEncoder` checkpoint loading.

The real checkpoint is umt5-xxl: ~5.7B parameters, 10.6 GiB in bf16, and ~21 GiB
if the module is built in fp32 first. These tests run the same code path on a
tiny stand-in model, so they can assert the two properties the loader exists for:
the weights are not copied (the module's parameters *are* the checkpoint's own
tensors, mapped from the file rather than read), and a module built that way is
indistinguishable from one built the classic way (random init, then
``load_state_dict`` copy).
"""

import pytest
import torch

from minwm.modeling.wan21 import text_encoder as text_encoder_module
from minwm.modeling.wan21.t5 import umt5_xxl as real_umt5_xxl
from minwm.modeling.wan21.text_encoder import Wan21TextEncoder

_TINY = dict(
    vocab_size=32,
    dim=16,
    dim_attn=16,
    dim_ffn=32,
    num_heads=2,
    encoder_layers=2,
    decoder_layers=2,
    num_buckets=4,
    shared_pos=False,
    dropout=0.0,
)


def _tiny_umt5_xxl(**kwargs):
    """Stand-in for umt5_xxl with tiny dims, honouring dtype/device like the real one."""
    cfg = {k: v for k, v in kwargs.items() if k in _TINY or k in ("dtype", "device")}
    return real_umt5_xxl(encoder_only=True, return_tokenizer=False, **_TINY, **cfg)


class _StubTokenizer:
    """Deterministic stand-in for HuggingfaceTokenizer: ids [1..4], nothing padded."""

    def __init__(self, name, seq_len=None, clean=None):
        self.seq_len = seq_len

    def __call__(self, prompts, **kwargs):
        ids = torch.arange(1, 5).unsqueeze(0).repeat(len(prompts), 1)
        return ids, torch.ones_like(ids, dtype=torch.bool)


@pytest.fixture
def checkpoint(tmp_path):
    """An on-disk fp32 checkpoint file and the model that produced it."""
    model = _tiny_umt5_xxl(dtype=torch.float32, device="cpu")
    path = tmp_path / "tiny_umt5.pth"
    torch.save(model.state_dict(), path)
    return str(path), model


@pytest.fixture
def build(monkeypatch):
    """Wan21TextEncoder.__init__ wired to the tiny model and the stub tokenizer."""

    def _build(checkpoint_path, **kwargs):
        monkeypatch.setattr(text_encoder_module, "umt5_xxl", _tiny_umt5_xxl)
        monkeypatch.setattr(text_encoder_module, "HuggingfaceTokenizer", _StubTokenizer)
        return Wan21TextEncoder(checkpoint_path, "unused", **kwargs)

    return _build


@pytest.fixture
def loaded(monkeypatch, checkpoint, build):
    """A loaded encoder plus the exact state dict torch.load handed to the constructor."""
    seen = {}
    real_load = torch.load

    def recording_load(*args, **kwargs):
        seen["state_dict"] = real_load(*args, **kwargs)
        seen["kwargs"] = kwargs
        return seen["state_dict"]

    monkeypatch.setattr(torch, "load", recording_load)
    path, _ = checkpoint
    return build(path, text_len=8, dtype="float32"), seen


class TestCheckpointLoading:
    def test_loads_mapped_checkpoint_without_arbitrary_unpickling(self, loaded):
        # mmap=True stops torch.load from reading the file into private memory;
        # weights_only=True keeps it to tensors instead of arbitrary pickles.
        _, seen = loaded
        assert seen["kwargs"] == {
            "map_location": "cpu",
            "mmap": True,
            "weights_only": True,
        }

    def test_parameters_are_the_loaded_tensors(self, loaded):
        # assign=True moves the loaded tensors into the module instead of copying
        # them into freshly initialized parameters.
        encoder, seen = loaded
        got = dict(encoder.text_encoder.named_parameters())
        assert set(got) == set(seen["state_dict"])
        for name, param in got.items():
            assert param.data_ptr() == seen["state_dict"][name].data_ptr(), name

    def test_no_meta_parameters_remain(self, loaded):
        # The skeleton is built on the meta device (no storage at all): every
        # parameter and buffer must have been replaced by a real tensor.
        encoder, _ = loaded
        assert not [n for n, p in encoder.text_encoder.named_parameters() if p.is_meta]
        assert not [n for n, b in encoder.text_encoder.named_buffers() if b.is_meta]
        assert all(p.device.type == "cpu" for p in encoder.text_encoder.parameters())
        assert all(p.requires_grad is False for p in encoder.text_encoder.parameters())

    def test_dtype_mismatch_casts_to_the_requested_dtype(self, checkpoint, build):
        # The shipped checkpoint is bf16 and a config may ask for fp32 (or the
        # reverse): assign=True would keep the checkpoint's dtype, so the loader
        # casts floating-point tensors to the dtype the caller asked for.
        path, _ = checkpoint
        encoder = build(path, text_len=8, dtype="bfloat16")
        floats = [p for p in encoder.text_encoder.parameters() if p.is_floating_point()]
        assert floats and all(p.dtype is torch.bfloat16 for p in floats)
        assert not [n for n, p in encoder.text_encoder.named_parameters() if p.is_meta]

    def test_matches_the_copying_loader(self, checkpoint, build):
        # Bitwise the same output as the classic random-init + load_state_dict path.
        path, _ = checkpoint
        encoder = build(path, text_len=8, dtype="float32")
        reference = _tiny_umt5_xxl(dtype=torch.float32, device="cpu").eval()
        reference.load_state_dict(torch.load(path, map_location="cpu"))
        ids = torch.arange(1, 5).unsqueeze(0)
        mask = torch.ones_like(ids, dtype=torch.bool)
        with torch.no_grad():
            got = encoder.text_encoder(ids, mask)
            want = reference(ids, mask)
        assert torch.equal(got, want)

    def test_forward_drops_padding_rows(self, loaded):
        encoder, _ = loaded
        context = encoder(["a prompt"])
        assert [tuple(c.shape) for c in context] == [(4, 16)]
