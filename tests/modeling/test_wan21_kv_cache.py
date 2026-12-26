"""CPU regression tests for cached Wan attention and host-side cache offsets."""

import copy
from types import SimpleNamespace

import pytest
import torch

from minwm.modeling.common.prope import prope_qkv
from minwm.modeling.wan21.adapter import Wan21Adapter
from minwm.modeling.wan21.blocks import CausalWanSelfAttention
from minwm.modeling.wan21.causal import CausalWan21Model
from minwm.modeling.wan21.layers.attention import attention
from minwm.modeling.wan21.layers.rope import causal_rope_apply, rope_params


class _TokenHistory:
    """Reference cache keyed by absolute token position, without rolling buffers."""

    def __init__(self, capacity, sink_tokens, attention_size):
        self.capacity = capacity
        self.sink_tokens = sink_tokens
        self.attention_size = attention_size
        self.tokens = {}

    def update(self, k, v, start):
        for offset in range(k.shape[1]):
            self.tokens[start + offset] = (k[:, offset], v[:, offset])
        while len(self.tokens) > self.capacity:
            oldest = min(index for index in self.tokens if index >= self.sink_tokens)
            del self.tokens[oldest]
        ordered = [self.tokens[index] for index in sorted(self.tokens)]
        self.k = torch.stack([kv[0] for kv in ordered], dim=1)
        self.v = torch.stack([kv[1] for kv in ordered], dim=1)
        self.tokens = {index: (k.detach(), v.detach()) for index, (k, v) in self.tokens.items()}
        return self.k[:, -self.attention_size :], self.v[:, -self.attention_size :]


def _reference_forward(module, x, grid, freqs, start, histories, viewmats, Ks):
    shape = (*x.shape[:2], module.num_heads, module.head_dim)
    q = module.norm_q(module.q(x)).view(shape)
    k = module.norm_k(module.k(x)).view(shape)
    v = module.v(x).view(shape)
    start_frame = start // (grid[0, 1] * grid[0, 2]).item()
    q_r = causal_rope_apply(q, grid, freqs, start_frame=start_frame)
    k_r = causal_rope_apply(k, grid, freqs, start_frame=start_frame)
    k_win, v_win = histories[0].update(k_r, v, start)
    out = module.o(attention(q_r, k_win, v_win).flatten(2))
    if viewmats is not None:
        q_p, k_p, v_p, apply_o = prope_qkv(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            viewmats=viewmats,
            Ks=Ks,
        )
        k_win, v_win = histories[1].update(k_p.transpose(1, 2), v_p.transpose(1, 2), start)
        prope_out = attention(q_p.transpose(1, 2), k_win, v_win)
        prope_out = apply_o(prope_out.transpose(1, 2)).transpose(1, 2)
        out = out + module.prope_o(prope_out.flatten(2))
    return out


def _camera(batch_size, frames, start):
    viewmats = torch.eye(4).repeat(batch_size, frames, 1, 1)
    viewmats[..., 0, 3] = torch.arange(start, start + frames) * 0.2
    viewmats[..., 1, 3] = torch.arange(batch_size)[:, None] * 0.1
    Ks = torch.diag(torch.tensor([0.7, 0.8, 1.0])).repeat(batch_size, frames, 1, 1)
    return viewmats, Ks


def _assert_gradients_equal(actual, expected):
    for (name, p), (ref_name, ref_p) in zip(actual.named_parameters(), expected.named_parameters()):
        assert name == ref_name
        assert (p.grad is None) == (ref_p.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, ref_p.grad, rtol=1e-5, atol=1e-6, msg=name)


@pytest.mark.parametrize("use_prope", [False, True])
@pytest.mark.parametrize("with_grad", [False, True])
@pytest.mark.parametrize(
    "local, batch_size, block_frames, sink_frames, attention_size",
    [
        (-1, 1, 1, 0, 12),
        (-1, 2, 2, 0, 3),
        (4, 1, 2, 0, 8),
        (4, 2, 1, 1, 8),
        (4, 2, 2, 1, 6),
    ],
)
def test_cached_attention_matches_token_history(
    use_prope, with_grad, local, batch_size, block_frames, sink_frames, attention_size
):
    """Denoise overwrites, refreshes, eviction and gradients match explicit token history."""
    torch.manual_seed(42)
    module = CausalWanSelfAttention(
        dim=32, num_heads=2, local_attn_size=local, sink_size=sink_frames, use_prope=use_prope
    )
    module.max_attention_size = attention_size
    if use_prope:
        torch.nn.init.normal_(module.prope_o.weight, std=0.1)
    reference = copy.deepcopy(module)
    adapter = Wan21Adapter(causal=True, dtype="float32")
    frame_seqlen = 2
    block_tokens = block_frames * frame_seqlen
    capacity = (4 * block_frames if local == -1 else local) * frame_seqlen
    caches = adapter._self_kv_cache(
        SimpleNamespace(blocks=[None] * (2 if use_prope else 1)),
        batch_size=batch_size,
        kv_size=capacity,
        num_heads=module.num_heads,
        head_dim=module.head_dim,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    histories = [
        _TokenHistory(capacity, sink_frames * frame_seqlen, attention_size) for _ in caches
    ]
    grid = torch.tensor([[block_frames, 1, frame_seqlen]] * batch_size)
    freqs = rope_params(32, module.head_dim)
    for start_frame in range(0, 4 * block_frames, block_frames):
        start = start_frame * frame_seqlen
        viewmats, Ks = _camera(batch_size, block_frames, start_frame) if use_prope else (None, None)
        # The third pass represents the clean cache refresh after two denoising passes.
        for pass_index in range(3):
            grad_enabled = with_grad and pass_index == 1
            x = torch.randn(batch_size, block_tokens, module.dim, requires_grad=grad_enabled)
            ref_x = x.detach().clone().requires_grad_(grad_enabled)
            with torch.set_grad_enabled(grad_enabled):
                actual = module(
                    x,
                    torch.full((batch_size,), block_tokens),
                    grid,
                    freqs,
                    None,
                    kv_cache=caches[0],
                    current_start=start,
                    viewmats=viewmats,
                    Ks=Ks,
                    prope_kv_cache=caches[1] if use_prope else None,
                )
                expected = _reference_forward(
                    reference, ref_x, grid, freqs, start, histories, viewmats, Ks
                )
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                if grad_enabled:
                    weights = torch.randn_like(actual)
                    (actual * weights).sum().backward()
                    (expected * weights).sum().backward()
                    torch.testing.assert_close(x.grad, ref_x.grad, rtol=1e-5, atol=1e-6)
                    _assert_gradients_equal(module, reference)
                    module.zero_grad(set_to_none=True)
                    reference.zero_grad(set_to_none=True)
            for cache, history in zip(caches, histories):
                assert type(cache["global_end_index"]) is int
                assert type(cache["local_end_index"]) is int
                assert cache["global_end_index"] == start + block_tokens
                assert cache["local_end_index"] == len(history.tokens)
                for key in ("k", "v"):
                    valid = cache[key][:, : len(history.tokens)]
                    torch.testing.assert_close(valid, getattr(history, key), rtol=0, atol=0)
                    assert cache[key].grad_fn is None


def test_cached_attention_extracts_only_cpu_grid_scalar(monkeypatch):
    """Cache offsets must never go through Tensor.item; grid geometry remains on CPU."""
    module = CausalWanSelfAttention(dim=32, num_heads=2, local_attn_size=2, use_prope=True)
    adapter = Wan21Adapter(causal=True, dtype="float32")
    caches = adapter._self_kv_cache(
        SimpleNamespace(blocks=[None, None]),
        batch_size=1,
        kv_size=4,
        num_heads=2,
        head_dim=16,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    original_item = torch.Tensor.item
    scalar_shapes = []

    def checked_item(tensor, *args):
        assert tensor.device.type == "cpu"
        assert tensor.ndim == 0, "Cache metadata was extracted from a tensor"
        scalar_shapes.append(tensor.shape)
        return original_item(tensor, *args)

    monkeypatch.setattr(torch.Tensor, "item", checked_item)
    with torch.no_grad():
        for start in (0, 0, 2, 2, 4, 4):
            viewmats, Ks = _camera(1, 1, start // 2)
            module(
                torch.randn(1, 2, 32),
                torch.tensor([2]),
                torch.tensor([[1, 1, 2]]),
                rope_params(8, 16),
                None,
                kv_cache=caches[0],
                current_start=start,
                viewmats=viewmats,
                Ks=Ks,
                prope_kv_cache=caches[1],
            )
    assert len(scalar_shapes) == 6


@pytest.mark.parametrize("use_prope", [False, True])
@pytest.mark.parametrize("delayed_backward", [False, True])
def test_rollout_checkpoint_preserves_output_cache_and_gradients(use_prope, delayed_backward):
    """Checkpoint recomputation must preserve mutable cache offsets and DMD gradients."""
    torch.manual_seed(7)
    model = CausalWan21Model(
        model_type="t2v",
        dim=32,
        ffn_dim=64,
        freq_dim=32,
        text_len=4,
        text_dim=16,
        num_heads=2,
        num_layers=2,
        in_dim=4,
        out_dim=4,
        local_attn_size=3,
        sink_size=1,
        use_prope=use_prope,
    )
    with torch.no_grad():
        torch.nn.init.normal_(model.head.head.weight, std=0.1)
        if use_prope:
            for block in model.blocks:
                torch.nn.init.normal_(block.self_attn.prope_o.weight, std=0.1)
    checkpointed = copy.deepcopy(model)
    checkpointed.gradient_checkpointing = True
    adapter = Wan21Adapter(causal=True, text_len=4, text_dim=16, dtype="float32")
    cond = {"context": [torch.randn(3, 16)]}
    caches = [
        adapter.rollout_init_cache(
            m,
            batch_size=1,
            num_frames=5,
            frame_seqlen=2,
            seq_len=2,
            dtype=torch.float32,
            device=torch.device("cpu"),
            cond=cond,
            use_local_window=not delayed_backward,
        )
        for m in (model, checkpointed)
    ]
    outputs = [[], []]
    for start_frame in range(5):
        x = torch.randn(1, 1, 4, 2, 4)
        meta = {"seq_len": 2, "current_start": start_frame * 2}
        viewmats, Ks = _camera(1, 1, start_frame) if use_prope else (None, None)
        kwargs = dict(cond=cond, meta=meta, viewmats=viewmats, Ks=Ks)
        if delayed_backward or start_frame == 4:
            if delayed_backward:
                # An earlier denoising step also initializes the text KV cache.
                with torch.no_grad():
                    for m, cache in zip((model, checkpointed), caches):
                        adapter.rollout_forward(
                            m, noisy_block=x, timestep=torch.ones(1, 1), cache=cache, **kwargs
                        )
            actual = adapter.rollout_forward(
                model, noisy_block=x, timestep=torch.ones(1, 1), cache=caches[0], **kwargs
            )
            expected = adapter.rollout_forward(
                checkpointed, noisy_block=x, timestep=torch.ones(1, 1), cache=caches[1], **kwargs
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            outputs[0].append(actual)
            outputs[1].append(expected)
            if delayed_backward:
                # DMD refreshes every block before backward replays earlier blocks.
                for m, cache, out in zip((model, checkpointed), caches, (actual, expected)):
                    adapter.rollout_refresh_cache(m, clean_block=x - out, cache=cache, **kwargs)
        else:
            for m, cache in zip((model, checkpointed), caches):
                adapter.rollout_refresh_cache(m, clean_block=x, cache=cache, **kwargs)
        for key in ("kv_cache", "prope_kv_cache"):
            if caches[0][key] is None:
                continue
            for ordinary, recomputed in zip(caches[0][key], caches[1][key]):
                for index in ("global_end_index", "local_end_index"):
                    assert type(ordinary[index]) is type(recomputed[index]) is int
                    assert ordinary[index] == recomputed[index]
                for tensor in ("k", "v"):
                    torch.testing.assert_close(ordinary[tensor], recomputed[tensor], rtol=0, atol=0)
    for model_outputs in outputs:
        sum(out.square().sum() for out in model_outputs).backward()
    _assert_gradients_equal(model, checkpointed)
