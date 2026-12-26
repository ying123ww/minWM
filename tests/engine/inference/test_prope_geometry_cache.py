"""Integrated Wan rollout checks for block-scoped reusable PRoPE geometry."""

import copy
import weakref

import pytest
import torch

import minwm.modeling.common.prope as prope_module
import minwm.modeling.wan21.causal as causal_module
from minwm.engine.inference.loop import ARGenerationLoop
from minwm.engine.inference.samplers import EulerSolver
from minwm.modeling.wan21.adapter import Wan21Adapter
from minwm.modeling.wan21.causal import CausalWan21Model
from minwm.sampling.schedulers import FlowMatchingScheduler


class _TextEncoder(torch.nn.Module):
    def forward(self, prompts):
        return [torch.arange(32, dtype=torch.float32).reshape(2, 16) / 32 for _ in prompts]


class _CheckingVAE:
    def __init__(self, geometry_refs):
        self.geometry_refs = geometry_refs
        self.decoded = False

    def decode(self, latents):
        assert all(ref() is None for ref in self.geometry_refs)
        self.decoded = True
        return [latent[:3] for latent in latents]


def _model(block_frames=1):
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
        use_prope=True,
        num_frame_per_block=block_frames,
    ).eval()
    torch.nn.init.normal_(model.head.head.weight, std=0.1)
    for block in model.blocks:
        torch.nn.init.normal_(block.self_attn.prope_o.weight, std=0.1)
    return model


def _pipeline(model, guidance, block_frames, geometry_refs):
    return ARGenerationLoop(
        generator=model,
        vae=_CheckingVAE(geometry_refs),
        adapter=Wan21Adapter(
            causal=True,
            text_len=model.text_len,
            text_dim=model.text_dim,
            dtype="float32",
            text_encoder=_TextEncoder(),
        ),
        sampler=EulerSolver(
            FlowMatchingScheduler(num_inference_steps=2, shift=1.0, extra_one_step=True)
        ),
        guidance_scale=guidance,
        num_frame_per_block=block_frames,
    )


def _batch(prefix_frames, block_frames, with_camera=True, camera_scale=0.2):
    frames = prefix_frames + 3 * block_frames
    batch = {"noise": torch.randn(2, frames, 4, 2, 4), "prompts": ["room", "garden"]}
    if prefix_frames:
        batch["initial_latent"] = torch.randn(2, prefix_frames, 4, 2, 4)
    if with_camera:
        viewmats = torch.eye(4).repeat(2, frames, 1, 1)
        viewmats[..., 0, 3] = torch.arange(frames) * camera_scale
        viewmats[1, :, 1, 3] = torch.arange(frames) * camera_scale * 0.5
        Ks = torch.diag(torch.tensor([0.7, 0.8, 1.0])).repeat(2, frames, 1, 1)
        Ks[..., 0, 0] += torch.arange(frames) * camera_scale * 0.1
        batch.update(viewmats=viewmats, Ks=Ks)
    return batch


def _track_preparation(monkeypatch):
    original = prope_module.prepare_prope_geometry
    calls = {"model": 0, "layer": 0}
    refs = []

    def track(kind, **kwargs):
        calls[kind] += 1
        geometry = original(**kwargs)
        refs.extend(
            weakref.ref(value)
            for value in (
                geometry,
                geometry.projection,
                geometry.projection_t,
                geometry.inverse_projection,
            )
        )
        return geometry

    monkeypatch.setattr(
        causal_module, "prepare_prope_geometry", lambda **kwargs: track("model", **kwargs)
    )
    monkeypatch.setattr(
        prope_module, "prepare_prope_geometry", lambda **kwargs: track("layer", **kwargs)
    )
    return calls, refs


def _recompute_per_layer(model):
    def clear_prepared(module, args, kwargs):
        kwargs["prope_geometry"] = None
        return args, kwargs

    return [
        block.self_attn.register_forward_pre_hook(clear_prepared, with_kwargs=True)
        for block in model.blocks
    ]


@pytest.mark.parametrize("guidance", [1.0, 2.0])
@pytest.mark.parametrize("prefix_frames", [0, 1])
@pytest.mark.parametrize("block_frames", [1, 2])
def test_wan_reuses_geometry_across_layers_steps_cfg_and_refresh(
    monkeypatch, guidance, prefix_frames, block_frames
):
    """Full rollout equals per-layer geometry while preparing once per temporal block."""
    torch.manual_seed(71)
    model = _model(block_frames)
    reference = copy.deepcopy(model)
    hooks = _recompute_per_layer(reference)
    calls, refs = _track_preparation(monkeypatch)
    pipeline = _pipeline(model, guidance, block_frames, refs)
    ref_pipeline = _pipeline(reference, guidance, block_frames, refs)
    batch = _batch(prefix_frames, block_frames)

    actual = pipeline.generate(batch)

    blocks = 3 + bool(prefix_frames)
    assert calls == {"model": blocks, "layer": 0}
    assert len(refs) == 4 * blocks
    assert pipeline.vae.decoded
    expected = ref_pipeline.generate(batch)
    for hook in hooks:
        hook.remove()

    forwards = (3 * 2 + 2 + bool(prefix_frames)) * (2 if guidance > 1 else 1)
    assert calls["layer"] == forwards * len(model.blocks)
    torch.testing.assert_close(actual["latents"], expected["latents"], rtol=0, atol=0)
    assert actual["latents"].abs().max() > 0
    assert ref_pipeline.vae.decoded


def test_wan_without_camera_never_prepares_geometry(monkeypatch):
    torch.manual_seed(72)
    model = _model()
    calls, refs = _track_preparation(monkeypatch)
    pipeline = _pipeline(model, 2.0, 1, refs)

    output = pipeline.generate(_batch(1, 1, with_camera=False))

    assert calls == {"model": 0, "layer": 0}
    assert refs == []
    assert torch.isfinite(output["latents"]).all()
    assert pipeline.vae.decoded


def test_wan_new_generate_rebuilds_geometry_for_changed_cameras(monkeypatch):
    """Reusing a pipeline must not reuse transforms from a previous camera trajectory."""
    torch.manual_seed(73)
    model = _model()
    reference = copy.deepcopy(model)
    hooks = _recompute_per_layer(reference)
    calls, refs = _track_preparation(monkeypatch)
    pipeline = _pipeline(model, 2.0, 1, refs)
    ref_pipeline = _pipeline(reference, 2.0, 1, refs)
    first_batch = _batch(1, 1)
    second_batch = _batch(1, 1, camera_scale=0.8)
    second_batch["noise"] = first_batch["noise"]
    second_batch["initial_latent"] = first_batch["initial_latent"]

    first = pipeline.generate(first_batch)
    assert calls == {"model": 4, "layer": 0}
    second = pipeline.generate(second_batch)
    assert calls == {"model": 8, "layer": 0}
    expected = ref_pipeline.generate(second_batch)
    for hook in hooks:
        hook.remove()

    torch.testing.assert_close(second["latents"], expected["latents"], rtol=0, atol=0)
    assert not torch.allclose(first["latents"], second["latents"])


@pytest.mark.parametrize("guidance", [1.0, 2.0])
@pytest.mark.parametrize("prefix_frames,block_frames", [(0, 1), (1, 2)])
def test_wan_loop_reuses_and_releases_rotary_tables(
    monkeypatch, guidance, prefix_frames, block_frames
):
    """Reusing a pipeline releases old tables and follows the next request's grid."""
    torch.manual_seed(74)
    model = _model(block_frames)
    reference = copy.deepcopy(model)
    refs = []
    preparations = []
    original_prepare = causal_module.prepare_causal_rope_freqs

    def track_prepare(*args, **kwargs):
        prepared = original_prepare(*args, **kwargs)
        preparations.append(args[3])
        refs.extend(weakref.ref(value) for value in prepared)
        return prepared

    def uncached_full_forward(module, args, kwargs):
        kwargs["rotary_cache"] = None
        kwargs["cache_only"] = False
        return args, kwargs

    monkeypatch.setattr(causal_module, "prepare_causal_rope_freqs", track_prepare)
    hook = reference.register_forward_pre_hook(uncached_full_forward, with_kwargs=True)
    pipeline = _pipeline(model, guidance, block_frames, refs)
    ref_pipeline = _pipeline(reference, guidance, block_frames, refs)
    batch = _batch(prefix_frames, block_frames)
    expected_offsets = ([0] if prefix_frames else []) + [
        prefix_frames + index * block_frames for index in range(3)
    ]

    for request in range(2):
        if request:
            # Same token count, different spatial layout: a new request must rebuild RoPE.
            batch["noise"] = batch["noise"].transpose(-1, -2).contiguous()
            if prefix_frames:
                batch["initial_latent"] = batch["initial_latent"].transpose(-1, -2).contiguous()
        actual = pipeline.generate(batch)
        assert preparations == expected_offsets * (request + 1)
        assert all(ref() is None for ref in refs)
        expected = ref_pipeline.generate(batch)
        torch.testing.assert_close(actual["latents"], expected["latents"], rtol=0, atol=0)
        assert pipeline.vae.decoded and ref_pipeline.vae.decoded
    hook.remove()
