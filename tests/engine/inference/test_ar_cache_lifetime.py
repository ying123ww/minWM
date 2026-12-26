"""Check clean-context propagation and release of temporary rollout caches."""

import weakref

import pytest
import torch

from minwm.engine.inference.loop import ARGenerationLoop
from minwm.engine.inference.samplers import EulerSolver
from minwm.sampling.schedulers import FlowMatchingScheduler


class _Generator(torch.nn.Module):
    patch_size = (1, 1, 1)


class _StatefulAdapter:
    wants_inference_autocast = False

    def __init__(self):
        self.cache_refs = []
        self.refresh_starts = []
        self.decoded = False

    def conditioning(self, batch, batch_size, device):
        return {"offset": 1.0}

    def null_conditioning(self, batch, batch_size, device):
        return {"offset": 0.0}

    def rollout_init_cache(self, model, **kwargs):
        history = torch.zeros(())
        self.cache_refs.append(weakref.ref(history))
        return {"history": history}

    def rollout_forward(self, model, *, noisy_block, cache, cond, **kwargs):
        return torch.ones_like(noisy_block) * (cache["history"] + cond["offset"])

    def rollout_refresh_cache(self, model, *, clean_block, cache, cond, meta, **kwargs):
        self.refresh_starts.append(meta["f_start"])
        cache["history"].copy_(clean_block.mean() + cond["offset"])

    def decode_latents(self, vae, latents):
        # Checking inside decode catches references kept until generate returns.
        assert all(ref() is None for ref in self.cache_refs)
        self.decoded = True
        return latents.clone()


@pytest.mark.parametrize("guidance_scale", [1.0, 2.0])
@pytest.mark.parametrize("prefix_frames", [0, 1])
@pytest.mark.parametrize("num_blocks", [1, 3])
def test_clean_context_reaches_later_blocks_and_caches_die_before_decode(
    guidance_scale, prefix_frames, num_blocks
):
    adapter = _StatefulAdapter()
    pipe = ARGenerationLoop(
        generator=_Generator(),
        vae=object(),
        adapter=adapter,
        sampler=EulerSolver(
            FlowMatchingScheduler(num_inference_steps=1, shift=1.0, extra_one_step=True)
        ),
        guidance_scale=guidance_scale,
    )
    noise = (
        torch.arange(prefix_frames + num_blocks, dtype=torch.float32).reshape(1, -1, 1, 1, 1) + 10.0
    )
    batch = {"noise": noise}
    expected = noise.clone()
    context = None
    if prefix_frames:
        batch["initial_latent"] = torch.full_like(noise[:, :1], 3.0)
        expected[:, :1] = 3.0
        context = 3.0
    for frame in range(prefix_frames, prefix_frames + num_blocks):
        # One Euler step at sigma=1: clean = noise - guided flow. A refresh
        # stores clean context with a distinct offset in each CFG branch.
        flow = guidance_scale if context is None else context + 2 * guidance_scale
        expected[:, frame] -= flow
        context = expected[:, frame].item()

    result = pipe.generate(batch)

    torch.testing.assert_close(result["latents"], expected, rtol=0, atol=0)
    branches = 2 if guidance_scale > 1 else 1
    refresh_frames = ([0] if prefix_frames else []) + list(
        range(prefix_frames, prefix_frames + num_blocks - 1)
    )
    assert adapter.refresh_starts == [frame for frame in refresh_frames for _ in range(branches)]
    assert len(adapter.cache_refs) == branches
    assert adapter.decoded
