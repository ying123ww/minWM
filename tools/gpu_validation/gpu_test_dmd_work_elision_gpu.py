"""CUDA DMD cadence, optimizer and RNG parity after dropping unused conditioning work."""

import copy

import pytest
import torch
from torch import nn

from minwm.distributed.rng import RNGStatesTracker
from minwm.engine.training.recipes.ar_dmd import ARDMDRecipe


class _ShapeOnly:
    shape = (2, 3, 1, 2, 2)

    def to(self, *args, **kwargs):
        raise AssertionError("DMD must not transfer clean_latent merely to read its shape")


class _Adapter:
    dtype = torch.float32

    def __init__(self):
        self.cond_calls = 0
        self.null_calls = 0

    def conditioning(self, batch, batch_size, device):
        self.cond_calls += 1
        return {"context": torch.full((batch_size, 1, 1, 1, 1), 0.25, device=device)}

    def null_conditioning(self, batch, batch_size, device):
        self.null_calls += 1
        return {"context": torch.full((batch_size, 1, 1, 1, 1), -0.5, device=device)}

    def denoise(self, model, noisy, timestep, context, **kwargs):
        return model(noisy[..., None]).squeeze(-1) + context


class _Rollout:
    def __init__(self, generator):
        self.generator = generator
        self.noise = []

    def inference_with_trajectory(self, noise, cond, *args):
        self.noise.append(noise.detach().clone())
        video = self.generator(noise[..., None]).squeeze(-1) + cond["context"]
        return video, 700, 200


def _reference_step(recipe, generator, models, optimizers, batch, step):
    """Original unconditional encoding cadence with the unchanged DMD loss/step methods."""
    device = torch.device("cuda")
    shape = batch["clean_latent"].shape
    cond = recipe.adapter.conditioning(batch, shape[0], device)
    uncond = recipe.adapter.null_conditioning(batch, shape[0], device)
    generator_due = step % recipe.dfake_gen_update_ratio == 0
    critic_loss = 0.0
    if generator_due:
        recipe._last_generator_loss = recipe._generator_step(
            generator,
            models["real_score"],
            models["fake_score"],
            optimizers["generator"],
            shape,
            cond,
            uncond,
            None,
            None,
            None,
            None,
            device,
            batch,
        )
        recipe._update_generator_ema(models["generator_ema"], generator, step)
    if recipe.critic_schedule == "every_step" or not generator_due:
        critic_loss = recipe._critic_step(
            models["fake_score"],
            optimizers["critic"],
            shape,
            cond,
            None,
            None,
            None,
            None,
            device,
            batch,
        )
    return {"generator_loss": recipe._last_generator_loss, "critic_loss": critic_loss}


@pytest.mark.parametrize("schedule", ["every_step", "alternating"])
def test_dmd_elision_preserves_updates_metrics_and_noise(monkeypatch, schedule):
    """Seven actual CUDA optimizer steps match eager uncond work for both DMD schedules."""
    torch.manual_seed(63)
    generator = nn.Linear(1, 1).cuda()
    models = {
        "real_score": nn.Linear(1, 1).cuda().requires_grad_(False),
        "fake_score": nn.Linear(1, 1).cuda(),
        "generator_ema": copy.deepcopy(generator).requires_grad_(False),
    }
    ref_generator, ref_models = copy.deepcopy((generator, models))
    recipes, optimizers, trackers = [], [], []
    for gen, auxiliary in ((generator, models), (ref_generator, ref_models)):
        recipe = ARDMDRecipe(
            adapter=_Adapter(),
            critic_schedule=schedule,
            dfake_gen_update_ratio=5,
            generator_ema_decay=0.9,
            normalize_mode="none",
        )
        recipe.pipeline = _Rollout(gen)
        recipes.append(recipe)
        optimizers.append(
            {
                "generator": torch.optim.SGD(gen.parameters(), lr=0.01),
                "critic": torch.optim.SGD(auxiliary["fake_score"].parameters(), lr=0.01),
            }
        )
        tracker = RNGStatesTracker()
        tracker.add("data-parallel-rng", 64)
        trackers.append(tracker)
    batch = {"clean_latent": _ShapeOnly()}
    generator_updates, critic_updates = 0, 0
    global_rng = torch.get_rng_state().clone()
    for step in range(7):
        before_generator = [value.detach().clone() for value in generator.parameters()]
        before_critic = [value.detach().clone() for value in models["fake_score"].parameters()]
        monkeypatch.setattr("minwm.distributed.get_rng_states_tracker", lambda: trackers[0])
        actual = recipes[0].train_one_step(generator, batch, optimizers[0], step, models)
        monkeypatch.setattr("minwm.distributed.get_rng_states_tracker", lambda: trackers[1])
        expected = _reference_step(
            recipes[1], ref_generator, ref_models, optimizers[1], batch, step
        )
        assert actual == expected
        for model, ref in ((generator, ref_generator), *zip(models.values(), ref_models.values())):
            for parameter, ref_parameter in zip(model.parameters(), ref.parameters()):
                torch.testing.assert_close(parameter, ref_parameter, rtol=0, atol=0)
                assert (parameter.grad is None) == (ref_parameter.grad is None)
                if parameter.grad is not None:
                    torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=0, atol=0)
        generator_changed = any(
            not torch.equal(before, after)
            for before, after in zip(before_generator, generator.parameters())
        )
        critic_changed = any(
            not torch.equal(before, after)
            for before, after in zip(before_critic, models["fake_score"].parameters())
        )
        assert generator_changed == (step % 5 == 0)
        assert critic_changed == (schedule == "every_step" or step % 5 != 0)
        generator_updates += generator_changed
        critic_updates += critic_changed
    assert generator_updates == 2
    assert critic_updates == (7 if schedule == "every_step" else 5)
    assert recipes[0].adapter.cond_calls == recipes[1].adapter.cond_calls == 7
    assert recipes[0].adapter.null_calls == 2
    assert recipes[1].adapter.null_calls == 7
    for actual, expected in zip(recipes[0].pipeline.noise, recipes[1].pipeline.noise):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert trackers[0].states_.keys() == trackers[1].states_.keys()
    for name in trackers[0].states_:
        for actual, expected in zip(trackers[0].states_[name], trackers[1].states_[name]):
            assert torch.equal(actual, expected)
    assert torch.equal(torch.get_rng_state(), global_rng)
