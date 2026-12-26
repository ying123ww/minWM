import unittest
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from wan_trainer.camera_ar_diffusion import Trainer as CameraARTrainer
from wan_trainer.camera_bidirectional_diffusion import (
    Trainer as CameraBidirectionalTrainer,
)


class _Generator:
    def __init__(self):
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.no_sync_calls = 0

    @contextmanager
    def no_sync(self):
        self.no_sync_calls += 1
        yield

    def clip_grad_norm_(self, max_grad_norm):
        return torch.nn.utils.clip_grad_norm_([self.weight], max_grad_norm)


class _Model:
    def __init__(self):
        self.generator = _Generator()
        self.loss_calls = 0

    def text_encoder(self, text_prompts):
        return {"context": torch.ones(len(text_prompts), 1)}

    def generator_loss(self, clean_latent, **kwargs):
        self.loss_calls += 1
        return self.generator.weight * clean_latent.mean(), {}


class _CountingSGD(torch.optim.SGD):
    def __init__(self, params):
        super().__init__(params, lr=0.1)
        self.step_calls = 0
        self.zero_grad_calls = 0

    def step(self, closure=None):
        self.step_calls += 1
        return super().step(closure)

    def zero_grad(self, set_to_none=True):
        self.zero_grad_calls += 1
        return super().zero_grad(set_to_none=set_to_none)


def _batch(value):
    return {
        "prompts": ["prompt"],
        "clean_latent": torch.full((1, 1, 1, 1, 1), value),
        "viewmats": torch.zeros(1, 1),
        "Ks": torch.zeros(1, 1),
    }


class CameraGradientAccumulationTest(unittest.TestCase):
    def _run_train_step(self, trainer_cls):
        trainer = trainer_cls.__new__(trainer_cls)
        trainer.config = SimpleNamespace(
            grad_accum_steps=2,
            load_raw_video=False,
            image_or_video_shape=[1, 1, 1, 1, 1],
            negative_prompt="",
            gc_interval=100,
        )
        trainer.device = torch.device("cpu")
        trainer.dtype = torch.float32
        trainer.model = _Model()
        trainer.generator_optimizer = _CountingSGD(
            [trainer.model.generator.weight]
        )
        trainer.dataloader = iter([_batch(3.0)])
        trainer.max_grad_norm = 10.0
        trainer.step = 1
        trainer.is_main_process = False
        trainer.disable_wandb = True

        trainer.train_one_step(_batch(1.0))

        self.assertEqual(trainer.model.loss_calls, 2)
        self.assertEqual(trainer.model.generator.no_sync_calls, 1)
        self.assertEqual(trainer.generator_optimizer.zero_grad_calls, 1)
        self.assertEqual(trainer.generator_optimizer.step_calls, 1)
        self.assertEqual(trainer.step, 2)
        self.assertAlmostEqual(trainer.model.generator.weight.item(), 0.8)

    def test_bidirectional_trainer_accumulates_two_microbatches(self):
        self._run_train_step(CameraBidirectionalTrainer)

    def test_ar_trainer_accumulates_two_microbatches(self):
        self._run_train_step(CameraARTrainer)


if __name__ == "__main__":
    unittest.main()
