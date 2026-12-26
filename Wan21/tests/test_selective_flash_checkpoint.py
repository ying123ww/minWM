import functools
import unittest

import torch
from torch.utils.checkpoint import (
    checkpoint,
    create_selective_checkpoint_contexts,
)

try:
    import flash_attn
except ImportError:
    flash_attn = None


@unittest.skipUnless(
    torch.cuda.is_available() and flash_attn is not None,
    "requires CUDA and FlashAttention",
)
class SelectiveFlashCheckpointTest(unittest.TestCase):
    def _run(self, inputs, selective):
        q, k, v = [tensor.detach().clone().requires_grad_(True) for tensor in inputs]
        cu_seqlens = torch.tensor(
            [0, 64, 128], device=q.device, dtype=torch.int32
        )

        def attention_loss(q_value, k_value, v_value):
            output = flash_attn.flash_attn_varlen_func(
                q_value,
                k_value,
                v_value,
                cu_seqlens,
                cu_seqlens,
                64,
                64,
                dropout_p=0.0,
                causal=False,
            )
            return output.float().square().mean()

        checkpoint_kwargs = {"use_reentrant": False}
        if selective:
            flash_forward = (
                torch.ops.flash_attn._flash_attn_varlen_forward.default
            )
            checkpoint_kwargs["context_fn"] = functools.partial(
                create_selective_checkpoint_contexts,
                [flash_forward],
            )

        loss = checkpoint(attention_loss, q, k, v, **checkpoint_kwargs)
        loss.backward()
        torch.cuda.synchronize()
        return loss.detach(), tuple(tensor.grad.detach() for tensor in (q, k, v))

    def test_selective_cache_is_numerically_identical(self):
        torch.manual_seed(20260731)
        inputs = tuple(
            torch.randn(
                128,
                4,
                64,
                device="cuda",
                dtype=torch.bfloat16,
            )
            for _ in range(3)
        )

        reference_loss, reference_grads = self._run(inputs, selective=False)
        selective_loss, selective_grads = self._run(inputs, selective=True)

        self.assertTrue(torch.equal(reference_loss, selective_loss))
        for reference, selective in zip(reference_grads, selective_grads):
            self.assertTrue(torch.equal(reference, selective))


if __name__ == "__main__":
    unittest.main()
