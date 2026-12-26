import unittest
from unittest import mock

import torch

with mock.patch.object(torch.cuda, "current_device", return_value=0):
    from wan_utils import wan_wrapper


class _TinyTextEncoder(torch.nn.Module):
    def __init__(self, dtype, device):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty((2, 3), dtype=dtype, device=device)
        )


class LowCPUMemoryTextEncoderTest(unittest.TestCase):
    def test_low_memory_path_uses_meta_mmap_and_checkpoint_dtype(self):
        checkpoint = {"weight": torch.ones((2, 3), dtype=torch.bfloat16)}
        created = {}

        def fake_umt5_xxl(**kwargs):
            created.update(kwargs)
            return _TinyTextEncoder(kwargs["dtype"], kwargs["device"])

        with mock.patch.object(
            wan_wrapper, "umt5_xxl", side_effect=fake_umt5_xxl
        ), mock.patch.object(
            wan_wrapper.torch, "load", return_value=checkpoint
        ) as load, mock.patch.object(
            wan_wrapper, "HuggingfaceTokenizer", return_value=mock.Mock()
        ):
            encoder = wan_wrapper.WanTextEncoder(low_cpu_mem_usage=True)

        self.assertEqual(created["device"], torch.device("meta"))
        self.assertEqual(created["dtype"], torch.bfloat16)
        self.assertEqual(encoder.text_encoder.weight.dtype, torch.bfloat16)
        self.assertEqual(encoder.text_encoder.weight.device, torch.device("cpu"))
        load.assert_called_once_with(
            "Wan21/wan_models/Wan2.1-T2V-1.3B/"
            "models_t5_umt5-xxl-enc-bf16.pth",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )


if __name__ == "__main__":
    unittest.main()
