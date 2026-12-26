import tempfile
import time
import unittest
from unittest import mock

import lmdb
import numpy as np

from scripts.data_preprocessing import build_worldplaygen_lmdb as pipeline


class WorldPlayGenLMDBPipelineTest(unittest.TestCase):
    def test_decord_ndarray_from_worker_thread_is_supported(self):
        class FakeNDArray:
            def asnumpy(self):
                return np.zeros((pipeline.MAX_FRAMES, 2, 3, 3), dtype=np.uint8)

        class FakeVideoReader:
            def __len__(self):
                return pipeline.MAX_FRAMES

            def get_batch(self, indices):
                return FakeNDArray()

        with mock.patch.object(
                pipeline.decord, "VideoReader", return_value=FakeVideoReader()):
            frames = pipeline.load_video_frames("unused.mp4", 2, 3)

        self.assertEqual(tuple(frames.shape), (3, pipeline.MAX_FRAMES, 2, 3))
        self.assertEqual(frames.dtype, pipeline.torch.float32)

    def test_batched_preserves_order_and_keeps_tail(self):
        self.assertEqual(
            list(pipeline._batched(range(5), 2)),
            [[0, 1], [2, 3], [4]],
        )

    def test_prefetch_preserves_input_order(self):
        items = [{"value": value} for value in range(4)]

        def prepare(item, target_h, target_w):
            if item["value"] == 0:
                time.sleep(0.02)
            return item["value"], None, None, None

        with mock.patch.object(pipeline, "_prepare_item", side_effect=prepare):
            output = list(pipeline._prefetch_items(
                enumerate(items), 480, 832, workers=2, depth=2
            ))

        self.assertEqual([value[0] for value in output], [0, 1, 2, 3])
        self.assertEqual([value[2] for value in output], [0, 1, 2, 3])

    def test_commit_records_persists_resume_metadata_atomically(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env = lmdb.open(temp_dir, map_size=10_000_000)
            records = [
                (
                    {"caption": f"caption-{index}"},
                    np.full((2, 2), index, dtype=np.float16),
                    np.full((4,), index, dtype=np.float32),
                    np.full((2, 7), index, dtype=np.float32),
                )
                for index in range(2)
            ]
            shapes = ((2, 2), (4,), (2, 7))

            count = pipeline._commit_records(
                env, records, count=0, next_shard_index=3,
                errors=1, first_shape=shapes,
            )

            self.assertEqual(count, 2)
            self.assertEqual(pipeline._get_resume_state(env), (2, 3, 1))
            with env.begin() as txn:
                self.assertEqual(
                    txn.get(b"prompts_1_data"), b"caption-1"
                )
                self.assertEqual(txn.get(b"__lat_shape__"), b"2 2")
                self.assertEqual(
                    txn.get(b"encoder_modes_1_data"), b"eager_fp32"
                )
            env.close()

    def test_legacy_shard_infers_contiguous_completed_records(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env = lmdb.open(temp_dir, map_size=10_000_000)
            with env.begin(write=True) as txn:
                for name in ("latents", "prompts", "intrinsics", "poses"):
                    txn.put(f"{name}_0_data".encode(), b"complete")
                txn.put(b"latents_1_data", b"partial")

            self.assertEqual(pipeline._get_resume_state(env), (1, 1, 0))
            env.close()

    def test_resume_compatibility_rejects_mixed_precision(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env = lmdb.open(temp_dir, map_size=10_000_000)
            with env.begin(write=True) as txn:
                for name in ("latents", "prompts", "intrinsics", "poses"):
                    txn.put(f"{name}_0_data".encode(), b"complete")

            count, _, _ = pipeline._get_resume_state(env)
            with self.assertRaisesRegex(ValueError, "legacy shard contains FP32"):
                pipeline._ensure_resume_compatible(
                    env, count, "bf16", 480, 832
                )

            pipeline._ensure_resume_compatible(
                env, count, "fp32", 480, 832
            )
            with env.begin() as txn:
                self.assertEqual(txn.get(b"__precision__"), b"fp32")
                self.assertEqual(txn.get(b"__schema_version__"), b"2")
            env.close()


if __name__ == "__main__":
    unittest.main()
