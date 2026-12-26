import unittest

from wan_trainer.bidirectional_diffusion import _summarize_baseline_payloads


class Stage0BaselineMetricsTest(unittest.TestCase):
    def test_summary_uses_slowest_rank_for_each_step(self):
        payloads = [
            {
                "records": [
                    {"job_step_s": 2.0, "train_step_gpu_s": 1.5},
                    {"job_step_s": 4.0, "train_step_gpu_s": 3.5},
                ],
                "window_elapsed": 7.0,
                "peak_gpu_allocated": 2 * 1024 ** 3,
                "peak_gpu_reserved": 3 * 1024 ** 3,
            },
            {
                "records": [
                    {"job_step_s": 3.0, "train_step_gpu_s": 2.5},
                    {"job_step_s": 2.0, "train_step_gpu_s": 1.5},
                ],
                "window_elapsed": 6.0,
                "peak_gpu_allocated": 4 * 1024 ** 3,
                "peak_gpu_reserved": 5 * 1024 ** 3,
            },
        ]

        result = _summarize_baseline_payloads(payloads, effective_bsz=16)

        self.assertEqual(result["record_count"], 2)
        self.assertEqual(result["summary"]["job_step_s"]["mean"], 3.5)
        self.assertEqual(result["window_mean_step_s"], 3.5)
        self.assertAlmostEqual(result["videos_per_second"], 16 / 3.5)
        self.assertEqual(result["peak_gpu_allocated_gib"], 4.0)
        self.assertEqual(result["peak_gpu_reserved_gib"], 5.0)


if __name__ == "__main__":
    unittest.main()
