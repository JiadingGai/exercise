import unittest

import torch

from reference.config import ModelArgs
from reference.preflight import estimate


class OffloadCapacityTests(unittest.TestCase):
    def test_host_and_gpu_weights_sum_to_logical_rank(self):
        cfg = ModelArgs.tiny()
        for optimizer in ("adamw", "sgd"):
            values = estimate(cfg, 2, torch.bfloat16, optimizer, True)
            self.assertEqual(values["cpu_resident_weights_per_rank_GiB"] +
                             values["gpu_resident_weights_per_rank_GiB"], values["weights_GiB"])
            training = values["cpu_training_capacity_per_rank_GiB"] + values["gpu_training_capacity_per_rank_GiB"]
            excluded_sparse = sum((rows + 1) // 2 for rows in cfg.engram_num_embeddings) * cfg.engram_head_dim * 2 / 2**30
            expected = values["weights_grad_optimizer_GiB"] - (excluded_sparse if optimizer == "sgd" else 0)
            self.assertEqual(training, expected)
            self.assertEqual(values["cpu_sparse_engram_gradient"], optimizer == "sgd")


if __name__ == "__main__":
    unittest.main()
