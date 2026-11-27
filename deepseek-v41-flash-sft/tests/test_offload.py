import copy
import unittest

import torch

from reference.config import ModelArgs
from reference.model import Transformer
from reference.offload import enable_cpu_offload, offload_saved_tensors


class OffloadParity(unittest.TestCase):
    def _compare(self, device, sparse_engram):
        torch.manual_seed(1523)
        reference = Transformer(ModelArgs.tiny()).to(device)
        offloaded = copy.deepcopy(reference).cpu()
        keys = list(reference.state_dict())
        enable_cpu_offload(offloaded, device, sparse_engram)
        self.assertEqual(keys, list(offloaded.state_dict()))
        ids = torch.tensor([[1, 8, 2, 9, 4, 8, 1, 8]], device=device)
        baseline = reference(ids)
        with offload_saved_tensors(device):
            result = offloaded(ids)
        torch.testing.assert_close(result, baseline)
        baseline.square().mean().backward()
        result.square().mean().backward()
        expected = dict(reference.named_parameters())
        for name, p in offloaded.named_parameters():
            grad = expected[name].grad
            if grad is None:
                self.assertIsNone(p.grad, name)
            else:
                # Also compares duplicate rows and inactive experts in one step.
                if name.endswith(".engram.embed.weight"):
                    self.assertEqual(p.grad.is_sparse, sparse_engram)
                actual = p.grad.to_dense() if p.grad.is_sparse else p.grad
                torch.testing.assert_close(actual.cpu(), grad.cpu(), msg=name)
        for model in (reference, offloaded):
            torch.optim.SGD(model.parameters(), lr=0.1, foreach=False).step()
        after = reference.state_dict()
        for name, param in offloaded.state_dict().items():
            torch.testing.assert_close(param.cpu(), after[name].cpu(), msg=name)

    def test_dense_host_gradients(self):
        self._compare("cpu", False)

    def test_sparse_engram_sgd(self):
        self._compare("cpu", True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_transfers_and_backward(self):
        self._compare("cuda:0", True)


if __name__ == "__main__":
    unittest.main()
