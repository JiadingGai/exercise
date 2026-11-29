"""Joint CP=2 × EP=2 training, compared to masked CE on serial FP32 logits."""
from functools import cache
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from reference.checkpoint import load_checkpoint
from reference.config import ModelArgs
from reference.context_parallel import SequenceShard, expert_rank, parallel_groups, sync_context_grads
from reference.model import Transformer
from reference.offload import enable_cpu_offload
from tests.context_parallel_threads import run_threaded
from tests.test_parallel import make_reference


def check_hybrid(root):
    torch.set_num_threads(1)
    ids, _, _ = make_reference(root)
    labels = ids.clone()
    # The first context shard has four tokens. Query 3 predicts target 4
    # on the other rank; other supervised and ignored targets span both ranks.
    labels[:, [0, 1, 3, 6]] = -100
    serial = Transformer(ModelArgs.tiny())
    load_checkpoint(serial, root)
    logits = serial(ids)
    loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
    loss.backward()

    def on_rank(rank):
        case = unittest.TestCase()
        with case.assertRaisesRegex(ValueError, "same context parallel size"):
            with parallel_groups(1 if rank == 0 else 2):
                case.fail("Inconsistent CP degrees reached subgroup creation")
        with parallel_groups(2):
            seq = SequenceShard.for_length(ids.size(1))
            case.assertEqual((expert_rank(), seq.rank), divmod(rank, 2))
            case.assertEqual(seq.local_length, 4)
            with torch.device("meta"):
                model = Transformer(ModelArgs.tiny())
            load_checkpoint(model, root)
            enable_cpu_offload(model, "cpu", sparse_engram=True)
            shard_start = 2 * expert_rank()
            for block in model.layers:
                case.assertEqual([i for i, expert in enumerate(block.ffn.experts) if expert is not None],
                                 [shard_start, shard_start + 1])
            with torch.no_grad():
                local_logits = model(ids)[:, :seq.valid_length]
                torch.testing.assert_close(local_logits, seq.slice(logits)[:, :seq.valid_length],
                                           atol=2e-6, rtol=1e-5)
            result = model.sft_loss(ids, labels, chunk_size=2, indexer_loss_weight=0)
            result.backward()
            sync_context_grads(model, torch.device("cpu"))
            torch.testing.assert_close(result, loss, atol=2e-6, rtol=1e-5)
            for name, param in model.named_parameters():
                want = serial.get_parameter(name).grad
                case.assertEqual(param.grad is None, want is None, name)
                if want is None:
                    continue
                grad = param.grad
                if name.endswith(".engram.embed.weight"):
                    table = model.get_submodule(name.rpartition(".")[0])
                    case.assertEqual(table.end_row - table.start_row, (want.size(0) + 1) // 2)
                    case.assertTrue(grad.is_sparse and grad.is_coalesced(), name)
                    want = want[table.start_row:table.end_row]
                    case.assertGreater(want.abs().sum().item(), 0, name)
                    grad = grad.to_dense()
                torch.testing.assert_close(grad, want, atol=2e-6, rtol=1e-5,
                                           msg=lambda message: f"rank {rank} {name}\n{message}")

    from torch.testing._internal.distributed.multi_threaded_pg import ProcessLocalGroup

    # The threaded backend looks up group_name in a registry which c10d
    # removes during subgroup destruction. Cache each subgroup's registered
    # name on its first real collective so c10d can also read it at teardown.
    with patch.object(ProcessLocalGroup, "pg_name", property(cache(ProcessLocalGroup.pg_name.fget))):
        with torch.sparse.check_sparse_tensor_invariants():
            run_threaded(4, on_rank)


class HybridParallelTests(unittest.TestCase):
    def test_checkpoint_masked_sft_and_sparse_gradients(self):
        # Threaded c10d rank state belongs to this disposable interpreter.
        subprocess.run([sys.executable, "-m", "tests.test_context_expert_parallel", "--worker"],
                       check=True, timeout=60)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        with tempfile.TemporaryDirectory() as tmp:
            check_hybrid(Path(tmp))
    else:
        unittest.main()
