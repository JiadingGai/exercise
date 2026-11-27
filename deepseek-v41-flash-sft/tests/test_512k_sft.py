"""Opt-in CP=1/4 CPU step: DSV41_TEST_512K=1 python -m unittest tests.test_512k_sft."""
import copy
from dataclasses import replace
import os
import subprocess
import sys
import unittest

import torch

from reference.config import ModelArgs
from reference.context_parallel import SequenceShard, parallel_groups, sync_context_grads
from reference.model import Transformer
from tests.context_parallel_threads import run_threaded


def check_long_step():
    # Exercise the whole token axis and optimizer on one narrow SWA block.
    length = 524288
    cfg = replace(ModelArgs.tiny(), max_seq_len=length, n_layers=1, compress_ratios=(0,),
                  kv_source_layers=(), index_source_layers=(), candidate_source_layer=-1,
                  engram_layer_ids=(), vocab_size=16, dim=4, q_lora_rank=4, n_heads=1,
                  head_dim=4, rope_head_dim=4, o_groups=1, o_lora_rank=4, window_size=4,
                  n_routed_experts=2, n_activated_experts=1, moe_inter_dim=4,
                  hc_sinkhorn_iters=2, attention_query_chunk_size=4096, block_chunk_size=4096)
    torch.set_num_threads(1)
    torch.manual_seed(172)
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        base = Transformer(cfg)
    finally:
        torch.set_default_dtype(dtype)
    ids = (torch.arange(length) % cfg.vocab_size).unsqueeze(0)
    # The last query on each of the first three shards predicts a distinct
    # target on the next shard. The fourth shard predicts the final token.
    positions = [1, 4096, length // 4, length // 2, 3 * length // 4, length - 1]
    ids[:, positions] = torch.tensor([3, 11, 5, 9, 13, 7])
    labels = torch.full_like(ids, -100)
    labels[:, positions] = ids[:, positions]
    case = unittest.TestCase()

    def step():
        model = copy.deepcopy(base)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
        loss = model.sft_loss(ids, labels, chunk_size=2)
        case.assertTrue(torch.isfinite(loss))
        loss.backward()
        sync_context_grads(model, torch.device("cpu"))
        grad = model.layers[0].attn.wkv.weight.grad
        case.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        optimizer.step()
        case.assertFalse(torch.equal(base.layers[0].attn.wkv.weight, model.layers[0].attn.wkv.weight))
        return model, loss.detach()

    serial, expected_loss = step()

    def check_rank(rank):
        with parallel_groups(4):
            seq = SequenceShard.for_length(length)
            case.assertEqual((seq.rank, seq.local_length, seq.valid_length), (rank, 131072, 131072))
            model, loss = step()
            torch.testing.assert_close(loss, expected_loss, atol=1e-3, rtol=1e-3)
            for name, param in model.named_parameters():
                reference = serial.get_parameter(name)
                case.assertEqual(param.grad is None, reference.grad is None, name)
                if reference.grad is not None:
                    torch.testing.assert_close(param.grad, reference.grad, atol=1e-3, rtol=1e-3,
                                               msg=lambda m: f"rank {rank} {name}.grad\n{m}")
                torch.testing.assert_close(param, reference, atol=1e-3, rtol=1e-3,
                                           msg=lambda m: f"rank {rank} updated {name}\n{m}")

    run_threaded(4, check_rank)


class LongSFTStep(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("DSV41_TEST_512K") == "1", "explicit 512K CPU run")
    def test_bf16_step_with_final_target_at_position_524287(self):
        # The threaded process group needs a dedicated interpreter.
        subprocess.run([sys.executable, "-m", "tests.test_512k_sft", "--worker"],
                       check=True, timeout=180)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"] and os.environ.get("DSV41_TEST_512K") == "1":
        check_long_step()
    else:
        unittest.main()
