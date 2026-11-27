"""Check the exact two-rank model gradients against a single-rank model."""
from datetime import timedelta
import json
from pathlib import Path
import socket
import tempfile
import unittest

from safetensors.torch import save_file
import torch
from torch import distributed as dist
from torch import multiprocessing as mp

from reference.checkpoint import load_checkpoint
from reference.config import ModelArgs
from reference.model import Transformer
from reference.parallel import RowParallelEmbedding


def make_reference(root):
    torch.manual_seed(137)
    model = Transformer(ModelArgs.tiny())
    # Rank 1 is deliberately inactive in the first MoE layer; a later layer
    # routes to both ranks. Compare the full shared gradient across both cases.
    with torch.no_grad():
        model.layers[0].ffn.gate.bias.copy_(torch.tensor([10., 10., -10., -10.]))
        model.layers[1].ffn.gate.bias.copy_(torch.tensor([10., -10., 10., -10.]))
    ids = torch.tensor([[1, 7, 19, 8, 9, 13, 2]])
    y = model(ids)
    y.square().mean().backward()
    states = {"model." + key: value for key, value in model.state_dict().items()}
    save_file(states, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(states, "model.safetensors")}))
    return ids, y.detach(), {k: p.grad for k, p in model.named_parameters() if p.grad is not None}


def check_rank(root, ids, expected, grads):
    with torch.device("meta"):
        model = Transformer(ModelArgs.tiny())
    load_checkpoint(model, root)
    y = model(ids)
    torch.testing.assert_close(y, expected, atol=2e-6, rtol=1e-5)
    y.square().mean().backward()
    for name, param in model.named_parameters():
        if name not in grads:
            assert param.grad is None, name
            continue
        want = grads[name]
        module = model.get_submodule(name.rpartition(".")[0])
        if isinstance(module, RowParallelEmbedding):
            want = want[module.start_row:module.end_row]
        torch.testing.assert_close(param.grad, want, atol=2e-6, rtol=1e-5, msg=lambda m: name + ": " + m)


def gloo_worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        check_rank(root, *torch.load(root / "expected.pt", weights_only=True))
    finally:
        dist.destroy_process_group()


class ModelParallelTests(unittest.TestCase):
    def test_two_rank_checkpoint_logits_and_gradients(self):
        if not dist.is_gloo_available():
            self.skipTest("PyTorch has no Gloo backend")
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local sockets unavailable for Gloo")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(make_reference(root), root / "expected.pt")
            mp.spawn(gloo_worker, args=(root,), nprocs=2, join=True)
