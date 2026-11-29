"""CP=1/4/8/16 parity with the reduced-width upstream DeepSeek BF16 SFT forward.

CPU: python -m unittest tests.test_context_parallel_layers
CUDA: torchrun --nproc-per-node=4 -m tests.test_context_parallel_layers --nccl
Use torchrun's standard multi-node flags when CP exceeds the GPUs in one node.
DSV41_OPERATOR_RELEASE_SHAPES=1 adds the five 5120-wide CSA2 roles on CUDA.
DSV41_CP_STRICT_BF16_E2E=1 also gates composed BF16 gradients against an
unpartitioned upstream backward. Default runs report those differences; the
isolated BF16 layers and all composed FP32 gradients always gate at 1e-3.
"""
import copy
import os
import subprocess
import sys
import unittest
from datetime import timedelta

import torch
import torch.distributed as dist

from reference.context_parallel import SequenceShard, gather_tokens, left_halo, parallel_groups, sync_context_grads
from reference.explicit_backward import explicit_value_and_grad
from reference.model import context_shifted_loss
from tests.context_parallel_fixture import capture_layers, release_step, width_attention_fixture
from tests.context_parallel_threads import run_threaded
from tests.operator_assertions import _check_tensor, release_shapes
from tests.release_assertions import release_path


def compare_local(case, name, value, expected, seq):
    local = value[:, :seq.valid_length]
    target = expected[:, seq.start:seq.start + seq.valid_length]
    if value.is_floating_point():
        _check_tensor(case, name, local, target)
    else:
        case.assertTrue(torch.equal(local, target), f"{name}: discrete entries differ on CP rank {seq.rank}")


def check_attention(case, blocks, expected, seq, device, tile_size):
    # Force the implemented explicit attention VJP at *every* CP degree.
    for block in blocks:
        block.config.attention_query_chunk_size = tile_size
    local_x = [seq.slice(x).detach().requires_grad_() for x in expected.inputs]
    state = {}
    actual = [block(x, state, seq=seq) for block, x in zip(blocks, local_x, strict=True)]
    loss = sum(out[:, :seq.valid_length].float().square().sum() / ref.numel()
               for out, ref in zip(actual, expected.outputs, strict=True))
    loss.backward()
    sync_context_grads(blocks, device)
    total = loss.detach().clone()
    if seq.size > 1:
        dist.all_reduce(total, group=seq.group)
    _check_tensor(case, "isolated attention loss", total, expected.loss)
    for role, out, x, y, dx in zip(("SWA", "Full-2", "Full-1", "Reindex", "Reuse"),
                                  actual, local_x, expected.outputs, expected.gradients, strict=True):
        compare_local(case, role, out, y, seq)
        compare_local(case, f"{role} input gradient", x.grad, dx, seq)
    for name, param in blocks.named_parameters():
        grad = expected.parameter_grads[name]
        case.assertEqual(param.grad is None, grad is None, f"attention {name}: connectivity")
        if grad is not None:
            _check_tensor(case, f"isolated attention {name}.grad", param.grad, grad)


def check_collectives(case, seq, device):
    # Each destination weights every gathered row differently. The adjoint must
    # sum all remote consumers onto the source rank, including overlapping halos.
    full = torch.arange(seq.total_length * 4, device=device).reshape(1, -1, 4).float().requires_grad_()
    x = seq.slice(full).detach().requires_grad_()
    width = 9
    bank = gather_tokens(x, seq)[:, :seq.total_length]
    halo = left_halo(x, width, seq)
    weight = seq.rank + 1
    target = full[:, max(0, seq.start - width):seq.start]
    _check_tensor(case, "gathered bank", bank, full)
    _check_tensor(case, "window halo", halo, target)
    (bank.sum() * weight + halo.sum() * weight).backward()
    reference = sum((full.sum() + full[:, max(0, r * seq.local_length - width):r * seq.local_length].sum()) *
                    (r + 1) for r in range(seq.size))
    reference.backward()
    _check_tensor(case, "all-gather and halo adjoints", x.grad, seq.slice(full.grad))


def check_sparse_targets(case, device):
    # T=5 leaves entirely empty shards at CP>=4. One target lies exactly on the
    # first shard boundary at each such degree. All other ranks lack supervision.
    seq = SequenceShard.for_length(5)
    hidden = torch.arange(15, device=device).reshape(1, 5, 3).float().div(12).requires_grad_()
    head = torch.nn.Linear(3, 7, device=device, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.arange(21, device=device).reshape(7, 3) / 42)
    labels = torch.tensor([[-100, -100, 3, -100, -100]], device=device)
    target = torch.nn.functional.cross_entropy(head(hidden[:, 1]), labels[:, 2])
    target.backward()
    local = seq.slice(hidden).detach().requires_grad_()
    cp_head = copy.deepcopy(head)
    cp_head.zero_grad(set_to_none=True)
    result = context_shifted_loss(cp_head, local, labels, 1, seq)
    result.backward()
    sync_context_grads(cp_head, device)
    _check_tensor(case, "loss across shard boundary", result, target)
    _check_tensor(case, "cross-shard supervised hidden gradients", local.grad, seq.slice(hidden.grad))
    _check_tensor(case, "cross-shard head gradient", cp_head.weight.grad, head.weight.grad)


def check_token_layer(case, probe, seq, device):
    # Input tensors and weights on this rank are leaf tensors. Differentiate
    # the actual release module with the repo's explicit reverse rules and sum
    # the weight gradients across all CP replicas. No PyTorch backward here.
    module = copy.deepcopy(probe.module)
    inputs = [seq.slice(x).detach().requires_grad_(x.requires_grad) for x in probe.inputs]
    params = dict(module.named_parameters())
    n = len(inputs)

    def forward(*xs):
        output = torch.func.functional_call(module, dict(zip(params, xs[n:], strict=True)), xs[:n])
        loss = output[:, :seq.valid_length].float().square().sum() / probe.output.numel()
        return output, loss

    with torch.device(device):
        value, loss, grads = explicit_value_and_grad(forward, tuple(inputs) + tuple(params.values()))
    for param, grad in zip(params.values(), grads[n:], strict=True):
        param.grad = grad
    sync_context_grads(module, device)
    if seq.size > 1:
        dist.all_reduce(loss, group=seq.group)
    compare_local(case, probe.name, value, probe.output, seq)
    _check_tensor(case, f"{probe.name} loss", loss, probe.loss)
    for i, (grad, expected) in enumerate(zip(grads[:n], probe.input_grads, strict=True)):
        case.assertEqual(grad is None, expected is None)
        if expected is not None:
            compare_local(case, f"{probe.name} input {i} gradient", grad, expected, seq)
    for key, param in params.items():
        grad = probe.parameter_grads[key]
        case.assertEqual(param.grad is None, grad is None, f"{probe.name}.{key}: connectivity")
        if grad is not None:
            _check_tensor(case, f"{probe.name}.{key}.grad", param.grad, grad)


def check_step(case, oracle, seq, device, check_gradients):
    m = copy.deepcopy(oracle.candidate)
    values, grads, handles = capture_layers(m)
    # Use the public SFT path for distributed backward. The full head here
    # also tests logits at masked positions without touching the SFT graph.
    with torch.no_grad():
        logits = m(oracle.ids)
    # The released inference/autograd oracle has only the masked language objective.
    loss = m.sft_loss(oracle.ids, oracle.labels, indexer_loss_weight=0)
    loss.backward()
    sync_context_grads(m, device)
    for handle in handles:
        handle.remove()
    values["logits"] = logits
    _check_tensor(case, "globally normalized masked SFT loss", loss, oracle.loss)
    case.assertEqual(values.keys(), oracle.values.keys(), "forward probes")
    for name, value in values.items():
        compare_local(case, name, value, oracle.values[name], seq)
    case.assertEqual(grads.keys(), oracle.activation_grads.keys(), "activation gradient connectivity")
    for name, value in grads.items():
        if check_gradients:
            compare_local(case, name + ".grad", value, oracle.activation_grads[name], seq)
        else:
            case.assertTrue(value.isfinite().all(), f"{name}: nonfinite activation gradient")
    differences = []
    for name, param in m.named_parameters():
        expected = oracle.parameter_grads[name]
        case.assertEqual(param.grad is None, expected is None, f"{name}: gradient connectivity")
        if expected is not None:
            if check_gradients:
                _check_tensor(case, name + ".grad", param.grad, expected)
            else:
                case.assertTrue(param.grad.isfinite().all(), f"{name}: nonfinite parameter gradient")
                if seq.rank == 0:
                    actual, reference = param.grad.float(), expected.float()
                    if not torch.allclose(actual, reference, atol=1e-3, rtol=1e-3):
                        differences.append(((actual - reference).abs().max().item(), name))
    if not check_gradients and seq.rank == 0:
        maximum, name = max(differences, default=(0.0, "none"))
        print(f"CP={seq.size} global BF16/unsharded BF16 parameter gradients: "
              f"{len(differences)} outside atol=rtol=1e-3; max absolute difference {maximum:.8g} ({name})",
              flush=True)


def check_rank(fixture, device, cp, wide=None):
    case = unittest.TestCase()
    with parallel_groups(cp):
        seq = SequenceShard.for_length(fixture.bf16.ids.size(1))
        case.assertEqual(seq.size, cp)
        case.assertEqual(seq.rank, dist.get_rank() if dist.is_initialized() else 0)
        check_collectives(case, seq, device)
        check_sparse_targets(case, device)
        blocks = torch.nn.ModuleList(copy.deepcopy(b.attn) for b in fixture.bf16.candidate.layers)
        check_attention(case, blocks, fixture.attention, seq, device, tile_size=2)
        if wide is not None:
            blocks, expected = wide
            check_attention(case, blocks, expected, seq, device, tile_size=max(1, seq.local_length // 2))
        for layer in fixture.token_layers:
            check_token_layer(case, layer, seq, device)
        check_step(case, fixture.fp32, seq, device, check_gradients=True)
        # BF16 shards round gradient partial sums at different points than
        # the monolithic graph. Preserve the strict global BF16 diagnostic.
        strict = cp == 1 or os.environ.get("DSV41_CP_STRICT_BF16_E2E") == "1"
        check_step(case, fixture.bf16, seq, device, check_gradients=strict)


def threaded(cp):
    """Real c10d collectives with independent rank threads. Run in a disposable process."""
    torch.set_num_threads(1)
    device = torch.device("cpu")
    oracle = release_step(device)
    if cp == 1:
        check_rank(oracle, device, cp)
    else:
        run_threaded(cp, lambda rank: check_rank(oracle, device, cp))


def nccl():
    cp = int(os.environ["WORLD_SIZE"])
    if cp not in (1, 4, 8, 16):
        raise ValueError("Launch the CP suite with 1, 4, 8 or 16 torchrun workers")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    oracle = release_step(device)
    wide = width_attention_fixture(device) if release_shapes() else None
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=240))
    try:
        check_rank(oracle, device, cp, wide)
        dist.barrier()
        if dist.get_rank() == 0:
            print(f"CP={cp} NCCL upstream BF16 layer/loss/gradient checks passed", flush=True)
    finally:
        dist.destroy_process_group()


class ContextParallelLayers(unittest.TestCase):
    def check_degree(self, size):
        # A fresh interpreter isolates PyTorch's process-global threaded backend.
        release_path()
        subprocess.run([sys.executable, "-m", "tests.test_context_parallel_layers", "--cpu", str(size)],
                       check=True, timeout=180)

    def test_cp_1(self):
        self.check_degree(1)

    def test_cp_4(self):
        self.check_degree(4)

    def test_cp_8(self):
        self.check_degree(8)

    def test_cp_16(self):
        self.check_degree(16)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cpu"]:
        threaded(int(sys.argv[2]))
    elif sys.argv[1:] == ["--nccl"]:
        nccl()
    else:
        unittest.main()
