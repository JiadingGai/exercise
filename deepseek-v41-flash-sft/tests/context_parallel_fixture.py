"""Unsharded DeepSeek BF16/autograd oracle for the context-parallel SFT tests."""
import copy
from dataclasses import dataclass, replace

import torch
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from reference.attention import Attention
from reference.config import ModelArgs
from reference.model import Transformer
from reference.release_training import fresh_prefill, initialize_release, load_release, release_args
from tests.release_assertions import release_path
from tests.test_operator_attention import operator_config


@dataclass
class AttentionStep:
    inputs: list
    outputs: list
    gradients: list
    parameter_grads: dict
    loss: torch.Tensor


@dataclass
class TokenLayer:
    name: str
    module: torch.nn.Module
    inputs: tuple
    output: torch.Tensor
    loss: torch.Tensor
    input_grads: list
    parameter_grads: dict


@dataclass
class TrainingStep:
    candidate: Transformer
    ids: torch.Tensor
    labels: torch.Tensor
    loss: torch.Tensor
    values: dict
    activation_grads: dict
    parameter_grads: dict


@dataclass
class Fixture:
    bf16: TrainingStep
    fp32: TrainingStep
    attention: AttentionStep
    token_layers: list


class ReleaseMHC(torch.nn.Module):
    """Run the three released Block methods on a four-stream residual."""
    def __init__(self, block):
        super().__init__()
        self.block = type(block)
        for name in ("norm_eps", "hc_eps", "hc_mult", "hc_sinkhorn_iters"):
            setattr(self, name, getattr(block, name))
        self.fn = block.hc_attn_fn
        self.scale = block.hc_attn_scale
        self.base = block.hc_attn_base

    def forward(self, x):
        pre, post, comb = self.block.hc_mixes(self, x, self.fn, self.scale, self.base)
        return self.block.hc_post(self, self.block.hc_pre(self, x, pre), x, post, comb)


def token_layers(release, length, device, hashes):
    def features(*shape):
        return torch.randn(1, length, *shape, device=device, dtype=torch.bfloat16, requires_grad=True)

    block = release.layers[1]
    dim = block.attn.dim
    specs = [
        ("mHC", ReleaseMHC(block), (features(block.hc_mult, dim),)),
        ("RMSNorm", block.attn_norm, (features(dim),)),
        ("Engram", block.engram, (features(block.hc_mult, dim), hashes[:, :, block.engram.layer_hash_index])),
        ("MoE", block.ffn, (features(dim),)),
    ]
    probes = []
    for name, module, inputs in specs:
        module.zero_grad(set_to_none=True)
        output = module(*inputs)
        loss = output.float().square().mean()
        loss.backward()
        probes.append(TokenLayer(name, module, inputs, output.detach(), loss.detach(),
                                 [x.grad for x in inputs], {k: p.grad for k, p in module.named_parameters()}))
    return probes


def attention_step(layers, api, length, device):
    # Independent inputs isolate each attention role. The Full source's KV
    # remains shared with Reindex and Reuse for cross-layer gradient coverage.
    fresh_prefill(api, layers)
    layers.zero_grad(set_to_none=True)
    inputs = [torch.randn(1, length, block.dim, device=device, dtype=torch.bfloat16,
                          requires_grad=True) for block in layers]
    outputs = [block(x, 0) for block, x in zip(layers, inputs, strict=True)]
    loss = sum(out.float().square().mean() for out in outputs)
    loss.backward()
    return AttentionStep([x.detach() for x in inputs], [y.detach() for y in outputs],
                         [x.grad for x in inputs], {n: p.grad for n, p in layers.named_parameters()}, loss.detach())


def capture_layers(model):
    """Keep tokenwise forward values and their adjoints, including discrete indexer decisions."""
    values, grads, handles = {}, {}, []

    def observe(name):
        def hook(module, args, outputs):
            fields = outputs if isinstance(outputs, tuple) else (outputs,)
            for i, x in enumerate(fields):
                key = name if i == 0 else f"{name}.{i}"
                values[key] = x.detach()
                if x.requires_grad:
                    def save(gradient, key=key):
                        grads[key] = gradient.detach()
                    x.register_hook(save)
        return hook

    for name, module in model.named_modules():
        is_block = name.startswith("layers.") and name.count(".") == 1
        if (is_block or name in ("engram_hash", "embed", "norm") or
                name.endswith((".attn_norm", ".attn", ".indexer", ".engram", ".ffn_norm", ".ffn"))):
            handles.append(module.register_forward_hook(observe(name)))
    return values, grads, handles


def release_step(device, *, length=63):
    """Run the actual release layers before initializing any distributed process group.

    Odd length leaves a partial compressed pair and the last shard padded. At
    CP=16 the window spans more than one neighboring shard. The labels include
    the first position on each live shard and interior rows with masked targets.
    """
    torch.manual_seed(149)
    api, _, _ = load_release(release_path())
    cfg = replace(ModelArgs.tiny(), engram_head_dim=32, identity_tokenizer=False, window_size=9)
    vocab = {f"id{i}": i for i in range(cfg.vocab_size)}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab)))
    args = release_args(api, cfg, max_seq_len=length)
    with api.set_dtype(torch.bfloat16), torch.device(device):
        candidate = Transformer(cfg, tok)
        release = initialize_release(api.Transformer(args, tok), dtype=torch.bfloat16)
    state = release.state_dict()
    candidate.load_state_dict({name: state[name] for name in candidate.state_dict()})
    with torch.no_grad():
        for local, upstream in zip(candidate.layers, release.layers, strict=True):
            local.attn.attn_sink.copy_(torch.linspace(-0.4, 0.65, cfg.n_heads, device=device))
            upstream.attn.attn_sink.copy_(local.attn.attn_sink)
    release.head.register_forward_pre_hook(lambda _module, inputs: (inputs[0], True))
    ids = torch.randint(0, 120, (1, length), device=device)
    labels = ids.clone()
    labels[:, 1::4] = -100
    values, grads, handles = capture_layers(release)
    with torch.device(device):
        fresh_prefill(api, [release])
        _, logits, _ = release(ids, 0)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().flatten(0, 1),
                                                 labels[:, 1:].reshape(-1), ignore_index=-100)
    values["logits"] = logits.detach()
    loss.backward()
    for handle in handles:
        handle.remove()
    parameter_grads = {name: release.get_parameter(name).grad for name, _ in candidate.named_parameters()}
    with torch.device(device):
        attention = attention_step(torch.nn.ModuleList(block.attn for block in release.layers), api, length, device)
        operators = token_layers(release, length, device, values["engram_hash"])
    bf16 = TrainingStep(candidate, ids, labels, loss.detach(), values, grads, parameter_grads)
    # The upstream sparse operator always casts the value weights to BF16.
    # For structural FP32 parity, use an unsharded run of the SFT implementation.
    fp_model = copy.deepcopy(candidate).float()
    fp_values, fp_grads, handles = capture_layers(fp_model)
    fp_logits = fp_model(ids)
    fp_loss = torch.nn.functional.cross_entropy(fp_logits[:, :-1].flatten(0, 1), labels[:, 1:].reshape(-1))
    fp_loss.backward()
    fp_values["logits"] = fp_logits.detach()
    for handle in handles:
        handle.remove()
    fp_params = {name: p.grad for name, p in fp_model.named_parameters()}
    fp_model.zero_grad(set_to_none=True)
    fp32 = TrainingStep(fp_model, ids, labels, fp_loss.detach(), fp_values, fp_grads, fp_params)
    return Fixture(bf16, fp32, attention, operators)


def width_attention_fixture(device, length=63):
    """Release-width operators only. Load no full model, experts or checkpoint."""
    api, _, _ = load_release(release_path())
    cfg = operator_config()
    # The external config uses the real SWA/Full/Reindex/Reuse layer IDs.
    source = cfg.candidate_source_layer
    reindex = next(i for i in cfg.index_source_layers if i > source)
    roles = (0, cfg.kv_source_layers[0], source, reindex, reindex + 1)
    torch.manual_seed(9144)
    args = release_args(api, cfg, max_seq_len=length)
    with torch.device(device), api.set_dtype(torch.bfloat16):
        upstream = initialize_release(torch.nn.ModuleList(api.Attention(i, args) for i in roles))
        local = torch.nn.ModuleList(Attention(i, cfg) for i in roles)
        local.load_state_dict(upstream.state_dict())
        oracle = attention_step(upstream, api, length, device)
    return local, oracle
