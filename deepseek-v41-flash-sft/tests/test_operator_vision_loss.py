"""Independent equations for vision, masked language loss and the attention Q/DQ surrogate."""
from dataclasses import replace
import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from reference.attention_quant import attention_qdq
from reference.config import ModelArgs
from reference.model import Head, chunked_shifted_loss
from reference.train import shifted_loss
from reference.vision import (Aligner, ImageInput, PatchEmbed, ViT, VisionAttention, VisionBlock,
                              VisionMLP, merge_image_embeddings, rotary_angles, rotate)
from tests.operator_assertions import check_operator, operator_device, release_shapes


def vision_config():
    args = ModelArgs.tiny()
    if release_shapes():
        return replace(args, vision_dim=1024, vision_patch_size=14, vision_n_heads=16,
                       vision_inter_dim=2816, vision_downsample_ratio=3, dim=5120, vision_n_layers=1)
    return args


def spatial_cis(height, width, head_dim, theta, device):
    # Build the phase from the integer image coordinates instead of the production meshgrid.
    bands = [theta ** (-4 * i / head_dim) for i in range(head_dim // 4)]
    phase = [[[coord * band for coord in (row, col) for band in bands]]
             for row in range(height) for col in range(width)]
    angle = torch.tensor(phase, device=device, dtype=torch.float64)
    return torch.complex(angle.cos().float(), angle.sin().float())


def complex_rotate(x, cis):
    real, imag = x.float().tensor_split(2, dim=-1)
    rotated = torch.complex(real, imag) * cis
    return torch.cat((rotated.real, rotated.imag), -1).to(x.dtype)


def attention_oracle(module, x, cis):
    qkv = F.linear(x, module.wqkv.weight, module.wqkv.bias)
    q, k, v = (part.reshape(x.size(0), module.n_heads, -1) for part in qkv.chunk(3, -1))
    q, k = complex_rotate(q, cis), complex_rotate(k, cis)
    score = torch.einsum("ihd,jhd->hij", q.float(), k.float()) / math.sqrt(q.size(-1))
    values = torch.einsum("hij,jhd->ihd", score.softmax(-1), v.float()).to(v.dtype)
    return F.linear(values.flatten(1), module.wo.weight, module.wo.bias)


def mlp_oracle(module, x):
    gate, up = (F.linear(x, weight) for weight in module.w1.weight.chunk(2, 0))
    swish = (gate.float() * gate.float().sigmoid()).to(gate.dtype)
    return F.linear(swish * up, module.w2.weight)


def norm_oracle(x, norm):
    unit = F.rms_norm(x.float(), (x.size(-1),), eps=norm.eps)
    return (unit * norm.weight).to(x.dtype)


def block_oracle(module, x, cis):
    x = x + attention_oracle(module.attn, norm_oracle(x, module.norm1), cis)
    return x + mlp_oracle(module.mlp, norm_oracle(x, module.norm2))


def patch_oracle(module, pixels):
    # Contract the explicit RGB, patch row and patch column axes.
    weight = module.proj.weight.reshape(-1, *pixels.shape[1:])
    return torch.einsum("nchw,dchw->nd", pixels, weight) + module.proj.bias


def aligner_oracle(module, patches, height, width):
    groups = []
    zero = patches.new_zeros(patches.size(-1))
    for y in range(0, height, module.r):
        for x in range(0, width, module.r):
            cells = [patches[i * width + j] if i < height and j < width else zero
                     for i in range(y, y + module.r) for j in range(x, x + module.r)]
            groups.append(torch.stack(cells, dim=1).flatten())
    projected = F.linear(torch.stack(groups), module.w1.weight, module.w1.bias)
    a = projected.float()
    gelu = (0.5 * a * (1 + torch.erf(a / math.sqrt(2)))).to(projected.dtype)
    return F.linear(gelu, module.w2.weight, module.w2.bias)


def leaves(module, **inputs):
    return {**inputs, **dict(module.named_parameters())}


class VisionOperatorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(81)
        self.device = operator_device()
        self.cfg = vision_config()

    def test_patch_projection(self):
        cfg = self.cfg
        layer = PatchEmbed(cfg).to(self.device)
        pixels = torch.randn(6, 3, cfg.vision_patch_size, cfg.vision_patch_size,
                             device=self.device, requires_grad=True)
        check_operator(self, layer(pixels), patch_oracle(layer, pixels), leaves(layer, pixels=pixels))

    def test_bf16_patch_projection(self):
        cfg = self.cfg
        layer = PatchEmbed(cfg).to(device=self.device, dtype=torch.bfloat16)
        pixels = torch.randn(6, 3, cfg.vision_patch_size, cfg.vision_patch_size,
                             dtype=torch.bfloat16, device=self.device, requires_grad=True)
        # Reference the BF16 affine's single output rounding, including bias.
        projected = torch.addmm(layer.proj.bias.float(), pixels.flatten(1).float(), layer.proj.weight.float().T)
        check_operator(self, layer(pixels), projected.bfloat16(), leaves(layer, pixels=pixels))

    def test_spatial_rotary(self):
        d = self.cfg.vision_dim // self.cfg.vision_n_heads
        cos, sin = rotary_angles(2, 3, d, self.cfg.vision_rope_theta, self.device)
        cis = spatial_cis(2, 3, d, self.cfg.vision_rope_theta, self.device)
        torch.testing.assert_close(cos, cis.real, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sin, cis.imag, atol=1e-6, rtol=1e-6)
        x = torch.randn(6, 2, d, device=self.device, requires_grad=True)
        cos, sin = cos.detach().requires_grad_(), sin.detach().requires_grad_()
        check_operator(self, rotate(x, cos, sin), complex_rotate(x, torch.complex(cos, sin)),
                       {"x": x, "cos": cos, "sin": sin})

    def test_bidirectional_vision_attention(self):
        cfg = self.cfg
        layer = VisionAttention(cfg).to(self.device)
        x = torch.randn(6, cfg.vision_dim, device=self.device, requires_grad=True)
        cis = spatial_cis(2, 3, cfg.vision_dim // cfg.vision_n_heads, cfg.vision_rope_theta, self.device)
        check_operator(self, layer(x, cis.real, cis.imag), attention_oracle(layer, x, cis), leaves(layer, x=x))

    def test_swiglu_mlp(self):
        layer = VisionMLP(self.cfg).to(self.device)
        x = torch.randn(5, self.cfg.vision_dim, device=self.device, requires_grad=True)
        check_operator(self, layer(x), mlp_oracle(layer, x), leaves(layer, x=x))

    def test_prenorm_residual_block(self):
        cfg = self.cfg
        layer = VisionBlock(cfg).to(self.device)
        x = torch.randn(6, cfg.vision_dim, device=self.device, requires_grad=True)
        cis = spatial_cis(3, 2, cfg.vision_dim // cfg.vision_n_heads, cfg.vision_rope_theta, self.device)
        check_operator(self, layer(x, cis.real, cis.imag), block_oracle(layer, x, cis), leaves(layer, x=x))

    def test_vit(self):
        cfg = self.cfg
        tower = ViT(cfg).to(self.device)
        pixels = torch.randn(6, 3, cfg.vision_patch_size, cfg.vision_patch_size,
                             device=self.device, requires_grad=True)
        cis = spatial_cis(2, 3, cfg.vision_dim // cfg.vision_n_heads, cfg.vision_rope_theta, self.device)
        expected = patch_oracle(tower.patch_embed, pixels)
        for layer in tower.blocks:
            expected = block_oracle(layer, expected, cis)
        expected = norm_oracle(expected, tower.norm)
        check_operator(self, tower(pixels, 2, 3), expected, leaves(tower, pixels=pixels))

    def test_pixel_unshuffle_and_projector(self):
        cfg = self.cfg
        aligner = Aligner(cfg).to(self.device)
        height, width = cfg.vision_downsample_ratio + 1, cfg.vision_downsample_ratio + 2
        x = torch.randn(height * width, cfg.vision_dim, device=self.device, requires_grad=True)
        check_operator(self, aligner(x, height, width), aligner_oracle(aligner, x, height, width),
                       leaves(aligner, x=x))

    def test_image_slot_merge(self):
        # Test placement in isolation. Image encodings are independent input leaves.
        class PassThrough(nn.Module):
            def forward(self, x, height, width):
                return x

        model = nn.Module()
        model.args = self.cfg
        model.vision, model.aligner = PassThrough(), PassThrough()
        d = self.cfg.dim
        for name in ("image_start", "image_newline", "image_end"):
            setattr(model, name, nn.Parameter(torch.randn(d, device=self.device)))
        text = torch.randn(2, 11, d, device=self.device, requires_grad=True)
        image_a = torch.randn(2, d, device=self.device, requires_grad=True)
        image_b = torch.randn(1, d, device=self.device, requires_grad=True)
        ids = torch.zeros(2, 11, device=self.device, dtype=torch.long)
        ids[0, 1:6] = ids[0, 7:11] = model.args.image_token_id
        images = [[ImageInput.from_patches(1, image_a, 1, 2, 1),
                   ImageInput.from_patches(7, image_b, 1, 1, 1)], []]
        actual, mask = merge_image_embeddings(model, ids, text, images)
        self.assertTrue(torch.equal(mask, ids.eq(model.args.image_token_id)))
        s, n, e = model.image_start, model.image_newline, model.image_end
        row = torch.stack((text[0, 0], s, image_a[0], image_a[1], n, e, text[0, 6], s, image_b[0], n, e))
        expected = torch.stack((row, text[1]))
        # A position-specific objective distinguishes duplicate, missing and swapped rows in backward.
        probe = torch.linspace(-1, 1, actual.size(1), device=self.device)[None, :, None]
        check_operator(self, actual, expected, leaves(model, text=text, image_a=image_a, image_b=image_b),
                       loss_fn=lambda out: (out * probe).sum())


def quantized_oracle(x, fmt):
    fp4 = (0, .5, 1, 1.5, 2, 3, 4, 6)
    fp8 = [m * 2**-9 if e == 0 else (1 + m / 8) * 2 ** (e - 7)
           for e in range(16) for m in range(8) if (e, m) != (15, 7)]

    def nearest(value, table):
        # Equal-distance neighbors choose the value with an even encoded LSB.
        index = min(range(len(table)), key=lambda i: (abs(table[i] - abs(value)), i % 2))
        return math.copysign(table[index], value)

    block = 16 if fmt == "main_kv" else 32
    values = x.detach().bfloat16().cpu().float().tolist()
    result = []
    for start in range(0, len(values), block):
        group = values[start:start + block]
        peak = max(map(abs, group))
        if fmt == "main_kv":
            scale = nearest(max(2**-9, min(peak / 6, 448)), fp8)
        elif fmt == "index":
            scale = 2 ** math.ceil(math.log2(max(peak / 6, 2**-126)))
        else:
            scale = 2 ** math.ceil(math.log2(max(peak, 1e-4) / 448))
        codebook = fp8 if fmt == "fp8" else fp4
        result.extend(nearest(v / scale, codebook) * scale for v in group)
    return x.new_tensor(result).bfloat16().to(x.dtype)


class OutputOperatorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        self.device = operator_device()

    def test_attention_quantizer_values_and_straight_through(self):
        pattern = torch.tensor([0, .25, -.75, 1.25, -1.75, 2.5, -3.5, 5, -6, 0, .2, .35, .125, 0, 2, -2])
        for fmt in ("fp8", "index", "main_kv"):
            with self.subTest(format=fmt):
                x = torch.cat([pattern, 1.5 * pattern, 2 * pattern, .125 * pattern, pattern[:3]]).to(self.device)
                x = x.requires_grad_()
                reference = quantized_oracle(x, fmt)
                # Construct the surrogate independently: the forward target is fixed, dY/dX is identity.
                expected = (x - x.detach()) + reference
                probe = torch.linspace(-.9, 1.8, x.numel(), device=self.device)
                check_operator(self, attention_qdq(x, fmt), expected, {"input": x},
                               loss_fn=lambda y: (y * probe).sum())

    def test_vocabulary_head_and_shifted_assistant_loss(self):
        dim, vocab = (5120, 129280) if release_shapes() else (32, 73)
        head = Head(dim, vocab, bias=False, dtype=torch.float32, device=self.device)
        hidden = torch.randn(2, 6, dim, dtype=torch.bfloat16, device=self.device, requires_grad=True)
        logits = head(hidden)
        dense = hidden.float() @ head.weight.T
        params = leaves(head, hidden=hidden)
        # Use a nonuniform probe on vocabulary entries; leave the training loss to the next checks.
        probe = torch.arange(vocab, device=self.device).remainder(7).float() - 3
        check_operator(self, logits, dense, params, loss_fn=lambda value: (value * probe).mean())
        labels = torch.tensor([[0, -100, 3, 2, -100, vocab - 1], [1, 0, -100, -100, 4, 2]], device=self.device)
        rows, source = labels[:, 1:].ne(-100).nonzero(as_tuple=True)
        # Recreate each graph because check_operator differentiates both sides.
        def oracle():
            scores = (hidden.float() @ head.weight.T)[rows, source]
            correct = scores[torch.arange(rows.numel(), device=self.device), labels[rows, source + 1]]
            return (scores.logsumexp(-1) - correct).mean()

        for implementation in ("dense", "chunked"):
            with self.subTest(implementation=implementation):
                actual = (shifted_loss(head(hidden), labels) if implementation == "dense"
                          else chunked_shifted_loss(head, hidden, labels, chunk_size=2))
                check_operator(self, actual, oracle(), params)
