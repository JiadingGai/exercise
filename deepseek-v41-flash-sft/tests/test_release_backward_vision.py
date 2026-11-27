"""Run DeepSeek's own vision, vocabulary and floating Linear forwards with two backwards."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from reference.config import ModelArgs
from reference.release_training import initialize_release, load_release, release_args
from reference.train import shifted_loss
from tests.operator_assertions import operator_device, release_shapes
from tests.release_assertions import check_release_backward, release_path


class ReleaseVisionBackward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release, cls.vision, _ = load_release(release_path())

    def setUp(self):
        self.device = operator_device()
        cfg = ModelArgs.tiny()
        if release_shapes():
            cfg.vision_patch_size, cfg.vision_dim, cfg.vision_n_heads = 14, 1024, 16
            cfg.vision_inter_dim, cfg.vision_downsample_ratio = 2816, 3
            cfg.vision_n_layers, cfg.dim, cfg.vocab_size = 1, 5120, 129280
        self.args = release_args(self.release, cfg)
        torch.manual_seed(719)

    def module(self, cls, *args, **kwargs):
        with self.release.set_dtype(torch.bfloat16), torch.device(self.device):
            module = cls(*args, **kwargs)
        return initialize_release(module, self.device, torch.bfloat16)

    def rand(self, *shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=self.device, requires_grad=True)

    def check_module(self, module, operands, args_for_forward, loss_fn=None):
        names = list(dict(module.named_parameters()))
        count = len(operands)
        leaves = {**operands, **dict(module.named_parameters())}

        def forward(*flat):
            args = args_for_forward(*flat[:count])
            with torch.device(self.device):
                return torch.func.functional_call(module, dict(zip(names, flat[count:], strict=True)), args)

        check_release_backward(self, forward, leaves, loss_fn=loss_fn)

    def test_patch_embedding(self):
        cfg = self.args
        mod = self.module(self.vision.PatchEmbed, cfg)
        self.check_module(mod, {"pixels": self.rand(6, 3, cfg.vision_patch_size, cfg.vision_patch_size)},
                          lambda pixels: (pixels,))

    def test_spatial_rope(self):
        d = self.args.vision_dim // self.args.vision_n_heads
        with torch.device(self.device):
            cos, sin = self.vision.get_vision_cos_sin(2, 3, d // 2, self.args.vision_rope_theta)
        check_release_backward(self, self.vision.apply_rotary,
                               {"x": self.rand(6, 2, d), "cos": cos.requires_grad_(), "sin": sin.requires_grad_()})

    def test_vision_attention_and_block(self):
        cfg = self.args
        with torch.device(self.device):
            cos, sin = self.vision.get_vision_cos_sin(2, 3, cfg.vision_dim // cfg.vision_n_heads // 2,
                                                       cfg.vision_rope_theta)
        for cls in (self.vision.Attention, self.vision.Block):
            with self.subTest(layer=cls.__name__):
                mod = self.module(cls, cfg)
                self.check_module(mod, {"x": self.rand(6, cfg.vision_dim)}, lambda x: (x, cos, sin))

    def test_vision_mlp(self):
        mod = self.module(self.vision.MLP, self.args)
        self.check_module(mod, {"x": self.rand(6, self.args.vision_dim)}, lambda x: (x,))

    def test_vision_tower(self):
        cfg = self.args
        tower = self.module(self.vision.ViT, cfg)
        self.check_module(tower, {"pixels": self.rand(6, 3, cfg.vision_patch_size, cfg.vision_patch_size)},
                          lambda pixels: (pixels, 2, 3))

    def test_vision_projector(self):
        cfg = self.args
        mod = self.module(self.vision.Aligner, cfg)
        height, width = cfg.vision_downsample_ratio + 1, cfg.vision_downsample_ratio + 2
        self.check_module(mod, {"patches": self.rand(height * width, cfg.vision_dim)},
                          lambda patches: (patches, height, width))

    def test_release_merge_image_embeddings(self):
        cfg = self.args
        release = self.release
        vision = self.vision
        r = cfg.vision_downsample_ratio
        types = torch.tensor([release.IMAGE_START, release.IMAGE, release.IMAGE_NEW_LINE, release.IMAGE_END],
                             device=self.device)

        class Merge(nn.Module):
            encode_image = release.Transformer.encode_image

            def __init__(self):
                super().__init__()
                self.vision = vision.ViT(cfg)
                self.aligner = vision.Aligner(cfg)
                for name in ("image_start", "image_newline", "image_end"):
                    setattr(self, name, nn.Parameter(torch.empty(cfg.dim)))

            def forward(self, pixels, text):
                img = SimpleNamespace(start=1, patches=pixels, n_vit_h=r, n_vit_w=r, types=types)
                result = text.clone()
                release.Transformer.merge_image_embeddings(self, [[img]], result)
                return result

        model = self.module(Merge)
        self.check_module(model, {"patches": self.rand(r*r, 3, cfg.vision_patch_size, cfg.vision_patch_size),
                                  "text": self.rand(1, 6, cfg.dim)}, lambda pixels, text: (pixels, text))

    def test_release_bf16_linear_projection(self):
        # One FP8-checkpoint attention projection and one FP4-checkpoint expert
        # projection after loading dequantized BF16 trainable weights.
        for name, output_width in (("attn.wq_a", 1280), ("ffn.experts.0.w1", 2304)):
            with self.subTest(projection=name):
                k, n = (5120, output_width) if release_shapes() else (32, 16)
                mod = self.module(self.release.Linear, k, n, dtype=torch.bfloat16)
                self.check_module(mod, {"x": self.rand(2, 3, k)}, lambda x: (x,))

    def test_prediction_head_and_masked_next_token_loss(self):
        cfg = self.args
        mod = self.module(self.release.ParallelHead, cfg.vocab_size, cfg.dim)
        labels = torch.tensor([[0, -100, 3, 2, -100, cfg.vocab_size - 1]], device=self.device)
        self.check_module(mod, {"hidden": self.rand(1, 6, cfg.dim)}, lambda h: (h, True),
                          loss_fn=lambda logits: shifted_loss(logits, labels))
