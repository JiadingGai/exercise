"""Reduced complete DeepSeek SFT forward with masked loss and two backward implementations."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from reference.config import ModelArgs
from reference.release_training import fresh_prefill, initialize_release, load_release, release_args
from tests.operator_assertions import operator_device
from tests.release_assertions import check_release_backward, release_path


class ReleaseEndToEndBackward(unittest.TestCase):
    def test_multimodal_masked_sft_step(self):
        # Always reduced width. Individual operator tests cover the 5120-wide
        # fixture, while this one runs the complete released model composition.
        device = operator_device()
        torch.manual_seed(187)
        api, _, _ = load_release(release_path())
        cfg = replace(ModelArgs.tiny(), engram_head_dim=32, vision_enabled=True)
        words = ["<unk>"] + [f"piece{i}" for i in range(1, cfg.vocab_size)]
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
            models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>")))
        ids = torch.tensor([[3, 127, 127, 127, 127, 6, 7, 8, 9]], device=device)
        labels = torch.tensor([[-100, -100, -100, -100, -100, -100, -100, 8, 9]], device=device)
        types = torch.tensor([api.IMAGE_START, api.IMAGE, api.IMAGE_NEW_LINE, api.IMAGE_END], device=device)
        token_types = torch.full_like(ids, -1)
        token_types[0, 1:5] = types
        args = release_args(api, cfg, max_seq_len=ids.size(1))
        with api.set_dtype(torch.bfloat16), torch.device(device):
            model = initialize_release(api.Transformer(args, tokenizer))
        # Transformer.forward uses the generation head's default (last position).
        # Its released full_logits argument requests the teacher-forced sequence.
        model.head.register_forward_pre_hook(lambda _head, inputs: (inputs[0], True))
        patches = torch.randn(4, 3, cfg.vision_patch_size, cfg.vision_patch_size, device=device,
                              dtype=torch.bfloat16, requires_grad=True)
        names = tuple(dict(model.named_parameters()))
        leaves = {"image.patches": patches, **dict(model.named_parameters())}
        confirmed = set()
        probes = ("embed.weight", "layers.1.engram.embed.weight", "layers.2.attn.compressor.wkv.weight",
                  "vision.patch_embed.proj.weight", "aligner.w1.weight", "head.weight")

        def forward(pixels, *params):
            binding = dict(zip(names, params, strict=True))
            if torch.is_grad_enabled():
                def observe(name):
                    def record(g):
                        if bool(g.detach().abs().amax() > 0):
                            confirmed.add(name)
                    return record
                for name in probes:
                    binding[name].register_hook(observe(name))
            with torch.device(device):
                fresh_prefill(api, [model])
                image = SimpleNamespace(start=1, types=types, patches=pixels, n_vit_h=2, n_vit_w=2)
                _, logits, _ = torch.func.functional_call(
                    model, binding, (ids, 0), {"images": [[image]], "token_types": token_types})
                self.assertEqual(logits.shape, (*ids.shape, cfg.vocab_size))
                return logits

        def loss(logits):
            return F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, 1:].reshape(-1),
                                   ignore_index=-100)

        check_release_backward(self, forward, leaves, loss_fn=loss)
        self.assertEqual(confirmed, set(probes))
