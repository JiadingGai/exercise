"""Trainable DeepSeek-ViT, pixel unshuffle, projector and image span insertion."""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .attention import RMSNorm


@dataclass
class ImageInput:
    """Accepts normalized, row-major patches in the released processor's format."""
    start: int
    patches: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    types: torch.Tensor

    @classmethod
    def from_patches(cls, start, patches, height, width, downsample_ratio):
        rows = (height + downsample_ratio - 1) // downsample_ratio
        cols = (width + downsample_ratio - 1) // downsample_ratio
        types = [0] + ([1] * cols + [2]) * rows + [3]
        return cls(start, patches, height, width, torch.tensor(types, dtype=torch.long))


def rotary_angles(height, width, head_dim, theta, device):
    # Each half of the split rotary vector encodes both vertical and horizontal position.
    axis_dim = head_dim // 2
    inv = theta ** (-torch.arange(0, axis_dim, 2, dtype=torch.float32, device=device) / axis_dim)
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    positions = torch.stack((y, x), dim=-1).reshape(-1, 2, 1)
    angles = (positions * inv).flatten(1).unsqueeze(1)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    left, right = x.float().chunk(2, -1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), -1).to(x.dtype)


class VisionAttention(nn.Module):
    def __init__(self, args):
        super().__init__()
        width = args.vision_dim
        self.n_heads = args.vision_n_heads
        self.wqkv = nn.Linear(width, 3 * width)
        self.wo = nn.Linear(width, width)

    def forward(self, x, cos, sin):
        q, k, v = self.wqkv(x).unflatten(-1, (3, self.n_heads, -1)).unbind(-3)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        output = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        return self.wo(output.transpose(0, 1).flatten(1))


class VisionMLP(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.w1 = nn.Linear(args.vision_dim, 2 * args.vision_inter_dim, bias=False)
        self.w2 = nn.Linear(args.vision_inter_dim, args.vision_dim, bias=False)

    def forward(self, x):
        gate, up = self.w1(x).chunk(2, -1)
        return self.w2(F.silu(gate) * up)


class VisionBlock(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.norm1 = RMSNorm(args.vision_dim, 1e-6)
        self.norm2 = RMSNorm(args.vision_dim, 1e-6)
        self.attn = VisionAttention(args)
        self.mlp = VisionMLP(args)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.proj = nn.Linear(3 * args.vision_patch_size**2, args.vision_dim)

    def forward(self, patches):
        return self.proj(patches.flatten(1))


class ViT(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.patch_embed = PatchEmbed(args)
        self.blocks = nn.ModuleList(VisionBlock(args) for _ in range(args.vision_n_layers))
        self.norm = RMSNorm(args.vision_dim, 1e-6)

    def validate_grid(self, patches, height, width):
        patch = self.args.vision_patch_size
        if height <= 0 or width <= 0 or patches.shape != (height * width, 3, patch, patch):
            raise ValueError("Image patches must follow the [height * width, 3, patch_size, patch_size] grid")

    def forward(self, patches, height, width):
        cfg = self.args
        self.validate_grid(patches, height, width)
        x = self.patch_embed(patches.to(self.patch_embed.proj.weight))
        cos, sin = rotary_angles(height, width, cfg.vision_dim // cfg.vision_n_heads, cfg.vision_rope_theta, x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class Aligner(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.r = args.vision_downsample_ratio
        self.w1 = nn.Linear(self.r**2 * args.vision_dim, args.dim)
        self.w2 = nn.Linear(args.dim, args.dim)

    def forward(self, patches, height, width):
        # unfold flattens each group channel-first, then row/column within that group.
        grid = patches.T.reshape(1, -1, height, width)
        grid = F.pad(grid, (0, -width % self.r, 0, -height % self.r))
        groups = F.unfold(grid, self.r, stride=self.r).squeeze(0).T
        return self.w2(F.gelu(self.w1(groups)))


def merge_image_embeddings(model, ids, text, images, start_pos=0):
    """Merge the image positions owned by this token shard. Return the global image mask."""
    if len(images) != ids.size(0):
        raise ValueError("Supply one list of image spans per batch row")
    local_stop = start_pos + text.size(1)
    masks, batch = [], []
    for row, spans in enumerate(images):
        mask = torch.zeros_like(ids[row], dtype=torch.bool)
        pieces = []
        previous_end = 0
        cursor = start_pos
        for span in spans or ():
            types = span.types.to(ids.device)
            start, end = span.start, span.start + types.numel()
            if types.ndim != 1 or start < previous_end or end > ids.size(1):
                raise ValueError("Image spans must be ordered, disjoint and inside the input sequence")
            if (ids[row, start:end] != model.args.image_token_id).any():
                raise ValueError("Every image span position must contain the configured image token ID")
            height, width = span.n_vit_h, span.n_vit_w
            mask[start:end] = True
            previous_end = end
            left, right = max(start, start_pos), min(end, local_stop)
            if left >= right and type(model.vision) is ViT and type(model.aligner) is Aligner:
                # Validate remote image spans on every rank before collectives.
                # The released projector's grid shape is known without evaluating it.
                model.vision.validate_grid(span.patches, height, width)
                r = model.aligner.r
                rows = ((height + r - 1) // r) * ((width + r - 1) // r)
            else:
                # A spanning image is encoded on each intersecting rank. Each rank
                # consumes disjoint slots; CP weight-gradient summation joins them.
                encoded = model.aligner(model.vision(span.patches, height, width), height, width)
                rows = encoded.size(0)
            if (types < 0).any() or (types > 3).any() or torch.count_nonzero(types == 1) != rows:
                raise ValueError("Image token types do not match the projected patch grid")
            if left >= right:
                continue
            # Use a single differentiable gather from the markers and projected grid.
            table = torch.cat((model.image_start[None], model.image_newline[None], model.image_end[None],
                               encoded.to(text.dtype)), 0)
            grid_index = 2 + (types == 1).long().cumsum(0)
            indices = torch.where(types == 1, grid_index, torch.where(types == 0, 0, types - 1))
            pieces.extend((text[row, cursor - start_pos:left - start_pos],
                           table[indices[left - start:right - start]].to(text.dtype)))
            cursor = right
        pieces.append(text[row, cursor - start_pos:])
        batch.append(torch.cat(pieces))
        masks.append(mask)
    return torch.stack(batch), torch.stack(masks)
