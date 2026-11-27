"""Full-sequence Engram hashing and lookup, with the released bucket layout."""

from itertools import accumulate
from math import isqrt

import torch
from torch import nn
import torch.nn.functional as F

from .parallel import RowParallelEmbedding


def _compressed_ids(tokenizer):
    from tokenizers import Regex, normalizers

    single_space = "\ue000"
    normalize = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex("^ $"), single_space),
        normalizers.Strip(), normalizers.Replace(single_space, " "),
    ])
    vocabulary, ids = {}, []
    for i in range(len(tokenizer)):
        backend = tokenizer.backend_tokenizer
        text = backend.decode([i], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(i)
        else:
            key = normalize.normalize_str(text) or text
        ids.append(vocabulary.setdefault(key, len(vocabulary)))
    return ids, len(vocabulary)


def _prime_sizes(start, count):
    primes = []
    candidate = start
    while len(primes) < count:
        if candidate >= 2 and all(candidate % d for d in range(2, isqrt(candidate) + 1)):
            primes.append(candidate)
        candidate += 1
    return primes


class NgramHashState(nn.Module):
    def __init__(self, args, tokenizer=None):
        super().__init__()
        import numpy as np

        if args.identity_tokenizer:
            token_map, size = list(range(args.vocab_size)), args.vocab_size
        else:
            if tokenizer is None:
                raise ValueError("The released Engram tables require the checkpoint's fast tokenizer")
            token_map, size = _compressed_ids(tokenizer)
        if size != args.engram_compressed_vocab_size:
            raise ValueError(f"Engram compressed vocabulary mismatch: {size} vs {args.engram_compressed_vocab_size}")
        self.config = args
        self.pad = token_map[args.engram_pad_id]
        self.order = args.engram_max_ngram_size
        n_layers = len(args.engram_layer_ids)
        cols = (self.order - 1) * args.engram_n_heads
        sizes = _prime_sizes(args.engram_vocab_size, n_layers * cols)
        primes = torch.tensor(sizes, device="cpu").reshape(n_layers, self.order - 1, args.engram_n_heads)
        offset_rows, multiplier_rows = [], []
        for i, layer in enumerate(args.engram_layer_ids):
            group = sizes[i * cols:(i + 1) * cols]
            if sum(group) > args.engram_num_embeddings[i]:
                raise ValueError("Engram table has fewer rows than the hash bucket layout requires")
            offset_rows.append(list(accumulate([0] + group[:-1])))
            rng = np.random.default_rng(10007 * layer)
            bound = max(1, (np.iinfo(np.int64).max // size) // 2)
            multipliers = 2 * rng.integers(0, bound, self.order, dtype=np.int64) + 1
            multiplier_rows.append(multipliers.tolist())
        self.register_buffer("primes", primes, persistent=False)
        self.register_buffer("offsets", torch.tensor(offset_rows, device="cpu"), persistent=False)
        self.register_buffer("multipliers", torch.tensor(multiplier_rows, device="cpu"), persistent=False)
        self.register_buffer("token_map", torch.tensor(token_map, device="cpu"), persistent=False)

    def forward(self, ids, text_mask=None, seq=None):
        if seq is not None and seq.size > 1:
            # Compact token IDs are replicated. Prepend the n-gram history
            # before hashing so cross-shard boundaries see real predecessors.
            stop = min(seq.start, ids.size(1))
            start = max(0, stop - self.order + 1)
            ids = torch.cat((ids[:, start:stop], seq.slice(ids)), dim=1)
            if text_mask is not None:
                text_mask = torch.cat((text_mask[:, start:stop], seq.slice(text_mask, pad_value=False)), dim=1)
            return self._hash_sequence(ids, text_mask)[:, stop - start:]
        return self._hash_sequence(ids, text_mask)

    def _hash_sequence(self, ids, text_mask):
        chunk_size = self.config.block_chunk_size
        if ids.size(1) <= chunk_size:
            return self._hash(ids, text_mask)
        # Retain the preceding N-1 raw tokens and their image mask for each chunk.
        # Only the final bucket IDs need to span the entire sequence.
        shape = (*ids.shape, *self.offsets.shape)
        result = ids.new_empty(shape, dtype=self.offsets.dtype)
        for start in range(0, ids.size(1), chunk_size):
            stop = min(start + chunk_size, ids.size(1))
            left = max(0, start - self.order + 1)
            mask = None if text_mask is None else text_mask[:, left:stop]
            chunk = self._hash(ids[:, left:stop], mask)
            result[:, start:stop] = chunk[:, start - left:]
        return result

    def _hash(self, ids, text_mask):
        compressed = self.token_map[ids]
        history = F.pad(compressed, (self.order - 1, 0), value=self.pad)
        # Each window is current ID followed by increasingly distant predecessors.
        windows = history.unfold(1, self.order, 1).flip((-1,))
        if text_mask is not None:
            # An image position breaks the lookback, including all predecessors beyond it.
            valid = F.pad(text_mask, (self.order - 1, 0), value=False)
            valid = valid.unfold(1, self.order, 1).flip((-1,)).int().cumprod(-1).bool()
            windows = torch.where(valid, windows, self.pad)
        products = windows.unsqueeze(-2) * self.multipliers
        hashed = products[..., 0]
        columns = []
        for lag in range(1, self.order):
            hashed = torch.bitwise_xor(hashed, products[..., lag])
            columns.append(hashed.unsqueeze(-1).remainder(self.primes[:, lag - 1]))
        return torch.cat(columns, -1) + self.offsets


class Engram(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_hash_index = args.engram_layer_ids.index(layer_id)
        self.dim, self.hc_mult, self.eps = args.dim, args.hc_mult, args.norm_eps
        rows = args.engram_num_embeddings[self.layer_hash_index]
        self.embed = RowParallelEmbedding(rows, args.engram_head_dim)
        width = (args.engram_max_ngram_size - 1) * args.engram_n_heads * args.engram_head_dim
        self.wkv = nn.Linear(width, args.dim * (args.hc_mult + 1), bias=False)
        self.q_weight = nn.Parameter(torch.ones(args.hc_mult, args.dim))
        self.k_weight = nn.Parameter(torch.ones_like(self.q_weight))

    def forward(self, streams, hash_ids, text_mask=None):
        features = self.embed(hash_ids).flatten(-2)
        keys, value = self.wkv(features).split((self.dim * self.hc_mult, self.dim), dim=-1)
        keys = keys.unflatten(-1, (self.hc_mult, self.dim)).float()
        h = streams.float()
        rstd_h = torch.rsqrt(h.square().mean(-1) + self.eps)
        rstd_k = torch.rsqrt(keys.square().mean(-1) + self.eps)
        weight = self.q_weight.float() * self.k_weight.float()
        dots = (h * weight * keys).sum(-1) * (rstd_h * rstd_k) * self.dim ** -0.5
        gate = torch.copysign(dots.abs().clamp_min(1e-6).sqrt(), dots).sigmoid()
        if text_mask is not None:
            gate = gate.masked_fill(~text_mask.unsqueeze(-1), 0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(streams.dtype)
