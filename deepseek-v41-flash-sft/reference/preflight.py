"""Estimate per-rank model storage for the released config before loading the checkpoint."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import torch

from .config import ModelArgs
from .context_parallel import SequenceShard
from .model import Transformer
from .parallel import is_sharded_parameter


def estimate(cfg, world, dtype, optimizer, cpu_offload=False, include_vision=False):
    if world < 1 or cfg.n_routed_experts % world:
        raise ValueError("The model-parallel world size must divide the number of routed experts")
    # Hash metadata depends on the tokenizer, but has no trainable weights. A dummy
    # token map permits config-only planning before downloading the tokenizer or shards.
    shape_cfg = replace(cfg, identity_tokenizer=True, engram_compressed_vocab_size=cfg.vocab_size)
    saved = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            model = Transformer(shape_cfg, include_vision=include_vision)
    finally:
        torch.set_default_dtype(saved)
    weights, gradients, total_params = 0, 0, 0
    host_weights, host_grad_capacity, host_sparse_tables = 0, 0, 0
    for name, p in model.named_parameters():
        count = p.numel()
        total_params += count
        if ".ffn.experts." in name:
            expert_id = int(name.split(".ffn.experts.")[1].split(".")[0])
            if expert_id >= cfg.n_routed_experts // world:
                continue
        elif name.endswith(".engram.embed.weight"):
            count = ((p.shape[0] + world - 1) // world) * p.shape[1]
        size = count * p.element_size()
        weights += size
        if cpu_offload and is_sharded_parameter(name):
            host_weights += size
            if p.requires_grad:
                if name.endswith(".engram.embed.weight") and optimizer == "sgd":
                    host_sparse_tables += size
                else:
                    host_grad_capacity += size
        if p.requires_grad:
            gradients += size
    moments = 2 * gradients if optimizer == "adamw" else 0
    result = {"parameters_global": total_params, "weights_GiB": weights / 2**30,
            "dense_grad_capacity_GiB": gradients / 2**30,
            "optimizer_capacity_GiB": moments / 2**30,
            "weights_grad_optimizer_GiB": (weights + gradients + moments) / 2**30,
            "checkpoint_capacity_GiB_all_ranks": (weights + moments) * world / 2**30}
    if cpu_offload:
        # All ranks build/load the CPU model before moving replicated weights
        # to the GPU. Exclude batch-dependent sparse SGD gradients from capacity.
        device_grad = gradients - host_grad_capacity - host_sparse_tables
        device_weights = weights - host_weights
        factor = 3 if optimizer == "adamw" else 1  # gradient plus two moments
        host_training = host_weights + factor * host_grad_capacity
        result.update(
            cpu_load_weights_per_rank_GiB=weights / 2**30,
            cpu_resident_weights_per_rank_GiB=host_weights / 2**30,
            cpu_grad_and_optimizer_capacity_per_rank_GiB=factor * host_grad_capacity / 2**30,
            cpu_training_capacity_per_rank_GiB=host_training / 2**30,
            gpu_resident_weights_per_rank_GiB=device_weights / 2**30,
            gpu_grad_and_optimizer_capacity_per_rank_GiB=factor * device_grad / 2**30,
            gpu_training_capacity_per_rank_GiB=(device_weights + factor * device_grad) / 2**30,
            cpu_sparse_engram_gradient=(host_sparse_tables > 0),
        )
    return result


def sequence_sizes(cfg, length, dtype, loss_chunk_size, context_parallel_size=1):
    """Single-sequence logical tensor sizes. Lifetimes overlap differently in backward."""
    if not 2 <= length <= cfg.max_seq_len:
        raise ValueError(f"Sequence length must be between 2 and {cfg.max_seq_len}")
    item = dtype.itemsize
    gib = 2**30
    local = SequenceShard.padded_local_length(length, context_parallel_size)
    hidden = local * cfg.dim * item / gib
    residual = hidden * cfg.hc_mult
    ckpt = cfg.checkpoint_layers
    groups = math.ceil(cfg.n_layers / ckpt) if ckpt and local > cfg.block_chunk_size else 0
    # The first checkpoint input broadcasts the embedding across the streams.
    # Intermediate group inputs have independently populated residual streams.
    boundaries = hidden + (groups - 1) * residual if groups else 0
    return {
        "tokens": length,
        "local_token_slots": local,
        "ratio1_replicated_main_and_index_k_GiB": length * (cfg.head_dim + cfg.index_head_dim) * item / gib,
        "one_hidden_tensor_GiB": hidden,
        "one_four_stream_residual_GiB": residual,
        "group_input_hidden_and_residuals_GiB": boundaries,
        "one_ratio1_global_topk_index_tensor_GiB": 4 * local * min(length, cfg.index_topk) / gib,
        "one_candidate_block_id_tensor_GiB": 4 * local * min(cfg.candidate_topk_blocks,
                                                               math.ceil(length / cfg.candidate_block_size)) / gib,
        "one_ratio1_indexer_score_tile_GiB": 4 * length * min(local, cfg.attention_query_chunk_size) / gib,
        "one_fp32_vocab_logit_tile_GiB": 4 * min(local, length - 1, loss_chunk_size) * cfg.vocab_size / gib,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path, help="Directory containing config.json")
    p.add_argument("--world-size", required=True, type=int)
    p.add_argument("--context-parallel-size", default=1, type=int)
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    p.add_argument("--seq-len", type=int, help="Include long-sequence tensor sizes for a batch of one")
    p.add_argument("--checkpoint-layers", type=int, default=ModelArgs.checkpoint_layers)
    p.add_argument("--attention-query-chunk-size", type=int, default=ModelArgs.attention_query_chunk_size)
    p.add_argument("--block-chunk-size", type=int, default=ModelArgs.block_chunk_size)
    p.add_argument("--loss-chunk-size", type=int, default=128)
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="sgd")
    p.add_argument("--device-gib", type=float, help="Usable per-rank device memory, in GiB")
    p.add_argument("--cpu-offload", action="store_true", help="Place routed experts and Engram tables on host")
    p.add_argument("--include-vision", action="store_true", help="Include the ViT, projector and image delimiters")
    p.add_argument("--host-gib", type=float, help="Usable host RAM share per rank, in GiB, with --cpu-offload")
    a = p.parse_args()
    if a.host_gib is not None and (not a.cpu_offload or a.host_gib <= 0):
        p.error("--host-gib requires --cpu-offload and a positive per-rank capacity")
    if a.device_gib is not None and a.device_gib <= 0:
        p.error("--device-gib must be positive")
    cfg = ModelArgs.from_hf(json.loads((a.checkpoint / "config.json").read_text()))
    if min(a.loss_chunk_size, a.attention_query_chunk_size, a.block_chunk_size) < 1 or a.checkpoint_layers < 0:
        p.error("Chunk sizes must be positive and checkpoint-layers must be nonnegative")
    cfg = replace(cfg, checkpoint_layers=a.checkpoint_layers, attention_query_chunk_size=a.attention_query_chunk_size,
                  block_chunk_size=a.block_chunk_size)
    if a.context_parallel_size < 1 or a.world_size < 1 or a.world_size % a.context_parallel_size:
        p.error("Positive context-parallel-size must divide world-size")
    ep_size = a.world_size // a.context_parallel_size
    values = estimate(cfg, ep_size, getattr(torch, a.dtype), a.optimizer, a.cpu_offload, a.include_vision)
    values.update(context_parallel_size=a.context_parallel_size, expert_parallel_size=ep_size)
    group_inputs = 0
    if a.seq_len is not None:
        try:
            sequence = sequence_sizes(cfg, a.seq_len, getattr(torch, a.dtype), a.loss_chunk_size, a.context_parallel_size)
        except ValueError as exc:
            p.error(str(exc))
        values["single_sequence_per_rank"] = sequence
        group_inputs = sequence["group_input_hidden_and_residuals_GiB"]
    print(json.dumps(values, indent=2))
    print("Rank 0, dense gradients and fully initialized optimizer state. "
          "Additional memory required for activations, temporary buffers and collectives.")
    if a.cpu_offload:
        print("Host estimates are per rank. Multiply by local rank count for a shared host. "
              "CPU training capacity excludes saved activations, CPU copies of saved GPU weights, "
              "sparse SGD row gradients and CPU/GPU temporaries. Host loading initially holds all rank-local weights.")
        if a.host_gib and max(values["cpu_load_weights_per_rank_GiB"],
                              values["cpu_training_capacity_per_rank_GiB"],
                              values["cpu_resident_weights_per_rank_GiB"] + group_inputs) >= a.host_gib:
            p.exit(3, "Insufficient host capacity per rank for loading, training state, or checkpoint inputs.\n")
        if a.device_gib and values["gpu_training_capacity_per_rank_GiB"] >= a.device_gib:
            p.exit(3, "Insufficient device capacity for resident training state with host offload.\n")
        return
    if a.device_gib and values["weights_GiB"] >= a.device_gib:
        p.exit(2, "Weights alone exceed the specified device capacity.\n")
    if a.device_gib and values["weights_grad_optimizer_GiB"] >= a.device_gib:
        p.exit(3, "Insufficient capacity for all dense gradients and optimizer state.\n")
    if a.device_gib and values["weights_GiB"] + group_inputs >= a.device_gib:
        p.exit(3, "Insufficient device capacity for weights and group checkpoint inputs.\n")


if __name__ == "__main__":
    main()
