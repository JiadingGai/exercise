"""Configuration for the differentiable DeepSeek-V4.1-Flash language backbone."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelArgs:
    # Default is a tiny CPU fixture with all three CSA2 modes and Engram.
    vocab_size: int = 128
    dim: int = 32
    moe_inter_dim: int = 24
    n_layers: int = 5
    n_heads: int = 4
    n_shared_experts: int = 1
    n_routed_experts: int = 4
    n_activated_experts: int = 2
    score_func: str = "sqrtsoftplus"
    gate_temp: float = 1.0
    route_scale: float = 1.5
    norm_topk_prob: bool = True
    swiglu_limit: float = 10.0
    q_lora_rank: int = 16
    head_dim: int = 8
    attention_qdq: bool = False
    attention_query_chunk_size: int = 128
    index_key_chunk_size: int = 1024
    block_chunk_size: int = 1024
    checkpoint_layers: int = 4
    rope_head_dim: int = 4
    o_groups: int = 2
    o_lora_rank: int = 8
    window_size: int = 4
    norm_eps: float = 1e-20
    compress_ratios: tuple = (0, 2, 1, 1, 1)
    kv_source_layers: tuple = (1, 2)
    index_source_layers: tuple = (1, 2, 3)
    candidate_source_layer: int = 2
    candidate_block_size: int = 2
    candidate_topk_blocks: int = 2
    index_head_dim: int = 8
    index_n_heads: int = 2
    index_topk: int = 2
    max_seq_len: int = 512
    original_seq_len: int = 0
    compress_rope_theta: float = 160000.0
    rope_theta: float = 10000.0
    rope_factor: float = 16.0
    beta_slow: float = 1.0
    beta_fast: float = 32.0
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_sinkhorn_iters: int = 20
    engram_layer_ids: tuple = (1,)
    engram_vocab_size: int = 7
    engram_num_embeddings: tuple = (48,)
    engram_max_ngram_size: int = 3
    engram_n_heads: int = 2
    engram_head_dim: int = 4
    engram_compressed_vocab_size: int = 128
    engram_pad_id: int = 2
    # Only the tiny random fixture has an identity tokenizer.
    identity_tokenizer: bool = True
    vision_enabled: bool = False
    vision_patch_size: int = 2
    vision_dim: int = 16
    vision_inter_dim: int = 24
    vision_n_layers: int = 1
    vision_n_heads: int = 2
    vision_rope_theta: float = 10000
    vision_downsample_ratio: int = 2
    vision_max_n_token: int = 64
    vision_min_pixels: int = 0
    vision_max_wh_ratio: float | None = None
    image_token_id: int = 127
    # Reference SFT objective coefficient; zero selects language cross-entropy alone.
    indexer_loss_weight: float = 1.0

    @classmethod
    def tiny(cls, width=None):
        width = cls.dim if width is None else width
        if width < cls.dim or width % cls.dim:
            raise ValueError(f"Tiny width must be a positive multiple of {cls.dim}")
        scale = width // cls.dim
        return cls(
            dim=width,
            moe_inter_dim=cls.moe_inter_dim * scale,
            q_lora_rank=cls.q_lora_rank * scale,
            head_dim=cls.head_dim * scale,
            rope_head_dim=cls.rope_head_dim * scale,
            o_lora_rank=cls.o_lora_rank * scale,
            index_head_dim=cls.index_head_dim * scale,
            engram_head_dim=cls.engram_head_dim * scale,
        )

    @classmethod
    def from_hf(cls, config):
        """Read the released config.json as a dict. MTP config tail is excluded."""
        t = config.get("text_config", config)
        if t.get("num_key_value_heads", 1) != 1:
            raise ValueError("Expected one shared KV head")
        aliases = {
            "dim": "hidden_size", "moe_inter_dim": "moe_intermediate_size",
            "n_layers": "num_hidden_layers", "n_heads": "num_attention_heads",
            "n_activated_experts": "num_experts_per_tok", "score_func": "scoring_func",
            "route_scale": "routed_scaling_factor", "rope_head_dim": "qk_rope_head_dim",
            "norm_eps": "rms_norm_eps", "window_size": "sliding_window",
            "kv_source_layers": "kv_source_layer_ids", "index_source_layers": "index_source_layer_ids",
            "candidate_source_layer": "candidate_source_layer_id", "max_seq_len": "max_position_embeddings",
            "engram_pad_id": "engram_pad_token_id",
        }
        # Read model dimensions strictly: a missing key must never fall back to fixture dimensions.
        fields = ("vocab_size dim moe_inter_dim n_layers n_heads n_shared_experts n_routed_experts "
                  "n_activated_experts score_func route_scale norm_topk_prob swiglu_limit q_lora_rank "
                  "head_dim rope_head_dim o_groups o_lora_rank window_size norm_eps compress_ratios "
                  "kv_source_layers index_source_layers candidate_source_layer candidate_topk_blocks "
                  "candidate_block_size index_head_dim index_n_heads index_topk max_seq_len "
                  "compress_rope_theta rope_theta hc_mult hc_eps hc_sinkhorn_iters engram_layer_ids "
                  "engram_vocab_size engram_num_embeddings engram_max_ngram_size engram_n_heads "
                  "engram_head_dim engram_compressed_vocab_size engram_pad_id").split()
        values = {k: t[aliases.get(k, k)] for k in fields}
        values["compress_ratios"] = values["compress_ratios"][:values["n_layers"]]
        for k, v in values.items():
            if isinstance(v, list):
                values[k] = tuple(v)
        if "vision_config" in config:
            v = config["vision_config"]
            values.update(vision_patch_size=v["patch_size"], vision_dim=v["hidden_size"],
                          vision_inter_dim=v["intermediate_size"], vision_n_layers=v["num_hidden_layers"],
                          vision_n_heads=v["num_attention_heads"], vision_rope_theta=v["rope_theta"],
                          vision_downsample_ratio=v["downsample_ratio"], vision_max_n_token=v["max_image_tokens"],
                          vision_min_pixels=v["min_pixels"], vision_max_wh_ratio=v.get("max_wh_ratio"),
                          image_token_id=config["image_token_id"])
        rope = t["rope_scaling"]
        if rope["rope_type"] != "yarn":
            raise ValueError("Expected YaRN RoPE")
        return cls(**values, original_seq_len=rope["original_max_position_embeddings"],
                   rope_factor=rope["factor"], beta_fast=rope["beta_fast"], beta_slow=rope["beta_slow"],
                   gate_temp=t.get("gate_temp", 1.0), identity_tokenizer=False,
                   vision_enabled="vision_config" in config)
