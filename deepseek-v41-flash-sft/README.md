# DeepSeek-V4.1-Flash SFT runbook

Run commands from `deepseek-v41-flash-sft/`. Use Python 3.12 and the PyTorch 2.11 build for your CPU or CUDA host.

## Run on CPU

```bash
python -m pip install -r requirements.txt
scripts/checkout-upstream.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
python -m reference.train --tiny --steps 2 --output runs/tiny
python -m reference.upstream_cpu --release work/DeepSeek-V4.1-Flash --check-gradients
```

`checkout-upstream.sh` retrieves the pinned source without model weights. Set `DSV41_TEST_512K=1` for the long CPU regression. [Image SFT runbook](docs/multimodal.md)

## Tiny SFT on UltraChat

### Train the tiny-model BPE tokenizer

Fit an 8,192-token byte-level BPE vocabulary on the first 30,000 conversations. Hugging Face `tokenizers` fits BPE, and DeepSeek’s encoder formats chats. Use `--source-jsonl /path/to/train_0.jsonl` for a local raw shard. [OpenBMB UltraChat](https://huggingface.co/datasets/openbmb/UltraChat)

```bash
RAYON_NUM_THREADS=2 python -m reference.prepare_tiny_ultrachat \
  --encoder work/DeepSeek-V4.1-Flash/encoding/encoding.py --tokenizer-only --vocab-size 8192 \
  --tokenizer-train-rows 30000 --output runs/ultrachat-tokenizer-8192
```

### Run tiny SFT with the saved tokenizer

Use the saved `tokenizer.json` to regenerate the token IDs and assistant labels. The preparation manifest records the tokenizer hash. Choose a fresh output directory and point `--encoder` at your upstream checkout's `encoding/encoding.py`.
`--limit` counts rows with a surviving assistant target. `--max-length` caps the full formatted conversation, including prompt and reply tokens.

```bash
python -m reference.prepare_tiny_ultrachat --encoder work/DeepSeek-V4.1-Flash/encoding/encoding.py \
  --tokenizer runs/ultrachat-tokenizer-8192/tokenizer.json \
  --limit 500000 --max-length 512 --output runs/ultrachat-500k-v8192
OMP_NUM_THREADS=1 python -m reference.train --tiny --tiny-width 64 --tiny-vocab-size 8192 \
  --data runs/ultrachat-500k-v8192/train.jsonl --device cpu --dtype bfloat16 \
  --optimizer adamw --lr 0.001 --max-seq-len 512 --attention-query-chunk-size 128 \
  --steps 500000 --save-every 0 --output runs/ultrachat-500k-sft-w64-v8192
```

The trainer uses one optimizer step per conversation and repeats the file in order when `--steps` exceeds the row count. `--save-every 0` disables checkpoint writes.

## Full-checkpoint SFT on H200

Point `CKPT` at the full snapshot with its config, tokenizer, chat encoder, safetensors index, and weight shards. Pass usable per-rank `--host-gib` and `--device-gib` to preflight. [Released model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6)

```bash
export CKPT=/shared/models/DeepSeek-V4.1-Flash
python -m reference.checkpoint_schema --checkpoint "$CKPT" --include-vision
python -m reference.preflight --checkpoint "$CKPT" --world-size 8 --dtype bfloat16 --optimizer sgd --cpu-offload
python -m reference.data --checkpoint "$CKPT" --split train_sft --limit 128 --max-length 256 --output runs/train.jsonl
python -m reference.data --checkpoint "$CKPT" --split test_sft --limit 16 --max-length 256 --output runs/eval.jsonl
python -m reference.train --tiny --device cuda --dtype bfloat16 --steps 1 --output runs/h200-tiny
torchrun --standalone --nproc-per-node=8 -m reference.train \
  --checkpoint "$CKPT" --device cuda --dtype bfloat16 --cpu-offload --optimizer sgd --lr 0.001 \
  --data runs/train.jsonl --eval-data runs/eval.jsonl --steps 1 --output runs/h200
```

For custom data, pass raw `messages` records to `reference.data --source-jsonl`, or pass prepared rows such as `{"input_ids":[1,5,8],"labels":[-100,-100,8]}` to `reference.train --data`. Keep labels unshifted and mask ignored targets with `-100`. Omit `--limit` in `reference.data` to prepare the full train and test splits.
The trainer logs `loss = ce + weight × indexer_kl`. The project default is `--indexer-loss-weight 1`. Use `--indexer-loss-weight 0` for CE-only training or to resume a checkpoint created before indexer training. Evaluation reports next-token CE. [Indexer objective and gradients](docs/kernel-backward.md#csa2-indexer-training)

To resume, keep the same data, model configuration, seed, precision, optimizer, learning rate, and parallel layout. Add `--resume runs/h200/step-00000001` and increase `--steps` to the new total.

## 512K context parallel

Use a shared filesystem and four eight-GPU nodes (CP=4, EP=8). Export `CKPT` and use a unique `NODE_RANK` (0–3) and the same `MASTER_ADDR` on each node. World size must divide evenly by CP, and EP (world size / CP) must divide 384.
Prepare data once and check that it has the intended length and supervised targets. Launch `torchrun` on each node.

```bash
python -m reference.data --checkpoint "$CKPT" --source-jsonl long-conversations.jsonl \
  --max-length 524288 --output runs/long.jsonl
python -m reference.preflight --checkpoint "$CKPT" --world-size 32 --context-parallel-size 4 \
  --dtype bfloat16 --seq-len 524288 --checkpoint-layers 4 --cpu-offload
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 -m reference.train \
  --checkpoint "$CKPT" --data runs/long.jsonl --device cuda --dtype bfloat16 --cpu-offload \
  --context-parallel-size 4 --max-seq-len 524288 --checkpoint-layers 4 \
  --attention-query-chunk-size 128 --index-key-chunk-size 1024 --block-chunk-size 1024 \
  --loss-chunk-size 128 --steps 1 --output runs/sft-512k
```

Full-checkpoint 512K execution, CUDA/NCCL behavior, and GPU memory peaks still need cluster validation.

## Compare another implementation

Use the same example, weights, precision, and parallel layout for both captures. Use default floating attention for BF16 parity. The adapter receives the initialized reference model and returns a model whose standard forward emits full logits.

```bash
python -m reference.parity capture --tiny --output runs/reference \
  --activation 'layers.?' --grad 'layers.*.attn.compressor.wkv.weight'
python -m reference.parity capture --tiny --output runs/candidate --adapter my_adapter:build \
  --activation 'layers.?' --grad 'layers.*.attn.compressor.wkv.weight'
python -m reference.parity compare --expected runs/reference --actual runs/candidate --atol 1e-5 --rtol 1e-4
```

Capture a short full-checkpoint row before training. Budget extra host RAM for the dense Engram gradients in capture mode.

```bash
torchrun --standalone --nproc-per-node=8 -m reference.parity capture \
  --checkpoint "$CKPT" --data runs/train.jsonl --row 0 --device cuda --dtype bfloat16 \
  --cpu-offload --grad layers.20.attn.compressor.wkv.weight --output runs/h200-reference
```

Repeat with `--adapter my_adapter:build` and a fresh output directory. Use at least 1,026 tokens to exercise more than 512 ratio-2 KV rows.
For long captures, pass `--logit-position 0 --logit-position -2` on both sides. A CP or sampled-logit adapter supplies `forward_hidden` and `head` with the matching local layout. [Released logits check](docs/release-logits.md)

## Backward checks

```bash
OMP_NUM_THREADS=1 python -m unittest -v tests.test_context_parallel_layers
DSV41_OPERATOR_DEVICE=cuda DSV41_OPERATOR_RELEASE_SHAPES=1 \
  python -m unittest discover -s tests -p 'test_release_backward_*.py' -v
DSV41_OPERATOR_RELEASE_SHAPES=1 torchrun --standalone --nproc-per-node=4 \
  -m tests.test_context_parallel_layers --nccl
```

The CP matrix covers 1, 4, 8 and 16 ranks. Set `DSV41_CP_STRICT_BF16_E2E=1` to gate whole-model BF16 gradients, which currently exceed `atol=rtol=1e-3` at CP=4, 8 and 16 on the CPU fixture. [Kernel coverage](docs/kernel-backward.md)
