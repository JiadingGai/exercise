# DeepSeek-V4.1-Flash full SFT reference

This repository adapts DeepSeek’s inference equations to a teacher-forced PyTorch training graph. It loads the original Hugging Face weights into floating parameters, visits all 40 backbone blocks, emits logits for every position and optimizes shifted cross-entropy on assistant tokens (including end of turn). The optional image path includes the ViT, projector and image embeddings. The purpose is to check an independent SFT implementation on identical weights, tokens, loss and gradient rules. [Released model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) · [Technical report](https://arxiv.org/abs/2609.19969)

## Run on CPU

Use Python 3.12 and install a PyTorch 2.11 build for your machine. The following commands run from this repository. The tiny model uses random weights, Engram, all three CSA2 modes, ratio-2 pooling, mHC and routed experts. It uses one unpacked sequence per optimizer step.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m reference.train --tiny --output runs/tiny --steps 2
python -m reference.vision_smoke
```

The tests check causality against prefix forwards, sparse attention against dense attention, mHC Jacobians, finite differences across shared KV, expert routing, Engram, checkpoint decoding, loss masking, optimizer resume and vision gradients. Accelerator and distributed checks report their own skips.

To compare against the upstream Python model on CPU, run the command below after checking out the upstream source. It uses identical tiny FP32 weights, executes the upstream transformer, substitutes CPU arithmetic for CUDA-only kernels and disables activation quantization. The gradient option also compares SFT directional derivatives to finite differences of the upstream forward while checking that discrete selections stay fixed. Across the tiny CPU fixtures the largest absolute logit difference was 7.75e-7, and all 9 sampled parameter tensors passed the directional check.

```bash
python -m reference.upstream_cpu --release work/DeepSeek-V4.1-Flash --check-gradients
```

## Compare another implementation

Capture the values before the optimizer step. Block outputs include the residual streams and the next mHC mixing weights. Parameter and module patterns accept shell-style wildcards. Quote them to keep the shell from expanding them.

```bash
python -m reference.parity capture --tiny --output runs/reference \
  --activation 'layers.?' --grad 'layers.*.attn.compressor.wkv.weight'

# my_adapter:build receives the initialized reference module and returns your
# independently implemented model with the same weights and selected module names.
python -m reference.parity capture --tiny --output runs/candidate \
  --adapter my_adapter:build --activation 'layers.?' --grad 'layers.*.attn.compressor.wkv.weight'

python -m reference.parity compare --expected runs/reference --actual runs/candidate \
  --atol 1e-5 --rtol 1e-4
```

Those tolerances are starting values for tiny FP32 comparisons. The adapter must preserve any device sharding and return full logits from its forward. A separate program can also consume the tensor files directly. Each rank directory has a manifest and one PyTorch file per captured tensor, including token IDs, unshifted labels, logits and loss. A disconnected gradient is stored as `None`. Capture defaults to logits and loss and still performs backward. Request individual gradients on the large model to bound disk use. For example, use `--grad layers.20.attn.compressor.wkv.weight`. Confirm decoder selections also agree when diagnosing a mismatch in reduced precision. [Released CUDA logits comparison](docs/release-logits.md)

## Upstream source and training data

On a networked host, retrieve the pinned upstream code without the model weights:

```bash
scripts/checkout-upstream.sh
```

The script checks out the pinned Git object under `work/DeepSeek-V4.1-Flash`, using sparse checkout and disabling LFS materialization. Use a separate full HF snapshot on the H200 system for training. Set `CKPT` to its path. The trainer expects the original shard index and safetensors, tokenizer, and config together. Data preparation also uses the pinned snapshot's `encoding/encoding.py`. The separate official inference oracle uses converted weights.

I use UltraChat 200k for the first text run because its multi-turn messages exercise the assistant mask and it supplies separate training and evaluation splits. Start with short deterministic subsets so both implementations can consume exactly the same saved JSONL. Each output row includes the resolved dataset revision and source row. For a longer run, remove `--limit`, choose your context length and set the total optimizer steps. [Dataset card](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) · [Multimodal preparation and training](docs/multimodal.md)

```bash
export CKPT=/shared/models/DeepSeek-V4.1-Flash
python -m reference.data --checkpoint "$CKPT" --split train_sft --limit 128 \
  --max-length 256 --output runs/train.jsonl
python -m reference.data --checkpoint "$CKPT" --split test_sft --limit 16 \
  --max-length 256 --output runs/eval.jsonl
```

The text format uses the released chat encoder with thinking disabled. Right truncation drops records without a surviving supervised next token. Supply custom pretokenized records as `{"input_ids":[1,5,8],"labels":[-100,-100,8]}`. Labels are unshifted. A resumed run checks the data hashes and continues at the next record. The dataset repeats in file order when the target step count exceeds one pass. For routing parity beyond the released 512-entry cutoff, also prepare a sequence longer than 512 tokens (longer than 1,024 to exceed Top-512 at ratio 2).

### Train the tiny-model BPE tokenizer

Install the [CPU dependencies](#run-on-cpu) and check out the upstream encoder as shown above. Run this command from the `deepseek-v41-flash-sft/` directory. It fits an 8,192-token byte-level BPE vocabulary on the full message text from the first 30,000 conversations in the pinned OpenBMB training split. [Original UltraChat dataset](https://huggingface.co/datasets/openbmb/UltraChat)

```bash
RAYON_NUM_THREADS=2 python -m reference.prepare_tiny_ultrachat \
  --encoder work/DeepSeek-V4.1-Flash/encoding/encoding.py \
  --tokenizer-only --vocab-size 8192 --tokenizer-train-rows 30000 \
  --output runs/ultrachat-tokenizer-8192
```

The output directory contains `tokenizer.json` and a `manifest.json` with the source revision, vocabulary size, number of conversations, and first and last source IDs. Use a new output directory for each run. For offline training, add `--source-jsonl /path/to/train_0.jsonl` with an original UltraChat shard. If passing multiple shards, list them in the order to read them.

### Run tiny SFT with the saved tokenizer

Re-encode the original UltraChat conversations with the saved `tokenizer.json`. The token IDs in a prepared JSONL belong to the vocabulary used to create it. This command writes up to 512 tokens per conversation and selects 500,000 rows with supervised assistant tokens. Its manifest records the SHA-256 of the tokenizer it loaded.

```bash
python -m reference.prepare_tiny_ultrachat \
  --encoder work/DeepSeek-V4.1-Flash/encoding/encoding.py \
  --tokenizer runs/ultrachat-tokenizer-8192/tokenizer.json \
  --limit 500000 --max-length 512 --output runs/ultrachat-500k-v8192
```

Use the newly prepared data for a fresh width-64 SFT run. Set the model vocabulary size to 8,192 to match the tokenizer. The trainer takes one optimizer step per conversation. The example runs one pass with checkpoint writes disabled.

```bash
OMP_NUM_THREADS=1 python -m reference.train \
  --tiny --tiny-width 64 --tiny-vocab-size 8192 \
  --data runs/ultrachat-500k-v8192/train.jsonl \
  --device cpu --dtype bfloat16 --optimizer adamw --lr 0.001 \
  --max-seq-len 512 --attention-query-chunk-size 128 \
  --steps 500000 --save-every 0 --output runs/ultrachat-500k-sft-w64-v8192
```

## H200 checkpoint validation

Run the schema check on the downloaded snapshot first. It validates parameter names, storage formats, scale shapes and shard headers without loading full weight tensors. Capacity planning only needs `config.json`. Here, eight ranks illustrate a single-node allocation at CP=1. The expert-parallel degree must divide 384.

```bash
python -m reference.checkpoint_schema --checkpoint "$CKPT" --include-vision
python -m reference.preflight --checkpoint "$CKPT" --world-size 8 \
  --dtype bfloat16 --optimizer sgd --cpu-offload
```

For the released text configuration and eight ranks, BF16 plus the explicitly FP32 parameters gives about 189.1 GiB of weights per rank without offload. With CPU offload and plain SGD, the estimate is 33.6 GiB of resident GPU weights and dense gradients per rank, plus up to 298.9 GiB of host weights and routed-expert gradient capacity per rank. On one eight-GPU host, budget additional RAM **above 2.34 TiB** for saved tensors, sparse Engram gradients and temporaries. The estimate for one checkpoint is about 1.48 TiB across all ranks. These numbers are planning estimates, before activations, allocator overhead or measured peak usage. Train and capture have different host costs: parity capture requests dense Engram gradients even with offload. Use `--host-gib` and `--device-gib` in preflight with the usable per-rank capacity of your allocation.

For the first H200 correctness check, use `--dtype bfloat16` and omit `--attention-qdq` in both implementations. This runs the projection and expert GEMMs in BF16 while preserving explicit FP32 operations such as the prediction head and cross-entropy.

Start with a tiny CUDA run. On a capacity-checked allocation, capture the first real example before an optimizer update:

```bash
python -m reference.train --tiny --device cuda --dtype bfloat16 --output runs/h200-tiny
torchrun --standalone --nproc-per-node=8 -m reference.parity capture \
  --checkpoint "$CKPT" --device cuda --dtype bfloat16 --cpu-offload \
  --data runs/train.jsonl --row 0 --grad layers.20.attn.compressor.wkv.weight \
  --output runs/h200-reference
```

Repeat the capture with your implementation's `--adapter module:callable` and a fresh output directory. Compare both captures as described above, using tolerances chosen for BF16. The saved tensors include per-position logits, masked loss, and the block 20 compressor gradient. To exercise an optimizer step on the same example, run:

```bash
torchrun --standalone --nproc-per-node=8 -m reference.train \
  --checkpoint "$CKPT" --device cuda --dtype bfloat16 --cpu-offload \
  --optimizer sgd --lr 0.001 --data runs/train.jsonl --eval-data runs/eval.jsonl \
  --steps 1 --output runs/h200
```

All ranks receive the same example. The model shards routed experts and Engram rows across the expert-parallel group. Use a shared filesystem and standard torchrun rendezvous options across nodes. SGD is a low-state choice for checking an update. AdamW requires more memory. BF16 parameters and optimizer state use BF16 storage. Select FP32 on both sides for high-precision update comparisons. To resume, keep the data, precision, optimizer, world size and CP degree, add `--resume runs/h200/step-00000001` and increase the total `--steps`. The trainer saves one model and optimizer shard per expert-parallel owner.

## Numerical scope and readiness

The floating reference uses differentiable PyTorch formulas and dequantized trainable weights. Add `--attention-qdq` to emulate released attention activation rounding with an identity straight-through gradient. Ordinary PyTorch projection and expert GEMMs, and the reference softmax, can differ from the release’s quantized tiled kernels. Integer Top-K choices have no language-loss derivative. Selected KV values, including shared values read by later blocks, receive gradients. This objective has no auxiliary indexer loss or router-bias update. DSpark has a separate training objective and is excluded.

The tiny CPU forward, backward, optimizer update and resume have been exercised. Full-checkpoint numerical parity, H200 peak memory, CUDA/NCCL behavior, and throughput require a run on the target cluster. A released forward comparison tests logits. Gradient comparisons require the same training objective and quantization rules on both sides. [Kernel-by-kernel backward readiness](docs/kernel-backward.md) · [Official forward comparison](docs/release-logits.md)

## Per-layer backward checks on B200

Use a CUDA build of the pinned PyTorch version. The tests instantiate individual layers with synthetic weights. Set up the pinned upstream source once, then run from the repository root.

```bash
scripts/checkout-upstream.sh
DSV41_OPERATOR_DEVICE=cuda DSV41_OPERATOR_RELEASE_SHAPES=1 \
  python -m unittest discover -s tests -p 'test_release_backward_*.py' -v
```

Each check calls the same DeepSeek layer with identical weights and inputs twice. One execution uses native PyTorch autograd. The other records ATen operations and applies the explicit tensor and arithmetic derivative rules in `reference/explicit_backward.py`. The comparison covers forward output, scalar loss, and every named differentiable input and parameter. It checks disconnected gradients separately and compares every finite element using `torch.allclose(atol=1e-3, rtol=1e-3)`. Failures report the tensor name, element, and both values. The suite includes all CSA2 modes, shared-KV gradients, mHC, Engram, MoE, vision, the prediction head, and shifted loss.

The release-width CSA2 cases use `[1,9,5120]` BF16 input. Fixtures limit the expert count, Engram table sizes, sequence length, and vision depth to fit isolated tests. The end-to-end multimodal test uses a reduced model. Both paths use the BF16 training contract with attention quantization disabled. They execute the upstream Python layer methods with differentiable PyTorch versions of the two TileLang operations needed by this mode. Sparse attention follows the published 64-slot online softmax and BF16 value weights. TileLang compilation and native-kernel forward parity require separate hardware checks. The full SFT trainer uses the explicit reverse pass in tiled attention backward and PyTorch autograd for the surrounding training graph.

### Context-parallel parity

The CPU matrix runs CP=1, 4, 8 and 16 using synthetic weights and PyTorch’s threaded c10d backend. It checks isolated BF16 attention, mHC, RMSNorm, Engram and MoE against the released forward plus PyTorch autograd at `atol=rtol=1e-3`. It also compares all FP32 SFT gradients with the unsharded trainer, and checks BF16 routes, intermediate values, logits and masked loss against the unsharded release.

```bash
OMP_NUM_THREADS=1 python -m unittest -v tests.test_context_parallel_layers
# Four B200s, including release-width CSA2. Set the torchrun world size to the desired CP degree.
DSV41_OPERATOR_RELEASE_SHAPES=1 torchrun --standalone --nproc-per-node=4 \
  -m tests.test_context_parallel_layers --nccl
```

**Whole-model BF16 backward still exceeds the strict tolerance on CPU.** With 63 tokens and five blocks, 15, 16 and 17 parameter tensors exceeded the threshold at CP=4, 8 and 16, respectively. The largest absolute difference was 0.00586 in the first attention block’s KV projection at CP=16. The default matrix prints these deviations. To make any composed BF16 gradient mismatch fail the run, set `DSV41_CP_STRICT_BF16_E2E=1`. For example:

```bash
DSV41_CP_STRICT_BF16_E2E=1 python -m tests.test_context_parallel_layers --cpu 4
```

## Training at 512K tokens

512K means 524,288 positions in one causal example, including the prompt, image slots, and supervised answer. Prepare data that actually contains long examples and inspect the saved row length and supervised-token count. Short examples remain short.

`--context-parallel-size` controls how many ranks split a sequence. The example below uses four eight-GPU nodes, CP=4 and EP=8. Run the launch command on each node with a distinct `NODE_RANK` (0–3) and the same `MASTER_ADDR`. The preflight accepts the global rank count.

```bash
python -m reference.data --checkpoint "$CKPT" --source-jsonl long-conversations.jsonl \
  --max-length 524288 --output runs/long.jsonl
python -m reference.preflight --checkpoint "$CKPT" --world-size 32 --context-parallel-size 4 --dtype bfloat16 \
  --seq-len 524288 --checkpoint-layers 4 --cpu-offload
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 -m reference.train \
  --checkpoint "$CKPT" --data runs/long.jsonl --device cuda --dtype bfloat16 \
  --context-parallel-size 4 --max-seq-len 524288 --cpu-offload --checkpoint-layers 4 \
  --attention-query-chunk-size 128 --index-key-chunk-size 1024 \
  --block-chunk-size 1024 --loss-chunk-size 128 --steps 1 --output runs/sft-512k
```

The indexer tiles query and key scoring and preserves absolute positions and the full-key-axis Top-K tie policy. Full Mode still scores causal query–key pairs with quadratic arithmetic. Reindex scores candidate keys. Attention backward recomputes each query tile and accumulates repeated KV contributions. The trainer checkpoints layer groups, chunks token-wise operations, and evaluates cross-entropy on supervised next tokens in vocabulary projections of at most 128 rows by default.

Each CP rank embeds and processes a contiguous range of token positions. Queries, four-stream residuals, Top-K selections and the vocabulary projection stay local. Each Full Mode source all-gathers main KV and indexer K across CP. Sliding-window attention exchanges the preceding KV rows as needed. Backward sums KV gradients on their owning ranks, including contributions from later Reindex and Reuse blocks. The last query on a shard can predict the first token on the next shard. The loss uses the supervised-token count across the entire example.

At batch size one and release width, the size of **one** BF16 four-stream residual is:

| CP degree | Positions per rank at 512K | Residual per rank |
|---:|---:|---:|
| 1 | 524,288 | 20 GiB |
| 4 | 131,072 | 5 GiB |
| 8 | 65,536 | 2.5 GiB |
| 16 | 32,768 | 1.25 GiB |

Every CP rank also holds the ratio-1 main KV and indexer K (0.625 GiB combined in BF16). Expert-parallel degree is `world_size / context_parallel_size`. Increasing CP at a fixed GPU count leaves more expert weights per rank. Use preflight for the intended topology and measure peak host and device memory on the cluster.

For a long parity capture, pass the same `--context-parallel-size` and `--logit-position 0 --logit-position -2` to both implementations. This saves two global logit rows while computing loss and gradients over every supervised token. A CP adapter must expose `forward_hidden` with the same local token layout and a `head` for the vocabulary projection. A full capture writes each rank’s valid logit rows. At 512K the complete FP32 logits total 252.5 GiB per context group.

Run the explicit-length CPU regression together with the complete suite using:

```bash
OMP_NUM_THREADS=1 DSV41_TEST_512K=1 python -m unittest discover -s tests -v
```

The 524,288-position optimizer regression compares CP=4 against CP=1 using one reduced-width BF16 sliding-window block. It checks targets across all three shard boundaries and at the final token, every connected parameter gradient, and the SGD update. Separate tests compare Full and Reindex scoring at the final two positions against dense calculations over 524,288 keys. Full-checkpoint 512K execution, CUDA/NCCL behavior and throughput require cluster validation.
