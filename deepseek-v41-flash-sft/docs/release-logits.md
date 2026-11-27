# Compare with DeepSeek’s inference forward

Use one unpadded text record to compare every prompt and answer position. The
oracle runs DeepSeek’s own Python model, converted weights and sparse CUDA
kernels. It requests all positions from the vocabulary head, then writes the
token IDs and FP32 logits on rank zero. Training uses the original Hugging Face
weights; the upstream inference runtime needs its separately converted shards.

Use the same revision of the released weights, inference code, configuration
and tokenizer for both runs. Install the upstream runtime dependencies in its
CUDA environment and convert the checkpoint following the
[official inference guide](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/README.md).
From the root of this reference repo, set paths for your installation:

```bash
RELEASE=/path/to/DeepSeek-V4.1-Flash/inference
CONVERTED=/path/to/DeepSeek-V4.1-Flash-TP8
MP=8
torchrun --standalone --nproc-per-node "$MP" -m reference.release_logits \
  --release-dir "$RELEASE" --checkpoint "$CONVERTED" \
  --data runs/train.jsonl --row 0 --output runs/released-row-0.pt
```

The example assumes eight CUDA GPUs on one machine and eight converted shards.
For multi-node execution, use the upstream torchrun rendezvous arguments and
make the checkpoint and JSONL available to every rank. The input file uses the
same `input_ids` rows as `reference.train`. Row numbering starts at zero. Choose
a short record first, since the released head gathers full-vocabulary logits
for every position on every rank. The artifact is a PyTorch dictionary with
`input_ids` of shape `[1,T]` and `logits` of shape `[1,T,V]`.

The dump includes the upstream FP4/FP8 operations. The training reference uses
dequantized parameters and ordinary PyTorch operations. Its default floating
mode skips activation rounding. Setting `ModelArgs.attention_qdq = True`
applies quantization followed by dequantization at four points in attention:

| Tensor | Data format | Scale format | Channels per scale |
| --- | --- | --- | --- |
| Local SWA KV after RoPE | FP8 E4M3 | Power of two | 32 |
| Indexer Q and K after RoPE | FP4 E2M1 | Power of two | 32 |
| Main KV after RoPE | FP4 E2M1 | FP8 E4M3 | 16 |
| Attention output before grouped projection | FP8 E4M3 | Power of two | 32 |

Every site rounds through BF16. Partial channel groups in the tiny fixture
are zero-padded. Backward treats the entire quantize/dequantize operation as
the identity (straight-through estimator), an explicit reference convention.
The implementation follows the [released activation quantization formulas](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/kernel.py).
Projection and expert GEMMs still use floating-point operands. The reference
sparse attention accumulates in FP32 and uses ordinary softmax; the upstream
tiled online softmax casts tile probabilities to BF16 before multiplying by KV.
These choices can produce differences even with attention quantization enabled.

Compare
these logits before either optimizer takes a step, and record the numeric mode
and tolerances with each result. Precision changes can alter discrete Top-K
selections. Exact gradient checks should compare two differentiable paths
using the same numeric mode and the same labels. The official runtime supplies
a forward comparison only.
