# Image and text SFT

The `--vision` option loads the trainable vision encoder, projector and learned image delimiters. Assistant-token loss flows back into these modules. Text-only training omits their weight allocation.

## CPU check

The fixture contains a 3 by 5 grid of synthetic patches and two answer targets. To exercise image insertion, backward, optimizer, checkpointing and evaluation through the normal trainer, run these commands in the repository root.

```bash
python -m reference.vision_smoke --write-data /tmp/dsv41-image-row.jsonl
python -m reference.train --tiny --vision --device cpu \
  --data /tmp/dsv41-image-row.jsonl --eval-data /tmp/dsv41-image-row.jsonl \
  --steps 1 --output /tmp/dsv41-image-run
```

## Local image conversations

Place the image beside the source JSONL or use an absolute image path. Each row contains alternating user and assistant messages. User turns can mix text with local `image_url` blocks in prompt order. Assistant content is text. For example, save this line to `screenshots.jsonl` with an image named `screen.png`.

```json
{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"screen.png"}},{"type":"text","text":"My app is crashing. What error is shown?"}]},{"role":"assistant","content":"The screenshot shows a missing configuration file."}]}
```

With the released snapshot in `$CHECKPOINT`, prepare a dataset and start training on the configured cluster. Supply a gold answer that describes the actual screenshot. Select a sequence length that accommodates its expanded image span and answer.

```bash
python -m reference.data --checkpoint "$CHECKPOINT" --vision \
  --source-jsonl screenshots.jsonl --max-length 1536 --output vision-train.jsonl
torchrun --nproc-per-node "$GPUS_PER_NODE" \
  --nnodes "$NNODES" --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  -m reference.train --checkpoint "$CHECKPOINT" --vision \
  --data vision-train.jsonl --device cuda --dtype bfloat16 --optimizer sgd \
  --steps 1 --output vision-run
```

Preparation uses the snapshot's chat encoder, fast tokenizer and image processor. The output embeds normalized BF16 patch data as Base64 along with patch-grid dimensions and span positions, so each rank only needs the prepared JSONL and checkpoint. All image positions, including delimiters, and user tokens receive the ignore label. Truncation stops at the start of an image if the full span cannot fit. An example must retain at least one assistant target. [Released chat encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/encoding/encoding.py) · [Released image processor](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/image_processor.py)

The image tower on the released checkpoint requires additional replicated weights and activation memory. The synthetic CPU run verifies wiring. Numerical parity on the full checkpoint requires hardware validation.
