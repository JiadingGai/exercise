# SFT gradient coverage

The trainer optimizes every local parameter with `requires_grad=True`. The audit calls its `example_loss` entry point with a prepared image/text conversation containing 64 positions and 51 shifted assistant targets. It enumerates every named parameter after backward, checks all gradient values for finiteness, and requires at least one nonzero gradient per trainable tensor. The release parity tool captures CE-only loss and gradients, equivalent to setting `--indexer-loss-weight 0` for the trainer. [Trainer](../reference/train.py) · [Regression tests](../tests/test_sft_gradient_coverage.py) · [Parity capture](../reference/parity.py)

| CPU fixture | Tensor coverage with CE alone | Tensor coverage with CE + indexer KL |
|---|---:|---:|
| 40-block multimodal, FP32, full released layer schedule at reduced width and expert count | 1,320 / 1,344 | 1,344 / 1,344 |
| Five-block multimodal, BF16, checkpointed query and block chunks, CPU-resident experts and sparse Engram gradients | 190 / 200 | 200 / 200 |

In the 40-block run all 1,344 tensors changed after one AdamW step with zero weight decay. CE was 4.984550 and indexer KL was 0.022876. The earlier disconnected tensors were `wq_b.weight`, `weights_proj.weight`, `wk.weight`, and `k_norm.weight` in each Full layer and `wq_b.weight` and `weights_proj.weight` in each Reindex layer. Their gradient norms ranged from 0.000331 to 0.007316. An independent FP64 oracle checks the KL and each scorer gradient on competing candidates, including Reindex gradients into the Full layer's key weights. [Indexer objective](kernel-backward.md#csa2-indexer-training) · [Oracle and optimizer tests](../tests/test_indexer_training.py)

## Which tensors participate

| Component | Source of gradient and conditions |
|---|---|
| Token embeddings, mHC parameters, attention projections, RMSNorms, sinks, grouped output and vocabulary head | Assistant-token CE reaches them through the causal forward. Input embeddings update at looked-up text rows. The head scores the vocabulary at supervised positions. |
| Main KV compressor | CE reaches the compressor through selected main KV, including KV used in later layers. |
| CSA2 indexers | Full and Reindex KL train their query projections and head weights. Full also owns the shared key projection and norm used by Reindex. A supervised query needs at least two valid selected main entries for its KL to supply a signal. |
| MoE | CE reaches each selected expert and the shared expert. Selected routing scores train the gate projection. The fixture exercises all four routed experts in each of the 40 blocks. |
| Engram | CE reaches table rows used at text positions, the projection and per-stream gate parameters. Block 1 had 47 active table rows out of 48 and block 14 had 89 out of 120 in this fixture. |
| Vision, projector, image span markers | Assistant CE propagates through preceding image features, the learned start/newline/end vectors and the vision tower. A text-only control leaves these parameters idle and verifies that explicitly unused routed experts receive no gradient. |

The two expert-selection correction biases per multimodal block are explicitly frozen in this reference. DeepSeek describes updating these biases separately from gradient descent for load balancing. Integer Engram hashes, Top-K IDs and checkpoint decoding scales are metadata. The loader instantiates the CED backbone, optionally with vision, and omits DSpark draft stages. [MoE gate](../reference/model.py) · [Loader](../reference/checkpoint.py) · [Upstream routing-bias updates](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1)

Using the [released config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/321285cb6662224c2babfa1cf14d28fa23799322/config.json), a single-rank, vision-enabled model on the meta device had 47,192 trainable parameter tensors and 80 frozen correction-bias tensors. Collapsing repeated routed-expert IDs within each block and repeated ViT block IDs yields 984 distinct trainable parameter names. The 40-block reduced model exercises all 984. This comparison checks coverage of parameter families. Full-checkpoint numerical behavior, routing coverage on real training data and GPU execution require a hardware run.

```sh
OMP_NUM_THREADS=1 python -m unittest -v tests.test_sft_gradient_coverage
```
