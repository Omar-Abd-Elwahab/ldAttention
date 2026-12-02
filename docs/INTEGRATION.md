# Integrating LDAttention into your own model

LDAttention is an attention component for PyTorch models whose task depends on relationships among genetic loci. You add it to your own architecture and train it on your own data and objective. The repository does not provide pretrained weights intended for reuse. Whether weights fitted for one task or segment can be reused without retraining is a separate question, examined as an exploratory analysis in the manuscript supplement.

The component needs no external reference panel and no precomputed empirical LD matrix. Population information still comes from the training cohort, through the training objective.

## What the component adds to plain self-attention

`LDAwareSelfAttention` is standard multi-head self-attention plus an optional additive score bias from `LDAttentionBias`. For head *h* and loci *i*, *j*, the score is

    S_hij = Q_hi K_hj^T / sqrt(d_h) + D_h(|p_i - p_j|) + Z_hi^T Z_hj / sqrt(r)

- **Distance term** `D_h`: one learned value per head for each of `num_distance_buckets` log-spaced bins of absolute coordinate distance. These values are initialized to zero, so the distance contribution starts at zero.
- **Context term**: a symmetric low-rank inner product of a learned projection `Z` of the current locus representations, with rank `genotype_rank`. The same projection is used on both sides. The projection uses standard random initialization, so this term is generally nonzero from the first step. A model with the context term enabled therefore does not start as plain attention.
- **Positions as an input**: coordinates are passed separately from the token embeddings, so the distance term depends on genomic distance rather than token index.
- **Optional population gating** (`num_populations > 0`): per-population multiplicative gates on the two terms.

Both bias terms are symmetric in the locus pair. The attention weights after softmax need not be symmetric, and they are not calibrated LD estimates.

## Interfaces

| Class | Import | Use it when |
|---|---|---|
| `LDAwareEncoder` | `from ldattention import LDAwareEncoder` | You want a stack of pre-norm transformer blocks with LD-aware attention. |
| `LDAwareEncoderLayer` | `from ldattention import LDAwareEncoderLayer` | You build your own stack one block at a time. |
| `LDAwareSelfAttention` | `from ldattention import LDAwareSelfAttention` | You replace the attention sublayer of an existing block. |
| `LDAttentionBias` | `from ldattention import LDAttentionBias` | You keep your own attention code and only add the bias. |
| `LDAwareMultiheadAttention` | `from ldattention.integrations import LDAwareMultiheadAttention` | Your code already uses `torch.nn.MultiheadAttention`. |

## Tensor expectations

| Argument | Shape | Notes |
|---|---|---|
| `x` | `[B, L, C]` float | Locus embeddings. `C` must be divisible by `num_heads`. |
| `positions` | `[B, L]` or `[B, L, 1]` float | Genomic coordinates in the units of `max_distance`. The default buckets assume coordinates normalized to [0, 1], spanning 1e-4 to 1. For base pairs or centimorgans, normalize first, or set `max_distance` (and, on `LDAttentionBias`, `min_distance`). Windows in a batch may have different coordinates. |
| `attention_mask` (`key_padding_mask` on `LDAttentionBias` and `LDAwareMultiheadAttention`) | `[B, L]` bool or 0/1 | **True or 1 means KEEP the locus.** This is the inverse of the native `torch.nn.MultiheadAttention` `key_padding_mask`, where True means ignore. `LDAwareMultiheadAttention` takes the KEEP convention and converts it internally. |
| `population_id` | `[B]` long | Only used when `num_populations > 0`. |
| `need_weights` | bool | `True` uses a slower manual path and also returns weights `[B, H, L, L]`. |

`LDAwareSelfAttention` and `LDAwareEncoderLayer` return `(output [B, L, C], weights or None)`. `LDAwareEncoder` returns `(output [B, L, C], list of per-layer weights)`. `LDAttentionBias(...)` returns an additive bias `[B, H, L, L]`.

## Missing genotypes versus padding

The mask acts on attention **keys** only. A masked locus is not attended to by other loci. Its own query is still computed and still attends to all valid keys, so it receives a contextual output.

The mask is intended for **padding**: positions that do not correspond to a real locus, such as the tail of a shorter window in a batch. Padded positions have no biological target, so exclude their outputs from losses, metrics and pooling.

**Missing or hidden genotypes at real loci are not padding.** The included genotype-recovery protocol keeps these loci active and encodes their missingness in the input, as zeroed allele channels plus a missingness flag. Masking a real locus as a key changes how information flows between loci. That is not the evaluated protocol, although it does not by itself invalidate that locus's own prediction.

- Every sample must keep at least one valid key. If all keys in a row are masked, the softmax has no valid key, and the output is not meaningful even though it stays finite.
- With a padding mask, the fused path falls back to a dense `[B, H, L, L]` bias, which uses more memory.

## Where task heads connect

The encoder returns one contextual representation per locus. Attach:

- a per-locus head (`nn.Linear(C, k)`) for locus-level labels, such as masked genotype classes (the manuscript task) or locus annotations;
- a pooled head for individual-level targets, such as a trait value. Pool only over kept loci.

Train with your task loss. The bias parameters are trained jointly with the rest of the model and need no separate stage.

## Minimal example

[`examples/minimal_integration.py`](../examples/minimal_integration.py) builds a small model with both kinds of head. On random tensors it runs one forward pass, one backward pass and one optimizer step on CPU, then checks that padded loci do not change outputs at real loci. Its loss uses only kept loci.

```python
from ldattention import LDAwareEncoder

encoder = LDAwareEncoder(hidden_dim=64, num_heads=4, num_layers=2, dropout=0.0, genotype_rank=8)
hidden, _ = encoder(x, positions, attention_mask=keep)   # keep: True = real locus
locus_logits = locus_head(hidden)                          # per-locus task; score only kept loci
pooled = (hidden * keep[..., None]).sum(1) / keep.sum(1, keepdim=True)
trait = individual_head(pooled)                            # per-individual task
```

Using the bias with your own attention:

```python
import torch.nn.functional as F
from ldattention import LDAttentionBias

ld_bias = LDAttentionBias(hidden_dim=256, num_heads=8)
bias = ld_bias(positions, token_embeddings=x, key_padding_mask=keep)  # [B, H, L, L]; keep: True = real locus
out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)         # q, k, v: [B, H, L, d]
```

Run the example from the repository root after `python -m pip install -e .`:

```bash
python examples/minimal_integration.py
```

## Validation status

### Software tests

The recorded suite (32 tests, passed under PyTorch 2.11.0+cu128; record in `results_corrected_gpu/validation/test_summary.json`) includes these checks of the component. Those in `tests/test_ld_bias.py` run on CPU and CUDA.

- `LDAttentionBias` output has shape `[B, H, L, L]` and finite values.
- The distance-only bias is symmetric (tolerance 1e-6), and so is the full bias (tolerance 1e-5).
- Fitting the distance term alone to a decaying target makes near pairs score above far pairs.
- Enabling the context term changes the bias and its row-wise softmax.
- Gradients reach the distance, context and population-gate parameters through the bias forward pass (`num_populations=3`).
- With `key_padding_mask`, a softmax over the bias gives masked keys weight below 1e-6.
- `LDAwareSelfAttention` gives the same output on its fused path and its manual path, in eval mode without a padding mask.
- `LDAwareMultiheadAttention` returns the expected output and weight shapes with an all-keep mask.
- The encoder stack is exercised indirectly: short CPU runs of the genotype-recovery model train and return finite metrics (`tests/test_validation.py`, `tests/test_evaluation_regressions.py`).

No test runs population gating through the fused attention path. The padding behaviour of the full attention layer is checked by the example, which runs in continuous integration.

### The example

`examples/minimal_integration.py` runs on every push in the GitHub Actions workflow (`.github/workflows/tests.yml`, CPU build of PyTorch). It performs one forward pass, one backward pass and one optimizer step, and checks that padded loci do not change the representations of real loci.

### Scientific evaluation

In the manuscript, the component was evaluated only on masked-genotype recovery in coalescent simulations of one neutral population, with common biallelic SNPs in windows of 128–1,024 loci. Population gating was disabled in every experiment.

These were not evaluated:

- association, genomic prediction, trait or annotation tasks
- real genotype data, multiple populations, rare variants
- unphased or uncertain inputs
- population gating in any experiment

These are possible uses of an implemented, modular component. Each needs its own objective, controls and validation.

## Practical limits

- Dense attention scales quadratically with window length. The manuscript measured windows up to 1,024 loci.
- The component learns from the training cohort. Its attention maps have not been established as substitutes for statistical LD estimates and should not be used as LD matrices without separate validation.
