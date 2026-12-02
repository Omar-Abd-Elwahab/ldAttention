# LDAttention

[![tests](https://github.com/Omar-Abd-Elwahab/ldAttention/actions/workflows/tests.yml/badge.svg)](https://github.com/Omar-Abd-Elwahab/ldAttention/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24735999.svg)](https://doi.org/10.5281/zenodo.24735999)

**A transformer-based framework for linkage-disequilibrium-aware genomic analysis.**

LDAttention is a reusable PyTorch attention layer that learns linkage disequilibrium (LD) directly inside the model, from genotypes and genomic positions. It needs no reference panel and no precomputed `r²` matrix. An optional layer, `LDAttentionBias`, adds a learned genomic-distance term and a symmetric low-rank context term to the attention scores.

Conventional pipelines estimate LD first and then use it to select or weight the loci that a later model sees. LDAttention moves that step inside the model, so any AI-based pipeline that depends on LD can learn it jointly with its own objective, whether the task is imputation, association and fine-mapping, haplotype-aware representation learning or genomic prediction.

![LDAttention framework](docs/figures/fig1_framework.png)

## Add LDAttention to your own model

Pick the entry point that matches how your pipeline is built. Full tensor shapes, masking rules and head placement are in **[docs/INTEGRATION.md](docs/INTEGRATION.md)**.

| Your pipeline | Use | Import |
|---|---|---|
| Already uses `torch.nn.MultiheadAttention` | `LDAwareMultiheadAttention` (swap one module) | `from ldattention.integrations import LDAwareMultiheadAttention` |
| Writes its own attention (e.g. `F.scaled_dot_product_attention`) | `LDAttentionBias` as the additive `attn_mask` | `from ldattention import LDAttentionBias` |
| Needs a complete LD-aware attention sublayer | `LDAwareSelfAttention` | `from ldattention import LDAwareSelfAttention` |
| Needs a full encoder to attach task heads to | `LDAwareEncoder` | `from ldattention import LDAwareEncoder` |

```python
from ldattention.integrations import LDAwareMultiheadAttention

layer = LDAwareMultiheadAttention(embed_dim=128, num_heads=8, genotype_rank=32)
out, _ = layer(x, positions)          # x [B, L, 128], positions [B, L] in [0, 1]
```

```python
import torch.nn.functional as F
from ldattention import LDAttentionBias

ld_bias = LDAttentionBias(hidden_dim=128, num_heads=8, genotype_rank=32)
bias = ld_bias(positions, token_embeddings=x)        # [B, H, L, L]
out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
```

```python
from ldattention import LDAwareEncoder

encoder = LDAwareEncoder(hidden_dim=128, num_heads=8, num_layers=4, dropout=0.0, genotype_rank=32)
hidden, _ = encoder(x, positions)     # one contextual representation per locus
logits = task_head(hidden)            # attach your own head and loss
```

[`examples/minimal_integration.py`](examples/minimal_integration.py) wires the encoder to a per-locus head and a pooled per-individual head and runs one training step on random tensors.

**Naming.** The manuscript calls the second bias term the *context* term. In the code it is controlled by `use_genotype_bias` and `genotype_rank`, and the context-only ablation is labelled `genotype_only` in the results files.

**Settings used in the manuscript.** The package defaults are lighter than the validated configuration. To reproduce the manuscript model, use:

| Setting | Manuscript | Package default |
|---|---:|---:|
| `hidden_dim` | 128 | 256 (`LDAwareImputationModel`) |
| `num_heads` / `num_layers` | 8 / 4 | 8 / 4 |
| `genotype_rank` (context rank) | 32 | 16 |
| `dropout` | 0.0 | 0.1 |
| `position_frequencies` | 16 | 0 |
| `num_distance_buckets` | 64 (10⁻⁴ to 1) | 64 (10⁻⁴ to 1) |
| `input_dim` | 3 (two allele channels + missingness flag) | 2 |

```python
from ldattention import LDAwareImputationModel

model = LDAwareImputationModel(
    input_dim=3, hidden_dim=128, num_heads=8, num_layers=4, dropout=0.0,
    genotype_rank=32, position_frequencies=16,
    use_distance_bias=True, use_genotype_bias=True,
)
```

## Results

All results come from coalescent simulations (msprime; one population; common SNPs with MAF ≥ 5%) with blockwise masked-genotype recovery as the validation task. Every method is scored on the same hidden entries within each seed. Values are mean ± sample SD across seeds. The complete per-seed outputs are in [`results_corrected_gpu/`](results_corrected_gpu/).

**LDAttention outperforms explicit-LD pipelines without an LD matrix** (128 SNPs, 1,000 individuals, six seeds):

| Method | Exact accuracy | Advantage over explicit LD, all partners |
|---|---:|---:|
| **LDAttention + LDAttentionBias** | **99.00 ± 0.42%** | **+1.83 ± 1.11 pp (6/6 seeds)** |
| LDAttention | 98.88 ± 0.54% | +1.71 ± 0.97 pp (6/6 seeds) |
| Explicit LD, all 127 partners | 97.17 ± 1.49% | – |
| Explicit LD, top-8 partners | 94.26 ± 2.52% | – |
| Modal genotype (no LD) | 68.99 ± 4.75% | – |

![Primary comparison](docs/figures/fig2_primary.png)

**The advantage grows where LD-based inference is hardest.**

- *Small cohorts:* with 200 individuals, 94.77 ± 1.46% versus 91.84 ± 2.37% for the all-partner explicit-LD pipeline (+2.93 ± 0.92 pp, every seed).
- *Long windows:* across 128–1,024 SNPs, LDAttention + LDAttentionBias stays at 98.43–99.02%, about three points above top-64 explicit-LD selection at every length (+3.11 ± 0.22 pp at 1,024 SNPs; 12/12 comparisons).
- *Novel haplotypes:* at 1,024 SNPs, 96.5% of test individuals carry a genotype pattern never seen in training, and LDAttention still recovers 98.64 ± 0.24% of their hidden genotypes.
- *Heavy missingness:* with 70% of genotypes hidden, 95.26 ± 1.96% versus 91.64 ± 3.40% (+3.62 ± 1.54 pp, every seed), using the same trained model at every missingness rate.
- *Several regions, one model:* a single model trained jointly on four independent 256-SNP segments reaches 98.83 ± 0.21% on held-out individuals, versus 93.80 ± 0.59% for explicit-LD regression refitted on each segment (+5.03 ± 0.42 pp; 12/12 comparisons).

![Scaling and generalization](docs/figures/fig3_scaling.png)

![Robustness](docs/figures/fig4_robustness.png)

**Learned attention reflects empirical LD.** On unseen individuals, mean attention correlates with training-set `r²` at r = 0.534 ± 0.123, compared with 0.289 ± 0.048 for genomic distance alone. The LDAttentionBias matrix reaches r = 0.682 ± 0.048. `r²` is never a model input.

![Attention and LD](docs/figures/fig5_structure.png)

**Compact and practical.** The fitted model with LDAttentionBias is about 3.8 MB at every window length, whereas the explicit-LD pipeline at 1,024 SNPs needs about 11.3 MB, mostly for its quadratic LD matrix. The context term is folded into the query and key vectors, and the distance term is computed once per cohort, so the biased layer stays compatible with PyTorch's fused attention kernels. Training took 1.35 ± 0.04 minutes at 128 SNPs and 22.65 ± 0.05 minutes at 1,024 SNPs on a consumer RTX 2060 GPU.

## Install

Python 3.10+ and PyTorch 2.3+ are required. Install the PyTorch build for your hardware first.

```bash
python -m venv .venv
# activate .venv for your platform
python -m pip install -e ".[exp,dev]"
python -m pytest tests/
python examples/minimal_integration.py
```

The recorded environment (Python 3.12, PyTorch 2.11.0+cu128, CUDA 12.8, NumPy 2.5.4, msprime 1.4.4, NVIDIA RTX 2060) passed all 32 tests, including eight CUDA tests. Without a GPU the eight CUDA tests are skipped; the CPU suite, the example and the reproduction of `analysis_summary.json` run on every push.

## Reproduce the manuscript

```bash
python scripts/rerun_corrected_full.py      # all neural models and explicit-LD controls (many hours on one GPU)
python scripts/run_capacity_control.py      # parameter-matched control models
python scripts/summarize_corrected.py       # results_corrected_gpu/analysis_summary.json
python scripts/make_manuscript_figures.py results_corrected_gpu/analysis_summary.json \
    docs/figures/architecture.png results_corrected_gpu/figures/structure.png docs/figures
```

To regenerate only the summaries and figures from the supplied results, run the last two commands; the continuous-integration workflow does this on every push and checks that `analysis_summary.json` is reproduced. Evaluation masks are in `results_corrected_gpu/checkpoints/`, and the weights of every reported model (99 checkpoints) are attached to the [v0.2.0 release](https://github.com/Omar-Abd-Elwahab/ldAttention/releases/tag/v0.2.0) as `ldattention_v0.2.0_checkpoints.zip`; unzip it inside `results_corrected_gpu/`.

| Path | Contents |
|---|---|
| `ldattention/` | `LDAttentionBias`, LD-aware attention, encoder, integrations, validation task |
| `docs/INTEGRATION.md`, `examples/` | Integration guide and runnable example |
| `scripts/` | Experiment runners, controls, summaries, timing and figures |
| `tests/` | Unit and regression tests (CPU and CUDA) |
| `results_corrected_gpu/` | Per-seed results, analysis summary, manifests and validation records |
| `docs/EVALUATION_CORRECTIONS.md` | Evaluation protocol and corrections relative to v0.1.x |

Results from v0.1.x used an earlier evaluation protocol and are superseded by this release; they remain available in the v0.1.1 tag and its Zenodo archive.

## Scope

The validation used simulated data from one neutral population, common biallelic SNPs, phased inputs and blockwise masking. LDAttention is designed to be trained on the cohort and task at hand; fitted weights are not distributed as pretrained models. Applications to real panels, rare variants and downstream tasks such as association or genomic prediction should be trained and validated for that task.

## Citation

Please cite the article once published:

> Abdelwahab O, Torkamaneh D. LDAttention: A transformer-based framework for linkage-disequilibrium-aware genomic analysis. (2026, submitted)

and this software release (see [`CITATION.cff`](CITATION.cff)): [doi:10.5281/zenodo.24735999](https://doi.org/10.5281/zenodo.24735999) (v0.2.0). The concept DOI [10.5281/zenodo.23025823](https://doi.org/10.5281/zenodo.23025823) always resolves to the latest version.

## License

[MIT](LICENSE).
