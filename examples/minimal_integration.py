"""Minimal integration of LDAttention into a user-defined PyTorch model.

The model below is not the genotype-recovery model from the manuscript. It
shows where the LD-aware encoder sits in a pipeline that a researcher builds
for their own data and objective:

    locus features + positions -> input projection -> LDAwareEncoder
        -> per-locus head (e.g. classification of each locus)
        -> pooled per-individual head (e.g. a trait value)

Random tensors stand in for real data. The script runs one forward pass, one
backward pass and one optimizer step on CPU, and checks that padded loci do not
influence the representations of real loci. It is a wiring check, not training.

Run from the repository root after ``python -m pip install -e .``::

    python examples/minimal_integration.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ldattention import LDAwareEncoder


class LocusTaskModel(nn.Module):
    """User model with an LD-aware encoder and two example task heads."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        num_locus_classes: int = 3,
    ) -> None:
        super().__init__()
        # The coordinate is concatenated to the locus features, as in the
        # manuscript model; any other locus embedding can be used instead.
        self.input_proj = nn.Sequential(
            nn.Linear(in_features + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.encoder = LDAwareEncoder(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=0.0,
            genotype_rank=8,
            use_distance_bias=True,
            use_genotype_bias=True,
        )
        self.locus_head = nn.Linear(hidden_dim, num_locus_classes)
        self.individual_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        positions: torch.Tensor,
        keep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.input_proj(torch.cat([features, positions.unsqueeze(-1)], dim=-1))
        hidden, _ = self.encoder(x, positions, attention_mask=keep)

        locus_logits = self.locus_head(hidden)  # [B, L, num_locus_classes]

        # The mask only removes padded loci as attention keys, so padded rows
        # still produce outputs. Exclude them from pooling and from the loss.
        weights = keep.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        individual_pred = self.individual_head(pooled).squeeze(-1)  # [B]
        return locus_logits, individual_pred


def make_batch(batch: int, loci: int, in_features: int, generator: torch.Generator):
    features = torch.randn(batch, loci, in_features, generator=generator)
    # Normalized coordinates in [0, 1], increasing along each window.
    positions = torch.sort(torch.rand(batch, loci, generator=generator), dim=1).values
    keep = torch.ones(batch, loci, dtype=torch.bool)
    keep[1, -5:] = False  # the second window is shorter and padded
    locus_targets = torch.randint(0, 3, (batch, loci), generator=generator)
    individual_targets = torch.randn(batch, generator=generator)
    return features, positions, keep, locus_targets, individual_targets


def main() -> None:
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    batch, loci, in_features = 4, 32, 3

    model = LocusTaskModel(in_features)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    features, positions, keep, locus_targets, individual_targets = make_batch(
        batch, loci, in_features, generator
    )

    model.train()
    locus_logits, individual_pred = model(features, positions, keep)
    assert locus_logits.shape == (batch, loci, 3)
    assert individual_pred.shape == (batch,)

    # Replace these two terms with the objective of your own task.
    locus_loss = F.cross_entropy(locus_logits[keep], locus_targets[keep])
    individual_loss = F.mse_loss(individual_pred, individual_targets)
    loss = locus_loss + individual_loss

    optimizer.zero_grad()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    bias = model.encoder.layers[0].attn.ld_bias
    assert bias.distance_bias.weight.grad.abs().sum() > 0
    assert bias.geno_proj.weight.grad.abs().sum() > 0
    optimizer.step()

    # Changing features at padded loci must not change outputs at real loci.
    model.eval()
    with torch.no_grad():
        logits_a, _ = model(features, positions, keep)
        altered = features.clone()
        altered[~keep] = 100.0
        logits_b, _ = model(altered, positions, keep)
    assert torch.allclose(logits_a[keep], logits_b[keep], atol=1e-5)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"loss={loss.item():.4f} parameters={n_params} padding-invariance=ok")


if __name__ == "__main__":
    main()
