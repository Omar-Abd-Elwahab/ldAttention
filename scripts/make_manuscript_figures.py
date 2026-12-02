"""Regenerate manuscript figures from the corrected analysis summary.

Usage:
    python scripts/make_manuscript_figures.py results_corrected_gpu/analysis_summary.json \
        docs/figures/architecture.png results_corrected_gpu/figures/structure.png docs/figures

Writes fig1_framework.png ... fig5_structure.png (Figures 1-5 of the manuscript).
Only LDAttention (with and without LDAttentionBias) and conventional explicit-LD
pipelines are plotted. Mean and sample SD across seeds; small points are seeds.
"""
import json
import sys
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

summary_path, arch_png, structure_png, out = sys.argv[1:5]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
d = json.load(open(summary_path))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "legend.frameon": False,
})

C = {  # colour key shared by every comparative figure
    "bias": "#1f4e8c", "plain": "#6f93b8", "all": "#c8961e",
    "top64": "#c8961e", "top8": "#e3c47a", "modal": "#9a9a9a",
}
LBL = {
    "bias": "LDAttention + LDAttentionBias", "plain": "LDAttention",
    "all": "Explicit LD, all partners", "top64": "Explicit LD, top-64",
    "top8": "Explicit LD, top-8", "modal": "Modal genotype (no LD)",
}
rng = np.random.default_rng(7)


def pct(v):
    return 100 * np.asarray(v, dtype=float)


def msd(v):
    v = pct(v)
    return v.mean(), v.std(ddof=1)


def panel(ax, letter):
    ax.text(-0.12, 1.04, letter, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom")


# ---------------------------------------------------------------- Figure 1
fig = plt.figure(figsize=(10.5, 7.6))
axA = fig.add_axes([0.0, 0.50, 1.0, 0.48])
axA.set_xlim(0, 100)
axA.set_ylim(-4, 50)
axA.axis("off")


def box(ax, x, y, w, h, text, fc, ec, ls="-", fs=8.6, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.4, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight=weight, wrap=True)


def arrow(ax, x0, y0, x1, y1, color="#333333"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=11, lw=1.3, color=color))


axA.text(0, 48.5, "A", fontsize=12, fontweight="bold")
axA.text(3, 44.6, "Conventional pipeline: LD is estimated outside the model",
         fontsize=9.5, fontweight="bold", color="#7a5a10")
y = 34
box(axA, 1, y, 14, 7, "Genotypes", "#f6f6f6", "#777777")
box(axA, 21, y, 17, 7, "Estimate pairwise\nLD (r² matrix)", "#fbf1d9", C["all"])
box(axA, 44, y, 17, 7, "Select / weight\npartner loci", "#fbf1d9", C["all"])
box(axA, 67, y, 14, 7, "Model", "#f6f6f6", "#777777")
box(axA, 86, y, 13, 7, "Task\noutput", "#f6f6f6", "#777777")
for x0, x1 in [(15.8, 20.2), (38.8, 43.2), (61.8, 66.2), (81.8, 85.2)]:
    arrow(axA, x0, y + 3.5, x1, y + 3.5)
axA.text(29.5, y - 2.8, "O(L²) table, fixed per cohort", ha="center", fontsize=7.8,
         color="#7a5a10", style="italic")

axA.text(3, 25.6, "LDAttention pipeline: LD is learned inside the model",
         fontsize=9.5, fontweight="bold", color=C["bias"])
y = 12
box(axA, 1, y + 2, 14, 7, "Genotypes\n+ positions", "#f6f6f6", "#777777")
box(axA, 21, y, 40, 11, "LDAttention layers\nself-attention + optional LDAttentionBias\n"
    "(learned distance and context terms)", "#e3ecf7", C["bias"], fs=9, weight="bold")
arrow(axA, 15.8, y + 5.5, 20.2, y + 5.5)
heads = [("Genotype recovery\n(validated here)", "-", 19.5),
         ("Imputation\n(e.g. GBS data)", "--", 12.5),
         ("Association /\nfine-mapping", "--", 5.5),
         ("Genomic\nprediction", "--", -1.5)]
for txt, ls, hy in heads:
    box(axA, 70, hy, 20, 5, txt, "#ffffff", C["bias"], ls=ls, fs=7.8)
    arrow(axA, 61.8, y + 5.5, 69.3, hy + 2.5, color=C["bias"])
axA.text(93, 5.0, "task heads\nplug in here", fontsize=7.6, color=C["bias"],
         ha="left", va="center", style="italic")
axA.text(41, y - 2.8, "no r² matrix as input · fixed-size parameters", ha="center",
         fontsize=7.8, color=C["bias"], style="italic")

axB = fig.add_axes([0.10, 0.0, 0.80, 0.47])
axB.imshow(mpimg.imread(arch_png))
axB.axis("off")
axB.text(-0.10, 0.98, "B", transform=axB.transAxes, fontsize=12, fontweight="bold")
fig.savefig(out / "fig1_framework.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
pr = d["primary"]
prim = {
    "modal": pr["modal"]["values"], "top8": pr["top8"]["values"],
    "all": pr["all"]["values"],
    "plain": pr["no_bias"]["imputation_accuracy"]["values"],
    "bias": pr["both"]["imputation_accuracy"]["values"],
}
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
order = ["modal", "top8", "all", "plain", "bias"]
for i, k in enumerate(order):
    m, s = msd(prim[k])
    a.barh(i, m, xerr=s, color=C[k], height=0.62, capsize=3, error_kw={"lw": 1})
    a.scatter(pct(prim[k]), i + rng.uniform(-0.18, 0.18, len(prim[k])), s=9,
              color="black", alpha=0.55, zorder=3)
    a.text(101.2, i, f"{m:.2f}", va="center", fontsize=8)
a.set_yticks(range(len(order)), [LBL[k] for k in order])
a.set_xlim(60, 104.5)
a.set_xlabel("Exact genotype accuracy (%)")
a.set_title("Held-out accuracy, 128 SNPs, 1,000 individuals")
panel(a, "A")

pairs = [("plain", "top8"), ("bias", "top8"), ("plain", "all"), ("bias", "all")]
names = ["LDAttention\nvs top-8", "+Bias\nvs top-8", "LDAttention\nvs all partners",
         "+Bias\nvs all partners"]
for i, (n, base) in enumerate(pairs):
    diff = pct(prim[n]) - pct(prim[base])
    b.bar(i, diff.mean(), yerr=diff.std(ddof=1), color=C[n], width=0.6, capsize=3,
          error_kw={"lw": 1})
    b.scatter(i + rng.uniform(-0.15, 0.15, len(diff)), diff, s=10, color="black",
              alpha=0.6, zorder=3)
    b.text(i, max(diff.max(), diff.mean() + diff.std(ddof=1)) + 0.35, f"+{diff.mean():.2f}\n{int((diff > 0).sum())}/{len(diff)} seeds",
           ha="center", va="bottom", fontsize=7.6)
b.axhline(0, color="#555555", lw=0.8, ls="--")
b.set_xticks(range(4), names, fontsize=7.2)
b.set_ylabel("Paired advantage (percentage points)")
b.set_ylim(-0.5, 10.8)
b.set_title("Advantage over explicit LD on identical entries")
panel(b, "B")
fig.tight_layout()
fig.savefig(out / "fig2_primary.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.7))
ns = [200, 400, 1000]
for k, key in [("bias", "both"), ("plain", "no_bias"), ("all", "all")]:
    ms = [msd(d["cohort"][str(n)][key]["values"]) for n in ns]
    a.errorbar(ns, [m for m, _ in ms], yerr=[s for _, s in ms], marker="o", ms=5,
               color=C[k], label=LBL[k], capsize=3, lw=1.6)
a.set_xlabel("Simulated individuals")
a.set_ylabel("Exact genotype accuracy (%)")
a.set_xticks(ns)
a.set_title("Cohort size (128 SNPs)")
a.legend(loc="lower right")
panel(a, "A")

Ls = [128, 256, 512, 1024]
for k, key in [("bias", "both"), ("plain", "no_bias"), ("top64", "explicit_ld_top64"),
               ("top8", "explicit_ld_top8")]:
    ms = [msd(d["windows"][str(L)][key]["values"]) for L in Ls]
    b.errorbar(Ls, [m for m, _ in ms], yerr=[s for _, s in ms], marker="o", ms=5,
               color=C[k], label=LBL[k], capsize=3, lw=1.6,
               ls="--" if k == "top8" else "-")
b.set_xscale("log", base=2)
b.set_xticks(Ls, [str(L) for L in Ls])
b.set_xlabel("SNPs per window")
b.set_ylabel("Exact genotype accuracy (%)")
b.set_title("Window length (1,000 individuals)")
b.legend(loc="lower right")
panel(b, "B")

fam = [msd(d["windows"][str(L)]["test_genotype_pattern_seen_fraction"]["values"]) for L in Ls]
nov = [msd(d["windows"][str(L)]["accuracy_novel_genotype_pattern"]["values"]) for L in Ls]
c.bar(range(4), [m for m, _ in fam], yerr=[s for _, s in fam], color="#d9d9d9",
      capsize=3, width=0.6, label="Test individuals with a genotype\npattern seen in training (%)")
c.errorbar(range(4), [m for m, _ in nov], yerr=[s for _, s in nov], color=C["bias"],
           marker="o", ms=5, lw=1.8, capsize=3,
           label="LDAttention + LDAttentionBias accuracy\non never-seen patterns (%)")
for i, (m, _) in enumerate(nov):
    c.text(i, m + 2.5, f"{m:.1f}", ha="center", fontsize=7.6, color=C["bias"])
for i, (m, sd) in enumerate(fam):
    c.text(i + 0.34, m + 1.5, f"{m:.1f}", ha="left", fontsize=7.6)
c.set_xticks(range(4), [str(L) for L in Ls])
c.set_xlabel("SNPs per window")
c.set_ylabel("%")
c.set_ylim(0, 140)
c.set_title("Recovery of novel haplotype patterns")
c.legend(loc="upper center", fontsize=7.0, ncol=1)
panel(c, "C")
fig.tight_layout()
fig.savefig(out / "fig3_scaling.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 4
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"width_ratios": [1.1, 1]})
rates = ["0.1", "0.3", "0.5", "0.7"]
xs = [10, 30, 50, 70]
for k, key in [("bias", "both"), ("plain", "no_bias"), ("all", "all")]:
    ms = [msd(d["missingness"][r][key]["values"]) for r in rates]
    m = np.array([x for x, _ in ms])
    s = np.array([x for _, x in ms])
    a.plot(xs, m, marker="o", ms=5, color=C[k], label=LBL[k], lw=1.6)
    a.fill_between(xs, m - s, m + s, color=C[k], alpha=0.15, lw=0)
gap = [msd(d["missingness"][r]["both"]["values"])[0] - msd(d["missingness"][r]["all"]["values"])[0]
       for r in rates]
for x, r, g in zip(xs, rates, gap):
    a.text(x + 1.2, msd(d["missingness"][r]["both"]["values"])[0] - g / 2, f"+{g:.1f} pp",
           ha="left", va="center", fontsize=7.6, color=C["bias"])
a.set_xticks(xs, [f"{x}%" for x in xs])
a.set_xlabel("Nominal fraction of genotypes hidden")
a.set_ylabel("Exact genotype accuracy (%)")
a.set_title("Missingness")
a.legend(loc="lower left")
panel(a, "A")

strata = ["low", "mid", "high"]
lab = ["MAF 5–10%", "MAF 10–25%", "MAF ≥25%"]
w = 0.26
for j, (k, key) in enumerate([("bias", "both"), ("plain", "no_bias"), ("all", "all")]):
    m = [100 * d["maf"][key][s]["mean"] for s in strata]
    s_ = [100 * d["maf"][key][s]["sd"] for s in strata]
    b.bar(np.arange(3) + (j - 1) * w, m, yerr=s_, width=w, color=C[k], capsize=2.5,
          label=LBL[k], error_kw={"lw": 0.9})
b.set_xticks(range(3), lab)
b.set_ylim(90, 102.5)
b.set_yticks(range(90, 101, 2))
b.set_ylabel("Exact genotype accuracy (%)")
b.set_title("Allele-frequency strata (30% masking)")
b.legend(loc="upper center", fontsize=7.0, ncol=3, handlelength=1.2, columnspacing=0.8)
panel(b, "B")
fig.tight_layout()
fig.savefig(out / "fig4_robustness.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 5
shutil.copy(structure_png, out / "fig5_structure.png")
print("figures written to", out)
