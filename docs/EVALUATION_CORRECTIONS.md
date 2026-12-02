# Evaluation corrections and result provenance

The evaluation code now uses average ranks for ties, weights attention and bias extraction by individuals rather than batches, and uses mask seed s + 7717 for both primary and missingness-sweep evaluation. Constant-input Spearman correlations follow the existing finite-zero convention (not evidence of association).

Historical results in results_large and results_scale predate these fixes. Their primary genotype accuracies are historical estimates; the rank and aggregation fixes affect structural metrics, not model fitting. Historical all-partner missingness comparisons were not paired on identical entries. Do not combine old neural curves with newly generated baseline curves.

For corrected results, use a new output directory. Reproduce all recorded settings explicitly: the archived primary run used 250 epochs, batch size 32 and mask rates 0.1,0.3,0.5,0.7, whereas current CLI defaults differ.

    python scripts/run_experiments.py --device cuda --use_msprime --block_missing --n_sites 128 --n_haplotypes 2000 --n_seeds 6 --epochs 250 --batch_size 32 --mask_rate_sweep 0.1,0.3,0.5,0.7 --skip_population --skip_budget --out_dir results_corrected
    python scripts/strong_baseline_pass.py --results results_corrected --device cuda

The runner records evaluation_protocol 2 in its JSON metadata. Rerun longer-window experiments separately before presenting corrected structural metrics for those windows. Old result files are intentionally preserved.

Scientific limitations remain: full-sample MAF ascertainment precedes partitioning, observed inputs are phased, equal epochs do not equal compute, and regression controls do not isolate model capacity. The completed transfer experiment failed on independent simulated segments, including after reducing positional frequencies. These limitations require new experimental designs rather than silent changes to the historical protocol. No real-data superiority or calibrated LD estimation is claimed.


## Full GPU rerun

The resumable entry point is `python scripts/rerun_corrected_full.py`. It requires CUDA and writes only to `results_corrected_gpu`. It reruns all primary bias ablations and cohort sizes, matched missingness controls including all-partner regression, the four window lengths, three chromosome-transfer position encodings, and both timing benchmarks. Existing `results_large` and `results_scale` files are never reused as corrected observations. `COMPLETED.json` is written only after the entire suite finishes; `scripts/summarize_corrected.py` refuses incomplete runs.

Each primary and cohort job preserves the selected checkpoint, individual split, evaluation masks and structural matrices. Primary results additionally measure attention from unseen test individuals against the training-set LD reference. This representation check uses unmasked inputs after training and never participates in checkpoint selection. Realized primary mask coverage is recorded rather than equated with nominal coverage.

The preprocessing benchmark also now uses population standard deviation in both its NumPy and PyTorch correlation implementations. The previous GPU version mixed sample standard deviation with a population covariance denominator, shrinking squared correlations by ((N-1)/N)^2. This correction concerns that standalone benchmark; the validation module's NumPy LD calculation already used a consistent correlation calculation.

Source hashes and installed package versions are recorded before the full run. Resuming refuses changes to training/evaluation code or the recorded runtime. Reporting scripts can be revised independently. Numerical summaries use sample standard deviation across seeds, and this convention must be explicit in the rewritten manuscript. Repeated masks, locus pairs and chromosomes from a shared fitted model are not treated as independent simulation seeds.


The package minimum is now PyTorch 2.3 because the training code calls the unified `torch.amp.GradScaler` API, absent from PyTorch 2.2. This metadata correction does not change the frozen PyTorch 2.11.0+cu128 benchmark environment. The exact fitted environment is recorded with the results. Pooled dosage r² combines hidden entries across loci and is not a per-variant imputation score.

## Completed revision

All full GPU jobs and 12 additional parameter-count controls completed successfully. The final archive contains 99 selected neural checkpoints. The wider plain model uses feed-forward expansion 5 (946,819 parameters), compared with 949,379 for the combined bias model. Its primary, 200-individual and 1,024-SNP comparisons assert matched splits and validation/test masks. Run `python scripts/run_capacity_control.py` after the full suite, then `python scripts/summarize_corrected.py` to produce the complete summary and seven figures.

The original numerical checks passed 32 tests, including eight CUDA tests. The completed archive audit reconstructed all 99 neural models with strict weight loading and verified finite weights, complete result grids, primary/sweep pairing, structural arrays and per-seed MAF-weighted accuracy. The test and audit records are in `results_corrected_gpu/validation/`.

Since v0.2.0 the README uses the manuscript figures in `docs/figures/`, which are drawn from `results_corrected_gpu/analysis_summary.json` by `scripts/make_manuscript_figures.py`. Historical figures and result folders were removed from the main branch and remain available in the v0.1.1 tag and its Zenodo archive. The exact `results_large/config.json` remains an input to the full and capacity runners, so it accompanies the reproducibility package even though historical observations do not.
