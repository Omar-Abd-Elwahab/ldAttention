import numpy as np
import torch
from ldattention.validation import (_rankdata, spearman, extract_mean_attention,
                                   extract_mean_bias, make_eval_masks)
from ldattention.tasks.imputation import LDAwareImputationModel


def test_tied_ranks_and_constant_spearman():
    assert np.allclose(_rankdata(np.array([3., 1., 1., 2.])), [3., .5, .5, 2.])
    assert spearman(np.ones(8), np.arange(8)) == 0.0
    assert spearman(np.ones(8), np.ones(8)) == 0.0
    assert _rankdata(np.array([])).size == 0


def test_extraction_is_independent_of_uneven_batches():
    torch.manual_seed(31)
    model = LDAwareImputationModel(input_dim=3, hidden_dim=16, num_heads=2,
        num_layers=2, dropout=0., genotype_rank=4)
    data = {'features': torch.randint(0, 2, (5, 7, 2)).float(),
            'positions': torch.linspace(0, 1, 7)[None, :, None].repeat(5, 1, 1),
            'pop': torch.zeros(5, dtype=torch.long)}
    for extract in (extract_mean_attention, extract_mean_bias):
        full = extract(model, data, 5, False)
        uneven = extract(model, data, 2, False)
        np.testing.assert_allclose(full, uneven, atol=1e-6, rtol=1e-5)


def test_primary_and_sweep_use_identical_mask_seed():
    # Guard the call sites as well as deterministic draws; changing one offset
    # silently invalidates the paired comparison with the post-hoc baseline.
    from pathlib import Path
    import inspect
    from ldattention.validation import run_config
    assert 'seed + 4231' not in inspect.getsource(run_config)
    script = (Path(__file__).parents[1] / 'scripts/strong_baseline_pass.py').read_text()
    assert 'seed + 7717' in script
    for rate in (.1, .3, .5, .7):
        a = make_eval_masks(5, 16, rate, 2, 7717, torch.device('cpu'), True, 8)
        b = make_eval_masks(5, 16, rate, 2, 7717, torch.device('cpu'), True, 8)
        assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_legacy_sweep_append_is_rejected(tmp_path):
    import subprocess, sys, json
    from pathlib import Path
    root = Path(__file__).parents[1]
    Path(tmp_path, 'config.json').write_text(json.dumps({'base': {}}))
    result = subprocess.run([sys.executable, str(root / 'scripts/run_nobias_mask_sweep.py'),
                             '--out_dir', str(tmp_path)], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Legacy sweep' in result.stderr


def test_window_cpu_and_saved_checkpoint(tmp_path, monkeypatch):
    from argparse import Namespace
    from scripts import run_scale_experiments as scale
    from ldattention.validation import RunConfig
    import torch
    def small_config(n_sites, epochs, batch_size):
        return RunConfig(n_sites=n_sites, epochs=epochs, batch_size=8,
            n_haplotypes=80, use_msprime=True, hidden_dim=16, num_heads=2,
            num_layers=1, genotype_rank=4, baseline_epochs=1,
            block_missing=True, block_len=2)
    monkeypatch.setattr(scale, '_base_config', small_config)
    def unavailable():
        raise AssertionError('CPU runner called CUDA memory statistics')
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', unavailable)
    args=Namespace(windows='16', epochs=1, n_seeds=1, seed_start=0,
                   checkpoint_dir=str(tmp_path / 'checkpoints'))
    scale.run_window(args, torch.device('cpu'), tmp_path)
    import csv
    rows=list(csv.DictReader((tmp_path/'window_raw.csv').open()))
    assert len(rows)==2 and all(r['peak_gb']=='' for r in rows)
    for arm in ('both', 'no_bias'):
        ckpt=torch.load(tmp_path/'checkpoints'/f'window_16_0_{arm}.pt',weights_only=False)
        assert ckpt['best_epoch']==1 and ckpt['state_dict']


def test_preprocessing_ld_cpu_and_torch_agree():
    from scripts.bench_preprocessing import explicit_r2_numpy, explicit_r2_torch
    hap = np.random.default_rng(6).integers(0, 2, size=(10, 5)).astype(np.float64)
    reference = explicit_r2_numpy(hap)
    actual = explicit_r2_torch(torch.tensor(hap)).numpy()
    np.testing.assert_allclose(actual, reference, atol=1e-10)
    np.testing.assert_allclose(np.diag(actual), np.ones(5), atol=1e-10)


def test_run_config_preserves_masks_and_primary_sweep_pairing(tmp_path):
    from ldattention.validation import RunConfig, run_config
    cfg = RunConfig(n_haplotypes=80, n_sites=16, use_msprime=True,
        hidden_dim=16, num_heads=2, num_layers=1, genotype_rank=4,
        epochs=1, batch_size=8, baseline_epochs=1, n_eval_repeats=2,
        mask_rate=.3, mask_rate_sweep=(.3,), block_missing=True, block_len=2,
        checkpoint_path=str(tmp_path/'model.pt'))
    result = run_config(cfg, 2, torch.device('cpu'))
    assert result['imputation_accuracy'] == result['mask_rate_sweep'][0]['model']
    masks = torch.load(tmp_path/'model.masks.pt', weights_only=False)
    assert all(torch.equal(a,b) for a,b in zip(masks['test_masks'],masks['sweep_masks'][.3]))
    assert set(masks['train_indices']).isdisjoint(set(masks['test_indices']))
    assert np.isfinite(result['heldout_attention_vs_r2_partial_pearson'])
    assert result['_heldout_attention_matrix'].shape == (16,16)


def test_disjoint_individuals_can_share_genotype_patterns():
    from ldattention.validation import dataset_overlap_diagnostics
    train = {'labels':torch.tensor([[0,1,2],[0,1,2],[1,1,1]]),
             'features':torch.tensor([[[0,0],[1,0],[1,1]],[[0,0],[1,0],[1,1]],[[1,0],[1,0],[1,0]]])}
    test = {'labels':torch.tensor([[0,1,2],[0,0,2]]),
            'features':torch.tensor([[[0,0],[1,0],[1,1]],[[0,0],[0,0],[1,1]]])}
    result=dataset_overlap_diagnostics(train,test)
    assert result['unique_training_genotype_patterns']==2
    assert result['test_genotype_pattern_seen_fraction']==.5
    assert result['test_phased_pattern_seen_fraction']==.5
    assert abs(result['test_nearest_training_genotype_hamming_median']-1/6)<1e-12


def test_pattern_accuracy_tracks_entry_individuals():
    from ldattention.validation import pattern_stratified_accuracy
    train = {'labels': torch.tensor([[0,1]])}
    test = {'labels': torch.tensor([[0,1],[1,1]])}
    evaluation={'individuals':np.array([0,0,1,1]), 'correct':np.array([1.,0.,1.,1.])}
    result=pattern_stratified_accuracy(train,test,evaluation)
    assert result['accuracy_seen_genotype_pattern']==.5
    assert result['accuracy_novel_genotype_pattern']==1.
    assert result['masked_entries_seen_genotype_pattern']==2
    assert result['masked_entries_novel_genotype_pattern']==2
