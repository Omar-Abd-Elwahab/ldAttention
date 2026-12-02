"""Inspect complete result grids, saved weights and frequency-stratum arithmetic."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ldattention.validation import RunConfig,simulate,haplotypes_for,minor_allele_freq,MAF_BINS
from ldattention.tasks.imputation import LDAwareImputationModel
from scripts.run_capacity_control import capacity_model

torch.set_num_threads(4)
root=ROOT/'results_corrected_gpu'
assert json.loads((root/'COMPLETED.json').read_text())['completed']
assert json.loads((root/'capacity_control/COMPLETED.json').read_text())['completed']
primary=[json.loads(p.read_text()) for p in root.glob('primary_*.json')]
cohort=[json.loads(p.read_text()) for p in root.glob('cohort_*.json')]
strong=[r for p in root.glob('strong_*.json') for r in json.loads(p.read_text())]
windows=[r for p in root.glob('window_*/window_raw.csv') for r in csv.DictReader(p.open())]
chroms=[r for p in root.glob('chrom_*/chrom_raw.csv') for r in csv.DictReader(p.open())]
capacity=[json.loads(p.read_text()) for p in (root/'capacity_control').glob('*_s*.json')]
assert [len(x) for x in (primary,cohort,strong,windows,chroms,capacity)]==[24,12,30,24,162,12]
for row in primary+cohort:
    assert 0<=row['imputation_accuracy']<=1 and 0<=row['dosage_r2']<=1
    if row['mask_rate_sweep']:
        assert row['imputation_accuracy']==next(x['model'] for x in row['mask_rate_sweep'] if x['mask_rate']==.3)
for p in root.glob('*.npz'):
    arrays=np.load(p)
    for k in ('_r2_matrix','_attention_matrix','_heldout_attention_matrix','_bias_matrix'):
        assert arrays[k].shape==(128,128) and np.isfinite(arrays[k]).all()
        assert np.allclose(arrays[k],arrays[k].T,atol=1e-6)
files=[p for folder in (root/'checkpoints',root/'capacity_control/checkpoints')
       for p in folder.glob('*.pt') if not p.name.endswith('.masks.pt')]
assert len(files)==99
weights=[]
for p in files:
    ck=torch.load(p,map_location='cpu',weights_only=False);cfg=RunConfig(**ck['config'])
    assert 1<=ck['best_epoch']<=cfg.epochs and 0<=ck['validation_accuracy']<=1
    if ck.get('architecture',{}).get('mlp_expansion')==5:
        model=capacity_model(cfg,torch.device('cpu'))
    else:
        model=LDAwareImputationModel(input_dim=3 if cfg.use_missing_channel else 2,
            hidden_dim=cfg.hidden_dim,num_heads=cfg.num_heads,num_layers=cfg.num_layers,
            dropout=cfg.dropout,genotype_rank=cfg.genotype_rank,
            use_distance_bias=cfg.use_distance_bias,use_genotype_bias=cfg.use_genotype_bias,
            num_populations=cfg.n_populations if cfg.pop_film else 0,
            position_frequencies=cfg.position_frequencies)
    model.load_state_dict(ck['state_dict'],strict=True)
    assert all(torch.isfinite(v).all() for v in ck['state_dict'].values())
    weights.append({'file':p.relative_to(root).as_posix(),
                    'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'selected_epoch':ck['best_epoch']})
    del ck,model
checks=[]
for seed in range(6):
    path=root/'checkpoints'/f'primary_both_n1000_s{seed}.pt'
    cfg=RunConfig(**torch.load(path,map_location='cpu',weights_only=False)['config'])
    masks=torch.load(path.with_suffix('.masks.pt'),map_location='cpu',weights_only=False)
    sim=simulate(cfg,np.random.default_rng(seed),seed)
    maf=minor_allele_freq(haplotypes_for(sim['haplotypes'],masks['train_indices']))
    site_counts=torch.stack(masks['test_masks']).sum((0,1)).numpy()
    row=next(r for r in primary if r['config']=='both' and r['seed']==seed)
    total=0
    for label,low,high in MAF_BINS:
        count=int(site_counts[(maf>=low)&(maf<high)].sum())
        if count:total+=count*row['accuracy_maf_'+label]
    reconstructed=total/site_counts.sum()
    assert abs(reconstructed-row['imputation_accuracy'])<2e-7
    checks.append({'seed':seed,'weighted_bin_accuracy':reconstructed,'overall':row['imputation_accuracy']})
report={'counts':{'primary':24,'cohort':12,'strong_rate_rows':30,'window_rows':24,
                  'transfer_rows':162,'capacity_models':12,'checkpoints':99},
        'all_saved_models_reconstruct_and_have_finite_weights':True,
        'primary_sweep_pairing_and_structural_arrays_passed':True,
        'maf_weighted_accuracy_checks':checks,'checkpoints':weights}
(root/'validation/completed_archive_audit.json').write_text(json.dumps(report,indent=2))
print('Verified all result counts, 99 reconstructable finite checkpoints, structural arrays, same-rate pairing and MAF arithmetic.')
