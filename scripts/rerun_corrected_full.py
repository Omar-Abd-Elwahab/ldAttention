"""Resumable full protocol-2 rerun. Each finished job is saved independently."""
from pathlib import Path
import sys, json, time, os, hashlib
from importlib.metadata import distributions
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import torch, numpy as np, msprime, tskit
from ldattention.validation import RunConfig,run_config
from scripts.strong_baseline_pass import strong_baseline

def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device=torch.device('cuda')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the full GPU rerun')
    out=ROOT/'results_corrected_gpu'; out.mkdir(exist_ok=True)
    manifest={'evaluation_protocol':2,'torch':torch.__version__,'numpy':np.__version__,
              'msprime':msprime.__version__,'tskit':tskit.__version__,
              'device':torch.cuda.get_device_name(0), 'cuda':torch.version.cuda,'threads':4,'python':sys.version,'base_config_sha256':hashlib.sha256((ROOT/'results_large/config.json').read_bytes()).hexdigest(),'source_sha256':{}}
    for folder in ('ldattention','scripts'):
        for p in (ROOT/folder).rglob('*.py'):
            manifest['source_sha256'][p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        # Reporting code may change during a long run; training and evaluation
        # sources and runtime must stay fixed when completed jobs are reused.
        keys=['torch','numpy','device','cuda','python','evaluation_protocol','msprime','tskit','base_config_sha256']
        critical=lambda m: {k:v for k,v in m['source_sha256'].items() if k.startswith('ldattention') or k in ('scripts/rerun_corrected_full.py','scripts/strong_baseline_pass.py','scripts/run_scale_experiments.py','scripts/bench_compute.py','scripts/bench_preprocessing.py')}
        if any(previous.get(k)!=manifest[k] for k in keys) or critical(previous)!=critical(manifest):
            raise RuntimeError('Training sources or runtime changed. Preserve this result directory and use a new directory for a fresh rerun.')
    else:
        manifest_path.write_text(json.dumps(manifest,indent=2))
        (out/'environment.txt').write_text('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions()))+'\n')
    base=json.loads((ROOT/'results_large/config.json').read_text())['base']
    rates=(.1,.3,.5,.7)
    jobs=[('primary',arm,seed,2000) for seed in range(6) for arm in ('no_bias','distance_only','genotype_only','both')]
    jobs += [('cohort',arm,seed,n) for n in (400,800) for seed in range(3) for arm in ('no_bias','both')]
    for exp,arm,seed,n in jobs:
        name=f'{exp}_{arm}_n{n//2}_s{seed}'; done=out/(name+'.json')
        if done.exists(): continue
        cfg=RunConfig(name=arm,**{**base,'n_haplotypes':n},use_distance_bias=arm in ('both','distance_only'),use_genotype_bias=arm in ('both','genotype_only'),mask_rate_sweep=rates if exp=='primary' and arm in ('both','no_bias') else (),checkpoint_path=str(out/'checkpoints'/(name+'.pt')))
        print('START',name,flush=True); t=time.time(); r=run_config(cfg,seed,device,verbose=True)
        arrays={k:r.pop(k) for k in list(r) if k.startswith('_')}
        np.savez_compressed(out/(name+'.npz'),**arrays)
        r.update(experiment=exp,n_individuals=n//2,elapsed_seconds=time.time()-t)
        temp=done.with_suffix('.tmp');temp.write_text(json.dumps(r,indent=2));temp.replace(done)
        print('DONE',name,r['imputation_accuracy'],round(time.time()-t),flush=True)
    for n in (2000,400,800):
        for seed in range(6 if n==2000 else 3):
            name=f'strong_n{n//2}_s{seed}'; done=out/(name+'.json')
            if done.exists():continue
            cfg=RunConfig(name='both',**{**base,'n_haplotypes':n},mask_rate_sweep=())
            print('START',name,flush=True)
            r=strong_baseline(cfg,seed,device,600,None,list(rates) if n==2000 else [.3])
            done.write_text(json.dumps(r,indent=2));print('DONE',name,flush=True)
    for length in (128,256,512,1024):
        for seed in range(3):
            dest=out/f'window_{length}_s{seed}'
            if (dest/'config.json').exists():continue
            # Import in-process so the thread cap also applies to each scale run.
            from scripts.run_scale_experiments import main as scale_main
            sys.argv=['run_scale_experiments','--experiment','window','--device','cuda','--n_seeds','1','--seed_start',str(seed),'--windows',str(length),'--out_dir',str(dest),'--checkpoint_dir',str(out/'checkpoints')]
            scale_main()
    for frequency in (16, 4, 0):
        for seed in range(3):
            dest=out/f'chrom_pf{frequency}_s{seed}'
            if (dest/'config.json').exists():continue
            from scripts.run_scale_experiments import main as scale_main
            sys.argv=['run_scale_experiments','--experiment','chromosome','--device','cuda','--n_seeds','1','--seed_start',str(seed),'--pos_freq',str(frequency),'--out_dir',str(dest),'--checkpoint_dir',str(out/'checkpoints')]
            scale_main()
    from scripts.bench_compute import main as bench_main
    sys.argv=['bench_compute','--out',str(out/'compute_cost.json')]
    bench_main()
    from scripts.bench_preprocessing import main as preprocessing_main
    sys.argv=['bench_preprocessing','--out',str(out/'preprocessing_cost.json')]
    preprocessing_main()
    (out/'COMPLETED.json').write_text(json.dumps({'completed':True,'evaluation_protocol':2}))
if __name__=='__main__':main()
