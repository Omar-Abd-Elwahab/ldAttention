"""Additional control with nearly matched parameter count and no LD bias.

The four-layer plain model uses feed-forward expansion 5 instead of 4. All
attention dimensions, positions, masks, optimization and budgets are unchanged.
This script does not modify the frozen full-suite training implementation.
"""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ldattention.tasks.imputation import LDAwareImputationModel
from ldattention.validation import (RunConfig,simulate,build_dataset,split_indices,
    subset,make_eval_masks,train_model,evaluate_model,dataset_overlap_diagnostics,
    pattern_stratified_accuracy)

def capacity_model(cfg,device):
    model=LDAwareImputationModel(input_dim=3,hidden_dim=cfg.hidden_dim,
        num_heads=cfg.num_heads,num_layers=cfg.num_layers,dropout=cfg.dropout,
        genotype_rank=cfg.genotype_rank,use_distance_bias=False,
        use_genotype_bias=False,position_frequencies=cfg.position_frequencies)
    for layer in model.encoder.layers:
        layer.ffn=nn.Sequential(nn.Linear(cfg.hidden_dim,cfg.hidden_dim*5),
            nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(cfg.hidden_dim*5,cfg.hidden_dim))
    return model.to(device)

def main():
    suite=ROOT/'results_corrected_gpu'
    if not (suite/'COMPLETED.json').exists():
        raise RuntimeError('Complete the original GPU suite before this additional control')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    device=torch.device('cuda');out=suite/'capacity_control';out.mkdir(exist_ok=True)
    base=json.loads((ROOT/'results_large/config.json').read_text())['base']
    source={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'ldattention').rglob('*.py')}
    source['scripts/run_capacity_control.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest={'evaluation_protocol':2,'torch':torch.__version__,'numpy':np.__version__,
              'device':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,
              'mlp_expansion':5,'source_sha256':source,'base_config':base,
              'parent_manifest_sha256':hashlib.sha256((suite/'manifest.json').read_bytes()).hexdigest()}
    path=out/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:
        raise RuntimeError('Control sources/runtime changed; preserve this archive and start a new one')
    if not path.exists():path.write_text(json.dumps(manifest,indent=2))
    jobs=[('primary',2000,128,250,32,s) for s in range(6)]
    jobs += [('small_cohort',400,128,250,32,s) for s in range(3)]
    jobs += [('long_window',2000,1024,300,48,s) for s in range(3)]
    for tag,n,length,epochs,batch,seed in jobs:
        name=f'{tag}_s{seed}';done=out/(name+'.json')
        if done.exists():continue
        print('START capacity',name,flush=True)
        cfg=RunConfig(name='plain_ff5',use_distance_bias=False,use_genotype_bias=False,
            **{**base,'n_haplotypes':n,'n_sites':length,'epochs':epochs,'batch_size':batch},
            mask_rate_sweep=(),checkpoint_path=str(out/'checkpoints'/(name+'.pt')))
        rng=np.random.default_rng(seed);torch.manual_seed(seed)
        generator=torch.Generator(device=device).manual_seed(seed)
        sim=simulate(cfg,rng,seed)
        data=build_dataset(sim['haplotypes'],sim['positions'],sim['pop_labels'],device)
        train_idx,val_idx,test_idx=split_indices(n//2,cfg.val_frac,cfg.test_frac,rng)
        train,val,test=(subset(data,i) for i in (train_idx,val_idx,test_idx))
        val_masks=make_eval_masks(len(val_idx),length,cfg.mask_rate,2,seed+991,device,True,8)
        test_masks=make_eval_masks(len(test_idx),length,cfg.mask_rate,cfg.n_eval_repeats,seed+7717,device,True,8)
        refname=(f'primary_both_n1000_s{seed}.masks.pt' if tag=='primary' else
                 f'cohort_both_n200_s{seed}.masks.pt' if tag=='small_cohort' else
                 f'window_1024_{seed}.masks.pt')
        reference=torch.load(suite/'checkpoints'/refname,map_location='cpu',weights_only=False)
        if not np.array_equal(reference['test_indices'],test_idx):raise RuntimeError('Test split mismatch')
        if not np.array_equal(reference['train_indices'],train_idx):raise RuntimeError('Training split mismatch')
        if not all(torch.equal(a.cpu(),b) for a,b in zip(test_masks,reference['test_masks'])):
            raise RuntimeError('Evaluation mask mismatch')
        if not all(torch.equal(a.cpu(),b) for a,b in zip(val_masks,reference['validation_masks'])):
            raise RuntimeError('Validation mask mismatch')
        cp=Path(cfg.checkpoint_path);cp.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'train_indices':train_idx,'validation_indices':val_idx,'test_indices':test_idx,
                    'validation_masks':val_masks,'test_masks':test_masks},cp.with_suffix('.masks.pt'))
        model=capacity_model(cfg,device)
        parameters=sum(p.numel() for p in model.parameters())
        if parameters!=946819:raise RuntimeError(f'Unexpected parameter count {parameters}')
        torch.cuda.reset_peak_memory_stats();start=time.time()
        fit=train_model(model,train,cfg,generator,False,val_data=val,val_masks=val_masks,verbose=True)
        seconds=time.time()-start
        ev=evaluate_model(model,test,test_masks,cfg,False)
        checkpoint=torch.load(cp,map_location='cpu',weights_only=False)
        checkpoint['architecture']={'mlp_expansion':5,'ffn_hidden':640,'parameters':parameters}
        torch.save(checkpoint,cp)
        row={'experiment':tag,'seed':seed,'parameters':parameters,'mlp_expansion':5,
             'n_individuals':n//2,'n_sites':length,'epochs':epochs,'batch_size':batch,
             'accuracy':ev['accuracy'],'dosage_r2':ev['dosage_r2'],
             'best_epoch':fit['best_epoch'],'validation_accuracy':fit['val_accuracy'],
             'train_seconds':seconds,'peak_gib':torch.cuda.max_memory_allocated()/2**30,
             'actual_test_mask_fraction':float(torch.stack(test_masks).float().mean()),
             **dataset_overlap_diagnostics(train,test),**pattern_stratified_accuracy(train,test,ev),
             'config':cfg.to_dict()}
        tmp=done.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2));tmp.replace(done)
        print('DONE capacity',name,ev['accuracy'],round(seconds),flush=True)
        del model,checkpoint,data,train,val,test,sim,reference
        torch.cuda.empty_cache()
    (out/'COMPLETED.json').write_text(json.dumps({'completed':True,'jobs':len(jobs)}))

if __name__=='__main__':main()
