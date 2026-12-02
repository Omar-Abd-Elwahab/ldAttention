"""Validate and summarize the complete corrected GPU benchmark archive."""
from pathlib import Path
import csv
import json
import hashlib
import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'results_corrected_gpu'
OUT = SRC / 'figures'
COL = {'both':'#245C85','no_bias':'#6998B5','distance_only':'#A77929',
       'genotype_only':'#7C629B','all':'#A77929','top8':'#A7A7A7','modal':'#666666','wide':'#4B7F55'}
LAB = {'both':'LDAttention + bias','no_bias':'LDAttention',
       'distance_only':'Distance only','genotype_only':'Context only',
       'all':'Regression all partners','top8':'Regression top 8','modal':'Modal genotype','wide':'Plain wider FF'}

def finite_json(value):
    if isinstance(value, dict):
        return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [finite_json(v) for v in value]
    if isinstance(value, (float,np.floating)) and not np.isfinite(value):
        return None
    return value


def load(path):
    return json.loads(path.read_text())

def readcsv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def stats(values):
    raw = [float(x) if x is not None else float('nan') for x in values]
    a = np.array(raw)
    a = a[np.isfinite(a)]
    if not len(a):
        return {'mean':None,'sd':None,'n':0,'values':raw}
    return {'mean':float(a.mean()),'sd':float(a.std(ddof=1)) if len(a)>1 else 0.,
            'n':len(a),'values':raw}

def point(ax, x, values, color, label=None, scale=100):
    a = np.array(values, float)*scale
    a = a[np.isfinite(a)]
    ax.errorbar(x, a.mean(), yerr=a.std(ddof=1) if len(a)>1 else 0,
                marker='o', color=color, capsize=3, label=label)
    ax.scatter(x+np.linspace(-.08,.08,len(a)),a,color=color,s=12,alpha=.6)

def curve(ax, xs, groups, color, label, scale=100, linestyle='-'):
    ss = [stats(g) for g in groups]
    ax.errorbar(xs,[s['mean']*scale if s['mean'] is not None else np.nan for s in ss],
                yerr=[s['sd']*scale if s['sd'] is not None else np.nan for s in ss],color=color,marker='o',
                capsize=3,label=label,linewidth=1.5,linestyle=linestyle)

def save(fig, name):
    fig.tight_layout()
    for ext in ('png','pdf'):
        fig.savefig(OUT/(name+'.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)

def panel(ax, letter):
    ax.text(-.13,1.04,letter,transform=ax.transAxes,weight='bold',fontsize=12)

def schematic():
    fig, ax = plt.subplots(figsize=(10,3.25))
    ax.set_xlim(0,10);ax.set_ylim(0,3.25);ax.axis('off')
    def box(x,y,w,h,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05',
                     facecolor=color,edgecolor='#444444',linewidth=.8))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=11)
    def arrow(a,b):
        ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#444444'})
    box(.1,1.5,1.65,1.15,'Phased alleles\nPositions\nMissingness flag','#F0F2F4')
    box(2.15,1.5,2.05,1.15,'Locus embeddings\nFourier positions','#E7EFF5')
    box(4.65,1.5,2.35,1.15,'Transformer encoder\nAttention with optional\ndistance and context bias','#D9E8F1')
    box(7.5,1.5,2.35,1.15,'Contextual locus\nrepresentations','#E7EFF5')
    for a,b in [((1.8,2.08),(2.1,2.08)),((4.25,2.08),(4.6,2.08)),((7.05,2.08),(7.45,2.08))]:arrow(a,b)
    box(4.65,.05,2.35,.82,'Genotype recovery\nValidation task used here','#EAEAEA')
    box(7.5,.05,2.35,.82,'Other downstream tasks\nFuture evaluation','#FAF7EE')
    arrow((8.5,1.45),(5.8,.92));arrow((8.65,1.45),(8.65,.92))
    ax.text(5,3.05,'Training uses genotypes and positions without an empirical LD matrix',ha='center',fontsize=10)
    save(fig,'framework')

def main():
    if not (SRC/'COMPLETED.json').exists():
        raise RuntimeError('Full GPU rerun is incomplete; historical or partial results cannot enter final summaries')
    training_manifest=load(SRC/'manifest.json')
    critical_scripts={'scripts/rerun_corrected_full.py','scripts/run_scale_experiments.py','scripts/strong_baseline_pass.py','scripts/bench_compute.py','scripts/bench_preprocessing.py'}
    for relative,expected_hash in training_manifest['source_sha256'].items():
        if relative.startswith('ldattention/') or relative in critical_scripts:
            if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected_hash:
                raise ValueError('Training/evaluation source changed after fitting: '+relative)
    primary = [load(p) for p in SRC.glob('primary_*.json')]
    cohort = [load(p) for p in SRC.glob('cohort_*.json')]
    strong = {}
    for p in SRC.glob('strong_*.json'):
        n = int(p.stem.split('_')[1][1:]);strong.setdefault(n,[]).extend(load(p))
    windows = [r for p in SRC.glob('window_*/window_raw.csv') for r in readcsv(p)]
    chroms = [r for p in SRC.glob('chrom_*/chrom_raw.csv') for r in readcsv(p)]
    expected={(a,s) for a in ('both','no_bias','distance_only','genotype_only') for s in range(6)}
    if {(r['config'],r['seed']) for r in primary} != expected or len(primary)!=24:
        raise ValueError('Primary grid is incomplete or duplicated')
    if len(cohort)!=12 or len(windows)!=24 or len(chroms)!=162:
        raise ValueError('Scaling or transfer grid has missing or duplicate rows')
    cohort_grid={(r['config'],r['seed'],r['n_individuals']) for r in cohort}
    window_grid={(r['arm'],int(r['seed']),int(r['n_sites'])) for r in windows}
    chrom_grid={(r['arm'],int(r['seed']),int(r['pos_freq']),int(r['chrom'])) for r in chroms}
    if cohort_grid!={(a,s,n) for a in ('both','no_bias') for s in range(3) for n in (200,400)}:
        raise ValueError('Cohort configuration grid does not match the protocol')
    if window_grid!={(a,s,n) for a in ('both','no_bias') for s in range(3) for n in (128,256,512,1024)}:
        raise ValueError('Window configuration grid does not match the protocol')
    if chrom_grid!={(a,s,f,c) for a in ('both_multi','no_bias_multi','both_single') for s in range(3) for f in (0,4,16) for c in range(6)}:
        raise ValueError('Transfer configuration grid does not match the protocol')
    if any(r['evaluation_protocol']!=2 for r in primary+cohort):
        raise ValueError('Evaluation protocols cannot be mixed')
    if {n:len(rs) for n,rs in strong.items()}!={1000:24,200:3,400:3}:
        raise ValueError('All-partner control grid is incomplete')
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False})
    def arm(name):return sorted([r for r in primary if r['config']==name],key=lambda r:r['seed'])
    def control(n,rate=.3):return sorted([r for r in strong[n] if r['mask_rate']==rate],key=lambda r:r['seed'])
    def cohort_arm(n,a):return sorted([r for r in (primary if n==1000 else cohort) if r['config']==a and r['seed']<3 and r['n_individuals']==n],key=lambda r:r['seed'])
    def window_arm(n,a):return sorted([r for r in windows if int(r['n_sites'])==n and r['arm']==a],key=lambda r:int(r['seed']))
    both,plain=arm('both'),arm('no_bias')
    capacity=[]
    if (SRC/'capacity_control/COMPLETED.json').exists():
        control_manifest=load(SRC/'capacity_control/manifest.json')
        for relative,expected_hash in control_manifest['source_sha256'].items():
            if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected_hash:
                raise ValueError('Parameter-count control source changed after fitting: '+relative)
        capacity=[load(p) for p in (SRC/'capacity_control').glob('*_s*.json')]
        expected_capacity={(tag,seed) for tag,n in [('primary',6),('small_cohort',3),('long_window',3)] for seed in range(n)}
        if len(capacity)!=12 or {(r['experiment'],r['seed']) for r in capacity}!=expected_capacity:
            raise ValueError('Parameter-count control grid is incomplete or duplicated')
    def cap(tag):return sorted([r for r in capacity if r['experiment']==tag],key=lambda r:r['seed'])
    summary={'convention':'Mean and sample SD across independent simulation seeds',
             'primary':{},'paired_differences':{},'cohort':{},'windows':{},
             'missingness':{},'maf':{},'transfer':{},'structural':{},
             'source_manifest':load(SRC/'manifest.json')}
    metrics=['imputation_accuracy','dosage_r2','baseline_explicit_ld_accuracy',
             'baseline_majority_accuracy','actual_test_mask_fraction',
             'unique_training_genotype_patterns','test_genotype_pattern_seen_fraction',
             'test_phased_pattern_seen_fraction','test_nearest_training_genotype_hamming_median',
             'accuracy_seen_genotype_pattern','accuracy_novel_genotype_pattern']
    for a in ('both','no_bias','distance_only','genotype_only'):
        rs=arm(a)
        summary['primary'][a]={k:stats([r[k] for r in rs]) for k in metrics}
        summary['structural'][a]={k:stats([r[k] for r in rs]) for k in rs[0] if '_vs_r2_' in k}
    if capacity:
        summary['capacity']={}
        for tag in ('primary','small_cohort','long_window'):
            rs=cap(tag)
            reference=(both if tag=='primary' else cohort_arm(200,'both') if tag=='small_cohort' else window_arm(1024,'both'))
            key='imputation_accuracy' if tag!='long_window' else 'accuracy'
            summary['capacity'][tag]={k:stats([r[k] for r in rs]) for k in ('accuracy','dosage_r2','parameters','train_seconds','accuracy_seen_genotype_pattern','accuracy_novel_genotype_pattern')}
            summary['capacity'][tag]['bias_minus_wide_pp']=stats([(float(b[key])-r['accuracy'])*100 for b,r in zip(reference,rs)])
    metadata_path=SRC/'window_metadata.json'
    validation_source=ROOT/'ldattention/validation.py'
    validation_hash=hashlib.sha256(validation_source.read_bytes()).hexdigest()
    if not metadata_path.exists():
        sys.path.insert(0,str(ROOT))
        from ldattention.validation import simulate_haplotypes_msprime
        spans=[]
        for seed in range(6):
            _,_,span=simulate_haplotypes_msprime(2000,128,seed,mutation_rate=2.5e-8,min_maf=.05,return_span_bp=True)
            spans.append({'seed':seed,'span_bp':span})
        metadata_path.write_text(json.dumps({'validation_source_sha256':validation_hash,'primary_spans':spans},indent=2))
    window_metadata=load(metadata_path)
    if window_metadata['validation_source_sha256']!=validation_hash:
        raise ValueError('Simulation metadata was generated by a different validation source')
    summary['simulation_metadata']={'primary_span_bp':stats([r['span_bp'] for r in window_metadata['primary_spans']])}
    summary['primary']['all']=stats([r['accuracy'] for r in control(1000)])
    for tag,key in [('top8','baseline_explicit_ld_accuracy'),('modal','baseline_majority_accuracy')]:
        summary['primary'][tag]=stats([r[key] for r in both])
    paired={'bias_minus_plain_pp':[(a['imputation_accuracy']-b['imputation_accuracy'])*100 for a,b in zip(both,plain)],
            'plain_minus_all_pp':[(a['imputation_accuracy']-b['accuracy'])*100 for a,b in zip(plain,control(1000))],
            'bias_minus_all_pp':[(a['imputation_accuracy']-b['accuracy'])*100 for a,b in zip(both,control(1000))]}
    summary['paired_differences']={k:{**stats(v),'positive_seeds':sum(x>0 for x in v)} for k,v in paired.items()}
    schematic()
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),gridspec_kw={'width_ratios':[1.3,1]})
    tags=['both','no_bias','all','top8','modal']
    groups=[[r['imputation_accuracy'] for r in both],[r['imputation_accuracy'] for r in plain],
            [r['accuracy'] for r in control(1000)],[r['baseline_explicit_ld_accuracy'] for r in both],
            [r['baseline_majority_accuracy'] for r in both]]
    if capacity:
        tags.insert(2,'wide');groups.insert(2,[r['accuracy'] for r in cap('primary')])
    for i,(tag,v) in enumerate(zip(tags,groups)):
        a=np.array(v)*100;axes[0].errorbar(a.mean(),i,xerr=a.std(ddof=1),fmt='o',color=COL[tag],capsize=3)
        axes[0].scatter(a,i+np.linspace(-.09,.09,len(a)),s=12,color=COL[tag],alpha=.6)
    axes[0].set_yticks(range(len(tags)),[LAB[t] for t in tags]);axes[0].invert_yaxis()
    axes[0].set_xlim(0,100);axes[0].set_xlabel('Exact genotype accuracy (%)')
    for i,a in enumerate(('distance_only','genotype_only','both')):
        v=[(r['imputation_accuracy']-b['imputation_accuracy'])*100 for r,b in zip(arm(a),plain)]
        point(axes[1],i,v,COL[a],scale=1)
    if capacity:
        point(axes[1],3,[(r['accuracy']-b['imputation_accuracy'])*100 for r,b in zip(cap('primary'),plain)],COL['wide'],scale=1)
    axes[1].axhline(0,color='#777777',lw=.8,ls='--')
    axes[1].set_xticks(range(4) if capacity else range(3),['Distance','Context','Both','Wider FF'] if capacity else ['Distance','Context','Both']);axes[1].set_ylabel('Change from plain attention (pp)')
    for ax,l in zip(axes,'AB'):panel(ax,l)
    save(fig,'primary')
    fig,axes=plt.subplots(1,3,figsize=(10,3.25))
    arrays=np.load(SRC/'primary_both_n1000_s0.npz')
    for ax,key,title,cbar in zip(axes[:2],['_r2_matrix','_heldout_attention_matrix'],
               ['Training haplotype LD','Test-individual attention'],['Empirical LD r²','Mean attention weight']):
        data=np.array(arrays[key],copy=True)
        np.fill_diagonal(data,np.nan)
        cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#F2F2F2')
        im=ax.imshow(data,cmap=cmap,**({'vmin':0,'vmax':1} if key=='_r2_matrix' else {'vmin':0}))
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04,label=cbar)
        ax.set_title(title,fontsize=11);ax.set_xlabel('Locus');ax.set_ylabel('Locus')
    for i,a in enumerate(('no_bias','both')):
        for off,key,col in [(-.15,'heldout_attention_vs_r2_pearson',COL['both']),(.15,'heldout_attention_vs_r2_partial_pearson','#A77929')]:
            v=[r[key] for r in arm(a)];point(axes[2],i+off,v,col,scale=1)
    axes[2].set_xticks([0,1],['Plain','With bias']);axes[2].set_ylabel('Pearson r with training LD')
    axes[2].set_title('Across six seeds',fontsize=11)
    axes[2].axhline(0,color='#999999',lw=.7,ls='--')
    axes[2].set_ylim(-.05,1.0)
    for ax,l in zip(axes,'ABC'):panel(ax,l)
    save(fig,'structure')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for n in (200,400,1000):
        rs={a:cohort_arm(n,a) for a in ('both','no_bias')}
        summary['cohort'][str(n)]={a:stats([r['imputation_accuracy'] for r in rows]) for a,rows in rs.items()}
        summary['cohort'][str(n)]['all']=stats([r['accuracy'] for r in control(n) if r['seed']<3])
        summary['cohort'][str(n)]['bias_minus_plain_pp']=stats([(r['imputation_accuracy']-b['imputation_accuracy'])*100 for r,b in zip(rs['both'],rs['no_bias'])])
    for a in ('both','no_bias','all'):
        curve(axes[0],[200,400,1000],[summary['cohort'][str(n)][a]['values'] for n in (200,400,1000)],COL[a],LAB[a])
    for n in (128,256,512,1024):
        rs=window_arm(n,'both');ps=window_arm(n,'no_bias')
        summary['windows'][str(n)]={a:stats([float(r['accuracy']) for r in window_arm(n,a)]) for a in ('both','no_bias')}
        summary['windows'][str(n)].update({k:stats([float(r[k]) for r in rs]) for k in ('explicit_ld_top8','explicit_ld_top64','majority','train_seconds','peak_gb','span_bp','test_genotype_pattern_seen_fraction','test_nearest_training_genotype_hamming_median','accuracy_seen_genotype_pattern','accuracy_novel_genotype_pattern')})
        summary['windows'][str(n)]['plain_train_seconds']=stats([float(r['train_seconds']) for r in ps])
        summary['windows'][str(n)]['bias_minus_plain_pp']=stats([(float(r['accuracy'])-float(b['accuracy']))*100 for r,b in zip(rs,ps)])
    for a,key in [('both','both'),('no_bias','no_bias'),('all','explicit_ld_top64')]:
        curve(axes[1],[128,256,512,1024],[summary['windows'][str(n)][key]['values'] for n in (128,256,512,1024)],COL[a],LAB[a] if a!='all' else 'Regression top 64')
    if capacity:
        curve(axes[0],[200,1000],[[r['accuracy'] for r in cap('small_cohort')],[r['accuracy'] for r in cap('primary') if r['seed']<3]],COL['wide'],'Plain wider FF',linestyle='none')
        curve(axes[1],[1024],[[r['accuracy'] for r in cap('long_window')]],COL['wide'],'Plain wider FF',linestyle='none')
    for ax,l in zip(axes,'AB'):ax.set_ylabel('Exact genotype accuracy (%)');ax.legend(fontsize=9);panel(ax,l)
    axes[0].set_xlabel('Total simulated individuals');axes[1].set_xlabel('SNPs per window')
    save(fig,'scaling')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for rate in (.1,.3,.5,.7):
        summary['missingness'][str(rate)]={a:stats([x['model'] for r in arm(a) for x in r['mask_rate_sweep'] if x['mask_rate']==rate]) for a in ('both','no_bias')}
        summary['missingness'][str(rate)]['all']=stats([r['accuracy'] for r in control(1000,rate)])
    for a in ('both','no_bias','all'):
        curve(axes[0],[10,30,50,70],[summary['missingness'][str(r)][a]['values'] for r in (.1,.3,.5,.7)],COL[a],LAB[a])
    for a in ('both','no_bias','all'):
        rows=arm(a) if a!='all' else control(1000)
        summary['maf'][a]={k:stats([r['accuracy_maf_'+k] for r in rows]) for k in ('low','mid','high')}
        curve(axes[1],np.arange(3),[summary['maf'][a][k]['values'] for k in ('low','mid','high')],COL[a],LAB[a])
    axes[0].set_xlabel('Nominal block masking (%)')
    axes[1].set_xticks(range(3),['< 0.10','0.10–< 0.25','≥ 0.25']);axes[1].set_xlabel('Training haplotype MAF')
    for ax,l in zip(axes,'AB'):ax.set_ylabel('Exact genotype accuracy (%)');ax.legend(fontsize=9);panel(ax,l)
    save(fig,'robustness')
    # Average the two common held-out chromosomes within each seed before
    # computing between-seed uncertainty. The single-chromosome arm is scored
    # on these same chromosomes for a comparable transfer contrast.
    fig,ax=plt.subplots(figsize=(7,3.5))
    for a,col in [('both_multi',COL['both']),('no_bias_multi',COL['no_bias']),('both_single',COL['genotype_only']),('explicit_ld',COL['all']),('majority',COL['modal'])]:
        groups=[]
        for freq in (0,4,16):
            vals=[]
            for seed in range(3):
                rs=[r for r in chroms if int(r['pos_freq'])==freq and int(r['seed'])==seed and int(r['chrom'])>=4 and r['arm']==(a if a not in ('explicit_ld','majority') else 'both_multi')]
                vals.append(np.mean([float(r[a if a in ('explicit_ld','majority') else 'accuracy']) for r in rs]))
            summary['transfer'].setdefault(str(freq),{})[a]=stats(vals);groups.append(vals)
        curve(ax,[0,4,16],groups,col,{'both_multi':'Bias trained on 4 windows','no_bias_multi':'Plain trained on 4 windows','both_single':'Bias trained on 1 window','explicit_ld':'Target-fitted regression','majority':'Target modal genotype'}[a])
    ax.set_xlabel('Fourier position frequency pairs');ax.set_ylabel('Accuracy on unseen windows (%)');ax.set_xticks([0,4,16]);ax.legend(fontsize=9,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.30))
    save(fig,'transfer')
    costs=load(SRC/'compute_cost.json');summary['compute']=costs
    summary['preprocessing']=load(SRC/'preprocessing_cost.json')
    fig,axes=plt.subplots(1,3,figsize=(10,3.3))
    for tag,col,label in [('ldattention',COL['both'],LAB['both']),('plain',COL['no_bias'],LAB['no_bias']),('explicit_top64',COL['all'],'Regression top 64')]:
        xs=[r['n_sites'] for r in costs['rows']]
        k=tag+'_train_total_s' if tag in ('ldattention','plain') else tag+'_fit_total_s'
        axes[0].plot(xs,[r[k]/60 for r in costs['rows']],marker='o',color=col,label=label)
        axes[1].plot(xs,[r[tag+'_infer_s'] for r in costs['rows']],marker='o',color=col,label=label)
        axes[2].plot(xs,[r[tag+'_artifact_bytes']/2**20 for r in costs['rows']],marker='o',color=col,label=label)
    axes[0].set_ylabel('Projected fitting time (min)');axes[1].set_ylabel('Five-mask evaluation time (s)');axes[2].set_ylabel('Defined stored artifact (MiB)')
    for ax,l in zip(axes,'ABC'):ax.set_xlabel('SNPs per window');panel(ax,l)
    axes[0].legend(fontsize=9);save(fig,'compute')
    # Realized block coverage is read from the exact saved evaluation masks.
    for rate in (.1,.3,.5,.7):
        cover=[]
        for seed in range(6):
            artifact=torch.load(SRC/'checkpoints'/f'primary_both_n1000_s{seed}.masks.pt',map_location='cpu',weights_only=False)
            cover.append(float(torch.stack(artifact['sweep_masks'][rate]).float().mean()))
        summary['missingness'][str(rate)]['actual_coverage']=stats(cover)
    (SRC/'analysis_summary.json').write_text(json.dumps(finite_json(summary),indent=2,allow_nan=False))
    with (SRC/'primary_raw.csv').open('w',newline='') as f:
        keys=[k for k in primary[0] if k!='mask_rate_sweep']
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(primary)
    report_manifest={'report_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     'matplotlib':matplotlib.__version__,'numpy':np.__version__,'inputs':{}}
    inputs=list(SRC.glob('primary_*.json'))+list(SRC.glob('cohort_*.json'))+list(SRC.glob('strong_*.json'))+list(SRC.glob('primary_*.npz'))+list(SRC.glob('*_*/config.json'))+list(SRC.glob('*_*/*_raw.csv'))
    inputs += [SRC/'compute_cost.json',SRC/'preprocessing_cost.json',SRC/'manifest.json',SRC/'COMPLETED.json',SRC/'analysis_summary.json',SRC/'window_metadata.json']
    inputs += list((SRC/'checkpoints').glob('primary_both*.masks.pt'))
    if capacity:inputs += list((SRC/'capacity_control').glob('*.json'))
    for path in inputs:
        report_manifest['inputs'][path.relative_to(SRC).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    (SRC/'analysis_manifest.json').write_text(json.dumps(report_manifest,indent=2))
    print('Validated complete GPU grid; wrote summary, seed table and seven figures to',OUT)

if __name__=='__main__':main()
