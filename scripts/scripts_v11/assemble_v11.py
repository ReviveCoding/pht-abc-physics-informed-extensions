from __future__ import annotations
from pathlib import Path
import json, hashlib, shutil, zipfile
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
ROOT=Path(__file__).resolve().parents[2]
RES=ROOT/'results/v11_final'

def ci(x):
    x=np.asarray(x,float); m=x.mean(); s=x.std(ddof=1) if len(x)>1 else 0; h=2.262*s/np.sqrt(len(x)) if len(x)==10 else 1.96*s/np.sqrt(max(1,len(x)))
    return [float(m-h),float(m+h)]
def paired(df,keycols,methodcol,value,a,b):
    ia=df[df[methodcol]==a].set_index(keycols)[value]; ib=df[df[methodcol]==b].set_index(keycols)[value]; idx=ia.index.intersection(ib.index); d=(ia.loc[idx]-ib.loc[idx]).to_numpy(); return {'a':a,'b':b,'n':len(d),'mean_difference':float(d.mean()),'ci95':ci(d),'p_value':float(ttest_rel(ia.loc[idx],ib.loc[idx]).pvalue) if len(d)>1 else 1.0,'a_better_count':int(np.sum(d<0)),'b_better_count':int(np.sum(d>0))}
def main():
    stats={'release':'0.11.0'}
    p=pd.read_csv(RES/'pht/metrics.csv');stats['pht']={}
    for c in p.condition.unique():
        z=p[p.condition==c];stats['pht'][c]={'gbdt_vs_tri':paired(z,['data_seed'],'method','rmse','gbdt_noise_gate','tri_regime'),'threshold_vs_tri':paired(z,['data_seed'],'method','rmse','noise_threshold_gate','tri_regime')}
    n=pd.read_csv(RES/'vision/nms_metrics.csv');stats['vision_nms']={}
    for r in n.regime.unique():
        z=n[n.regime==r];stats['vision_nms'][r]={'declared_selector_vs_residual':paired(z,['data_seed'],'method','scene_loss','selector_declared','nms_residual'),'physics_shrink_vs_raw_physics':paired(z,['data_seed'],'method','scene_loss','nms_physics','physics_switch')}
    d=pd.read_csv(RES/'pde/cases.csv');stats['pde']={}
    for c in d.condition.unique():
      stats['pde'][c]={}
      for tol in sorted(d.qoi_tolerance.unique()):
        z=d[(d.condition==c)&(d.qoi_tolerance==tol)];stats['pde'][c][str(tol)]={m:paired(z,['data_seed','case'],'method','seconds',m,'cold_qoi') for m in ('learned_qoi','pod_qoi','previous_qoi')}
    u=pd.read_csv(RES/'uq/cohort_trials.csv');stats['uq']={}
    for c in u.condition.unique():
      for b in sorted(u.budget.unique()):
        z=u[(u.condition==c)&(u.budget==b)];stats['uq'][f'{c}|{b:g}']={m:paired(z,['data_seed','cohort'],'policy','success',m,'cheapest_first') for m in ('random','largest_deficit','shortest_effort','rank_cost','myopic_voi')}
    (RES/'statistics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    combined={'release':'0.11.0','scope':'Experiments 2-7 synthetic confirmation; experiment 1 official C-MAPSS stored separately when available; experiment 8 gated by BDD100K availability.','pht':json.load(open(RES/'pht/summary.json')),'vision':json.load(open(RES/'vision/summary.json')),'pde':json.load(open(RES/'pde/summary.json')),'uq':json.load(open(RES/'uq/summary.json')),'bdd100k':json.load(open(RES/'real_data/bdd100k_gate.json')),'statistics':stats}
    cp=RES/'real_data/cmapss_compact_summary.json'
    combined['cmapss']=json.load(open(cp)) if cp.exists() else {'status':'pending'}
    (RES/'v11_results.json').write_text(json.dumps(combined,indent=2),encoding='utf-8')
if __name__=='__main__':main()
