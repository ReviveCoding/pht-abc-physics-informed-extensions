"""v12 priority experiment: richer observation actions for threshold-certification UQ."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import math
import numpy as np
from scipy.special import ndtr
from .common import SEED_POOLS,seed_all,csv_write,dump_json,aggregate,paired_ci

H=10.;Z=2.638257273476751
ACTIONS={
 'short':(1.0,3.0),
 'sensor':(2.0,1.6),
 'long':(4.0,1.0),
 'inspection':(6.0,.45),
}

def _cohort(seed,condition,n=24):
    rng=np.random.default_rng(seed);typ=rng.binomial(1,.38 if condition=='id' else .25,n);life=rng.normal(7.5+5.5*typ,2.0 if condition=='id' else 2.6,n);life=np.maximum(0,life)
    pred_sd=rng.uniform(2.0,4.5,n)*(1.0 if condition=='id' else 1.25);bias=0. if condition=='id' else -1.8
    mu=life+bias+rng.normal(0,pred_sd);var=pred_sd**2;quality=rng.uniform(.6,1.8,n);return life,mu,var,quality

def _lower(mu,var):return mu-Z*np.sqrt(np.maximum(var,1e-12))
def _update(mu,var,y,r):
    k=var/(var+r);return mu+k*(y-mu),var*(1-k)
def _action_noise(name,quality):
    base=ACTIONS[name][1]
    if name=='sensor':return base/max(quality,.25)
    return base

def _cross_prob(mu,var,name,quality):
    r=_action_noise(name,quality)**2;vnew=var*r/(var+r);k=var/(var+r);vm=k*k*(var+r);thr=H+Z*math.sqrt(max(vnew,1e-12));return float(ndtr((mu-thr)/math.sqrt(max(vm,1e-12))))

def _select(policy,mu,var,quality,used,remain,rng):
    actions=[];lb=_lower(mu,var);base=float(np.max(lb))
    for i in range(len(mu)):
      for name,(cost,_) in ACTIONS.items():
        if used[i,name] or cost>remain+1e-12:continue
        pc=_cross_prob(mu[i],var[i],name,quality[i]);r=_action_noise(name,quality[i])**2;vnew=var[i]*r/(var[i]+r);ig=.5*math.log(max(var[i]/max(vnew,1e-12),1.))
        actions.append((i,name,cost,pc,ig,lb[i]))
    if not actions:return None
    if policy=='cheapest_first':return max(actions,key=lambda a:(-a[2],a[5],a[3],-a[0]))
    if policy=='largest_lower':return max(actions,key=lambda a:(a[5],a[3]/a[2],-a[2]))
    if policy=='myopic_voi':return max(actions,key=lambda a:(a[3]/a[2],a[4]/a[2],a[5]))
    if policy=='adaptive_info':return max(actions,key=lambda a:((a[3]+.12*a[4])/a[2],a[5]))
    if policy=='random':return actions[int(rng.integers(len(actions)))]
    raise ValueError(policy)

def _run_one(seed,condition,budget,policy):
    rng=np.random.default_rng(seed+991);life,mu,var,quality=_cohort(seed,condition);used=np.zeros((len(mu),len(ACTIONS)),bool);names=list(ACTIONS);cost=0.;queries=0;first=None
    while cost<budget-1e-12 and np.max(_lower(mu,var))<H:
        choice=_select(policy,mu,var,quality,{(i,n):used[i,names.index(n)] for i in range(len(mu)) for n in names},budget-cost,rng)
        if choice is None:break
        i,name,c,pc,ig,lb=choice
        if first is None:first=(i,name)
        noise=_action_noise(name,quality[i]);y=life[i]+rng.normal(0,noise);mu[i],var[i]=_update(mu[i],var[i],y,noise**2);used[i,names.index(name)]=True;cost+=c;queries+=1
    lower=_lower(mu,var);j=int(np.argmax(lower));cert=bool(lower[j]>=H);valid=bool(life[j]>=lower[j]-1e-9);success=bool(cert and life[j]>=H);full=bool(np.max(life)>=H)
    return {'success':int(success),'certified':int(cert),'valid':int(valid),'cost':cost,'queries':queries,'best_lower':float(lower[j]),'full_information':int(full),'first_action':str(first)}

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seed_all(149);seeds=tuple(seeds or SEED_POOLS['confirmation']);policies=('random','cheapest_first','largest_lower','myopic_voi','adaptive_info');budgets=(10.,20.)
    rows=[]
    for si,seed in enumerate(seeds):
      for condition in ('id','shift'):
       for cohort in range(200):
        base=190_000_000+seed*10000+(condition=='shift')*5000+cohort
        for budget in budgets:
         for p in policies:
          z=_run_one(base,condition,budget,p);rows.append({'seed':seed,'condition':condition,'cohort':cohort,'budget':budget,'policy':p,**z})
    agg=aggregate(rows,['condition','budget','policy'],['success','certified','valid','cost','queries','best_lower','full_information']);comparisons=[]
    for cond in ('id','shift'):
      for b in budgets:
        sub=[r for r in rows if r['condition']==cond and r['budget']==b];base={(r['seed'],r['cohort']):r for r in sub if r['policy']=='cheapest_first'}
        for p in policies:
            if p=='cheapest_first':continue
            z={(r['seed'],r['cohort']):r for r in sub if r['policy']==p};d=[z[k]['success']-base[k]['success'] for k in base];dc=[z[k]['cost']-base[k]['cost'] for k in base];dis=[z[k]['first_action']!=base[k]['first_action'] for k in base]
            comparisons.append({'condition':cond,'budget':b,'policy':p,'success_difference':float(np.mean(d)),'success_ci95':paired_ci(d),'cost_difference':float(np.mean(dc)),'action_disagreement':float(np.mean(dis))})
    csv_write(out/'trials.csv',rows);csv_write(out/'comparisons.csv',comparisons);result={'experiment':'uq_richer_action_space','aggregate':agg,'comparisons':comparisons,'elapsed_seconds':perf_counter()-t0,'limitations':['Synthetic conjugate-normal action benchmark.','Full-information ceiling uses latent lifetime and is diagnostic.','Action costs and noise levels are declared simulation parameters.']};dump_json(out/'summary.json',result);return result
