"""v12 UQ: expanded observation action space with particle-posterior myopic VOI."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from .common import V12_SEEDS,csv_write,dump_json,aggregate,seed_all

BUDGETS=(5.,10.,15.)
POLICIES=("cheapest_short","remeasure_rule","myopic_voi")

def _wquantile(v,w,q):
    i=np.argsort(v);v=v[i];w=w[i];c=np.cumsum(w)/max(w.sum(),1e-15);return float(v[min(len(v)-1,np.searchsorted(c,q))])

def _lower(py,w):return np.asarray([_wquantile(py[i],w[i],.1) for i in range(len(py))])

def _cohort(seed,n=8,nparticles=128):
    rng=np.random.default_rng(seed);y=rng.normal(9.,3.,n);bvals=np.array([-3.,0.,3.]);probs=np.array([.2,.6,.2]);bi=rng.choice(3,n,p=probs);b=bvals[bi];x=y+b+rng.normal(0,1.5,n);qsignal=b+rng.normal(0,1.,n)
    py=rng.normal(9.,3.,(n,nparticles));pbi=rng.choice(3,(n,nparticles),p=probs);pb=bvals[pbi];w=np.exp(-.5*((x[:,None]-py-pb)/1.5)**2-.5*((qsignal[:,None]-pb)/1.)**2);w/=np.maximum(w.sum(1,keepdims=True),1e-15)
    return rng,y,b,py,pb,w

def _run(policy,seed,budget,horizon=10.,mc=24):
    rng,y,b,py,pb,w=_cohort(seed);actions=(("short",1.,2.5,True),("remeasure",2.,1.2,False),("precision",5.,.35,False));cost=0.;used=set();first=None;trace=[]
    while cost+1<=budget+1e-12:
        lower=_lower(py,w)
        if lower.max()>=horizon:break
        cand=[]
        for i in range(len(y)):
          for name,c,sd,bias in actions:
            if cost+c>budget+1e-12:continue
            if name!="short" and (i,name) in used:continue
            if policy=="cheapest_short" and name!="short":continue
            if policy=="remeasure_rule" and name=="precision":continue
            if policy=="myopic_voi":
                idx=rng.choice(py.shape[1],size=mc,p=w[i]);means=py[i,idx]+(pb[i,idx] if bias else 0.);obs=means+rng.normal(0,sd,mc);succ=0
                for o in obs:
                    like=np.exp(-.5*((o-(py[i]+(pb[i] if bias else 0.)))/sd)**2);nw=w[i]*like;nw/=max(nw.sum(),1e-15);z=lower.copy();z[i]=_wquantile(py[i],nw,.1);succ+=int(z.max()>=horizon)
                score=(succ/mc)/c
            else:
                lift=float(np.average(py[i],weights=w[i])-lower[i]);score=lift/c
                if policy=="remeasure_rule" and name=="remeasure":score*=1.25
            cand.append((score,i,name,c,sd,bias))
        if not cand:break
        if policy=="myopic_voi":
            choice=max(cand)
            if choice[0]<=0:
                opts=[z for z in cand if z[2]=="remeasure"] or cand;choice=max(opts,key=lambda z:np.average(py[z[1]],weights=w[z[1]])-lower[z[1]])
        else:choice=max(cand)
        score,i,name,c,sd,bias=choice
        if first is None:first=(i,name)
        obs=y[i]+(b[i] if bias else 0.)+rng.normal(0,sd);like=np.exp(-.5*((obs-(py[i]+(pb[i] if bias else 0.)))/sd)**2);w[i]*=like;w[i]/=max(w[i].sum(),1e-15);cost+=c;used.add((i,name));trace.append((i,name,c,float(_lower(py,w).max())))
    lower=_lower(py,w);return {"success":int(lower.max()>=horizon),"cost":cost,"ceiling":int(y.max()>=horizon),"first_action":str(first),"queries":len(trace),"best_lower":float(lower.max()),"trace":trace}

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seed_all(151);seeds=tuple(seeds or V12_SEEDS['confirmation']);rows=[];decisions=[]
    for seed in seeds:
      for cohort in range(50):
        base=191_000_000+seed*1000+cohort
        for budget in BUDGETS:
          for policy in POLICIES:
            r=_run(policy,base,budget);rows.append({"data_seed":seed,"cohort":cohort,"budget":budget,"policy":policy,"success":r['success'],"total_cost":r['cost'],"full_information_ceiling":r['ceiling'],"queries":r['queries'],"best_lower":r['best_lower']});decisions.append({"data_seed":seed,"cohort":cohort,"budget":budget,"policy":policy,"first_action":r['first_action'],"success":r['success'],"cost":r['cost']})
    csv_write(out/'cohorts.csv',rows);csv_write(out/'decisions.csv',decisions);agg=aggregate(rows,["budget","policy"],["success","total_cost","full_information_ceiling","queries","best_lower"])
    comparisons=[]
    for b in BUDGETS:
        base={(r['data_seed'],r['cohort']):r for r in rows if r['budget']==b and r['policy']=='cheapest_short'}
        for p in POLICIES[1:]:
            z={(r['data_seed'],r['cohort']):r for r in rows if r['budget']==b and r['policy']==p};d=np.asarray([z[k]['success']-base[k]['success'] for k in base]);dc=np.asarray([z[k]['total_cost']-base[k]['total_cost'] for k in base]);same=np.mean([next(x['first_action'] for x in decisions if x['data_seed']==k[0] and x['cohort']==k[1] and x['budget']==b and x['policy']==p)==next(x['first_action'] for x in decisions if x['data_seed']==k[0] and x['cohort']==k[1] and x['budget']==b and x['policy']=='cheapest_short') for k in base]);comparisons.append({"budget":b,"policy":p,"success_difference":float(d.mean()),"cost_difference":float(dc.mean()),"same_first_action":float(same)})
    result={"module":"uq_expanded_actions","aggregate":agg,"comparisons":comparisons,"elapsed_seconds":perf_counter()-t0,"limitations":["Synthetic particle-posterior decision problem.","Expanded actions model biased sensors, bias-free remeasurement, and precision inspection; it is a mechanism study, not a physical maintenance trial."]}
    dump_json(out/'summary.json',result);return result
