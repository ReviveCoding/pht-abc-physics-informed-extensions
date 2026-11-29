"""v12 PDE: pre-solve router trained on frozen v11 trajectories with a seed-held-out evaluation."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from pht_abc_pinn_v8.pde import _grid,_forcing,_fit_surrogate,_predict,_features,_cert
from pht_abc_pinn_v9.pde import _sample,_random_truth
from pht_abc_pinn_v11.pde import _pod_fit,_pod_predict,_sequential
from .common import csv_write,dump_json,aggregate,seed_all

METHODS=("cold_qoi","learned_qoi","pod_qoi","previous_qoi")
CONDITIONS=("id","shift","random_field","sequential_path")
TRAIN_SEEDS=(2101,2102,2103,2104,2105);TEST_SEEDS=(2106,2107,2108,2109,2110)

def _projection_residual(B,f):
    c=np.linalg.lstsq(B,f,rcond=None)[0];return float(np.linalg.norm(f-B@c)/max(np.linalg.norm(f),1e-12))

def _query_records(root):
    L,B,q,lam_min=_grid(128);train=np.vstack([_sample(30,150_000_000+s,False) for s in (1801,1802,1803,1804,1805)]);_,utrain,ct=_forcing(L,B,train);coef=_fit_surrogate(train,ct);podmean,podbasis,podmodel=_pod_fit(train,utrain,rank=10);records={}
    for seed in TRAIN_SEEDS+TEST_SEEDS:
      for ci,cond in enumerate(CONDITIONS):
        pars=_sequential(3,151_000_000+seed) if cond=="sequential_path" else _sample(2,151_000_000+seed*10+ci,cond!="id")
        if cond=="random_field":f,truth,_=_random_truth(L,B,pars,152_000_000+seed)
        else:f,truth,_=_forcing(L,B,pars)
        learned=_predict(B,coef,pars);pod=_pod_predict(podmean,podbasis,podmodel,pars);previous=np.zeros(L.shape[0]);prev_p=None
        for j,p in enumerate(pars):
            fj=f[:,j];d,mu,k=p[:3];starts={"cold_qoi":np.zeros(L.shape[0]),"learned_qoi":learned[:,j],"pod_qoi":pod[:,j],"previous_qoi":previous};proj=_projection_residual(B,fj);cont=float(np.linalg.norm(p-prev_p)) if prev_p is not None else 10.
            for method,u in starts.items():
                _,qb,res=_cert(L,u,fj,d,mu,k,q,lam_min);oh=np.zeros(len(METHODS));oh[METHODS.index(method)]=1;records[(seed,cond,j,method)]=np.r_[p,proj,cont,res,np.log10(max(qb,1e-30)),oh]
            previous=truth[:,j].copy();prev_p=p.copy()
    return records

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);t0=perf_counter();seed_all(131);root=Path(__file__).resolve().parents[2];path=root/'selected_results/v11/pde_cases.csv';df=pd.read_csv(path);features=_query_records(root)
    X=[];yt=[];yc=[]
    for r in df[df.data_seed.isin(TRAIN_SEEDS)].itertuples():
        f=np.r_[features[(r.data_seed,r.condition,r.case,r.method)],np.log10(r.qoi_tolerance)];X.append(f);yc.append(int(r.certified));cold=float(df[(df.data_seed==r.data_seed)&(df.condition==r.condition)&(df.case==r.case)&(df.qoi_tolerance==r.qoi_tolerance)&(df.method=='cold_qoi')].seconds.iloc[0]);yt.append(np.log(max(r.seconds,1e-6)) if r.certified else np.log(max(2*cold,1e-6)))
    X=np.asarray(X);yt=np.asarray(yt);yc=np.asarray(yc);tm=HistGradientBoostingRegressor(max_depth=3,learning_rate=.04,max_iter=240,l2_regularization=5.,random_state=132).fit(X,yt);cm=HistGradientBoostingClassifier(max_depth=3,learning_rate=.04,max_iter=220,l2_regularization=5.,random_state=133).fit(X,yc)
    rows=[];decisions=[];checks={"unsafe_commits":0,"fallbacks":0,"unattainable":0}
    for key,g in df[df.data_seed.isin(TEST_SEEDS)].groupby(['data_seed','condition','case','qoi_tolerance']):
        seed,cond,case,tol=key;g=g.set_index('method').loc[list(METHODS)];XF=np.vstack([np.r_[features[(seed,cond,case,m)],np.log10(tol)] for m in METHODS]);pt=np.exp(tm.predict(XF));pc=cm.predict_proba(XF)[:,1];cert=g.certified.to_numpy(bool);times=g.seconds.to_numpy(float);feas=np.flatnonzero(pc>=.8);chosen=int(feas[np.argmin(pt[feas])]) if len(feas) else 0;oracle=int(np.argmin(np.where(cert,times,np.inf))) if cert.any() else 0;final=chosen;secs=times[chosen];fallback=0
        if not cert[chosen]:fallback=1;checks['fallbacks']+=1;final=0;secs+=times[0]
        if not cert.any():checks['unattainable']+=1
        if not cert[final]:checks['unsafe_commits']+=1
        for policy,idx,ss in (("cold",0,times[0]),("router",final,secs),("oracle",oracle,times[oracle] if cert.any() else times[0])):rows.append({"data_seed":seed,"condition":cond,"case":case,"qoi_tolerance":tol,"policy":policy,"method":METHODS[idx],"seconds":float(ss),"certified":int(cert[idx])})
        decisions.append({"data_seed":seed,"condition":cond,"case":case,"qoi_tolerance":tol,"selected":METHODS[chosen],"final":METHODS[final],"oracle":METHODS[oracle],"fallback":fallback,"predicted_cert_probability":float(pc[chosen]),"predicted_seconds":float(pt[chosen]),"actual_seconds":float(times[chosen]),"actual_certified":int(cert[chosen])})
    if checks['unsafe_commits']:raise AssertionError(checks)
    csv_write(out/'policy_cases.csv',rows);csv_write(out/'decisions.csv',decisions);agg=aggregate(rows,["condition","qoi_tolerance","policy"],["seconds","certified"]);router=np.asarray([r['seconds'] for r in rows if r['policy']=='router']);cold=np.asarray([r['seconds'] for r in rows if r['policy']=='cold']);oracle=np.asarray([r['seconds'] for r in rows if r['policy']=='oracle'])
    result={"module":"pde_pre_solve_router","evaluation":"Frozen v11 trajectories, train seeds 2101-2105 and held-out seeds 2106-2110.","aggregate":agg,"overall":{"router_seconds":float(router.mean()),"cold_seconds":float(cold.mean()),"oracle_seconds":float(oracle.mean()),"router_vs_cold_speedup":float(cold.mean()/router.mean()),"oracle_gap_recovered":float((cold.mean()-router.mean())/max(cold.mean()-oracle.mean(),1e-12))},"checks":checks,"training_rows":len(X),"elapsed_seconds":perf_counter()-t0,"limitations":["Post-hoc router feasibility study on frozen manufactured trajectories.","The seed split is held out but the experiment family and methods are inherited from v11.","Uncertified selections always fall back to cold and are never committed."]};dump_json(out/'summary.json',result);return result
