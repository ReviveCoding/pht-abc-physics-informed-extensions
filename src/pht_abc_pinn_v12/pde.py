"""v12 priority experiment: pre-solve PDE routing and certificate-reachability fallback."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.utils.extmath import randomized_svd
from pht_abc_pinn_v8.pde import _grid,_forcing,_fit_surrogate,_predict,_features,_cert
from pht_abc_pinn_v9.pde import _sample,_random_truth
from pht_abc_pinn_v10.pde import _trajectory,_pick
from pht_abc_pinn_v11.pde import _pod_fit,_pod_predict,_sequential,TOLS
from .common import SEED_POOLS,seed_all,csv_write,dump_json,aggregate,quantile_higher

METHODS=('cold','learned','pod','previous')

def _case_features(L,B,q,lam_min,p,f,starts,tol,train_mean,train_std,prev_dist):
    d,mu,k=p[:3];dist=float(np.linalg.norm((p-train_mean)/train_std));coef=np.linalg.lstsq(B,f,rcond=None)[0];fr=float(np.linalg.norm(f-B@coef)/max(np.linalg.norm(f),1e-12));common=[np.log10(tol),*p.tolist(),dist,fr,prev_dist]
    X={}
    for name,u0 in starts.items():
        eb,qb,res=_cert(L,u0,f,d,mu,k,q,lam_min);X[name]=np.asarray(common+[np.linalg.norm(u0)/np.sqrt(len(u0)),eb,qb,res],float)
    return X

def _generate_cases(L,B,q,lam_min,coef,podmean,podbasis,podmodel,seeds,training=False):
    cases=[];train_mean=None;train_std=None
    for seed in seeds:
      for ci,cond in enumerate(('id','shift','random_field','sequential_path')):
        if cond=='sequential_path':pars=_sequential(2,181_000_000+seed)
        else:pars=_sample(1,181_000_000+seed*10+ci,cond!='id')
        if cond=='random_field':f,truth,_=_random_truth(L,B,pars,182_000_000+seed)
        else:f,truth,_=_forcing(L,B,pars)
        learned=_predict(B,coef,pars);pod=_pod_predict(podmean,podbasis,podmodel,pars);previous=np.zeros(L.shape[0]);prevp=None
        for j,p in enumerate(pars):
            fj=f[:,j];ut=truth[:,j];starts={'cold':np.zeros_like(ut),'learned':learned[:,j],'pod':pod[:,j],'previous':previous};tr={};fb=0
            for name,u0 in starts.items():tr[name],z=_trajectory(L,u0,fj,p[0],p[1],p[2],q,lam_min,maxiter=6);fb+=z
            ext,z=_trajectory(L,np.zeros_like(ut),fj,p[0],p[1],p[2],q,lam_min,maxiter=12);fb+=z;previous=tr['cold'][-1]['u'].copy();prev_dist=10. if prevp is None else float(np.linalg.norm(p-prevp));prevp=p.copy()
            cases.append({'seed':seed,'condition':cond,'case':j,'p':p,'f':fj,'truth':ut,'starts':starts,'traj':tr,'cold_ext':ext,'prev_dist':prev_dist,'fallbacks':fb})
    return cases

def run_experiment(output_dir,seeds=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);seed_all(113);t0=perf_counter();seeds=tuple(seeds or SEED_POOLS['confirmation']);L,B,q,lam_min=_grid(64)
    train=np.vstack([_sample(30,180_000_000+s,False) for s in SEED_POOLS['training']]);_,utrain,ct=_forcing(L,B,train);coef=_fit_surrogate(train,ct);podmean,podbasis,podmodel=_pod_fit(train,utrain,rank=10);tm=train.mean(0);ts=train.std(0)+1e-6
    trcases=_generate_cases(L,B,q,lam_min,coef,podmean,podbasis,podmodel,SEED_POOLS['training'][:2]+SEED_POOLS['development'][:2]);calcases=_generate_cases(L,B,q,lam_min,coef,podmean,podbasis,podmodel,SEED_POOLS['calibration'][:2]);testcases=_generate_cases(L,B,q,lam_min,coef,podmean,podbasis,podmodel,seeds)
    X={m:[] for m in METHODS};yt={m:[] for m in METHODS};yc={m:[] for m in METHODS}
    for c in trcases:
      for tol in TOLS:
        feats=_case_features(L,B,q,lam_min,c['p'],c['f'],c['starts'],tol,tm,ts,c['prev_dist'])
        for m in METHODS:
            rec,cert=_pick(c['traj'][m],tol);X[m].append(feats[m]);yt[m].append(np.log1p(rec['seconds']));yc[m].append(int(cert))
    time_models={m:HistGradientBoostingRegressor(loss='absolute_error',max_depth=3,learning_rate=.05,max_iter=160,l2_regularization=2.,random_state=120+i).fit(np.vstack(X[m]),np.asarray(yt[m])) for i,m in enumerate(METHODS)}
    cert_models={}
    for i,m in enumerate(METHODS):
        y=np.asarray(yc[m]);cert_models[m]=None if len(np.unique(y))<2 else HistGradientBoostingClassifier(max_depth=3,learning_rate=.05,max_iter=120,l2_regularization=2.,random_state=130+i).fit(np.vstack(X[m]),y)
    # one-sided time calibration
    tq={m:[] for m in METHODS}
    for c in calcases:
      for tol in TOLS:
        feats=_case_features(L,B,q,lam_min,c['p'],c['f'],c['starts'],tol,tm,ts,c['prev_dist'])
        for m in METHODS:
            rec,cert=_pick(c['traj'][m],tol);tq[m].append(np.log1p(rec['seconds'])-time_models[m].predict(feats[m][None])[0])
    tq={m:quantile_higher(v,.9) for m,v in tq.items()}
    rows=[];dec=[];checks={'bound_violations':0,'linear_fallbacks':0,'uncertified_after_fallback':0}
    for c in testcases:
      checks['linear_fallbacks']+=c['fallbacks']
      for tol in TOLS:
        feats=_case_features(L,B,q,lam_min,c['p'],c['f'],c['starts'],tol,tm,ts,c['prev_dist']);pred={};prob={}
        for m in METHODS:
            pred[m]=float(np.expm1(time_models[m].predict(feats[m][None])[0]+tq[m]));cm=cert_models[m];prob[m]=float(cm.predict_proba(feats[m][None])[0,1]) if cm is not None else float(np.mean(yc[m]))
        eligible=[m for m in METHODS if prob[m]>=.8];chosen=min(eligible,key=lambda m:pred[m]) if eligible else 'cold'
        actual={};certs={};qerrs={}
        for m in METHODS:
            rec,cert=_pick(c['traj'][m],tol);actual[m]=rec['seconds'];certs[m]=cert;qerrs[m]=abs(q@(rec['u']-c['truth']))
            if cert and qerrs[m]>rec['qbound']+1e-10:checks['bound_violations']+=1
        oracle=min([m for m in METHODS if certs[m]],key=lambda m:actual[m]) if any(certs.values()) else 'cold_ext'
        use=chosen;fallback=False
        if not certs[use]:
            rec,cert=_pick(c['cold_ext'],tol);use='cold_ext';fallback=True;actual['cold_ext']=rec['seconds'];certs['cold_ext']=cert;qerrs['cold_ext']=abs(q@(rec['u']-c['truth']))
            if not cert:checks['uncertified_after_fallback']+=1
            if cert and qerrs['cold_ext']>rec['qbound']+1e-10:checks['bound_violations']+=1
        # label-based descriptive v11 rule for comparison
        cond=c['condition'];rule='cold'
        if tol<=1e-8 and cond=='id':rule='learned'
        elif tol==1e-8 and cond=='shift':rule='learned'
        elif tol<=1e-8 and cond=='sequential_path':rule='pod'
        elif tol==1e-6 and cond=='random_field':rule='previous'
        if not certs.get(rule,False):rule='cold_ext' if certs.get('cold_ext',False) else 'cold'
        for policy,m in [('cold','cold'),('learned_router',use),('descriptive_rule',rule),('oracle',oracle)]:
            sec=actual[m] if m in actual else _pick(c['cold_ext'],tol)[0]['seconds'];cert=int(certs.get(m,False));rows.append({'seed':c['seed'],'condition':cond,'case':c['case'],'tolerance':tol,'policy':policy,'method':m,'seconds':sec,'certified':cert,'fallback':int(policy=='learned_router' and fallback)})
        dec.append({'seed':c['seed'],'condition':cond,'case':c['case'],'tolerance':tol,'chosen':chosen,'executed':use,'oracle':oracle,'prob':prob,'predicted_upper_time':pred})
    agg=aggregate(rows,['condition','tolerance','policy'],['seconds','certified','fallback']);csv_write(out/'cases.csv',rows);dump_json(out/'decisions.json',dec)
    # policy summary across all conditions/tolerances
    pol=[]
    for p in ('cold','learned_router','descriptive_rule','oracle'):
        z=[r for r in rows if r['policy']==p];pol.append({'policy':p,'mean_seconds':float(np.mean([r['seconds'] for r in z])),'certified_rate':float(np.mean([r['certified'] for r in z])),'fallback_rate':float(np.mean([r['fallback'] for r in z]))})
    result={'experiment':'pde_pre_solve_router','aggregate':agg,'policy_summary':pol,'time_calibration_q':tq,'checks':checks,'elapsed_seconds':perf_counter()-t0,'limitations':['Manufactured 4,096-DOF routing benchmark derived from the v11 16,384-DOF family.','Descriptive rule uses condition labels and is diagnostic.','Learned router uses initial residual, forcing out-of-subspace ratio, tolerance, and continuity features.']};dump_json(out/'summary.json',result);return result
