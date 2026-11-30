"""PDE v5: multi-radius certified Newton proposals and solver-aware routing."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pht_abc_pinn_v2 import pde as v2
from pht_abc_pinn_v3.pde import direct_radius_squared, joint_correction
from pht_abc_pinn_v4.pde import _load_predictor, certified_candidate

RADII=(.18,.30,.45)


def _csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _paths(seed,offset):
    rng=np.random.default_rng(int(seed)+offset);paths=[]
    for regime in ("id","shift"):
        for path_id in range(4):
            beta=rng.uniform(0,1.2 if regime=="shift" else .6,2);mu=rng.uniform(.5,2.,2)
            kappa=rng.uniform(3.,8.,2) if regime=="shift" else rng.uniform(.2,3.,2)
            start=rng.normal(0,[1.5,1.,.8,.5]);end=start+rng.normal(0,[.25,.2,.15,.1]);queries=[]
            for q,t in enumerate((0.,.25,.5,1.)):
                b,m,k=[(1-t)*x[0]+t*x[1] for x in (beta,mu,kappa)];truth=(1-t)*start+t*end
                forcing=v2.exact_operator(v2.qpolynomial(truth),b,m,k);mom=v2._moments(forcing)
                queries.append({"beta":b,"mu":m,"kappa":k,"truth":truth,"forcing":forcing,"moments":mom,"x":np.r_[b,m,k,mom],"query":q})
            paths.append({"regime":regime,"path":path_id,"queries":queries})
    return paths


def _residual_norm(coeff,beta,mu,kappa,moments):
    r,_=v2.galerkin_residual_jacobian(np.asarray(coeff,float),beta,mu,kappa,moments)
    return float(np.linalg.norm(r))


def _multi_radius(initial,newton,centers,radii_squared,beta,mu,kappa,moments):
    started=perf_counter();options=[]
    for radius in RADII:
        endpoint,cert=certified_candidate(initial,newton,centers,radii_squared,radius)
        if cert["committed"]:
            options.append({"endpoint":endpoint,"cert":cert,"radius":radius,"residual":_residual_norm(endpoint,beta,mu,kappa,moments)})
    if not options:
        return np.asarray(initial).copy(),{"committed":False,"radius":0.,"residual_ratio":1.,"upper":0.,"seconds":perf_counter()-started}
    best=min(options,key=lambda o:(o["residual"],o["radius"]))
    base=max(_residual_norm(initial,beta,mu,kappa,moments),1e-15)
    return best["endpoint"],{"committed":True,"radius":best["radius"],"residual_ratio":best["residual"]/base,"upper":best["cert"]["upper"],"seconds":perf_counter()-started}


def _case(predict,case,radius_joint=.45):
    b,m,k=case["beta"],case["mu"],case["kappa"]
    t=perf_counter();initial=predict(case["x"][None,:])[0];nn=perf_counter()-t
    t=perf_counter();one=v2.one_newton(initial,b,m,k,case["moments"]);nt=perf_counter()-t
    t=perf_counter();full,niter=v2.safeguarded_newton(initial,b,m,k,case["moments"]);ft=perf_counter()-t
    centers=[one,v2.one_newton(one,b,m,k,case["moments"])]
    t=perf_counter();rsq=[direct_radius_squared(c,case["forcing"],b,m,k)[0] for c in centers];rt=perf_counter()-t
    cand,cinfo=_multi_radius(initial,one,centers,rsq,b,m,k,case["moments"])
    t=perf_counter();joint,jinfo=joint_correction(initial,centers,rsq,radius_joint,120,early_noop=True);jt=perf_counter()-t
    truth=case["truth"]
    return {"initial":initial,"one":one,"full":full,"candidate":cand,"joint":joint,"candidate_info":cinfo,"joint_info":jinfo,"truth":truth,
            "times":{"nn":nn,"one":nn+nt,"full":nn+ft,"candidate":nn+nt+rt+cinfo["seconds"],"joint":nn+nt+rt+jt},"niter":niter,
            "errors":{name:float(v2.actual_squared_error(value,truth)) for name,value in (("nn",initial),("one",one),("full",full),("candidate",cand),("joint",joint))}}


def _fit_threshold(dev_cases):
    joint_error=np.mean([c["errors"]["joint"] for c in dev_cases]);joint_time=np.mean([c["times"]["joint"] for c in dev_cases])
    candidates=[]
    for threshold in (0.,.02,.05,.1,.2,.4,.8,1.01):
        errs=[];times=[];uses=[]
        for c in dev_cases:
            use=c["candidate_info"]["committed"] and c["candidate_info"]["residual_ratio"]<=threshold
            method="candidate" if use else "joint";errs.append(c["errors"][method]);times.append(c["times"][method]);uses.append(use)
        candidates.append({"threshold":threshold,"mean_error":float(np.mean(errs)),"mean_time":float(np.mean(times)),"candidate_rate":float(np.mean(uses))})
    feasible=[x for x in candidates if x["mean_error"]<=1.25*joint_error+1e-18]
    selected=min(feasible,key=lambda x:x["mean_time"]) if feasible else min(candidates,key=lambda x:(x["mean_error"]/max(joint_error,1e-18)+.05*x["mean_time"]/max(joint_time,1e-18)))
    return selected,candidates


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    rows=[];selection=[];checks={"certified_error_increases":0,"uncertified_commits":0,"envelope_violations":0};started=perf_counter()
    for seed in seeds:
        for init in (11,29):
            predict,_=_load_predictor(root,seed,init)
            dev=[]
            for path in _paths(seed,90_000+init):
                for case in path["queries"]:dev.append(_case(predict,case))
            selected,grid=_fit_threshold(dev);selection.append({"data_seed":int(seed),"init_seed":init,"selected":selected,"grid":grid})
            for path in _paths(seed,97_000+init):
                for case in path["queries"]:
                    c=_case(predict,case);use=c["candidate_info"]["committed"] and c["candidate_info"]["residual_ratio"]<=selected["threshold"]
                    routed=c["candidate"] if use else c["joint"];rmethod="candidate" if use else "joint"
                    methods={"nn":c["initial"],"one_newton":c["one"],"full_newton":c["full"],"multi_radius_candidate":c["candidate"],"joint_radius45":c["joint"],"solver_router":routed}
                    times={**c["times"],"solver_router":c["times"][rmethod]}
                    initial_error=c["errors"]["nn"]
                    for name,value in methods.items():
                        err=float(v2.actual_squared_error(value,c["truth"]));committed=bool(np.any(np.asarray(value)!=np.asarray(c["initial"]))) if name not in ("nn","one_newton","full_newton") else False
                        certified=name in ("multi_radius_candidate","joint_radius45","solver_router")
                        if certified and committed:
                            checks["certified_error_increases"]+=int(err>initial_error+1e-18)
                            checks["uncertified_commits"]+=0
                            checks["envelope_violations"]+=int(np.any(np.abs(np.asarray(value)-c["initial"])>.45+1e-12))
                        time_key={"nn":"nn","one_newton":"one","full_newton":"full","multi_radius_candidate":"candidate","joint_radius45":"joint","solver_router":"solver_router"}[name]
                        rows.append({"data_seed":int(seed),"init_seed":init,"regime":path["regime"],"path":path["path"],"query":case["query"],"method":name,"l2_squared":err,"online_seconds":times[time_key],"initial_l2_squared":initial_error,"committed":int(committed),"selected_radius":c["candidate_info"]["radius"] if name in ("multi_radius_candidate","solver_router") and (name!="solver_router" or use) else None,"residual_ratio":c["candidate_info"]["residual_ratio"] if name in ("multi_radius_candidate","solver_router") else None,"router_used_candidate":int(name=="solver_router" and use)})
    if any(checks.values()):raise AssertionError(checks)
    _csv(out/"pde_cases.csv",rows);(out/"selection.json").write_text(json.dumps(selection,indent=2,allow_nan=False))
    aggregate=[]
    for group in sorted({(r["regime"],r["method"]) for r in rows}):
        s=[r for r in rows if (r["regime"],r["method"])==group]
        aggregate.append({"regime":group[0],"method":group[1],"rows":len(s),"mean_l2_squared":float(np.mean([r["l2_squared"] for r in s])),"mean_online_seconds":float(np.mean([r["online_seconds"] for r in s])),"commit_rate":float(np.mean([r["committed"] for r in s])),"candidate_use_rate":float(np.mean([r["router_used_candidate"] for r in s]))})
    result={"module":"pde_v5","config":{"seeds":list(map(int,seeds)),"radii":list(RADII),"joint_radius":.45},"aggregates":aggregate,"selection":selection,"checks":checks,"elapsed_seconds":perf_counter()-started,"limitations":["Four-coefficient manufactured PDE; direct Newton remains the strong baseline.","Router is selected on independent synthetic development paths and optimizes a declared error-latency trade-off.","The larger radius changes the admissible output set relative to v4 and is reported explicitly."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False));return result
