"""PDE v4: Newton proposals with exact single-ball acceptance.

A cheap Newton candidate is clipped to the original output trust box and is
committed only when an exact rational single-ball certificate proves that the
squared continuous L2 error cannot increase.  Joint v3 optimization is a
fallback, not the first proposal.
"""
from __future__ import annotations

import csv
import hashlib
import json
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter

import numpy as np

from pht_abc_pinn.nn import MLP
from pht_abc_pinn_v2 import pde as v2
from pht_abc_pinn_v3.pde import (
    ResidualGramCache, direct_radius_squared, joint_correction, _pack, _q,
)

RADIUS = .18


def _csv(path, rows):
    if not rows: return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _load_predictor(root, seed, init):
    prefix=root/"results/v2/pde";mp=prefix/f"nonlinear_{seed}_{init}.npz";sp=prefix/f"nonlinear_scalers_{seed}_{init}.npz"
    model=MLP.load(mp)
    with np.load(sp) as z: scalers={k:z[k].copy() for k in z.files}
    def predict(x):
        x=np.asarray(x,float);return model.predict((x-scalers["xmean"])/scalers["xscale"])*scalers["yscale"]+scalers["ymean"]
    return predict,{"model":str(mp.relative_to(root)),"sha256":hashlib.sha256(mp.read_bytes()).hexdigest()}


def _fresh_paths(seed):
    rng=np.random.default_rng(int(seed)+77_119)
    paths=[]
    for regime in ("id","shift"):
        for path_id in range(4):
            beta=rng.uniform(0,1.2 if regime=="shift" else .6,2)
            mu=rng.uniform(.5,2.,2)
            kappa=rng.uniform(3.,8.,2) if regime=="shift" else rng.uniform(.2,3.,2)
            start=rng.normal(0,[1.5,1.,.8,.5]);end=start+rng.normal(0,[.25,.2,.15,.1])
            queries=[]
            for q,t in enumerate((0.,.25,.5,1.)):
                b,m,k=[(1-t)*x[0]+t*x[1] for x in (beta,mu,kappa)]
                truth=(1-t)*start+t*end;forcing=v2.exact_operator(v2.qpolynomial(truth),b,m,k)
                moments=v2._moments(forcing)
                queries.append({"beta":b,"mu":m,"kappa":k,"truth":truth,"forcing":forcing,"moments":moments,
                                "x":np.r_[b,m,k,moments],"query":q,"fraction":t})
            paths.append({"regime":regime,"path":path_id,"queries":queries})
    return paths


def exact_single_ball_certificate(initial, endpoint, center, radius_squared):
    """Exact check of ||e+delta||^2-||e||^2 <= 0 for every truth in one ball."""
    initial=list(map(_q,initial));endpoint=list(map(_q,endpoint));center=list(map(_q,center));rsq=_q(radius_squared)
    delta=[z-v for z,v in zip(endpoint,initial)]
    if not any(delta):
        return {"accepted":True,"strict":False,"a":Q(0),"b":Q(0),"upper_float":0.}
    delta_sq=v2.qinner(v2.qpolynomial(delta),v2.qpolynomial(delta))
    v_minus_w=[v-w for v,w in zip(initial,center)]
    a=delta_sq+2*v2.qinner(v2.qpolynomial(v_minus_w),v2.qpolynomial(delta))
    b=rsq*delta_sq
    accepted=bool(a<=0 and a*a>=4*b)
    strict=bool(accepted and (a*a>4*b or a<0 and b==0))
    upper=float(a)+2*np.sqrt(float(b))
    return {"accepted":accepted,"strict":strict,"a":a,"b":b,"upper_float":upper,
            "delta_squared":delta_sq}


def certified_candidate(initial, candidate, centers, radii_squared, radius=RADIUS):
    endpoint=np.clip(np.asarray(candidate,float),np.asarray(initial)-radius,np.asarray(initial)+radius)
    reports=[]
    for j,(center,rsq) in enumerate(zip(centers,radii_squared)):
        cert=exact_single_ball_certificate(initial,endpoint,center,rsq)
        reports.append({"ball":j,"accepted":cert["accepted"],"strict":cert["strict"],"upper":cert["upper_float"],
                        "a":_pack(cert["a"]),"b":_pack(cert["b"])})
    accepted=[r for r in reports if r["accepted"]]
    if not accepted:
        return np.asarray(initial,float).copy(),{"committed":False,"accepted_ball":None,"reports":reports,"upper":0.}
    best=min(accepted,key=lambda r:r["upper"])
    return endpoint,{"committed":bool(np.any(endpoint!=np.asarray(initial))),"accepted_ball":best["ball"],
                     "reports":reports,"upper":best["upper"]}


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    rows=[];checks={"certified_error_increases":0,"uncertified_commits":0,"envelope_violations":0,
                    "hybrid_worse_than_joint_actual":0};provenance=[];started=perf_counter()
    for seed in seeds:
        paths=_fresh_paths(seed)
        for init in (11,29):
            predict,prov=_load_predictor(root,seed,init);provenance.append({"seed":seed,"init":init,**prov})
            for path in paths:
                origin=path["queries"][0];initial0=predict(origin["x"][None,:])[0]
                w1=v2.one_newton(initial0,origin["beta"],origin["mu"],origin["kappa"],origin["moments"])
                w2=v2.one_newton(w1,origin["beta"],origin["mu"],origin["kappa"],origin["moments"])
                caches=[ResidualGramCache.build(w) for w in (w1,w2)]
                for case in path["queries"]:
                    beta,mu,kappa=case["beta"],case["mu"],case["kappa"]
                    t0=perf_counter();initial=predict(case["x"][None,:])[0];nn_seconds=perf_counter()-t0
                    t0=perf_counter();coarse=v2.one_newton(initial,beta,mu,kappa,case["moments"]);newton_seconds=perf_counter()-t0
                    t0=perf_counter();full,niter=v2.safeguarded_newton(initial,beta,mu,kappa,case["moments"]);full_seconds=perf_counter()-t0
                    fresh_centers=[coarse,v2.one_newton(coarse,beta,mu,kappa,case["moments"])]
                    t0=perf_counter();fresh_rsq=[direct_radius_squared(c,case["forcing"],beta,mu,kappa)[0] for c in fresh_centers];fresh_radius_seconds=perf_counter()-t0
                    t0=perf_counter();fresh_candidate,fresh_cert=certified_candidate(initial,coarse,fresh_centers,fresh_rsq);fresh_candidate_seconds=perf_counter()-t0
                    t0=perf_counter();fresh_joint,fresh_joint_info=joint_correction(initial,fresh_centers,fresh_rsq,RADIUS,120,early_noop=True);fresh_joint_seconds=perf_counter()-t0
                    t0=perf_counter();cache_rsq=[c.radius_squared(case["forcing"],beta,mu,kappa)[0] for c in caches];cache_radius_seconds=perf_counter()-t0
                    t0=perf_counter();cache_candidate,cache_cert=certified_candidate(initial,coarse,[c.center for c in caches],cache_rsq);cache_candidate_seconds=perf_counter()-t0
                    t0=perf_counter();cache_joint,cache_joint_info=joint_correction(initial,[c.center for c in caches],cache_rsq,RADIUS,120,early_noop=True);cache_joint_seconds=perf_counter()-t0
                    # Hybrid uses Newton proposal if certified; otherwise exactly the matched joint fallback.
                    fresh_hybrid=fresh_candidate if fresh_cert["committed"] else fresh_joint
                    cache_hybrid=cache_candidate if cache_cert["committed"] else cache_joint
                    truth=case["truth"];initial_error=float(v2.actual_squared_error(initial,truth))
                    lo,hi=initial-RADIUS,initial+RADIUS
                    method_data=[
                        ("nn",initial,nn_seconds,False,True),
                        ("one_newton",coarse,nn_seconds+newton_seconds,False,True),
                        ("full_newton",full,nn_seconds+full_seconds,False,True),
                        ("fresh_newton_cert",fresh_candidate,nn_seconds+newton_seconds+fresh_radius_seconds+fresh_candidate_seconds,fresh_cert["committed"],True),
                        ("fresh_joint",fresh_joint,nn_seconds+newton_seconds+fresh_radius_seconds+fresh_joint_seconds,fresh_joint_info["committed"],fresh_joint_info["certified"]),
                        ("fresh_hybrid",fresh_hybrid,nn_seconds+newton_seconds+fresh_radius_seconds+fresh_candidate_seconds+(0 if fresh_cert["committed"] else fresh_joint_seconds),bool(np.any(fresh_hybrid!=initial)),True),
                        ("cache_newton_cert",cache_candidate,nn_seconds+newton_seconds+cache_radius_seconds+cache_candidate_seconds,cache_cert["committed"],True),
                        ("cache_joint",cache_joint,nn_seconds+cache_radius_seconds+cache_joint_seconds,cache_joint_info["committed"],cache_joint_info["certified"]),
                        ("cache_hybrid",cache_hybrid,nn_seconds+newton_seconds+cache_radius_seconds+cache_candidate_seconds+(0 if cache_cert["committed"] else cache_joint_seconds),bool(np.any(cache_hybrid!=initial)),True),
                    ]
                    for method,value,seconds,committed,certified in method_data:
                        error=float(v2.actual_squared_error(value,truth))
                        constrained=method not in ("nn","one_newton","full_newton")
                        if constrained and committed:
                            checks["certified_error_increases"]+=int(error>initial_error+1e-20)
                            checks["uncertified_commits"]+=int(not certified)
                            checks["envelope_violations"]+=int(np.any(value<lo-1e-14) or np.any(value>hi+1e-14))
                        rows.append({"data_seed":int(seed),"init_seed":init,"regime":path["regime"],"path":path["path"],"query":case["query"],
                                     "method":method,"l2_squared":error,"online_seconds":seconds,"committed":int(committed),
                                     "initial_l2_squared":initial_error,"truth_outside_envelope":int(np.any(truth<lo) or np.any(truth>hi)),
                                     "fallback_used":int(method.endswith("hybrid") and not (fresh_cert if method.startswith("fresh") else cache_cert)["committed"]),
                                     "certificate_upper": (fresh_cert["upper"] if method.startswith("fresh_newton") else cache_cert["upper"] if method.startswith("cache_newton") else None),
                                     "newton_steps":niter})
                    checks["hybrid_worse_than_joint_actual"]+=int(v2.actual_squared_error(fresh_hybrid,truth) > (v2.actual_squared_error(fresh_candidate,truth) if fresh_cert["committed"] else v2.actual_squared_error(fresh_joint,truth))+1e-20)
    safety_keys=["certified_error_increases","uncertified_commits","envelope_violations"]
    if any(checks[k] for k in safety_keys): raise AssertionError(checks)
    _csv(out/"pde_cases.csv",rows)
    aggregate=[]
    for regime in ("id","shift"):
        for method in sorted({r["method"] for r in rows}):
            s=[r for r in rows if r["regime"]==regime and r["method"]==method]
            aggregate.append({"regime":regime,"method":method,"rows":len(s),
                              "mean_l2_squared":float(np.mean([r["l2_squared"] for r in s])),
                              "mean_online_seconds":float(np.mean([r["online_seconds"] for r in s])),
                              "commits":sum(r["committed"] for r in s),"fallbacks":sum(r["fallback_used"] for r in s),
                              "truth_outside_envelope":sum(r["truth_outside_envelope"] for r in s)})
    result={"module":"pde_v4","config":{"data_seeds":list(map(int,seeds)),"radius":RADIUS,"fresh_path_offset":77119},
            "aggregates":aggregate,"checks":checks,"provenance":provenance,"elapsed_seconds":perf_counter()-started,
            "scope":["Exact rational single-ball acceptance for the stored binary64 endpoint in the declared polynomial L2 model.",
                     "Newton is a proposal only; a constrained endpoint is committed only after certification.",
                     "Full Newton remains an unconstrained direct-solver comparator.",
                     "Manufactured four-coefficient PDE paths are not a general PINN benchmark."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
