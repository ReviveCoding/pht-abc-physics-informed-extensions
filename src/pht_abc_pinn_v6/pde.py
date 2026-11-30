"""PDE v6: hard physical routing plus calibrated boundary selection.

Exact certificates still control every committed constrained endpoint.  The
learned boundary only decides whether a certified multi-radius candidate is
accurate enough to replace the more expensive joint certified correction.
"""
from __future__ import annotations

import csv,json
from pathlib import Path
from time import perf_counter
import numpy as np

from pht_abc_pinn_v2 import pde as v2
from pht_abc_pinn_v4.pde import _load_predictor
from pht_abc_pinn_v5.pde import _paths,_case,_residual_norm
from pht_abc_pinn_v6.boundary import CalibratedRegretModel

ACCURACY_RATIO=1.25


def _csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _features(c,case):
    base=_residual_norm(c["initial"],case["beta"],case["mu"],case["kappa"],case["moments"])
    info=c["candidate_info"]
    return np.array([
        np.log1p(base),
        float(info["residual_ratio"]),
        float(info["radius"]),
        float(max(0.,-info["upper"])),
        float(info["committed"]),
        float(case["beta"]),float(case["mu"]),float(case["kappa"]),
    ])


def _collect(predict,seed,offset):
    rows=[]
    for path in _paths(seed,offset):
        for case in path["queries"]:
            c=_case(predict,case);eps=1e-18
            target=np.log((c["errors"]["candidate"]+eps)/(c["errors"]["joint"]+eps))
            rows.append({"features":_features(c,case),"target":target,"case":case,"result":c,"regime":path["regime"],"path":path["path"]})
    return rows


def _fit_boundary(predict,seed,init):
    fit=_collect(predict,seed,140_000+init);cal=_collect(predict,seed,150_000+init)
    model=CalibratedRegretModel.fit(np.vstack([r["features"] for r in fit]),np.array([r["target"] for r in fit]),np.vstack([r["features"] for r in cal]),np.array([r["target"] for r in cal]),alpha=.1,ridge=.05)
    return model


def _route(c,case,boundary,mode):
    info=c["candidate_info"];comm=bool(info["committed"]);rr=float(info["residual_ratio"])
    if mode=="rule_only":
        return "candidate" if comm and rr<=.05 else "joint"
    upper=float(boundary.upper(_features(c,case)[None,:])[0])
    if mode=="learned_only":
        return "candidate" if comm and upper<=np.log(ACCURACY_RATIO) else "joint"
    if mode=="hierarchical":
        if not comm or rr>=.4:return "joint"
        if rr<=.02:return "candidate"
        return "candidate" if upper<=np.log(ACCURACY_RATIO) else "joint"
    if mode=="oracle":
        return "candidate" if comm and c["errors"]["candidate"]<=ACCURACY_RATIO*c["errors"]["joint"] and c["times"]["candidate"]<c["times"]["joint"] else "joint"
    raise ValueError(mode)


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    rows=[];sel=[];checks={"certified_error_increase":0,"uncertified_commit":0,"envelope":0};start=perf_counter()
    for seed in seeds:
        for init in (11,29):
            predict,_=_load_predictor(root,seed,init);boundary=_fit_boundary(predict,seed,init)
            sel.append({"data_seed":int(seed),"init_seed":init,"boundary_q":boundary.q,"accuracy_ratio":ACCURACY_RATIO})
            for path in _paths(seed,160_000+init):
                for case in path["queries"]:
                    c=_case(predict,case);methods={"nn":c["initial"],"one_newton":c["one"],"full_newton":c["full"],"candidate":c["candidate"],"joint":c["joint"]}
                    for mode in ("rule_only","learned_only","hierarchical","oracle"):
                        pick=_route(c,case,boundary,mode);methods[mode]=c[pick]
                    for name,val in methods.items():
                        err=float(v2.actual_squared_error(val,c["truth"]));pick=name if name in ("candidate","joint") else (_route(c,case,boundary,name) if name in ("rule_only","learned_only","hierarchical","oracle") else name)
                        tkey={"nn":"nn","one_newton":"one","full_newton":"full","candidate":"candidate","joint":"joint"}.get(pick,pick)
                        online=c["times"][tkey]
                        certified=pick in ("candidate","joint")
                        committed=certified and bool(np.any(np.asarray(val)!=np.asarray(c["initial"])))
                        if committed:
                            checks["certified_error_increase"]+=int(err>c["errors"]["nn"]+1e-18)
                            checks["envelope"]+=int(np.any(np.abs(np.asarray(val)-c["initial"])>.45+1e-12))
                        rows.append({"data_seed":int(seed),"init_seed":init,"regime":path["regime"],"path":path["path"],"query":case["query"],"method":name,"selected_method":pick,"l2_squared":err,"online_seconds":online,"committed":int(committed),"candidate_residual_ratio":float(c["candidate_info"]["residual_ratio"]),"candidate_use":int(pick=="candidate")})
    if any(checks.values()):raise AssertionError(checks)
    _csv(out/"pde_cases.csv",rows);(out/"selection.json").write_text(json.dumps(sel,indent=2,allow_nan=False))
    agg=[]
    for g in sorted({(r["regime"],r["method"]) for r in rows}):
        s=[r for r in rows if (r["regime"],r["method"])==g]
        agg.append({"regime":g[0],"method":g[1],"rows":len(s),"mean_l2_squared":float(np.mean([r["l2_squared"] for r in s])),"mean_online_seconds":float(np.mean([r["online_seconds"] for r in s])),"candidate_use_rate":float(np.mean([r["candidate_use"] for r in s])),"commit_rate":float(np.mean([r["committed"] for r in s]))})
    result={"module":"pde_v6","config":{"seeds":list(map(int,seeds)),"accuracy_ratio":ACCURACY_RATIO},"aggregates":agg,"selection":sel,"checks":checks,"elapsed_seconds":perf_counter()-start,"limitations":["Four-coefficient manufactured PDE; direct Newton remains the strong numerical baseline.","Boundary calibration is marginal for the declared synthetic paths.","Exact endpoint certificates, not the learned router, provide safety."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False));return result
