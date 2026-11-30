"""Operational v4: choose the largest safe expiry once at decision issuance."""
from __future__ import annotations

import csv
import json
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter

import numpy as np

from pht_abc_pinn_v3.operational import (
    DecisionSnapshot, certify_expiry, validate_completion,
    finite_event_mass, conditional_remaining_risk,
)

HORIZON=20.
THRESHOLDS=(.2,.5,.8)
COMPLETIONS=(0.,1.,3.,5.,8.,10.,15.,19.)
GRID=(1.,5.,10.,19.)


def _csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _largest_certificate(snapshot, fh, mass, candidates):
    certificates=[]
    for d in candidates:
        cert=certify_expiry(snapshot,fh,mass(d),d)
        if cert is not None:certificates.append(cert)
    return max(certificates,key=lambda c:c.deadline) if certificates else None


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);rows=[];started=perf_counter()
    checks={"harmful_accepts":0,"snapshot_violations":0,"max_deadline_not_monotone":0}
    for seed in seeds:
        rng=np.random.default_rng(71_000_000+int(seed))
        for case in range(100):
            times=rng.integers(1,3001,48);weights=rng.integers(1,21,48);z=int(weights.sum())
            mass=lambda t: finite_event_mass(times,weights,t)/z
            fh=mass(HORIZON)
            for threshold in THRESHOLDS:
                snap=DecisionSnapshot(f"v4-{seed}-{case}","h1","fixed-plan",HORIZON,threshold)
                cert_fixed5=certify_expiry(snap,fh,mass(5),5)
                cert_grid=_largest_certificate(snap,fh,mass,GRID)
                cert_completion=_largest_certificate(snap,fh,mass,[d for d in COMPLETIONS if d<HORIZON])
                if cert_grid and cert_fixed5:
                    checks["max_deadline_not_monotone"]+=int(cert_grid.deadline<cert_fixed5.deadline)
                for delay in COMPLETIONS:
                    fd=mass(delay);risk=conditional_remaining_risk(fh,fd);beneficial=risk>Q(threshold)
                    for method,cert in (("fixed5",cert_fixed5),("grid_max",cert_grid),("completion_grid_max",cert_completion)):
                        result=validate_completion(cert,snap,delay)
                        harmful=bool(result["accepted"] and not beneficial)
                        checks["harmful_accepts"]+=int(harmful)
                        changed=DecisionSnapshot(snap.posterior_version,"h2",snap.plan_id,snap.horizon,snap.threshold)
                        checks["snapshot_violations"]+=int(validate_completion(cert,changed,delay)["accepted"])
                        rows.append({"data_seed":int(seed),"case":case,"threshold":threshold,"completion_delay":delay,
                                     "method":method,"certificate_available":int(cert is not None),
                                     "expiry":None if cert is None else float(cert.deadline),"accepted":int(result["accepted"]),
                                     "beneficial":int(beneficial),"harmful":int(harmful),
                                     "conservative_decline":int(beneficial and not result["accepted"]),
                                     "initial_probability":float(fh),"remaining_probability":float(risk)})
    if any(checks.values()):raise AssertionError(checks)
    _csv(out/"expiry_cases.csv",rows)
    summary=[]
    for method in ("fixed5","grid_max","completion_grid_max"):
        s=[r for r in rows if r["method"]==method]
        beneficial=sum(r["beneficial"] for r in s);accepted=sum(r["accepted"] for r in s)
        summary.append({"method":method,"rows":len(s),"accepted":accepted,"beneficial":beneficial,
                        "harmful":sum(r["harmful"] for r in s),"conservative_declines":sum(r["conservative_decline"] for r in s),
                        "beneficial_recall":accepted/beneficial if beneficial else None,
                        "mean_expiry_when_available":float(np.mean([r["expiry"] for r in s if r["expiry"] is not None]))})
    result={"module":"operational_v4","config":{"seeds":list(map(int,seeds)),"horizon":HORIZON,"thresholds":list(THRESHOLDS),
                 "completions":list(COMPLETIONS),"fixed_grid":list(GRID)},"summary":summary,"checks":checks,
            "elapsed_seconds":perf_counter()-started,
            "scope":["The maximum expiry is selected once at issuance from a predeclared finite grid.",
                     "All probabilities are exact rational masses in the generated finite-law model.",
                     "This does not provide a field posterior-CDF enclosure or hardware deadline guarantee."]}
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
