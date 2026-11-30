"""Fixed-deadline survival-only validity, exact for declared finite masses.

The certificate checks validity of a prepared decision until a preassigned
deadline. It does not estimate physical-world CDF uncertainty and cannot be
reused after changing the posterior, observation history, plan or horizon.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from fractions import Fraction as Q
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np


CONFIG={"independent_cases_per_seed":100,"support_atoms":48,"horizon":20.,
        "thresholds":[.2,.5,.8],"deadlines":[1.,5.,10.,19.],
        "completion_deadline_fractions":[0.,.5,1.,1.05],
        "scope":"Exact rational finite-law algebra and decision replay; no field-data guarantee or learned runtime policy"}


@dataclass(frozen=True)
class DecisionSnapshot:
    posterior_version:str
    history_version:str
    plan_id:str
    horizon:float
    threshold:float

    def __post_init__(self):
        if not all((self.posterior_version,self.history_version,self.plan_id)):
            raise ValueError("All state versions must be explicit")
        if not math.isfinite(self.horizon) or self.horizon<=0 or not 0<self.threshold<1:
            raise ValueError("Positive horizon and interior normalized threshold required")

    @property
    def token(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class ExpiryCertificate:
    snapshot_token:str
    deadline:Q
    horizon:Q
    threshold:Q
    horizon_lower:Q
    deadline_cdf_upper:Q
    signed_margin_lower:Q


def _probability(x):
    x=Q(x)
    if not 0<=x<=1:raise ValueError("Probability outside [0,1]")
    return x


def certify_expiry(snapshot, horizon_lower, deadline_cdf_upper, deadline):
    lh=_probability(horizon_lower);ud=_probability(deadline_cdf_upper)
    d=Q(deadline);h=Q(snapshot.horizon);c=Q(snapshot.threshold)
    if not 0<=d<h:raise ValueError("Deadline must precede the fixed absolute horizon")
    margin=lh-c-(1-c)*ud
    if margin<=0 or ud>=1:return None
    return ExpiryCertificate(snapshot.token,d,h,c,lh,ud,margin)


def validate_completion(certificate,snapshot,completion_delay):
    if certificate is None:return {"accepted":False,"reason":"no_positive_expiry_margin"}
    if snapshot.token!=certificate.snapshot_token:return {"accepted":False,"reason":"snapshot_changed"}
    delay=Q(completion_delay)
    if delay<0:raise ValueError("Completion delay must be nonnegative")
    if delay>certificate.deadline:return {"accepted":False,"reason":"expired"}
    if certificate.signed_margin_lower<=0:return {"accepted":False,"reason":"invalid_margin"}
    return {"accepted":True,"reason":"verified_before_fixed_deadline"}


def shared_mass_margin(horizon_mass,prefix_mass,evidence_mass,threshold):
    nh,nd,z,c=map(Q,(horizon_mass,prefix_mass,evidence_mass,threshold))
    if z<=0 or not 0<=nd<=nh<=z or not 0<c<1:
        raise ValueError("Use one positive common evidence mass and nested event masses")
    return nh-c*z-(1-c)*nd


def conditional_remaining_risk(fh,fd):
    fh=_probability(fh);fd=_probability(fd)
    if fd>fh or fd==1:raise ValueError("Require ordered CDF and nonzero surviving mass")
    return (fh-fd)/(1-fd)


def finite_event_mass(integer_hundredth_times, integer_weights, physical_time):
    """Exact membership at the stored rational time, without float t*100."""
    t=Q(physical_time)
    if t<0:raise ValueError("Nonnegative elapsed time required")
    if len(integer_hundredth_times)!=len(integer_weights):raise ValueError("Mass array dimensions differ")
    mass=0
    for when,weight in zip(integer_hundredth_times,integer_weights):
        if int(when)!=when or int(weight)!=weight or when<0 or weight<0:
            raise ValueError("Nonnegative integer atom coordinates and weights required")
        if int(when)*t.denominator<=100*t.numerator:mass+=int(weight)
    return Q(mass)


def run_experiment(output_dir,seeds):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    start=perf_counter();rows=[];checks={"accepted_harm":0,"expired_acceptance":0,
        "changed_snapshot_acceptance":0,"shared_mass_sign_disagreement":0,"cases":0}
    for seed in seeds:
        rng=np.random.default_rng(91_000_000+int(seed))
        for case in range(CONFIG["independent_cases_per_seed"]):
            times=rng.integers(1,3001,CONFIG["support_atoms"])
            weights=rng.integers(1,21,CONFIG["support_atoms"]);z=int(weights.sum())
            def mass(t):return finite_event_mass(times,weights,t)
            nh=mass(CONFIG["horizon"]);fh=nh/z
            checks["cases"]+=1
            for threshold in CONFIG["thresholds"]:
                snap=DecisionSnapshot(f"seed{seed}-case{case}","history-v1","fixed-load",CONFIG["horizon"],threshold)
                for deadline in CONFIG["deadlines"]:
                    cert_start=perf_counter();cert=certify_expiry(snap,fh,mass(deadline)/z,deadline)
                    cert_seconds=perf_counter()-cert_start
                    for fraction in CONFIG["completion_deadline_fractions"]:
                        delay=deadline*fraction
                        if delay>=CONFIG["horizon"]:continue
                        fd=mass(delay)/z
                        check_start=perf_counter();check=validate_completion(cert,snap,delay);check_seconds=perf_counter()-check_start
                        risk=conditional_remaining_risk(fh,fd);c=Q(threshold)
                        shared=shared_mass_margin(nh,mass(delay),z,c)
                        checks["shared_mass_sign_disagreement"]+=int((shared>0)!=(risk>c))
                        harmful=risk<c
                        checks["accepted_harm"]+=int(check["accepted"] and harmful)
                        checks["expired_acceptance"]+=int(check["accepted"] and delay>deadline)
                        changed=DecisionSnapshot(snap.posterior_version,"history-v2",snap.plan_id,snap.horizon,snap.threshold)
                        checks["changed_snapshot_acceptance"]+=int(validate_completion(cert,changed,delay)["accepted"])
                        stale=fh>c
                        rows.append({"data_seed":int(seed),"case":case,"threshold":threshold,"deadline":deadline,
                            "completion_delay":delay,"initial_failure_probability":float(fh),"prefix_failure_probability":float(fd),
                            "remaining_failure_probability":float(risk),"certificate_available":int(cert is not None),
                            "accepted":int(check["accepted"]),"reason":check["reason"],"stale_switch":int(stale),
                            "stale_harmful_switch":int(stale and harmful),"completion_exact_switch":int(risk>c),
                            "certified_harmful_switch":int(check["accepted"] and harmful),
                            "exact_condition_positive_but_certificate_declines":int(risk>c and not check["accepted"]),
                            "certificate_seconds":cert_seconds,"check_seconds":check_seconds})
    result={"module":"versioned_fixed_deadline","config":CONFIG,"checks":checks,
        "rows":len(rows),"stale_harmful_switches":sum(r["stale_harmful_switch"] for r in rows),
        "accepted_rows":sum(r["accepted"] for r in rows),"certified_harmful_switches":sum(r["certified_harmful_switch"] for r in rows),
        "safe_exact_switch_declines":sum(r["exact_condition_positive_but_certificate_declines"] for r in rows),
        "mean_certificate_seconds":float(np.mean([r["certificate_seconds"] for r in rows])),
        "mean_check_seconds":float(np.mean([r["check_seconds"] for r in rows])),
        "elapsed_seconds":perf_counter()-start,
        "scope":["Exact rational certificate for stored finite-law masses; empirical/model posterior CDF bounds require their own justified enclosure.",
                 "Repeated thresholds/deadlines/completions are paired within each independent generated finite law.",
                 "Positive certificate verifies only a maintain decision up to a fixed deadline under survival-only updating.",
                 "Conservative declines are retained. Completion-exact decision is an evaluator comparator, not a free online oracle.",
                 "No repeated recomputation extends the same certificate; every changed posterior/history/plan/horizon/cost invalidates it."]}
    if any(v for k,v in checks.items() if k!="cases"):raise AssertionError(checks)
    with (out/"deadline_cases.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
