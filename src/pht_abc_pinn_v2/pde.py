"""Controlled PDE follow-up and exact continuous polynomial certificates.

The learned readout has homogeneous Dirichlet polynomial basis functions.
All quantities used to ACCEPT a nonlinear correction are exact Fractions of
stored binary64 inputs, with rational upper square roots.  Ground truth is
available to the evaluator only, never to ``certify_correction``.
"""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction as Q
import json
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.optimize import root

from pht_abc_pinn import pde as legacy
from pht_abc_pinn.nn import MLP, Standardizer, mse_loss_grad

CONFIG = {
    "independent_data_seeds": [101, 202, 303], "initialization_seeds": [11, 29],
    "diagonal_training_steps": 700, "diagonal_test_per_regime": 160,
    "nonlinear_training_n": 512, "nonlinear_validation_n": 128,
    "nonlinear_test_per_regime": 24, "nonlinear_training_steps": 850,
    "basis_dimension": 4, "hidden_dims": [32, 32],
    "fixed_original_coefficient_radius": 0.18, "correction_steps": 2,
    "rational_square_root_decimal_places": 16,
    "scope": "continuous manufactured 1D semilinear polynomial family; no unrestricted PINN certificate",
}


def _trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def qadd(a, b):
    n = max(len(a), len(b))
    return _trim([(a[i] if i < len(a) else Q(0)) +
                  (b[i] if i < len(b) else Q(0)) for i in range(n)])


def qscale(a, c):
    return _trim([x*c for x in a])


def qmul(a, b):
    c = [Q(0)]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i+j] += x*y
    return _trim(c)


def qder(a):
    return _trim([i*a[i] for i in range(1, len(a))] or [Q(0)])


def qinner(a, b):
    return sum((x/Q(i+1) for i, x in enumerate(qmul(a, b))), Q(0))


QBASIS = [[Q(0)]*(j+1)+[Q(1), Q(-1)] for j in range(4)]
QGRAM = [[qinner(a, b) for b in QBASIS] for a in QBASIS]
GRAM = np.array(QGRAM, float)


def qpolynomial(coeff):
    if len(coeff) != len(QBASIS):
        raise ValueError("Exactly four polynomial coefficients are required")
    result = [Q(0)]
    for c, b in zip(coeff, QBASIS):
        result = qadd(result, qscale(b, c if isinstance(c, Q) else Q(float(c))))
    return result


def exact_operator(u, beta, mu, kappa):
    beta, mu, kappa = [x if isinstance(x, Q) else Q(float(x)) for x in (beta, mu, kappa)]
    diffusion = qscale(qder(qmul([Q(1), beta], qder(u))), Q(-1))
    return qadd(qadd(diffusion, qscale(u, mu)), qscale(qmul(qmul(u, u), u), kappa))


def sqrt_upper(q, places=16):
    """A rational upper bound, proved with integer arithmetic, not FP sqrt."""
    q = Q(q)
    if q < 0:
        raise ValueError("Nonnegative argument required")
    scale = 10**places
    n, d = q.numerator*scale*scale, q.denominator
    r = isqrt(n//d)
    if r*r*d < n:
        r += 1
    return Q(r, scale)


def residual_error_radius(reference_coeff, forcing, beta, mu, kappa):
    """||w-u||_2 <= ||F(w)-f||_2/(mu + 9*a_min).

    For 0<=beta, a_min=1; pi^2>9 and Dirichlet Poincare supply the lower
    stability bound. Inputs and polynomial integrals are exact rational data.
    """
    beta, mu, kappa = [Q(float(v)) for v in (beta, mu, kappa)]
    if beta < 0 or mu <= 0 or kappa < 0:
        raise ValueError("Certificate requires beta>=0, mu>0, kappa>=0")
    residual = qadd(exact_operator(qpolynomial(reference_coeff), beta, mu, kappa),
                    qscale(forcing, Q(-1)))
    residual_norm_sq = qinner(residual, residual)
    if residual_norm_sq < 0:
        raise ArithmeticError("Exact squared residual cannot be negative")
    return sqrt_upper(residual_norm_sq)/(mu+9), residual_norm_sq


def certify_correction(current_coeff, delta_coeff, reference_coeff, epsilon):
    """Truth-free signed error-change upper bound for one fixed solution ball."""
    if Q(epsilon) < 0:
        raise ValueError("An error radius cannot be negative")
    center = qadd(qpolynomial(current_coeff), qscale(qpolynomial(reference_coeff), Q(-1)))
    delta = qpolynomial(delta_coeff)
    delta_sq = qinner(delta, delta)
    upper = delta_sq + 2*qinner(center, delta) + 2*Q(epsilon)*sqrt_upper(delta_sq)
    return upper, upper <= 0


def centered_zero_ball_bound(delta_coeff, epsilon):
    delta = qpolynomial(delta_coeff)
    sq = qinner(delta, delta)
    return sq+2*Q(epsilon)*sqrt_upper(sq)


def actual_squared_error(coeff, truth_coeff):
    e = qadd(qpolynomial(coeff), qscale(qpolynomial(truth_coeff), Q(-1)))
    return qinner(e, e)


def _moments(forcing):
    return np.array([float(qinner(forcing, b)) for b in QBASIS])


GX, GW = np.polynomial.legendre.leggauss(24)
GX, GW = (GX+1)/2, GW/2
PHI = np.array([poly.polyval(GX, np.array(b, float)) for b in QBASIS]).T
DPHI = np.array([poly.polyval(GX, poly.polyder(np.array(b, float))) for b in QBASIS]).T


def galerkin_residual_jacobian(coeff, beta, mu, kappa, forcing_moments):
    """Gauss integration is exact in real arithmetic for this polynomial degree.

    These float computations only PROPOSE w and delta; acceptance uses the
    exact strong-form residual and is independent of this solver's accuracy.
    """
    u = PHI@coeff
    matrix = DPHI.T@((GW*(1+beta*GX))[:, None]*DPHI)+mu*GRAM
    residual = matrix@coeff+kappa*PHI.T@(GW*u**3)-forcing_moments
    jacobian = matrix+3*kappa*PHI.T@((GW*u*u)[:, None]*PHI)
    return residual, jacobian


def one_newton(coeff, beta, mu, kappa, forcing_moments):
    r, j = galerkin_residual_jacobian(coeff, beta, mu, kappa, forcing_moments)
    return np.asarray(coeff)-np.linalg.solve(j, r)


def safeguarded_newton(coeff, beta, mu, kappa, forcing_moments, max_steps=20):
    x = np.array(coeff, float)
    for iteration in range(max_steps):
        r, j = galerkin_residual_jacobian(x, beta, mu, kappa, forcing_moments)
        if np.linalg.norm(r) <= 1e-12:
            return x, iteration
        direction = -np.linalg.solve(j, r)
        step = 1.0
        old = np.linalg.norm(r)
        while step > 2**-20:
            candidate = x+step*direction
            r2, _ = galerkin_residual_jacobian(candidate, beta, mu, kappa, forcing_moments)
            if np.linalg.norm(r2) < old:
                x = candidate
                break
            step *= .5
        else:
            return x, iteration+1
    return x, max_steps


def signed_corrections(initial, reference, epsilon, radius=.18, steps=2):
    """Use E_current=E_initial+sum(delta), without re-centering its true set."""
    original = np.array(initial, float)
    current = original.copy()
    lower, upper = original-radius, original+radius
    trace = []
    started = perf_counter()
    for step in range(steps):
        center = current-reference
        norm = np.sqrt(max(0, center@GRAM@center))
        factor = max(0.0, 1-float(epsilon)/norm) if norm else 0.0
        radial_target = np.clip(current-factor*center, lower, upper)
        candidates = [("radial", radial_target)]
        for j in range(4):
            inner = float(center@GRAM[:, j])
            cap = float(epsilon)*np.sqrt(GRAM[j, j])
            amount = -np.sign(inner)*max(abs(inner)-cap, 0)/GRAM[j, j]
            candidate = current.copy()
            candidate[j] = np.clip(current[j]+amount, lower[j], upper[j])
            candidates.append((f"coordinate_{j}", candidate))
        best = None
        for name, candidate in candidates:
            # Certify the exact change between stored endpoints. FP subtraction
            # would otherwise describe a subtly different function.
            delta_q = [Q(float(n))-Q(float(o)) for n, o in zip(candidate, current)]
            bound, accepted = certify_correction(current, delta_q, reference, epsilon)
            record = {"step":step, "proposal":name, "bound":float(bound),
                      "bound_numerator":str(bound.numerator), "bound_denominator":str(bound.denominator),
                      "accepted":bool(accepted and any(x != 0 for x in delta_q)),
                      "current_coeff":current.tolist(), "proposed_coeff":candidate.tolist(),
                      "cumulative_seconds":perf_counter()-started}
            trace.append(record)
            if accepted and bound < 0 and (best is None or bound < best[0]):
                best = (bound, candidate, len(trace)-1)
        if best is None:
            break
        current = best[1]
        trace[best[2]]["committed"] = True
    return current, trace, lower, upper


def _diagonal_train(data, init_seed, mode):
    model = MLP(5, [32,32], 4, init_seed)
    scaler = Standardizer.fit(data["train"]["x"])
    xl = scaler.transform(data["train"]["x"])
    xp = scaler.transform(data["physics"]["x"])
    rng = np.random.default_rng(init_seed+17)
    started = perf_counter()
    for step in range(CONFIG["diagonal_training_steps"]):
        ids = rng.integers(len(xl), size=64)
        if mode == "data":
            x = xl[ids]
            target = data["train"]["noisy_a"][ids]
            objective = lambda out: mse_loss_grad(out, target)
        else:
            pi = rng.integers(len(xp), size=64)
            x = np.concatenate([xl[ids], xp[pi]])
            target = data["train"]["noisy_a"][ids]
            factor = legacy.eigenvalues(data["physics"]["mu"][pi])/legacy.BASE
            forcing = data["physics"]["f"][pi]
            clean = forcing/factor
            def objective(out):
                ld, gd = mse_loss_grad(out[:64], target)
                if mode == "physics":
                    residual = out[64:]*factor-forcing
                    lp = float(np.mean(residual**2))
                    gp = 2*residual*factor/residual.size
                else:
                    diff = out[64:]-clean
                    lp = float(np.mean(factor**2*diff**2))
                    gp = 2*factor**2*diff/diff.size
                return ld+lp, np.concatenate([gd,gp])
        model.train_batch(x, objective, lr=.002)
    return model, scaler, perf_counter()-started


def scaled_residual_corrections(coeff, mu, forcing):
    current = np.array(coeff, float)
    lower, upper = current-.12/legacy.BASE, current+.12/legacy.BASE
    for _ in range(2):
        error_proxy = legacy.residual_coefficients(current,mu,forcing)/legacy.eigenvalues(mu)
        delta = np.clip(current-error_proxy,lower,upper)-current
        gains = -(error_proxy*delta+.5*delta*delta)
        ids = np.argmax(gains,axis=1)
        allowed = gains[np.arange(len(ids)),ids] > 1e-16
        current[np.arange(len(ids))[allowed],ids[allowed]] += delta[np.arange(len(ids))[allowed],ids[allowed]]
    return current


def _nonlinear_data(seed):
    rng = np.random.default_rng(seed+2411)
    def sample(n, shift=False):
        rows=[]
        for _ in range(n):
            beta=rng.uniform(0,1.2 if shift else .6)
            mu=rng.uniform(.5,2.0)
            kappa=rng.uniform(3,8) if shift else rng.uniform(.2,3)
            coef=rng.normal(0,[1.5,1.0,.8,.5])
            forcing=exact_operator(qpolynomial(coef),beta,mu,kappa)
            moment=_moments(forcing)
            rows.append({"beta":beta,"mu":mu,"kappa":kappa,"truth":coef,
                         "forcing":forcing,"moment":moment,
                         "x":np.r_[beta,mu,kappa,moment]})
        return rows
    return {"train":sample(512),"validation":sample(128),
            "test_id":sample(CONFIG["nonlinear_test_per_regime"]),
            "test_shift":sample(CONFIG["nonlinear_test_per_regime"],True)}


def _nonlinear_train(data, init):
    x=np.array([v["x"] for v in data["train"]]); y=np.array([v["truth"] for v in data["train"]])
    xs=Standardizer.fit(x); ys=Standardizer.fit(y)
    model=MLP(7,[32,32],4,init)
    rng=np.random.default_rng(init+887)
    xt=xs.transform(x); yt=ys.transform(y)
    started=perf_counter()
    for _ in range(CONFIG["nonlinear_training_steps"]):
        ids=rng.integers(len(x),size=64)
        model.train_batch(xt[ids],lambda out:mse_loss_grad(out,yt[ids]),lr=.002)
    return model,xs,ys,perf_counter()-started


def _write_csv(path, rows):
    with Path(path).open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run_experiment(output_dir: Path, seeds: list[int]) -> dict:
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    started=perf_counter();diagonal=[];nonlinear=[];traces=[]
    checks={"weighted_clean_max_prediction_difference":0.0,"scaled_residual_max_difference":0.0,
            "accepted_exact_error_increases":0,"envelope_violations":0,"error_ball_violations":0,
            "certificate_upper_violations":0,"zero_center_nonzero_acceptances":0}
    for data_seed in seeds:
        data=legacy._make_data(data_seed)
        for init in CONFIG["initialization_seeds"]:
            models={}
            for mode in ["data","physics","weighted_clean"]:
                model,scaler,train_sec=_diagonal_train(data,init,mode)
                model.save(output_dir/f"diagonal_{data_seed}_{init}_{mode}.npz")
                models[mode]=(model,scaler)
                for split in ["test_id","test_shift"]:
                    d={k:v[:CONFIG["diagonal_test_per_regime"]] for k,v in data[split].items()}
                    coeff=model.predict(scaler.transform(d["x"]))/legacy.BASE
                    truth=legacy.exact_coefficients(d["mu"],d["f"])
                    adj=legacy.constrained_corrections(coeff,d["mu"],d["f"],policy="adjoint")[0]
                    scaled=scaled_residual_corrections(coeff,d["mu"],d["f"])
                    checks["scaled_residual_max_difference"]=max(checks["scaled_residual_max_difference"],float(np.max(np.abs(adj-scaled))))
                    for correction,pred in [("none",coeff),("adjoint",adj),("scaled_residual",scaled),("direct_solve",truth)]:
                        error=legacy.continuous_l2_squared(pred-truth)
                        diagonal.append({"data_seed":data_seed,"init_seed":init,"model":mode,"correction":correction,
                            "split":split,"n":len(pred),"mean_l2_squared":float(error.mean()),"train_seconds":train_sec})
            xx=data["test_shift"]["x"]
            p1=models["physics"][0].predict(models["physics"][1].transform(xx))
            p2=models["weighted_clean"][0].predict(models["weighted_clean"][1].transform(xx))
            checks["weighted_clean_max_prediction_difference"]=max(checks["weighted_clean_max_prediction_difference"],float(np.max(np.abs(p1-p2))))
        nd=_nonlinear_data(data_seed)
        np.savez_compressed(output_dir/f"nonlinear_dataset_{data_seed}.npz",**{
            f"{split}_{key}":np.asarray([v[key] for v in rows]) for split,rows in nd.items() for key in ["x","truth","moment"]})
        # Physics input is preserved independently of the evaluator truth.
        physics_inputs={split:[{"beta":v["beta"],"mu":v["mu"],"kappa":v["kappa"],
            "forcing_coefficients_rational":[[str(q.numerator),str(q.denominator)] for q in v["forcing"]]}
            for v in records] for split,records in nd.items() if split.startswith("test")}
        (output_dir/f"nonlinear_physics_inputs_{data_seed}.json").write_text(json.dumps(physics_inputs,indent=2))
        for init in CONFIG["initialization_seeds"]:
            model,xs,ys,training=_nonlinear_train(nd,init)
            model.save(output_dir/f"nonlinear_{data_seed}_{init}.npz")
            np.savez_compressed(output_dir/f"nonlinear_scalers_{data_seed}_{init}.npz",xmean=xs.mean,xscale=xs.scale,ymean=ys.mean,yscale=ys.scale)
            for split in ["test_id","test_shift"]:
                cases=nd[split];begin=perf_counter()
                predictions=ys.inverse_transform(model.predict(xs.transform(np.array([v["x"] for v in cases]))))
                inference=(perf_counter()-begin)/len(cases)
                for cid,(case,initial) in enumerate(zip(cases,predictions)):
                    beta,mu,kappa=[case[k] for k in ["beta","mu","kappa"]]
                    begin=perf_counter();coarse=one_newton(initial,beta,mu,kappa,case["moment"]);coarse_sec=perf_counter()-begin
                    begin=perf_counter();epsilon,rnorm2=residual_error_radius(coarse,case["forcing"],beta,mu,kappa);radius_sec=perf_counter()-begin
                    begin=perf_counter();certified,history,lo,hi=signed_corrections(initial,coarse,epsilon);corr_sec=perf_counter()-begin
                    begin=perf_counter();newton,niter=safeguarded_newton(initial,beta,mu,kappa,case["moment"]);newton_sec=perf_counter()-begin
                    ball_error=actual_squared_error(coarse,case["truth"])
                    checks["error_ball_violations"]+=int(ball_error>epsilon*epsilon)
                    checks["envelope_violations"]+=int(np.any(certified<lo)|np.any(certified>hi))
                    commits=0
                    for event in history:
                        before=actual_squared_error(event["current_coeff"],case["truth"])
                        after=actual_squared_error(event["proposed_coeff"],case["truth"])
                        exact_delta=after-before
                        exact_bound=Q(int(event["bound_numerator"]),int(event["bound_denominator"]))
                        checks["certificate_upper_violations"]+=int(exact_delta>exact_bound)
                        if event["accepted"]:
                            checks["accepted_exact_error_increases"]+=int(exact_delta>0)
                        commits+=int(event.get("committed",False))
                        event.update({"case_id":f"{data_seed}_{init}_{split}_{cid}","data_seed":data_seed,"init_seed":init,
                            "split":split,"epsilon":float(epsilon),"actual_error_change_evaluator_only":float(exact_delta),
                            "total_cumulative_seconds":inference+coarse_sec+radius_sec+event["cumulative_seconds"]})
                        traces.append(event)
                    zeros=centered_zero_ball_bound([.01,0,0,0],epsilon)
                    checks["zero_center_nonzero_acceptances"]+=int(zeros<=0)
                    for method,value,seconds in [("nn",initial,inference),("one_newton",coarse,inference+coarse_sec),
                        ("signed_certified",certified,inference+coarse_sec+radius_sec+corr_sec),
                        ("safeguarded_newton",newton,inference+newton_sec)]:
                        nonlinear.append({"data_seed":data_seed,"init_seed":init,"split":split,"case":cid,"method":method,
                            "l2_squared":float(actual_squared_error(value,case["truth"])),"total_seconds":seconds,
                            "training_seconds":training,"epsilon":float(epsilon),"certification_seconds":radius_sec+corr_sec,
                            "coarse_solve_seconds":coarse_sec,"newton_steps":niter,"committed_corrections":commits,
                            "truth_outside_original_envelope":int(np.any(case["truth"]<lo)|np.any(case["truth"]>hi))})
    _write_csv(output_dir/"diagonal_controls.csv",diagonal)
    _write_csv(output_dir/"nonlinear_cases.csv",nonlinear)
    (output_dir/"certificate_traces.json").write_text(json.dumps(traces,indent=2,allow_nan=False))
    aggregates=[]
    for split in ["test_id","test_shift"]:
        for method in ["nn","one_newton","signed_certified","safeguarded_newton"]:
            rr=[r for r in nonlinear if r["split"]==split and r["method"]==method]
            aggregates.append({"split":split,"method":method,"model_case_rows":len(rr),
                "independent_test_cases":len(seeds)*CONFIG["nonlinear_test_per_regime"],
                "mean_l2_squared":float(np.mean([r["l2_squared"] for r in rr])),
                "median_l2_squared":float(np.median([r["l2_squared"] for r in rr])),
                "mean_total_seconds":float(np.mean([r["total_seconds"] for r in rr])),
                "mean_committed_corrections":float(np.mean([r["committed_corrections"] for r in rr]))})
    result={"module":"pde_v2","status":"completed","config":CONFIG,"data_seeds":seeds,
        "diagonal_results":diagonal,"nonlinear_results":aggregates,"checks":checks,
        "formal_certificate_scope":"For exact rational coefficients represented by stored binary64 values, a(x)=1+beta*x, beta>=0, mu>0, kappa>=0, homogeneous Dirichlet conditions and the exact polynomial forcing, monotonicity plus pi^2>9 gives an L2 solution ball. Exact rational integrals and upper square roots verify each signed error-change bound. No finite-grid validation is substituted for that bound.",
        "known_limits":["Manufactured 4-coefficient polynomial truth and a finite polynomial NN readout, not general PDE data.",
            "The certificate is safe even if the numerical proposal is poor, but its construction is much more expensive than this small direct nonlinear solve.",
            "The auxiliary one-step Newton predictor may outperform the envelope-constrained accepted output; safety does not imply best accuracy or speed.",
            "Independent data seeds and repeated initializations are distinct; model-case rows are not independent test cases.",
            "The original diagonal physics loss and weighted clean supervision are algebraically equivalent; the correction ranking is likewise equivalent to correctly scaled residual gain."],
        "elapsed_seconds":perf_counter()-started}
    (output_dir/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=Path("results/v2/pde"));parser.add_argument("--seeds",type=int,nargs="+",default=[101,202,303])
    args=parser.parse_args();result=run_experiment(args.output,args.seeds)
    print(json.dumps({"checks":result["checks"],"nonlinear_results":result["nonlinear_results"],"seconds":result["elapsed_seconds"]},indent=2))
