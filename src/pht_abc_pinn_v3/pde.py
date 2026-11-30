"""Multi-ball PDE correction with exact endpoint verification and reusable Grams.

Only the small numerical proposal problem uses floating point.  A commit uses
the exact rational values of the stored binary64 endpoint, centers and witness.
The neural predictors are the preserved v2 models; v3 isolates the correction
and parameter-recertification mechanisms on fresh manufactured query paths.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from pht_abc_pinn.nn import MLP
from pht_abc_pinn_v2 import pde as v2


CONFIG = {
    "independent_data_seeds": [101, 202, 303],
    "initialization_seeds": [11, 29],
    "fresh_data_rng_offset": 37119,
    "independent_paths_per_seed_per_regime": 4,
    "queries_per_path": 4,
    "path_fractions": [0.0, 0.25, 0.5, 1.0],
    "cached_centers_per_path": 2,
    "basis_dimension": 4,
    "maximum_forcing_degree": 15,
    "fixed_original_coefficient_radius": 0.18,
    "optimizer_max_iterations": 120,
    "optimizer_ftol": 1e-11,
    "exact_membership_early_noop": True,
    "early_noop_comparator_order": "alternate by (data_seed + init_seed + path_id + query_id) parity",
    "methods": ["nn", "one_newton", "full_newton", "fresh_v2_single_ball", "fresh_joint_balls",
                "cache_recert_only", "cache_single_ball", "cache_joint_best_ball", "cache_joint_balls",
                "cache_joint_balls_no_early_exit"],
    "source_models": "preserved v2 nonlinear MLP checkpoints; no v3 refit",
    "scope": "manufactured continuous 1D semilinear polynomial family",
}


def _q(value):
    return value if isinstance(value, Q) else Q(float(value))


def _pack(q):
    q = _q(q)
    return [str(q.numerator), str(q.denominator)]


def _inner_coeff(a, b):
    return v2.qinner(v2.qpolynomial(a), v2.qpolynomial(b))


def _difference(a, b):
    if len(a) != len(b):
        raise ValueError("Coefficient dimensions differ")
    return [_q(x)-_q(y) for x, y in zip(a, b)]


def _validated_coefficients(values, name):
    try:
        values = list(values)
    except TypeError as exc:
        raise ValueError(f"{name} requires four finite scalar coefficients") from exc
    if len(values) != 4:
        raise ValueError(f"{name} requires exactly four coefficients")
    for value in values:
        if isinstance(value, Q):
            continue
        try:
            finite = np.ndim(value) == 0 and np.isfinite(float(value))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} requires finite scalar coefficients") from exc
        if not finite:
            raise ValueError(f"{name} requires finite scalar coefficients")
    return values


def _assumptions(beta, mu, kappa):
    beta, mu, kappa = map(_q, (beta, mu, kappa))
    if beta < 0 or mu <= 0 or kappa < 0:
        raise ValueError("Requires beta >= 0, mu > 0 and kappa >= 0")
    return beta, mu, kappa


@dataclass
class ResidualGramCache:
    """A center-specific exact residual Gram, reusable at changed parameters.

    The basis is [-w'', -(x w')', w, w^3, -1, -x, ..., -x^15].
    Its coordinate vector is [1, beta, mu, kappa, f_0, ..., f_15].
    No radius is transported to another PDE without recalculation.
    """
    center: tuple
    gram: tuple
    max_forcing_degree: int = 15

    @classmethod
    def build(cls, center, max_forcing_degree=15):
        if max_forcing_degree < 0:
            raise ValueError("Nonnegative forcing degree required")
        center = tuple(map(_q, center))
        w = v2.qpolynomial(center)
        wp = v2.qder(w)
        basis = [v2.qscale(v2.qder(wp), Q(-1)),
                 v2.qscale(v2.qder(v2.qmul([Q(0), Q(1)], wp)), Q(-1)),
                 w, v2.qmul(v2.qmul(w, w), w)]
        basis.extend([[Q(0)]*j+[Q(-1)] for j in range(max_forcing_degree+1)])
        n = len(basis)
        gram = [[Q(0) for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(i+1):
                gram[i][j] = gram[j][i] = v2.qinner(basis[i], basis[j])
        return cls(center, tuple(map(tuple, gram)), max_forcing_degree)

    def radius_squared(self, forcing, beta, mu, kappa):
        beta, mu, kappa = _assumptions(beta, mu, kappa)
        forcing = list(map(_q, forcing))
        if len(forcing) > self.max_forcing_degree+1:
            raise ValueError("Forcing exceeds cached polynomial degree")
        xi = [Q(1), beta, mu, kappa]+forcing+[Q(0)]*(self.max_forcing_degree+1-len(forcing))
        nz = [i for i, x in enumerate(xi) if x]
        residual_sq = sum((xi[i]*xi[j]*self.gram[i][j] * (1 if i == j else 2)
                           for ii, i in enumerate(nz) for j in nz[:ii+1]), Q(0))
        if residual_sq < 0:
            raise ArithmeticError("Exact squared residual cannot be negative")
        return residual_sq/(mu+9)**2, residual_sq

    def to_json(self):
        return {"center": [_pack(x) for x in self.center],
                "max_forcing_degree": self.max_forcing_degree,
                "dimension": len(self.gram),
                "gram_lower_triangle": [[_pack(self.gram[i][j]) for j in range(i+1)]
                                        for i in range(len(self.gram))]}


def direct_radius_squared(center, forcing, beta, mu, kappa):
    beta, mu, kappa = _assumptions(beta, mu, kappa)
    residual = v2.qadd(v2.exact_operator(v2.qpolynomial(center), beta, mu, kappa),
                       v2.qscale(list(map(_q, forcing)), Q(-1)))
    norm_sq = v2.qinner(residual, residual)
    return norm_sq/(mu+9)**2, norm_sq


def check_pairwise_consistency(centers, radii_squared):
    """Reject definitely disjoint pairs; passing is not a general feasibility proof."""
    radii_squared = list(map(_q, radii_squared))
    if not len(centers) or len(centers) != len(radii_squared):
        raise ValueError("Nonempty matching centers and radii required")
    if any(r < 0 for r in radii_squared):
        raise ValueError("Squared radii cannot be negative")
    for i in range(len(centers)):
        for j in range(i):
            d = _difference(centers[i], centers[j])
            outer = v2.sqrt_upper(radii_squared[i])+v2.sqrt_upper(radii_squared[j])
            if _inner_coeff(d, d) > outer*outer:
                raise ValueError("Solution enclosures contain a definitely disjoint pair")


def exact_endpoint_witness(initial, endpoint, centers, radii_squared, witness):
    """Verify Qcert <= 0 without a square root or rounded endpoint subtraction."""
    initial = _validated_coefficients(initial, "Initial point")
    endpoint = _validated_coefficients(endpoint, "Endpoint")
    centers = [_validated_coefficients(w, "Center") for w in centers]
    if not centers:
        raise ValueError("At least one solution enclosure is required")
    if len(centers) != len(radii_squared) or len(witness) != len(centers):
        raise ValueError("Witness and ball dimensions differ")
    mu = list(map(_q, witness))
    eps_sq = list(map(_q, radii_squared))
    if any(x < 0 for x in eps_sq) or any(x < 0 for x in mu):
        raise ValueError("Radii and witness multipliers must be nonnegative")
    s = sum(mu, Q(0))
    delta = _difference(endpoint, initial)
    if s <= 0:
        return {"accepted": not any(delta), "strict_decrease": False,
                "qcert": Q(0) if not any(delta) else None, "upper": Q(0) if not any(delta) else None,
                "witness_sum": s}
    a = [_difference(w, initial) for w in centers]
    b = [r-_inner_coeff(x, x) for r, x in zip(eps_sq, a)]
    z = [-d+2*sum((m*x[j] for m, x in zip(mu, a)), Q(0))
         for j, d in enumerate(delta)]
    qcert = 2*s*(_inner_coeff(delta, delta)+2*sum((m*x for m, x in zip(mu, b)), Q(0)))+_inner_coeff(z, z)
    upper = qcert/(2*s)
    return {"accepted": qcert <= 0, "strict_decrease": qcert < 0 and any(delta),
            "qcert": qcert, "upper": upper, "witness_sum": s}


def _joint_objective(c, mu, directions, initial, centers, radii_squared, reference):
    """Numerically centered equivalent of the joint convex perspective objective."""
    s = float(np.sum(mu))
    if s <= 0:
        raise ValueError("Positive witness mass required")
    d = np.asarray(directions)@np.asarray(c)
    a = (np.asarray(centers)-reference).T
    v = np.asarray(initial)-reference
    b = np.asarray(radii_squared)-np.einsum("ij,ij->j", a, v2.GRAM@a)
    z = -d+2*a@mu
    gz = v2.GRAM@z
    zsq = float(z@gz)
    objective = float(d@v2.GRAM@d+2*v@v2.GRAM@d+2*mu@b+zsq/(2*s))
    gc = directions.T@(2*v2.GRAM@(d+v)-gz/s)
    gm = 2*b+2*a.T@gz/s-zsq/(2*s*s)
    return objective, gc, gm


def joint_correction(initial, centers, radii_squared, radius=.18, max_iterations=120, early_noop=True):
    """Optimize over fixed polynomial directions, then verify actual stored values.

    SLSQP is only a proposal engine.  Failure, poor termination or a failed exact
    certificate cannot cause an unsafe commit.  A verified feasible candidate
    may be returned even when the optimizer has not proved global optimality.
    """
    initial = np.asarray(initial, float)
    centers = np.asarray(centers, float)
    if initial.shape != (4,) or centers.ndim != 2 or centers.shape[1] != 4:
        raise ValueError("Four polynomial coefficients per function required")
    if not np.all(np.isfinite(initial)) or not np.all(np.isfinite(centers)):
        raise ValueError("Finite initial and center coefficients required")
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Positive finite correction radius required")
    check_pairwise_consistency(centers, radii_squared)
    gate_seconds = 0.0
    if early_noop:
        before = perf_counter()
        inside = all(v2.actual_squared_error(initial, center) <= _q(rsq)
                     for center, rsq in zip(centers, radii_squared))
        gate_seconds = perf_counter()-before
        if inside:
            # Since u=v is compatible with every enclosure, any nonzero delta
            # increases error for that admissible truth.  No-op is exact here.
            witness = [Q(0)]*len(centers)
            before = perf_counter()
            final = exact_endpoint_witness(initial, initial, centers, radii_squared, witness)
            verify_seconds = perf_counter()-before
            return initial.copy(), {
                "committed": False, "solver_called": False,
                "solver_success": None, "solver_status": None,
                "solver_message": "Exact membership in every solution ball; optimizer not called",
                "solver_iterations": 0, "solver_seconds": 0.0,
                "verification_seconds": verify_seconds, "early_noop": True,
                "early_noop_enabled": True, "early_noop_seconds": gate_seconds,
                "witness": [_pack(x) for x in witness], "witness_sum": _pack(final["witness_sum"]),
                "qcert": _pack(final["qcert"]), "upper": float(final["upper"]),
                "attempts": [], "stored_endpoint": initial.tolist(), "certified": bool(final["accepted"]),
                "optimality_claim": "Exact minimax no-op because initial point belongs to every solution enclosure",
            }
    rsq = np.asarray(list(map(float, radii_squared)))
    eps = np.sqrt(rsq)
    best_ball = int(np.argmin(eps))
    reference = centers[best_ball]
    directions = radius*np.eye(4)
    old_norm = float(np.sqrt(max(0, (initial-reference)@v2.GRAM@(initial-reference))))
    radial_factor = max(0.0, 1-eps[best_ball]/old_norm) if old_norm else 0.0
    radial_endpoint = np.clip(initial-radial_factor*(initial-reference), initial-radius, initial+radius)
    initial_c = (radial_endpoint-initial)/radius
    delta_norm = float(np.sqrt(max(0, (radial_endpoint-initial)@v2.GRAM@(radial_endpoint-initial))))
    witness_scale = max(1.0, delta_norm/(2*max(eps[best_ball], 1e-14)))
    scale = max(old_norm**2, float(np.max(rsq)), 1e-12)
    m = len(centers)
    x0 = np.r_[initial_c, np.eye(1, m, best_ball).ravel()]
    witness_floor = 1e-14/m

    def objective(x):
        val, gc, gm = _joint_objective(x[:4], witness_scale*x[4:]+witness_floor, directions,
                                     initial, centers, rsq, reference)
        return val/scale, np.r_[gc, witness_scale*gm]/scale

    before = perf_counter()
    solution = minimize(objective, x0, jac=True, method="SLSQP",
                        bounds=[(-1., 1.)]*4+[(0., None)]*m,
                        options={"ftol": CONFIG["optimizer_ftol"], "maxiter": max_iterations})
    solve_seconds = perf_counter()-before
    proposals = [("radial_seed", initial_c, witness_scale*x0[4:])]
    if np.all(np.isfinite(solution.x)):
        proposals.append(("joint_optimizer", np.clip(solution.x[:4], -1., 1.),
                          witness_scale*np.maximum(solution.x[4:], 0.)+witness_floor))
    chosen, chosen_witness = initial.copy(), [Q(0)]*m
    chosen_upper = Q(0)
    attempts = []
    before = perf_counter()
    for source, c, mu in proposals:
        for shrink in (1.0, .5, .25):
            endpoint = np.clip(initial+shrink*(directions@c), initial-radius, initial+radius)
            witness = [Q(float(shrink*x)) for x in mu]
            cert = exact_endpoint_witness(initial, endpoint, centers, radii_squared, witness)
            attempts.append({"source": source, "shrink": shrink, "accepted": bool(cert["accepted"]),
                             "upper": None if cert["upper"] is None else float(cert["upper"])})
            if cert["strict_decrease"] and cert["upper"] < chosen_upper:
                chosen, chosen_witness, chosen_upper = endpoint, witness, cert["upper"]
    verify_seconds = perf_counter()-before
    final = exact_endpoint_witness(initial, chosen, centers, radii_squared, chosen_witness)
    return chosen, {"committed": bool(np.any(chosen != initial)),
                    "solver_called": True, "early_noop": False,
                    "early_noop_enabled": bool(early_noop), "early_noop_seconds": gate_seconds,
                    "solver_success": bool(solution.success), "solver_status": int(solution.status),
                    "solver_message": str(solution.message), "solver_iterations": int(solution.nit),
                    "solver_seconds": solve_seconds, "verification_seconds": verify_seconds,
                    "witness": [_pack(x) for x in chosen_witness],
                    "witness_sum": _pack(final["witness_sum"]),
                    "qcert": _pack(final["qcert"]), "upper": float(final["upper"]),
                    "attempts": attempts, "stored_endpoint": chosen.tolist(),
                    "certified": bool(final["accepted"]),
                    "optimality_claim": "none; feasible exact witness only"}


def _fresh_paths(seed):
    rng = np.random.default_rng(seed+CONFIG["fresh_data_rng_offset"])
    paths = []
    for regime in ("id", "shift"):
        for path_id in range(CONFIG["independent_paths_per_seed_per_regime"]):
            beta = rng.uniform(0, 1.2 if regime == "shift" else .6, 2)
            mu = rng.uniform(.5, 2., 2)
            kappa = rng.uniform(3., 8., 2) if regime == "shift" else rng.uniform(.2, 3., 2)
            start = rng.normal(0, [1.5, 1., .8, .5])
            end = start+rng.normal(0, [.25, .2, .15, .1])
            queries = []
            for query_id, t in enumerate(CONFIG["path_fractions"]):
                b, m, k = [(1-t)*a[0]+t*a[1] for a in (beta, mu, kappa)]
                truth = (1-t)*start+t*end
                forcing = v2.exact_operator(v2.qpolynomial(truth), b, m, k)
                moments = v2._moments(forcing)
                queries.append({"beta": b, "mu": m, "kappa": k,
                                "truth": truth, "forcing": forcing, "moments": moments,
                                "x": np.r_[b, m, k, moments], "query": query_id, "fraction": t})
            paths.append({"regime": regime, "path_id": path_id, "queries": queries})
    return paths


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def _load_predictor(root, seed, init):
    prefix = root/"results/v2/pde"
    model_path = prefix/f"nonlinear_{seed}_{init}.npz"
    scaler_path = prefix/f"nonlinear_scalers_{seed}_{init}.npz"
    model = MLP.load(model_path)
    with np.load(scaler_path) as z:
        scalers = {k: z[k].copy() for k in z.files}
    def predict(x):
        x = np.asarray(x)
        return model.predict((x-scalers["xmean"])/scalers["xscale"])*scalers["yscale"]+scalers["ymean"]
    receipt = [{"path": str(p.relative_to(root)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
               for p in (model_path, scaler_path)]
    return predict, receipt


def run_experiment(output_dir, seeds):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    started = perf_counter()
    rows, traces, cache_records, path_costs, model_sources, physics_inputs, gate_pairs = [], [], [], [], [], [], []
    checks = {"cache_direct_exact_mismatches": 0, "recertified_ball_violations": 0,
              "joint_commits": 0, "joint_error_increases": 0, "joint_bound_violations": 0,
              "joint_envelope_violations": 0, "joint_uncertified_outputs": 0,
              "reused_old_radius_would_be_invalid": 0, "single_ball_error_increases": 0,
              "optimizer_failed_termination": 0, "optimizer_calls": 0,
              "joint_method_calls": 0, "optimizer_skipped_by_exact_gate": 0,
              "exact_membership_gate_hits": 0, "cache_joint_early_noop_hits": 0,
              "best_ball_joint_early_noop_hits": 0, "fresh_joint_early_noop_hits": 0,
              "cache_gate_comparison_nonidentical_endpoints": 0,
              "cache_gate_comparison_not_allclose": 0,
              "fresh_joint_commits": 0, "best_ball_joint_commits": 0, "gate_disabled_joint_commits": 0,
              "control_joint_error_increases": 0, "control_joint_bound_violations": 0,
              "control_joint_envelope_violations": 0, "control_joint_uncertified_outputs": 0}
    for seed in seeds:
        paths = _fresh_paths(seed)
        for path in paths:
            physics_inputs.append({"seed": seed, "regime": path["regime"], "path_id": path["path_id"],
                                   "queries": [{"query": c["query"], "beta": c["beta"], "mu": c["mu"], "kappa": c["kappa"],
                                                "forcing": [_pack(x) for x in c["forcing"]], "truth_evaluator_only": c["truth"].tolist()}
                                               for c in path["queries"]]})
        for init in CONFIG["initialization_seeds"]:
            predict, receipts = _load_predictor(root, seed, init); model_sources.extend(receipts)
            for path in paths:
                origin = path["queries"][0]
                before = perf_counter(); initial0 = predict(origin["x"][None, :])[0]
                initial0_seconds = perf_counter()-before
                before = perf_counter()
                w1 = v2.one_newton(initial0, origin["beta"], origin["mu"], origin["kappa"], origin["moments"])
                w2 = v2.one_newton(w1, origin["beta"], origin["mu"], origin["kappa"], origin["moments"])
                centers_seconds = perf_counter()-before
                before = perf_counter(); caches = [ResidualGramCache.build(w) for w in (w1, w2)]
                gram_seconds = perf_counter()-before
                offline_seconds = initial0_seconds+centers_seconds+gram_seconds
                origins_rsq = [c.radius_squared(origin["forcing"], origin["beta"], origin["mu"], origin["kappa"])[0] for c in caches]
                key = f"{seed}_{init}_{path['regime']}_{path['path_id']}"
                cache_records.append({"path_key": key, "caches": [c.to_json() for c in caches]})
                path_costs.append({"data_seed": seed, "init_seed": init, "regime": path["regime"], "path": path["path_id"],
                                   "offline_seconds": offline_seconds, "origin_nn_seconds": initial0_seconds,
                                   "center_solve_seconds": centers_seconds, "exact_gram_build_seconds": gram_seconds,
                                   "queries": len(path["queries"])})
                for case in path["queries"]:
                    beta, mu, kappa = case["beta"], case["mu"], case["kappa"]
                    before = perf_counter(); initial = predict(case["x"][None, :])[0]
                    inference_seconds = perf_counter()-before
                    before = perf_counter(); coarse = v2.one_newton(initial, beta, mu, kappa, case["moments"])
                    one_seconds = perf_counter()-before
                    before = perf_counter(); eps_fresh, fresh_residual_sq = v2.residual_error_radius(coarse, case["forcing"], beta, mu, kappa)
                    fresh_radius_seconds = perf_counter()-before
                    before = perf_counter(); fresh, fresh_trace, lo, hi = v2.signed_corrections(initial, coarse, eps_fresh)
                    fresh_correction_seconds = perf_counter()-before
                    before = perf_counter(); newton, niter = v2.safeguarded_newton(initial, beta, mu, kappa, case["moments"])
                    newton_seconds = perf_counter()-before
                    before = perf_counter()
                    coarse2 = v2.one_newton(coarse, beta, mu, kappa, case["moments"])
                    fresh_rsqs = [fresh_residual_sq/(_q(mu)+9)**2,
                                  direct_radius_squared(coarse2, case["forcing"], beta, mu, kappa)[0]]
                    fresh_joint, fresh_cert = joint_correction(initial, [coarse, coarse2], fresh_rsqs,
                                                               CONFIG["fixed_original_coefficient_radius"], CONFIG["optimizer_max_iterations"])
                    fresh_joint_seconds = perf_counter()-before
                    before = perf_counter()
                    rsq = [cache.radius_squared(case["forcing"], beta, mu, kappa)[0] for cache in caches]
                    best = int(np.argmin(list(map(float, rsq))))
                    recert_seconds = perf_counter()-before
                    before = perf_counter()
                    cached_single, _, _, _ = v2.signed_corrections(initial, np.asarray(caches[best].center, float), v2.sqrt_upper(rsq[best]))
                    cached_single_seconds = perf_counter()-before
                    gate_order = [True, False]
                    if (seed+init+path["path_id"]+case["query"]) % 2:
                        gate_order.reverse()
                    gate_runs = {}
                    for enabled in gate_order:
                        before = perf_counter()
                        endpoint, certificate = joint_correction(initial, [w1, w2], rsq,
                                                                 CONFIG["fixed_original_coefficient_radius"],
                                                                 CONFIG["optimizer_max_iterations"], early_noop=enabled)
                        gate_runs[enabled] = (endpoint, certificate, perf_counter()-before)
                    joint, cert, joint_seconds = gate_runs[True]
                    no_gate_joint, no_gate_cert, no_gate_seconds = gate_runs[False]
                    before = perf_counter()
                    best_joint, best_cert = joint_correction(initial, [np.asarray(caches[best].center, float)], [rsq[best]],
                                                             CONFIG["fixed_original_coefficient_radius"], CONFIG["optimizer_max_iterations"])
                    best_joint_seconds = perf_counter()-before
                    # The following checks are evaluator-only and outside method latency.
                    for ci, cache in enumerate(caches):
                        direct, _ = direct_radius_squared(cache.center, case["forcing"], beta, mu, kappa)
                        checks["cache_direct_exact_mismatches"] += int(direct != rsq[ci])
                        error_center = v2.actual_squared_error(cache.center, case["truth"])
                        checks["recertified_ball_violations"] += int(error_center > rsq[ci])
                        if case["query"]:
                            checks["reused_old_radius_would_be_invalid"] += int(error_center > origins_rsq[ci])
                    initial_error = v2.actual_squared_error(initial, case["truth"])
                    error = v2.actual_squared_error(joint, case["truth"])
                    checks["joint_commits"] += int(cert["committed"])
                    checks["joint_error_increases"] += int(error > initial_error)
                    checks["joint_envelope_violations"] += int(np.any(joint < lo) or np.any(joint > hi))
                    checks["joint_uncertified_outputs"] += int(not cert["certified"])
                    exact_upper = Q(*map(int, cert["qcert"]))/ (2*Q(*map(int, cert["witness_sum"]))) if cert["committed"] else Q(0)
                    checks["joint_bound_violations"] += int(error-initial_error > exact_upper)
                    checks["single_ball_error_increases"] += int(v2.actual_squared_error(cached_single, case["truth"]) > initial_error)
                    joint_certificates = (cert, fresh_cert, best_cert, no_gate_cert)
                    checks["optimizer_failed_termination"] += sum(int(c["solver_called"] and not c["solver_success"]) for c in joint_certificates)
                    checks["optimizer_calls"] += sum(int(c["solver_called"]) for c in joint_certificates)
                    checks["joint_method_calls"] += len(joint_certificates)
                    gate_hits = sum(int(c["early_noop"]) for c in joint_certificates)
                    checks["exact_membership_gate_hits"] += gate_hits
                    checks["optimizer_skipped_by_exact_gate"] += gate_hits
                    checks["cache_joint_early_noop_hits"] += int(cert["early_noop"])
                    checks["best_ball_joint_early_noop_hits"] += int(best_cert["early_noop"])
                    checks["fresh_joint_early_noop_hits"] += int(fresh_cert["early_noop"])
                    exact_same = np.array_equal(joint, no_gate_joint)
                    close_same = np.allclose(joint, no_gate_joint, rtol=1e-12, atol=1e-14)
                    checks["cache_gate_comparison_nonidentical_endpoints"] += int(not exact_same)
                    checks["cache_gate_comparison_not_allclose"] += int(not close_same)
                    gate_pairs.append({"data_seed": seed, "init_seed": init, "regime": path["regime"],
                                       "path": path["path_id"], "query": case["query"],
                                       "enabled_first": int(gate_order[0]), "inside_enclosure": int(cert["early_noop"]),
                                       "gate_seconds": cert["early_noop_seconds"],
                                       "enabled_joint_seconds": joint_seconds, "disabled_joint_seconds": no_gate_seconds,
                                       "enabled_online_seconds": inference_seconds+recert_seconds+joint_seconds,
                                       "disabled_online_seconds": inference_seconds+recert_seconds+no_gate_seconds,
                                       "exact_endpoint_match": int(exact_same), "allclose_endpoint_match": int(close_same),
                                       "maximum_absolute_endpoint_difference": float(np.max(np.abs(joint-no_gate_joint)))})
                    cert.update({"method": "cache_joint_balls", "path_key": key, "query": case["query"], "initial": initial.tolist(),
                                 "centers": [w1.tolist(), w2.tolist()], "radii_squared": [_pack(x) for x in rsq],
                                 "evaluator_error_change": float(error-initial_error), "total_joint_seconds": joint_seconds})
                    traces.append(cert)
                    for tag, endpoint, c, cc, rr, sec in [
                        ("fresh_joint_balls", fresh_joint, fresh_cert, [coarse, coarse2], fresh_rsqs, fresh_joint_seconds),
                        ("cache_joint_best_ball", best_joint, best_cert, [np.asarray(caches[best].center, float)], [rsq[best]], best_joint_seconds),
                        ("cache_joint_balls_no_early_exit", no_gate_joint, no_gate_cert, [w1, w2], rsq, no_gate_seconds),
                    ]:
                        err = v2.actual_squared_error(endpoint, case["truth"])
                        upper = Q(*map(int, c["qcert"]))/ (2*Q(*map(int, c["witness_sum"]))) if c["committed"] else Q(0)
                        checks["control_joint_error_increases"] += int(err > initial_error)
                        checks["control_joint_bound_violations"] += int(err-initial_error > upper)
                        checks["control_joint_envelope_violations"] += int(np.any(endpoint < lo) or np.any(endpoint > hi))
                        checks["control_joint_uncertified_outputs"] += int(not c["certified"])
                        commit_key = {"fresh_joint_balls": "fresh_joint_commits", "cache_joint_best_ball": "best_ball_joint_commits",
                                      "cache_joint_balls_no_early_exit": "gate_disabled_joint_commits"}[tag]
                        checks[commit_key] += int(c["committed"])
                        c.update({"method": tag, "path_key": key, "query": case["query"], "initial": initial.tolist(),
                                  "centers": [x.tolist() for x in cc], "radii_squared": [_pack(x) for x in rr],
                                  "evaluator_error_change": float(err-initial_error), "total_joint_seconds": sec})
                        traces.append(c)
                    method_data = [
                        ("nn", initial, inference_seconds, 0.),
                        ("one_newton", coarse, inference_seconds+one_seconds, 0.),
                        ("full_newton", newton, inference_seconds+newton_seconds, 0.),
                        ("fresh_v2_single_ball", fresh, inference_seconds+one_seconds+fresh_radius_seconds+fresh_correction_seconds, 0.),
                        ("fresh_joint_balls", fresh_joint, inference_seconds+one_seconds+fresh_radius_seconds+fresh_joint_seconds, 0.),
                        ("cache_recert_only", initial, inference_seconds+recert_seconds, offline_seconds),
                        ("cache_single_ball", cached_single, inference_seconds+recert_seconds+cached_single_seconds, offline_seconds),
                        ("cache_joint_best_ball", best_joint, inference_seconds+recert_seconds+best_joint_seconds, offline_seconds),
                        ("cache_joint_balls", joint, inference_seconds+recert_seconds+joint_seconds, offline_seconds),
                        ("cache_joint_balls_no_early_exit", no_gate_joint, inference_seconds+recert_seconds+no_gate_seconds, offline_seconds),
                    ]
                    truth_outside = bool(np.any(case["truth"] < lo) or np.any(case["truth"] > hi))
                    for method, value, seconds, offline in method_data:
                        rows.append({"data_seed": seed, "init_seed": init, "regime": path["regime"],
                                     "path": path["path_id"], "query": case["query"], "path_fraction": case["fraction"],
                                     "method": method, "l2_squared": float(v2.actual_squared_error(value, case["truth"])),
                                     "online_seconds": seconds, "offline_path_seconds": offline,
                                     "amortized_seconds_k4": seconds+offline/CONFIG["queries_per_path"],
                                     "initial_l2_squared": float(initial_error),
                                     "committed": int(np.any(np.asarray(value) != initial)),
                                     "truth_outside_envelope": int(truth_outside),
                                     "newton_steps": niter, "recert_seconds": recert_seconds,
                                     "fresh_radius_seconds": fresh_radius_seconds,
                                     "smallest_cached_radius_squared": float(min(rsq))})
    _write_csv(output_dir/"pde_cases.csv", rows)
    _write_csv(output_dir/"cache_preparation.csv", path_costs)
    _write_csv(output_dir/"early_noop_comparison.csv", gate_pairs)
    (output_dir/"joint_certificate_traces.json").write_text(json.dumps(traces, indent=2, allow_nan=False))
    (output_dir/"exact_residual_gram_caches.json").write_text(json.dumps(cache_records, separators=(",", ":")))
    (output_dir/"physics_inputs_and_evaluator_truth.json").write_text(json.dumps(physics_inputs, indent=2, allow_nan=False))
    aggregate = []
    for regime in ("id", "shift"):
        for method in dict.fromkeys(r["method"] for r in rows):
            selected = [r for r in rows if r["regime"] == regime and r["method"] == method]
            aggregate.append({"regime": regime, "method": method, "model_query_rows": len(selected),
                              "independent_paths": len(seeds)*CONFIG["independent_paths_per_seed_per_regime"],
                              "distinct_queries_correlated_within_path": len(seeds)*CONFIG["independent_paths_per_seed_per_regime"]*CONFIG["queries_per_path"],
                              "mean_l2_squared": float(np.mean([r["l2_squared"] for r in selected])),
                              "mean_online_seconds": float(np.mean([r["online_seconds"] for r in selected])),
                              "mean_amortized_seconds_k4": float(np.mean([r["amortized_seconds_k4"] for r in selected])),
                              "mean_offline_path_seconds": float(np.mean([r["offline_path_seconds"] for r in selected])),
                              "nonzero_output_changes": sum(r["committed"] for r in selected),
                              "truth_outside_envelope": sum(r["truth_outside_envelope"] for r in selected)})
    # Paired unit of uncertainty is a path, after averaging its queries and initializations.
    comparisons = []
    for regime in ("id", "shift"):
        for comparator in ("fresh_v2_single_ball", "fresh_joint_balls", "cache_single_ball", "cache_joint_best_ball",
                           "cache_joint_balls_no_early_exit", "one_newton", "full_newton"):
            paired = []
            for seed in seeds:
                for path in range(CONFIG["independent_paths_per_seed_per_regime"]):
                    left = [r for r in rows if r["data_seed"] == seed and r["path"] == path and r["regime"] == regime and r["method"] == "cache_joint_balls"]
                    right = [r for r in rows if r["data_seed"] == seed and r["path"] == path and r["regime"] == regime and r["method"] == comparator]
                    paired.append(float(np.mean([x["l2_squared"] for x in left])-np.mean([x["l2_squared"] for x in right])))
            comparisons.append({"regime": regime, "difference": "cache_joint_balls minus "+comparator,
                                "independent_path_count": len(paired), "mean_error_difference": float(np.mean(paired)),
                                "path_differences": paired, "negative_difference_paths": sum(x < 0 for x in paired),
                                "inference": "exploratory paired descriptive result; no hypothesis-test claim"})
    gate_groups = []
    for regime in ("all", "id", "shift"):
        for subset in ("all", "inside_enclosure", "outside_enclosure"):
            selected = [r for r in gate_pairs if (regime == "all" or r["regime"] == regime)
                        and (subset == "all" or bool(r["inside_enclosure"]) == (subset == "inside_enclosure"))]
            def mean(key):
                return float(np.mean([r[key] for r in selected])) if selected else None
            enabled = mean("enabled_joint_seconds")
            disabled = mean("disabled_joint_seconds")
            gate_groups.append({"regime": regime, "subset": subset, "model_query_pairs": len(selected),
                                "mean_gate_seconds": mean("gate_seconds"),
                                "mean_enabled_joint_seconds": enabled, "mean_disabled_joint_seconds": disabled,
                                "mean_enabled_online_seconds": mean("enabled_online_seconds"),
                                "mean_disabled_online_seconds": mean("disabled_online_seconds"),
                                "disabled_to_enabled_joint_time_ratio": disabled/enabled if enabled else None,
                                "exact_endpoint_matches": sum(r["exact_endpoint_match"] for r in selected),
                                "allclose_endpoint_matches": sum(r["allclose_endpoint_match"] for r in selected)})
    gate_comparison = {"model_query_pairs": len(gate_pairs),
                       "gate_hits": sum(r["inside_enclosure"] for r in gate_pairs),
                       "exact_endpoint_matches": sum(r["exact_endpoint_match"] for r in gate_pairs),
                       "allclose_endpoint_matches": sum(r["allclose_endpoint_match"] for r in gate_pairs),
                       "maximum_absolute_endpoint_difference": max((r["maximum_absolute_endpoint_difference"] for r in gate_pairs), default=0.),
                       "subgroups": gate_groups,
                       "comparison_scope": "Same inputs and same non-noop optimizer; exact membership gate toggled only. Pair order is fixed by seed/init/path/query parity. Joint time includes the gate and endpoint verification; online time also includes shared NN inference and query-specific recertification. No-op and outside-enclosure cases are all retained in overall results."}
    total_offline = sum(r["offline_seconds"] for r in path_costs)
    result = {"module": "pde_v3", "status": "completed", "config": CONFIG, "data_seeds": seeds,
              "aggregates": aggregate, "paired_path_comparisons": comparisons, "checks": checks,
              "early_noop_comparison": gate_comparison,
              "cache_preparation_total_seconds": total_offline,
              "source_models": model_sources,
              "certificate_scope": "For each query, every cached center is recertified against that query's exact polynomial forcing and beta>=0, mu>0, kappa>=0. Strong monotonicity and the Dirichlet Poincare lower constant 9 imply continuous L2 balls. Their intersection contains that query's same truth. The fixed coefficient envelope only constrains outputs. Exact Qcert on stored endpoint and nonnegative rational witness proves nonincrease in continuous squared L2 error.",
              "early_noop_scope": "Exact initial-to-center squared L2 distances are compared with all exact radii squared. If initial v belongs to C, u=v is an admissible truth, so any nonzero correction worsens that admissible case; the minimax no-op is returned without invoking the optimizer. The test uses no floating-point membership tolerance and no evaluator truth.",
              "timing_scope": "Sequential per-method online latency includes neural prediction and required recertification/optimization/verification. Cache construction and two origin Newton steps are separately measured and allocated over four queries. Offline NN training is reused and not reported as zero-cost fresh training. Evaluator manufactured forcing generation and exact error audits are outside method latency, inside total experiment elapsed time.",
              "known_limits": ["Finite four-coefficient polynomial output and manufactured truth; no general PINN or high-dimensional PDE benchmark.",
                               "SLSQP termination does not certify global optimality. Only its selected endpoint's exact witness is certified.",
                               "Two origin centers can become weak after parameter and forcing changes. Recertification is essential; old radii are not valid across queries.",
                               "Queries share paths and initialization repeats; neither is treated as an independent replication.",
                               "A certified envelope correction can be slower and less accurate than an unconstrained direct Newton solve.",
                               "Cache recertification alone changes no prediction. Its role is to provide updated enclosures, not an accuracy improvement."],
              "elapsed_seconds": perf_counter()-started}
    (output_dir/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
