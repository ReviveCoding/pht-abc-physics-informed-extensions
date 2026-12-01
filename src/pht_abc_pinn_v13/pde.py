"""Time complete online certified requests on the manufactured 64 by 64 grid."""

import argparse
import os
import platform
from pathlib import Path
from time import perf_counter, perf_counter_ns
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from pht_abc_pinn_v13.evidence_io import csv_write
from pht_abc_pinn_v12 import pde as ref
from pht_abc_pinn_v9.pde import _step
from pht_abc_pinn_v12.common import SEED_POOLS, dump_json, quantile_higher

SEEDS = tuple(range(3201, 3211))
POLICIES = ("cold", "learned_router", "warm", "residual_router")


def fit():
    L, B, q, lam = ref._grid(64)
    train = np.vstack(
        [ref._sample(30, 180_000_000 + s, False) for s in SEED_POOLS["training"]]
    )
    _, u, c = ref._forcing(L, B, train)
    coef = ref._fit_surrogate(train, c)
    mean, basis, pod = ref._pod_fit(train, u, rank=10)
    tm, ts = train.mean(0), train.std(0) + 1e-6
    args = (L, B, q, lam, coef, mean, basis, pod)
    model, limits = {}, {}

    def training_data(seeds):
        rows = {m: ([], [], []) for m in ref.METHODS}
        for case in ref._generate_cases(*args, seeds):
            for tol in ref.TOLS:
                x = ref._case_features(
                    L,
                    B,
                    q,
                    lam,
                    case["p"],
                    case["f"],
                    case["starts"],
                    tol,
                    tm,
                    ts,
                    case["prev_dist"],
                )
                for m in ref.METHODS:
                    rec, ok = ref._pick(case["traj"][m], tol)
                    rows[m][0].append(x[m])
                    rows[m][1].append(np.log1p(rec["seconds"]))
                    rows[m][2].append(int(ok))
        return rows

    tr = training_data(SEED_POOLS["training"][:2] + SEED_POOLS["development"][:2])
    cal = training_data(SEED_POOLS["calibration"][:2])
    for i, m in enumerate(ref.METHODS):
        x, y, ok = tr[m]
        time_model = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=3,
            learning_rate=0.05,
            max_iter=160,
            l2_regularization=2.0,
            random_state=120 + i,
        ).fit(x, y)
        clf = (
            HistGradientBoostingClassifier(
                max_depth=3,
                learning_rate=0.05,
                max_iter=120,
                l2_regularization=2.0,
                random_state=130 + i,
            ).fit(x, ok)
            if len(set(ok)) > 1
            else float(np.mean(ok))
        )
        model[m] = time_model, clf
        limits[m] = quantile_higher(cal[m][1] - time_model.predict(cal[m][0]), 0.9)
    return args, (tm, ts, model, limits)


def solve(L, q, lam, p, f, u, tol, limit):
    linear_fallbacks = 0
    for i in range(limit + 1):
        _, bound, _ = ref._cert(L, u, f, *p[:3], q, lam)
        if bound <= tol or i == limit:
            return u, bound, i, linear_fallbacks
        u, _, fb, _, _, _ = _step(L, u, f, *p[:3])
        linear_fallbacks += int(fb)


def request(policy, setup, params, p, f, tol, prev, prevp):
    L, B, q, lam, coef, mean, basis, pod = setup
    tm, ts, models, limits = params
    start = perf_counter_ns()
    cold = np.zeros_like(f)
    name, init = "cold", cold
    if policy == "learned_router":
        starts = dict(
            cold=cold,
            learned=ref._predict(B, coef, p[None])[:, 0],
            pod=ref._pod_predict(mean, basis, pod, p[None])[:, 0],
            previous=cold if prev is None else prev,
        )
        dist = 10.0 if prevp is None else float(np.linalg.norm(p - prevp))
        x = ref._case_features(L, B, q, lam, p, f, starts, tol, tm, ts, dist)
        times = {}
        for m, (reg, clf) in models.items():
            xx = x[m][None]
            prob = clf if isinstance(clf, float) else clf.predict_proba(xx)[0, 1]
            if prob >= 0.8:
                times[m] = reg.predict(xx)[0] + limits[m]
        name = min(times, key=times.get) if times else "cold"
        init = starts[name]
    elif policy in ("warm", "residual_router"):
        # A cold certificate costs one matvec and can terminate the request.
        # A certified previous solution can be reused on a sequential request.
        if policy == "residual_router":
            for name, init in (
                [("previous", prev), ("cold", cold)]
                if prev is not None
                else [("cold", cold)]
            ):
                _, bound, _ = ref._cert(L, init, f, *p[:3], q, lam)
                if bound <= tol:
                    return init, bound, 0, 0, False, name, perf_counter_ns() - start
        name, init = "learned", ref._predict(B, coef, p[None])[:, 0]
    u, bound, steps, linear = solve(
        L, q, lam, p, f, init, tol, 12 if policy == "cold" else 6
    )
    fallback = bound > tol and policy != "cold"
    if fallback:
        u, bound, extra, fb = solve(L, q, lam, p, f, cold, tol, 12)
        steps += extra
        linear += fb
    return u, bound, steps, linear, fallback, name, perf_counter_ns() - start


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    begin = perf_counter()
    setup, params = fit()
    offline = perf_counter() - begin
    L, B, q, *_ = setup
    rows = []
    for seed in SEEDS:
        for ci, condition in enumerate(
            ("id", "shift", "random_field", "sequential_path")
        ):
            ps = (
                ref._sequential(2, 181000000 + seed)
                if ci == 3
                else ref._sample(1, 181000000 + seed * 10 + ci, ci != 0)
            )
            fs, truth, _ = (
                ref._random_truth(L, B, ps, 182000000 + seed)
                if ci == 2
                else ref._forcing(L, B, ps)
            )
            for ti, tol in enumerate(ref.TOLS):
                for rep in range(3):
                    histories = {m: (None, None) for m in POLICIES}
                    for case, p in enumerate(ps):
                        rng = np.random.default_rng([seed, ci, ti, rep, case])
                        for method in rng.permutation(POLICIES):
                            u, bound, steps, linear, fb, chosen, ns = request(
                                method,
                                setup,
                                params,
                                p,
                                fs[:, case],
                                tol,
                                *histories[method],
                            )
                            error = float(abs(q @ (u - truth[:, case])))
                            if bound > tol or error > bound + 1e-12:
                                raise AssertionError((condition, tol, bound, error))
                            histories[method] = u, p
                            rows.append(
                                dict(
                                    seed=seed,
                                    condition=condition,
                                    case=case,
                                    tolerance=tol,
                                    rep=rep,
                                    method=method,
                                    online_ns=ns,
                                    chosen=chosen,
                                    cold_restart=int(fb),
                                    linear_fallbacks=linear,
                                    newton_steps=steps,
                                    qoi_error=error,
                                    bound=bound,
                                )
                            )
    csv_write(out / "requests.csv", rows)
    dump_json(
        out / "timing.json",
        dict(
            timer="perf_counter_ns",
            replicates=3,
            offline_training_seconds=offline,
            processor=platform.machine(),
            platform=platform.system(),
            numpy=np.__version__,
            cpu_affinity=sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            threads={
                k: os.environ.get(k)
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
