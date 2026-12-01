"""Confirm synthetic specialist routing and calibrate a veto for harmful switches."""

import argparse
from pathlib import Path
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from pht_abc_pinn_v13.evidence_io import csv_write
from pht_abc_pinn_v12 import pht as base
from pht_abc_pinn_v12.common import (
    SEED_POOLS,
    dump_json,
    rmse,
    seed_all,
    quantile_higher,
)

SEEDS = tuple(range(3101, 3131))
TRAIN_CONDITIONS = base.CONDITIONS[:5]


def features(system, models, condition, seeds, n, offset):
    pack, missing, history = base._make(condition, seeds, n, offset)
    pred = base._preds(system, models, pack)
    x = base._diag(system, pack, (missing, history), pred)
    return x, pred, pack.rul


def fit_gates(system, models):
    def pool(splits, n, offset):
        return [
            features(system, models, c, splits, n, offset + i)
            for i, c in enumerate(TRAIN_CONDITIONS)
        ]

    dev = pool(SEED_POOLS["development"], 65, 100)
    cal = pool(SEED_POOLS["calibration"], 70, 200)
    x = np.vstack([s[0] for s in dev])

    def regret(parts):
        loss = np.vstack([(p - y[:, None]) ** 2 for _, p, y in parts])
        return loss[:, 1:] - loss[:, :1]

    r = regret(dev)
    estimators = [
        HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=3,
            learning_rate=0.05,
            max_iter=180,
            l2_regularization=3.0,
            random_state=90 + j,
        ).fit(x, r[:, j])
        for j in range(3)
    ]
    risk = [
        HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=120,
            l2_regularization=3.0,
            random_state=501 + j,
        ).fit(x, r[:, j] > 0)
        for j in range(3)
    ]
    cx = np.vstack([s[0] for s in cal])
    residual = regret(cal) - np.column_stack([m.predict(cx) for m in estimators])
    options = []
    for level in (0.5, 0.6, 0.7, 0.8, 0.9):
        q = [quantile_higher(col, level) for col in residual.T]
        gate = base.RegretGate(estimators, q, 0.0)
        rms, harm = [], []
        for xx, p, y in cal:
            g, ch, _ = gate.predict(xx, p, np.zeros(len(y), bool))
            rms.append(rmse(y, g))
            harm.append(np.mean((ch > 0) & ((g - y) ** 2 > (p[:, 0] - y) ** 2)))
        ok = rms[0] <= 1.02 * rmse(cal[0][2], cal[0][1][:, 0]) and np.mean(harm) <= 0.12
        options.append(
            ((int(not ok), np.mean(rms), max(rms), np.mean(harm), -level), gate, level)
        )
    _, gate, level = min(options, key=lambda z: z[0])
    tune = pool(tuple(range(2301, 2306)), 80, 600)
    stats = []
    for xx, p, y in tune:
        raw, ch, _ = gate.predict(xx, p, (xx[:, 8] > 0) | (xx[:, 9] > 0))
        risk_score = selected_risk(risk, xx, ch)
        stats.append((p[:, 0], raw, ch, risk_score, y))
    default_rmse = np.mean([rmse(y, z) for _, z, _, _, y in stats])
    grid = []
    for threshold in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 1.0):
        for blend in (0.5, 0.75, 1.0):
            rms, harms = [], []
            for anchor, z, ch, score, y in stats:
                use = (ch > 0) & (score <= threshold)
                pred = np.where(use, anchor + blend * (z - anchor), anchor)
                rms.append(rmse(y, pred))
                harms.append(np.mean(use & ((pred - y) ** 2 > (anchor - y) ** 2)))
            grid.append(
                dict(
                    threshold=threshold,
                    blend=blend,
                    rmse=float(np.mean(rms)),
                    harm=float(np.mean(harms)),
                )
            )
    best = min(
        grid,
        key=lambda z: (
            z["harm"] > 0.08 or z["rmse"] > 1.1 * default_rmse,
            z["rmse"],
            z["harm"],
            z["threshold"],
        ),
    )
    return (
        gate,
        risk,
        dict(
            regret_level=level, offsets=list(gate.q), veto=best, development_grid=grid
        ),
    )


def selected_risk(models, x, choice):
    risks = np.column_stack([m.predict_proba(x)[:, 1] for m in models])
    return risks[np.arange(len(x)), np.maximum(0, choice - 1)]


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    seed_all(79)
    system = base.build_clock_system()
    models = base._train_models()
    gate, risk, settings = fit_gates(system, models)
    dump_json(out / "policy.json", settings)
    rows = []
    for seed in SEEDS:
        for i, c in enumerate(base.CONDITIONS):
            x, p, y = features(system, models, c, (seed,), 160, 300 + i)
            shield = (x[:, 8] > 0) | (x[:, 9] > 0)
            z, ch, _ = gate.predict(x, p, shield)
            cfg = settings["veto"]
            accept = (ch > 0) & (selected_risk(risk, x, ch) <= cfg["threshold"])
            guarded = np.where(accept, p[:, 0] + cfg["blend"] * (z - p[:, 0]), p[:, 0])
            for name, pred, use in (
                ("tri_regime", p[:, 0], np.zeros(len(y), bool)),
                ("regret_gate", z, ch > 0),
                ("risk_veto", guarded, accept),
            ):
                e = (pred - y) ** 2
                rows.append(
                    dict(
                        seed=seed,
                        condition=c,
                        method=name,
                        n=len(y),
                        sse=float(e.sum()),
                        switches=int(use.sum()),
                        harmful=int(np.sum(use & (e > (p[:, 0] - y) ** 2))),
                        shield_switches=int(np.sum(use & shield)),
                    )
                )
        print(seed, flush=True)
    csv_write(out / "metrics.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
