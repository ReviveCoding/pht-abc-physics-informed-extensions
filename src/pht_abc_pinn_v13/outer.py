"""Prospectively score point-preserving regions calibrated for a declared joint shift."""

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from pht_abc_pinn_v13.evidence_io import csv_write
from pht_abc_pinn_v2.vision import (
    containment_scores,
    conformal_quantile,
    outer_box,
    box_contains,
)
from pht_abc_pinn_v4.vision import OBJECTS_PER_SCENE
from pht_abc_pinn_v12.common import dump_json
from pht_abc_pinn_v13.vision import (
    fit_candidates,
    scene,
    compose,
    edge_inputs,
    sides,
    scales,
)

SEEDS = tuple(range(4301, 4331))


def measure(p, t, s, q):
    box = outer_box(p, s, q)
    covered = box_contains(box, t).reshape(-1, OBJECTS_PER_SCENE).all(1)
    ratio = (box[:, 2:] - box[:, :2]).prod(1) / (t[:, 2:] - t[:, :2]).prod(1)
    return dict(
        scenes=len(covered),
        covered=int(covered.sum()),
        objects=len(ratio),
        area_sum=float(ratio.sum()),
    )


def run(policy, out):
    out.mkdir(parents=True, exist_ok=True)
    weights = json.loads(policy.read_text())["point_weights"]
    fit = fit_candidates()

    def sample(seed, n):
        cell = scene("joint_shift", seed, n, fit)
        p = compose(cell, weights)
        return cell, p, cell["data"].labels

    tr, p, t = sample(890001, 1600)
    x, size = edge_inputs(tr, p)
    target = sides(p, t) / size
    models = [
        HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.85,
            max_depth=3,
            max_iter=140,
            learning_rate=0.05,
            l2_regularization=2.0,
            random_state=910 + j,
        ).fit(x, target[:, j])
        for j in range(4)
    ]
    calibration, p, t = sample(890002, 1400)
    quantiles = {}
    for name, s in scales(calibration, p, models).items():
        score = containment_scores(p, t, s).reshape(-1, OBJECTS_PER_SCENE).max(1)
        for alpha in (0.10, 0.075, 0.05):
            q, rank = conformal_quantile(score, alpha)
            quantiles[f"{name}_{alpha}"] = dict(scale=name, alpha=alpha, q=q, rank=rank)
    tune, p, t = sample(890003, 1000)
    tuning = scales(tune, p, models)
    candidates = []
    for label, settings in quantiles.items():
        r = measure(p, t, tuning[settings["scale"]], settings["q"])
        cov = r["covered"] / r["scenes"]
        area = r["area_sum"] / r["objects"]
        candidates.append(dict(method=label, coverage=cov, area=area))
    # A one percentage-point development buffer leaves room for sampling error.
    chosen = min(
        candidates,
        key=lambda z: (
            z["coverage"] < 0.91 or z["area"] > 3.0,
            max(0, 0.91 - z["coverage"]),
            z["area"],
        ),
    )["method"]
    dump_json(
        out / "policy.json",
        dict(
            quantiles=quantiles,
            development=candidates,
            selected=chosen,
            independent_confirmation_seeds=list(SEEDS),
            fit_scenes=1600,
            calibration_scenes=1400,
            tune_scenes=1000,
        ),
    )
    rows = []
    for seed in SEEDS:
        cell, p, t = sample(900000 + seed, 80)
        sc = scales(cell, p, models)
        for name, settings in quantiles.items():
            rows.append(
                dict(
                    seed=seed,
                    method=name,
                    **measure(p, t, sc[settings["scale"]], settings["q"]),
                )
            )
    csv_write(out / "regions.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point_policy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.point_policy, args.output)
