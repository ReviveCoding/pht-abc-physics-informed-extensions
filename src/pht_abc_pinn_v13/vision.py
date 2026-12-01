"""Hold joint shift out of point-policy choice and measure simultaneous scene coverage."""

import argparse
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from pht_abc_pinn.vision import box_parameters
from pht_abc_pinn_v13.evidence_io import csv_write
from pht_abc_pinn_v2.vision import (
    CONFIG,
    make_data,
    fit_corrector,
    containment_scores,
    conformal_quantile,
    outer_box,
    box_contains,
)
from pht_abc_pinn_v4.vision import REGIMES, OBJECTS_PER_SCENE, _sample_scenes
from pht_abc_pinn_v8.vision import (
    _ensemble_boxes,
    _correct_geometry,
    _depth_scene,
    _nms_loss,
)
from pht_abc_pinn_v10.vision import _fit_residual, _features
from pht_abc_pinn_v12.common import dump_json

MARGINAL = REGIMES[:3]
SEEDS = tuple(range(3301, 3331))


def bias_observations(n, seed, regime):
    """Generate eight sensor frames, then estimate each scene's bias from observations."""
    rng = np.random.default_rng(seed)
    target = float(regime in ("geometry_bias", "joint_shift"))
    q = 0.05 if regime == "joint_shift" else 0.025
    sigma = 0.10 if regime in ("detection_range_shift", "joint_shift") else 0.06
    coeff = np.array([1.0, 0.9, 1.1, 0.7])
    state = target + rng.normal(0, 0.08, n)
    frames = []
    for _ in range(8):
        state = 0.86 * state + 0.14 * target + rng.normal(0, q, n)
        frames.append(
            (
                state[:, None] * coeff
                + rng.normal(size=(n, 4)) * sigma * np.array([1, 1, 1.2, 0.9])
            )
            / coeff
        )
    return np.median(np.stack(frames), axis=(0, 2))


def fit_candidates():
    train, _ = _sample_scenes(280, 730001, "id")
    dev, _ = _sample_scenes(160, 730002, "id")
    residual, _ = _fit_residual(train, dev)
    models = []
    with TemporaryDirectory() as tmp:
        for seed in (101, 202, 303):
            tr = make_data(CONFIG["n_train"], seed * 1000 + 1)
            val = make_data(CONFIG["n_validation"], seed * 1000 + 2)
            model, _ = fit_corrector(
                tr, val, "abc", 11, Path(tmp), f"data{seed}_init11"
            )
            models.append(model)
    depth_cut = float(np.quantile(_depth_scene(train).mean(1), 0.90))
    return residual, models, depth_cut


def scene(regime, seed, n, fit):
    residual, models, cut = fit
    data, _ = _sample_scenes(n, seed, regime)
    cue = bias_observations(n, seed + 1300000, regime)
    depth = _depth_scene(data).mean(1)
    anchor = residual.predict(data)
    abc = _ensemble_boxes(models, data.observations)
    corrected = _correct_geometry(data.observations, cue, 1.0)
    return dict(
        data=data,
        anchor=anchor,
        abc=abc,
        corrected=corrected,
        bias=np.clip(cue, 0, 1),
        far=(depth > cut).astype(float),
        group=(2 * (np.abs(cue) > 0.5) + (depth > cut)).astype(int),
    )


def compose(cell, settings):
    intercept, bias, depth, physics = settings
    w = np.clip(intercept + bias * cell["bias"] + depth * cell["far"], 0, 1)
    w = np.repeat(w, OBJECTS_PER_SCENE)[:, None]
    candidate = (1 - physics) * cell["abc"] + physics * cell["corrected"]
    return cell["anchor"] + w * (candidate - cell["anchor"])


def sides(point, target):
    return np.maximum(
        0, np.column_stack((point[:, :2] - target[:, :2], target[:, 2:] - point[:, 2:]))
    )


def edge_inputs(cell, p):
    sizes = np.maximum(1e-4, np.tile(p[:, 2:] - p[:, :2], (1, 2)))
    cues = np.repeat(np.c_[cell["bias"], cell["far"]], OBJECTS_PER_SCENE, axis=0)
    return np.c_[_features(cell["data"]), cues, (p - cell["corrected"]) / sizes], sizes


def scales(cell, p, models):
    x, size = edge_inputs(cell, p)
    adaptive = np.column_stack([np.maximum(0.005, m.predict(x)) for m in models]) * size
    return {"relative": size, "edge_quantile": adaptive}


def calibrate(cells, settings, models):
    values = {key: [] for key in ("relative", "edge_quantile")}
    groups = []
    for cell in cells:
        p = compose(cell, settings)
        for key, s in scales(cell, p, models).items():
            score = (
                containment_scores(p, cell["data"].labels, s)
                .reshape(-1, OBJECTS_PER_SCENE)
                .max(1)
            )
            values[key].extend(score)
        groups.extend(cell["group"])
    groups = np.array(groups)
    out = {}
    for key, v in values.items():
        q = {"global": conformal_quantile(np.array(v), 0.10)}
        for group in range(4):
            sub = np.array(v)[groups == group]
            if len(sub) >= 50:
                q[str(group)] = conformal_quantile(sub, 0.10)
        out[key] = q
    return out


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    fit = fit_candidates()
    tune = [scene(r, 740000 + i, 180, fit) for i, r in enumerate(MARGINAL)]
    grid = []
    for config in product((0.0, 0.25), (0.5, 1.0), (0.0, 0.5, 1.0), (0.5, 1.0)):
        losses = [
            float(_nms_loss(compose(cell, config), cell["data"]).mean())
            for cell in tune
        ]
        grid.append((max(losses), np.mean(losses), config))
    settings = min(grid)[2]
    train = [scene(r, 750000 + i, 300, fit) for i, r in enumerate(MARGINAL)]
    x, y = [], []
    for cell in train:
        p = compose(cell, settings)
        xx, size = edge_inputs(cell, p)
        x.append(xx)
        y.append(sides(p, cell["data"].labels) / size)
    x, y = np.vstack(x), np.vstack(y)
    models = [
        HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.8,
            max_iter=100,
            max_depth=3,
            learning_rate=0.05,
            l2_regularization=2.0,
            random_state=610 + j,
        ).fit(x, y[:, j])
        for j in range(4)
    ]
    cal = [scene(r, 760000 + i, 420, fit) for i, r in enumerate(REGIMES)]
    calibration = {
        "marginal_only": calibrate(cal[:3], settings, models),
        "includes_joint": calibrate(cal, settings, models),
    }
    dump_json(
        out / "policy.json",
        dict(
            point_weights=list(settings),
            fit_regimes=list(MARGINAL),
            depth_threshold=fit[2],
            calibration=calibration,
            coverage_target=0.9,
            area_cap=3.0,
        ),
    )
    points, regions = [], []
    for seed in SEEDS:
        for i, r in enumerate(REGIMES):
            cell = scene(r, 800000 + 100 * seed + i, 80, fit)
            data = cell["data"]
            p = compose(cell, settings)
            for name, box in (
                ("id_residual", cell["anchor"]),
                ("abc", cell["abc"]),
                ("separate_shift_fit", p),
            ):
                losses = _nms_loss(box, data)
                points.append(
                    dict(
                        seed=seed,
                        regime=r,
                        method=name,
                        scenes=len(losses),
                        loss_sum=float(losses.sum()),
                    )
                )
            for scale_name, s in scales(cell, p, models).items():
                for cal_name, qs in calibration.items():
                    q = qs[scale_name]
                    per_scene = [q.get(str(g), q["global"])[0] for g in cell["group"]]
                    box = outer_box(
                        p, s * np.repeat(per_scene, OBJECTS_PER_SCENE)[:, None], 1.0
                    )
                    hits = (
                        box_contains(box, data.labels)
                        .reshape(-1, OBJECTS_PER_SCENE)
                        .all(1)
                    )
                    ratio = box_parameters(box)[:, 2:].prod(1) / box_parameters(
                        data.labels
                    )[:, 2:].prod(1)
                    regions.append(
                        dict(
                            seed=seed,
                            regime=r,
                            scale=scale_name,
                            calibration=cal_name,
                            scenes=len(hits),
                            covered=int(hits.sum()),
                            objects=len(ratio),
                            area_sum=float(ratio.sum()),
                        )
                    )
    csv_write(out / "nms.csv", points)
    csv_write(out / "regions.csv", regions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
