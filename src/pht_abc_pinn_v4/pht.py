"""PHT v4: extrapolation-guarded clocks and health-feature ablations.

Synthetic mechanism study.  It reuses frozen v2 clocks and v3 posterior code;
it does not reproduce the published three-LSTM PHT benchmark.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from pht_abc_pinn.nn import MLP
from pht_abc_pinn_v2.pht import (
    NeuralClock, generate_data, nominal_clock, fit_parametric_clock,
    estimate_training_prior, physical_predict, HORIZONS,
)
from pht_abc_pinn_v3.pht import (
    posterior_with_evidence, fit_regressor, sensor_features,
    conformal_quantile, _aggregate,
)

CONDITIONS = ("id", "noisy", "heldout_load", "heldout_noisy", "future_load_shift")
INITIALIZATIONS = (11, 29)


def _csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


@dataclass(frozen=True)
class LogBlendClock:
    first: object
    second: object
    alpha: float

    def __call__(self, load):
        a = np.asarray(self.first(load), float)
        b = np.asarray(self.second(load), float)
        if np.any(a <= 0) or np.any(b <= 0):
            raise ValueError("Clock rates must be positive")
        return np.exp((1 - self.alpha) * np.log(a) + self.alpha * np.log(b))


@dataclass(frozen=True)
class GuardedClock:
    """Use neural interpolation in observed load support and parametric tails."""
    parametric: object
    neural: object
    low: float
    high: float
    transition: float = .15

    def __call__(self, load):
        x = np.asarray(load, float)
        p = np.asarray(self.parametric(x), float)
        n = np.asarray(self.neural(x), float)
        distance = np.maximum(self.low - x, 0.) + np.maximum(x - self.high, 0.)
        weight = np.exp(- (distance / self.transition) ** 2)
        return np.exp((1 - weight) * np.log(p) + weight * np.log(n))


def _prediction_metrics(truth, prediction, probability):
    event = truth[:, None] <= np.asarray(HORIZONS)
    return {
        "rmse": float(np.sqrt(np.mean((prediction - truth) ** 2))),
        "mae": float(np.mean(np.abs(prediction - truth))),
        "brier": float(np.mean((probability - event) ** 2)),
    }


def _head_sensor(obs):
    return np.column_stack((obs.sensor, obs.future_load))


def _head_health(obs, health):
    return np.column_stack((np.asarray(health).reshape(-1), obs.future_load))


def _head_full(obs, health):
    return np.column_stack((obs.sensor, obs.future_load, np.asarray(health).reshape(-1)))


def _alignment_ablation(output_dir: Path, seeds):
    rows, details = [], []
    for seed in seeds:
        base = 44_000_000 + int(seed) * 1000
        splits = {name: generate_data(n, base + offset, "nonlinear_clock")
                  for name, n, offset in (("A", 320, 1), ("Av", 120, 2),
                                          ("B", 320, 3), ("Bv", 120, 4),
                                          ("C", 159, 5))}
        tests = {condition: generate_data(160, base + 20 + i, "nonlinear_clock", condition)
                 for i, condition in enumerate(CONDITIONS)}
        a, at = splits["A"]; av, avt = splits["Av"]
        b, bt = splits["B"]; bv, bvt = splits["Bv"]
        c, ct = splits["C"]
        for init in INITIALIZATIONS:
            encoder, enc_info = fit_regressor(sensor_features(a), np.log(at.tau[:, -1]),
                                              sensor_features(av), np.log(avt.tau[:, -1]), init)
            health = lambda ob: np.exp(np.clip(encoder.predict(sensor_features(ob))[:, 0], -10, 10))
            hb, hv, hc = health(b), health(bv), health(c)
            details.append({"data_seed": seed, "init": init, "component": "encoder", **enc_info})
            specs = {
                "sensor_only": (_head_sensor(b), _head_sensor(bv)),
                "health_only": (_head_health(b, hb), _head_health(bv, hv)),
                "full_sensor_health": (_head_full(b, hb), _head_full(bv, hv)),
                "teacher_train_sensor_deploy": (_head_full(b, bt.tau[:, -1]), _head_full(bv, hv)),
                "mixed_teacher_sensor": (
                    np.vstack((_head_full(b, bt.tau[:, -1]), _head_full(b, hb))),
                    _head_full(bv, hv),
                ),
            }
            targets = {name: np.r_[bt.rul, bt.rul] if name == "mixed_teacher_sensor" else bt.rul
                       for name in specs}
            heads = {}
            for name, (x, xv) in specs.items():
                head, info = fit_regressor(x, targets[name], xv, bvt.rul, init)
                heads[name] = head
                details.append({"data_seed": seed, "init": init, "component": name, **info})
            support_low, support_high = float(a.loads.min()), float(a.loads.max())
            for condition, (obs, truth) in tests.items():
                h = health(obs)
                rng = np.random.default_rng(base + 900 + init + CONDITIONS.index(condition))
                permuted = h[rng.permutation(len(h))]
                condition_predictions = {}
                calibration_predictions = {}
                for name, head in heads.items():
                    if name == "sensor_only": x = _head_sensor(obs); xc = _head_sensor(c)
                    elif name == "health_only": x = _head_health(obs, h); xc = _head_health(c, hc)
                    else: x = _head_full(obs, h); xc = _head_full(c, hc)
                    cpred = np.maximum(0, head.predict(xc)[:, 0])
                    q = conformal_quantile(cpred - ct.rul)
                    pred = np.maximum(0, head.predict(x)[:, 0])
                    condition_predictions[name] = pred
                    calibration_predictions[name] = cpred
                    lower = np.maximum(0, pred - q)
                    rows.append({"data_seed": seed, "initialization_seed": init,
                                 "condition": condition, "method": name,
                                 "rmse": float(np.sqrt(np.mean((pred - truth.rul) ** 2))),
                                 "mae": float(np.mean(np.abs(pred - truth.rul))),
                                 "coverage": float(np.mean(truth.rul >= lower)),
                                 "mean_lower": float(lower.mean()),
                                 "health_proxy_rmse": float(np.sqrt(np.mean((h - truth.tau[:, -1]) ** 2))),
                                 "n_test": len(obs)})
                # Observable support gate: health-only for past-load extrapolation,
                # sensor-only for future-only extrapolation, mixed representation otherwise.
                past_out = np.any((obs.loads < support_low) | (obs.loads > support_high), axis=1)
                future_out = (obs.future_load < support_low) | (obs.future_load > support_high)
                gated = condition_predictions["mixed_teacher_sensor"].copy()
                gated[future_out] = condition_predictions["sensor_only"][future_out]
                gated[past_out] = condition_predictions["health_only"][past_out]
                gated_c = calibration_predictions["mixed_teacher_sensor"]
                qg = conformal_quantile(gated_c - ct.rul)
                lower = np.maximum(0, gated - qg)
                rows.append({"data_seed": seed, "initialization_seed": init,
                             "condition": condition, "method": "support_gated_head",
                             "rmse": float(np.sqrt(np.mean((gated - truth.rul) ** 2))),
                             "mae": float(np.mean(np.abs(gated - truth.rul))),
                             "coverage": float(np.mean(truth.rul >= lower)),
                             "mean_lower": float(lower.mean()),
                             "health_proxy_rmse": float(np.sqrt(np.mean((h - truth.tau[:, -1]) ** 2))),
                             "n_test": len(obs)})
                full = heads["full_sensor_health"]
                pred = np.maximum(0, full.predict(_head_full(obs, permuted))[:, 0])
                rows.append({"data_seed": seed, "initialization_seed": init,
                             "condition": condition, "method": "full_permuted_health",
                             "rmse": float(np.sqrt(np.mean((pred - truth.rul) ** 2))),
                             "mae": float(np.mean(np.abs(pred - truth.rul))),
                             "coverage": None, "mean_lower": None,
                             "health_proxy_rmse": float(np.sqrt(np.mean((h - truth.tau[:, -1]) ** 2))),
                             "n_test": len(obs)})
    _csv(output_dir / "alignment_ablation.csv", rows)
    (output_dir / "alignment_training.json").write_text(json.dumps(details, indent=2, allow_nan=False))
    return {
        "aggregate": _aggregate(rows, ["condition", "method"],
                                ["rmse", "mae", "health_proxy_rmse"]),
        "raw": rows,
    }


def run_experiment(output_dir, seeds):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    rows, choices, provenance = [], [], []
    started = perf_counter()
    for seed in seeds:
        train, _ = generate_data(320, int(seed) * 1000 + 101, "nonlinear_clock", "id")
        validation_id, val_id_truth = generate_data(160, 45_000_000 + int(seed) * 1000 + 1,
                                                    "nonlinear_clock", "id")
        validation_shift, val_shift_truth = generate_data(160, 45_000_000 + int(seed) * 1000 + 2,
                                                          "nonlinear_clock", "future_load_shift")
        parametric, param_info = fit_parametric_clock(train)
        prior = estimate_training_prior(train, nominal_clock)
        path = root / "results/v2/pht/models" / f"clock_{seed}_nonlinear_clock_11.npz"
        neural = NeuralClock(11); neural.net = MLP.load(path)
        provenance.append({"data_seed": int(seed), "checkpoint": str(path.relative_to(root)),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "parametric": param_info})
        low, high = float(train.loads.min()), float(train.loads.max())
        guarded = GuardedClock(parametric, neural, low, high)
        alphas = [0., .25, .5, .75, 1.]
        alpha_scores = []
        for alpha in alphas:
            clock = LogBlendClock(parametric, neural, alpha)
            p1 = physical_predict(validation_id, clock)["rul"]
            p2 = physical_predict(validation_shift, clock)["rul"]
            id_rmse = float(np.sqrt(np.mean((p1 - val_id_truth.rul) ** 2)))
            shift_rmse = float(np.sqrt(np.mean((p2 - val_shift_truth.rul) ** 2)))
            alpha_scores.append({"alpha": alpha, "id_rmse": id_rmse, "shift_rmse": shift_rmse,
                                 "mean_normalized_rmse": .5 * (id_rmse / np.std(val_id_truth.rul) +
                                                                 shift_rmse / np.std(val_shift_truth.rul))})
        selected = min(alpha_scores, key=lambda x: x["mean_normalized_rmse"])
        shrink = LogBlendClock(parametric, neural, selected["alpha"])
        choices.append({"data_seed": int(seed), "training_load_support": [low, high],
                        "selected_alpha": selected["alpha"], "development_scores": alpha_scores})
        clocks = {"parametric": parametric, "neural": neural,
                  "guarded": guarded, "dev_shrink": shrink}
        for ci, condition in enumerate(CONDITIONS):
            obs, truth = generate_data(160, 46_000_000 + int(seed) * 1000 + ci,
                                       "nonlinear_clock", condition)
            for name, clock in clocks.items():
                t0 = perf_counter(); post = posterior_with_evidence(obs, clock, prior, order=128)
                seconds = perf_counter() - t0
                metric = _prediction_metrics(truth.rul, post["rul"], post["failure_probability"])
                rows.append({"data_seed": int(seed), "condition": condition,
                             "method": name + "_posterior", **metric,
                             "inference_seconds": seconds, "n_test": len(obs)})
                t0 = perf_counter(); ls = physical_predict(obs, clock)["rul"]
                seconds = perf_counter() - t0
                event = (ls[:, None] <= np.asarray(HORIZONS)).astype(float)
                metric = _prediction_metrics(truth.rul, ls, event)
                rows.append({"data_seed": int(seed), "condition": condition,
                             "method": name + "_ls", **metric,
                             "inference_seconds": seconds, "n_test": len(obs)})
    alignment = _alignment_ablation(output_dir, seeds)
    _csv(output_dir / "clock_metrics.csv", rows)
    (output_dir / "clock_choices.json").write_text(json.dumps(choices, indent=2))
    result = {
        "module": "pht_v4",
        "config": {"data_seeds": list(map(int, seeds)), "conditions": list(CONDITIONS),
                   "guard_transition": .15, "alpha_grid": [0., .25, .5, .75, 1.],
                   "fresh_evaluation": True},
        "clock_aggregate": _aggregate(rows, ["condition", "method"],
                                      ["rmse", "mae", "brier", "inference_seconds"]),
        "raw_clock_metrics": rows,
        "alignment": alignment,
        "choices": choices,
        "provenance": provenance,
        "elapsed_seconds": perf_counter() - started,
        "limitations": [
            "Synthetic cumulative-exposure proxy, not the published three-LSTM PHT reproduction.",
            "The development shrinkage uses labeled ID and future-shift examples and is a declared distribution-aware challenger.",
            "The guarded clock assumes observed training load support is a meaningful extrapolation boundary.",
            "Head ablations can reveal feature use but do not identify a unique physical health coordinate."
        ]
    }
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
