"""Bounded ABC, raw-label training and a scene-level robust moment program.

This is a synthetic box-feature experiment. The finite-support population is
explicitly different from the untruncated v2 generator. A statistical bound
is not an outward-rounded floating-point proof or a shifted-population claim.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from pht_abc_pinn.nn import MLP, Standardizer, sigmoid
from pht_abc_pinn.vision import Dataset, Observations, box_parameters, localization_metrics
from pht_abc_pinn_v2.vision import (
    Corrector, box_contains, conformal_quantile, containment_scores,
    make_data, outer_box,
)


CONFIG = {
    "initialization_seed": 11,
    "objects_per_scene": 3,
    "training_scenes": 200,
    "validation_scenes": 86,
    "risk_scenes": 2048,
    "calibration_scenes": 399,
    "evaluation_scenes_per_regime": 600,
    "training_steps": 600,
    "batch_size": 128,
    "hidden_dims": [24, 24],
    "learning_rate": .003,
    "envelope_span_bound_raw_size_units": .6,
    "endpoint_label_error_bound_raw_size_units": 1.,
    "family_risk_delta": .05,
    "conformal_alpha": .1,
    "regimes": ["id", "detection_range_shift", "geometry_bias", "joint_shift"],
    "candidate_experts": ["projected_geometry", "bounded_raw_gt_nn"],
    "soft_groups": 2,
    "statistical_unit": "scene of three independently generated matched objects",
}


def _checked_boxes(boxes):
    b = np.asarray(boxes, dtype=float)
    if b.ndim != 2 or b.shape[1] != 4 or np.any(~np.isfinite(b)):
        raise ValueError("Expected finite n by four box coordinates.")
    box_parameters(b)
    return b


def project_envelope(boxes, raw, inflated):
    raw, inflated = _checked_boxes(raw), _checked_boxes(inflated)
    boxes = np.asarray(boxes, dtype=float)
    if boxes.shape != raw.shape or np.any(~np.isfinite(boxes)):
        raise ValueError("Candidate coordinates must be finite and match the envelope.")
    if not np.all(box_contains(inflated, raw)):
        raise ValueError("Inflation must contain the original box.")
    # Direct corners avoid division by a zero inflation width.
    lower = np.column_stack((inflated[:, :2], raw[:, 2:]))
    upper = np.column_stack((raw[:, :2], inflated[:, 2:]))
    return np.minimum(upper, np.maximum(lower, boxes))


def inside_envelope(boxes, raw, inflated, tolerance=0.):
    b = np.asarray(boxes)
    return np.all(b[:, :2] <= raw[:, :2] + tolerance, axis=1) & \
        np.all(b[:, 2:] >= raw[:, 2:] - tolerance, axis=1) & \
        np.all(b[:, :2] >= inflated[:, :2] - tolerance, axis=1) & \
        np.all(b[:, 2:] <= inflated[:, 2:] + tolerance, axis=1)


def raw_size_units(observations):
    size = box_parameters(observations.raw)[:, 2:]
    return np.column_stack((size, size))


def _subset(data, indexes):
    names = ["raw", "inflated", "geometry", "features", "classes", "scores"]
    obs = Observations(*(getattr(data.observations, n)[indexes].copy() for n in names))
    return Dataset(obs, data.labels[indexes].copy(), data.regime)


def supported_scenes(n_scenes, seed, regime="id"):
    """IID rejection sampling defines the declared bounded population.

    Acceptance uses hidden labels to define a simulation population, not to
    create a model feature or select a deployment action. No label is clipped.
    Every attempt generates exactly one complete scene. The legacy generator
    can reject an invalid candidate box before returning a Dataset; that one
    documented validation failure rejects only its scene, not an unrelated
    batch. The target population conditions on valid geometry and the declared
    support. Invalid-geometry and support rejection counts are kept separately.
    """
    if int(n_scenes) != n_scenes or n_scenes < 1:
        raise ValueError("Need a positive number of scenes.")
    objects = CONFIG["objects_per_scene"]
    collected, generated, invalid, support_rejected = [], 0, 0, 0
    invalid_attempts = []
    while len(collected) < n_scenes:
        attempt = generated
        scene_seed = int(np.random.SeedSequence([int(seed), attempt]).generate_state(1, dtype=np.uint64)[0])
        generated += 1
        if generated > max(1000, 100 * n_scenes):
            raise RuntimeError("Bounded-population rejection sampler failed.")
        try:
            data = make_data(objects, scene_seed, regime)
        except ValueError as error:
            if str(error) != "Boxes must have positive width and height.":
                raise
            invalid += 1
            invalid_attempts.append(attempt)
            continue
        units = raw_size_units(data.observations)
        span = np.abs(data.observations.inflated - data.observations.raw) / units
        endpoint_error = np.maximum(np.abs(data.observations.raw - data.labels),
                                    np.abs(data.observations.inflated - data.labels)) / units
        ok = (span <= CONFIG["envelope_span_bound_raw_size_units"]).all(axis=1) & \
            (endpoint_error <= CONFIG["endpoint_label_error_bound_raw_size_units"]).all(axis=1)
        if np.all(ok):
            collected.append(data)
        else:
            support_rejected += 1
    names = ["raw", "inflated", "geometry", "features", "classes", "scores"]
    obs = Observations(*(np.concatenate([getattr(d.observations, n) for d in collected]) for n in names))
    output = Dataset(obs, np.concatenate([d.labels for d in collected]), regime)
    return output, {"seed": int(seed), "requested_scenes": int(n_scenes),
                    "generated_scenes_including_unused_accepted": generated,
                    "rejected_scenes": invalid + support_rejected, "unused_accepted_scenes": 0,
                    "invalid_geometry_rejected_scenes": invalid,
                    "support_rejected_scenes": support_rejected,
                    "invalid_geometry_attempt_indexes": invalid_attempts,
                    "batches": generated, "batch_unit": "one complete scene per generator invocation",
                    "scene_seed_derivation": "uint64 SeedSequence([split_seed, zero_based_attempt]).generate_state(1)",
                    "population": "v2 generator conditioned on valid geometry and declared complete-scene support"}


@dataclass
class BoundedCorrector:
    model: MLP
    scaler: Standardizer
    target_kind: str

    def predict(self, observations):
        if not isinstance(observations, Observations):
            raise TypeError("Prediction accepts only observables.")
        t = sigmoid(self.model.predict(self.scaler.transform(observations.features)))
        b = observations.raw + (observations.inflated - observations.raw) * t
        return project_envelope(b, observations.raw, observations.inflated)


def bounded_loss(out, raw, inflated, target, units):
    t = sigmoid(out)
    direction = inflated - raw
    error = (raw + direction * t - target) / units
    loss = float(np.mean(error ** 2))
    gradient = 2 * error * (direction / units) * t * (1 - t) / error.size
    return loss, gradient


def fit_bounded(train, validation, kind, output_dir, tag):
    if kind not in ["raw_gt", "clipped_gt"]:
        raise ValueError("Unknown target ablation.")
    scaler = Standardizer.fit(train.observations.features)
    x = scaler.transform(train.observations.features)
    obs = train.observations
    target = train.labels if kind == "raw_gt" else project_envelope(train.labels, obs.raw, obs.inflated)
    units = raw_size_units(obs)
    model = MLP(x.shape[1], CONFIG["hidden_dims"], 4, CONFIG["initialization_seed"])
    rng = np.random.default_rng(CONFIG["initialization_seed"] + 700)
    history, begin = [], time.perf_counter()
    for step in range(1, CONFIG["training_steps"] + 1):
        index = rng.integers(0, len(x), CONFIG["batch_size"])
        loss = model.train_batch(x[index], lambda out: bounded_loss(
            out, obs.raw[index], obs.inflated[index], target[index], units[index]),
            lr=CONFIG["learning_rate"])
        if step % 100 == 0:
            predictor = BoundedCorrector(model, scaler, kind)
            error = (predictor.predict(validation.observations) - validation.labels) / raw_size_units(validation.observations)
            history.append({"step": step, "training_objective": loss,
                            "validation_raw_gt_normalized_mse": float(np.mean(error ** 2))})
    predictor = BoundedCorrector(model, scaler, kind)
    model.save(output_dir / f"{tag}_{kind}.npz")
    np.savez_compressed(output_dir / f"{tag}_{kind}_scaler.npz", mean=scaler.mean, scale=scaler.scale)
    return predictor, {"target": kind, "initialization_seed": CONFIG["initialization_seed"],
                       "training_seconds": time.perf_counter() - begin, "history": history,
                       "steps": CONFIG["training_steps"], "parameter_count": model.parameter_count,
                       "selection": "fixed final step; identical architecture, initialization and minibatch draws"}


def load_legacy(root, data_seed):
    directory = root / "results/v2/vision"
    stem = f"data{data_seed}_init{CONFIG['initialization_seed']}_abc"
    checkpoint, scaler_path = directory / f"{stem}.npz", directory / f"{stem}_scaler.npz"
    if not checkpoint.is_file() or not scaler_path.is_file():
        raise FileNotFoundError("v3 requires the frozen v2 ABC checkpoint for each data seed.")
    with np.load(scaler_path) as data:
        scaler = Standardizer(data["mean"], data["scale"])
    model = Corrector(MLP.load(checkpoint), scaler, "abc")
    provenance = {"checkpoint": str(checkpoint.relative_to(root)),
                  "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  "training": "reused v2 checkpoint; no v3 retraining cost assigned to it",
                  "initialization_seed": CONFIG["initialization_seed"]}
    return model, provenance


@dataclass
class FrozenBasis:
    legacy: Corrector
    learned: BoundedCorrector
    depth_center: float
    depth_scale: float

    @property
    def n_parameters(self):
        return 16  # four edges, two fixed groups, two fixed experts

    @property
    def blocks(self):
        return [np.arange(4 * edge + 2 * group, 4 * edge + 2 * group + 2)
                for edge in range(4) for group in range(2)]

    def design(self, obs):
        incumbent = project_envelope(self.legacy.predict(obs)[0], obs.raw, obs.inflated)
        geometry = project_envelope(obs.geometry, obs.raw, obs.inflated)
        learned = self.learned.predict(obs)
        candidates = np.stack((geometry, learned), axis=2)
        depth = obs.features[:, 16]
        w = sigmoid((depth - self.depth_center) / self.depth_scale)
        groups = np.column_stack((1 - w, w))
        d = np.zeros((len(incumbent), 4, self.n_parameters))
        for edge in range(4):
            for group in range(2):
                d[:, edge, 4 * edge + 2 * group:4 * edge + 2 * group + 2] = \
                    groups[:, group, None] * (candidates[:, edge] - incumbent[:, edge, None])
        return incumbent, d, candidates


def feasible_parameters(theta, blocks):
    theta = np.maximum(np.asarray(theta, dtype=float), 0).copy()
    for block in blocks:
        total = theta[block].sum()
        if total > 1:
            theta[block] /= total
    return theta


def corrected(incumbent, design, theta, obs):
    # Arithmetic cleanup preserves the declared geometry even at endpoints.
    value = incumbent + np.einsum("nep,p->ne", design, theta)
    return project_envelope(value, obs.raw, obs.inflated)


def scene_moments(incumbent, design, labels, units, objects_per_scene=3):
    if len(labels) % objects_per_scene:
        raise ValueError("Moment rows must contain complete scenes.")
    error, normalized = (incumbent - labels) / units, design / units[:, :, None]
    q_object = np.einsum("nep,neq->npq", normalized, normalized) / 4
    h_object = np.einsum("nep,ne->np", normalized, error) / 4
    p = design.shape[-1]
    q_scene = q_object.reshape(-1, objects_per_scene, p, p).mean(axis=1)
    h_scene = h_object.reshape(-1, objects_per_scene, p).mean(axis=1)
    return q_scene, h_scene


def moment_bounds(q_scene, h_scene, delta, span_bound=.6, error_bound=1.):
    """Simultaneous scalar concentration plus a Loewner diagonal correction.

    Each empirical-Bernstein bound uses known population support, never its
    empirical min/max. Cross-edge blocks are identically zero by construction.
    Selection over every feasible nonnegative theta is covered on one event.
    """
    n, p = h_scene.shape
    if n < 2 or q_scene.shape != (n, p, p) or p != 16 or not 0 < delta < 1:
        raise ValueError("Need complete scene moments of the fixed 16-dimensional basis.")
    if span_bound <= 0 or error_bound <= 0 or np.any(~np.isfinite(q_scene)) or np.any(~np.isfinite(h_scene)):
        raise ValueError("Support bounds and all scene moments must be finite and valid.")
    q = q_scene.mean(axis=0)
    h = h_scene.mean(axis=0)
    entries = [(j, k) for j in range(p) for k in range(j, p) if j // 4 == k // 4]
    local = delta / (p + len(entries))
    eps_q, eps_h = np.zeros((p, p)), np.empty(p)
    qbound = span_bound ** 2 / 4
    hbound = span_bound * error_bound / 4
    if np.any(np.abs(q_scene) > qbound + 1e-14) or np.any(np.abs(h_scene) > hbound + 1e-14):
        raise ValueError("Observed moments violate the declared support.")
    for j in range(p):
        for k in range(p):
            if j // 4 != k // 4 and np.any(q_scene[:, j, k] != 0):
                raise ValueError("Cross-edge Q must vanish for the declared diagonal metric and basis.")
    for j, k in entries:
        values = q_scene[:, j, k]
        width = qbound if j == k else 2 * qbound
        logterm = math.log(4 / local)  # both signs, union probability local
        radius = math.sqrt(2 * values.var(ddof=1) * logterm / n) + 7 * width * logterm / (3 * (n - 1))
        eps_q[j, k] = eps_q[k, j] = radius
    for j in range(p):
        values = h_scene[:, j]
        logterm = math.log(2 / local)
        eps_h[j] = math.sqrt(2 * values.var(ddof=1) * logterm / n) + 7 * (2 * hbound) * logterm / (3 * (n - 1))
    # For every symmetric E with |E_jk| <= eps_jk,
    # diag(sum_k eps_jk) - E is PSD. Entrywise upper Q alone is insufficient.
    upper_q = (q + q.T) / 2 + np.diag(eps_q.sum(axis=1))
    upper_h = h + eps_h
    return upper_q, upper_h, {"n_independent_scenes": n, "delta": delta,
                             "scalar_events": p + len(entries), "delta_per_scalar_event": local,
                             "maximum_q_radius": float(eps_q.max()),
                             "maximum_h_radius": float(eps_h.max()),
                             "minimum_eigenvalue_q_upper": float(np.linalg.eigvalsh(upper_q).min()),
                             "q_entry_radii": eps_q.tolist(), "h_upper_radii": eps_h.tolist()}


def quadratic_value(theta, q, h):
    return float(theta @ q @ theta + 2 * h @ theta)


def solve_qp(q, h, blocks):
    q, h = np.asarray(q), np.asarray(h)
    p = len(h)
    constraints = [{"type": "ineq", "fun": lambda x, block=b: 1 - np.sum(x[block]),
                    "jac": lambda x, block=b: -np.isin(np.arange(p), block).astype(float)} for b in blocks]
    start = time.perf_counter()
    result = minimize(lambda x: quadratic_value(x, q, h), np.zeros(p),
                      jac=lambda x: 2 * (q @ x + h), bounds=[(0., 1.)] * p,
                      constraints=constraints, method="SLSQP",
                      options={"ftol": 1e-12, "maxiter": 250})
    theta = feasible_parameters(result.x, blocks)
    objective = quadratic_value(theta, q, h)
    accepted = bool(np.isfinite(objective) and objective < -1e-12)
    if not accepted:
        theta, objective = np.zeros(p), 0.
    return theta, {"solver_success": bool(result.success), "solver_message": str(result.message),
                   "verified_objective": objective, "nonzero_update": accepted,
                   "iterations": int(result.nit), "seconds": time.perf_counter() - start,
                   "parameter_sum": float(theta.sum()), "maximum_group_sum": float(max(theta[b].sum() for b in blocks)),
                   "verification_scope": "binary64 objective and feasibility; statistical support assumptions required"}


def scalar_geometry_weight(incumbent, geometry, truth, units):
    direction, error = (geometry - incumbent) / units, (incumbent - truth) / units
    q, h = np.mean(direction ** 2, axis=0), np.mean(direction * error, axis=0)
    return np.clip(np.divide(-h, q, out=np.zeros_like(h), where=q > 1e-20), 0, 1)


def clipped_target_counterexample():
    labels, probabilities = np.array([-1., 1.]), np.array([.4, .6])
    correct = float(np.clip(probabilities @ labels, 0, 1))
    clipped = float(probabilities @ np.clip(labels, 0, 1))
    risk = lambda value: float(probabilities @ (value - labels) ** 2)
    return {"feasible_interval": [0., 1.], "labels": labels.tolist(), "probabilities": probabilities.tolist(),
            "raw_gt_optimum": correct, "clipped_gt_optimum": clipped,
            "raw_risk_at_raw_optimum": risk(correct), "raw_risk_at_clipped_optimum": risk(clipped),
            "excess_raw_risk_from_target_clipping": risk(clipped) - risk(correct)}


def _scene_loss(prediction, truth, units):
    return np.mean(((prediction - truth) / units) ** 2, axis=1).reshape(-1, CONFIG["objects_per_scene"]).mean(axis=1)


def _region_recall(boxes, truth):
    area = np.maximum(0, np.minimum(boxes[:, 2:], truth[:, 2:]) - np.maximum(boxes[:, :2], truth[:, :2])).prod(axis=1)
    return area / (truth[:, 2:] - truth[:, :2]).prod(axis=1)


def _write_csv(path, rows):
    if rows:
        with Path(path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_experiment(output_dir, seeds):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Distinct independent data seeds are required.")
    root = Path(__file__).resolve().parents[1]
    rows, raw_scene_rows, training, gates, coverage, gaps, calibrators, sampling, provenance = [], [], [], [], [], [], [], [], []
    begin = time.perf_counter()
    cp_methods = ["legacy_v2_abc", "bounded_abc", "bounded_raw_gt_nn", "empirical_multi", "robust_multi"]
    for seed in seeds:
        split_seeds = {"train": seed * 100000 + 101, "validation": seed * 100000 + 201,
                       "risk": seed * 100000 + 301, "calibration": seed * 100000 + 401}
        split_counts = {"train": CONFIG["training_scenes"], "validation": CONFIG["validation_scenes"],
                        "risk": CONFIG["risk_scenes"], "calibration": CONFIG["calibration_scenes"]}
        splits = {}
        for name in split_seeds:
            splits[name], audit = supported_scenes(split_counts[name], split_seeds[name])
            sampling.append({"data_seed": seed, "split": name, "regime": "id", **audit})
        legacy, source = load_legacy(root, seed); provenance.append({"data_seed": seed, **source})
        raw_nn, raw_trace = fit_bounded(splits["train"], splits["validation"], "raw_gt", output_dir, f"data{seed}")
        clipped_nn, clipped_trace = fit_bounded(splits["train"], splits["validation"], "clipped_gt", output_dir, f"data{seed}")
        training.extend({"data_seed": seed, **trace} for trace in [raw_trace, clipped_trace])
        depth = splits["train"].observations.features[:, 16]
        basis = FrozenBasis(legacy, raw_nn, float(np.median(depth)), max(.05, float(np.std(depth))))
        risk = splits["risk"]; robs = risk.observations; runits = raw_size_units(robs)
        base, design, candidates = basis.design(robs)
        q_scene, h_scene = scene_moments(base, design, risk.labels, runits)
        q, h = q_scene.mean(axis=0), h_scene.mean(axis=0)
        empirical, einfo = solve_qp(q, h, basis.blocks)
        upper_q, upper_h, bound_info = moment_bounds(q_scene, h_scene, CONFIG["family_risk_delta"] / len(seeds))
        robust, rinfo = solve_qp(upper_q, upper_h, basis.blocks)
        single = scalar_geometry_weight(base, candidates[:, :, 0], risk.labels, runits)
        gate = {"data_seed": seed, "fit_regime": "id", "empirical": einfo, "robust": rinfo,
                "simultaneous_moments": bound_info, "empirical_theta": empirical.tolist(), "robust_theta": robust.tolist(),
                "single_geometry_weights": single.tolist(), "depth_center": basis.depth_center, "depth_scale": basis.depth_scale,
                "risk_metric": "mean of scene-average squared corner errors in observable raw width/height units",
                "guarantee_scope": "same bounded population, fixed basis conditional on earlier splits, all declared seeds jointly",
                "numerical_scope": "binary64 implementation; no outward-rounded numerical proof"}
        gates.append(gate)
        np.savez_compressed(output_dir / f"risk_data{seed}.npz", q_scene=q_scene, h_scene=h_scene,
                            q_upper=upper_q, h_upper=upper_h, empirical_theta=empirical, robust_theta=robust)

        def predict(obs):
            incumbent, d, expert = basis.design(obs)
            return {"raw": obs.raw, "inflation": obs.inflated,
                    "legacy_v2_abc": legacy.predict(obs)[0], "bounded_abc": incumbent,
                    "projected_geometry": expert[:, :, 0], "bounded_raw_gt_nn": expert[:, :, 1],
                    "bounded_clipped_gt_nn": clipped_nn.predict(obs),
                    "single_geometry": project_envelope(incumbent + single * (expert[:, :, 0] - incumbent), obs.raw, obs.inflated),
                    "empirical_multi": corrected(incumbent, d, empirical, obs),
                    "robust_multi": corrected(incumbent, d, robust, obs)}, (incumbent, d, expert)

        validation, cal = splits["validation"], splits["calibration"]
        vp, _ = predict(validation.observations); cp, _ = predict(cal.observations)
        settings, calibration_arrays = {}, {}
        for method in cp_methods:
            factors = np.maximum(.02, np.mean(np.abs(vp[method] - validation.labels) / raw_size_units(validation.observations), axis=0))
            scores = containment_scores(cp[method], cal.labels, raw_size_units(cal.observations) * factors)
            scene_scores = scores.reshape(-1, CONFIG["objects_per_scene"]).max(axis=1)
            quantile, rank = conformal_quantile(scene_scores, CONFIG["conformal_alpha"])
            settings[method] = {"scale_factors": factors.tolist(), "quantile": quantile, "rank": rank}
            calibration_arrays[method] = scene_scores
        calibrators.append({"data_seed": seed, "split_seeds": split_seeds, "methods": settings,
                            "unit": "scene max over three matched objects and four edges", "n_scenes": len(scene_scores),
                            "claim": "each prespecified method separately; not simultaneous method selection or missed-object coverage"})
        np.savez_compressed(output_dir / f"calibration_data{seed}.npz", **calibration_arrays)
        for regime_index, regime in enumerate(CONFIG["regimes"]):
            test, audit = supported_scenes(CONFIG["evaluation_scenes_per_regime"], seed * 100000 + 1001 + regime_index, regime)
            sampling.append({"data_seed": seed, "split": "evaluation", "regime": regime, **audit})
            obs, truth, units = test.observations, test.labels, raw_size_units(test.observations)
            inference_start = time.perf_counter(); predictions, (incumbent, d, expert) = predict(obs)
            inference_seconds = time.perf_counter() - inference_start
            scene_losses = {}
            raw_recall = _region_recall(obs.raw, truth)
            saved = {"truth": truth, "raw": obs.raw, "inflated": obs.inflated,
                     "features": obs.features, "geometry": obs.geometry, "units": units}
            for method, prediction in predictions.items():
                loss = _scene_loss(prediction, truth, units); scene_losses[method] = loss
                bounded = method != "legacy_v2_abc"
                violations = int(np.sum(~inside_envelope(prediction, obs.raw, obs.inflated, 1e-12))) if bounded else None
                recall_violations = int(np.sum(_region_recall(prediction, truth) < raw_recall - 1e-12))
                if bounded and (violations or recall_violations):
                    raise AssertionError("Envelope or fixed-matching region-recall contract failed.")
                rows.append({"data_seed": seed, "regime": regime, "method": method,
                             **localization_metrics(prediction, truth), "scene_normalized_mse": float(loss.mean()),
                             "scene_loss_standard_error": float(loss.std(ddof=1) / math.sqrt(len(loss))),
                             "inside_declared_envelope": bounded, "envelope_violations": violations,
                             "region_recall_below_raw_objects": recall_violations,
                             "all_methods_inference_seconds": inference_seconds})
                saved[method + "_prediction"] = prediction; saved[method + "_scene_loss"] = loss
                raw_scene_rows.extend({"data_seed": seed, "regime": regime, "method": method,
                                       "scene": int(i), "normalized_mse": float(value)} for i, value in enumerate(loss))
            qtest, htest = scene_moments(incumbent, d, truth, units)
            oracle_theta, oracle_info = solve_qp(qtest.mean(axis=0), htest.mean(axis=0), basis.blocks)
            family_oracle = corrected(incumbent, d, oracle_theta, obs)
            envelope_oracle = project_envelope(truth, obs.raw, obs.inflated)
            envelope_floor = _scene_loss(envelope_oracle, truth, units).mean()
            family_floor = _scene_loss(family_oracle, truth, units).mean()
            base_loss, emp_loss, rob_loss = (scene_losses[m] for m in ["bounded_abc", "empirical_multi", "robust_multi"])
            gaps.append({"data_seed": seed, "regime": regime,
                         "inflation_contains_truth_object_fraction": float(box_contains(obs.inflated, truth).mean()),
                         "envelope_oracle_normalized_mse": float(envelope_floor),
                         "family_hindsight_qp_normalized_mse": float(family_floor),
                         "family_hindsight_minus_envelope_floor": float(family_floor - envelope_floor),
                         "bounded_abc_minus_envelope_floor": float(base_loss.mean() - envelope_floor),
                         "empirical_minus_hindsight_family": float(emp_loss.mean() - family_floor),
                         "robust_minus_hindsight_family": float(rob_loss.mean() - family_floor),
                         "empirical_gain_not_retained": float(np.mean(np.maximum(0, (base_loss - emp_loss) - np.maximum(base_loss - rob_loss, 0)))),
                         "empirical_harm_removed": float(np.mean(np.maximum(0, (emp_loss - base_loss) - np.maximum(rob_loss - base_loss, 0)))),
                         "oracle_solver_success": oracle_info["solver_success"],
                         "oracle_scope": "test-label hindsight diagnostic, never a deployed policy; solver is numerical"})
            for method, setting in settings.items():
                outer = outer_box(predictions[method], units * setting["scale_factors"], setting["quantile"])
                object_covered = box_contains(outer, truth)
                scene_covered = object_covered.reshape(-1, CONFIG["objects_per_scene"]).all(axis=1)
                coverage.append({"data_seed": seed, "regime": regime, "method": method,
                                 "n_evaluation_scenes": len(scene_covered), "scene_coverage": float(scene_covered.mean()),
                                 "matched_object_coverage": float(object_covered.mean()),
                                 "mean_outer_to_truth_area": float(np.mean((outer[:, 2:] - outer[:, :2]).prod(axis=1) / (truth[:, 2:] - truth[:, :2]).prod(axis=1))),
                                 "exchangeability_claim_applies": regime == "id"})
                saved[method + "_scene_covered"] = scene_covered
            saved["hindsight_theta"] = oracle_theta
            np.savez_compressed(output_dir / f"evaluation_data{seed}_{regime}.npz", **saved)
    aggregate = []
    for regime in CONFIG["regimes"]:
        for method in sorted({r["method"] for r in rows}):
            selected = [r for r in rows if r["regime"] == regime and r["method"] == method]
            aggregate.append({"regime": regime, "method": method, "n_independent_data_seeds": len(selected),
                              "mean_iou": float(np.mean([r["mean_iou"] for r in selected])),
                              "region_recall": float(np.mean([r["region_recall"] for r in selected])),
                              "normalized_mse": float(np.mean([r["scene_normalized_mse"] for r in selected])),
                              "data_seed_sd_normalized_mse": float(np.std([r["scene_normalized_mse"] for r in selected], ddof=1)) if len(selected) > 1 else 0.})
    result = {"config": CONFIG, "scope": "bounded synthetic matched boxes; no image detector training or real-image efficacy claim",
              "data_seeds": seeds, "initialization_seeds": [CONFIG["initialization_seed"]],
              "training": training, "legacy_checkpoint_provenance": provenance, "sampling": sampling,
              "risk_gates": gates, "metrics": rows, "aggregate_metrics": aggregate, "coverage": coverage,
              "gap_diagnostics": gaps, "calibration": calibrators,
              "clipped_target_counterexample": clipped_target_counterexample(),
              "robust_nonzero_updates": sum(g["robust"]["nonzero_update"] for g in gates),
              "envelope_violations": sum(r["envelope_violations"] or 0 for r in rows),
              "bounded_region_recall_violations": sum(r["region_recall_below_raw_objects"] for r in rows if r["inside_declared_envelope"]),
              "total_seconds": time.perf_counter() - begin,
              "limitations": ["Rejection-defined bounded population conditions on valid geometry and declared support; it differs from v2 unbounded data.",
                              "The region-recall floor is relative to B0 under fixed matching, not relative to the incumbent or post-NMS detector.",
                              "Moment protection is for normalized squared corner loss, not IoU or precision.",
                              "Fresh scene-level calibration covers matched objects for each prespecified method separately under exchangeability.",
                              "Old v2 trained checkpoint is reused; new NN training and all v3 moment fitting are timed.",
                              "Only one initialization per data seed; three data seeds are an exploratory pilot.",
                              "QP feasibility/objective are checked in binary64; no outward-rounded floating-point certificate is claimed."]}
    _write_csv(output_dir / "metrics.csv", rows); _write_csv(output_dir / "scene_losses.csv", raw_scene_rows)
    _write_csv(output_dir / "coverage.csv", coverage); _write_csv(output_dir / "gap_diagnostics.csv", gaps)
    (output_dir / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return result
