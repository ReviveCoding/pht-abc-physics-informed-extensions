"""Synthetic camera-informed ABC correction and exact hard-NMS pilot.

This is a feature correction MLP, not an image detector or a reproduction of
the original ABC manuscript. The scene generator is an explicit calibrated
pinhole camera. Hidden full boxes are used only as training/evaluation labels.
Noisy range/position measurements and nominal class sizes are observable inputs.
"""
from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .nn import MLP, Standardizer


CONFIG = {
    "data_seed": 20261124,
    "n_train": 800,
    "n_validation": 256,
    "n_test_per_regime": 1024,
    "n_candidates_per_object": 5,
    "hidden_dims": [32, 32],
    "training_steps": 800,
    "batch_size": 128,
    "learning_rate": 0.003,
    "physics_weight": 0.5,
    "inflation_std_multiplier": 1.3,
    "focal_length_pixels": 500.0,
    "principal_point": [320.0, 240.0],
    "gate_scenes_per_model": 2048,
    "gate_objects_per_scene": 3,
    "gate_delta": 0.05,
    "gate_iteration": 1,
    "gate_margin": 0.005,
    "nms_threshold": 0.3,
    "nms_queries": 300,
    "nms_boxes": 96,
    "claim_scope": "controlled_synthetic_feature_correction_and_frozen_model_risk",
}


def box_parameters(boxes):
    boxes = np.asarray(boxes, dtype=float)
    if not np.all(np.isfinite(boxes)):
        raise ValueError("Boxes must have finite coordinates.")
    size = boxes[..., 2:] - boxes[..., :2]
    if np.any(size <= 0):
        raise ValueError("Boxes must have positive width and height.")
    return np.concatenate(((boxes[..., 2:] + boxes[..., :2]) / 2, size), axis=-1)


def boxes_from_parameters(p):
    p = np.asarray(p, dtype=float)
    return np.concatenate((p[..., :2] - p[..., 2:] / 2,
                           p[..., :2] + p[..., 2:] / 2), axis=-1)


def pairwise_iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    inter_size = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:])
                            - np.maximum(a[:, None, :2], b[None, :, :2]))
    inter = inter_size.prod(axis=2)
    aa = (a[:, 2:] - a[:, :2]).prod(axis=1)
    ab = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-30)


def aligned_iou(a, b):
    inter_size = np.maximum(0, np.minimum(a[:, 2:], b[:, 2:])
                            - np.maximum(a[:, :2], b[:, :2]))
    inter = inter_size.prod(axis=1)
    aa = (a[:, 2:] - a[:, :2]).prod(axis=1)
    ab = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(aa + ab - inter, 1e-30)


@dataclass
class Observations:
    raw: np.ndarray
    inflated: np.ndarray
    geometry: np.ndarray
    features: np.ndarray
    classes: np.ndarray
    scores: np.ndarray


@dataclass
class Dataset:
    observations: Observations
    labels: np.ndarray
    regime: str


def generate_data(n, seed, regime="id"):
    """Generate observable measurements separately from hidden labels.

    Nominal class size is observable; true dimensions vary around that nominal.
    The range/position sensor is noisy, so the geometry baseline is not GT.
    """
    rng = np.random.default_rng(seed)
    cls = rng.integers(0, 2, n)
    nominal_w = np.asarray([1.75, 2.05])[cls]
    nominal_h = np.asarray([1.60, 1.80])[cls]
    true_w = nominal_w * np.exp(rng.normal(0, 0.06, n))
    true_h = nominal_h * np.exp(rng.normal(0, 0.06, n))
    z = rng.uniform(10, 35, n) if regime == "id" else rng.uniform(6, 50, n)
    x = rng.uniform(-0.35, 0.35, n) * z
    y = rng.uniform(-0.20, 0.20, n) * z
    f = CONFIG["focal_length_pixels"]
    center = np.column_stack((320 + f * x / z, 240 + f * y / z))
    size = np.column_stack((f * true_w / z, f * true_h / z))
    truth = boxes_from_parameters(np.column_stack((center, size)))

    k = CONFIG["n_candidates_per_object"]
    if regime == "id":
        common = rng.beta(2.0, 12.0, (n, 4))
    else:
        common = rng.beta(3.0, 7.0, (n, 4))
    trunc = np.clip(common[:, None, :] + rng.normal(0, 0.055, (n, k, 4)), 0, .40)
    sizes = np.column_stack((size, size))[:, None, :]
    signs = np.asarray([1, 1, -1, -1])
    cand = truth[:, None, :] + signs * sizes * trunc
    cand += rng.normal(0, .65, cand.shape)
    # Check valid generated coordinates before constructing observable features.
    box_parameters(cand)
    weights = rng.uniform(.4, 1.0, (n, k))
    weights[:, 0] = 1.05  # Fixed highest-score detection, without hidden-GT ranking.
    raw = cand[:, 0, :].copy()
    weights /= weights.sum(axis=1, keepdims=True)
    mean = (weights[..., None] * cand).sum(axis=1)
    std = np.sqrt((weights[..., None] * (cand - mean[:, None, :]) ** 2).sum(axis=1))
    kappa = CONFIG["inflation_std_multiplier"]
    inflated = np.column_stack((np.minimum(raw[:, :2], mean[:, :2] - kappa * std[:, :2]),
                                np.maximum(raw[:, 2:], mean[:, 2:] + kappa * std[:, 2:])))

    depth_sigma = .025 if regime == "id" else .04
    z_obs = z * np.exp(rng.normal(0, depth_sigma, n))
    x_obs = x + rng.normal(0, .004, n) * z
    y_obs = y + rng.normal(0, .004, n) * z
    geometry = boxes_from_parameters(np.column_stack((
        320 + f * x_obs / z_obs, 240 + f * y_obs / z_obs,
        f * nominal_w / z_obs, f * nominal_h / z_obs)))
    rp = box_parameters(raw)
    ip = box_parameters(inflated)
    gp = box_parameters(geometry)
    inflation_features = np.column_stack(((ip[:, :2] - rp[:, :2]) / rp[:, 2:],
                                          np.log(ip[:, 2:] / rp[:, 2:])))
    geometry_features = np.column_stack(((gp[:, :2] - rp[:, :2]) / rp[:, 2:],
                                         np.log(gp[:, 2:] / rp[:, 2:])))
    features = np.column_stack((rp[:, 0] / 640, rp[:, 1] / 480,
                                np.log(rp[:, 2:] / 50), inflation_features,
                                std / np.column_stack((rp[:, 2:], rp[:, 2:])),
                                geometry_features, z_obs / 30, nominal_w, nominal_h))
    obs = Observations(raw, inflated, geometry, features, cls,
                       np.clip(.9 + rng.normal(0, .03, n), .7, .99))
    return Dataset(obs, truth, regime)


def encode_residual(target, base, raw):
    p, b, r = box_parameters(target), box_parameters(base), box_parameters(raw)
    return np.column_stack(((p[:, :2] - b[:, :2]) / r[:, 2:],
                            np.log(p[:, 2:] / b[:, 2:])))


def project_to_fixed_envelope(boxes, raw):
    """An initial-box trust envelope, not a claim that it contains true boxes."""
    r = box_parameters(raw)
    lower = raw[:, :2] - 2 * r[:, 2:]
    upper = raw[:, 2:] + 2 * r[:, 2:]
    result = np.asarray(boxes, float).copy()
    result[:, :2] = np.maximum(lower, np.minimum(result[:, :2], upper - .1))
    result[:, 2:] = np.minimum(upper, np.maximum(result[:, 2:], lower + .1))
    # Repair tiny/inverted outputs inside the same envelope.
    result[:, 2:] = np.maximum(result[:, 2:], result[:, :2] + .05)
    clipped = np.any(np.abs(result - boxes) > 1e-10, axis=1)
    return result, clipped


def decode_residual(pred, base, raw):
    b, r = box_parameters(base), box_parameters(raw)
    p = np.column_stack((b[:, :2] + pred[:, :2] * r[:, 2:],
                          b[:, 2:] * np.exp(np.clip(pred[:, 2:], -1.5, 1.5))))
    return project_to_fixed_envelope(boxes_from_parameters(p), raw)


class Corrector:
    def __init__(self, model, scaler, mode):
        self.model, self.scaler, self.mode = model, scaler, mode

    def predict(self, observations):
        # Deliberately accepts Observations, whose type has no hidden labels.
        x = self.scaler.transform(observations.features)
        if self.mode == "abc_vision_only":
            x = x.copy()
            x[:, 12:17] = 0
        base = observations.raw if self.mode == "direct_residual" else observations.inflated
        return decode_residual(self.model.predict(x), base, observations.raw)


def fit_corrector(train, validation, mode, seed, output_dir):
    scaler = Standardizer.fit(train.observations.features)
    xt = scaler.transform(train.observations.features)
    xv = scaler.transform(validation.observations.features)
    if mode == "abc_vision_only":
        xt[:, 12:17] = 0
        xv[:, 12:17] = 0
    base_t = train.observations.raw if mode == "direct_residual" else train.observations.inflated
    base_v = validation.observations.raw if mode == "direct_residual" else validation.observations.inflated
    target = encode_residual(train.labels, base_t, train.observations.raw)
    target_v = encode_residual(validation.labels, base_v, validation.observations.raw)
    physical = encode_residual(train.observations.geometry, base_t, train.observations.raw)
    weight = CONFIG["physics_weight"] if mode == "physics_abc" else 0.0
    model = MLP(xt.shape[1], CONFIG["hidden_dims"], 4, seed)
    rng = np.random.default_rng(seed + 700)
    best_loss, best_state, best_step = float("inf"), model.get_state(), 0
    history = []
    start = time.perf_counter()
    for step in range(1, CONFIG["training_steps"] + 1):
        idx = rng.integers(0, len(xt), CONFIG["batch_size"])

        def objective(out):
            data_diff = out - target[idx]
            phys_diff = out - physical[idx]
            loss = np.mean(data_diff ** 2) + weight * np.mean(phys_diff ** 2)
            grad = 2 * (data_diff + weight * phys_diff) / out.size
            return float(loss), grad

        loss = model.train_batch(xt[idx], objective, lr=CONFIG["learning_rate"])
        if step % 50 == 0:
            val_loss = float(np.mean((model.predict(xv) - target_v) ** 2))
            history.append({"step": step, "training_objective": loss, "validation_data_mse": val_loss})
            if val_loss < best_loss:
                best_loss, best_state, best_step = val_loss, model.get_state(), step
    model.set_state(best_state)
    elapsed = time.perf_counter() - start
    prefix = output_dir / f"vision_{mode}_seed{seed}"
    model.save(prefix.with_suffix(".npz"))
    np.savez_compressed(output_dir / f"vision_scaler_{mode}_seed{seed}.npz",
                        mean=scaler.mean, scale=scaler.scale)
    return Corrector(model, scaler, mode), {
        "mode": mode, "seed": int(seed), "training_seconds": elapsed,
        "selected_step": best_step, "validation_data_mse": best_loss,
        "parameter_count": model.parameter_count, "physics_weight": weight,
        "history": history,
    }


def localization_metrics(pred, truth, clipped=None):
    iou = aligned_iou(pred, truth)
    p, t = box_parameters(pred), box_parameters(truth)
    inter = np.maximum(0, np.minimum(pred[:, 2:], truth[:, 2:])
                       - np.maximum(pred[:, :2], truth[:, :2])).prod(axis=1)
    region_recall = inter / t[:, 2:].prod(axis=1)
    region_precision = inter / p[:, 2:].prod(axis=1)
    f1 = 2 * region_recall * region_precision / np.maximum(region_recall + region_precision, 1e-30)
    return {
        "n_objects": int(len(pred)), "mean_iou": float(iou.mean()),
        "median_iou": float(np.median(iou)), "recall_at_iou_0_5": float((iou >= .5).mean()),
        "region_recall": float(region_recall.mean()), "region_precision": float(region_precision.mean()),
        "region_f1": float(f1.mean()), "corner_rmse_pixels": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "center_rmse_pixels": float(np.sqrt(np.mean((p[:, :2] - t[:, :2]) ** 2))),
        "envelope_projection_fraction": float(np.mean(clipped)) if clipped is not None else 0.0,
    }


def score_order(scores):
    return np.lexsort((np.arange(len(scores)), -np.asarray(scores)))


def hard_nms(boxes, scores, classes=None, threshold=.3, return_count=False):
    boxes = np.asarray(boxes, float)
    box_parameters(boxes)
    classes = np.zeros(len(boxes), int) if classes is None else np.asarray(classes)
    pending = score_order(scores)
    keep, comparisons = [], 0
    while len(pending):
        i = int(pending[0])
        keep.append(i)
        rest = pending[1:]
        compatible = classes[rest] == classes[i]
        suppressed = np.zeros(len(rest), bool)
        if np.any(compatible):
            values = pairwise_iou(boxes[i:i + 1], boxes[rest[compatible]])[0]
            comparisons += len(values)
            suppressed[np.flatnonzero(compatible)] = values > threshold
        pending = rest[~suppressed]
    result = np.asarray(keep, dtype=int)
    return (result, int(comparisons)) if return_count else result


def interval_iou_upper(base, endpoint):
    """Safe IoU upper bound over independent affine box strengths in [0,1].

    Intersection is bounded by coordinate extrema. Actual union is at least
    each actual area. Area bounds use the complete coordinate interval hull,
    a superset of the affine family, so accepted numerical interpolation error
    within that hull cannot invalidate the graph. Arithmetic bounds are rounded
    outwards with nextafter. Degenerate area lower bounds produce upper bound 1.
    These inequalities prove the enclosure; sampled tests are only regressions.
    """
    base, endpoint = np.asarray(base, float), np.asarray(endpoint, float)
    box_parameters(base)
    box_parameters(endpoint)
    lo, hi = np.minimum(base, endpoint), np.maximum(base, endpoint)
    min_size = np.maximum(0, np.nextafter(lo[:, 2:] - hi[:, :2], -np.inf))
    min_area = np.maximum(0, np.nextafter(min_size.prod(axis=1), -np.inf))
    max_inter_size = np.maximum(0, np.nextafter(
        np.minimum(hi[:, None, 2:], hi[None, :, 2:])
        - np.maximum(lo[:, None, :2], lo[None, :, :2]), np.inf))
    max_inter = np.nextafter(max_inter_size.prod(axis=2), np.inf)
    lower_union = np.maximum(min_area[:, None], min_area[None, :])
    ratio = np.divide(max_inter, lower_union, out=np.ones_like(max_inter), where=lower_union > 0)
    return np.minimum(1.0, np.nextafter(ratio, np.inf))


class PotentialNMSGraph:
    def __init__(self, base, endpoint, scores, classes=None, threshold=.3):
        self.base, self.endpoint = np.asarray(base, float), np.asarray(endpoint, float)
        self.scores, self.threshold = np.asarray(scores, float), float(threshold)
        self.classes = np.zeros(len(base), int) if classes is None else np.asarray(classes)
        self.order = score_order(self.scores)
        self.rank = np.empty(len(base), int)
        self.rank[self.order] = np.arange(len(base))
        self.upper = interval_iou_upper(self.base, self.endpoint)
        earlier = self.rank[:, None] < self.rank[None, :]
        self.edges = earlier & (self.upper > threshold) & (self.classes[:, None] == self.classes[None, :])
        self.outgoing = [np.flatnonzero(row) for row in self.edges]
        self.incoming = [np.flatnonzero(row) for row in self.edges.T]
        base_keep = hard_nms(base, scores, self.classes, threshold)
        self.base_keep = np.zeros(len(base), bool)
        self.base_keep[base_keep] = True

    def descendants(self, changed):
        affected = set(map(int, changed))
        pending = list(affected)
        while pending:
            i = pending.pop()
            for j in self.outgoing[i]:
                if int(j) not in affected:
                    affected.add(int(j))
                    pending.append(int(j))
        return np.asarray(sorted(affected, key=lambda i: self.rank[i]), int)

    def recompute(self, boxes, changed, return_count=False):
        boxes = np.asarray(boxes, float)
        box_parameters(boxes)
        changed = np.asarray(changed, int)
        unchanged = np.ones(len(boxes), bool)
        unchanged[changed] = False
        if not np.array_equal(boxes[unchanged], self.base[unchanged]):
            raise ValueError("All changes must be declared; cache is relative to the original base.")
        if np.any(boxes < np.minimum(self.base, self.endpoint)) or np.any(boxes > np.maximum(self.base, self.endpoint)):
            raise ValueError("Candidate is outside the verified coordinate interval hull.")
        delta = self.endpoint - self.base
        # The coordinate bounds are necessary, and exact affine membership is checked.
        for i in changed:
            varying = np.abs(delta[i]) > 1e-12
            if np.any(varying):
                strengths = (boxes[i, varying] - self.base[i, varying]) / delta[i, varying]
                if np.ptp(strengths) > 1e-9 or strengths.min() < -1e-9 or strengths.max() > 1 + 1e-9:
                    raise ValueError("Candidate is outside the verified affine family.")
            if not np.allclose(boxes[i, ~varying], self.base[i, ~varying], atol=1e-12, rtol=0):
                raise ValueError("Candidate changes a fixed coordinate.")
        affected = self.descendants(changed)
        kept = self.base_keep.copy()
        comparisons = 0
        for i in affected:
            ancestors = self.incoming[i]
            active = ancestors[kept[ancestors]]
            comparisons += len(active)
            kept[i] = not len(active) or not np.any(pairwise_iou(boxes[i:i + 1], boxes[active])[0] > self.threshold)
        result = self.order[kept[self.order]]
        return (result, comparisons, len(affected)) if return_count else result

    def components(self):
        undirected = self.edges | self.edges.T
        unseen = set(range(len(self.base)))
        components = []
        while unseen:
            first = min(unseen)
            unseen.remove(first)
            comp, pending = [first], [first]
            while pending:
                current = pending.pop()
                for j in np.flatnonzero(undirected[current]):
                    if int(j) in unseen:
                        unseen.remove(int(j))
                        pending.append(int(j))
                        comp.append(int(j))
            components.append(np.asarray(comp, int))
        return components

    def component_nms(self, boxes):
        boxes = np.asarray(boxes, float)
        box_parameters(boxes)
        if np.any(boxes < np.minimum(self.base, self.endpoint)) or np.any(boxes > np.maximum(self.base, self.endpoint)):
            raise ValueError("Candidate is outside the verified coordinate interval hull.")
        kept = []
        for ids in self.components():
            # Local tie indices must preserve the original global tie order.
            ids = ids[np.argsort(self.rank[ids])]
            local = hard_nms(boxes[ids], self.scores[ids], self.classes[ids], self.threshold)
            kept.extend(ids[local].tolist())
        mask = np.zeros(len(boxes), bool)
        mask[kept] = True
        return self.order[mask[self.order]]


def nms_benchmark():
    rng = np.random.default_rng(CONFIG["data_seed"] + 91)
    n = CONFIG["nms_boxes"]
    groups = np.repeat(np.arange(n // 4), 4)
    centers = np.column_stack((70 + (groups % 6) * 95, 60 + (groups // 6) * 90))
    centers = centers + rng.normal(0, 8, (n, 2))
    sizes = rng.uniform(30, 48, (n, 2))
    base = boxes_from_parameters(np.column_stack((centers, sizes)))
    endpoint = base + rng.uniform(-7, 7, (n, 4))
    scores = rng.uniform(.1, .99, n)
    classes = groups % 2
    start = time.perf_counter()
    graph = PotentialNMSGraph(base, endpoint, scores, classes, CONFIG["nms_threshold"])
    construction = time.perf_counter() - start
    candidates = []
    for _ in range(CONFIG["nms_queries"]):
        changed = rng.choice(n, size=3, replace=False)
        boxes = base.copy()
        boxes[changed] += rng.uniform(0, 1, (3, 1)) * (endpoint[changed] - base[changed])
        candidates.append((boxes, changed))
    full_results, full_comparisons = [], 0
    start = time.perf_counter()
    for boxes, _ in candidates:
        kept, count = hard_nms(boxes, scores, classes, CONFIG["nms_threshold"], True)
        full_results.append(kept)
        full_comparisons += count
    full_seconds = time.perf_counter() - start
    incremental_comparisons, affected_sizes, mismatches = 0, [], 0
    start = time.perf_counter()
    for (boxes, changed), expected in zip(candidates, full_results):
        kept, count, affected = graph.recompute(boxes, changed, True)
        mismatches += not np.array_equal(kept, expected)
        incremental_comparisons += count
        affected_sizes.append(affected)
    incremental_seconds = time.perf_counter() - start
    component_mismatches = sum(not np.array_equal(graph.component_nms(boxes), expected)
                               for (boxes, _), expected in zip(candidates[:20], full_results[:20]))
    cascade_base = np.array([[0, 0, 1, 1], [.4, 0, 1.4, 1], [.8, 0, 1.8, 1]])
    cascade_endpoint = cascade_base.copy()
    cascade_endpoint[0, 0] = -1
    cascade_graph = PotentialNMSGraph(cascade_base, cascade_endpoint, [3, 2, 1])
    cascade = {
        "before_zero_based": hard_nms(cascade_base, [3, 2, 1]).tolist(),
        "after_zero_based": cascade_graph.recompute(cascade_endpoint, [0]).tolist(),
        "affected_zero_based": cascade_graph.descendants([0]).tolist(),
    }
    assert mismatches == 0 and component_mismatches == 0
    assert cascade["before_zero_based"] == [0, 2] and cascade["after_zero_based"] == [0, 1]
    return {
        "boxes": n, "queries": len(candidates), "changed_per_query": 3,
        "potential_edges": int(graph.edges.sum()), "components": len(graph.components()),
        "graph_and_initial_nms_seconds": construction,
        "full_nms_seconds": full_seconds, "incremental_query_seconds": incremental_seconds,
        "incremental_total_seconds": construction + incremental_seconds,
        "speedup_including_preprocessing": full_seconds / (construction + incremental_seconds),
        "full_iou_pair_evaluations": full_comparisons,
        "incremental_iou_pair_evaluations": incremental_comparisons,
        "mean_affected_boxes": float(np.mean(affected_sizes)),
        "survivor_mismatches": int(mismatches), "component_mismatches_20_queries": int(component_mismatches),
        "cascade": cascade,
        "scope": "sparse synthetic geometry; NumPy greedy baseline; not optimized C++ NMS; timings include family membership checks",
    }


def scene_loss(predicted, truth, scores, classes):
    """Actual hard NMS, same-class Hungarian IoU assignment, thresholded FP/FN."""
    keep = hard_nms(predicted, scores, classes, CONFIG["nms_threshold"])
    p = predicted[keep]
    overlaps = pairwise_iou(p, truth)
    overlaps = np.where(classes[keep, None] == classes[None, :], overlaps, 0)
    row, col = linear_sum_assignment(-overlaps)
    tp = int(np.sum(overlaps[row, col] >= .5))
    fp, fn = len(p) - tp, len(truth) - tp
    return (fp + fn) / max(len(p) + len(truth), 1)


def hoeffding_upper(differences, total_comparisons, models, delta_t):
    d = np.asarray(differences, float)
    if d.ndim != 1 or not len(d) or np.any(d < -1) or np.any(d > 1):
        raise ValueError("Paired losses must be a nonempty vector in [-1,1].")
    return float(d.mean() + math.sqrt(2 * math.log(total_comparisons * models / delta_t) / len(d)))


def offline_gate(correctors, output_dir, chosen_seed):
    names = ["direct_residual", "abc_residual", "physics_abc"]
    incumbents = ["unchanged", "inflation_only"]
    comparisons = len(names) * len(incumbents)
    n = CONFIG["gate_scenes_per_model"]
    objects = CONFIG["gate_objects_per_scene"]
    delta_t = CONFIG["gate_delta"] / (CONFIG["gate_iteration"] * (CONFIG["gate_iteration"] + 1))
    rows, evaluation_seconds = [], 0.0
    for m, regime in enumerate(["id", "shifted"]):
        data = generate_data(n * objects, CONFIG["data_seed"] + 1000 + m, regime)
        obs = data.observations
        predictions = {"unchanged": obs.raw, "inflation_only": obs.inflated}
        for name in names:
            predictions[name] = correctors[name].predict(obs)[0]
        losses = {name: np.empty(n) for name in predictions}
        start = time.perf_counter()
        for j in range(n):
            sl = slice(j * objects, (j + 1) * objects)
            for name, boxes in predictions.items():
                losses[name][j] = scene_loss(boxes[sl], data.labels[sl], obs.scores[sl], obs.classes[sl])
        evaluation_seconds += time.perf_counter() - start
        np.savez_compressed(output_dir / f"vision_gate_losses_{regime}.npz", **losses)
        for incumbent in incumbents:
            for name in names:
                d = losses[name] - losses[incumbent]
                rows.append({
                    "candidate": name, "incumbent": incumbent, "model": regime,
                    "n_scenes": n, "candidate_loss": float(losses[name].mean()),
                    "incumbent_loss": float(losses[incumbent].mean()),
                    "mean_difference": float(d.mean()), "difference_sample_std": float(d.std(ddof=1)),
                    "upper_difference": hoeffding_upper(d, comparisons, 2, delta_t),
                })
    acceptances = []
    for incumbent in incumbents:
        for name in names:
            relevant = [r for r in rows if r["candidate"] == name and r["incumbent"] == incumbent]
            upper = max(r["upper_difference"] for r in relevant)
            acceptances.append({"candidate": name, "incumbent": incumbent,
                                "worst_model_upper": upper,
                                "accepted": bool(upper < -CONFIG["gate_margin"])})
    sample_burden = math.floor(2 * math.log(20 * 3 / .025) / .01 ** 2) + 1
    return {
        "model_seed": int(chosen_seed), "candidate_policies_frozen_before_sampling": True,
        "fresh_data_seeds": [CONFIG["data_seed"] + 1000, CONFIG["data_seed"] + 1001],
        "models": 2, "comparisons_per_model": comparisons, "n_scenes_per_model": n,
        "fresh_scene_draws": 2 * n,
        "fresh_object_draws": 2 * n * objects,
        "neural_prediction_batch_calls": 2 * len(names),
        "neural_prediction_object_rows": 2 * len(names) * n * objects,
        "policy_scene_loss_evaluations": 2 * (len(names) + len(incumbents)) * n,
        "paired_scene_difference_evaluations": 2 * comparisons * n,
        "delta_t": delta_t, "margin": CONFIG["gate_margin"],
        "scene_loss": "same-class hard-NMS + Hungarian IoU assignment + IoU>=0.5 FP/FN ratio",
        "evaluation_seconds": evaluation_seconds, "rows": rows, "acceptances": acceptances,
        "small_effect_hoeffding_example_n_per_model": sample_burden,
        "small_effect_example_candidate_scene_differences": int(20 * 3 * sample_burden),
        "small_effect_example_neural_forward_count": "depends on feature/NN reuse; not equal to paired loss evaluations",
        "small_effect_example_is_power_calculation": False,
        "scope": "risk under two frozen synthetic observation models; no real-world/AP/HOTA guarantee",
    }


def run_experiment(output_dir: Path, seeds: list[int]):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    data_seed = CONFIG["data_seed"]
    train = generate_data(CONFIG["n_train"], data_seed, "id")
    validation = generate_data(CONFIG["n_validation"], data_seed + 1, "id")
    datasets = {"id": generate_data(CONFIG["n_test_per_regime"], data_seed + 2, "id"),
                "shifted": generate_data(CONFIG["n_test_per_regime"], data_seed + 3, "shifted")}
    modes = ["abc_vision_only", "direct_residual", "abc_residual", "physics_abc"]
    rows, training_rows, representative = [], [], None
    raw_results = {}
    for seed in seeds:
        fitted = {}
        for mode in modes:
            fitted[mode], history = fit_corrector(train, validation, mode, int(seed), output_dir)
            training_rows.append(history)
        if representative is None:
            representative = fitted
        for regime, data in datasets.items():
            obs = data.observations
            predictions = {"unchanged": (obs.raw, None), "inflation_only": (obs.inflated, None),
                           "geometry": project_to_fixed_envelope(obs.geometry, obs.raw)}
            for mode in modes:
                predictions[mode] = fitted[mode].predict(obs)
            raw = {"truth": data.labels, "raw": obs.raw, "inflated": obs.inflated,
                   "geometry_observation": obs.geometry, "features": obs.features,
                   "classes": obs.classes}
            for mode, (pred, clipped) in predictions.items():
                row = {"seed": int(seed), "regime": regime, "method": mode,
                       **localization_metrics(pred, data.labels, clipped)}
                rows.append(row)
                raw[mode + "_prediction"] = pred
                raw[mode + "_iou"] = aligned_iou(pred, data.labels)
            raw_results[(int(seed), regime)] = raw
            np.savez_compressed(output_dir / f"vision_predictions_seed{seed}_{regime}.npz", **raw)
    summary = []
    for regime in datasets:
        for mode in ["unchanged", "inflation_only", "geometry", *modes]:
            relevant = [r for r in rows if r["regime"] == regime and r["method"] == mode]
            values = np.asarray([r["mean_iou"] for r in relevant])
            summary.append({"regime": regime, "method": mode, "n_training_seeds": len(seeds),
                            "mean_iou": float(values.mean()),
                            "seed_sd_mean_iou": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                            "recall_at_iou_0_5": float(np.mean([r["recall_at_iou_0_5"] for r in relevant])),
                            "region_recall": float(np.mean([r["region_recall"] for r in relevant])),
                            "region_precision": float(np.mean([r["region_precision"] for r in relevant]))})
    differences = []
    for regime in datasets:
        per_seed = []
        for seed in seeds:
            raw = raw_results[(int(seed), regime)]
            per_seed.append(float(np.mean(raw["physics_abc_iou"] - raw["abc_residual_iou"])))
        differences.append({"regime": regime, "contrast": "physics_abc_minus_abc_residual",
                            "per_seed_mean_iou_difference": per_seed,
                            "mean_difference": float(np.mean(per_seed)),
                            "seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                            "interpretation": "paired same-test-set difference; seed SD is not a confidence interval"})
    nms = nms_benchmark()
    gate = offline_gate(representative, output_dir, seeds[0])
    result = {
        "module": "vision", "status": "completed", "config": CONFIG, "seeds": list(map(int, seeds)),
        "data_counts": {"train_objects": len(train.labels), "validation_objects": len(validation.labels),
                        "test_objects_per_regime": CONFIG["n_test_per_regime"],
                        "gate_scenes_per_model": CONFIG["gate_scenes_per_model"]},
        "summary": summary, "paired_comparisons": differences, "per_seed_metrics": rows,
        "training": training_rows, "nms": nms, "offline_gate": gate,
        "loss_discontinuity_regression": {
            "nms_survivor_count": 1, "outward_strengths": [.9, 1.1],
            "ious": [1 / 1.9, 1 / 2.1], "tp_counts_at_0_5": [1, 0],
            "conclusion": "NMS caching is valid; no Lipschitz B&B claim is made for thresholded matching loss"},
        "total_seconds": time.perf_counter() - start,
        "limitations": [
            "Synthetic feature-level correction; not RGB detector training or a reproduction of original ABC.",
            "Physics is a calibrated frontoparallel pinhole camera and noisy position/range fusion, not a PDE PINN.",
            "Test shift combines altered truncation, depth range and sensor noise; effects are not separately identified.",
            "Validation chooses checkpoints only; test data and gate data do not affect fitting or candidate selection.",
            "Physics, direct residual and ABC residual use identical observable features and network size; vision-only masks geometry features.",
            "The fixed trust envelope is not a coverage guarantee for true boxes.",
            "NMS benchmark is a sparse synthetic geometry stress case; graph gains may disappear in dense scenes.",
            "Offline risk guarantees are conditional on the declared synthetic distributions and bounded scene loss.",
            "Sampled interval-bound regressions supplement, but do not replace, the algebraic enclosure proof.",
        ],
        "references": [
            "https://www.researchwithrutgers.org/en/publications/probability-based-bounding-box-with-confident-object-localization/",
            "https://arxiv.org/abs/2409.20520",
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/20189b1aaa8edbb6d8bd6c1067ab5f3f-Abstract-Conference.html",
            "https://arxiv.org/abs/2603.03043",
            "https://arxiv.org/abs/2110.01052",
        ],
    }
    with (output_dir / "vision_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "vision_results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    args = parser.parse_args()
    result = run_experiment(args.output_dir, args.seeds)
    print(json.dumps({"status": result["status"], "summary": result["summary"],
                      "nms": result["nms"], "gate": result["offline_gate"]["acceptances"],
                      "seconds": result["total_seconds"]}, indent=2))
