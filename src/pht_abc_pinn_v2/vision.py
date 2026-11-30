"""Controlled ABC follow-up with independent data replications.

Legacy files are imported, never modified. This remains a box-feature MLP
experiment, not an RGB detector or an original-paper reproduction.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t

from pht_abc_pinn.nn import MLP, Standardizer
from pht_abc_pinn.vision import (
    Dataset, Observations, PotentialNMSGraph, aligned_iou, box_parameters,
    boxes_from_parameters, decode_residual, encode_residual, generate_data,
    hard_nms, localization_metrics, pairwise_iou, project_to_fixed_envelope,
    scene_loss,
)


CONFIG = {
    "initialization_seeds": [11, 29],
    "n_train": 800,
    "n_validation": 256,
    "n_fusion_fit": 600,
    "n_calibration": 599,
    "n_test_per_regime": 800,
    "hidden_dims": [32, 32],
    "training_steps": 800,
    "batch_size": 128,
    "learning_rate": .003,
    "physics_weight": .5,
    "regimes": ["id", "detection_range_shift", "geometry_bias", "joint_shift"],
    "conformal_alpha": .1,
    "gate_scenes_per_regime_and_data_seed": 1024,
    "gate_objects_per_scene": 3,
    "gate_family_delta": .05,
    "gate_id_noninferiority_margin": .01,
    "gate_shift_superiority_margin": .005,
    "nms_boxes": 64,
    "nms_independent_scenes_per_density_and_data_seed": 2,
    "nms_query_counts": [1, 8, 64, 256],
    "nms_changed_boxes_per_query": 3,
    "nms_threshold": .3,
    "scope": "synthetic_matched_full_boxes_with_known_class_and_grouping",
}

MODES = ["direct", "physics_direct", "abc", "physics_abc", "geometry_residual"]
METHODS = ["raw", "inflation", "geometry", *MODES,
           "fixed_fusion", "global_fusion", "conditional_fusion"]
CALIBRATED = ["inflation", "abc", "physics_abc", "conditional_fusion"]
GATE_COMPARISONS = [("physics_abc", "abc"), ("abc", "direct"),
                    ("conditional_fusion", "geometry"),
                    ("conditional_fusion", "geometry_residual")]


def _copy_observations(obs):
    return Observations(*(np.asarray(getattr(obs, name)).copy() for name in
                          ["raw", "inflated", "geometry", "features", "classes", "scores"]))


def make_data(n, seed, regime="id"):
    """The two shifts alter declared sensors; labels never enter features."""
    if regime not in CONFIG["regimes"]:
        raise ValueError("Unknown regime.")
    source = generate_data(n, int(seed), "shifted" if regime in
                           ["detection_range_shift", "joint_shift"] else "id")
    obs = _copy_observations(source.observations)
    if regime in ["geometry_bias", "joint_shift"]:
        # Miscalibrated position and class-dimension assumptions. This shift is
        # deterministic in observables and independent of hidden true boxes.
        p = box_parameters(obs.geometry)
        p[:, :2] += p[:, 2:] * np.asarray([.15, -.12])
        p[:, 2:] *= np.asarray([1.25, .80])
        obs.geometry = boxes_from_parameters(p)
        rp = box_parameters(obs.raw)
        obs.features[:, 12:16] = np.column_stack((
            (p[:, :2] - rp[:, :2]) / rp[:, 2:], np.log(p[:, 2:] / rp[:, 2:])))
    return Dataset(obs, source.labels.copy(), regime)


def base_for(obs, mode):
    if mode in ["direct", "physics_direct"]:
        return obs.raw
    if mode == "geometry_residual":
        return obs.geometry
    if mode in ["abc", "physics_abc"]:
        return obs.inflated
    raise ValueError("Unknown corrector.")


@dataclass
class Corrector:
    model: MLP
    scaler: Standardizer
    mode: str

    def predict(self, observations: Observations):
        if not isinstance(observations, Observations):
            raise TypeError("Inference requires observable inputs only.")
        out = self.model.predict(self.scaler.transform(observations.features))
        return decode_residual(out, base_for(observations, self.mode), observations.raw)


def quadratic_objective(pred, target, geometry, weight, shrink_form=False):
    if shrink_form:
        effective = (target + weight * geometry) / (1 + weight)
        diff = pred - effective
        constant = weight / (1 + weight) * np.mean((target - geometry) ** 2)
        return float((1 + weight) * np.mean(diff ** 2) + constant), \
            2 * (1 + weight) * diff / diff.size
    d, p = pred - target, pred - geometry
    return float(np.mean(d ** 2) + weight * np.mean(p ** 2)), \
        2 * (d + weight * p) / pred.size


def fit_corrector(train, validation, mode, init_seed, output_dir, tag,
                  shrink_form=False):
    scaler = Standardizer.fit(train.observations.features)
    xt, xv = scaler.transform(train.observations.features), scaler.transform(validation.observations.features)
    target = encode_residual(train.labels, base_for(train.observations, mode), train.observations.raw)
    val_target = encode_residual(validation.labels, base_for(validation.observations, mode), validation.observations.raw)
    physical = encode_residual(train.observations.geometry, base_for(train.observations, mode), train.observations.raw)
    weight = CONFIG["physics_weight"] if mode.startswith("physics_") else 0.0
    model = MLP(xt.shape[1], CONFIG["hidden_dims"], 4, int(init_seed))
    # Identical draw order, capacity, and observable features in all 2x2 cells.
    rng = np.random.default_rng(int(init_seed) + 700)
    best, state, selected = math.inf, model.get_state(), 0
    history = []
    start = time.perf_counter()
    for step in range(1, CONFIG["training_steps"] + 1):
        idx = rng.integers(0, len(xt), CONFIG["batch_size"])
        def objective(out):
            return quadratic_objective(out, target[idx], physical[idx], weight, shrink_form)
        loss = model.train_batch(xt[idx], objective, lr=CONFIG["learning_rate"])
        if step % 50 == 0:
            value = float(np.mean((model.predict(xv) - val_target) ** 2))
            history.append({"step": step, "training_objective": loss, "validation_data_mse": value})
            if value < best:
                best, state, selected = value, model.get_state(), step
    model.set_state(state)
    elapsed = time.perf_counter() - start
    stem = f"{tag}_{mode}" + ("_shrink_control" if shrink_form else "")
    model.save(output_dir / (stem + ".npz"))
    np.savez_compressed(output_dir / (stem + "_scaler.npz"), mean=scaler.mean, scale=scaler.scale)
    return Corrector(model, scaler, mode), {
        "mode": mode, "initialization_seed": int(init_seed), "equivalent_shrink_control": shrink_form,
        "parameter_count": model.parameter_count, "training_seconds": elapsed,
        "selected_step": selected, "validation_data_mse": best, "physics_weight": weight,
        "history": history,
    }


def optimal_moment_weight(errors_a, errors_g):
    """Second moments retain bias and cross-correlation, unlike variance only."""
    errors_a, errors_g = np.asarray(errors_a), np.asarray(errors_g)
    a, b = np.mean(errors_a ** 2, axis=0), np.mean(errors_g ** 2, axis=0)
    c = np.mean(errors_a * errors_g, axis=0)
    denominator = np.maximum(a + b - 2 * c, 0)
    gamma = np.divide(a - c, denominator, out=np.full_like(a, .5), where=denominator > 1e-14)
    return np.clip(gamma, 0, 1), {"a": a.tolist(), "b": b.tolist(), "c": c.tolist()}


@dataclass
class Fusion:
    abc: Corrector
    global_weights: np.ndarray
    conditional_weights: np.ndarray
    depth_cuts: np.ndarray

    def bins(self, observations):
        # Class and measured depth, never true dimensions/depth or test labels.
        return observations.classes * 3 + np.searchsorted(self.depth_cuts, observations.features[:, 16])

    def combine(self, observations, abc_boxes, kind):
        raw = observations.raw
        za = encode_residual(abc_boxes, raw, raw)
        zg = encode_residual(observations.geometry, raw, raw)
        if kind == "fixed_fusion":
            weights = .5
        elif kind == "global_fusion":
            weights = self.global_weights
        elif kind == "conditional_fusion":
            weights = self.conditional_weights[self.bins(observations)]
        else:
            raise ValueError("Unknown fusion.")
        return decode_residual((1 - weights) * za + weights * zg, raw, raw)

    def predict(self, observations, kind="conditional_fusion"):
        return self.combine(observations, self.abc.predict(observations)[0], kind)


def fit_fusion(corrector, data):
    obs = data.observations
    prediction = corrector.predict(obs)[0]
    za, zg, yt = (encode_residual(x, obs.raw, obs.raw) for x in
                  [prediction, obs.geometry, data.labels])
    ea, eg = za - yt, zg - yt
    global_weights, global_moments = optimal_moment_weight(ea, eg)
    cuts = np.quantile(obs.features[:, 16], [1 / 3, 2 / 3])
    bins = obs.classes * 3 + np.searchsorted(cuts, obs.features[:, 16])
    weights, moments = [], []
    for b in range(6):
        use = bins == b
        value, moment = optimal_moment_weight(ea[use], eg[use]) if use.sum() >= 20 else (global_weights, global_moments)
        weights.append(value)
        moments.append({"bin": b, "n_fit_objects": int(use.sum()), "gamma": value.tolist(), **moment})
    result = Fusion(corrector, global_weights, np.asarray(weights), cuts)
    return result, {"global_gamma": global_weights.tolist(), "global_moments": global_moments,
                    "depth_cutpoints_measured_depth_div30": cuts.tolist(), "conditional_moments": moments,
                    "fit_labels": "independent fusion-fit split; unused by MLP or conformal calibration"}


def predict_all(correctors, fusion, observations):
    result = {"raw": (observations.raw, None), "inflation": (observations.inflated, None),
              "geometry": project_to_fixed_envelope(observations.geometry, observations.raw)}
    for mode in MODES:
        result[mode] = correctors[mode].predict(observations)
    for name in ["fixed_fusion", "global_fusion", "conditional_fusion"]:
        result[name] = fusion.combine(observations, result["abc"][0], name)
    return result


def side_scales(observations, factors):
    size = box_parameters(observations.raw)[:, 2:]
    return np.column_stack((size, size)) * np.asarray(factors)


def containment_scores(point, truth, scales):
    point, truth, scales = np.asarray(point), np.asarray(truth), np.asarray(scales)
    if point.shape != truth.shape or scales.shape != point.shape or np.any(scales <= 0):
        raise ValueError("Conformal scales must be finite, positive and match boxes.")
    if not all(np.all(np.isfinite(a)) for a in [point, truth, scales]):
        raise ValueError("Nonfinite conformal input.")
    # Upper-round both subtraction and division. This is conservative for the
    # real coordinates represented by finite binary64 inputs, including ties.
    gaps = np.column_stack((point[:, :2] - truth[:, :2], truth[:, 2:] - point[:, 2:]))
    gaps = np.nextafter(gaps, np.inf)
    directional = np.nextafter(gaps / scales, np.inf)
    return np.maximum(0, directional.max(axis=1))


def conformal_quantile(scores, alpha):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not 0 < alpha < 1 or not np.all(np.isfinite(scores)):
        raise ValueError("Invalid conformal calibration.")
    rank = int(math.ceil((len(scores) + 1) * (1 - alpha)))
    if rank > len(scores):
        return math.inf, rank
    return float(np.partition(scores, rank - 1)[rank - 1]), rank


def outer_box(point, scales, quantile):
    if quantile < 0 or np.any(np.asarray(scales) <= 0):
        raise ValueError("Invalid outward expansion.")
    expansion = np.nextafter(quantile * np.asarray(scales), np.inf)
    point = np.asarray(point)
    return np.column_stack((np.nextafter(point[:, :2] - expansion[:, :2], -np.inf),
                            np.nextafter(point[:, 2:] + expansion[:, 2:], np.inf)))


def box_contains(outer, truth):
    return np.all(outer[:, :2] <= truth[:, :2], axis=1) & np.all(outer[:, 2:] >= truth[:, 2:], axis=1)


def fit_calibrators(fit_data, calibration, fit_predictions, cal_predictions):
    result, score_arrays = {}, {}
    for name in CALIBRATED:
        raw_sizes = box_parameters(fit_data.observations.raw)[:, 2:]
        unit = np.column_stack((raw_sizes, raw_sizes))
        # Positive factors are fitted without calibration labels, then frozen.
        factors = np.maximum(.02, np.mean(np.abs(fit_predictions[name][0] - fit_data.labels) / unit, axis=0))
        scores = containment_scores(cal_predictions[name][0], calibration.labels,
                                    side_scales(calibration.observations, factors))
        quantile, rank = conformal_quantile(scores, CONFIG["conformal_alpha"])
        result[name] = {"scale_factors": factors.tolist(), "quantile": quantile, "rank": rank,
                        "n_calibration": len(scores), "alpha": CONFIG["conformal_alpha"]}
        score_arrays[name + "_scores"] = scores
    return result, score_arrays


def empirical_bernstein_upper(differences, delta):
    """Maurer-Pontil Thm 4 on (D+1)/2; fixed n, D in [-1,1]."""
    d = np.asarray(differences, dtype=float)
    if d.ndim != 1 or len(d) < 2 or np.any(~np.isfinite(d)) or np.any(np.abs(d) > 1) or not 0 < delta < 1:
        raise ValueError("Need at least two bounded paired losses and 0<delta<1.")
    logterm = math.log(2 / delta)
    radius = math.sqrt(2 * float(d.var(ddof=1)) * logterm / len(d)) + 14 * logterm / (3 * (len(d) - 1))
    return min(1.0, float(d.mean()) + radius), radius


def gate_for_seed(correctors, fusion, data_seed, n_data_seeds, output_dir):
    n, objects = CONFIG["gate_scenes_per_regime_and_data_seed"], CONFIG["gate_objects_per_scene"]
    total = n_data_seeds * len(CONFIG["regimes"]) * len(GATE_COMPARISONS)
    delta = CONFIG["gate_family_delta"] / total
    names = sorted(set(x for pair in GATE_COMPARISONS for x in pair))
    rows = []
    start = time.perf_counter()
    for ridx, regime in enumerate(CONFIG["regimes"]):
        seed = int(data_seed) * 1000 + 100 + ridx
        data = make_data(n * objects, seed, regime)
        obs = data.observations
        predictions = predict_all(correctors, fusion, obs)
        losses = {name: np.empty(n) for name in names}
        for j in range(n):
            sl = slice(j * objects, (j + 1) * objects)
            for name in names:
                losses[name][j] = scene_loss(predictions[name][0][sl], data.labels[sl], obs.scores[sl], obs.classes[sl])
        np.savez_compressed(output_dir / f"gate_data{data_seed}_{regime}.npz", **losses)
        for candidate, incumbent in GATE_COMPARISONS:
            d = losses[candidate] - losses[incumbent]
            upper, radius = empirical_bernstein_upper(d, delta)
            margin = CONFIG["gate_id_noninferiority_margin"] if regime == "id" else -CONFIG["gate_shift_superiority_margin"]
            rows.append({"data_seed": int(data_seed), "initialization_seed": CONFIG["initialization_seeds"][0],
                         "fresh_scene_seed": seed, "regime": regime, "candidate": candidate, "incumbent": incumbent,
                         "n_independent_scenes": n, "objects_per_scene": objects,
                         "candidate_loss": float(losses[candidate].mean()), "incumbent_loss": float(losses[incumbent].mean()),
                         "mean_difference": float(d.mean()), "sample_variance": float(d.var(ddof=1)),
                         "upper_difference": upper, "bernstein_radius": radius,
                         "hoeffding_upper_separate_comparison": min(1., float(d.mean()) + math.sqrt(2 * math.log(1 / delta) / n)),
                         "family_comparison_count": total, "allocated_delta": delta,
                         "criterion": "noninferiority" if regime == "id" else "superiority",
                         "required_upper_below": margin, "accepted": bool(upper < margin),
                         "outcome": "approved" if upper < margin else "not_certified"})
    return rows, time.perf_counter() - start


class FamilyNMS:
    """A checked optimization: full NMS is the fallback for an invalid family."""
    def __init__(self, base, endpoint, scores, classes, threshold=.3):
        self.graph = PotentialNMSGraph(base, endpoint, scores, classes, threshold)

    def recompute(self, boxes, changed):
        try:
            kept, count, affected = self.graph.recompute(boxes, changed, True)
            return kept, {"fallback": False, "pair_evaluations": count, "affected": affected}
        except ValueError:
            # It is legal to leave the family; it is not legal to reuse its cache.
            kept, count = hard_nms(boxes, self.graph.scores, self.graph.classes, self.graph.threshold, True)
            return kept, {"fallback": True, "pair_evaluations": count, "affected": len(boxes)}


def make_layout_scene(n, seed, density):
    data = make_data(n, seed, "id")
    obs = data.observations
    rng = np.random.default_rng(seed + 50000)
    if density == "sparse":
        group = np.arange(n) // 4
        centers = np.column_stack((100 + (group % 4) * 140, 70 + (group // 4) * 115))
        centers = centers + rng.normal(0, 10, (n, 2))
    elif density == "dense":
        centers = np.asarray([320., 240.]) + rng.normal(0, 18, (n, 2))
    else:
        raise ValueError("Unknown density.")
    translation = centers - box_parameters(obs.raw)[:, :2]
    offset = np.column_stack((translation, translation))
    for name in ["raw", "inflated", "geometry"]:
        setattr(obs, name, getattr(obs, name) + offset)
    data.labels += offset
    obs.features[:, :2] = centers / np.asarray([640, 480])
    return data


def loss_from_keep(boxes, keep, truth, classes):
    if not len(keep):
        return 1.0
    overlaps = pairwise_iou(boxes[keep], truth)
    overlaps = np.where(classes[keep, None] == classes[None, :], overlaps, 0)
    row, col = linear_sum_assignment(-overlaps)
    tp = int(np.sum(overlaps[row, col] >= .5))
    return (len(keep) + len(truth) - 2 * tp) / max(len(keep) + len(truth), 1)


def nms_for_seed(correctors, fusion, data_seed, output_dir):
    rows, diagnostics = [], []
    for dindex, density in enumerate(["sparse", "dense"]):
        for rep in range(CONFIG["nms_independent_scenes_per_density_and_data_seed"]):
            seed = int(data_seed) * 1000 + 200 + 10 * dindex + rep
            data = make_layout_scene(CONFIG["nms_boxes"], seed, density)
            obs, rng = data.observations, np.random.default_rng(seed + 70000)
            t0 = time.perf_counter()
            endpoint = fusion.predict(obs)[0]
            alternate = correctors["physics_abc"].predict(obs)[0]
            neural_seconds = time.perf_counter() - t0
            base = obs.inflated
            t0 = time.perf_counter()
            family = FamilyNMS(base, endpoint, obs.scores, obs.classes, CONFIG["nms_threshold"])
            build_seconds = time.perf_counter() - t0
            queries, construction_times = [], []
            for query in range(max(CONFIG["nms_query_counts"])):
                t0 = time.perf_counter()
                changed = rng.choice(len(base), CONFIG["nms_changed_boxes_per_query"], replace=False)
                boxes = base.copy()
                if query % 17 == 16:
                    # Actual alternative learned policy, generally not the frozen
                    # affine family. Checks trigger exact full-NMS fallback.
                    boxes[changed] = alternate[changed]
                else:
                    strength = rng.uniform(0, 1, (len(changed), 1))
                    boxes[changed] += strength * (endpoint[changed] - base[changed])
                queries.append((boxes, changed))
                construction_times.append(time.perf_counter() - t0)
            full_results, full_times, full_counts = [], [], []
            for boxes, _ in queries:
                t0 = time.perf_counter()
                keep, count = hard_nms(boxes, obs.scores, obs.classes, CONFIG["nms_threshold"], True)
                full_times.append(time.perf_counter() - t0)
                full_results.append(keep)
                full_counts.append(count)
            incremental_times, incremental_details, loss_diffs, losses = [], [], [], []
            mismatches, component_mismatches = [], 0
            for qi, ((boxes, changed), reference) in enumerate(zip(queries, full_results)):
                t0 = time.perf_counter()
                keep, detail = family.recompute(boxes, changed)
                incremental_times.append(time.perf_counter() - t0)
                incremental_details.append(detail)
                mismatches.append(not np.array_equal(keep, reference))
                # Actual corrector -> checked family -> NMS -> matching risk.
                risk = loss_from_keep(boxes, keep, data.labels, obs.classes)
                reference_risk = loss_from_keep(boxes, reference, data.labels, obs.classes)
                losses.append(risk)
                loss_diffs.append(abs(risk - reference_risk))
                if qi < 5 and not detail["fallback"]:
                    component_mismatches += not np.array_equal(family.graph.component_nms(boxes), reference)
            for k in CONFIG["nms_query_counts"]:
                common = neural_seconds + sum(construction_times[:k])
                full_total = common + sum(full_times[:k])
                incr_total = common + build_seconds + sum(incremental_times[:k])
                rows.append({"data_seed": int(data_seed), "scene_seed": seed, "density": density, "queries": k,
                             "boxes": len(base), "neural_endpoint_seconds": neural_seconds,
                             "query_materialization_seconds": sum(construction_times[:k]),
                             "graph_build_and_initial_nms_seconds": build_seconds,
                             "full_nms_seconds": sum(full_times[:k]),
                             "checked_incremental_and_fallback_seconds": sum(incremental_times[:k]),
                             "full_total_seconds": full_total, "incremental_total_seconds": incr_total,
                             "speedup_including_common_and_build": full_total / incr_total,
                             "potential_edges": int(family.graph.edges.sum()),
                             "components": len(family.graph.components()),
                             "mean_affected_boxes": float(np.mean([x["affected"] for x in incremental_details[:k]])),
                             "fallback_queries": int(sum(x["fallback"] for x in incremental_details[:k])),
                             "full_pair_evaluations": int(sum(full_counts[:k])),
                             "incremental_pair_evaluations": int(sum(x["pair_evaluations"] for x in incremental_details[:k])),
                             "survivor_mismatches": int(sum(mismatches[:k])),
                             "max_risk_difference": float(max(loss_diffs[:k])),
                             "mean_scene_matching_risk": float(np.mean(losses[:k]))})
            diagnostics.append({"scene_seed": seed, "density": density, "unique_queries": len(queries),
                                "component_mismatches": int(component_mismatches),
                                "survivor_mismatches": int(sum(mismatches)),
                                "fallback_queries": int(sum(x["fallback"] for x in incremental_details))})
            np.savez_compressed(output_dir / f"nms_scene{seed}.npz", base=base, learned_endpoint=endpoint,
                                alternate_learned_endpoint=alternate, scores=obs.scores, classes=obs.classes,
                                truth=data.labels, candidates=np.asarray([x[0] for x in queries]),
                                changed=np.asarray([x[1] for x in queries]),
                                scene_loss=np.asarray(losses), full_seconds=np.asarray(full_times),
                                incremental_seconds=np.asarray(incremental_times),
                                fallback=np.asarray([x["fallback"] for x in incremental_details]))
    if any(row["survivor_mismatches"] or row["component_mismatches"] for row in diagnostics):
        raise AssertionError("NMS exact-output contract failed.")
    return rows, diagnostics


def write_csv(path, rows):
    if rows:
        with Path(path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def aggregate_metrics(rows, seeds):
    result = []
    for regime in CONFIG["regimes"]:
        for method in METHODS:
            relevant = [r for r in rows if r["regime"] == regime and r["method"] == method]
            seed_means = [float(np.mean([r["mean_iou"] for r in relevant if r["data_seed"] == seed])) for seed in seeds]
            result.append({"regime": regime, "method": method, "n_independent_data_seeds": len(seeds),
                           "n_initializations_per_data_seed": len(CONFIG["initialization_seeds"]),
                           "mean_iou": float(np.mean(seed_means)),
                           "data_seed_sd_mean_iou": float(np.std(seed_means, ddof=1)) if len(seeds) > 1 else 0.,
                           "region_recall": float(np.mean([r["region_recall"] for r in relevant])),
                           "region_precision": float(np.mean([r["region_precision"] for r in relevant])),
                           "region_f1": float(np.mean([r["region_f1"] for r in relevant])),
                           "recall_at_iou_0_5": float(np.mean([r["recall_at_iou_0_5"] for r in relevant]))})
    return result


def summarize_contrasts(rows, seeds):
    contrasts = [("physics_direct", "direct"), ("physics_abc", "abc"), ("abc", "direct"),
                 ("physics_abc", "physics_direct"), ("geometry_residual", "geometry"),
                 ("fixed_fusion", "abc"), ("global_fusion", "abc"),
                 ("conditional_fusion", "abc"), ("conditional_fusion", "geometry"),
                 ("conditional_fusion", "geometry_residual")]
    result = []
    for regime in CONFIG["regimes"]:
        for a, b in contrasts:
            differences = []
            for seed in seeds:
                aa = [r["mean_iou"] for r in rows if r["regime"] == regime and r["data_seed"] == seed and r["method"] == a]
                bb = [r["mean_iou"] for r in rows if r["regime"] == regime and r["data_seed"] == seed and r["method"] == b]
                differences.append(float(np.mean(aa) - np.mean(bb)))
            mean = float(np.mean(differences))
            sd = float(np.std(differences, ddof=1)) if len(seeds) > 1 else 0.
            radius = float(student_t.ppf(.975, len(seeds) - 1) * sd / math.sqrt(len(seeds))) if len(seeds) > 1 else None
            result.append({"regime": regime, "candidate": a, "incumbent": b,
                           "mean_paired_iou_difference": mean, "paired_data_seed_differences": differences,
                           "independent_unit": "data seed after averaging its initialization seeds",
                           "n_independent_units": len(seeds), "data_seed_sd": sd,
                           "descriptive_t95_lower": mean - radius if radius is not None else None,
                           "descriptive_t95_upper": mean + radius if radius is not None else None,
                           "interval_scope": "small-n descriptive t interval, no multiplicity-adjusted efficacy claim"})
    return result


def run_experiment(output_dir: Path, seeds: list[int]):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Unique independent data seeds are required.")
    start = time.perf_counter()
    rows, training, fusion_rows, coverage, calibration_rows = [], [], [], [], []
    gate_rows, nms_rows, nms_diagnostics, equivalence = [], [], [], []
    gate_seconds = 0.0
    for data_seed in seeds:
        split_seeds = {"train": data_seed * 1000 + 1, "validation": data_seed * 1000 + 2,
                       "fusion_fit": data_seed * 1000 + 3, "calibration": data_seed * 1000 + 4}
        train = make_data(CONFIG["n_train"], split_seeds["train"])
        validation = make_data(CONFIG["n_validation"], split_seeds["validation"])
        fusion_data = make_data(CONFIG["n_fusion_fit"], split_seeds["fusion_fit"])
        calibration = make_data(CONFIG["n_calibration"], split_seeds["calibration"])
        tests = {regime: make_data(CONFIG["n_test_per_regime"], data_seed * 1000 + 10 + i, regime)
                 for i, regime in enumerate(CONFIG["regimes"])}
        for init_seed in CONFIG["initialization_seeds"]:
            tag = f"data{data_seed}_init{init_seed}"
            correctors = {}
            for mode in MODES:
                correctors[mode], trace = fit_corrector(train, validation, mode, init_seed, output_dir, tag)
                training.append({"data_seed": data_seed, **trace})
            # A fully trained, optimizer-matched equivalence control, not merely
            # an equality at one arbitrary output. Only this first declared pair.
            if data_seed == seeds[0] and init_seed == CONFIG["initialization_seeds"][0]:
                for mode in ["physics_direct", "physics_abc"]:
                    twin, trace = fit_corrector(train, validation, mode, init_seed, output_dir, tag, True)
                    original = correctors[mode]
                    equivalence.append({"mode": mode, "data_seed": data_seed, "initialization_seed": init_seed,
                                        "max_parameter_difference": float(max(np.max(np.abs(a - b)) for a, b in
                                                                             zip(twin.model.parameters, original.model.parameters))),
                                        "max_validation_box_difference_pixels": float(np.max(np.abs(
                                            twin.predict(validation.observations)[0] - original.predict(validation.observations)[0]))),
                                        "shrink_control_selected_step": trace["selected_step"],
                                        "shrink_control_training_seconds": trace["training_seconds"]})
            fusion, fusion_info = fit_fusion(correctors["abc"], fusion_data)
            fusion_rows.append({"data_seed": data_seed, "initialization_seed": init_seed, **fusion_info})
            fit_predictions = predict_all(correctors, fusion, fusion_data.observations)
            cal_predictions = predict_all(correctors, fusion, calibration.observations)
            calibrators, score_arrays = fit_calibrators(fusion_data, calibration, fit_predictions, cal_predictions)
            np.savez_compressed(output_dir / f"calibration_{tag}.npz", **score_arrays)
            calibration_rows.append({"data_seed": data_seed, "initialization_seed": init_seed,
                                     "split_seeds": split_seeds, "methods": calibrators})
            for regime, data in tests.items():
                predictions = predict_all(correctors, fusion, data.observations)
                raw = {"truth": data.labels, "features": data.observations.features,
                       "classes": data.observations.classes, "scores": data.observations.scores,
                       "geometry_observation": data.observations.geometry}
                for name, (prediction, clipped) in predictions.items():
                    rows.append({"data_seed": data_seed, "initialization_seed": init_seed, "regime": regime,
                                 "method": name, **localization_metrics(prediction, data.labels, clipped)})
                    raw[name + "_prediction"] = prediction
                    raw[name + "_iou"] = aligned_iou(prediction, data.labels)
                for name, settings in calibrators.items():
                    point = predictions[name][0]
                    outer = outer_box(point, side_scales(data.observations, settings["scale_factors"]), settings["quantile"])
                    contained = box_contains(outer, data.labels)
                    point_contained = box_contains(point, data.labels)
                    point_area = box_parameters(point)[:, 2:].prod(axis=1)
                    outer_area = box_parameters(outer)[:, 2:].prod(axis=1)
                    coverage.append({"data_seed": data_seed, "initialization_seed": init_seed, "regime": regime,
                                     "method": name, "n_matched_objects": len(point), "n_contained": int(contained.sum()),
                                     "outer_box_coverage": float(contained.mean()),
                                     "point_box_containment": float(point_contained.mean()),
                                     "mean_outer_to_point_area_ratio": float(np.mean(outer_area / point_area)),
                                     "outer_mean_iou": float(aligned_iou(outer, data.labels).mean()),
                                     "exchangeable_calibration_regime": regime == "id"})
                    raw[name + "_outer"] = outer
                    raw[name + "_contained"] = contained
                np.savez_compressed(output_dir / f"predictions_{tag}_{regime}.npz", **raw)
            if init_seed == CONFIG["initialization_seeds"][0]:
                gr, gt = gate_for_seed(correctors, fusion, data_seed, len(seeds), output_dir)
                gate_rows.extend(gr)
                gate_seconds += gt
                nr, nd = nms_for_seed(correctors, fusion, data_seed, output_dir)
                nms_rows.extend(nr)
                nms_diagnostics.extend(nd)
    aggregated = aggregate_metrics(rows, seeds)
    contrasts = summarize_contrasts(rows, seeds)
    coverage_summary = []
    for regime in CONFIG["regimes"]:
        for method in CALIBRATED:
            rr = [r for r in coverage if r["regime"] == regime and r["method"] == method]
            coverage_summary.append({"regime": regime, "method": method,
                                     "mean_outer_box_coverage": float(np.mean([r["outer_box_coverage"] for r in rr])),
                                     "mean_point_box_containment": float(np.mean([r["point_box_containment"] for r in rr])),
                                     "mean_outer_to_point_area_ratio": float(np.mean([r["mean_outer_to_point_area_ratio"] for r in rr])),
                                     "independent_test_objects": len(seeds) * CONFIG["n_test_per_regime"],
                                     "initializations_share_test_objects": True})
    nms_summary = []
    for density in ["sparse", "dense"]:
        for queries in CONFIG["nms_query_counts"]:
            rr = [r for r in nms_rows if r["density"] == density and r["queries"] == queries]
            full, incr = sum(r["full_total_seconds"] for r in rr), sum(r["incremental_total_seconds"] for r in rr)
            nms_summary.append({"density": density, "queries_per_scene": queries, "independent_scenes": len(rr),
                                "pooled_full_total_seconds": full, "pooled_incremental_total_seconds": incr,
                                "pooled_speedup_including_common_and_build": full / incr,
                                "median_scene_speedup": float(np.median([r["speedup_including_common_and_build"] for r in rr])),
                                "survivor_mismatches": int(sum(r["survivor_mismatches"] for r in rr)),
                                "fallback_queries": int(sum(r["fallback_queries"] for r in rr))})
    gate_group_outcomes = []
    for data_seed in seeds:
        for candidate, incumbent in GATE_COMPARISONS:
            rr = [r for r in gate_rows if r["data_seed"] == data_seed and r["candidate"] == candidate and r["incumbent"] == incumbent]
            gate_group_outcomes.append({"data_seed": data_seed, "candidate": candidate, "incumbent": incumbent,
                                        "id_noninferiority_approved": all(r["accepted"] for r in rr if r["regime"] == "id"),
                                        "all_three_shifts_superiority_approved": all(r["accepted"] for r in rr if r["regime"] != "id"),
                                        "joint_declared_goal_approved": all(r["accepted"] for r in rr)})
    total_seconds = time.perf_counter() - start
    result = {
        "config": CONFIG, "independent_data_seeds": seeds,
        "source_scope": "all legacy implementations and release results unchanged",
        "independence": {"data_replications": len(seeds), "initializations_per_data_replication": len(CONFIG["initialization_seeds"]),
                          "neural_network_fits": len(seeds) * len(CONFIG["initialization_seeds"]) * len(MODES),
                          "additional_equivalence_control_fits": 2,
                          "unique_test_objects_per_regime": len(seeds) * CONFIG["n_test_per_regime"],
                          "training_and_test_seed_derivation": "1000*data_seed + disjoint declared split offsets"},
        "metrics": aggregated, "paired_contrasts": contrasts, "quadratic_equivalence_controls": equivalence,
        "fusion": fusion_rows, "calibration": calibration_rows, "coverage": coverage_summary,
        "risk_gate": {"rows": gate_rows, "group_outcomes": gate_group_outcomes,
                      "family_delta": CONFIG["gate_family_delta"], "family_comparison_count": len(gate_rows),
                      "total_fresh_independent_scenes": len(seeds) * len(CONFIG["regimes"]) * CONFIG["gate_scenes_per_regime_and_data_seed"],
                      "total_loss_policies_per_scene": len(set(x for pair in GATE_COMPARISONS for x in pair)),
                      "accepted_comparisons": sum(r["accepted"] for r in gate_rows),
                      "rejected_or_inconclusive_comparisons": sum(not r["accepted"] for r in gate_rows),
                      "bound": "Maurer-Pontil empirical Bernstein on paired scene loss in [-1,1], Bonferroni across all data seeds/models/contrasts",
                      "selection": "first declared initialization only, frozen before fresh scenes; no peeking/early stopping",
                      "primary_gate_uses": "empirical Bernstein only; Hoeffding column is a separately valid diagnostic, not their minimum",
                      "evaluation_seconds": gate_seconds},
        "nms": {"summary": nms_summary, "independent_scene_diagnostics": nms_diagnostics,
                "unique_checked_queries": sum(r["unique_queries"] for r in nms_diagnostics),
                "unique_survivor_mismatches": sum(r["survivor_mismatches"] for r in nms_diagnostics),
                "unique_fallback_queries": sum(r["fallback_queries"] for r in nms_diagnostics),
                "timing_scope": "actual learned endpoint inference + query materialization + graph build + checked query/fallback versus same endpoints + full NumPy NMS; matching-risk evaluation excluded symmetrically",
                "claim_scope": "fixed score/class/tie affine families, no optimized C++/GPU speed claim; K rows reuse query prefixes"},
        "training": training, "total_seconds": total_seconds,
        "limitations": [
            "Box features, full/amodal targets, known class/grouping; not an image detector or real dataset reproduction.",
            "Only three default independent data seeds; initialization repeats are not independent datasets.",
            "Quadratic camera consistency equals supervised target shrinkage, not an independent PDE innovation.",
            "Moment gating has no domain-shift guarantee; geometry miscalibration is explicitly tested.",
            "Conformal coverage is marginal matched-object containment under exchangeability, not missed-object, scene, NMS-survivor or driving safety coverage.",
            "Fresh risk-gate approval controls only the declared frozen synthetic distributions and metrics.",
            "The inherited coordinate-hull NMS proof plus outward rounding supports the cache; sampled equality tests alone are not a proof.",
            "No continuous optimization, AP/HOTA benchmark, RGB feature backbone, or learned uncertainty network is claimed.",
        ],
        "references": [
            "https://www.researchwithrutgers.org/en/publications/probability-based-bounding-box-with-confident-object-localization/",
            "https://arxiv.org/abs/0907.3740",
            "https://arxiv.org/abs/2110.01052",
            "https://proceedings.mlr.press/v329/ries26a.html",
            "https://arxiv.org/abs/2409.20520",
        ],
    }
    for name, rr in [("metrics.csv", rows), ("coverage.csv", coverage), ("risk_gate.csv", gate_rows), ("nms.csv", nms_rows)]:
        write_csv(output_dir / name, rr)
    (output_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/v2/vision"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    args = parser.parse_args()
    result = run_experiment(args.output, args.seeds)
    print(json.dumps({"status": "complete", "data_seeds": args.seeds, "seconds": result["total_seconds"],
                      "nms_mismatches": result["nms"]["unique_survivor_mismatches"],
                      "gate_approvals": result["risk_gate"]["accepted_comparisons"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
