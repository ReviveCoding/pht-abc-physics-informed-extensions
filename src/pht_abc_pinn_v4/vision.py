"""Vision v4: robust point fusion and point/outer-box separation.

The detector is still a synthetic box-feature proxy.  Frozen v2 ABC and
geometry-residual networks are reused.  Development data choose a fixed gate;
fresh calibration constructs scene-level outer boxes around the final point.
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

from pht_abc_pinn.nn import MLP, Standardizer
from pht_abc_pinn.vision import box_parameters, aligned_iou, localization_metrics
from pht_abc_pinn_v2.vision import (
    Corrector, make_data, encode_residual, decode_residual,
    containment_scores, conformal_quantile, outer_box, box_contains,
)

REGIMES = ("id", "detection_range_shift", "geometry_bias", "joint_shift")
OBJECTS_PER_SCENE = 3
ALPHA = .1


def _csv(path, rows):
    if not rows: return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def _sample_scenes(n_scenes, seed, regime):
    datasets, attempts, invalid = [], 0, 0
    while len(datasets) < n_scenes:
        s = int(np.random.SeedSequence([int(seed), attempts]).generate_state(1, dtype=np.uint64)[0])
        attempts += 1
        try:
            datasets.append(make_data(OBJECTS_PER_SCENE, s, regime))
        except ValueError as exc:
            if "positive width and height" not in str(exc): raise
            invalid += 1
        if attempts > 100 * n_scenes: raise RuntimeError("Scene sampler failed")
    names = ["raw", "inflated", "geometry", "features", "classes", "scores"]
    from pht_abc_pinn.vision import Observations, Dataset
    obs = Observations(*(np.concatenate([getattr(d.observations, name) for d in datasets]) for name in names))
    return Dataset(obs, np.concatenate([d.labels for d in datasets]), regime), {
        "requested_scenes": n_scenes, "attempts": attempts, "invalid_rejected": invalid,
    }


def _load_corrector(root, seed, mode, init=11):
    base = root / "results/v2/vision"
    model_path = base / f"data{seed}_init{init}_{mode}.npz"
    scaler_path = base / f"data{seed}_init{init}_{mode}_scaler.npz"
    if not model_path.is_file() or not scaler_path.is_file():
        raise FileNotFoundError((model_path, scaler_path))
    with np.load(scaler_path) as z:
        scaler = Standardizer(z["mean"], z["scale"])
    return Corrector(MLP.load(model_path), scaler, mode), {
        "model": str(model_path.relative_to(root)),
        "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }


def _boxes(corrector, obs):
    result = corrector.predict(obs)
    return result[0] if isinstance(result, tuple) else result


def _units(obs):
    size = box_parameters(obs.raw)[:, 2:]
    return np.column_stack((size, size))


def _combine(obs, abc, geometry_residual, weight, threshold=None):
    za = encode_residual(abc, obs.raw, obs.raw)
    zg = encode_residual(geometry_residual, obs.raw, obs.raw)
    disagreement = np.sqrt(np.mean((za - zg) ** 2, axis=1))
    use = np.ones(len(za), dtype=bool) if threshold is None else disagreement <= threshold
    w = np.where(use, weight, 0.)[:, None]
    point, _ = decode_residual((1 - w) * za + w * zg, obs.raw, obs.raw)
    return point, disagreement, use


def _scene_mse(pred, truth, obs):
    error = ((pred - truth) / _units(obs)) ** 2
    return error.mean(axis=1).reshape(-1, OBJECTS_PER_SCENE).mean(axis=1)


def _choose_gate(dev_by_regime, abc_model, geom_model):
    cache = {}
    disagreements = []
    for regime, data in dev_by_regime.items():
        abc, geom = _boxes(abc_model, data.observations), _boxes(geom_model, data.observations)
        _, d, _ = _combine(data.observations, abc, geom, .5)
        cache[regime] = (data, abc, geom, d); disagreements.append(d)
    pooled = np.concatenate(disagreements)
    thresholds = np.unique(np.r_[np.quantile(pooled, [.1, .25, .5, .75, .9]), np.inf])
    candidates = []
    for threshold in thresholds:
        for weight in (0., .25, .5, .75, 1.):
            risks = {}
            for regime, (data, abc, geom, _) in cache.items():
                point, _, _ = _combine(data.observations, abc, geom, weight, threshold)
                risks[regime] = float(_scene_mse(point, data.labels, data.observations).mean())
            candidates.append({"threshold": float(threshold), "weight": weight,
                               "worst_risk": max(risks.values()), "mean_risk": float(np.mean(list(risks.values()))),
                               "risks": risks})
    selected = min(candidates, key=lambda c: (c["worst_risk"], c["mean_risk"], c["weight"]))
    # Strong simple control: global weight selected on the same development mixture.
    globals_ = [c for c in candidates if math.isinf(c["threshold"])]
    global_selected = min(globals_, key=lambda c: (c["worst_risk"], c["mean_risk"]))
    return selected, global_selected, candidates


def _scales(obs, point, geometry_point, kind):
    units = _units(obs)
    candidate = np.maximum(np.abs(obs.features[:, 8:12]) * units, .03 * units)
    if kind == "candidate": return candidate
    if kind == "hybrid": return np.maximum(candidate, .5 * np.abs(geometry_point - point))
    raise ValueError(kind)


def _calibrate(point, geometry_point, data, kind):
    scale = _scales(data.observations, point, geometry_point, kind)
    score = containment_scores(point, data.labels, scale).reshape(-1, OBJECTS_PER_SCENE).max(axis=1)
    q, rank = conformal_quantile(score, ALPHA)
    return q, rank


def _coverage_rows(seed, regime, method, point, geom, data, q, scale_kind, calibration_scope):
    scale = _scales(data.observations, point, geom, scale_kind)
    outer = outer_box(point, scale, q)
    contained = box_contains(outer, data.labels).reshape(-1, OBJECTS_PER_SCENE)
    psize = box_parameters(point)[:, 2:].prod(axis=1)
    osize = box_parameters(outer)[:, 2:].prod(axis=1)
    gsize = box_parameters(data.labels)[:, 2:].prod(axis=1)
    return {
        "data_seed": int(seed), "regime": regime, "method": method,
        "calibration_scope": calibration_scope, "scale_kind": scale_kind,
        "q": float(q), "scene_coverage": float(np.mean(contained.all(axis=1))),
        "object_coverage": float(np.mean(contained)),
        "outer_to_point_area": float(np.mean(osize / psize)),
        "outer_to_gt_area": float(np.mean(osize / gsize)),
    }


def _point_row(seed, regime, method, pred, data):
    metric = localization_metrics(pred, data.labels)
    return {"data_seed": int(seed), "regime": regime, "method": method,
            "iou": float(metric["mean_iou"]), "recall_region": float(metric["region_recall"]),
            "precision_region": float(metric["region_precision"]), "f1_region": float(metric["region_f1"]),
            "normalized_mse": float(_scene_mse(pred, data.labels, data.observations).mean()),
            "n_scenes": len(data.labels) // OBJECTS_PER_SCENE}


def _aggregate(rows, keys, metrics):
    out=[]
    for group in sorted({tuple(r[k] for k in keys) for r in rows}):
        subset=[r for r in rows if tuple(r[k] for k in keys)==group]
        seeds=sorted({r["data_seed"] for r in subset}); rec=dict(zip(keys,group));rec["independent_data_seeds"]=len(seeds)
        for m in metrics:
            vals=[np.mean([r[m] for r in subset if r["data_seed"]==s]) for s in seeds]
            rec[m+"_mean"]=float(np.mean(vals));rec[m+"_seed_sd"]=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.
        out.append(rec)
    return out


def run_experiment(output_dir, seeds):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    point_rows=[];coverage_rows=[];selection=[];sampling=[];started=perf_counter()
    for seed in seeds:
        abc, p1 = _load_corrector(root, seed, "abc")
        geom_model, p2 = _load_corrector(root, seed, "geometry_residual")
        dev={};cal_id=None;cal_stress=[];tests={}
        for ri,regime in enumerate(REGIMES):
            dev[regime], audit = _sample_scenes(120, 51_000_000+int(seed)*1000+ri, regime);sampling.append({"seed":seed,"split":"dev","regime":regime,**audit})
            cal, audit = _sample_scenes(199 if regime=="id" else 100, 52_000_000+int(seed)*1000+ri, regime);sampling.append({"seed":seed,"split":"cal","regime":regime,**audit})
            if regime=="id": cal_id=cal
            cal_stress.append(cal)
            tests[regime], audit = _sample_scenes(300, 53_000_000+int(seed)*1000+ri, regime);sampling.append({"seed":seed,"split":"test","regime":regime,**audit})
        selected, global_selected, grid = _choose_gate(dev, abc, geom_model)
        safe_selected={**selected,"threshold":None if math.isinf(selected["threshold"]) else selected["threshold"]}
        safe_global={**global_selected,"threshold":None if math.isinf(global_selected["threshold"]) else global_selected["threshold"]}
        selection.append({"data_seed":int(seed),"robust_gate":safe_selected,"global_gate":safe_global,
                          "candidate_count":len(grid),"provenance":[p1,p2]})
        # Concatenate stress calibration scenes.
        names=["raw","inflated","geometry","features","classes","scores"]
        from pht_abc_pinn.vision import Observations, Dataset
        stress_obs=Observations(*(np.concatenate([getattr(d.observations,n) for d in cal_stress]) for n in names))
        stress=Dataset(stress_obs,np.concatenate([d.labels for d in cal_stress]),"stress_mix")
        # Calibration points.
        def predict(data, spec):
            abc_p=_boxes(abc,data.observations); geom_p=_boxes(geom_model,data.observations)
            if spec=="abc": return abc_p,geom_p
            chosen=selected if spec=="robust_gate" else global_selected
            p,_,_=_combine(data.observations,abc_p,geom_p,chosen["weight"],chosen["threshold"])
            return p,geom_p
        calibration={}
        for point_method in ("abc","global_gate","robust_gate"):
            point,geom=predict(cal_id,point_method)
            for scale_kind in ("candidate","hybrid"):
                calibration[(point_method,scale_kind,"id")]=_calibrate(point,geom,cal_id,scale_kind)[0]
            point,geom=predict(stress,point_method)
            calibration[(point_method,"hybrid","stress")]=_calibrate(point,geom,stress,"hybrid")[0]
        for regime,data in tests.items():
            abc_p=_boxes(abc,data.observations);geom_p=_boxes(geom_model,data.observations)
            global_p,_,global_use=_combine(data.observations,abc_p,geom_p,global_selected["weight"],global_selected["threshold"])
            robust_p,disagreement,robust_use=_combine(data.observations,abc_p,geom_p,selected["weight"],selected["threshold"])
            for method,pred in (("abc",abc_p),("geometry_residual",geom_p),("global_gate",global_p),("robust_gate",robust_p)):
                row=_point_row(seed,regime,method,pred,data)
                if method=="robust_gate":
                    row.update(gate_use_rate=float(robust_use.mean()),mean_disagreement=float(disagreement.mean()))
                elif method=="global_gate": row.update(gate_use_rate=float(global_use.mean()),mean_disagreement=float(disagreement.mean()))
                else: row.update(gate_use_rate=None,mean_disagreement=None)
                point_rows.append(row)
            for point_method,pred in (("abc",abc_p),("robust_gate",robust_p)):
                for scale_kind in ("candidate","hybrid"):
                    q=calibration[(point_method,scale_kind,"id")]
                    coverage_rows.append(_coverage_rows(seed,regime,point_method,pred,geom_p,data,q,scale_kind,"id"))
                q=calibration[(point_method,"hybrid","stress")]
                coverage_rows.append(_coverage_rows(seed,regime,point_method,pred,geom_p,data,q,"hybrid","stress_mix"))
            # Original inflation diagnostics.
            full=box_contains(data.observations.inflated,data.labels)
            point_rows.append({"data_seed":int(seed),"regime":regime,"method":"original_inflation_diagnostic",
                               "iou":float(aligned_iou(data.observations.inflated,data.labels).mean()),
                               "recall_region":float(np.mean(full)),"precision_region":float(np.mean(full)),
                               "f1_region":float(np.mean(full)),"normalized_mse":float(_scene_mse(data.observations.inflated,data.labels,data.observations).mean()),
                               "n_scenes":len(data.labels)//OBJECTS_PER_SCENE,"gate_use_rate":None,"mean_disagreement":None})
    _csv(output_dir/"point_metrics.csv",point_rows);_csv(output_dir/"coverage_metrics.csv",coverage_rows);_csv(output_dir/"sampling.csv",sampling)
    (output_dir/"selection.json").write_text(json.dumps(selection,indent=2,allow_nan=False))
    result={"module":"vision_v4","config":{"data_seeds":list(map(int,seeds)),"regimes":list(REGIMES),"alpha":ALPHA,
                "dev_scenes_per_regime":120,"test_scenes_per_regime":300,"gate_weights":[0,.25,.5,.75,1]},
            "point_aggregate":_aggregate(point_rows,["regime","method"],["iou","normalized_mse","recall_region","precision_region","f1_region"]),
            "coverage_aggregate":_aggregate(coverage_rows,["regime","method","calibration_scope","scale_kind"],["scene_coverage","object_coverage","outer_to_point_area","outer_to_gt_area"]),
            "raw_point_metrics":point_rows,"raw_coverage_metrics":coverage_rows,"selection":selection,
            "elapsed_seconds":perf_counter()-started,
            "limitations":["Synthetic matched-object box proxy; no missed detections, class errors or RGB detector training.",
                "Stress calibration uses declared development shifts and is not a guarantee for arbitrary deployment shifts.",
                "The development gate minimizes worst-regime normalized corner MSE, not IoU or detector-level AP.",
                "Outer-box coverage is scene-marginal for the declared calibration population."]}
    (output_dir/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
