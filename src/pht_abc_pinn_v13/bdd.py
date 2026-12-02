"""Re-evaluate frozen BDD100K detections and calibrate matched-object regions."""

import argparse
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pht_abc_pinn_v13.evidence_io import csv_write
from pht_abc_pinn_v13.bdd_inputs import CATEGORIES, INPUT_HASHES, sha
from pht_abc_pinn_v12.common import dump_json

GRID = (0.0, 0.25, 0.5, 1.0)
SOURCE_ARCHIVE = "PHT_ABC_v13_BDD_Fresh_Predictions_20261130_PRIVATE.zip"


def read_predictions(path):
    if sha(path) != "eb7749fd1bfd1b4aac37ff0330291df1753100d629e9a49794d67c317b064fd5":
        raise ValueError("Prediction archive differs from the frozen run")
    frames = {}
    with ZipFile(path) as archive:
        manifest = {}
        for line in archive.read("SHA256SUMS.txt").decode().splitlines():
            digest, name = line.split()
            with archive.open(name) as member:
                actual = hashlib.file_digest(member, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"Mismatch in {name}")
            manifest[name] = digest
        receipt = json.loads(archive.read("inference_receipt.json"))
        config = json.loads(archive.read("detector_frozen_configuration.json"))
        eval_config = json.loads(archive.read("evaluation_frozen_configuration.json"))
        for shard in receipt["shards"]:
            n = total = 0
            with gzip.open(archive.open(shard["prediction_file"]), "rt") as stream:
                for line in stream:
                    obj = json.loads(line)
                    name = obj["image_id"]
                    if name in frames:
                        raise ValueError("Repeated image ID")
                    labels = np.asarray(obj["labels"], dtype=int)
                    base = np.array(obj["base"], dtype=float).reshape(-1, 4)
                    abc = np.array(obj["abc"], dtype=float).reshape(-1, 4)
                    scores = np.array(obj["scores"], dtype=float)
                    if (
                        not (len(labels) == len(base) == len(abc) == len(scores))
                        or not np.isfinite(
                            np.r_[base.ravel(), abc.ravel(), scores]
                        ).all()
                    ):
                        raise ValueError("Invalid prediction arrays")
                    frames[name] = (base, abc, scores, labels)
                    n += 1
                    total += len(base)
            if (n, total) != (shard["images"], shard["detections"]) or manifest[
                shard["prediction_file"]
            ] != shard["prediction_sha256"]:
                raise ValueError("Shard receipt mismatch")
        if (
            len(frames) != receipt["images"]
            or manifest["detector_frozen_configuration.json"]
            != receipt["configuration_sha256"]
        ):
            raise ValueError("Inference receipt mismatch")
        if sum(len(row[0]) for row in frames.values()) != receipt["detections"]:
            raise ValueError("Detection count mismatch")
    return frames, config, eval_config, receipt, manifest


def xywh(box):
    box = np.array(box, dtype=float, copy=True).reshape(-1, 4)
    box[:, 2:] -= box[:, :2]
    return box


def keep_nms(box, score, limit=0.7):
    if not len(box):
        return np.array([], dtype=int)
    order = np.argsort(-score, kind="stable")
    bb = xywh(box[order])
    overlap = coco_mask.iou(bb, bb, np.zeros(len(bb), dtype=np.uint8)) > limit
    removed = np.zeros(len(bb), dtype=bool)
    keep = []
    for i in range(len(bb)):
        if not removed[i]:
            keep.append(order[i])
            removed[i + 1 :] |= overlap[i, i + 1 :]
    return np.array(keep, dtype=int)


def prepare_ground_truth(names, annotations):
    by_category = {cat: [] for cat in CATEGORIES}
    for image_id, name in enumerate(names, 1):
        for cat, x1, y1, x2, y2, crowd in annotations[name]:
            if cat in by_category:
                category = by_category[cat]
                category.append(dict(
                    id=len(category) + 1,
                    image_id=image_id,
                    category_id=cat + 1,
                    iscrowd=crowd,
                    bbox=[x1, y1, x2 - x1, y2 - y1],
                    area=(x2 - x1) * (y2 - y1),
                ))
    return by_category


def measure(names, frames, annotations, weights, jackknife=None, *, ground_truth=None, categories=CATEGORIES):
    output = {}
    if ground_truth is None:
        ground_truth = prepare_ground_truth(names, annotations)
    images = [{"id": i} for i in range(1, len(names) + 1)]
    if jackknife is not None:
        order = sorted(
            range(len(names)),
            key=lambda i: hashlib.sha256(
                ("ap-block:" + names[i]).encode()
            ).digest(),
        )
        jackknife_groups = np.array_split(order, 20)
    for cat, label in categories.items():
        # COCOeval assigns an ignore flag to annotations while preparing an evaluation.
        gt = [annotation.copy() for annotation in ground_truth[cat]]
        dt = []
        for image_id, name in enumerate(names, 1):
            base, abc, scores, classes = frames[name]
            sel = classes == cat
            boxes = base[sel] + weights[cat] * (abc[sel] - base[sel])
            scores = scores[sel]
            idx = keep_nms(boxes, scores)[:100]
            for b, s in zip(xywh(boxes[idx]).tolist(), scores[idx].tolist()):
                dt.append(
                    dict(
                        id=len(dt) + 1,
                        image_id=image_id,
                        category_id=cat + 1,
                        iscrowd=0,
                        bbox=b,
                        area=b[2] * b[3],
                        score=s,
                    )
                )
        with redirect_stdout(io.StringIO()):
            targets = COCO()
            targets.dataset = dict(
                images=images,
                categories=[{"id": cat + 1, "name": label}],
                annotations=gt,
            )
            targets.createIndex()
            detections = COCO()
            detections.dataset = dict(
                images=images, categories=targets.dataset["categories"], annotations=dt
            )
            detections.createIndex()
            ev = COCOeval(targets, detections, "bbox")
            ev.params.areaRng = [[0, 1e10]]
            ev.params.areaRngLbl = ["all"]
            ev.params.maxDets = [100]
            ev.evaluate()
            ev.accumulate()
        # T x R x K x A x M, equal weighting across categories with ground truth.
        precision = ev.eval["precision"][:, :, 0, 0, 0]
        valid = precision[precision >= 0]
        if not len(valid):
            raise ValueError(f"No evaluation targets for {label}")
        output[cat] = dict(
            ap=float(valid.mean()),
            ap50=float(precision[0].mean()),
            ap75=float(precision[5].mean()),
            gt=len(gt),
            retained=len(dt),
        )
        if jackknife is not None:
            # One category and one area range leave exactly one entry per image.
            original = ev.evalImgs
            assert len(original) == len(names)
            for group, index in enumerate(jackknife_groups):
                ev.evalImgs = original.copy()
                for j in index:
                    ev.evalImgs[int(j)] = None
                with redirect_stdout(io.StringIO()):
                    ev.accumulate()
                pp = ev.eval["precision"][:, :, 0, 0, 0]
                jackknife.append(
                    dict(group=group, category=label, ap=float(pp[pp >= 0].mean()))
                )
            ev.evalImgs = original
    return output


def evaluate_policies(names, frames, annotations, policies, *, with_jackknife):
    # A category's detections only depend on its own blend weight. Results stay
    # local to this ordered cohort and its jackknife configuration.
    targets = prepare_ground_truth(names, annotations)
    by_weight = {}
    for method, weights in policies:
        missing = {
            cat: label for cat, label in CATEGORIES.items()
            if (cat, weights[cat]) not in by_weight
        }
        new_blocks = [] if with_jackknife else None
        new_stats = measure(
            names, frames, annotations, weights, new_blocks,
            ground_truth=targets, categories=missing,
        ) if missing else {}
        for cat, stats in new_stats.items():
            blocks = tuple(
                r for r in (new_blocks or ()) if r["category"] == CATEGORIES[cat]
            )
            by_weight[cat, weights[cat]] = (stats, blocks)
        stats, blocks = {}, []
        for cat in CATEGORIES:
            result, category_blocks = by_weight[cat, weights[cat]]
            stats[cat] = result
            blocks.extend(category_blocks)
        yield method, stats, blocks


def dev_bucket(name):
    return (
        int(
            hashlib.sha256(
                ("v13-bdd-image-partition-20261130:" + name).encode()
            ).hexdigest(),
            16,
        )
        % 8
    )


def matches(frame, targets, weights):
    """Pair each score-qualified baseline to one non-crowd class target at IoU >= .5."""
    base, abc, score, labels = frame
    points, truth, indices = [], [], []
    for cat in CATEGORIES:
        gt = np.array([r[1:5] for r in targets if r[0] == cat and not r[5]]).reshape(
            -1, 4
        )
        idx = np.flatnonzero((labels == cat) & (score >= 0.25))
        if not len(gt) or not len(idx):
            continue
        idx = idx[np.argsort(-score[idx], kind="stable")]
        ious = coco_mask.iou(xywh(base[idx]), xywh(gt), np.zeros(len(gt), np.uint8))
        used = np.zeros(len(gt), bool)
        for k, det in enumerate(idx):
            vals = np.where(used, -1.0, ious[k])
            j = int(np.argmax(vals))
            if vals[j] >= 0.5:
                used[j] = True
                points.append(base[det] + weights[cat] * (abc[det] - base[det]))
                truth.append(gt[j])
                indices.append(det)
    return (
        np.array(points).reshape(-1, 4),
        np.array(truth).reshape(-1, 4),
        np.array(indices, dtype=int),
    )


def outer_measure(fit_ids, calibration, test, frames, annotations, weights):
    from sklearn.ensemble import HistGradientBoostingRegressor

    def make(names):
        rows = []
        for name in names:
            base, abc, scores, classes = frames[name]
            p, t, ids = matches(frames[name], annotations[name], weights)
            if not len(t):
                continue
            size = np.maximum(1.0, np.tile(p[:, 2:] - p[:, :2], (1, 2)))
            need = np.maximum(0, np.c_[p[:, :2] - t[:, :2], t[:, 2:] - p[:, 2:]])
            count = int(np.sum((scores >= 0.25) & np.isin(classes, list(CATEGORIES))))
            x = np.c_[
                p / np.array([1280, 720, 1280, 720]),
                np.log1p(size[:, :2]),
                scores[ids],
                np.eye(10)[classes[ids]],
                (abc[ids] - base[ids]) / size,
                np.full(len(ids), np.log1p(count)),
            ]
            rows.append((p, t, size, need / size, x, count))
        return rows

    fit = make(fit_ids)
    cal = make(calibration)
    held = make(test)
    xf = np.vstack([z[4] for z in fit])
    yf = np.vstack([z[3] for z in fit])
    models = [
        HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.85,
            max_iter=110,
            max_depth=3,
            l2_regularization=3.0,
            learning_rate=0.05,
            random_state=770 + j,
        ).fit(xf, yf[:, j])
        for j in range(4)
    ]

    def group(n):
        return "one" if n == 1 else "two_to_four" if n < 5 else "five_or_more"

    def quantile(a, level):
        rank = int(np.ceil(level * (len(a) + 1)))
        if rank > len(a):
            raise ValueError("Insufficient calibration images")
        return float(np.partition(a, rank - 1)[rank - 1])

    def edge_scale(rows):
        x = np.vstack([v[4] for v in rows])
        edge = np.column_stack([np.clip(m.predict(x), 0.015, 2.0) for m in models])
        return np.split(edge, np.cumsum([len(v[0]) for v in rows])[:-1])

    cal_edge, held_edge = edge_scale(cal), edge_scale(held)
    specs, metrics = {}, []
    variants = [
        ("global", False, False, 0.90),
        ("by_count", False, True, 0.90),
        ("directional", True, False, 0.90),
        ("directional_buffered", True, False, 0.925),
    ]
    raw_needs = [float(row[3].max()) for row in cal]
    directional_needs = [
        float(np.max(row[3] / edge)) for row, edge in zip(cal, cal_edge)
    ]
    for label, adaptive, grouped, level in variants:
        needs = directional_needs if adaptive else raw_needs
        if grouped:
            qdict = {
                g: quantile(
                    [score for score, z in zip(needs, cal) if group(z[5]) == g], level
                )
                for g in sorted({group(z[5]) for z in cal})
            }
        else:
            qdict = {"all": quantile(needs, level)}
        specs[label] = qdict
        count = objects = area = 0
        for (p, t, size, _, _, n), edge in zip(held, held_edge):
            q = qdict[group(n)] if grouped else qdict["all"]
            pad = q * size * (edge if adaptive else 1.0)
            lo = np.nextafter(p[:, :2] - pad[:, :2], -np.inf)
            hi = np.nextafter(p[:, 2:] + pad[:, 2:], np.inf)
            if adaptive:
                # Physical image bounds are known at inference.
                lo = np.maximum(0, lo)
                hi = np.minimum([1280.0, 720.0], hi)
            count += int(np.all((lo <= t[:, :2]) & (hi >= t[:, 2:])))
            area += float(
                np.sum(np.prod(hi - lo, axis=1) / np.prod(t[:, 2:] - t[:, :2], axis=1))
            )
            objects += len(p)
        metrics.append(
            dict(
                method=label,
                images=len(held),
                covered=count,
                objects=objects,
                area_sum=area,
                coverage=count / len(held),
                mean_area_ratio=area / objects,
            )
        )
    return dict(
        fit_images=len(fit),
        calibration_images=len(cal),
        quantiles=specs,
        metrics=metrics,
    )


def run(archive, cache, out):
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache, "rt") as stream:
        data = json.load(stream)
    frames, detector, frozen, receipt, manifest = read_predictions(archive)
    if data["sha256"] != INPUT_HASHES or set(frames) != set(data["boxes"]):
        raise ValueError("Prediction and annotation inputs disagree")
    dev, test = data["development"], data["test"]
    quarantine = set(frozen["quarantined_image_ids"])
    primary = sorted(set(test) - quarantine)
    if len(primary) != 2498 or len(test) != 2500 or set(dev) & set(test):
        raise ValueError("Unexpected evaluation cohort")
    annotations = data["boxes"]
    tune = sorted(n for n in dev if dev_bucket(n) < 6)
    cal = sorted(set(dev) - set(tune))
    fixed = lambda amount: dict.fromkeys(CATEGORIES, amount)
    targets = prepare_ground_truth(tune, annotations)
    grid = {
        a: measure(tune, frames, annotations, fixed(a), ground_truth=targets)
        for a in GRID
    }
    del targets
    selected = {c: min(GRID, key=lambda a: (-grid[a][c]["ap"], a)) for c in CATEGORIES}
    dump_json(
        out / "policy.json",
        dict(
            tuning_images=len(tune),
            outer_calibration_images=len(cal),
            development_ap=grid,
            selected_fraction=selected,
        ),
    )
    rows = []
    jackknife = []
    for cohort, ids in (("primary", primary), ("sensitivity", sorted(test))):
        policies = (
            ("detector", fixed(0)),
            ("full_abc", fixed(1)),
            ("dev_class_blend", selected),
        )
        for method, stats, blocks in evaluate_policies(
            ids, frames, annotations, policies, with_jackknife=(cohort == "primary")
        ):
            jackknife.extend(dict(method=method, **row) for row in blocks)
            rows.extend(
                dict(
                    cohort=cohort,
                    images=len(ids),
                    method=method,
                    category=CATEGORIES[c],
                    **v,
                )
                for c, v in stats.items()
            )
        print(cohort, flush=True)
    csv_write(out / "ap.csv", rows)
    csv_write(out / "ap_jackknife.csv", jackknife)
    dump_json(
        out / "outer.json",
        outer_measure(tune, cal, primary, frames, annotations, selected),
    )
    dump_json(
        out / "inputs.json",
        dict(
            archive=SOURCE_ARCHIVE,
            sha256=sha(archive),
            members=manifest,
            raw_input_sha256=data["sha256"],
            original_inference_runner_sha256=detector["runner_sha256"],
            original_evaluator_sha256=frozen["source_sha256"],
            quarantine=sorted(quarantine),
            inventory=dict(images=receipt["images"], detections=receipt["detections"]),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "cache", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.archive, args.cache, args.output)
