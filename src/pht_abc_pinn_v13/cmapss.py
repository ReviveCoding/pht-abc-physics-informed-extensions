"""Paired operating-condition axis audit on the four C-MAPSS endpoint sets."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from pht_abc_pinn_v13 import cmapss_reference as ref

CONDITIONS = ("clean", "noisy", "missing", "short", "opshift")
METHODS = ("hgb", "lstm", "gru", "pht_proxy")
SEEDS = tuple(range(1201, 1231))
INPUT_SHA256 = {
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
}


def perturb(history, condition, unit, rng, historical_axis=False):
    """Apply identical endpoint and feature semantics to development and test."""
    n = len(history)
    cut = min(max(4, n // 4), 20) if condition == "short" and n > 20 else 0
    retained = history[: n - cut]
    window = ref.pad(retained).copy()
    if condition == "noisy":
        window += rng.normal(0, 0.15, window.shape).astype(window.dtype)
    elif condition == "missing":
        sensor = np.arange(3, window.shape[1])
        window[:, sensor[(sensor - 3 + unit - 1) % 4 == 0]] = 0
    elif condition == "opshift":
        if historical_axis:
            window[:3, :] += 1.5
        else:
            window[:, :3] += 1.5
    elif condition not in ("clean", "short"):
        raise ValueError(condition)
    return window, cut, len(retained) / max(ref.SEQ, n)


def endpoints(frame, features, units, rul=None):
    records = []
    for unit, group in frame.groupby("unit", sort=True):
        if unit not in units:
            continue
        series = group.sort_values("cycle")[features].to_numpy(np.float32)
        if rul is None:
            for end in np.unique(
                np.maximum(
                    1, (len(series) * np.array([0.3, 0.45, 0.6, 0.75, 0.9])).astype(int)
                )
            ):
                records.append((int(unit), series[:end], len(series) - end))
        else:
            records.append((int(unit), series, float(rul[int(unit) - 1])))
    return records


def evaluate_cells(records, predict, seed, *, historical=False):
    cells = {}
    for i, condition in enumerate(CONDITIONS):
        rng = np.random.default_rng(seed + i)
        features, outcome, prefix, units = [], [], [], []
        for unit, history, remaining in records:
            window, cut, ratio = perturb(history, condition, unit, rng, historical)
            features.append(window)
            outcome.append(min(ref.CAP, remaining + cut))
            prefix.append(ratio)
            units.append(unit)
        x = np.asarray(features)
        cells[condition] = dict(
            y=np.array(outcome),
            units=np.array(units),
            d=ref.diag(x, np.array(prefix)),
            p=predict(x),
        )
    return cells


def router(cells):
    specialists = {
        c: min(METHODS, key=lambda m: ref.rmse(v["y"], v["p"][m]))
        for c, v in cells.items()
    }
    ds = {k: v["d"] for k, v in cells.items()}
    thresholds = {
        key: ref.threshold_mid(ds["clean"][:, j], ds[c][:, j], direction)
        for key, c, j, direction in (
            ("missing", "missing", 1, "high"),
            ("noise", "noisy", 0, "high"),
            ("short", "short", 2, "low"),
            ("op", "opshift", 3, "high"),
        )
    }
    return specialists, thresholds


def calibrated_specialists(cells, specs, thresholds):
    """Guard each predicted route using paired engine-level validation MSE."""
    guarded = {c: "hgb" for c in CONDITIONS}
    for route, candidate in specs.items():
        if candidate == "hgb":
            continue
        differences = {}
        for cell in cells.values():
            p, y = cell["p"], cell["y"]
            _, routes = ref.gate_predict(p, cell["d"], specs, thresholds)
            for unit, diff in zip(
                cell["units"][routes == route],
                ((p[candidate] - y) ** 2 - (p["hgb"] - y) ** 2)[routes == route],
            ):
                differences.setdefault(int(unit), []).append(float(diff))
        per_engine = np.array([np.mean(v) for v in differences.values()])
        # Minimum support and one-sided, multiplicity-adjusted t upper bound.
        if len(per_engine) >= 8:
            from scipy.stats import t

            upper = per_engine.mean() + t.ppf(
                0.99, len(per_engine) - 1
            ) * per_engine.std(ddof=1) / np.sqrt(len(per_engine))
            if upper < 0:
                guarded[route] = candidate
    return guarded


def run_one(data, fd, seed):
    ref.seed_all(seed)
    tr, te, rul = ref.read_subset(data, fd)
    train, dev = ref.split_units(tr, seed + int(fd[-1]))
    ordered = np.random.default_rng(seed + 19).permutation(sorted(dev))
    fit, cal = set(ordered[::2]), set(ordered[1::2])
    features, scaler = ref.prep(tr, train)

    def scaled(frame):
        frame = frame.copy()
        frame[features] = scaler.transform(frame[features].astype(float))
        return frame

    tr, te = scaled(tr), scaled(te)
    x, y, h, _ = ref.train_samples(tr, features, train, seed=seed)
    xd, yd, hd, _ = ref.train_samples(
        tr, features, fit, stride=4, maxn=1200, seed=seed + 9
    )
    hgb = HistGradientBoostingRegressor(
        max_iter=160,
        max_leaf_nodes=15,
        l2_regularization=2.0,
        learning_rate=0.05,
        random_state=seed,
    ).fit(ref.tab(x), y)
    lstm = ref.fit_rnn("lstm", x, y, xd, yd, seed + 1)
    gru = ref.fit_rnn("gru", x, y, xd, yd, seed + 2)
    proxy = ref.fit_pht_proxy(x, h, y, xd, hd, seed + 3)

    def predict(z):
        return dict(
            hgb=np.maximum(0, hgb.predict(ref.tab(z))),
            lstm=ref.pred_rnn(lstm, z),
            gru=ref.pred_rnn(gru, z),
            pht_proxy=ref.pred_proxy(proxy, z),
        )

    development = endpoints(tr, features, fit)
    cells = evaluate_cells(development, predict, seed + 100)
    old = dict(cells)
    # Reuse every development cell except the audited axis.
    legacy = evaluate_cells(development, predict, seed + 100, historical=True)
    old["opshift"] = legacy["opshift"]
    spec, threshold = router(cells)
    old_spec, old_threshold = router(old)
    guarded = calibrated_specialists(
        evaluate_cells(endpoints(tr, features, cal), predict, seed + 250),
        spec,
        threshold,
    )
    test = evaluate_cells(
        endpoints(te, features, set(te.unit.unique()), rul), predict, seed + 500
    )
    measurements = []
    for c, cell in test.items():
        predictions, y = cell["p"], cell["y"]
        for method, settings in (
            ("legacy_axis", (old_spec, old_threshold)),
            ("corrected", (spec, threshold)),
            ("guarded", (guarded, threshold)),
        ):
            predictions[method], _ = ref.gate_predict(predictions, cell["d"], *settings)
        for method, p in predictions.items():
            delta = np.asarray(p, dtype=float) - y
            measurements.append(
                dict(
                    condition=c,
                    method=method,
                    n=len(y),
                    sse=float(delta @ delta),
                    sae=float(abs(delta).sum()),
                    different_from_hgb=int(np.sum(p != predictions["hgb"])),
                )
            )
    return dict(
        subset=fd,
        seed=seed,
        train_units=len(train),
        development_units=len(fit),
        calibration_units=len(cal),
        test_units=len(rul),
        specialists=spec,
        legacy_specialists=old_spec,
        guarded_specialists=guarded,
        thresholds=threshold,
        legacy_thresholds=old_threshold,
        measurements=measurements,
    )


def execute(job):
    data, out, fd, seed = job
    result = run_one(data, fd, seed)
    dst = out / f"{fd}_{seed}.json"
    temp = dst.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    os.replace(temp, dst)
    return fd, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide a positive worker count and distinct training seeds")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for fd in ref.FDS
        for p in [args.data / f"{k}_{fd}.txt" for k in ("train", "test", "RUL")]
    }
    if manifest != INPUT_SHA256:
        raise ValueError("Source files differ from the audited C-MAPSS release")
    (args.output / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(args.data, args.output, fd, seed) for seed in args.seeds for fd in ref.FDS]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for future in as_completed([executor.submit(execute, j) for j in jobs]):
            print(*future.result(), flush=True)


if __name__ == "__main__":
    main()
