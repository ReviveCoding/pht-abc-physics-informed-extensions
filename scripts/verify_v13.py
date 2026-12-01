"""Verify the released experimental grids and recompute the published summaries."""

import argparse
from hashlib import sha1, sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "selected_results/v13"


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def grid(df, columns, levels):
    expected = set(product(*levels))
    observed = set(df[columns].itertuples(index=False, name=None))
    check(
        len(df) == len(expected) and observed == expected,
        f"Incomplete or duplicate grid in {columns}",
    )
    check(
        np.isfinite(df.select_dtypes(include="number")).all().all(), "Non-finite metric"
    )


def paired(values, left, right):
    delta = (values[left] - values[right]).to_numpy()
    margin = t.ppf(0.975, len(delta) - 1) * np.std(delta, ddof=1) / np.sqrt(len(delta))
    return {
        "difference": float(delta.mean()),
        "ci95": [float(delta.mean() - margin), float(delta.mean() + margin)],
        "units": len(delta),
        "lower_on_units": int((delta < 0).sum()),
    }


def pht():
    df = pd.read_csv(DATA / "pht/metrics.csv")
    cond = (
        "id",
        "noisy",
        "missing",
        "short_history",
        "missing_noisy",
        "heldout_load",
        "heldout_noisy",
        "future_load_shift",
    )
    methods = ("tri_regime", "regret_gate", "risk_veto")
    grid(df, ["seed", "condition", "method"], [range(3101, 3131), cond, methods])
    check(
        (df.n == 160).all()
        and (df.harmful <= df.switches).all()
        and (df.switches <= df.n).all(),
        "PHT decision counts",
    )
    check(
        (df[df.condition.isin(cond[-3:])].switches == 0).all()
        and df.shield_switches.sum() == 0,
        "PHT hard shield",
    )
    df["rmse"] = np.sqrt(df.sse / df.n)
    mean = df.groupby(["seed", "method"]).rmse.mean().unstack()
    totals = df.groupby("method")[["n", "switches", "harmful"]].sum()
    return dict(
        macro_rmse=mean.mean().to_dict(),
        counts=totals.to_dict("index"),
        by_condition=df.groupby(["condition", "method"])
        .rmse.mean()
        .unstack()
        .to_dict("index"),
        veto_minus_regret=paired(mean, "risk_veto", "regret_gate"),
    )


def cmapss():
    fds = tuple(f"FD00{i}" for i in range(1, 5))
    cond = ("clean", "noisy", "missing", "short", "opshift")
    methods = ("legacy_axis", "corrected", "guarded", "hgb", "lstm", "gru", "pht_proxy")
    engines = dict(FD001=100, FD002=259, FD003=100, FD004=248)
    rows = []
    for path in sorted((DATA / "cmapss").glob("FD*.json")):
        doc = read(path)
        sub, seed = doc["subset"], doc["seed"]
        check(
            path.stem == f"{sub}_{seed}" and doc["test_units"] == engines[sub],
            "C-MAPSS unit identity",
        )
        for m in doc["measurements"]:
            check(
                m["n"] == engines[sub]
                and m["sse"] >= 0
                and 0 <= m["different_from_hgb"] <= m["n"],
                "C-MAPSS counts",
            )
            rows.append(dict(subset=sub, seed=seed, **m))
    d = pd.DataFrame(rows)
    grid(
        d,
        ["subset", "seed", "condition", "method"],
        [fds, range(1201, 1231), cond, methods],
    )
    d["rmse"] = np.sqrt(d.sse / d.n)
    mean = d.groupby(["seed", "method"]).rmse.mean().unstack()
    old = read(DATA / "cmapss/archived_comparison.json")
    source = (ROOT / "src/pht_abc_pinn_v13/cmapss_reference.py").read_bytes()
    check(
        sha1(f"blob {len(source)}\0".encode() + source).hexdigest()
        == old["source_git_blob"],
        "Archived Git source blob mismatch",
    )
    oldrows = pd.DataFrame(old["extracted_metrics"])
    grid(
        oldrows,
        ["dataset", "seed", "condition", "method"],
        [fds, [1201, 1202, 1203], cond, ["multi_axis_gate", "hgb"]],
    )
    return dict(
        training_seeds=30,
        model_fits_by_subset_seed=120,
        official_test_engines=sum(engines.values()),
        endpoints=engines,
        macro_rmse=mean.mean().to_dict(),
        guard_minus_hgb=paired(mean, "guarded", "hgb"),
        corrected_minus_legacy=paired(mean, "corrected", "legacy_axis"),
        by_subset=d.groupby(["subset", "method"])
        .rmse.mean()
        .unstack()
        .to_dict("index"),
        by_condition=d.groupby(["condition", "method"])
        .rmse.mean()
        .unstack()
        .to_dict("index"),
        historical_three_seed_rmse=oldrows.groupby("method").rmse.mean().to_dict(),
    )


def vision():
    regimes = ("id", "detection_range_shift", "geometry_bias", "joint_shift")
    n = pd.read_csv(DATA / "vision/nms.csv")
    grid(
        n,
        ["regime", "seed", "method"],
        [regimes, range(3301, 3331), ["id_residual", "abc", "separate_shift_fit"]],
    )
    check((n.scenes == 80).all(), "Scene count")
    n["nms_loss"] = n.loss_sum / n.scenes
    j = n[n.regime == "joint_shift"].pivot(
        index="seed", columns="method", values="nms_loss"
    )
    v = pd.read_csv(DATA / "vision/regions.csv")
    grid(
        v,
        ["regime", "seed", "scale", "calibration"],
        [
            regimes,
            range(3301, 3331),
            ["relative", "edge_quantile"],
            ["marginal_only", "includes_joint"],
        ],
    )
    check(
        (v.scenes == 80).all()
        and (v.objects == 240).all()
        and (v.covered <= v.scenes).all(),
        "Scene region counts",
    )
    regions = (
        v[v.regime == "joint_shift"]
        .groupby(["scale", "calibration"])[["covered", "scenes", "area_sum", "objects"]]
        .sum()
    )
    o = pd.read_csv(DATA / "outer/regions.csv")
    cfg = read(DATA / "outer/policy.json")
    grid(o, ["seed", "method"], [range(4301, 4331), cfg["quantiles"]])
    check(
        (o.scenes == 80).all()
        and (o.objects == 240).all()
        and (o.covered <= o.scenes).all(),
        "Joint confirmation counts",
    )
    chosen = o[o.method == cfg["selected"]].sum(numeric_only=True)

    def region(z):
        return dict(
            coverage=float(z.covered / z.scenes),
            area=float(z.area_sum / z.objects),
            covered=int(z.covered),
            scenes=int(z.scenes),
        )

    return dict(
        nms=n.groupby(["regime", "method"]).nms_loss.mean().unstack().to_dict("index"),
        joint_loss_difference=paired(j, "separate_shift_fit", "id_residual"),
        heldout_regions={f"{a}/{b}": region(z) for (a, b), z in regions.iterrows()},
        target_calibrated=dict(method=cfg["selected"], **region(chosen)),
    )


def pde(folder="pde"):
    df = pd.read_csv(DATA / folder / "requests.csv")
    methods = ["cold", "learned_router", "warm", "residual_router"]
    tols = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12]
    for c, num in (
        ("id", 1),
        ("shift", 1),
        ("random_field", 1),
        ("sequential_path", 2),
    ):
        grid(
            df[df.condition == c],
            ["seed", "case", "tolerance", "rep", "method"],
            [range(3201, 3211), range(num), tols, range(3), methods],
        )
    check(
        len(df) == 4800
        and (df.online_ns > 0).all()
        and (df.qoi_error <= df.bound + 1e-12).all()
        and (df.bound <= df.tolerance).all(),
        "PDE certificates",
    )
    per = (
        df.groupby(
            ["seed", "condition", "case", "tolerance", "method"]
        ).online_ns.median()
        / 1e6
    )
    m = per.groupby(["seed", "method"]).mean().unstack()
    return dict(
        online_requests=len(df),
        unique_case_tolerances=len(per) // len(methods),
        certified=len(df),
        bound_violations=0,
        mean_median_ms=m.mean().to_dict(),
        linear_fallbacks=int(df.linear_fallbacks.sum()),
        cold_restarts=int(df.cold_restart.sum()),
        warm_minus_cold_ms=paired(m, "warm", "cold"),
        by_tolerance_ms=per.groupby(["tolerance", "method"])
        .mean()
        .unstack()
        .to_dict("index"),
    )


def bdd():
    cats = ["person", "bike", "car", "motor", "bus", "truck", "traffic light"]
    methods = ["detector", "full_abc", "dev_class_blend"]
    d = pd.read_csv(DATA / "bdd/ap.csv")
    grid(
        d, ["cohort", "category", "method"], [["primary", "sensitivity"], cats, methods]
    )
    check(
        (d[d.cohort == "primary"].images == 2498).all()
        and (d[d.cohort == "sensitivity"].images == 2500).all(),
        "BDD cohorts",
    )
    averages = d.groupby(["cohort", "method"])[["ap", "ap50", "ap75"]].mean()
    jack = pd.read_csv(DATA / "bdd/ap_jackknife.csv")
    grid(jack, ["group", "category", "method"], [range(20), cats, methods])
    means = jack.groupby(["group", "method"]).ap.mean().unstack()
    comparisons = {}
    for policy in methods[1:]:
        dif = means[policy] - means["detector"]
        se = np.sqrt((len(dif) - 1) / len(dif) * ((dif - dif.mean()) ** 2).sum())
        delta = (
            averages.loc[("primary", policy), "ap"]
            - averages.loc[("primary", "detector"), "ap"]
        )
        hw = t.ppf(0.975, len(dif) - 1) * se
        comparisons[policy] = dict(
            difference=float(delta), ci95=[float(delta - hw), float(delta + hw)]
        )
    inv = read(DATA / "bdd/inputs.json")
    for p in (DATA / "bdd/original").iterdir():
        check(
            sha256(p.read_bytes()).hexdigest() == inv["members"][p.name],
            "Frozen archive metadata mismatch",
        )
    receipt = read(DATA / "bdd/original/inference_receipt.json")
    check(
        sum(v["images"] for v in receipt["shards"]) == 5000
        and sum(v["detections"] for v in receipt["shards"]) == 1034180,
        "BDD shards",
    )
    for shard in receipt["shards"]:
        check(
            shard["prediction_sha256"] == inv["members"][shard["prediction_file"]],
            "Prediction digest",
        )
    policy = read(DATA / "bdd/policy.json")
    for c, amount in policy["selected_fraction"].items():
        best = min(
            policy["development_ap"],
            key=lambda a: (-policy["development_ap"][a][c]["ap"], float(a)),
        )
        check(float(best) == amount, "BDD policy selection")
    outer = read(DATA / "bdd/outer.json")
    for m in outer["metrics"]:
        check(
            np.isclose(m["coverage"], m["covered"] / m["images"])
            and np.isclose(m["mean_area_ratio"], m["area_sum"] / m["objects"]),
            "Real region summary",
        )
    return dict(
        primary=averages.loc["primary"].to_dict("index"),
        sensitivity=averages.loc["sensitivity"].to_dict("index"),
        primary_deltas=comparisons,
        outer=outer["metrics"],
        inventory=inv["inventory"],
        primary_gt=int(
            d[(d.cohort == "primary") & (d.method == "detector")]["gt"].sum()
        ),
        primary_images=2498,
    )


def stable(value):
    if isinstance(value, dict):
        return {str(k): stable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return round(value, 9) if isinstance(value, float) else value


def text_digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def replay_index(folder):
    paths = {
        "pht": ["metrics.csv", "policy.json"],
        "vision": ["nms.csv", "regions.csv", "policy.json"],
        "outer": ["regions.csv", "policy.json"],
        "bdd": [
            "ap.csv",
            "ap_jackknife.csv",
            "outer.json",
            "policy.json",
            "inputs.json",
        ],
        "cmapss": ["inputs.json"]
        + [f"FD00{fd}_{seed}.json" for fd in range(1, 5) for seed in range(1201, 1231)],
    }
    result = {}
    for track, names in paths.items():
        manifest = "".join(
            f"{text_digest(folder / track / name)}  {name}\n" for name in sorted(names)
        )
        result[track] = {
            "files": len(names),
            "file_list_sha256": sha256(manifest.encode()).hexdigest(),
        }
    return result


def verify_replay(args):
    ref = replay_index(DATA)
    source = ROOT / "src/pht_abc_pinn_v13"
    programs = {
        p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(source.glob("*.py"))
    }
    path = DATA / "verification.json"
    if args.replay is not None:
        check(replay_index(args.replay) == ref, "Deterministic replay digest mismatch")
        # Wall times and the time-trained router can vary. Validate the fresh execution on the same grid.
        pde(args.replay.resolve() / "pde")
    if args.write and args.replay is not None:
        record = {
            "deterministic_replay": ref,
            "total_files": sum(row["files"] for row in ref.values()),
            "source_sha256": programs,
            "pde_validation": "Both recorded executions have 4,800 valid certificates on the identical case grid.",
        }
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    else:
        record = read(path)
        check(
            ref == record["deterministic_replay"]
            and programs == record["source_sha256"],
            "Replay or source receipts disagree",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--replay",
        type=Path,
        help="Compare a fresh full execution with the released measurements",
    )
    args = parser.parse_args()
    verify_replay(args)
    result = stable(
        dict(
            pht=pht(),
            cmapss=cmapss(),
            vision=vision(),
            pde=pde(),
            pde_repeat=pde("pde/repeat"),
            bdd=bdd(),
        )
    )
    path = DATA / "summary.json"
    if args.write:
        path.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    else:
        check(
            result == read(path), "Released summary differs from the row-level evidence"
        )
    print(
        "Verified PHT, C-MAPSS, joint shift, synthetic and real outer regions, PDE, and BDD AP."
    )


if __name__ == "__main__":
    main()
