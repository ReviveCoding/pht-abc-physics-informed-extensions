"""ABC-PDE pilot with analytically integrable finite spectral physics.

The neural network predicts coefficients, not arbitrary collocation values.
For -u'' + mu*u = f on (0,1), all outputs use four sine modes and therefore
satisfy the homogeneous boundary conditions exactly. Continuous L2 quantities
are evaluated by orthogonality. These are certificates for the declared finite
spectral family, not certificates for an unrestricted neural PDE solution.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import quad

from .nn import MLP, Standardizer, mse_loss_grad


MODES = 4
BASE = (np.pi * np.arange(1, MODES + 1)) ** 2
CONFIG = {
    "data_seed": 20261124, "n_labeled_train": 96,
    "n_physics_train": 640, "n_validation": 160,
    "n_test_id": 400, "n_test_shift": 400,
    "train_mu_range": [0.0, 5.0], "shift_mu_range": [5.0, 12.0],
    "forcing_range": [-1.0, 1.0], "coefficient_label_noise_sd": 0.035,
    "hidden_dims": [32, 32], "steps": 1100, "batch_size": 64,
    "learning_rate": 0.002, "physics_loss_weight": 1.0,
    "fixed_envelope_radius_scaled_coeff": 0.12,
    "coordinate_correction_budget": 2,
}


def eigenvalues(mu):
    return np.asarray(mu)[..., None] + BASE


def exact_coefficients(mu, forcing):
    return np.asarray(forcing) / eigenvalues(mu)


def residual_coefficients(coeff, mu, forcing):
    return eigenvalues(mu) * np.asarray(coeff) - np.asarray(forcing)


def continuous_l2_squared(coeff):
    """Exact analytic integral of a finite sine series squared."""
    return 0.5 * np.sum(np.asarray(coeff) ** 2, axis=-1)


def directional_change_certificate(coeff, delta, mu, forcing):
    """Exact adjoint-based change in continuous squared solution error.

    z_j = sin(j*pi*x)/lambda_j.  No reference solution is passed here.
    Floating-point evaluations are checked with tolerances by the test suite;
    this code is not an outward-rounded interval arithmetic implementation.
    """
    residual = residual_coefficients(coeff, mu, forcing)
    return continuous_l2_squared(delta) + np.sum(
        residual * np.asarray(delta) / eigenvalues(mu), axis=-1
    )


def constrained_corrections(coeff, mu, forcing, steps=2,
                            radius_scaled=0.12, policy="adjoint"):
    """One-coordinate proposals inside the ORIGINAL, frozen ABC envelope.

    The envelope is inflated once about the original coefficients.  It is not
    re-centered after an update.  The residual-based comparator ranks by raw
    residual magnitude; the proposed selector ranks actual certified decrease.
    """
    current = np.asarray(coeff, float).copy()
    original = current.copy()
    radius = radius_scaled / BASE
    lower, upper = original - radius, original + radius
    history = []
    for _ in range(steps):
        residual = residual_coefficients(current, mu, forcing)
        raw_delta = -residual / eigenvalues(mu)
        delta = np.clip(current + raw_delta, lower, upper) - current
        component_change = 0.5 * delta ** 2 + residual * delta / eigenvalues(mu)
        if policy == "adjoint":
            index = np.argmin(component_change, axis=1)
        elif policy == "residual":
            eligible = component_change < -1e-16
            index = np.argmax(np.where(eligible, np.abs(residual), -1.0), axis=1)
        else:
            raise ValueError("Unknown correction policy")
        proposal = np.zeros_like(current)
        proposal[np.arange(len(current)), index] = delta[np.arange(len(current)), index]
        bound = directional_change_certificate(current, proposal, mu, forcing)
        accepted = bound < -1e-16
        proposal[~accepted] = 0.0
        before = current.copy()
        current += proposal
        history.append({"before": before, "delta": proposal, "bound": bound,
                        "accepted": accepted, "coordinate": index})
    return current, history, lower, upper


def nonlinear_newton_regression():
    current, truth = 0.1, 1.0
    residual, jacobian = current ** 2 - 1.0, 2.0 * current
    delta = -residual / jacobian
    adjoint = delta / jacobian
    actual_change = (current + delta - truth) ** 2 - (current - truth) ** 2
    naive = delta ** 2 + 2.0 * residual * adjoint
    remainder = (current - truth) ** 2
    corrected = naive + 2.0 * remainder * adjoint
    return {"current": current, "proposal": delta, "updated": current + delta,
            "old_squared_error": (current - truth) ** 2,
            "new_squared_error": (current + delta - truth) ** 2,
            "naive_linear_change": naive, "remainder_corrected_change": corrected,
            "actual_change": actual_change,
            "naive_false_accept": bool(naive < 0 < actual_change),
            "corrected_rejects": bool(corrected > 0)}


def signed_tube_regression():
    """Parabolic counterexample from the design audit, space volume one.

    u_true=1, u=1-t, residual r=(1-t)+(1-t)^3-3. The exact positive adjoint
    solves -z'+[1+3(1-t)^2]z=t with z(1)=0. Quadrature below illustrates the
    bound values; the sign proof uses r>=-3 and z>0, and the signed certificate
    uses the analytic identity, independent of these numerical quadratures.
    """
    def primitive(t):
        return 4*t - 3*t*t + t*t*t
    def z(t):
        value = quad(lambda s: s*np.exp(-primitive(s)), t, 1,
                     epsabs=2e-13, epsrel=2e-13)[0]
        return np.exp(primitive(t)) * value
    iz = quad(z, 0, 1, epsabs=2e-12, epsrel=2e-12)[0]
    irz = quad(lambda t: ((1-t)+(1-t)**3-3)*z(t), 0, 1,
               epsabs=2e-12, epsrel=2e-12)[0]
    irplusz = quad(lambda t: (3*t*t-2*t**3)*z(t), 0, 1,
                   epsabs=2e-12, epsrel=2e-12)[0]
    rows = []
    for alpha in [0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 1.9, 2.0]:
        actual = (alpha*alpha - 2*alpha)/3
        norm_bound = alpha*alpha/3 + 2*alpha*irz + 12*abs(alpha)*iz
        signed = alpha*alpha/3 - 2*alpha/3  # exact signed-tube identity
        rows.append({"alpha": alpha, "actual_change": actual,
                     "norm_only_bound": norm_bound, "signed_tube_bound": signed,
                     "norm_only_accept": norm_bound < -1e-12,
                     "signed_accept": signed < -1e-12})
    return {"rows": rows, "adjoint_integral": iz,
            "quadrature_identity_error": abs(irz + irplusz + 1/3),
            "global_E": 1.0, "global_M": 12.0,
            "signed_error_tube": "[-t, 0]",
            "signed_remainder_tube": "[0, 3*t^2-2*t^3]",
            "analytic_rejection_proof": "For alpha>0, bound >= alpha^2/3+6*alpha*integral(z)>0"}


def _make_data(seed=CONFIG["data_seed"]):
    rng = np.random.default_rng(seed)
    def sample(n, lo, hi):
        mu = rng.uniform(lo, hi, n)
        forcing = rng.uniform(-1, 1, (n, MODES))
        x = np.column_stack([mu, forcing])
        a = exact_coefficients(mu, forcing) * BASE
        return {"x": x, "mu": mu, "f": forcing, "a": a}
    data = {
        "train": sample(CONFIG["n_labeled_train"], 0, 5),
        "physics": sample(CONFIG["n_physics_train"], 0, 5),
        "validation": sample(CONFIG["n_validation"], 0, 5),
        "test_id": sample(CONFIG["n_test_id"], 0, 5),
        "test_shift": sample(CONFIG["n_test_shift"], 5, 12),
    }
    data["train"]["noisy_a"] = data["train"]["a"] + rng.normal(
        0, CONFIG["coefficient_label_noise_sd"], data["train"]["a"].shape)
    return data


def _train(data, seed, physics):
    model = MLP(5, CONFIG["hidden_dims"], MODES, seed)
    scaler = Standardizer.fit(data["train"]["x"])
    x_label = scaler.transform(data["train"]["x"])
    x_physics = scaler.transform(data["physics"]["x"])
    rng = np.random.default_rng(seed + 17)
    losses = []
    start = perf_counter()
    for step in range(CONFIG["steps"]):
        ids = rng.integers(0, len(x_label), CONFIG["batch_size"])
        if physics:
            pids = rng.integers(0, len(x_physics), CONFIG["batch_size"])
            x = np.concatenate([x_label[ids], x_physics[pids]])
            target = data["train"]["noisy_a"][ids]
            factor = eigenvalues(data["physics"]["mu"][pids]) / BASE
            forcing = data["physics"]["f"][pids]
            n = len(ids)
            def objective(out):
                loss_data, grad_data = mse_loss_grad(out[:n], target)
                residual = out[n:] * factor - forcing
                loss_phys = float(np.mean(residual**2))
                grad_phys = 2*residual*factor/residual.size
                return loss_data + loss_phys, np.concatenate([grad_data, grad_phys])
        else:
            x, target = x_label[ids], data["train"]["noisy_a"][ids]
            def objective(out):
                return mse_loss_grad(out, target)
        loss = model.train_batch(x, objective, lr=CONFIG["learning_rate"])
        if step % 100 == 0 or step == CONFIG["steps"]-1:
            losses.append({"step": step, "training_loss": loss})
    elapsed = perf_counter()-start
    return model, scaler, losses, elapsed


def _metrics(coeff, split):
    truth = exact_coefficients(split["mu"], split["f"])
    error = continuous_l2_squared(coeff-truth)
    residual = continuous_l2_squared(residual_coefficients(coeff, split["mu"], split["f"]))
    return {"mean_continuous_l2_squared_error": float(error.mean()),
            "mean_continuous_l2_error": float(np.sqrt(error).mean()),
            "mean_continuous_residual_l2_squared": float(residual.mean())}


def run_experiment(output_dir: Path, seeds: list[int]) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_all = perf_counter()
    data = _make_data()
    np.savez_compressed(output_dir/"pde_dataset.npz", **{
        f"{name}_{key}": value for name, split in data.items() for key,value in split.items()})
    records, raw, all_losses = [], [], []
    checks = {"certificate_max_abs_discrepancy": 0.0, "accepted_error_increases": 0,
              "envelope_violations": 0, "boundary_error_analytic": 0.0}
    for seed in seeds:
        for name, physics in [("data_only_nn", False), ("physics_informed_nn", True)]:
            model, scaler, losses, train_time = _train(data, seed, physics)
            model.save(output_dir/f"pde_{name}_seed{seed}.npz")
            np.savez_compressed(output_dir/f"pde_{name}_scaler_seed{seed}.npz",
                                mean=scaler.mean, scale=scaler.scale)
            all_losses.extend(dict(seed=seed, model=name, **r) for r in losses)
            val_coeff = model.predict(scaler.transform(data["validation"]["x"]))/BASE
            for split_name in ["test_id", "test_shift"]:
                split = data[split_name]
                t0=perf_counter()
                coeff = model.predict(scaler.transform(split["x"]))/BASE
                infer_time=perf_counter()-t0
                reference = exact_coefficients(split["mu"], split["f"])
                base_record = {"seed": seed,"model":name,"split":split_name,
                               "n":len(coeff),"training_seconds":train_time,
                               "batch_inference_seconds":infer_time,
                               "parameter_count":model.parameter_count,
                               "validation_l2_squared_error":_metrics(val_coeff,data["validation"])["mean_continuous_l2_squared_error"]}
                variants = [("uncorrected",coeff,0.0)]
                for policy in ["residual", "adjoint"]:
                    t0=perf_counter()
                    corrected,hist,lo,hi=constrained_corrections(
                        coeff,split["mu"],split["f"],policy=policy,
                        radius_scaled=CONFIG["fixed_envelope_radius_scaled_coeff"],
                        steps=CONFIG["coordinate_correction_budget"])
                    correct_time=perf_counter()-t0
                    for event in hist:
                        actual=continuous_l2_squared(event["before"]+event["delta"]-reference)-continuous_l2_squared(event["before"]-reference)
                        checked=event["accepted"]
                        if checked.any():
                            checks["certificate_max_abs_discrepancy"]=max(checks["certificate_max_abs_discrepancy"],float(np.max(np.abs(actual[checked]-event["bound"][checked]))))
                        checks["accepted_error_increases"]+=int(np.sum(actual>1e-12))
                    checks["envelope_violations"]+=int(np.sum((corrected<lo-1e-12)|(corrected>hi+1e-12)))
                    variants.append((f"abc_{policy}_2_steps",corrected,correct_time))
                t0=perf_counter()
                direct=split["f"]/eigenvalues(split["mu"])
                direct_time=perf_counter()-t0
                variants.append(("direct_spectral_solve",direct,direct_time))
                for variant,prediction,correction_seconds in variants:
                    cost_record=base_record.copy()
                    if variant=="direct_spectral_solve":
                        # This reference requires no neural training or inference.
                        cost_record.update(training_seconds=0.0,batch_inference_seconds=0.0,
                                           parameter_count=0,validation_l2_squared_error=0.0)
                    records.append(dict(cost_record,variant=variant,correction_seconds=correction_seconds,
                                        total_batch_evaluation_seconds=cost_record["batch_inference_seconds"]+correction_seconds,
                                        **_metrics(prediction,split)))
                    squared=continuous_l2_squared(prediction-reference)
                    for i,err in enumerate(squared):
                        raw.append({"seed":seed,"model":name,"split":split_name,"variant":variant,
                                    "sample":i,"squared_l2_error":float(err),
                                    **{f"pred_c{j+1}":float(prediction[i,j]) for j in range(MODES)},
                                    **{f"true_c{j+1}":float(reference[i,j]) for j in range(MODES)}})
    for path,rows in [(output_dir/"pde_metrics.csv",records),(output_dir/"pde_predictions.csv",raw),
                      (output_dir/"pde_training_curves.csv",all_losses)]:
        with path.open("w",newline="") as fh:
            writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    aggregates=[]
    for model in ["data_only_nn","physics_informed_nn"]:
        for split in ["test_id","test_shift"]:
            for variant in ["uncorrected","abc_residual_2_steps","abc_adjoint_2_steps","direct_spectral_solve"]:
                rs=[r for r in records if (r["model"],r["split"],r["variant"])==(model,split,variant)]
                vals=np.asarray([r["mean_continuous_l2_squared_error"] for r in rs])
                aggregates.append({"model":model,"split":split,"variant":variant,
                                   "mean_squared_l2_error":float(vals.mean()),
                                   "seed_sd_squared_l2_error":float(vals.std(ddof=1)) if len(vals)>1 else 0.0,
                                   "mean_correction_seconds_per_batch":float(np.mean([r["correction_seconds"] for r in rs]))})
    result={"module":"pde","status":"completed","scope":"synthetic finite spectral family; learned coefficient NN; analytic continuous identities",
            "config":CONFIG,"seeds":list(seeds),"aggregates":aggregates,"checks":checks,
            "nonlinear_newton":nonlinear_newton_regression(),"nonlinear_signed_tube":signed_tube_regression(),
            "elapsed_seconds":perf_counter()-start_all,
            "limitations":["No real PDE dataset or arbitrary-domain PINN certification.",
                           "Spectral operator is diagonal; direct solve is a deliberately strong cheap reference.",
                           "The correction certificate is an analytic real-arithmetic identity evaluated in floating point, not a machine-checked interval proof.",
                           "The original feasible envelope is frozen; exact truth can lie outside it.",
                           "Three initialization seeds do not establish broad generalization or novelty."]}
    (output_dir/"pde_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=Path("results"));parser.add_argument("--seeds",nargs="+",type=int,default=[11,29,47])
    args=parser.parse_args();print(json.dumps(run_experiment(args.output,args.seeds),indent=2,allow_nan=False))
