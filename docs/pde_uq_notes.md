# ABC-PDE and ABC-UQ: implementation and initial experiments

## Scope and reproducibility

This pilot implements two auditable mechanisms from the design discussion. It is a synthetic mechanism study, not a reproduction of an existing unpublished ABC implementation. PDE includes actual neural training. UQ implements the frozen-score calibration and observation planner with a known survival model; it does not train a survival neural network.

The executable modules are `pht_abc_pinn/pde.py` and `pht_abc_pinn/uq.py`. Each exposes `run_experiment(output_dir, seeds)`. The initial runs use seeds 11, 29, and 47, NumPy/SciPy, and one BLAS thread. `tests/test_pde_uq.py` contains 14 mathematical and contract regression tests. The experiment configurations are fixed in the modules and saved in their summaries. Neither test errors nor test lifetimes are used to choose a model, hyperparameter, or observation action.

Commands from the project directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pht_abc_pinn.pde --output results --seeds 11 29 47
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pht_abc_pinn.uq --output results --seeds 11 29 47
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_pde_uq.py' -v
```

## ABC-PDE

### Declared continuous problem

The problem is

\[
-u''+\mu u=f,\quad x\in(0,1),\quad u(0)=u(1)=0,
\]

with four sine modes. Writing \(u=\sum_j c_j\sin(j\pi x)\), \(f=\sum_j f_j\sin(j\pi x)\), and \(\lambda_j=(j\pi)^2+\mu\), the exact solution is \(c_j=f_j/\lambda_j\). The network takes \((\mu,f_1,\ldots,f_4)\) and predicts scaled coefficients \(a_j=(j\pi)^2c_j\). Every prediction and correction therefore satisfies the boundary conditions analytically.

A 5-32-32-4 tanh MLP is trained for 1,100 Adam steps on 96 noisy labeled parameter examples. The physics model additionally receives residual loss on 640 unlabeled parameter/forcing examples. The label noise standard deviation is 0.035 in scaled coefficient units. Both models have the same architecture and labeled set. Training \(\mu\) lies in [0,5]; there are 400 independent in-distribution test examples and 400 shifted examples with \(\mu\in[5,12]\). The three seeds change initialization and minibatch draws; the train/test split is fixed, so seed dispersion is not a confidence interval over possible datasets.

Physics residual loss is computed from the exact finite-basis differential operator. No sampled spatial maximum is promoted into a continuous certificate. Analytic orthogonality gives

\[
\|v\|_{L^2(0,1)}^2=\tfrac12\sum_j v_j^2.
\]

The code evaluates this identity in floating point. It does not implement outward-rounded interval arithmetic.

### Directional certificate and frozen feasibility

The residual coefficients are \(r_j=\lambda_jc_j-f_j\). For any feasible update \(d\), the directional adjoint identity gives

\[
\|u+d-u_{\mathrm{true}}\|^2-\|u-u_{\mathrm{true}}\|^2
=\tfrac12\sum_jd_j^2+\sum_jr_jd_j/\lambda_j.
\]

The certificate function receives the current coefficients, proposal, parameter, and forcing. It does not receive the exact solution. The exact solution is used only by the evaluator to verify the identity. In this diagonal family, evaluating the directional identity is as easy as applying the known inverse eigenvalues; the pilot does not establish a computational advantage over solving the PDE.

The feasible interval is inflated once around the original network prediction: \(c_j\pm0.12/(j\pi)^2\). It remains fixed across updates. A two-step budget permits one coordinate correction per step. The adjoint policy selects the coordinate with the most negative certified error change. The comparator ranks eligible coordinates by raw residual magnitude. Both retain the zero update whenever no negative change is available. The envelope can exclude the true solution, especially under shift, so feasibility and monotonicity do not imply recovery of the exact solution.

### Initial measured errors

Entries below are means of continuous squared \(L^2\) error over the three initialization seeds. Full seed rows and continuous residual errors are in `results/pde_metrics.csv`; per-example predictions and references are in `results/pde_predictions.csv`.

| Learner and correction | In distribution | Shifted parameter |
|---|---:|---:|
| Data-only NN | 1.10445e-5 | 7.53614e-5 |
| Data-only NN, residual ranking | 1.22107e-6 | 2.41488e-5 |
| Data-only NN, adjoint ranking | 4.48099e-7 | 1.54942e-5 |
| Physics-informed NN | 2.95223e-6 | 3.39810e-5 |
| Physics-informed NN, residual ranking | 4.02349e-7 | 8.42932e-6 |
| Physics-informed NN, adjoint ranking | 4.83142e-8 | 3.91087e-6 |
| Direct spectral solve | 0 | 0 |

The largest certificate-versus-actual-change discrepancy was 2.17e-19. There were zero accepted error increases and zero envelope violations. The direct spectral solver was exact and faster than the neural correction path in this family. Timings are saved per seed and batch, including training, network inference, correction, and total evaluation time. Direct solver rows are explicitly charged zero network training and inference cost. These short timings are descriptive measurements on the execution host, not a broad hardware benchmark.

Physics loss and directional ranking help on this constructed problem. The experiment does not establish superiority to traditional numerical solvers, arbitrary-domain continuous verification, nonlinear PDE training, or first-ever algorithmic novelty. Continuous neural residual verification already has dedicated literature, including Eiras et al. (2024), and systematic solver comparisons make the conventional-solver baseline necessary [1,2].

### Nonlinear regression checks

For \(F(u)=u^2-1\), the point \(u=0.1\) gives Newton proposal \(d=4.95\), moving to 5.05. Squared error to the positive root increases from 0.81 to 16.4025. Omitting the nonlinear remainder predicts a change of -24.5025 and falsely approves the update. Including the exact remainder gives +15.5925 and rejects it. This regression demonstrates a failure of the naive linear acceptance formula; it is not a general nonlinear certification procedure.

For the parabolic constructed example

\[
u_t-\kappa\Delta u+u+u^3=2,
\quad u_{\mathrm{true}}=1,\quad u=1-t,\quad d_\alpha=\alpha t,
\]

spatially constant solutions have the same initial condition and periodic or homogeneous Neumann spatial conditions. The true change on unit time and space volume is \((\alpha^2-2\alpha)/3\). A norm-only remainder bound using \(E=1,M=12\) rejects every useful \(0<\alpha<2\). The signed error tube \(e\in[-t,0]\) implies \(0\le R\le3t^2-2t^3\). Positivity of the exact terminal-value adjoint then yields the sharp signed bound and accepts all six useful tested values. At \(\alpha=1\), the true and signed changes are -1/3 while the norm-only bound is approximately +1.76761. The code integrates the adjoint for numerical illustration and tests its identity; the sign and continuous conclusions come from the explicit analytic construction, not a sampled sign maximum.

### PDE artifacts

`pde_dataset.npz` contains all declared train, physics, validation, and test arrays. The `pde_*_seed*.npz` and scaler files contain the trained networks and training-only standardizers. `pde_training_curves.csv` records optimization losses. `pde_summary.json` contains configuration, seed aggregates, nonlinear regression outcomes, checks, and elapsed time.

## ABC-UQ

### Frozen score and finite-sample target

For a fixed prediction origin, predictor, cohort, and positive scale, define

\[
S_i=\max\{(L_0(X_i)-R_i)/s(X_i),0\}.
\]

At a failure, \(R_i\) is observed exactly. For a censored unit, observed follow-up \(C_i\le R_i\) gives

\[
U_i=\max\{(L_0(X_i)-C_i)/s(X_i),0\}\ge S_i.
\]

With \(n=39\), \(\alpha=0.1\), and \(k=\lceil(n+1)(1-\alpha)\rceil=36\), the algorithm takes the kth order statistic of the upper scores. If \(k>n\), it returns positive infinity and reports that convention as a JSON flag, not an invalid JSON Infinity literal. The lower predictive bound is \(L_0(x)-s(x)Q\).

Coordinatewise dominance implies \(Q(U)\ge Q(S)\) along every passive observation path. Consequently, the event that the full-score bound covers the test lifetime is contained in the observed-score coverage event, even after adaptive observation and stopping. Exchangeable continuous full scores give marginal reference coverage \(k/(n+1)=0.9\). The statement concerns a frozen test prediction origin and score function; it does not justify changing the origin, predictor, scoring rule, cohort, or target to residual lifetime conditional on subsequent test survival. Related survival conformal methods have their own censoring assumptions and constructions [3]; this pilot tests the explicitly stated upper-score pathwise argument.

`FrozenScore` copies and locks its arrays, validates finite positive scales, and hashes predictor version, score version, origin, cohort, and numerical score parameters. The reveal oracle rejects changed predictor version, changed score version, origin, or cohort before spending budget. Tests cover these rejection paths. The observation planner receives only `ObservationState`, which contains features, observed follow-up/failure status, the frozen score, actual spent effort, and query count. It never receives full lifetimes or the test outcome.

### Exchangeable paired replay

Each trial draws one shared binary latent condition and then draws 40 conditionally iid feature/lifetime pairs, with 39 used for calibration and one for testing. Shared latent dependence preserves exchangeability while making observed failures informative about other units. Two feature groups swap Beta(2,8) and Beta(4,4) score distributions across latent states. The predictor is \(L_0=3+0.2X\), scale is one, and \(R=L_0-S\). Initial score upper limits are drawn independently in [0.7,1.15].

All policies and budgets use the same generated full cohort and test example within each trial. There are 400 independent trials per seed, for 1,200 denominators per policy/budget. `uq_evaluation_only_replay_seed*.npz` stores features, true scores, full lifetimes, predictions, initial censoring, and latent state for reproduction and evaluation. Those arrays are not inputs to the policy API.

The policies are random eligible selection, cheapest target crossing (`rank_cost`), and posterior survival expected-pass-per-cost (`adaptive_survival`). Posterior updates use revealed failure likelihoods or survival likelihoods once per currently observed datum. The known model is a planning aid. Coverage follows from the score bound and exchangeability, not from correctness of this model.

The primary target is \(Q\le0.8\). After reaching it, further passive observation targets a smaller quantile without undoing success. A query has a minimum planned duration of 0.01, there are at most 128 queries, and actual effort stops at failure. Budgets sum individual extra follow-up times; they do not represent wall-clock time for a fleet observed in parallel. The general policy is a heuristic, not a global Bellman optimum. Budgeted partial de-censoring is existing work [4], so partial observations alone are not a novelty claim.

### Initial measured coverage and acquisition performance

| Budget | Policy | Target successes / 1200 | Covered / 1200 | Mean final Q | Mean actual effort |
|---:|---|---:|---:|---:|---:|
| 0 | All policies | 0 | 1200 | 1.10451 | 0 |
| 3 | Random | 5 | 1200 | 1.03941 | 2.99973 |
| 3 | Rank-cost | 16 | 1200 | 1.09271 | 2.99980 |
| 3 | Adaptive survival | 16 | 1200 | 1.09271 | 2.99978 |
| 6 | Random | 1111 | 1168 | 0.79354 | 5.99706 |
| 6 | Rank-cost | 1155 | 1160 | 0.77566 | 5.99587 |
| 6 | Adaptive survival | 1156 | 1160 | 0.77556 | 5.99588 |
| 9 | Random | 1197 | 1133 | 0.72919 | 8.41471 |
| 9 | Rank-cost | 1197 | 1133 | 0.72539 | 7.91732 |
| 9 | Adaptive survival | 1197 | 1132 | 0.72523 | 7.91952 |

At budget 6, adaptive coverage was 96.67%, with Wilson 95% interval [95.49%,97.54%]. At budget 9 it was 94.33%, with interval [92.88%,95.51%]. Full-score reference coverage was 1065/1200 = 88.75%, with interval [86.84%,90.42%]; its interval includes the theoretical 90% marginal reference target. These intervals describe finite Monte Carlo evidence, not a proof of conditional coverage. The pathwise proof is separate.

There were zero score-dominance violations, budget violations, nonmonotone score paths, or pathwise coverage-event inclusion violations. Increasing budget reduced conservativeness and the observed coverage moved toward the full-information reference. This is expected behavior, not evidence that higher acquisition budget invalidates the bound. The 128-query cap binds for many budget-9 trials, leaving unused effort; query-cap counts are explicitly saved.

The adaptive survival heuristic provided almost no gain over simple rank-cost selection in this construction. This negative result is retained. At budget 3, random selection has a smaller mean quantile while rank-cost and adaptive selection have more primary-target successes. A single scalar summary would hide this distinction. The experiment does not show useful learned-physics efficiency gains or practical lifetime prediction performance.

### Separate duration decision toy

This toy is a planning illustration, not a coverage validation sample. There are 26 already passing calibration scores and three remaining candidates D, A, and B; one additional pass is needed. The total effort budget is 1.25. Under latent state H0, D fails uniformly in [0.1,0.2], A lives 2, and B lives 0.9. Under H1, D fails uniformly in [0.8,0.9] and A/B exchange lifetimes. States have equal prior probability.

The explicit policy class first observes D until a chosen cap or failure, updates the exact latent posterior, selects A or B, and uses any remaining effort passively. Primary success probability is maximized first; expected terminal Q is minimized second. Expected effort only breaks remaining ties. Grid-aligned primary probabilities are exact, while continuous expected effort and Q use 1,000 uniform midpoints per latent state.

| D observation rule | Success probability | Expected terminal Q | Expected effort |
|---|---:|---:|---:|
| No diagnostic observation | 0.5 | 0.05 | 1.125 |
| Cap 0.15 | 0.75 | 0.025 | 1.16875 |
| Cap 0.20 | 1.0 | 0 | 1.175 |
| Cap 0.25 | 1.0 | 0 | 1.2 |
| Observe until D fails | 0.5 | 0.075 | 1.2 |

Cap 0.2 reveals H0 by an early failure and H1 by survival while preserving at least one unit of effort for the appropriate good candidate. The optimal primary-success cap interval in this policy class is [0.2,0.25]. Cap 0.2 wins the cost tie breaker. No global optimality claim is made for the separate 39-unit replay.

### UQ artifacts

`uq_coverage_trials.csv` contains every paired policy/budget result, test coverage, primary success, actual effort, query count, and quantile. `uq_full_score_reference.csv` contains full-information comparison results. `uq_evaluation_only_replay_seed*.npz` contains the full generated cohorts for reproducibility. `uq_summary.json` saves configuration, every coverage denominator and Wilson interval, contract checks, toy policy values, and elapsed time.

## References and contribution boundary

1. Eiras et al., Efficient Error Certification for Physics-Informed Neural Networks, ICML 2024. The paper separates continuous-domain certification from finite point testing. https://proceedings.mlr.press/v235/eiras24a.html
2. Grossmann et al., Can Physics-Informed Neural Networks beat the Finite Element Method?, 2023. A systematic solver comparison motivates reporting accuracy and computational cost together. https://arxiv.org/abs/2302.04107
3. Candès, Lei, and Ren, Conformalized Survival Analysis, 2021, revised 2023. Background on lower predictive survival bounds under censoring. https://arxiv.org/abs/2103.09763
4. Parsaee et al., Budget-constrained Active Learning to Effectively De-censor Survival Data, 2025 preprint. Includes budgeted partial follow-up and adaptive data acquisition. https://arxiv.org/html/2510.12144v1

This code establishes executable examples, regression protection, and measurable pilot behavior. It does not establish an original theorem over a new function class, novelty relative to all prior work, industrial validity, or a reproduction of an unavailable original PHT/ABC codebase.
