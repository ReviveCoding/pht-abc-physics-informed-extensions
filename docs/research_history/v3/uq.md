# Fixed finite family and passive lifetime calibration

The frozen functions f_m and positive scales s_m share the same lifetime origin and prescribed future plan. All fitting, scale estimation and development selection precede calibration. Use signed complete scores

\[
S_i=\max_m\frac{f_m(X_i)-R_i}{s_m(X_i)}.
\]

The finite rank is k=ceil((n+1)(1-alpha)); when k=n+1, q is positive infinity and all lower bounds are zero. Under exchangeability of the complete calibration and test scores, the rank argument controls their common maximum. A confirmed passive lifetime lower bound a_i(t) never exceeds R_i. Consequently U_i(t)=max_m (f_m(X_i)-a_i(t))/s_m(X_i) is at least S_i, at every stopping time, without an independent-censoring assumption for this conservative score-dominance construction. Its kth statistic is at least the unobserved complete kth statistic. This gives simultaneous marginal coverage for every model and every passive observation time in the fixed family. It is not conditional coverage after surviving test time, after refitting models, or after changing future operating plans.

The implementation keeps signed scores. Clipping negative scores to zero is conservative but discards useful lower-bound sharpness and changes the declared procedure.

For fixed physical H>0, define r=max_m (f_m(test)-H)/s_m(test). Then the best model lower bound reaches H exactly when the common upper-score quantile is at most r. Calibration unit i passes when its observed lower bound reaches max_m(f_m(X_i)-s_m(X_i)r). Sum the cheapest required positive durations plus setup among the needed units to obtain an optimistic lower bound on the remaining cost. Earlier failure can make an otherwise feasible action path impossible. Admission checks worst-case action cost, and selection receives no hidden lifetime values.

Bonferroni comparison uses alpha/M and separate per-model quantiles. Its acquisition can satisfy any one model's target; the cheapest remaining feasible model target is selected using observations only. This is a heuristic cost policy, not a globally optimal planner.

Interval-censored failure R in (a,b] contributes the left endpoint a. Arrival time is provenance, not a lifetime bound. A failed interval is irreversible only for this implementation's action set, which has no historical-record narrowing action.

The experiment uses independent development selection and scale-fit data, a common positive H=10, absolute budgets 0/10/40, and identical supplied initial follow-up across all methods. Initial follow-up is a uniform fraction of the frozen neural prediction, observed only up to failure. Its supplied cost is excluded for every method. All inference required by each family is measured; identical cached duplicate outputs require no extra neural evaluation. Model selection and terminal no-op computation remain charged in selector CPU time.

Families: neural single, three identical neural copies, independent-development selected single, maximum of three distinct clocks, Bonferroni over three clocks, and maximum with a fourth fixed weak predictor. The fourth uses only observable sensor inputs. Increasing a family can only increase its maximum-score quantile; it can improve or worsen the best available lower bound. The duplicate-family control must be identical to the single-model control, including its acquisition path.

Independent units are 360 cohorts, not the 12,960 repeated method/budget/policy rows. Calibration has 39 units and one fresh test unit per cohort. Exchangeability applies to matched ID and matched future-load shift separately. ID calibration with shifted tests has no coverage guarantee. Conditional-on-model descriptive intervals and per-seed summaries are retained.

Background sources:

- Candès, Lei and Ren, Conformalized Survival Analysis, https://arxiv.org/abs/2103.09763. The current maximum-score passive dominance argument is specified above; it should not be attributed as the same censoring estimator as that paper.
- Liang, Zhu and Barber, Conformal prediction after data-dependent model selection, https://arxiv.org/abs/2408.07066. Model selection is a calibration issue; the present library remains fixed before calibration.

Implementation: pht_abc_pinn_v3/uq.py. Contract tests: tests_v3/test_uq_v3.py. Final evidence: results/v3/uq, separate from development smoke results.
