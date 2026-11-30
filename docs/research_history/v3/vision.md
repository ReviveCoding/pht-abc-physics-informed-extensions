# ABC vision v3: implementation and interpretation

This branch retains v1/v2 code and the saved v2 checkpoint. It implements the
new envelope, raw-label bounded training, frozen expert basis and simultaneous
scene-moment risk program. It is a synthetic feature-correction pilot, not an
RGB detector, BDD evaluation or reproduction of the original manuscript.

## Population and protocol

The v2 generator has Gaussian/lognormal noise with unbounded support. An
observed sample range cannot justify a distribution-free bounded concentration
inequality. V3 therefore declares a new rejection-conditioned synthetic
population before evaluation. A scene contains three matched generated objects.
A complete scene is retained only if the legacy generator's candidate-box
geometry validation succeeds and every edge of every object satisfies:

- |BI - B0| / u <= 0.6;
- max(|B0 - Y|, |BI - Y|) / u <= 1;
- u = observable B0 width or height for the relevant coordinate.

Every generator invocation creates one three-object scene using a deterministic
SeedSequence([split_seed, zero_based_attempt]) uint64 seed. The legacy generator
occasionally produces a nonpositive candidate width/height under unbounded
noise. Only that documented validation failure rejects its individual scene;
other exceptions propagate. Invalid-geometry and support rejections are
separately counted, with invalid attempt indexes retained. Whole unrelated
batches are never discarded. No target is projected or clipped in this sampling step. Its support condition
defines the simulation population; hidden labels never enter model features or
inference. Rejection affects the population, so values are not interchangeable
with the archived unbounded v2 benchmark. A frozen unconstrained v2 ABC model
is evaluated on the same new scenes as a descriptive strong comparator.

Before the final successful run, an initial frozen execution exposed this
invalid-geometry case in seed 202 joint-shift evaluation. In its original batch
sampler, batch index 13 drew 777 objects with seed 21562481 and failed candidate
validation after 354 scenes had been accepted. The repair
uses scene-level rejection as above and changes the v3 scene seed mapping;
all v3 branches are rerun after source freeze. Sample sizes, support bounds,
models, losses and evaluation regimes are unchanged. The failing old call and
the repaired 600-scene path are regression-tested. V1/v2 source remains unchanged.

For each data seed 101/202/303: 200 training scenes (600 objects), 86 validation
scenes (258 objects), 2,048 risk-fitting scenes, 399 fresh calibration scenes and
600 evaluation scenes in each of ID, range shift, geometry bias and joint shift.
All scenes contain three objects. The declared initialization is 11. Raw-target
and clipped-target bounded networks use the identical 24-24 MLP, initialization,
600 Adam steps, minibatch draws and final-step selection. The independent units
for repeated-method comparisons are data seeds; initialization is not counted
as an independent dataset. The exploratory sample is three data replications.

The pretrained v2 model comes from its archived, disjoint training seed. Its
checkpoint path/hash and reuse are recorded. New training, moment fitting and
QP costs are recorded; no new training cost is imputed to an already trained
legacy model. The final study runner provides sequential execution timing.

## Envelope and raw-target objective

The feasible box set E is B0 contained in b contained in BI. Coordinates are
projected directly onto [lI,l0] x [tI,t0] x [r0,rI] x [b0,bI]. Zero inflation
edges are fixed without division. A sigmoid network predicts a convex fraction
of each signed B0-to-BI edge displacement.

Training minimizes mean squared corner errors after division by the observable
raw width/height. Raw Y remains in the target even outside E. This is explicitly
a normalized-coordinate loss, not an unweighted pixel metric. Pixel RMSE and
IoU are separately reported. If normalized inflation fractions were used as
labels, the appropriate inflation-size factors would also be needed to retain
this loss. The clipped-GT ablation changes only its training target.

The scalar counterexample E=[0,1], Y=-1 with probability 0.4 and Y=1 otherwise
has raw-target constrained optimum 0.2. Training on projected labels instead
gives 0.6. Raw risks are 0.96 and 1.12, respectively. The example proves that
projection of labels can change the target; it does not assert that every
finite neural optimization run favors raw targets.

## Frozen basis and risk moments

The incumbent is the v2 ABC prediction projected into E. Experts are projected
geometry and the bounded raw-target network. Two soft depth groups are fixed
from the training split. For each of four edges, group and expert, coefficients
are nonnegative; the sum over experts in each edge/group is at most one.
Because group weights sum to one, every feasible correction remains in E.

Write b(theta)=bA+D(X)theta. D uses only observables and already frozen models.
With W=diag(1/(4u_e^2)), risk difference is theta'Q theta+2h'theta, where
Q=E[D'WD] and h=E[D'W(bA-Y)]. Statistics first average within each complete
scene. Cross-edge blocks are zero for this diagonal metric. Correlated edge
errors alone do not create off-diagonal Q terms; multiple expert directions
within an edge do create them.

For each data seed, allocate delta=0.05/number_of_data_seeds. There are 16 h
events and 40 distinct same-edge Q-entry events. A fixed-n empirical Bernstein
bound uses the declared support: |h_scene,j|<=0.15 and |Q_scene,jk|<=0.09,
with nonnegative diagonals. Two-sided Q radii and one-sided h upper bounds
are union-bounded across the 56 events. Let eps be the symmetric entry-radius
matrix. Then Q_U=Q_hat+diag(row_sums(eps)) is a Loewner upper matrix on the
simultaneous event. Simply taking entrywise upper Q values is insufficient.

Nonnegative theta then gives a uniform bound
U(theta)=theta'Q_U theta+2h_U'theta. A small SLSQP convex program seeks a feasible
negative U. The returned coefficients are made feasible and the actual numeric
objective rechecked; failure or a nonnegative result returns theta=0 exactly.
A uniform bound permits selection using the same moment data within the frozen
family. It does not permit updating the basis from those risk labels.

Statistical support assumptions and real-arithmetic inequalities justify the
population claim; this implementation is binary64 and does not claim an
outward-rounded numerical proof. The proof is for normalized squared corner
loss under the same declared population, not IoU, NMS output, or shifted risk.
No-op is a legitimate outcome and is not reclassified as an improvement.

The simple comparison fits one closed-form geometry weight per edge. Empirical
multiexpert fitting uses Q_hat and h_hat. The robust program is compared with
both. No gate size or support is tuned against evaluation results.

## Calibration and diagnostics

After every model and correction coefficient is frozen, final outputs receive
fresh conformal calibration. Scales use the earlier validation split; scores
take the maximum over all four edges and three matched objects in a scene.
The rank is ceil((399+1)*0.9)=360. Each prespecified method separately has a
scene-level matched-object interpretation under ID exchangeability. This is
not simultaneous validity after arbitrary method selection, missed-object
coverage, or a distribution-shift guarantee. Point correction need not preserve
the probability statement of BI; the new outer set is recalibrated.

Every bounded output must preserve the B0 region-recall floor under the fixed
matching. That does not imply improved IoU/precision, comparison with another
incumbent, or a full detector guarantee after NMS. V3 does not change the
already tested v2 NMS implementation.

Evaluation-only diagnostics include the envelope oracle (project raw Y), a
hindsight numerical QP over the same global coefficient family, the gap between
them, and empirical-gate gains not retained versus empirical harm removed.
These are separate quantities. Neither oracle supplies deployment labels or
selects the method used for evaluation. Numerical QP optimality is diagnosed
by solver status rather than asserted as exact arithmetic.

## References

- Maurer and Pontil, Empirical Bernstein Bounds and Sample Variance Penalization:
  https://arxiv.org/abs/0907.3740 . The bounded fixed-n inequality is used with
  explicit range scaling, two-sided allocation for Q and a union bound.
- Boyd and Vandenberghe, Convex Optimization:
  https://web.stanford.edu/~boyd/cvxbook/ . Convex quadratic programming and
  positive-semidefinite order are standard ingredients, not claimed novelty.
- V2 experimental source and artifacts: pht_abc_pinn_v2/vision.py,
  results/v2/vision/, and the archived v2 Korean report.

Reproduction: the v3 runner calls run_experiment(output_dir, [101,202,303]).
Unit checks: python -m unittest discover -s tests_v3 -p test_vision_v3.py -v.
No preview or GUI is launched.
