# ABC vision pilot: implemented scope

This pilot trains feature correction neural networks on generated calibrated
camera observations. It does not train an RGB detector, reproduce the original
ABC implementation, or establish performance on BDD100K/KITTI/Waymo.

## Observation and target contract

The target is the full projected box of a frontoparallel rectangular object.
Candidate detections are asymmetrically truncated and noisy. Their spatial
dispersion and confidence weights produce an asymmetric outward inflation.
The observable physical inputs are noisy 3D position/range measurements, known
camera intrinsics, and nominal class dimensions. True dimensions vary around
the nominal values. The analytic projection is consequently noisy and is not
the ground-truth label. Inference accepts an `Observations` object that contains
no labels.

The physics term is squared projection consistency in normalized center and
log-size coordinates. This is a camera-informed learning objective, not a PDE
residual. Its weight is fixed before experiments. Direct residual, inflated
residual, and physics-informed inflated residual networks use the same features,
hidden layers, training steps, and validation checkpoint rule. The vision-only
ablation masks geometry-derived inputs. The separate analytical geometry
baseline is retained even if it outperforms the learned methods.

For this quadratic objective, the physics term is algebraically equivalent to
shrinking the supervised residual target toward the observable geometry target:
the effective target is `(label_target + lambda * geometry_target)/(1+lambda)`.
This is a useful controlled camera-prior experiment, but this objective alone
is not an algorithmic novelty claim or a differential-equation PINN.

The original input box defines a fixed trust envelope for all learned and
geometry predictions. This envelope is a search constraint; it is not claimed
to contain the true object with any specified probability.

## Train, validation, test, and risk evaluation

Dataset seeds and training seeds are separate. Training and validation data use
the nominal generator. Two fixed test sets cover the nominal regime and a
constructed joint change in truncation, range, and sensor noise. This shift is
not a claim about real distribution shift, and its factors are not isolated.
Validation labels select checkpoints. Test labels affect neither fitting nor
checkpoint selection.

The risk gate uses the first declared training seed, not the best test seed.
Its finite candidate policies and incumbents are frozen before generating two
fresh, fixed-size scene batches. Each three-object scene is processed through
hard NMS, same-class Hungarian IoU assignment, and a thresholded FP/FN loss in
[0,1]. The Hoeffding gate jointly accounts for both incumbents, all candidates,
both models, and the iteration's allocated error probability. It is conditional
on these two synthetic distributions. The fixed-n calculation is not a power
calculation and does not imply true-data AP/HOTA improvement.

## Verified NMS family and incremental computation

The allowed family is b_i(a_i) = b_i(0) + a_i d_i, independently for a_i in [0,1].
Endpoint boxes have positive width and height, so all intermediate boxes do too.
Coordinate extrema give an upper bound on intersection area. The endpoint
coordinates also define a coordinate interval hull containing the entire
family. The smallest possible right coordinate minus the largest possible left
coordinate, clipped at zero, gives a lower width bound; height is analogous.
Their product is a lower bound on each actual area throughout this larger hull.
Since union area is at least either box area, their maximum lower area gives a
valid denominator lower bound. The ratio, capped at one, therefore bounds IoU
throughout the family. This bound may be loose but does not rely on sampled
strength values. Arithmetic endpoints are rounded outward with `nextafter`.
An area lower bound of zero gives upper bound one. The coordinate-hull bound
also covers numerical deviations admitted by the affine-membership check.

Potential edges are oriented by fixed score and tie order and respect classes.
Only changed boxes and reachable descendants are recomputed. Incoming retained
boxes outside that set retain their base status. Each candidate is checked for
affine-family membership and undeclared changes. The benchmark includes these
checks and graph construction in its timing. Sampled family tests are
regressions of the algebraic bound, not its proof.

Component-local NMS preserves the global score/tie order. A four-box chain
regression explicitly tests a component traversal order different from the
global tie order. Unchanged boxes must be bitwise equal to the cached base,
and every proposed coordinate must remain inside the verified interval hull.

The benchmark uses a sparse synthetic scene and a vectorized NumPy greedy NMS
baseline. It does not claim a speedup over optimized GPU/C++ detector NMS. Dense
interaction graphs can remove the advantage. Candidate-scene loss evaluations
are distinct from neural-network forward passes.

NMS survivor stability does not imply loss continuity: one outward-growing box
has unchanged NMS but crosses the matching threshold at strength one. This code
uses no Lipschitz B&B guarantee for thresholded matching losses.

## Prior work and contribution boundary

- Original probability bounding boxes: https://www.researchwithrutgers.org/en/publications/probability-based-bounding-box-with-confident-object-localization/
- Graph NMS, including connected components and descendant influence: https://arxiv.org/abs/2409.20520
- Full YOLO range/NMS verification and refinement: https://proceedings.iclr.cc/paper_files/paper/2026/hash/20189b1aaa8edbb6d8bd6c1067ab5f3f-Abstract-Conference.html
- IoUCert: https://arxiv.org/abs/2603.03043
- Learn then Test: https://arxiv.org/abs/2110.01052

The potentially distinctive research question is the reusable interaction
supergraph over an actively optimized ABC correction family and its usefulness
with physically informed candidates. The present pilot is evidence about
implementation correctness and limited synthetic utility, not a novelty proof.

## Initial measured results

The fixed configuration uses 800 training objects, 256 validation objects,
1,024 test objects per regime, and training seeds 11, 29, 47. Networks have
19 inputs, two 32-unit tanh layers, four outputs, and 1,828 parameters. Every
network trains for 800 minibatch steps; validation chooses the saved checkpoint.

| Method | ID mean IoU | Constructed-shift mean IoU |
| --- | ---: | ---: |
| Unchanged | 0.50631 | 0.20409 |
| Inflation only | 0.67693 | 0.30935 |
| Analytic camera geometry | 0.79233 | 0.72047 |
| Vision-only ABC MLP | 0.75808 | 0.50843 |
| Direct residual, geometry features | 0.82193 | 0.65825 |
| ABC residual, geometry features | 0.82491 | 0.67572 |
| Physics ABC, matched features/capacity | 0.82525 | 0.69471 |

Physics ABC minus matched ABC is +0.00034 ID and +0.01899 on the constructed
shift, averaged over the three seeds. The ID contrast is negligible and one
seed is negative. The geometry baseline remains better in shifted mean IoU.
The seed standard deviation is not a confidence interval and the generator
does not substantiate a real-data generalization claim.

All 300 incremental NMS candidate queries and 20 component checks matched the
full greedy NMS. The sparse-scene timing is reported in the machine-readable
results with preprocessing included. Ten focused contract/regression tests pass.

All three frozen learned candidates passed the fresh synthetic gate against
unchanged and inflation-only incumbents. This gate does not certify the small
physics-versus-ABC difference. It used 2,048 fresh three-object scenes for each
of two declared generators. These are fixed model hypotheses; this pilot does
not infer a Bayesian posterior. Cached inference required six neural prediction
batch calls covering 36,864 object rows, while the evaluation computed 20,480
policy-scene losses and 24,576 paired scene differences. The separate 155,665
sample example is a bound calculation and was not run as a large experiment.

Exact metrics, gate rows, timing, configuration, and training traces are in
`results/vision_results.json`; per-seed metrics are in `vision_metrics.csv`.
All test predictions, weights, scalers, and fresh gate losses are stored in
the corresponding `vision_*.npz` files.
