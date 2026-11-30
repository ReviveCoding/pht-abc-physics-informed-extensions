import unittest
from unittest.mock import patch

import numpy as np

from pht_abc_pinn.nn import MLP, Standardizer
from pht_abc_pinn.vision import Observations
from pht_abc_pinn_v2.vision import Corrector, box_contains, containment_scores, outer_box, make_data
from pht_abc_pinn_v3.vision import (
    BoundedCorrector, FrozenBasis, bounded_loss, clipped_target_counterexample,
    corrected, feasible_parameters, inside_envelope, moment_bounds,
    project_envelope, quadratic_value, raw_size_units, scalar_geometry_weight,
    scene_moments, solve_qp, supported_scenes,
)


class VisionV3Contracts(unittest.TestCase):
    def test_zero_inflation_edges_are_fixed_without_division(self):
        raw = np.array([[0., 0., 2., 3.]])
        inflated = np.array([[0., -1., 4., 3.]])
        output = project_envelope(np.array([[-10., 10., -10., 30.]]), raw, inflated)
        np.testing.assert_array_equal(output, raw)
        self.assertTrue(inside_envelope(output, raw, inflated).all())

    def test_bad_inflation_is_rejected(self):
        raw = np.array([[0., 0., 2., 3.]])
        with self.assertRaises(ValueError):
            project_envelope(raw, raw, np.array([[.1, 0., 2., 3.]]))

    def test_envelope_members_preserve_raw_region_intersection(self):
        rng = np.random.default_rng(39)
        raw = np.tile([0., 0., 1., 1.], (100, 1))
        inflated = raw + np.array([-.5, -.7, .8, .3])
        candidates = raw + rng.uniform(0, 1, raw.shape) * (inflated - raw)
        truth = np.column_stack((rng.uniform(-2, 0, (100, 2)), rng.uniform(1, 3, (100, 2))))
        def intersection(box):
            return np.maximum(0, np.minimum(box[:, 2:], truth[:, 2:]) - np.maximum(box[:, :2], truth[:, :2])).prod(axis=1)
        self.assertTrue(np.all(intersection(candidates) >= intersection(raw)))

    def test_projection_is_not_a_general_error_improvement(self):
        raw, inflated = np.array([[0., 0., 1., 1.]]), np.array([[-.1, -.1, 1.1, 1.1]])
        truth = np.array([[-1., -1., 2., 2.]])
        self.assertGreater(np.sum((project_envelope(truth, raw, inflated) - truth) ** 2), 0.)
        self.assertFalse(box_contains(inflated, truth)[0])

    def test_target_clipping_counterexample(self):
        r = clipped_target_counterexample()
        self.assertAlmostEqual(r["raw_gt_optimum"], .2)
        self.assertAlmostEqual(r["clipped_gt_optimum"], .6)
        self.assertAlmostEqual(r["raw_risk_at_raw_optimum"], .96)
        self.assertAlmostEqual(r["excess_raw_risk_from_target_clipping"], .16)

    def test_raw_label_gradient_finite_difference_and_outside_targets(self):
        rng = np.random.default_rng(2)
        raw = np.tile([0., 0., 1., 1.], (5, 1))
        inflated = raw + np.array([-.4, -.2, .3, .5])
        target = raw + np.array([-.9, .1, .7, 1.])
        out = rng.normal(size=raw.shape)
        _, gradient = bounded_loss(out, raw, inflated, target, np.ones_like(raw))
        numerical = np.empty_like(out)
        for index in np.ndindex(out.shape):
            plus, minus = out.copy(), out.copy()
            plus[index] += 1e-6; minus[index] -= 1e-6
            numerical[index] = (bounded_loss(plus, raw, inflated, target, np.ones_like(raw))[0] -
                                bounded_loss(minus, raw, inflated, target, np.ones_like(raw))[0]) / 2e-6
        np.testing.assert_allclose(gradient, numerical, atol=5e-11)

    def test_rejection_population_has_declared_support(self):
        data, info = supported_scenes(18, 513, "joint_shift")
        obs, units = data.observations, raw_size_units(data.observations)
        self.assertEqual(len(data.labels), 54)
        self.assertGreaterEqual(info["generated_scenes_including_unused_accepted"], 18)
        self.assertTrue(np.all(np.abs(obs.inflated - obs.raw) / units <= .6))
        self.assertTrue(np.all(np.maximum(np.abs(obs.raw - data.labels), np.abs(obs.inflated - data.labels)) / units <= 1))

    def test_previous_large_batch_invalid_box_seed_is_handled_per_scene(self):
        # Frozen-run failure: seed 202 joint-shift evaluation, batch 13 after
        # 354 accepted scenes; its draw seed was 20201004 + 13 * 104729.
        with self.assertRaisesRegex(ValueError, "positive width and height"):
            make_data(777, 21562481, "joint_shift")
        data, audit = supported_scenes(600, 20201004, "joint_shift")
        self.assertEqual(len(data.labels), 1800)
        self.assertEqual(audit["requested_scenes"] + audit["rejected_scenes"],
                         audit["generated_scenes_including_unused_accepted"])
        self.assertEqual(audit["rejected_scenes"],
                         audit["invalid_geometry_rejected_scenes"] + audit["support_rejected_scenes"])
        units = raw_size_units(data.observations)
        self.assertTrue(np.all(np.abs(data.observations.inflated - data.observations.raw) / units <= .6))
        self.assertTrue(np.all(np.maximum(np.abs(data.observations.raw - data.labels),
                                         np.abs(data.observations.inflated - data.labels)) / units <= 1))

    def test_invalid_scene_rejection_is_logged_and_other_errors_propagate(self):
        valid, _ = supported_scenes(1, 41)
        with patch("pht_abc_pinn_v3.vision.make_data", side_effect=[
                ValueError("Boxes must have positive width and height."), valid]) as generator:
            data, audit = supported_scenes(1, 123)
        self.assertEqual(generator.call_count, 2)
        self.assertEqual(audit["invalid_geometry_rejected_scenes"], 1)
        self.assertEqual(audit["support_rejected_scenes"], 0)
        self.assertEqual(audit["invalid_geometry_attempt_indexes"], [0])
        self.assertEqual(len(data.labels), 3)
        with patch("pht_abc_pinn_v3.vision.make_data", side_effect=ValueError("unrelated failure")):
            with self.assertRaisesRegex(ValueError, "unrelated failure"):
                supported_scenes(1, 123)

    def test_scene_sampling_is_deterministic(self):
        first, audit1 = supported_scenes(4, 1212, "joint_shift")
        second, audit2 = supported_scenes(4, 1212, "joint_shift")
        np.testing.assert_array_equal(first.labels, second.labels)
        np.testing.assert_array_equal(first.observations.features, second.observations.features)
        self.assertEqual(audit1, audit2)

    def test_frozen_basis_has_feasible_outputs_and_label_free_inference(self):
        data, _ = supported_scenes(12, 301)
        obs = data.observations
        scaler = Standardizer.fit(obs.features)
        legacy = Corrector(MLP(19, [5], 4, 11), scaler, "abc")
        learned = BoundedCorrector(MLP(19, [5], 4, 12), scaler, "raw_gt")
        basis = FrozenBasis(legacy, learned, .7, .2)
        base, design, _ = basis.design(obs)
        theta = feasible_parameters(np.random.default_rng(8).uniform(-.5, 2, 16), basis.blocks)
        result = corrected(base, design, theta, obs)
        self.assertTrue(inside_envelope(result, obs.raw, obs.inflated).all())
        data.labels[:] += 10000
        np.testing.assert_array_equal(base, basis.design(obs)[0])
        with self.assertRaises(TypeError):
            learned.predict(data)

    def test_scene_quadratic_is_exact_paired_loss_difference(self):
        rng = np.random.default_rng(15)
        n, p = 21, 16
        incumbent, truth = rng.normal(size=(n, 4)), rng.normal(size=(n, 4))
        units = rng.uniform(.5, 2, (n, 4))
        design = np.zeros((n, 4, p))
        for edge in range(4):
            design[:, edge, 4 * edge:4 * edge + 4] = rng.normal(size=(n, 4))
        theta = rng.uniform(0, .2, p)
        qs, hs = scene_moments(incumbent, design, truth, units)
        prediction = incumbent + np.einsum("nep,p->ne", design, theta)
        difference = np.mean(((prediction - truth) / units) ** 2 - ((incumbent - truth) / units) ** 2)
        self.assertAlmostEqual(quadratic_value(theta, qs.mean(0), hs.mean(0)), difference, places=13)
        for e in range(4):
            for f in range(4):
                if e != f:
                    np.testing.assert_array_equal(qs[:, 4 * e:4 * e + 4, 4 * f:4 * f + 4], 0)

    def test_incomplete_scene_is_rejected(self):
        with self.assertRaises(ValueError):
            scene_moments(np.zeros((4, 4)), np.zeros((4, 4, 16)), np.zeros((4, 4)), np.ones((4, 4)))

    def test_diagonal_row_sum_controls_arbitrary_symmetric_error(self):
        rng = np.random.default_rng(49)
        radius = rng.uniform(0, .2, (16, 16)); radius = (radius + radius.T) / 2
        error = rng.uniform(-1, 1, (16, 16)); error = (error + error.T) / 2 * radius
        difference = np.diag(radius.sum(axis=1)) - error
        self.assertGreaterEqual(np.linalg.eigvalsh(difference).min(), -1e-12)

    def test_entrywise_upper_matrix_need_not_be_loewner_upper(self):
        entrywise_positive = np.array([[0., 1.], [1., 0.]])
        self.assertLess(np.linalg.eigvalsh(entrywise_positive).min(), 0.)

    def test_moment_uncertainty_remains_positive_with_zero_sample_variance(self):
        qs, hs = np.zeros((40, 16, 16)), np.zeros((40, 16))
        qu, hu, audit = moment_bounds(qs, hs, .05)
        self.assertTrue(np.all(hu > 0))
        self.assertGreater(np.linalg.eigvalsh(qu).min(), 0.)
        self.assertEqual(audit["scalar_events"], 56)
        theta, report = solve_qp(qu, hu, [np.array([2 * j, 2 * j + 1]) for j in range(8)])
        np.testing.assert_array_equal(theta, 0)
        self.assertFalse(report["nonzero_update"])

    def test_moment_bound_rejects_observed_support_and_metric_mismatch(self):
        qs, hs = np.zeros((10, 16, 16)), np.zeros((10, 16))
        hs[0, 0] = .2
        with self.assertRaises(ValueError):
            moment_bounds(qs, hs, .05)
        hs[:] = 0; qs[0, 0, 4] = .01
        with self.assertRaises(ValueError):
            moment_bounds(qs, hs, .05)

    def test_single_edge_strong_control_and_qp_agree(self):
        incumbent, geometry = np.full((100, 4), 2.), np.full((100, 4), -1.)
        truth, units = np.zeros_like(incumbent), np.ones_like(incumbent)
        weights = scalar_geometry_weight(incumbent, geometry, truth, units)
        np.testing.assert_allclose(weights, 2 / 3)
        q, h = np.diag([9.] * 4), np.array([-6.] * 4)
        theta, report = solve_qp(q, h, [np.array([i]) for i in range(4)])
        np.testing.assert_allclose(theta, weights, atol=1e-7)
        self.assertTrue(report["nonzero_update"])

    def test_singular_true_moments_have_h_in_range_q(self):
        rng = np.random.default_rng(22)
        design = rng.normal(size=(60, 4, 16)); design[:, :, 1] = design[:, :, 0]
        qs, hs = scene_moments(np.zeros((60, 4)), design, rng.normal(size=(60, 4)), np.ones((60, 4)))
        null = np.zeros(16); null[0] = 1; null[1] = -1
        np.testing.assert_allclose(qs.mean(0) @ null, 0, atol=1e-14)
        self.assertAlmostEqual(float(hs.mean(0) @ null), 0., places=14)

    def test_scene_max_score_implies_all_matched_object_containment(self):
        point = np.tile([0., 0., 1., 1.], (6, 1))
        truth = point + np.arange(1, 7)[:, None] * np.array([-.1, -.1, .1, .1])
        scales = np.ones_like(point)
        scores = containment_scores(point, truth, scales).reshape(2, 3).max(axis=1)
        for scene, quantile in enumerate(scores):
            index = slice(3 * scene, 3 * scene + 3)
            self.assertTrue(box_contains(outer_box(point[index], scales[index], quantile), truth[index]).all())


if __name__ == "__main__":
    unittest.main()
