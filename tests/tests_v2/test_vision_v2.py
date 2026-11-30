import math
import unittest

import numpy as np

from pht_abc_pinn.nn import MLP, Standardizer
from pht_abc_pinn.vision import Observations, hard_nms
from pht_abc_pinn_v2.vision import (
    Corrector, FamilyNMS, base_for, box_contains, conformal_quantile,
    containment_scores, empirical_bernstein_upper, make_data,
    optimal_moment_weight, outer_box, quadratic_objective,
)


class VisionFollowupContracts(unittest.TestCase):
    def test_geometry_shift_changes_observations_without_touching_labels(self):
        nominal = make_data(32, 2201, "id")
        shifted = make_data(32, 2201, "geometry_bias")
        np.testing.assert_array_equal(nominal.labels, shifted.labels)
        np.testing.assert_array_equal(nominal.observations.raw, shifted.observations.raw)
        self.assertFalse(np.array_equal(nominal.observations.geometry, shifted.observations.geometry))
        self.assertFalse(np.array_equal(nominal.observations.features[:, 12:16], shifted.observations.features[:, 12:16]))
        np.testing.assert_array_equal(nominal.observations.features[:, :12], shifted.observations.features[:, :12])
        self.assertFalse(hasattr(shifted.observations, "labels"))

    def test_two_by_two_bases_and_inference_label_contract(self):
        data = make_data(12, 37)
        obs = data.observations
        np.testing.assert_array_equal(base_for(obs, "direct"), base_for(obs, "physics_direct"))
        np.testing.assert_array_equal(base_for(obs, "abc"), base_for(obs, "physics_abc"))
        scaler = Standardizer.fit(obs.features)
        model = MLP(19, [4], 4, 1)
        predictor = Corrector(model, scaler, "abc")
        first = predictor.predict(obs)[0]
        data.labels[:] = -1000000
        np.testing.assert_array_equal(first, predictor.predict(obs)[0])
        with self.assertRaises(TypeError):
            predictor.predict(data)

    def test_physics_and_shrink_loss_gradient_are_identical(self):
        rng = np.random.default_rng(4)
        arrays = [rng.normal(size=(23, 4)) for _ in range(3)]
        for weight in [0., .5, 4.]:
            loss, grad = quadratic_objective(*arrays, weight)
            equivalent, equivalent_grad = quadratic_objective(*arrays, weight, True)
            self.assertAlmostEqual(loss, equivalent, places=13)
            np.testing.assert_allclose(grad, equivalent_grad, atol=1e-16, rtol=1e-14)

    def test_moment_gate_accounts_for_bias_and_correlation(self):
        ea = np.full((60, 4), 2.)
        eg = np.full((60, 4), -1.)
        gamma, _ = optimal_moment_weight(ea, eg)
        np.testing.assert_allclose(gamma, 2 / 3)
        np.testing.assert_allclose((1 - gamma) * ea + gamma * eg, 0, atol=1e-15)
        gamma, _ = optimal_moment_weight(ea, 2 * ea)
        np.testing.assert_array_equal(gamma, np.zeros(4))

    def test_identical_fusion_errors_have_safe_finite_default(self):
        e = np.arange(20).reshape(5, 4).astype(float)
        gamma, _ = optimal_moment_weight(e, e)
        np.testing.assert_array_equal(gamma, np.full(4, .5))

    def test_conformal_rank_uses_n_plus_one(self):
        q, rank = conformal_quantile(np.arange(599), .1)
        self.assertEqual(rank, 540)
        self.assertEqual(q, 539)
        q, rank = conformal_quantile(np.arange(5), .1)
        self.assertEqual(rank, 6)
        self.assertTrue(math.isinf(q))

    def test_joint_side_score_conservatively_implies_containment(self):
        truth = np.array([[1, 1, 3, 3], [0, 0, 5, 4]], float)
        point = np.array([[1.5, 1.5, 2.5, 2.5], [1, 1, 3, 4]], float)
        scales = np.array([[.5, .5, .5, .5], [1, 1, 1, 1]], float)
        scores = containment_scores(point, truth, scales)
        np.testing.assert_allclose(scores, [1., 2.], atol=1e-14)
        for q in [0., 1., 1.5, 2., 3.]:
            contained = box_contains(outer_box(point, scales, q), truth)
            self.assertFalse(np.any((scores <= q) & ~contained))
        for q in scores:
            self.assertFalse(np.any((scores <= q) & ~box_contains(outer_box(point, scales, q), truth)))

    def test_signed_correction_can_destroy_inflation_containment(self):
        truth = np.array([[0., 0., 1., 1.]])
        inflated = np.array([[-.1, -.1, 1.1, 1.1]])
        corrected = np.array([[.1, .1, .9, .9]])
        self.assertTrue(box_contains(inflated, truth)[0])
        self.assertFalse(box_contains(corrected, truth)[0])
        score = containment_scores(corrected, truth, np.ones((1, 4)))[0]
        self.assertTrue(box_contains(outer_box(corrected, np.ones((1, 4)), score), truth)[0])

    def test_conformal_scale_validation(self):
        box = np.array([[0., 0., 1., 1.]])
        with self.assertRaises(ValueError):
            containment_scores(box, box, np.zeros_like(box))
        with self.assertRaises(ValueError):
            containment_scores(box, box, np.full_like(box, np.nan))

    def test_empirical_bernstein_uses_paired_loss_range_two(self):
        d, delta = np.zeros(1024), .001
        upper, radius = empirical_bernstein_upper(d, delta)
        expected = 14 * math.log(2 / delta) / (3 * (len(d) - 1))
        self.assertAlmostEqual(upper, expected)
        self.assertAlmostEqual(radius, expected)
        with self.assertRaises(ValueError):
            empirical_bernstein_upper(np.array([1.01, 0.]), delta)

    def test_family_fallback_preserves_full_nms_and_ties(self):
        base = np.array([[0, 0, 2, 2], [.4, 0, 2.4, 2], [4, 0, 6, 2]], float)
        endpoint = base + np.array([[-.3, -.2, .3, .2]] * 3)
        scores, classes = np.array([.9, .9, .8]), np.array([0, 0, 0])
        family = FamilyNMS(base, endpoint, scores, classes)
        candidate = base.copy()
        candidate[0] = base[0] + .5 * (endpoint[0] - base[0])
        keep, detail = family.recompute(candidate, [0])
        self.assertFalse(detail["fallback"])
        np.testing.assert_array_equal(keep, hard_nms(candidate, scores, classes))
        candidate[0, 0] -= .7
        keep, detail = family.recompute(candidate, [0])
        self.assertTrue(detail["fallback"])
        np.testing.assert_array_equal(keep, hard_nms(candidate, scores, classes))

    def test_undeclared_change_forces_full_fallback(self):
        base = np.array([[0, 0, 2, 2], [.4, 0, 2.4, 2]], float)
        endpoint = base + np.array([[-.3, -.2, .3, .2]] * 2)
        family = FamilyNMS(base, endpoint, [.9, .8], [0, 0])
        keep, detail = family.recompute(endpoint, [0])
        self.assertTrue(detail["fallback"])
        np.testing.assert_array_equal(keep, hard_nms(endpoint, [.9, .8], [0, 0]))


if __name__ == "__main__":
    unittest.main()
