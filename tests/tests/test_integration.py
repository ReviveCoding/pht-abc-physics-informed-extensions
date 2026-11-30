import unittest

import numpy as np

from pht_abc_pinn.integration import (OrderModel, build_graph, common_prefix_example,
                                      exact_reference, flow_event_bounds,
                                      gaussian_interval, validate_observations)


class TestIntegration(unittest.TestCase):
    def test_normalized_order_prior_preserves_theta_without_data(self):
        model = OrderModel()
        reference = exact_reference(model, [])
        np.testing.assert_allclose(reference["theta_posterior"], model.prior, atol=1e-13)
        self.assertAlmostEqual(reference["evidence"], 1., places=12)

    def test_duplicate_sensor_evidence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Repeated evidence"):
            validate_observations([{"id": "one", "step": 1}, {"id": "one", "step": 2}], 5)

    def test_gaussian_interval_includes_interior_peak(self):
        lo, hi = gaussian_interval(0., 4., 2., 1.)
        self.assertLessEqual(lo, np.exp(-2))
        self.assertGreaterEqual(hi, 1.)

    def test_common_prefix_constraint_restores_half_probability(self):
        result = common_prefix_example()
        self.assertAlmostEqual(result["independent_interval"][0], 1 / 3, places=10)
        self.assertAlmostEqual(result["independent_interval"][1], 2 / 3, places=10)
        self.assertLess(result["shared_flow"]["upper"] - result["shared_flow"]["lower"], 1e-8)
        self.assertLessEqual(result["shared_flow"]["lower"], .5)
        self.assertGreaterEqual(result["shared_flow"]["upper"], .5)

    def test_partial_and_full_flow_contain_exact_posterior(self):
        model = OrderModel(kinds=("A", "B", "B"), amounts=(.5, .4, .6),
                           thetas=(.7, 1.2), prior=(.4, .6), failure_threshold=1.5)
        observations = [{"id": "y1", "step": 1, "value": .45},
                        {"id": "y3", "step": 3, "value": 1.5}]
        exact = exact_reference(model, observations)["failure_probability"]
        graph = build_graph(model, observations, .1)
        for selected in ([], None):
            bound = flow_event_bounds(graph, selected)
            self.assertLessEqual(bound["lower"], exact + 1e-10)
            self.assertGreaterEqual(bound["upper"], exact - 1e-10)

    def test_weak_evidence_fallback_remains_usable(self):
        model = OrderModel(kinds=("A", "B"), amounts=(.5, .4),
                           thetas=(1.,), prior=(1.,), failure_threshold=.5)
        graph = build_graph(model, [{"id": "remote", "step": 2, "value": 100.}], .1)
        bound = flow_event_bounds(graph)
        self.assertEqual(bound["status"], "weak_evidence_interval_fallback")
        self.assertLessEqual(bound["lower"], bound["upper"])
        self.assertEqual(bound["selected_edges"], 0)
        self.assertEqual(bound["lp_solve_seconds"], 0.)
        self.assertEqual(bound["dual_verification_seconds"], 0.)

    def test_small_likelihood_coefficients_do_not_abort(self):
        model = OrderModel()
        observations = [{"id": "seed29_step2", "step": 2, "value": .9195211928125246},
                        {"id": "seed29_step5", "step": 5, "value": 1.2345966286367334}]
        exact = exact_reference(model, observations)["failure_probability"]
        bound = flow_event_bounds(build_graph(model, observations, .125))
        self.assertEqual(bound["status"], "optimal_with_rational_dual_bound")
        self.assertLessEqual(bound["lower"], exact + 1e-10)
        self.assertGreaterEqual(bound["upper"], exact - 1e-10)
        self.assertEqual(len(bound["solver_attempts"]), 2)


if __name__ == "__main__":
    unittest.main()
