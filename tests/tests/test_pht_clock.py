"""Tests of mathematical contracts that could invalidate pilot conclusions."""
import math
import unittest

import numpy as np

from pht_abc_pinn import pht, clock


class PHTContracts(unittest.TestCase):
    def test_physics_objective_gradient(self):
        data = pht.make_data(4, 703)
        output = np.random.default_rng(704).normal(0, 0.5, (4, 2))
        def objective(value):
            return pht.physics_loss_grad(value, data["tau"], data["observed"],
                                         data["future_speed"], data["rul"], 10.0)
        _, analytic = objective(output)
        numerical = np.zeros_like(output)
        eps = 1e-6
        for i in range(output.shape[0]):
            for j in range(output.shape[1]):
                plus, minus = output.copy(), output.copy()
                plus[i, j] += eps
                minus[i, j] -= eps
                numerical[i, j] = (objective(plus)[0] - objective(minus)[0]) / (2 * eps)
        np.testing.assert_allclose(analytic, numerical, rtol=2e-6, atol=2e-7)

    def test_noiseless_physical_estimator_and_clock_anchor(self):
        data = pht.make_data(40, 705, shifted=True)
        data["observed"] = data["clean"].copy()
        prediction, d0, rate = pht.physical_least_squares(data)
        np.testing.assert_allclose(prediction, data["rul"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(d0, data["d0"], atol=1e-12)
        np.testing.assert_allclose(rate, data["rate"], atol=1e-12)
        self.assertEqual(math.exp(pht.GAMMA * 0.0), 1.0)
        self.assertTrue(np.all(data["tau"][:, 0] == 0))
        self.assertGreater(float(data["rul"].min()), 0)
        self.assertLess(pht.physical_time_residual_mse(d0, rate, data), 1e-28)

    def test_warped_residual_requires_jacobian(self):
        rows = pht.residual_scaling_counterexample()
        for row in rows:
            self.assertAlmostEqual(row["physical_norm"], row["corrected_health_norm"], places=14)
            self.assertAlmostEqual(row["unweighted_health_norm"], 1 / row["clock_scale"], places=14)

    def test_gaussian_likelihood_outward_enclosure(self):
        for mu in (0.08, 0.413, 0.92):
            for sd in (0.12, 0.2):
                for x in (0.0, mu, 0.45, 0.65, 1.0):
                    lo, hi = pht.gaussian_point_enclosure(x, mu, sd)
                    self.assertLessEqual(lo, hi)
                    # Standard exp evaluation has its own roundoff; this check
                    # does not itself prove interval correctness.
                    ordinary = math.exp(-0.5 * ((x - mu) / sd) ** 2)
                    self.assertLessEqual(lo - 2e-15, ordinary)
                    self.assertGreaterEqual(hi + 2e-15, ordinary)

    def test_joint_and_box_contain_analytic_posterior(self):
        for mu, sigma, threshold in ((0.3, 0.12, 0.45), (0.71, 0.2, 0.65), (0.5, 0.12, 0.45)):
            truth = pht.exact_posterior_failure(mu, sigma, threshold)
            box = pht.posterior_bounds(mu, sigma, threshold, 8, joint=False)
            joint = pht.posterior_bounds(mu, sigma, threshold, 8, joint=True)
            self.assertLessEqual(joint[0] - 1e-13, truth)
            self.assertGreaterEqual(joint[1] + 1e-13, truth)
            self.assertGreaterEqual(joint[0] + 1e-13, box[0])
            self.assertLessEqual(joint[1] - 1e-13, box[1])

    def test_nested_refinement_monotonic(self):
        trace = pht.adaptive_posterior_bounds(0.51, 0.2, 0.45, 0.5, max_cells=16)
        self.assertGreater(len(trace), 1)
        for before, after in zip(trace, trace[1:]):
            self.assertGreaterEqual(after["lower"] + 1e-12, before["lower"])
            self.assertLessEqual(after["upper"] - 1e-12, before["upper"])

    def test_joint_geometry_and_sample_hull_counterexample(self):
        result = pht.joint_geometry_counterexample()
        self.assertEqual(result["box_upper"], 0.5)
        self.assertAlmostEqual(result["joint_exact_upper"], 3 - 2 * math.sqrt(2), places=14)
        self.assertLess(result["joint_exact_upper"], result["replacement_cost"])
        self.assertGreater(result["joint_exact_upper"], result["sampled_endpoint_hull_invalid_upper"])


class ClockContracts(unittest.TestCase):
    def test_deadline_dependence_and_stale_verification(self):
        examples = clock.counterexamples()
        self.assertEqual(examples["correlated_runtime_gain"]["actual_usable_gain_A_B"], [0.0, 0.4])
        self.assertEqual(examples["correlated_runtime_gain"]["independence_estimate_A_B"], [0.2, 0.2])
        self.assertEqual(examples["stale_verification"]["naive_unsafe_switches"], 1)
        self.assertEqual(examples["stale_verification"]["corrected_unsafe_switches"], 0)
        self.assertTrue(examples["incompatible_prefix_is_rejected"])

    def test_full_latency_consumes_deadline_and_cost(self):
        q = clock.Computation((clock.Outcome((1.0,), 0.04, (0.5,), (0.0,)),),
                              verification_time=0.05, commit_time=0.02, cost_rate=0.1)
        actual = clock.evaluate_computation(q, 0.1, (0.0,))
        self.assertEqual(actual["accepted_outcomes"], 0)
        self.assertAlmostEqual(actual["compute_costs"][0], 0.01)
        self.assertAlmostEqual(actual["net_gains"][0], -0.01)

    def test_modelwise_switch_and_fixed_model_expectation(self):
        q = clock.Computation((clock.Outcome((1.0, 1.0), 0.1, (0.8, -0.01), (0.0, 0.0)),), 0, 0)
        result = clock.evaluate_computation(q, 0.5, (0.0, 0.0))
        self.assertEqual(result["accepted_outcomes"], 0)
        np.testing.assert_array_equal(result["operational_gains"], [0.0, 0.0])
        malformed = clock.Computation((clock.Outcome((1.0, 0.5), 0.1, (1.0, 1.0), (0.0, 0.0)),), 0, 0)
        with self.assertRaises(ValueError):
            clock.evaluate_computation(malformed, 0.5, (0.0, 0.0))

    def test_common_randomization_is_not_per_model_selection(self):
        gains = np.array([[0.8, 0.1], [0.1, 0.8], [0.0, 0.0]])
        value, weights = clock.mixture_oracle(gains)
        self.assertAlmostEqual(value, 0.45)
        self.assertAlmostEqual(weights.sum(), 1.0)
        np.testing.assert_allclose(weights @ gains, [0.45, 0.45], atol=1e-10)
        self.assertGreater(value, gains.min(axis=1).max())
        self.assertLess(value, gains.max(axis=0).min())

    def test_blocking_failure_and_timeout_are_counted(self):
        lower = clock.blocking_wait_cost(0.3, 0.0, 1.0, 0.0, 0.0)
        complete = clock.blocking_wait_cost(0.3, 0.2, 1.0, 0.1, 0.2, 0.01)
        self.assertAlmostEqual(lower, 0.3)
        self.assertAlmostEqual(complete, 0.4)
        self.assertGreater(lower, 0.2)
        with self.assertRaises(ValueError):
            clock.blocking_wait_cost(0.8, 0.3, 1, 0, 0)

    def test_generated_policies_have_safe_continuations(self):
        for case in clock.generate_cases(12, 706):
            for query in case["queries"]:
                result = clock.evaluate_computation(query, case["deadline"], case["hazards"])
                self.assertEqual(result["unsafe_switches"], 0)
                self.assertGreaterEqual(result["operational_gains"].min(), 0.0)


if __name__ == "__main__":
    unittest.main()
