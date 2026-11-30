"""Mathematical contracts for continuous multi-ball correction and cache reuse."""
import unittest
from fractions import Fraction as Q
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize

from pht_abc_pinn_v2 import pde as v2
from pht_abc_pinn_v3 import pde


class ResidualGrams(unittest.TestCase):
    def test_parameter_recertification_matches_exact_direct_polynomial(self):
        center = [Q(3, 4), Q(-1, 3), Q(2, 7), Q(1, 9)]
        cache = pde.ResidualGramCache.build(center)
        for beta, mu, kappa in [(0., .5, 0.), (.3, 1.2, 3.), (1.1, 1.7, 8.)]:
            truth = [Q(1), Q(-1, 2), Q(1, 4), Q(1, 10)]
            forcing = v2.exact_operator(v2.qpolynomial(truth), beta, mu, kappa)
            exact = pde.direct_radius_squared(center, forcing, beta, mu, kappa)
            cached = cache.radius_squared(forcing, beta, mu, kappa)
            self.assertEqual(cached, exact)
            self.assertLessEqual(v2.actual_squared_error(center, truth), cached[0])

    def test_old_zero_radius_does_not_transfer_to_new_pde(self):
        center = [1., 0., 0., 0.]
        cache = pde.ResidualGramCache.build(center)
        forcing = v2.exact_operator(v2.qpolynomial(center), .2, 1., 2.)
        first = cache.radius_squared(forcing, .2, 1., 2.)[0]
        changed = cache.radius_squared(forcing, .2, 1.5, 2.)[0]
        self.assertEqual(first, 0)
        self.assertGreater(changed, 0)

    def test_cache_rejects_invalid_coercivity_and_unrepresented_forcing(self):
        cache = pde.ResidualGramCache.build([0., 0., 0., 0.])
        for beta, mu, kappa in [(-.1, 1., 0.), (.1, 0., 0.), (.1, 1., -1.)]:
            with self.assertRaises(ValueError):
                cache.radius_squared([Q(1)], beta, mu, kappa)
        with self.assertRaises(ValueError):
            cache.radius_squared([Q(0)]*16+[Q(1)], .1, 1., 0.)


class JointWitnesses(unittest.TestCase):
    def test_exact_witness_bounds_actual_error_for_multiple_valid_balls(self):
        rng = np.random.default_rng(7110)
        for _ in range(12):
            truth = rng.normal(0, .3, 4)
            initial = truth+rng.normal(0, .4, 4)
            endpoint = initial+rng.normal(0, .2, 4)
            centers = truth+rng.normal(0, .1, (3, 4))
            radii = [v2.actual_squared_error(w, truth)+Q(1, 10**5) for w in centers]
            witness = rng.uniform(.05, .9, 3)
            result = pde.exact_endpoint_witness(initial, endpoint, centers, radii, witness)
            change = v2.actual_squared_error(endpoint, truth)-v2.actual_squared_error(initial, truth)
            self.assertLessEqual(change, result["upper"])

    def test_stored_endpoint_rather_than_rounded_delta_is_verified(self):
        # The subtraction in binary64 is not the same rational as the endpoint difference.
        initial = np.array([1., 0., 0., 0.])
        endpoint = np.array([.1, 0., 0., 0.])
        actual_delta = Q(float(endpoint[0]))-Q(float(initial[0]))
        rounded_delta = Q(float(endpoint[0]-initial[0]))
        self.assertNotEqual(actual_delta, rounded_delta)
        result = pde.exact_endpoint_witness(initial, endpoint, [[0., 0., 0., 0.]], [Q(0)], [Q(2)])
        self.assertTrue(result["accepted"])
        self.assertEqual(result["upper"], actual_delta**2*v2.QGRAM[0][0]
                         +2*actual_delta*v2.QGRAM[0][0]
                         +actual_delta**2*v2.QGRAM[0][0]/4)

    def test_zero_witness_only_accepts_noop(self):
        initial = [1., 0., 0., 0.]
        self.assertTrue(pde.exact_endpoint_witness(initial, initial, [initial], [Q(0)], [0.])["accepted"])
        self.assertFalse(pde.exact_endpoint_witness(initial, [0.]*4, [initial], [Q(0)], [0.])["accepted"])

    def test_dimensions_and_finite_values_checked_before_noop_branch(self):
        initial = [0.]*4
        for endpoint in ([0., 0., 0., 0., 1.], [0., 0., 0.], [float("nan"), 0., 0., 0.],
                         [float("inf"), 0., 0., 0.], [[0.], [0.], [0.], [0.]]):
            with self.assertRaises(ValueError):
                pde.exact_endpoint_witness(initial, endpoint, [initial], [Q(1)], [0.])
        with self.assertRaises(ValueError):
            pde.exact_endpoint_witness(initial, initial, [[0.]*5], [Q(1)], [0.])
        with self.assertRaises(ValueError):
            pde.exact_endpoint_witness([0.]*3, initial, [initial], [Q(1)], [0.])

    def test_iteration_limited_proposal_still_requires_exact_certificate(self):
        truth = [0.]*4
        initial = [1., .5, .3, .1]
        center = [.02, 0., 0., 0.]
        rsq = v2.actual_squared_error(center, truth)+Q(1, 10**8)
        corrected, cert = pde.joint_correction(initial, [center], [rsq], max_iterations=1)
        self.assertTrue(cert["certified"])
        self.assertLessEqual(v2.actual_squared_error(corrected, truth), v2.actual_squared_error(initial, truth))

    def test_negative_and_inconsistent_balls_rejected(self):
        with self.assertRaises(ValueError):
            pde.joint_correction([0.]*4, [[0.]*4], [Q(-1)])
        with self.assertRaises(ValueError):
            pde.joint_correction([0.]*4, [[0.]*4, [1., 0., 0., 0.]], [Q(0), Q(0)])
        with self.assertRaises(ValueError):
            pde.exact_endpoint_witness([0.]*4, [0.]*4, [[0.]*4], [Q(1)], [-1.])

    def test_inside_truth_enclosure_returns_noop(self):
        initial = [0., 0., 0., 0.]
        corrected, cert = pde.joint_correction(initial, [[0.]*4], [Q(1)], radius=.18)
        np.testing.assert_array_equal(corrected, initial)
        self.assertFalse(cert["committed"])
        self.assertTrue(cert["certified"])

    def test_exact_inside_gate_does_not_call_optimizer(self):
        initial = [.3, .1, .2, 0.]
        centers = [[0.]*4, [.1, 0., 0., 0.]]
        with patch("pht_abc_pinn_v3.pde.minimize", side_effect=AssertionError("optimizer must not run")):
            corrected, cert = pde.joint_correction(initial, centers, [Q(1), Q(1)])
        np.testing.assert_array_equal(corrected, initial)
        self.assertTrue(cert["early_noop"])
        self.assertFalse(cert["solver_called"])
        self.assertIsNone(cert["solver_success"])
        self.assertEqual(cert["solver_iterations"], 0)
        self.assertEqual(cert["witness_sum"], ["0", "1"])
        self.assertEqual(cert["qcert"], ["0", "1"])

    def test_exact_gate_uses_all_balls_and_no_float_membership_tolerance(self):
        initial = [1., 0., 0., 0.]
        center = [0.]*4
        boundary_sq = v2.actual_squared_error(initial, center)
        with patch("pht_abc_pinn_v3.pde.minimize", side_effect=AssertionError("optimizer must not run")):
            _, boundary = pde.joint_correction(initial, [center], [boundary_sq])
        self.assertTrue(boundary["early_noop"])
        # The first ball contains initial, but the second radius is smaller than
        # the exact distance by an amount that disappears in binary64.
        smaller = boundary_sq-Q(1, 10**30)
        self.assertEqual(float(smaller), float(boundary_sq))
        with patch("pht_abc_pinn_v3.pde.minimize", wraps=pde.minimize) as solver:
            _, outside = pde.joint_correction(initial, [center, center], [Q(1), smaller])
        self.assertTrue(solver.called)
        self.assertFalse(outside["early_noop"])
        self.assertTrue(outside["solver_called"])

    def test_gate_toggle_preserves_exact_endpoints_and_bounds(self):
        truth = [0.]*4
        cases = [([.3, .1, .2, 0.], [[0.]*4], [Q(1)]),
                 ([1., .5, .3, .1], [[.02, 0., 0., 0.], [-.01, 0., 0., 0.]],
                  [v2.actual_squared_error(w, truth)+Q(1, 10**8)
                   for w in [[.02, 0., 0., 0.], [-.01, 0., 0., 0.]]])]
        for initial, centers, rsq in cases:
            enabled, a = pde.joint_correction(initial, centers, rsq, early_noop=True)
            disabled, b = pde.joint_correction(initial, centers, rsq, early_noop=False)
            np.testing.assert_array_equal(enabled, disabled)
            self.assertTrue(b["solver_called"])
            self.assertFalse(b["early_noop"])
            for endpoint, cert in [(enabled, a), (disabled, b)]:
                self.assertTrue(cert["certified"])
                self.assertTrue(np.all(endpoint >= np.asarray(initial)-.18))
                self.assertTrue(np.all(endpoint <= np.asarray(initial)+.18))
                change = v2.actual_squared_error(endpoint, truth)-v2.actual_squared_error(initial, truth)
                self.assertLessEqual(change, 0)
                if cert["committed"]:
                    qcert = Q(*map(int, cert["qcert"]))
                    s = Q(*map(int, cert["witness_sum"]))
                    self.assertLessEqual(change, qcert/(2*s))

    def test_truth_outside_output_envelope_still_allows_valid_improvement(self):
        truth = [0., 0., 0., 0.]
        initial = np.array([1., .5, .3, .1])
        centers = [[.02, 0., 0., 0.], [-.01, 0., 0., 0.]]
        radii = [v2.actual_squared_error(w, truth)+Q(1, 10**8) for w in centers]
        corrected, cert = pde.joint_correction(initial, centers, radii, radius=.18)
        self.assertTrue(np.any(np.asarray(truth) < initial-.18))
        self.assertTrue(cert["committed"])
        self.assertTrue(np.all(corrected >= initial-.18) and np.all(corrected <= initial+.18))
        self.assertLess(v2.actual_squared_error(corrected, truth), v2.actual_squared_error(initial, truth))

    def test_unconstrained_joint_matches_projection_minimax_identity(self):
        # Projection is computed independently in orthonormal L2 coordinates.
        chol = np.linalg.cholesky(v2.GRAM).T
        inv = np.linalg.inv(chol)
        v = np.array([.04, .025, 0., 0.])
        balls = np.array([[0., 0., 0., 0.], [.015, 0., 0., 0.]])
        radii = np.array([.025, .022])
        current = inv@v
        centers = np.array([inv@w for w in balls])
        rsq = [Q(float(x))**2 for x in radii]
        constraints = [{"type": "ineq", "fun": lambda z, w=w, r=r: r*r-np.sum((z-w)**2),
                        "jac": lambda z, w=w: -2*(z-w)} for w, r in zip(balls, radii)]
        projected = minimize(lambda z: (np.sum((z-v)**2), 2*(z-v)), balls.mean(0), jac=True,
                             constraints=constraints, method="SLSQP", options={"ftol": 1e-14, "maxiter": 200}).x
        corrected, cert = pde.joint_correction(current, centers, rsq, radius=100.)
        self.assertTrue(cert["committed"])
        self.assertLess(np.linalg.norm(chol@corrected-projected), 2e-5)
        self.assertAlmostEqual(cert["upper"], -float(np.sum((v-projected)**2)), delta=2e-8)

    def test_objective_gradient_matches_independent_finite_difference(self):
        rng = np.random.default_rng(117)
        directions = .18*np.eye(4)
        initial = rng.normal(0, .3, 4)
        centers = rng.normal(0, .2, (3, 4))
        rsq = np.array([.05, .07, .1])
        x = np.r_[rng.normal(0, .2, 4), [.2, .3, .4]]
        f, gc, gm = pde._joint_objective(x[:4], x[4:], directions, initial, centers, rsq, centers[0])
        analytic = np.r_[gc, gm]
        numerical = []
        for i in range(len(x)):
            h = np.zeros(len(x)); h[i] = 1e-6
            fp = pde._joint_objective((x+h)[:4], (x+h)[4:], directions, initial, centers, rsq, centers[0])[0]
            fm = pde._joint_objective((x-h)[:4], (x-h)[4:], directions, initial, centers, rsq, centers[0])[0]
            numerical.append((fp-fm)/2e-6)
        np.testing.assert_allclose(analytic, numerical, atol=1e-10, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
