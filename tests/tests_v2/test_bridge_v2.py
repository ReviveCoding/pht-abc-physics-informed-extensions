import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pht_abc_pinn.nn import MLP
from pht_abc_pinn.uq import FrozenScore
from pht_abc_pinn_v2.uq import PassiveTaskOracle
from pht_abc_pinn_v2.bridge import (
    CONFIG, horizon_requirement, initial_followup, load_frozen_predictor,
    run_one_policy,
)


class PHTUQBridgeContracts(unittest.TestCase):
    def fixture(self):
        prediction = np.full(39, 20.)
        scale = 2.
        lifetimes = prediction - .2 * scale
        follow = prediction - scale * np.linspace(.6, 1.2, 39)
        return prediction, lifetimes, follow, scale

    def call(self, policy="rank_cost", test_lifetime=19.6, test_prediction=20.):
        prediction, lifetimes, follow, scale = self.fixture()
        return run_one_policy(prediction, lifetimes, follow, np.zeros(39), scale,
                              "checkpoint-test", "cohort-test", "future-plan-test",
                              test_prediction, test_lifetime, 9., policy, 17)

    def test_actual_saved_network_is_loaded_and_hashed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pht" / "models" / "clock_101_nonlinear_clock_11.npz"
            model = MLP(1, [8], 1, 11)
            model.save(path)
            clock, info = load_frozen_predictor(Path(directory) / "bridge", 101)
            self.assertEqual(info["checkpoint_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            for actual, expected in zip(clock.net.parameters, model.parameters):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(float(clock(np.array([0.]))[0]), 1.)

    def test_missing_checkpoint_does_not_silently_train_or_use_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_frozen_predictor(Path(directory) / "bridge", 101)

    def test_beta_planner_is_never_called_for_bridge_policies(self):
        with patch("pht_abc_pinn_v2.uq.pass_cost_scores", side_effect=AssertionError("No beta model")), \
             patch("pht_abc_pinn_v2.uq.planning_posterior", side_effect=AssertionError("No beta model")), \
             patch("pht_abc_pinn_v2.uq.conditional_planning_lifetimes", side_effect=AssertionError("No beta model")):
            for policy in CONFIG["policies"]:
                result, traces, checks = self.call(policy)
                self.assertTrue(result["horizon_attained"])
                self.assertGreater(len(traces), 0)
                self.assertEqual(sum(v for k, v in checks.items() if k != "checked_states"), 0)
        with self.assertRaises(ValueError):
            self.call("diagnostic_rollout")

    def test_test_outcome_cannot_change_acquisition_actions(self):
        first, a, _ = self.call(test_lifetime=1.)
        second, b, _ = self.call(test_lifetime=100.)
        for key in ["initial_q", "final_q", "cost", "queries", "required_horizon", "target_quantile"]:
            self.assertEqual(first[key], second[key])
        self.assertEqual([(x["index"], x["planned_duration"]) for x in a],
                         [(x["index"], x["planned_duration"]) for x in b])
        self.assertNotEqual(first["covered"], second["covered"])

    def test_true_lifetime_is_not_used_to_construct_requested_initial_followup(self):
        predictions = np.array([0., .1, 20., 30.])
        requested = initial_followup(predictions, 2., np.random.default_rng(2))
        self.assertTrue(np.all(requested >= 0))
        self.assertTrue(np.all(requested <= predictions))
        np.testing.assert_array_equal(requested, initial_followup(predictions, 2., np.random.default_rng(2)))

    def test_rank_cost_hits_target_and_stops_at_true_observed_path(self):
        result, traces, checks = self.call()
        prediction, _, follow, scale = self.fixture()
        target = result["target_quantile"]
        upper = np.maximum((prediction - follow) / scale, 0)
        need = 36 - int(np.sum(upper <= target + 1e-12))
        durations = (upper[upper > target + 1e-12] - target) * scale
        expected = np.sort(durations)[:need].sum() + need * .02 * scale
        self.assertAlmostEqual(result["cost"], expected, places=10)
        self.assertEqual(result["queries"], need)
        self.assertEqual(checks["checked_states"], need + 1)
        self.assertTrue(all(x["quantile"] > target + 1e-12 for x in traces[:-1]))
        self.assertLessEqual(traces[-1]["quantile"], target + 1e-12)

    def test_future_plan_change_is_rejected(self):
        score = FrozenScore(np.array([2.]), np.array([1.]))
        oracle = PassiveTaskOracle([3.], [0.], [0.], score, plan_id="fixed-load")
        with self.assertRaises(ValueError):
            oracle.observe(0, .1, 1., plan_id="changed-load")

    def test_zero_horizon_is_vacuous_and_requires_no_query(self):
        required, target = horizon_requirement(.5, 2.)
        self.assertEqual(required, 0.)
        self.assertEqual(target, .25)
        result, traces, checks = self.call(test_prediction=.5)
        self.assertEqual(result["cost"], 0.)
        self.assertEqual(traces, [])
        self.assertTrue(result["horizon_attained"])
        self.assertEqual(result["stop_reason"], "zero_required_horizon_no_acquisition")
        self.assertEqual(sum(v for k, v in checks.items() if k != "checked_states"), 0)


if __name__ == "__main__":
    unittest.main()
