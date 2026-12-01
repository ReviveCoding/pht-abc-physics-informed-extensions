import unittest
from unittest.mock import patch

import numpy as np
from pht_abc_pinn_v13 import bdd, cmapss, outer, pde, vision
from pht_abc_pinn_v13.bdd_inputs import CATEGORIES


class CmapssContracts(unittest.TestCase):
    def setUp(self):
        self.history = np.arange(350.0, dtype=np.float32).reshape(50, 7)

    def sample(self, condition, unit=1, historical=False):
        return cmapss.perturb(
            self.history, condition, unit, np.random.default_rng(12), historical
        )

    def test_operating_shift_moves_only_three_channels_at_all_times(self):
        clean, _, _ = self.sample("clean")
        shifted, cut, ratio = self.sample("opshift")
        expected = np.zeros_like(clean)
        expected[:, :3] = 1.5
        np.testing.assert_array_equal(shifted - clean, expected)
        self.assertEqual((cut, ratio), (0, 1.0))
        self.assertEqual(self.history[-1, -1], 349.0)

    def test_legacy_axis_control_has_exactly_three_affected_times(self):
        clean, _, _ = self.sample("clean")
        old, _, _ = self.sample("opshift", historical=True)
        np.testing.assert_array_equal((old - clean)[:3], np.full((3, 7), 1.5))
        np.testing.assert_array_equal(old[3:], clean[3:])

    def test_short_prefix_returns_true_endpoint_and_label_offset(self):
        z, k, ratio = self.sample("short")
        self.assertEqual(k, 12)
        np.testing.assert_equal(z[-1], self.history[37])
        self.assertEqual(ratio, 38 / 50)

    def test_missing_channels_rotate_with_engine_and_noise_repeats(self):
        a, _, _ = self.sample("missing", 1)
        b, _, _ = self.sample("missing", 2)
        self.assertTrue((a[:, 3] == 0).all() and (b[:, 6] == 0).all())
        self.assertFalse((a[:, :3] == 0).any())
        np.testing.assert_equal(self.sample("noisy")[0], self.sample("noisy")[0])

    def test_guard_counts_distinct_engines(self):
        thresholds = dict(missing=2.0, noise=2.0, short=-1.0, op=2.0)
        dv = dict(
            y=np.zeros(60),
            p=dict(hgb=np.ones(60), gru=np.zeros(60)),
            d=np.zeros((60, 4)),
            units=np.zeros(60),
        )
        chosen = cmapss.calibrated_specialists(
            {"clean": dv},
            {
                "clean": "gru",
                "short": "hgb",
                "missing": "hgb",
                "noisy": "hgb",
                "opshift": "hgb",
            },
            thresholds,
        )
        self.assertEqual(set(chosen.values()), {"hgb"})


class VisionContracts(unittest.TestCase):
    def test_joint_shift_is_excluded_from_point_policy_training(self):
        self.assertEqual(
            set(vision.MARGINAL), {"id", "geometry_bias", "detection_range_shift"}
        )

    def test_one_missed_object_fails_the_whole_scene(self):
        p = np.tile([0.0, 0.0, 2.0, 2.0], (6, 1))
        t = p.copy()
        t[1, 2] = 3.0
        r = outer.measure(p, t, np.ones_like(p), 0.1)
        self.assertEqual((r["covered"], r["scenes"], r["objects"]), (1, 2, 6))

    def test_nms_uses_stable_score_order(self):
        b = np.array([[0, 0, 2, 2], [0, 0, 2, 2], [6, 6, 8, 8]], float)
        np.testing.assert_equal(bdd.keep_nms(b, np.array([0.8, 0.8, 0.7])), [0, 2])

    def test_matches_are_one_to_one_and_skip_crowd_targets(self):
        boxes = np.array([[0, 0, 2, 2], [0, 0, 2, 2], [6, 6, 8, 8]], float)
        frame = (boxes, boxes.copy(), np.array([0.9, 0.8, 0.7]), np.array([2, 2, 2]))
        gt = [[2, 0, 0, 2, 2, 0], [2, 6, 6, 8, 8, 1]]
        p, t, idx = bdd.matches(frame, gt, dict.fromkeys(CATEGORIES, 0.0))
        np.testing.assert_equal(p, t)
        np.testing.assert_equal(idx, [0])

    def test_official_ap_preserves_the_empty_image_and_class_mapping(self):
        boxes = np.tile([0.0, 0.0, 2.0, 2.0], (7, 1))
        classes = np.array(list(CATEGORIES))
        det = dict(
            p=(boxes, boxes.copy(), np.ones(7), classes),
            empty=(boxes[:0], boxes[:0], np.ones(0), classes[:0]),
        )
        gt = dict(p=[[int(c), 0, 0, 2, 2, 0] for c in classes], empty=[])
        result = bdd.measure(["empty", "p"], det, gt, dict.fromkeys(CATEGORIES, 0.0))
        self.assertEqual(set(result), set(CATEGORIES))
        for row in result.values():
            self.assertAlmostEqual(row["ap"], 1.0)
            self.assertEqual(row["gt"], 1)


class PdeContracts(unittest.TestCase):
    def test_initial_certificate_stops_without_a_newton_step(self):
        L, _, q, lam = pde.ref._grid(8)
        z = np.zeros(64)
        _, bound, it, fb = pde.solve(L, q, lam, np.ones(6), z, z, 1e-8, 6)
        self.assertEqual((bound, it, fb), (0.0, 0, 0))

    def test_failed_first_solve_is_charged_before_cold_restart(self):
        L, B, q, lam = pde.ref._grid(8)
        p = np.ones(6)
        z = np.zeros(64)
        setup = (L, B, q, lam, None, None, None, None)
        settings = (None, None, {}, {})
        with (
            patch.object(pde.ref, "_predict", return_value=z[:, None]),
            patch.object(
                pde, "solve", side_effect=[(z, 1.0, 6, 1), (z, 0.0, 2, 0)]
            ) as solve,
        ):
            _, bound, steps, linear, fallback, _, ns = pde.request(
                "warm", setup, settings, p, z, 1e-8, None, None
            )
        self.assertEqual(solve.call_count, 2)
        self.assertEqual((bound, steps, linear, fallback), (0.0, 8, 1, True))
        self.assertGreater(ns, 0)


if __name__ == "__main__":
    unittest.main()
