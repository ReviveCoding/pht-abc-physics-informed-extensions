import math
import unittest

import numpy as np

from pht_abc_pinn.vision import (
    PotentialNMSGraph, box_parameters, generate_data, hard_nms,
    hoeffding_upper, interval_iou_upper, pairwise_iou, scene_loss,
)


class VisionContracts(unittest.TestCase):
    def test_observations_do_not_contain_ground_truth(self):
        data = generate_data(30, 71)
        self.assertFalse(hasattr(data.observations, "labels"))
        self.assertGreater(np.mean(abs(data.observations.geometry - data.labels)), 0.1)
        self.assertTrue(np.all(data.observations.inflated[:, :2] <= data.observations.raw[:, :2]))
        self.assertTrue(np.all(data.observations.inflated[:, 2:] >= data.observations.raw[:, 2:]))

    def test_interval_upper_over_affine_family(self):
        rng = np.random.default_rng(42)
        lower = rng.uniform(-5, 5, (12, 2))
        base = np.column_stack((lower, lower + rng.uniform(2, 5, (12, 2))))
        endpoint = base + rng.uniform(-.7, .7, base.shape)
        upper = interval_iou_upper(base, endpoint)
        for _ in range(60):
            boxes = base + rng.uniform(0, 1, (12, 1)) * (endpoint - base)
            self.assertTrue(np.all(pairwise_iou(boxes, boxes) <= upper + 1e-12))

    def test_outward_suppression_cascade(self):
        base = np.array([[0, 0, 1, 1], [.4, 0, 1.4, 1], [.8, 0, 1.8, 1]])
        endpoint = base.copy()
        endpoint[0, 0] = -1
        graph = PotentialNMSGraph(base, endpoint, [3, 2, 1])
        self.assertEqual(hard_nms(base, [3, 2, 1]).tolist(), [0, 2])
        self.assertEqual(graph.recompute(endpoint, [0]).tolist(), [0, 1])
        self.assertEqual(graph.descendants([0]).tolist(), [0, 1, 2])

    def test_components_and_descendants_match_full_nms(self):
        rng = np.random.default_rng(12)
        base = np.array([[0, 0, 2, 2], [.4, 0, 2.4, 2], [4, 4, 6, 6], [4.3, 4, 6.3, 6]], float)
        endpoint = base + rng.uniform(-.1, .1, base.shape)
        scores = np.array([.9, .8, .9, .8])  # Also tests deterministic ties.
        graph = PotentialNMSGraph(base, endpoint, scores)
        for _ in range(30):
            changed = rng.choice(4, 2, replace=False)
            candidate = base.copy()
            candidate[changed] += rng.uniform(0, 1, (2, 1)) * (endpoint[changed] - base[changed])
            expected = hard_nms(candidate, scores)
            np.testing.assert_array_equal(graph.recompute(candidate, changed), expected)
            np.testing.assert_array_equal(graph.component_nms(candidate), expected)

    def test_rejects_outside_verified_family_and_undeclared_changes(self):
        base = np.array([[0, 0, 1, 1], [4, 4, 5, 5]], float)
        endpoint = base + np.array([[-.2, -.2, .2, .2], [-.2, -.2, .2, .2]])
        graph = PotentialNMSGraph(base, endpoint, [.9, .8])
        with self.assertRaises(ValueError):
            graph.recompute(endpoint, [0])
        with self.assertRaises(ValueError):
            graph.recompute(base + 2 * (endpoint - base), [0, 1])

    def test_component_traversal_cannot_reorder_equal_scores(self):
        # A chain whose breadth-first order is 0,2,3,1; ties must stay 0,1,2,3.
        base = np.array([[0, 0, 2, 2], [3, 0, 5, 2], [1, 0, 3, 2], [2, 0, 4, 2]], float)
        graph = PotentialNMSGraph(base, base, np.ones(4))
        self.assertEqual(hard_nms(base, np.ones(4)).tolist(), [0, 1])
        self.assertEqual(graph.component_nms(base).tolist(), [0, 1])

    def test_degenerate_interval_area_stays_conservative(self):
        base = np.array([[0, 0, 1, 1], [3, 0, 4, 1]], float)
        endpoint = base + np.array([[2, 0, 2, 0], [-2, 0, -2, 0]])
        upper = interval_iou_upper(base, endpoint)
        self.assertTrue(np.all(np.isfinite(upper)))
        self.assertTrue(np.all(upper == 1))

    def test_matching_loss_jump_inside_nms_stable_region(self):
        truth = np.array([[0, 0, 1, 1]], float)
        first = np.array([[-.9, 0, 1, 1]])
        second = np.array([[-1.1, 0, 1, 1]])
        self.assertEqual(len(hard_nms(first, [.9])), 1)
        self.assertEqual(len(hard_nms(second, [.9])), 1)
        self.assertEqual(scene_loss(first, truth, [.9], np.array([0])), 0)
        self.assertEqual(scene_loss(second, truth, [.9], np.array([0])), 1)

    def test_hoeffding_example(self):
        n = math.floor(2 * math.log(2400) / .01 ** 2) + 1
        self.assertEqual(n, 155665)
        self.assertLess(hoeffding_upper(np.full(n, -.02), 20, 3, .025), -.01)
        self.assertGreaterEqual(hoeffding_upper(np.full(n - 1, -.02), 20, 3, .025), -.01)

    def test_invalid_boxes_rejected(self):
        with self.assertRaises(ValueError):
            box_parameters(np.array([[0, 0, 0, 1]]))


if __name__ == "__main__":
    unittest.main()
