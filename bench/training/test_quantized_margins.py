import unittest

import numpy as np

from quantized_margins import cuts, max_surplus, slack_loss


class MarginTests(unittest.TestCase):
    def test_clamping_can_remove_a_small_positive_margin(self):
        v = np.array([[1.2, 5.7], [.2, .3]])
        q = np.maximum(1, np.rint(v))
        results = cuts(v, q, np.ones(2), np.array([1, -1]))
        self.assertGreater(results[0, 0], 0.)
        self.assertEqual(results[0, 1], 0.)
        self.assertEqual(results[0, 3], 0.)
        self.assertEqual(results[1, 3], 1.)
        self.assertAlmostEqual(results[1, 2], 5 / 7)

    def test_best_possible_sign_uses_each_box_endpoint(self):
        b = np.array([[.2, .8], [.5, .5]])
        gain = np.array([[.2, -.8], [.5, .5]])
        a = .25 * b - gain
        bounds = [(.25, .5), (.75, 1.)]
        self.assertTrue(np.allclose(max_surplus(a, b, bounds, 0.), [-.5, .75]))
        self.assertTrue(np.allclose(max_surplus(a, b, bounds, .25), [-.675, .5625]))

    def test_fixed_mass_gradient(self):
        x = np.array([.5, .6])
        a = np.array([[.2, -.1], [-1., .1]])
        args = (np.array([.4, .55]), a, np.array([.3, .7]))
        _, grad = slack_loss(x, *args)
        for k in range(len(x)):
            d = np.eye(2)[k] * 1e-6
            diff = slack_loss(x + d, *args)[0] - slack_loss(x - d, *args)[0]
            self.assertAlmostEqual(grad[k], diff / 2e-6, places=6)
