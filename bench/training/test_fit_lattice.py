"""Small exact examples for the offline region objective."""

from itertools import product
import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from fit_lattice import margin_loss, region_constraints


class SignedCutTests(unittest.TestCase):
    def test_lower_bound_on_all_integer_shifts_of_a_triangle(self):
        # Three oriented edges. Include a nonzero residual and unequal reliabilities.
        inc = np.array([[-1, 1, 0], [0, -1, 1], [-1, 0, 1]])
        weight = np.array([4, 3, 1])
        residual = np.array([0, 0, -1])

        def margin(h):
            shift = inc @ h
            gap = weight @ (np.abs(residual + shift) - np.abs(residual))
            return gap / (weight @ np.abs(shift))

        values = [margin(h) for h in product([0, 1], repeat=3) if max(h) != min(h)]
        gamma = min(values)
        self.assertGreater(gamma, 0)
        for h in product(range(-3, 4), repeat=3):
            if min(h) != max(h):
                self.assertGreaterEqual(margin(h), gamma)

    def test_fitted_gradient_and_scale_invariance(self):
        # Five edges from one side of a region to the other. The first
        # four observations favor a one-unit step and the last opposes it.
        x = np.array([[2], [2], [2], [2], [3]], dtype=np.float32)
        tree = DecisionTreeClassifier(max_depth=1, random_state=7).fit(x, [1, 1, 1, 1, 0])
        start = np.zeros((5, 2), dtype=int)
        end = start.copy()
        end[:, 0] = 1
        residual = start.copy()
        residual[:4, 0] = -1
        a, b = region_constraints(tree, [(x, residual, start, end)])
        self.assertEqual(a.shape, (2, 3))
        prior = np.array([0.4, 0.45, 0.7])
        c = np.array([0.5, 0.5, 0.8])
        expected = (0.25 - (3 * 0.8 - 8 * 0.5) / (3 * 0.8 + 8 * 0.5))
        np.testing.assert_allclose((a @ c) / (b @ c), [-0.75, expected])
        np.testing.assert_allclose((a @ (0.7 * c)) / (b @ (0.7 * c)), (a @ c) / (b @ c))
        _, grad = margin_loss(c, prior, a, b)
        for j, delta in enumerate(np.eye(3) * 1e-6):
            right = margin_loss(c + delta, prior, a, b)[0]
            left = margin_loss(c - delta, prior, a, b)[0]
            self.assertAlmostEqual(grad[j], (right - left) / 2e-6, places=6)


if __name__ == "__main__":
    unittest.main()
