"""Regression tests for the acquisition cohort and replay semantics."""
import copy
from pathlib import Path
import tempfile
import unittest
import gzip

import numpy as np

from analyze_address import admitted, compare
from analyze_continuation import observed, decide
from fit_schedule import (first_hit, load, prior, probe, reference, region, replay,
                          validate, weights, VIEWS)


def record():
    row = dict(key="scene", pixels="pixels", campaign="synthetic", parent="A",
               family=1, label="hash", span=[32, 58, 61], refine_us=2, observations={})
    for v, phase in zip(VIEWS, [-2, -1, 8, 9, 9]):
        # [solve, bounded read, full read, bounded hit, full hit, score, corners, votes]
        values = {tag: [7, 3, 8, 0, 0, .80, 120, 50]
                  for tag in ["J", "j", prior(v), prior(v).lower()]}
        values["T"] = [0, 3, 8, 0, 0, .20, 125, 45]
        row["observations"][v] = dict(phase=phase, us=100, conflicts=1,
                                      edges=20, addresses=values)
    return row


class ReplayTests(unittest.TestCase):
    def test_source_split_and_missing_poses(self):
        a = record()
        b = dict(a, campaign="augmented", pixels="other")
        c = dict(key="miss", pixels="gray", campaign="synthetic", parent="C",
                 family=2, label="another payload")
        validate([a, b, c])
        np.testing.assert_allclose(weights([a, b, c]), [.5, .5, 1])
        self.assertEqual(region(c), -1)
        self.assertFalse(replay([c])[1].any())
        for bad in [dict(b, family=2), dict(b, pixels="pixels"), dict(b, parent="B")]:
            with self.assertRaises(ValueError):
                validate([a, bad])

    def test_order_at_budget_and_scale_boundaries(self):
        self.assertEqual(region(record()), 1)
        self.assertEqual(region(dict(record(), span=[32, 40, 63])), 0)
        self.assertEqual(region(dict(record(), span=[45, 61, 98])), 3)
        self.assertEqual(region(dict(record(), span=[60, 72, 99])), 2)
        self.assertEqual(reference(3, 16_999), "RCM")
        self.assertEqual(reference(3, 17_000), "CRN")
        self.assertEqual(reference(3, 28_000), "CRD")
        self.assertEqual(reference(1, 28_000), "MDC")
        with self.assertRaises(ValueError):
            reference(-1, 20_000)

    def test_corrupt_policy_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "observations.gz"
            path.write_bytes(gzip.compress(b"[]"))
            with self.assertRaisesRegex(ValueError, "Unknown collection"):
                load(path)

    def test_invalid_read_or_partial_menu_is_rejected(self):
        a = record()
        for change in ("cost", "missing", "nonfinite"):
            row = copy.deepcopy(a)
            values = row["observations"]["C"]["addresses"]
            if change == "missing":
                del values["j"]
            elif change == "nonfinite":
                values["W"][5] = float("nan")
            else:
                values["W"][1] = -1
            with self.assertRaises(ValueError):
                validate([row])

    def test_first_hit_pays_only_once_per_observed_phase(self):
        observations = record()["observations"]
        trials = {"R": (7, True), "M": (5, False), "D": (5, False)}
        self.assertEqual(first_hit(observations, trials, "MDR"), (12, True))
        self.assertEqual(first_hit(observations, trials, "RMD"), (7, True))

    def test_continuation_does_not_see_untried_reads_or_other_views(self):
        row = record()
        views = row["observations"]
        values = views["M"]["addresses"]
        values["Z"][5] = .60
        values["z"][5] = .98
        initial = observed(row, "M", 300)
        # .60 never unlocks a sparse reread. The other view has not run.
        self.assertEqual(initial["best_support"], .60)
        values["z"][4] = 1
        views["R"]["addresses"]["J"][5] = 1.
        self.assertEqual(observed(row, "M", 300), initial)
        self.assertIsNone(observed(row, "M", 30))
        values["Z"][4] = values["Z"][3] = 1
        self.assertIsNone(observed(row, "M", 300))

    def test_held_out_labels_do_not_influence_continuation(self):
        train = np.arange(45) < 40
        u = np.zeros((45, 3))
        u[:20, 1], u[20:40, 2] = 1., 1.
        x = dict(time_left_ms=np.arange(45), edges=np.ones(45),
                 conflict=np.zeros(45), best_support=np.zeros(45))
        a, why = decide(train, u, x, np.ones(45), 0)
        self.assertEqual(why, "time_left_ms<20")
        u[40:, 0] = 100
        b, _ = decide(train, u, x, np.ones(45), 0)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue((b[40:] == 2).all())

    def test_admission_and_alternate_order_charge_the_first_observation(self):
        row = record()
        plan, x = admitted(row, 34_000)
        self.assertEqual(plan, "MDC")
        self.assertEqual(x, dict(time_left_ms=33.9, edges=20, conflict=.05))
        # D and M share a phase. C remains a distinct measurement.
        row["observations"]["C"]["addresses"]["T"][3:5] = [1, 1]
        self.assertEqual(compare(row, plan, ""), (203, True))
        row["observations"]["M"]["addresses"]["Z"][3:5] = [1, 1]
        self.assertEqual(compare(row, plan, "L"), (115, True))
        self.assertEqual(compare(row, plan, "TL"), (118, True))
        self.assertEqual(admitted(row, 34_000), (plan, x))
        with self.assertRaises(ValueError):
            compare(row, plan, "LL")

    def test_subset_reuses_solution_and_an_unobserved_view_is_a_miss(self):
        a = record()
        a["observations"]["M"]["addresses"]["z"][4] = 1
        # T bounded 3 + solve 7 + two full reads 8 each
        self.assertEqual(probe(a, "M"), (126, True))
        self.assertEqual(probe(a, "M", sparse=1), (118, False))
        self.assertEqual(probe(a, "M", rescue=1), (116, False))
        a["observations"]["M"] = dict(phase=9, us=95, addresses={})
        validate([a])
        self.assertEqual(probe(a, "M"), (95, False))


if __name__ == "__main__":
    unittest.main()
