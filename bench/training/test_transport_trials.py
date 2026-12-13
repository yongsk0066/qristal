"""Checks for the paired, conditional metric intervention."""

import copy
from pathlib import Path
import unittest

from action_trials import PARENTS, VIEWS
from decision_replay import Result, load as reference, scan
from fit_transport import admission, extra, features, preserves_next_view
from transport_trials import load, project, split, validate_pairs


@unittest.skipUnless(
    all(Path(__file__).with_name(f"{key}_trials.json.gz").is_file() for key in ('action', 'transport')),
    "optional archival replay requires trial_archives.py --source",
)
class PairedArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load()
        cls.first = next((r, v) for r in cls.rows if r["pose"]
                         for v in VIEWS if r["views"][v]["phase"] == r["phase"][v]["phase"] == 4)

    def test_shared_detector_and_parent(self):
        row, v = self.first
        src = next(r for r in reference() if r["key"] == row["key"])
        self.assertEqual(validate_pairs([row], [src]), 1)
        self.assertEqual(len({r["parent"] for r in self.rows}), PARENTS)
        for k in ("pixels", "label", "parent", "key", "campaign", "family"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                validate_pairs([dict(row, **{k: "changed"})], [src])
        for k in ("sites", "pitch", "n", "prepare_us", "sites_us"):
            bad = copy.deepcopy(row)
            bad["phase"][v][k] += 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                validate_pairs([bad], [src])
        bad = copy.deepcopy(row)
        bad["phase"][v] = dict(phase=2, us=0)
        with self.assertRaises(ValueError):
            validate_pairs([bad], [src])

    def test_projection_hides_unmeasured_outcomes(self):
        row, _ = self.first
        baseline = project([row], "phase")
        shadow = dict(row, views={"fake": True}, reciprocal=None)
        self.assertEqual(baseline, project([shadow], "phase"))
        self.assertNotIn("phase", baseline[0])
        self.assertNotIn("reciprocal", baseline[0])
        self.assertEqual(baseline[0]["views"], row["phase"])
        z = [1.] * 12
        self.assertEqual(len(features([5.] * 17, z, 9200, Result(15, 0))), 34)
        self.assertFalse(admission(2402, z))
        self.assertTrue(admission(2403, z))

    def test_missing_refit_cost_is_rejected(self):
        row, v = self.first
        src = next(r for r in reference() if r["key"] == row["key"])
        bad = copy.deepcopy(row)
        bad["reciprocal"][v].pop("after_phase_us")
        with self.assertRaises(ValueError):
            validate_pairs([bad], [src])


class PairedInterventions(unittest.TestCase):
    def test_measured_prefix_preserves_next_view(self):
        z = [0] * 12
        z[3], z[9], z[11] = 100, 4800, 1700
        r = Result(4201, 0, .70, reads=3)
        self.assertFalse(preserves_next_view(13500, z, r))
        self.assertTrue(preserves_next_view(13501, z, r))
        z[3] = 1900
        self.assertFalse(preserves_next_view(17099, z, r))
        self.assertTrue(preserves_next_view(17100, z, r))
        self.assertFalse(preserves_next_view(24000, z, Result(0, 0, .90)))
        self.assertFalse(preserves_next_view(24000, z, Result(1000, 0, .69, reads=1)))
        self.assertFalse(preserves_next_view(24000, z, Result(1000, 0, float("nan"), reads=1)))

    def test_cost_is_conditional_and_paired(self):
        pending = {}
        split(["REFIT N 155"], pending)
        self.assertEqual(pending, {"N": 155})
        for bad in ("REFIT N 180", "REFIT Z 9", "REFIT D -2", "REFIT R 0"):
            with self.subTest(row=bad), self.assertRaises(ValueError):
                split([bad], pending)
        observed = dict(phase=4, sites_us=120)
        g = dict(phase=3, us=310)
        self.assertEqual(extra(observed, g).us, 190)
        self.assertEqual(extra(observed, dict(g, after_phase_us=155)).us, 155)

    def test_order_has_no_effect_on_solver_identity(self):
        a = "ENTRY 3"
        arms = ["B GRAPH N 45", "SOLVE x", "Q MISS N 28 3", "D GRAPH N 47", "SOLVE j"]
        b = split([a, *arms])
        self.assertEqual(b, split([a, *arms[2:], *arms[:2]]))
        self.assertEqual(b[0], [a, "GRAPH N 45", "SOLVE x"])
        with self.assertRaises(ValueError):
            split([a, "SOLVE x"])
        with self.assertRaises(ValueError):
            split(["ALL GRAPH N 45"])

    def test_detector_is_paid_exactly_once(self):
        d = dict(phase=4, sites_us=2300, us=4300)
        self.assertEqual(extra(d, dict(phase=3, us=2850)), Result(550, 0))
        b = dict(phase=4, us=2900, conflicts=6, edges=40,
                 solves={"A": dict(us=160, paired=0, reads={})})
        self.assertEqual(extra(d, b).us, 760)
        self.assertEqual(extra(d, dict(b, us=3900)).us, 1760)

    def test_alternate_only_after_completed_first_miss(self):
        calls = []

        def trial(i, v, x, z, time, r):
            calls.append((v, time, r.us))
            return 130, -1

        def evaluate(first, limit=22000):
            cases = [(0, [60., 63., 67., 61.],
                      {v: dict(key=v, us=2400, z=[], trials=[Result(500, first if v == "R" else 1)],
                               ref=[0]) for v in VIEWS})]
            return scan(cases, limit, 0, lambda *_: "RCD", alternate=trial)[0]

        for first in (-1, 1):
            self.assertEqual(evaluate(first)[1:], (first, 2900, False, "R"))
        self.assertEqual(evaluate(0, 2800)[1:], (0, 2800, True, "R"))
        self.assertEqual(evaluate(0, 2900)[1:], (0, 2900, False, "R"))
        self.assertFalse(calls)
        self.assertEqual(evaluate(0, 2990)[1:], (0, 2990, True, "R"))
        self.assertEqual(evaluate(0)[1:], (-1, 3030, False, "R"))
        self.assertEqual(calls, [("R", 90, 500), ("R", 19100, 500)])


if __name__ == "__main__":
    unittest.main()
