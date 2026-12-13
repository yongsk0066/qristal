"""Interventions after a failed lattice probe, no image files required."""
import copy
from hashlib import sha256
import json
import unittest

import numpy as np

from fit_routes import design, oracle, score
from route_trials import ARMS, group, receipt

LABEL = sha256(b"\x00\x80").hexdigest()


def trials():
    x = [0.] * 34
    x[20] = 300
    observation = [3300, 1, 2, 1500, 3300, 0, 8]
    resources = [8667, 6000, 2, 18, 1, 65536]
    control = dict(row="0", deadline_ms="16", arm="control", policy="1",
                   start_us="8667", remaining_us="0", suffix_us="3111", status="Complete",
                   bytes="x0080", decisions="probe:compact:A:NoResult:3518:2",
                   x=json.dumps(x), observation=json.dumps(observation),
                   resources=json.dumps(resources))
    rows = [control]
    for t in (4500, 6000):
        # No dependence on the order of the arms. The control is measured
        # separately and cannot be substituted for the paired policy arm.
        for arm in reversed(ARMS):
            rows.append(dict(control, arm=arm, remaining_us=str(t), start_us=str(14667 - t),
                             bytes="-" if arm == "reciprocal" else "x0080",
                             status="BudgetLimited" if arm == "reciprocal" else "Complete",
                             suffix_us="5834" if arm == "next" else "5833"))
    return rows


def event():
    return group(0, 16, LABEL, trials())


class RouteTrials(unittest.TestCase):
    def test_deadline_includes_the_api_margin_once(self):
        inputs = [{"parent": "A", "family": "fold"}]
        ev = event()
        x, y, w, parent, _, prior, _, natural, slack = design(dict(inputs=inputs, events=[ev]))
        self.assertEqual(ev["control"][0], 1)
        np.testing.assert_array_equal(x[:, 29], [4500, 6000])
        np.testing.assert_array_equal(x[:, 29], slack)
        np.testing.assert_array_equal(natural, [False, True])
        # 14,667 search + 1,333 return margin. The late forced success must
        # not earn reward, and the forced policy miss stays a miss.
        np.testing.assert_array_equal(y[:, :, 0], [[1, 0, 0], [1, 0, 1]])
        np.testing.assert_array_equal(prior, [1, 1])
        np.testing.assert_array_equal(y[:, 1, 3], [0, 0])
        np.testing.assert_array_equal(y[:, 1, 1], [0, 0])
        self.assertEqual(ev["states"][0][2][1][2], "BudgetLimited")
        report = score(y, w, prior, oracle(y), parent)
        self.assertEqual((report["gained"], report["parents"]), (2, 1))

    def test_malformed_schedule_is_rejected(self):
        rows = trials()
        for r in (rows[:-1], rows[0:1] + rows[4:], rows + rows[2:3], [],
                  [dict(rows[0], policy="0")] + rows[1:]):
            with self.subTest(length=len(r)), self.assertRaises(ValueError):
                group(0, 16, LABEL, r)
        for key, value in dict(x="[]", observation="[]", resources="[1,2,3,4,5,6]",
                               deadline_ms="42", start_us="10000", suffix_us="-1",
                               remaining_us="4001", policy="2", row="1", arm="none",
                               decisions="probe:compact:A:Accepted:3518:2").items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = copy.deepcopy(rows)
                bad[1][key] = value
                group(0, 16, LABEL, bad)

    def test_no_probe_and_wrong_raw_bytes(self):
        row = dict(trials()[0], x="[]", resources="[]", observation="[]", policy="255",
                   bytes="x8000", start_us="0", decisions="")
        e = group(0, 16, LABEL, [row])
        self.assertEqual(e["states"], [])
        self.assertEqual(e["control"][0], -1)
        self.assertEqual(receipt(dict(row, bytes="-"), LABEL)[0], 0)
        with self.assertRaises(ValueError):
            group(0, 16, LABEL, [row, trials()[1]])

    def test_one_unit_per_parent_and_disjoint_family(self):
        a = dict(parent="same", family="shape")
        b = dict(parent="independent", family="noise")
        batch = [event(), dict(event(), i=1), dict(event(), i=2)]
        _, _, w, p, *_ = design(dict(inputs=[a, a, b], events=batch))
        for name in set(p):
            self.assertAlmostEqual(w[p == name].sum(), 1.)
        with self.assertRaises(ValueError):
            design(dict(inputs=[a, dict(a, family="other"), b], events=batch))


if __name__ == "__main__":
    unittest.main()
