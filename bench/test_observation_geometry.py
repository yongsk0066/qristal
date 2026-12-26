"""Tiny exact counterexamples for the offline registration comparison."""
import itertools
import math
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from observation_geometry import extent, upper_norm, verified_shadows


def dist2(p, q):
    return sum((x-y)**2 for x, y in zip(p, q, strict=True))


class GeometryTests(TestCase):
    def test_shadow_uses_the_returned_sample_and_preserves_sensor_precision(self):
        def event(index, kind, status):
            return [kind, "key", str(index)] + ["0"]*7 + [status, "source", "1", "1"]

        events = [event(0, "M", "direct"), event(1, "A", "verified"),
                  event(2, "L", "0"), event(3, "R", "verified")]
        record = (dict(key="key", qr="1", hit="1"), [], events)
        with TemporaryDirectory() as folder, patch("observation_geometry.traces", return_value=[record]):
            root = Path(folder)
            report = root / "report"
            samples = root / "samples"
            report.mkdir()
            samples.mkdir()
            x = 1.0 + 2**-39
            for i in (0, 1, 3):
                (report / f"000000.{i:04}.xy64").write_bytes(struct.pack("<dd", x, float(i == 3)))
            (report / "000000.0000.llr").write_bytes(struct.pack("<f", -0.0))
            (samples / "000000.centers").write_bytes(struct.pack("<ff", 1.0, 0.0))
            (samples / "000000.llr").write_bytes(struct.pack("<f", -0.0))
            self.assertEqual(list(verified_shadows(root)), [("key", 3, ((x, 0.0),), ((x, 1.0),))])
            (samples / "000000.llr").write_bytes(struct.pack("<f", 0.0))
            with self.assertRaisesRegex(ValueError, "unbound"):
                list(verified_shadows(root))
            (report / "000000.0001.xy64").write_bytes(struct.pack("<dd", 1.0, 0.0))
            with self.assertRaisesRegex(ValueError, "different remeasurement"):
                list(verified_shadows(root))

    def test_disconnected_is_unknown_and_the_threshold_is_strict(self):
        p = [(5, 0), (8, 0), (0, 0)]
        q = [(0, 0)]*3
        b = extent(p, q, [(0, (3, 4), 0)], [(0, 1, 2)])
        self.assertEqual(b.after_upper, (5, 7, None))
        self.assertEqual(b.before_lower, (4, 1, 0))
        self.assertFalse(b.compare(5)["peak_nonincrease"])
        self.assertEqual(b.compare(5)["after_far_upper"], 2)
        self.assertEqual(b.compare(7)["after_far_upper"], 1)
        self.assertEqual(extent(p, q, [], []).compare(99)["unbounded"], 3)

    def test_exact_units_only_and_no_float_roundoff(self):
        k = 1 << 109
        self.assertEqual(upper_norm((k, 1)), k+1)
        self.assertEqual(upper_norm((3*k, 4*k)), 5*k)
        p = [(0, 0)]
        with self.assertRaises(ValueError):
            extent(p, p, [(0, p[0], -1)], [])
        with self.assertRaises(ValueError):
            extent(p, p, [], [(0, 1, 2)])
        with self.assertRaises(ValueError):
            extent(p, [(0, 0.0)], [], [])
        with self.assertRaises(ValueError):
            extent(p, p, [(0, (15, 0), 0), (0, (2, 0), 0)], [])

    def test_direction_and_closed_boundary_survive_integer_scaling(self):
        # The disk is tangent to x=2. It lies entirely on the proposed
        # side, even though its radial bounds overlap the old ones.
        for k in (1, 1 << 109):
            p, q = [(4*k, 0)], [(0, 0)]
            evidence = [(0, (k, 10*k), k)]
            plain = extent(p, q, evidence, []).compare(10*k)
            self.assertFalse(plain["peak_nonincrease"])
            self.assertFalse(plain["count_nonincrease"])
            paired = extent(p, q, evidence, [], paired=True).compare(10*k)
            self.assertTrue(paired["peak_nonincrease"])
            self.assertEqual(paired["count_change_upper"], 0)
            for x in (k+1, 4*k):
                # A one-unit crossing and a negative pre-square slack.
                moved = extent(p, q, [(0, (x, 10*k), k)], [], paired=True)
                self.assertEqual(moved.nonworse, (False,))
                self.assertFalse(moved.compare(10*k)["peak_nonincrease"])

    def test_pairing_does_not_extrapolate_across_a_hole(self):
        q = [(0, 0)]*3
        p = [(4, 0), (4, 0), (0, 0)]
        obs = [(0, (0, 1), 1)]
        e = extent(p, q, obs, [(0, 1, 1)], paired=True)
        self.assertEqual(e.nonworse, (True, True, True))
        self.assertEqual(e.compare(2)["unbounded"], 1)
        self.assertTrue(e.compare(2)["peak_nonincrease"])
        self.assertEqual(e.compare(2)["count_change_upper"], -1)
        lost = extent(p, q, obs, [], paired=True)
        self.assertFalse(lost.compare(2)["peak_nonincrease"])
        self.assertEqual(lost.compare(2)["count_change_upper"], 0)
        # Equal norms can hide a contradiction in the residual directions.
        with self.assertRaisesRegex(ValueError, "incompatible residual markers"):
            extent(q, q, [(0, (5, 0), 1), (1, (-5, 0), 1)], [(0, 1, 7)], paired=True)

    def test_exhaustive_two_axis_residuals_and_nonuniform_links(self):
        shifts = [(0, 2), (2, 2), (2, 2)]
        q = [(3, 3), (9, 3), (17, 3)]
        p = [(a+x, b+y) for (x, y), (a, b) in zip(q, shifts, strict=True)]
        points = list(itertools.product(range(-1, 2), repeat=2))
        for r in itertools.product(points, repeat=3):
            t = [(x+a, y+b) for (x, y), (a, b) in zip(q, r, strict=True)]
            links = [(i, j, math.ceil(math.dist(r[i], r[j]))) for i, j in ((0, 1), (2, 1))]
            markers = [(0, (t[0][0]+1, t[0][1]), 1)]
            weak = extent(p, q, markers, links)
            more = markers + [(2, t[2], 0)]
            strong = extent(p, q, more, links)
            self.assertEqual(strong, extent(p, q, more[::-1], links[::-1]))
            joint = extent(p, q, iter(more), iter(links), paired=True)
            self.assertEqual(joint, extent(p, q, more[::-1], links[::-1], paired=True))
            self.assertEqual(strong.after_upper, joint.after_upper)
            for i in range(3):
                self.assertLessEqual(weak.before_lower[i], strong.before_lower[i])
                self.assertLessEqual(strong.before_lower[i], joint.before_lower[i])
                self.assertLessEqual(joint.before_lower[i]**2, dist2(p[i], t[i]))
                if joint.nonworse[i]:
                    self.assertLessEqual(dist2(q[i], t[i]), dist2(p[i], t[i]))
                self.assertGreaterEqual(weak.after_upper[i], strong.after_upper[i])
                self.assertGreaterEqual(strong.after_upper[i]**2, dist2(q[i], t[i]))
            for threshold in range(4):
                check = strong.compare(threshold)
                old = [dist2(x, y) for x, y in zip(p, t, strict=True)]
                new = [dist2(x, y) for x, y in zip(q, t, strict=True)]
                bound = joint.compare(threshold)
                for flag in ("peak_nonincrease", "count_nonincrease"):
                    self.assertLessEqual(check[flag], bound[flag])
                change = sum(v > threshold**2 for v in new) - sum(v > threshold**2 for v in old)
                self.assertLessEqual(change, bound["count_change_upper"])
                if bound["peak_nonincrease"]:
                    self.assertLessEqual(max(new), max(old))
                if check["peak_nonincrease"]:
                    self.assertLessEqual(max(new), max(old))
                if check["count_nonincrease"]:
                    self.assertLessEqual(sum(v > threshold**2 for v in new),
                                         sum(v > threshold**2 for v in old))

    def test_recovered_information_does_not_certify_geometry(self):
        # Both arrays could sample the same constant patch. The second
        # point has no independent observation and moves in the wrong direction.
        p, q = [(0, 0), (10, 0)], [(0, 0), (15, 0)]
        a = extent(p, q, [(0, (0, 0), 0)], [(0, 1, 5)])
        self.assertFalse(a.compare(3)["peak_nonincrease"])
        self.assertFalse(a.compare(3)["count_nonincrease"])
        b = extent(q, p, [(0, (0, 0), 0)], [(0, 1, 0)])
        self.assertTrue(b.compare(3)["peak_nonincrease"])
        self.assertTrue(b.compare(3)["count_nonincrease"])
