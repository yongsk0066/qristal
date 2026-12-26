"""Independent optical checks. A change in a remote sign can outlive a local pose patch."""
from struct import pack, unpack_from
from unittest import TestCase

from observation_calibration import Exposure, cross
from observation_samples import check_order, effect_mask, fit_support


class OpticalProvenance(TestCase):
    def test_separate_levels_from_measured_taps(self):
        # Only the top four rows change. Center and all its neighbors are 100.
        def run(top):
            raw = pack("<441f", *([top]*84 + [100.]*273 + [200.]*84))
            x = Exposure(raw)
            return {"raw": raw, "llr": x.render(x.levels)}

        before, after = run(0.), run(80.)
        table = cross(before, after)
        center = [[unpack_from("<f", cell, 220*4)[0] for cell in row] for row in table]
        self.assertEqual(center[0], center[1])
        self.assertEqual(center[0][0], 0.)
        self.assertAlmostEqual(center[0][1], -1.05)
        self.assertNotEqual(table[0][0], table[1][0])
        with self.assertRaisesRegex(ValueError, "response"):
            cross(before, dict(after, llr=before["llr"]))

    def test_missing_taps_and_small_support(self):
        x = Exposure(pack("<9f", *([-1.]*8 + [0.])))
        self.assertEqual(x.levels, (127.5, 87.5))
        self.assertIsNone(x.means[8])
        y = x.render((32., 12.))
        self.assertEqual(y, pack("<9f", *([0.]*8 + [-8.])))
        self.assertEqual(Exposure(pack("<16f", *([129.]*16))).levels, (129., 12.))
        for blob in [b"!", bytes(8), pack("<f", -2.), pack("<f", float("nan"))]:
            with self.assertRaises(ValueError):
                Exposure(blob)

    def test_common_midpoint_cover_keeps_only_stable_supported_signs(self):
        raw = [-1., 0., 240., 0., 116., 120., 124., 132., 245.]
        x = Exposure(pack("<9f", *raw))
        keep = bytes([1, 0, 1, 1, 1, 1, 1, 1, 1])
        bits, known = x.fixed_signs(keep, 116, 124, 36)
        self.assertEqual(known, bytes([0, 0, 1, 1, 0, 0, 0, 1, 1]))
        self.assertEqual(bits, bytes([0, 0, 0, 1, 0, 0, 0, 0, 0]))
        for m in range(116, 125):
            for h in (12, 16, 29, 36):
                point = x.render((m, h))
                for i, valid in enumerate(known):
                    if valid:
                        v, = unpack_from("<f", point, 4*i)
                        self.assertGreaterEqual(abs(v), 1.)
                        self.assertEqual(v < 0, bits[i])
        _, at = x.fixed_signs(keep, 120, 120, 18)
        self.assertTrue(at[4] and at[6])  # -1 and +1 are both known
        for a, b, h in [(120, 118, 20), (120, 121, 11), (12.1, 121, 20)]:
            with self.assertRaisesRegex(ValueError, "bounds"):
                x.fixed_signs(keep, a, b, h)

    def test_fit_support_distinguishes_a_skipped_gate_from_no_support(self):
        bits = bytes(21 * 21)
        llr = pack("<441f", 0., -0., -2., -1., *([1.] * 437))
        self.assertEqual(fit_support(bits, llr, False), (4, None))
        errors, sites = fit_support(bits, llr, True)
        self.assertEqual(errors, 4)
        self.assertFalse(sites[0])
        self.assertTrue(sites[-1])
        self.assertEqual(fit_support(bits, pack("<441f", *([-1.] * 441)), True), (441, None))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            fit_support(bits, llr[4:], True)

    def test_patch_effects_are_independent_and_not_just_local_movement(self):
        before = {"xy64": pack("<6d", 1, 2, 3, 4, 5, 6),
                  "raw": pack("<3f", 10, 40, 90), "nearest": pack("<3h", 10, 40, 90),
                  "llr": pack("<3f", 2, 0., -0.5)}
        after = {"xy64": pack("<6d", 1.5, 2, 3, 4, 5, 6),
                 "raw": pack("<3f", 11, 40, 90), "nearest": pack("<3h", 11, 40, 90),
                 "llr": pack("<3f", 2, -0., 1.)}
        self.assertEqual(effect_mask(before, after), bytes([1 | 2 | 4, 8, 8 | 16 | 32]))

    def test_exact_order_respects_clipping_polarity_and_all_ties(self):
        for dark in (0, 1):
            y = [255., 254.875, 254.875, 240., 51., 51., 51., 51.]
            values = [-1., 2., 2., 0., 2., 2., 2., 2.]
            p = {"raw": pack("<8f", *[255 - v if dark else v for v in y]),
                 "llr": pack("<8f", *[-v if dark else v for v in values])}
            check_order(p, dark, bytes([255, 2, 2, 255, 255, 255, 255, 255]))
            with self.assertRaisesRegex(ValueError, "sensor"):
                check_order(p, dark, bytes([255, 2, 1, 255, 255, 255, 255, 255]))
            with self.assertRaisesRegex(ValueError, "polarity"):
                check_order(p, 1 - dark, bytes([1] * 8))
            p["raw"] = pack("<8f", *([0., 255.] * 4))
            with self.assertRaisesRegex(ValueError, "polarity"):
                check_order(p, dark, bytes([1] * 8))

    def test_white_interpolation_roundoff_is_not_a_missing_tap(self):
        p = {"raw": pack("<4f", 255.00003, 180, 180, 180),
             "llr": pack("<4f", 2, 2, 2, 2)}
        check_order(p, 0, bytes([1, 255, 255, 255]))
        for y in (-1., float("nan"), 255.5):
            p["raw"] = pack("<4f", y, 180, 180, 180)
            with self.assertRaisesRegex(ValueError, "exposure"):
                check_order(p, 0, bytes([1, 255, 255, 255]))
