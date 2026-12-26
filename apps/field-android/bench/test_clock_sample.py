"""Timing checks without a phone or a running ADB server."""
import unittest
from unittest.mock import patch

from clock_sample import sample


class PhoneClock(unittest.TestCase):
    def test_midpoint_and_sign(self):
        start = 1_800_000_000_000_000_000
        with patch("time.time_ns", side_effect=[start, start + 4_000_000]):
            row = sample(lambda: b"1799999999990\n")
        self.assertEqual(row["hostMs"], 1_800_000_000_002)
        self.assertEqual(row["offsetMs"], -12)
        self.assertEqual(row["halfRttMs"], 2)

    def test_invalid_timestamps_are_not_zero_latency_samples(self):
        for reply in (b"", b"1799999999", b"1799999999%3N", b"1799999999990999"):
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                sample(lambda: reply)
        with patch("time.time_ns", side_effect=[100, 99]), self.assertRaises(ValueError):
            sample(lambda: b"1799999999990\n")
