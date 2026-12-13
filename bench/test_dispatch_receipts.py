from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from dispatch_receipts import join, parse

WIDTH = "W f 0 8 2 4 7".split()
TILES = "Y f 0 bands-phase 200 1000 3000 7000 8000 420 408 1 0 3999 2 1010".split()


class DispatchChecks(TestCase):
    def test_width_does_not_count_workers_that_received_no_work(self):
        event = join(WIDTH, TILES, 9)
        self.assertEqual((event["width"], event["active"], event["caller"]), (2, 1, 0))
        self.assertEqual(event["until_joined_ns"], 1000)
        self.assertEqual(event["until_return_upper_ns"], 1000)
        self.assertEqual(event["to_first_ns"], 2000)
        self.assertEqual(event["finished"], 2)

    def test_impossible_duration_completion_order_and_activity(self):
        for k, value in {1: "g", 6: "988", 7: "9000", 10: "421",
                         11: "3", 12: "2", 13: "8000", 14: "3", 15: "1110"}.items():
            with self.subTest(column=k), self.assertRaises(ValueError):
                changed = TILES.copy()
                changed[k] = value
                join(WIDTH, changed, 9)
        with self.assertRaises(ValueError):
            join(WIDTH, TILES, 7)

    def test_empty_and_truncated(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "x.tsv"
            path.write_text("key\telapsed_us\nf\t9\nempty\t5\n")
            log = path.with_suffix(".log")
            lines = ["Z f 1".split(), WIDTH, TILES, "Z empty 0".split()]
            def write(entries):
                log.write_text("".join("\t".join(r) + "\n" for r in entries))
            write(lines)
            self.assertEqual(len(list(parse(path))), 1)
            for shortened in [lines[1:], lines[:-1], lines[:2]+lines[3:], lines+[WIDTH]]:
                write(shortened)
                with self.assertRaises(ValueError):
                    list(parse(path))
