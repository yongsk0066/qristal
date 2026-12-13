"""Mutation tests for the cold/continuous receipt auditor."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from validate_receipts import audit


def fixture():
    log = []
    for n in (1, 2):
        key = "f" + str(n)
        seq, start, cost = n + 10, 125, 900
        source, phase, handoff = ("detector", "probe", "fresh") if n == 1 else (
            "resume", "resume", "matched")
        log.extend([
            ["X", key, 1, 1, 1, 1, 0, 0, 0, 0],
            ["A", key, seq, "Rung4LatticeChartAtlas", "detail", "admit", start, 100,
             14667-start, 39000-start, 2, 18, 2, 4],
            ["I", key, 0, "Rung4LatticeChartAtlas", "detail", start, cost],
            ["D", key, 0, phase, "medium", "", "", "A", "Interrupted", start, 4000,
             20, 70, 200, 280, 60, 110, 800, 500, 5000, 88, 5],
            ["J", key, 0, n, seq, 1, 11, 1, 0, 13, 0, source, 14667, 18, 39000,
             2, 3, 3, 4, 5, 6],
            ["H", key, 0, start, cost, "none" if n == 1 else "graph", handoff,
             "graph", "miss"],
        ])
    return log


class Audit(TestCase):
    def run_case(self, log, *, legacy=False):
        with TemporaryDirectory() as root:
            tsv = Path(root) / "run.tsv"
            tsv.write_text("key\tintervals\tdecisions\nf1\t1\t1\nf2\t1\t1\n")
            tsv.with_suffix(".log").write_text("".join(
                "\t".join(map(str, row)) + "\n" for row in log))
            return audit(tsv, legacy)

    def test_registered_handoff_uses_a_fresh_charge(self):
        stats = self.run_case(fixture())
        self.assertEqual((stats["calls"], stats["carried"], stats["resume"]), (2, 1, 1))

    def test_filtered_detector_scale_is_bounded_in_eighths(self):
        for scale in range(18):
            rows = fixture()
            for row in rows:
                if row[0] == "J":
                    row[9] = scale
            if scale == 0 or 4 <= scale <= 16:
                self.assertEqual(self.run_case(rows)["calls"], 2)
            else:
                with self.assertRaises(ValueError):
                    self.run_case(rows)

    def test_legacy_needs_explicit_opt_in(self):
        log = [row for row in fixture() if row[0] != "X"]
        with self.assertRaises(ValueError):
            self.run_case(log)
        self.assertEqual(self.run_case(log, legacy=True)["extent_unknown"], 2)

    def test_roots_cannot_cross_a_new_engine(self):
        log = fixture()+[["N","f1","a",""],["N","f2","a","f1"]]
        self.assertEqual(self.run_case(log)["engines"], 1)
        for changed in (["N","f2","a",""], ["N","f2","b","f1"], ["N","f2","b",""]):
            with self.assertRaises(ValueError):
                self.run_case(log[:-1]+[changed])
        with self.assertRaises(ValueError):
            self.run_case(log[:-1])

    def test_complete_clock_and_exact_charges(self):
        log = fixture()
        for key in ("f1","f2"):
            log.extend([
                ["C",key,"queue",12,12,"measured"],
                ["B",key,"queue",1000,0,9,2,7,0,2,7],
                ["K",key,"measure",1,12],
            ])
        self.assertEqual(self.run_case(log)["measure"], 2)
        for row, column, bad in (
            (-1, 2, "incomplete"), (-2, 10, 8), (-2, 2, "hold"),
            (-3, 4, 13), (-3, 5, "scripted"),
        ):
            trial = [r.copy() for r in log]
            trial[row][column] = bad
            with self.assertRaises(ValueError):
                self.run_case(trial)

    def test_mutations(self):
        for row, field, value in (
            (0, 8, 1), (1, 5, "hold"), (1, 12, 8), (2, 6, 1), (4, 11, "resume"),
            (9, 18, 499), (10, 5, 3), (10, 6, 10), (10, 7, 2), (10, 8, 1),
            (10, 9, 14), (10, 18, 2), (10, 20, 4), (11, 6, "fresh"),
        ):
            with self.subTest(row=row, field=field), self.assertRaises(ValueError):
                log = fixture()
                log[row][field] = value
                self.run_case(log)
