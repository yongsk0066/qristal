from unittest import TestCase

from paired_recovery import paired, summarize


def frame(hit=False, elapsed=42, bad=False, kind="target"):
    return dict(hit=int(hit), wrong=int(bad), population=kind, elapsed_us=elapsed)


class Acquisition(TestCase):
    def setUp(self):
        self.labels = {k: dict(parent=k[0], presentation=k[:2])
                       for k in ("a10", "a11", "a20", "b10", "b11", "n10", "c10")}
        self.control = dict(a10=frame(True, 43), a11=frame(True), a20=frame(True, bad=True),
                            b10=frame(), b11=frame(), n10=frame(True, kind="negative"),
                            c10=frame(True, kind="context"))
        self.trial = dict(self.control, a10=frame(False, 42), b11=frame(True))

    def test_late_then_right_and_missed_are_distinct(self):
        result, *_ = summarize(self.control, self.labels, 42)
        self.assertEqual(result["positives"], 5)
        self.assertEqual(result["late"], ["a10"])
        self.assertEqual(result["wrong"], ["a20"])
        self.assertEqual(result["false_positives"], ["n10"])
        self.assertEqual(result["context"], 1)
        self.assertEqual(result["exact_on_time"], 1)
        self.assertEqual(result["acquired_by_call"]["1"], 0)
        self.assertEqual(result["acquired_by_call"]["2"], 1)
        self.assertEqual(result["strict_prefix"], 0)

    def test_pairing_uses_all_runs_without_inflating_independence(self):
        out = paired([(self.control, self.trial)]*3, self.labels, 42, 100)
        self.assertEqual(out["parents"], 2)
        self.assertEqual(out["delta"]["hit"], 1/5)
        self.assertEqual(out["delta"]["acquired"], 1/3)
        self.assertEqual(out["delta"]["strict_prefix"], 2/3)
        self.assertEqual(out["runs"][0]["gained"], ["b11"])
        self.assertEqual(out["runs"][0]["gained_strict"], [("a", "a1"), ("b", "b1")])
        self.assertEqual(out["runs"][0]["lost_strict"], [])
        single = paired([(self.control, self.trial)], self.labels, 42, 100)
        self.assertEqual(out["parent_bootstrap_95"], single["parent_bootstrap_95"])
        self.assertIsNone(paired([(self.control, self.trial)], {
            k: dict(v, parent="one") for k, v in self.labels.items()}, 42)["parent_bootstrap_95"])

    def test_missing_or_reordered_attempts_and_bad_context(self):
        for trial in (dict(list(self.trial.items())[1:]), dict(reversed(self.trial.items())),
                      dict(self.trial, a10=frame(kind="context")),
                      dict(self.trial, a10=frame(False, bad=True))):
            with self.assertRaises(ValueError):
                paired([(self.control, trial)], self.labels, 42)

    def test_context_moved_before_the_same_positives(self):
        def moved(rows):
            return {"c10": rows["c10"], **rows}
        with self.assertRaisesRegex(ValueError, "predecessor"):
            paired([(self.control, moved(self.trial))], self.labels, 42)
        pairs = [(self.control, self.trial), (moved(self.control), moved(self.trial))]
        self.assertEqual(paired(pairs, self.labels, 42, 10)["parents"], 2)

    def test_unlabelled_context_delays_do_not_enter_deadline_metrics(self):
        rows = dict(self.control, c10=frame(True, 999, kind="context"))
        result, *_ = summarize(rows, self.labels, 42)
        self.assertEqual(result["calls"], 7)
        self.assertEqual(result["scored_calls"], 6)
        self.assertEqual(result["late"], ["a10"])
        self.assertEqual(result["context_late"], ["c10"])
        self.assertEqual(result["elapsed_us"]["maximum"], 43)
        self.assertEqual(result["context_elapsed_us"]["maximum"], 999)

    def test_a_gap_cannot_join_two_pieces_of_a_presentation(self):
        for k in ("c10", "n10"):
            rows = {"a10": self.control["a10"], k: self.control[k], **self.control}
            with self.subTest(gap=k), self.assertRaisesRegex(ValueError, "interleaved"):
                summarize(rows, self.labels, 42)
