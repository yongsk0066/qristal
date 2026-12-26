"""Mutation tests for the paired observation audit. No image corpus required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zlib import crc32

from compare_observations import (_compare_deadlines, action_splits, check_fit_path,
                                  check_observations, check_samples, compare, deadline_profile)
from paired_recovery import read_run


class PairedAudit(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.a, self.b = [Path(temp.name) / name for name in ("off", "on")]
        xy = bytes(21 * 21 * 8)
        llr = bytes(21 * 21 * 4)
        self.call = dict(key="frame", hit="1", wrong="0", qr="21", channel="box",
                         center_crc=str(crc32(xy)), llr_crc=str(crc32(llr)), engine_us="4",
                         elapsed_us="10", pace_delta_us="0", intervals="1", decisions="0")
        for root in (self.a, self.b):
            path = root / "samples"
            path.mkdir(parents=True)
            for name, data in {"layout": b"1 0 0 false Some(Direct) []", "payload": b"ok",
                               "llr": llr, "centers": xy}.items():
                (path / ("000000." + name)).write_bytes(data)
            (root / "results.tsv").write_text("\t".join(self.call) + "\n" +
                                              "\t".join(self.call.values()) + "\n")
            (root / "results.log").write_text(
                "N\tframe\t\t\nC\tframe\ta\t4\t4\tscripted\n"
                "B\tframe\ta\t100\t1\t9\t2\t4\t1\t2\t4\nK\tframe\tscripted\t1\t4\n"
                "X\tframe\t1\t1\t0\t0\t0\t0\t0\t0\n"
                "A\tframe\t1\tchannel\tbox\tadmit\t0\t4\t100\t100\t0\t9\t0\t0\n"
                "I\tframe\t0\tchannel\tbox\t0\t4\n")
        self.report = self.b / "report" / "observations.tsv"
        self.report.parent.mkdir()
        self.log = ("F\tframe\t0\t1\t2\t0\t-1\t0\t1\t4\t100\t1\t2\t4\t0\t10\t0\t0\t0\t0\tbox\n"
                    "S\tframe\t0\t1\t0\t100\t0\t0\t0\t0\tchannel\tbox\t0\t[]\n"
                    "E\tframe\t1\t1\t4\t100\t1\t2\t4\t0\tverified\tnone\n")
        self.report.write_text(self.log)

    def test_wall_noise_allowed_raw_difference_rejected(self):
        path = self.b / "results.tsv"
        path.write_text(path.read_text().replace("\t10\t", "\t12\t"))
        with self.assertRaisesRegex(ValueError, "wall time does not match call 0"):
            compare(self.a, self.b)
        self.report.write_text(self.log.replace("\t10\t", "\t12\t"))
        self.assertEqual(compare(self.a, self.b), dict(calls=1, sample_files=4))
        (self.b / "samples/000000.payload").write_bytes(b"no")
        with self.assertRaisesRegex(ValueError, "different sample"):
            compare(self.a, self.b)

    def test_interval_links_are_checked_even_when_both_readers_agree(self):
        path = self.a / "results.log"
        seed = path.read_text().replace("\tframe\ta\t", "\tframe\ta|\t")
        valid = seed.replace("K\tframe\tscripted\t1",
                             "C\tframe\tb|a\t0\t4\tscripted\n"
                             "B\tframe\tb|a\t100\t1\t9\t2\t4\t0\t0\t0\nK\tframe\tscripted\t2")
        for root in (self.a, self.b):
            (root / "results.log").write_text(valid)
        self.assertEqual(compare(self.a, self.b)["calls"], 1)
        for bad in ["b|unknown", "a|a", "b|", "b", "b|a|prev"]:
            for root in (self.a, self.b):
                (root / "results.log").write_text(valid.replace("b|a", bad))
            with self.assertRaises(ValueError):
                compare(self.a, self.b)

    def test_first_difference_without_disclosing_payload(self):
        path = self.b / "results.log"
        receipt = path.read_bytes()
        path.write_bytes(receipt.replace(b"\tframe\ta\t", b"\tframe\tprivate\t"))
        with self.assertRaisesRegex(ValueError, r"^different receipt at line 2, field 3$"):
            compare(self.a, self.b)
        path.write_bytes(receipt)
        path = self.b / "results.tsv"
        path.write_text(path.read_text().replace("\t21\t", "\t25\t"))
        with self.assertRaisesRegex(ValueError, r"frame 0.*qr"):
            compare(self.a, self.b)

    def test_policy_diagnostic_separates_order_charge_and_cost(self):
        log, tsv = self.b / "results.log", self.b / "results.tsv"
        records, results = log.read_text(), tsv.read_text()
        self.assertEqual(action_splits(self.a, self.b)["splits"], [])
        log.write_text(records.replace("\tframe\ta\t", "\tframe\tb\t"))
        split, = action_splits(self.a, self.b)["splits"]
        self.assertEqual(split["common_actions"], 0)
        self.assertEqual(split["next"], ["a", "b"])
        self.assertEqual(split["before_us"], [0, 0])
        log.write_text(records.replace("9\t2\t4\t1\t2\t4", "9\t2\t5\t1\t2\t5"))
        split, = action_splits(self.a, self.b)["splits"]
        self.assertEqual(split["first_charge_change"], 0)
        self.assertNotIn("next", split)
        log.write_text(records.replace("4\t4\tscripted", "5\t5\tscripted")
                       .replace("scripted\t1\t4", "scripted\t1\t5"))
        tsv.write_text(results.replace("\t4\t10\t", "\t5\t10\t"))
        split, = action_splits(self.a, self.b)["splits"]
        self.assertEqual(split["first_price_change"], 0)
        self.assertNotIn("first_charge_change", split)
        # Matching route strings cannot compensate for a missing ledger item.
        log.write_text("".join(r for r in records.splitlines(True) if not r.startswith("B\t")))
        with self.assertRaises(ValueError):
            action_splits(self.a, self.b)

    def mark_measured(self):
        path = self.a / "results.log"
        path.write_text(path.read_text().replace("4\t4\tscripted", "4\t4\tmeasured")
                        .replace("K\tframe\tscripted", "K\tframe\tmeasure"))

    def test_same_bytes_different_deadline_uses_correct_time_axis(self):
        self.mark_measured()
        for root in self.a, self.b:
            f = root / "results.tsv"
            h, row = f.read_text().splitlines()
            f.write_text(h + "\tpopulation\n" + row + "\ttarget\n")
        # Both runs report a 10us external call. The script charged 4us.
        report = action_splits(self.a, self.b, calibration=True, deadline_us=4)
        self.assertEqual(report["splits"], [])
        self.assertEqual(report["scripted_only"], 0)
        timing = report["timing"]
        self.assertEqual(timing["measured"]["late_hits"], [0])
        self.assertEqual(timing["on_time_hits"], dict(measured_only=[], scripted_only=[0]))
        self.assertEqual(timing["overruns"], dict(measured_only=[0], scripted_only=[], both=[]))
        self.assertEqual(timing["scripted"]["on_time"], 1)
        exact = action_splits(self.a, self.b, calibration=True, deadline_us=10)
        self.assertEqual(exact["timing"]["on_time_hits"]["scripted_only"], [])
        self.assertEqual(exact["timing"]["overruns"]["measured_only"], [])
        with self.assertRaises(ValueError):
            action_splits(self.a, self.b, deadline_us=4)
        with self.assertRaises(ValueError):
            action_splits(self.a, self.b, calibration=True, deadline_us=0)

    def test_equal_timely_hits_do_not_imply_equal_overruns(self):
        # The measured duration of a replay subprocess is irrelevant to its logical deadline.
        def call(hit, measured, scripted, population="target"):
            return dict(self.call, population=population, hit=str(hit),
                        elapsed_us=str(measured), engine_us=str(scripted))

        measured = [call(1, 42, 0), call(0, 39, 0), call(1, 43, 0),
                    call(0, 43, 0, "negative"), call(0, 41, 0, "context")]
        scripted = [call(1, 90, 42), call(0, 1, 43), call(0, 1, 44),
                    call(0, 90, 42, "negative"), call(1, 1, 43, "context")]
        result = _compare_deadlines(measured, scripted, 42)
        self.assertEqual(result["on_time_hits"], dict(measured_only=[], scripted_only=[]))
        self.assertEqual(result["overruns"], dict(measured_only=[3], scripted_only=[1, 4], both=[2]))
        self.assertEqual(result["measured"]["late_hits"], [2])
        self.assertEqual(result["scripted"]["late_misses"], [1, 2])

    def test_late_hits_misses_and_unscored_context_have_distinct_denominators(self):
        def row(hit, us, population="target"):
            return dict(self.call, population=population, hit=str(hit), engine_us=str(us))
        rows = [row(1, 42_000), row(1, 46_184), row(0, 42_001),
                row(0, 43_000, "negative"), row(1, 42_001, "context"), row(1, 8, "context")]
        report, timely = deadline_profile(rows, "scripted", 42_000)
        self.assertEqual(timely, {0})
        self.assertEqual(report, dict(time_field="engine_us", deadline_us=42_000,
                                      targets=3, negatives=1, on_time=1, late_hits=[1],
                                      late_misses=[2], late_negatives=[3], late_context=[4]))
        for bad in (row(1, 1, "negative"), row(0, -1), row(0, 1, "unset"), dict(rows[0], wrong="1")):
            with self.assertRaises(ValueError):
                deadline_profile([bad], "scripted", 42_000)

    def test_paired_grader_rejects_mixed_clocks(self):
        self.mark_measured()
        a, b = [root / "results.tsv" for root in (self.a, self.b)]
        self.assertEqual(read_run(a, "measure")["frame"]["elapsed_us"], "10")
        self.assertEqual(read_run(b, "scripted")["frame"]["elapsed_us"], "4")
        for path, clock in ((a, "scripted"), (b, "measure"), (a, "wall"), (b, "wall")):
            with self.assertRaises(ValueError):
                read_run(path, clock)

    def test_calibration_is_not_equivalence_or_a_wall_time_comparison(self):
        with self.assertRaisesRegex(ValueError, "measure frames"):
            action_splits(self.a, self.b, calibration=True)
        self.mark_measured()
        with self.assertRaisesRegex(ValueError, "scripted frames"):
            compare(self.a, self.b)
        with self.assertRaisesRegex(ValueError, "scripted frames"):
            action_splits(self.a, self.b)
        path = self.a / "results.tsv"
        path.write_text(path.read_text().replace("\t4\t10\t", "\t5\t33\t"))
        self.assertEqual(action_splits(self.a, self.b, calibration=True),
                         dict(calls=1, scored=1, splits=[], scripted_only=0, measured_only=0))
        (self.a / "samples/000000.payload").write_bytes(b"private")
        split, = action_splits(self.a, self.b, calibration=True)["splits"]
        self.assertEqual(split, dict(frame=0, hits=[1, 1], sample_fields=["payload"]))
        log = self.a / "results.log"
        measured = log.read_text()
        for bad in [measured.replace("measured", "scripted"),
                    "".join(r for r in measured.splitlines(True) if not r.startswith("B\t")),
                    measured + "G\tframe\tgap\t6\n"]:
            log.write_text(bad)
            with self.assertRaises(ValueError):
                action_splits(self.a, self.b, calibration=True)

    def test_calibration_preserves_both_directions_and_separates_context(self):
        self.mark_measured()
        for root, name in [(self.a, "scripted_only"), (self.b, "measured_only")]:
            with self.subTest(name=name):
                table = root / "results.tsv"
                original = table.read_text()
                samples = root / "samples"
                samples.rename(root / "saved")
                samples.mkdir()
                table.write_text(original.replace("frame\t1\t0\t21\tbox",
                                                  "frame\t0\t0\t0\t"))
                report = action_splits(self.a, self.b, calibration=True)
                self.assertEqual(report[name], 1)
                self.assertEqual(report["splits"][0]["sample_fields"],
                                 ["centers", "layout", "llr", "payload"])
                self.assertEqual(report["splits"][0]["outcome_fields"], ["channel", "qr"])
                table.write_text(original)
                samples.rmdir()
                (root / "saved").rename(samples)
        for root in (self.a, self.b):
            table = root / "results.tsv"
            header, row = table.read_text().splitlines()
            table.write_text(header + "\tpopulation\n" + row + "\tcontext\n")
        (self.a / "samples/000000.payload").write_bytes(b"other")
        report = action_splits(self.a, self.b, calibration=True)
        self.assertTrue(report["splits"][0]["context"])
        self.assertEqual(report["scored"], 0)

    def test_matching_bad_values_still_fail(self):
        for spec in ("1 4 0 false", "1 0 8 false", "1 0 0 unknown"):
            with self.subTest(spec=spec):
                (self.a / "samples/000000.layout").write_text(spec + " Some(Direct) []")
                with self.assertRaisesRegex(ValueError, "invalid sample layout"):
                    check_samples(self.a, [self.call])
        (self.a / "samples/000000.layout").write_text("1 0 0 false Some(Direct) []")
        buf = bytes.fromhex("0000c07f") + bytes(21 * 21 * 8 - 4)
        (self.a / "samples/000000.centers").write_bytes(buf)
        with self.assertRaisesRegex(ValueError, "nonfinite sample"):
            check_samples(self.a, [dict(self.call, center_crc=str(crc32(buf)))])

    def test_events_are_bound_to_owners_and_cannot_be_omitted(self):
        for before, after in [("E\tframe", "?\tframe"), ("E\tframe\t1\t1", "E\tframe\t1\t2"),
                              ("\t0\t-1", "\t1\t2"), ("verified\tnone", "verified"),
                              ("\t100\t1\t2\t4", "\t100\t2\t2\t4")]:
            self.report.write_text(self.log.replace(before, after))
            with self.subTest(change=after), self.assertRaises(ValueError):
                compare(self.a, self.b)

    def test_graph_foreign_parent_or_missing_step(self):
        with (self.b / "results.log").open("a") as f:
            f.write("D\tframe\t0\tprobe\twide\twide\twide\tT\tAccepted\n"
                    "J\tframe\t0\t1\t1\t1\t1\t2\t1\t8\t0\tprior\t8\t9\t100\t0\t0\t0\t2\t0\t4\n")
        graph = ("G\tframe\t0\tSome(GraphStep { frame: 1, seq: 1, root_frame: 1, root_seq: 1, "
                 "graph: 2, predecessor: 1, scale_eighths: 8, waiting: 0, source: \"prior\", "
                 "admission_us: 8, admission_evals: 9, limit_us: 100, evaluations: [0, 0], "
                 "trials: [0, 2], spent_q48: [0, 4] })\tNone\tNone\tAccepted\n")
        call = dict(self.call, decisions="1")
        self.report.write_text(self.log + graph)
        check_observations(self.b, [call])
        for bad in ("", graph.replace("predecessor: 1", "predecessor: 0"),
                    graph.replace("Accepted", "Rejected"), graph.replace("frame: 1", "frame: 2")):
            self.report.write_text(self.log + bad)
            with self.assertRaises(ValueError):
                check_observations(self.b, [call])

    def test_shared_stale_files_and_disappeared_initial_reads(self):
        for root in (self.a, self.b):
            (root / "samples/000000.llr").write_bytes(b"X" * (21 * 21 * 4))
        with self.assertRaisesRegex(ValueError, "stale sample"):
            compare(self.a, self.b)
        path = self.b / "samples/000000.llr"
        path.write_bytes(bytes(21 * 21 * 4))
        (self.b / "samples/old").touch()
        with self.assertRaisesRegex(ValueError, "unexpected"):
            check_samples(self.b, [self.call])
        with (self.b / "results.log").open("a") as f:
            f.write("E\tframe\tbox\n")
        with self.assertRaisesRegex(ValueError, "initial"):
            check_samples(self.b, [self.call])

    def test_raster_winner_requires_actual_pixels_and_warp(self):
        from struct import pack
        p = self.a / "samples"
        (p / "000000.centers").unlink()
        (p / "000000.layout").write_text("1 0 0 false Some(Rectified) []")
        image = bytes(42 * 42)
        (p / "000000.raster").write_bytes(image)
        header = [42, 0, crc32(image), 0.0, 2.0, 0.0, 0.0, 1., 0., 0., 0., 1., 0., 0., 0., 1.]
        warp = p / "000000.warp"
        warp.write_bytes(pack("<III13d", *header))
        calls = [dict(self.call, center_crc="0")]
        check_samples(self.a, calls)
        with self.assertRaisesRegex(ValueError, "declared centers"):
            check_samples(self.a, [self.call])
        warp.write_bytes(pack("<III13d", *header[:-1], float("nan")))
        with self.assertRaisesRegex(ValueError, "invalid warp"):
            check_samples(self.a, calls)
        warp.write_bytes(pack("<III13d", *header))
        (p / "000000.raster").write_bytes(bytes([1]) + image[1:])
        with self.assertRaisesRegex(ValueError, "invalid raster"):
            check_samples(self.a, calls)
        (p / "000000.layout").write_text("1 0 0 false Some(Direct) []")
        with self.assertRaisesRegex(ValueError, "centers"):
            check_samples(self.a, calls)

class FitAudit(TestCase):
    def test_stop_is_neither_a_verified_fit_nor_a_missing_proposal(self):
        def row(kind, *fields):
            return [kind, "key", "2", "3", *(["0"] * 6), *fields]

        m = row("M", "seed", "Direct", "21", "441", "spec", "xy", "llr", "-")
        a = row("A", "verified", "20", "Adaptive", "21", "441", "spec", "xy", "new", "raw")
        l = row("L", "1", "441", "template", "6", "389")
        y = row("Y", "PilotSupport", "stop")
        r = row("R", "unresolved", "")
        verified = row("R", "verified", "Adaptive", "21", "441", "spec", "next", "ok", "raw")
        alternate = row("Y", "Orientation", "try-alternate")
        check_fit_path([m])
        check_fit_path([m, a, l, y, r])
        check_fit_path([m, a, l, alternate, verified])
        for bad in [[m, a, l, r], [m, a, y, verified], [m, a, verified],
                    [m, a, l, alternate, r], [m, a, l, y], [a, l, verified],
                    [m, row("A", "held", "0", ""), l, verified]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_fit_path(bad)
        a[16] = "different"
        with self.assertRaisesRegex(ValueError, "moved"):
            check_fit_path([m, a, l, verified])
