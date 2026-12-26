"""Input binding and a small native reader to Python round trip."""
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from replay_observations import bind, inputs, missing_costs, prices_for, replay, sweep


class Replay(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.frames = self.root / "frames.tsv"
        self.gray = self.root / "in.gray8"
        self.gray.write_bytes(b"01234567")
        self.frames.write_text("a\tin.gray8\t1\t2\t2\t41\t1\n")

    def test_fingerprint_covers_only_the_requested_plane_and_the_manifest(self):
        a, _ = inputs(self.frames)
        self.gray.write_bytes(b"X1234YYY")
        self.assertEqual(a, inputs(self.frames)[0])
        self.gray.write_bytes(b"X1235YYY")
        b, _ = inputs(self.frames)
        self.assertNotEqual(a["planes"], b["planes"])
        self.frames.write_text(self.frames.read_text().replace("\t41\t", "\t42\t"))
        self.assertNotEqual(b["manifest"], inputs(self.frames)[0]["manifest"])

    def test_bad_inputs(self):
        row = self.frames.read_text()
        for bad in [row + row, row.replace("41", "AB1"), row.replace("41\t1", "?"),
                    row.replace("1\t2", "6\t2"), row.replace("1\t2", "-1\t2")]:
            self.frames.write_text(bad)
            with self.assertRaises(ValueError):
                inputs(self.frames)

    def test_discovery_uses_measured_cost_and_requires_matching_gap(self):
        log = self.root / "run.log"
        lines = ["C\ta\tfirst\t9\t9\tscripted", "C\ta\tnext\t1000000000\t1000000009\tmissing",
                 "G\ta\tnext\t17", "K\ta\tincomplete\t2\t1000000009",
                 "C\tb\tfirst\t4\t4\tscripted", "K\tb\tscripted\t1\t4"]
        prices = {("a", "first"): 9, ("b", "first"): 4}
        keys = {"a", "b"}
        log.write_text("\n".join(lines))
        self.assertEqual(missing_costs(log, prices, keys), {"a": ("next", 17)})
        with self.assertRaises(ValueError):
            missing_costs(log, {("a", "next"): 10}, keys)
        for bad in [lines[:2]+lines[3:], lines[:-1], lines+[lines[2]], lines+[lines[3]],
                    lines[:1]+lines[2:], lines[:2]+["G\ta\tother\t17"]+lines[3:],
                    lines[:4]+lines[5:], lines[:4]+["K\tb\tscripted\t0\t0"],
                    lines[:5]+["K\tb\tscripted\t1\t5"], lines[:5]+["K\tb\tscripted\t2\t4"]]:
            log.write_text("\n".join(bad))
            with self.assertRaises(ValueError):
                missing_costs(log, prices, keys)

    def test_a_tracked_gap_ends_the_discovery_prefix(self):
        log = self.root / "truncated.log"
        tracks = {"a": "one", "b": "one", "c": "two"}
        prices = {("a", "first"): 9}
        lines = ["T\ta\tone\t", "C\ta\tfirst\t9\t9\tscripted", "K\ta\tscripted\t1\t9",
                 "T\tb\tone\ta", "C\tb\tnext\t1000000000\t1000000000\tmissing",
                 "G\tb\tnext\t17", "K\tb\tincomplete\t1\t1000000000"]

        def check(records, stopped=True):
            log.write_text("\n".join(records))
            return missing_costs(log, prices, tracks.keys(), tracks=tracks, stopped=stopped)

        self.assertEqual(check(lines), {"b": ("next", 17)})
        with self.assertRaises(ValueError):
            check(lines, stopped=False)
        for bad in [lines[3:], lines[:3], lines[:3] + ["T\tb\tone\t"] + lines[4:],
                    lines[:1] + ["C\ta\tfirst\t8\t8\tscripted"] + lines[2:],
                    lines + ["T\tc\ttwo\t", "K\tc\tscripted\t1\t12"],
                    lines + ["C\tc\tfirst\t9\t9\tscripted"]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(bad)

    def test_transition_gap_must_follow_the_observed_endpoint(self):
        log = self.root / "intervals.log"
        prices = {("a", "start|"): 3, ("a", "end|start"): 10, ("a", "inside|start"): 9}
        lines = ["C\ta\tstart|\t3\t3\tscripted", "C\ta\tinside|start\t9\t12\tscripted",
                 "C\ta\tend|inside\t1000000000\t1000000012\tmissing", "G\ta\tend|inside\t1",
                 "K\ta\tincomplete\t3\t1000000012"]
        raw = "\n".join(lines)
        log.write_text(raw)
        self.assertEqual(missing_costs(log, prices, {"a"}), {"a": ("end|inside", 1)})
        for other in ["end|", "end|start", "end", "end|inside|start", "start|inside"]:
            log.write_text(raw.replace("end|inside", other))
            with self.assertRaises(ValueError):
                missing_costs(log, prices, {"a"})

    def test_alternate_predecessors_require_distinct_interval_prices(self):
        table = self.root / "table"
        first = "C\ta\tx|start\t8\t11\tmeasured\n"
        table.write_text(first + "C\ta\tx|nested\t1\t0\tmeasured\n")
        self.assertEqual(prices_for(table), {("a", "x|start"): 8, ("a", "x|nested"): 1})
        for other in ["x", "", "|", "x|nested|start"]:
            table.write_text(first + f"C\tb\t{other}\t4\t0\tmeasured\n")
            with self.assertRaises(ValueError):
                prices_for(table)

    def test_alignment_sweep_rejects_track_duplicate_and_bad_group_before_launch(self):
        groups = self.root / "groups"
        groups.write_text("key\tparent\tpresentation\na\ta\ta\n")
        out = self.root / "run"
        for names in (["site-0"], ["skip", "skip"], ["../skip"], ["site-01"]):
            with self.assertRaises(ValueError):
                sweep(self.gray, self.frames, out, groups=groups, alignments=names)
        self.frames.write_text("b\tin.gray8\t1\t2\t2\t41\n")
        with self.assertRaisesRegex(ValueError, "groups"):
            sweep(self.gray, self.frames, out, groups=groups, alignments=["skip"])
        self.assertFalse(out.exists())

    def test_two_identical_runs_can_both_be_wrong(self):
        _, frames = inputs(self.frames)
        clock = self.root / "clock"
        clock.write_text("C\ta\tstep\t5\t5\tmeasured\n")
        log = self.root / "results.log"
        log.write_text("N\ta\t1\t\nC\ta\tstep\t5\t5\tscripted\n")
        samples = self.root / "samples"
        samples.mkdir()
        payload = samples / "000000.payload"
        payload.write_bytes(b"A")
        table = self.root / "results.tsv"
        table.write_text("key\tpopulation\thit\na\ttarget\t1\n")
        self.assertEqual(bind(self.root, frames, clock), 1)
        for file, bad in [(log, log.read_text().replace("step", "other")),
                          (log, log.read_text().replace("\t1\t", "\t2\t")),
                          (clock, clock.read_text() + "G\ta\tmissing\t9\n"),
                          (table, table.read_text().splitlines()[0] + "\n"),
                          (payload, "B")]:
            original = file.read_bytes()
            file.write_text(bad)
            with self.assertRaises(ValueError):
                bind(self.root, frames, clock)
            file.write_bytes(original)

    def write_sequence(self):
        # Q06, version 1-M mask 2 from the project encoder, row major,
        # most significant bit first. Four white modules on each side.
        qr = bytes.fromhex("fe0bfc13d06eb2bb75d5dbaeaec16907faafe01c00be53e082f140c2"
                           "d903fc293492805493f952f05436bab4a5d7f22ea2c104bc9fee9200")
        pitch = 8
        side = 29 * pitch
        image = bytearray([250]) * (side * side)
        for i in range(21 * 21):
            if qr[i // 8] & (128 >> (i % 8)):
                y, x = divmod(i, 21)
                for dy in range(pitch):
                    offset = ((y+4)*pitch+dy)*side + (x+4)*pitch
                    image[offset:offset+pitch] = bytes([5]) * pitch
        self.gray.write_bytes(b"@" + image + bytes([250]) * len(image))
        self.frames.write_text(f"first\tin.gray8\t1\t{side}\t{side}\t513036\tseries\n"
                               f"next\tin.gray8\t1\t{side}\t{side}\t513036\tseries\n"
                               f"blank\tin.gray8\t{len(image)+1}\t{side}\t{side}\t-\n")
        return side

    @skipUnless(os.environ.get("QRISTAL_TEST_READER"), "requires the study reader")
    def test_transition_prices_restart_at_each_frame_even_on_a_track(self):
        self.write_sequence()
        reader = Path(os.environ["QRISTAL_TEST_READER"])
        out = self.root / "intervals"
        first = replay(reader, self.frames, out, deadline=1000, transition_costs=True)
        self.assertEqual((first["cost_key"], first["calls"], first["matches"]), ("transition", 3, 2))
        table = out / "actions.log"
        last = {}
        for key, token in prices_for(table):
            end, start = token.split("|")
            self.assertEqual(start, last.get(key, ""))
            last[key] = end
        self.assertEqual(list(last), ["first", "next", "blank"])
        again = replay(reader, self.frames, self.root / "reuse", deadline=1000, script=table)
        self.assertEqual(first, again)

        # A price for the same endpoint from a different predecessor cannot
        # repair the gap. Keep it while discovering the missing interval.
        token = next(iter(prices_for(table)))[1]
        modified = self.root / "alternative"
        modified.write_text(table.read_text().replace(f"C\tfirst\t{token}\t",
                                                      f"C\tfirst\t{token}other\t", 1))
        recovered = self.root / "fixed"
        replay(reader, self.frames, recovered, deadline=1000, script=modified, fill_rounds=1)
        self.assertEqual(prices_for(recovered / "actions.log").keys(),
                         prices_for(modified).keys() | {("first", token)})

    @skipUnless(os.environ.get("QRISTAL_TEST_READER"), "requires the study reader")
    def test_transition_sweep_fixes_the_same_price_table_for_each_order(self):
        side = self.write_sequence()
        self.frames.write_text(f"first\tin.gray8\t1\t{side}\t{side}\t513036\n")
        groups = self.root / "groups"
        groups.write_text("key\tparent\tpresentation\nfirst\torig\tview\n")
        reader = Path(os.environ["QRISTAL_TEST_READER"])
        out = self.root / "sweep"
        result = sweep(reader, self.frames, out, deadline=1000, groups=groups,
                       alignments=["skip"], transition_costs=True, fill_rounds=1)
        self.assertEqual(result["cost_key"], "transition")
        for order in ("current", "skip"):
            other = json.loads((out / order / "verified.json").read_text())
            self.assertEqual(other["cost_key"], "transition")
            self.assertEqual(other["sha256"]["actions"], result["sha256"]["actions"])
        plain = self.root / "plain"
        plain.write_text("C\tfirst\tstep\t1\t1\tmeasured\n")
        with self.assertRaisesRegex(ValueError, "transition costs required"):
            replay(reader, self.frames, self.root / "reject", script=plain, transition_costs=True)

    @skipUnless(os.environ.get("QRISTAL_TEST_READER"), "requires the study reader")
    def test_real_receipts_with_tracking_and_a_negative(self):
        side = self.write_sequence()
        reader = Path(os.environ["QRISTAL_TEST_READER"])
        out = self.root / "paired"
        first = replay(reader, self.frames, out, deadline=1000)
        self.assertEqual((first["calls"], first["matches"]), (3, 2))
        self.assertTrue((out / "verified.json").is_file())
        calibration = json.loads((out / "calibration.json").read_text())
        self.assertEqual(calibration["calls"], 3)
        self.assertEqual(calibration["timing"]["scripted"], first["timing"])
        self.assertEqual(calibration["timing"]["measured"]["time_field"], "elapsed_us")
        self.assertEqual(calibration["timing"]["on_time_hits"],
                         {"measured_only": [], "scripted_only": []})
        self.assertEqual(calibration["timing"]["overruns"],
                         {"measured_only": [], "scripted_only": [], "both": []})
        self.assertEqual(first["timing"]["time_field"], "engine_us")
        self.assertEqual(first["timing"]["on_time"], 2)
        self.assertEqual(first["timing"]["negatives"], 1)
        self.assertEqual(calibration["scripted_matches"], 2)
        self.assertEqual(calibration["measured_matches"], 2)
        self.assertEqual(calibration["sha256"]["measurement"], first["sha256"]["actions"])
        self.assertEqual((out / "measurement/samples/000000.payload").read_bytes(), b"Q06")
        again = replay(reader, self.frames, self.root / "repeat", deadline=1000,
                       script=out / "actions.log")
        self.assertEqual(first, again)
        self.assertFalse((self.root / "repeat/calibration.json").exists())
        self.assertFalse((self.root / "repeat/measurement").exists())
        # The unscored pass stops on the first missing tracked price. Each
        # step must replay the predecessor. A truncated pair cannot verify.
        truncated = self.root / "missing.log"
        full = (out / "actions.log").read_text().splitlines(keepends=True)
        dropped = [next(line for line in reversed(full) if line.startswith(f"C\t{key}\t"))
                   for key in ("first", "next")]
        # Even a fast single-action frame needs an entry in the table.
        # Simulate a price table collected on another route through it.
        truncated.write_text("".join(line.replace(line.split("\t")[2], "other-route", 1)
                                     if line in dropped else line for line in full))
        prior = truncated.read_bytes()
        for limit, last in [(0, "first"), (1, "next")]:
            incomplete = self.root / f"stop-{limit}"
            with self.assertRaises(subprocess.CalledProcessError) as error:
                replay(reader, self.frames, incomplete, deadline=1000, script=truncated,
                       fill_rounds=limit)
            self.assertEqual(error.exception.returncode, 3)
            log = (incomplete / "control/results.log").read_text()
            self.assertIn(f"K\t{last}\tincomplete", log)
            self.assertNotIn("C\tblank\t", log)
            self.assertFalse((incomplete / "verified.json").exists())
        repaired = self.root / "repaired"
        recovered = replay(reader, self.frames, repaired, deadline=1000, script=truncated,
                           fill_rounds=2)
        self.assertEqual((recovered["calls"], recovered["matches"]), (3, 2))
        self.assertEqual(truncated.read_bytes(), prior)
        fixed = prices_for(repaired / "actions.log")
        self.assertLessEqual(prices_for(truncated).items(), fixed.items())
        self.assertEqual(fixed.keys(), prices_for(out / "actions.log").keys()
                         | {("first", "other-route"), ("next", "other-route")})
        added = json.loads((repaired / "calibration/added.json").read_text())
        self.assertEqual([(i, key) for _, i, key, _, _ in added], [(0, "first"), (1, "next")])
        self.assertFalse((repaired / "calibration.json").exists())
        # Version 1 has no alignment target. Keep the unreached frame.
        self.frames.write_text(f"first\tin.gray8\t1\t{side}\t{side}\t513036\n")
        groups = self.root / "groups"
        groups.write_text("key\tparent\tpresentation\nfirst\torig\tview\n")
        sweep_dir = self.root / "sweep"
        result = sweep(reader, self.frames, sweep_dir, deadline=1000, groups=groups,
                       fill_rounds=1, alignments=["skip", "site-0"])
        calibration = json.loads((sweep_dir / "calibration.json").read_text())
        self.assertEqual(calibration["sha256"]["measurement"], result["sha256"]["seed"])
        self.assertEqual(calibration["sha256"]["actions"], result["sha256"]["actions"])
        self.assertFalse((sweep_dir / "skip/calibration.json").exists())
        self.assertEqual(result["matches"], {"current": 1, "skip": 1, "site-0": 1})
        self.assertEqual(result["on_time"], result["matches"])
        self.assertEqual(result["comparisons"]["skip"], {"unreached": 1})
        sites = json.loads((sweep_dir / "sites.json").read_text())
        self.assertEqual((sites["reached"], sites["immediate_upper"]), (0, 0))
        self.assertEqual(sites["frames"], [{"key": "first", "reached": False}])
