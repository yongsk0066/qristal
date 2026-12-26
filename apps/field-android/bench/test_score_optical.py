"""Exercise real CLI scoring with synthetic elapsed timestamps and empty/mixed replies."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class OpticalScore(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.digest = hashlib.sha256(b"test").hexdigest()
        self.frames = []
        for label in ["before", "after"]:
            self.write("clock-" + label + ".json", {"best": {"hostMs": 0, "offsetMs": 0}})
        positive = dict(hostStartMs=0, hostEndMs=1200, expected="test", id="a",
                        group="g", trial=0, paintCalls=0, amplitudePt=0, frequencyHz=0)
        self.lines("scene-intervals.jsonl", [positive, dict(positive, id="b", expected=None,
                                                          hostStartMs=1200, hostEndMs=2400)])

    def write(self, name, data):
        (self.root / name).write_text(json.dumps(data))

    def lines(self, name, data):
        (self.root / name).write_text("".join(json.dumps(row) + "\n" for row in data))

    def call(self, at_ms, duration, outputs):
        perf = dict(captureToAnalyzerUs=0, sdkStartNs=80, sdkEndNs=80 + duration,
                    sdkWallUs=duration // 1000)
        self.frames.append(dict(atMs=at_ms, frame=perf, payloadSha256=outputs,
                                sdkUs={"total": duration // 1000}))

    def grade(self, success=True, **overrides):
        session = dict(writtenFrames=len(self.frames), completedAnalyses=len(self.frames),
                       queueDrops=0, status="stopped", budgetMs=42)
        self.write("session.json", {**session, **overrides})
        self.lines("frames.jsonl", self.frames)
        proc = subprocess.run([sys.executable, Path(__file__).with_name("score_optical.py"),
                               self.root], capture_output=True, text=True)
        self.assertEqual(success, proc.returncode == 0, proc.stderr)
        if success:
            return json.loads((self.root / "optical-summary.json").read_text())
        return proc.stderr

    def test_first_exact_on_time_keeps_late_debt_and_duplicate(self):
        self.call(100, 500_000, [self.digest])  # transition, never part of primary
        self.call(250, 42_000_001, [self.digest])  # rounded microseconds appear in budget
        self.call(350, 4_000_000, [self.digest, self.digest])
        self.call(450, 42_000_000, [self.digest])
        self.call(1600, 1_000_000, [self.digest])  # negative scene
        r = self.grade()
        self.assertTrue(r["strictPrefixCoverageComplete"])
        self.assertEqual(r["sessionSdkWallLate"], 1)
        a = r["aggregate"]
        self.assertEqual(a["firstOnTimeMs"]["median"], 492)
        self.assertEqual(a["onTimeExactFrames"], 1)
        self.assertEqual(a["strictPrefixPresentations"], 0)
        self.assertEqual(a["acquiredByCall"]["2"], 0)
        self.assertEqual(a["acquiredByCall"]["3"], 1)
        self.assertEqual(a["duplicateOutputs"], 1)
        self.assertEqual(a["wrongFrames"], 1)
        self.assertFalse(self.grade(queueDrops=1)["strictPrefixCoverageComplete"])

    def test_late_after_first_is_counted_separately(self):
        self.call(333, 1_000_000, [self.digest])
        self.call(666, 43_000_000, [])
        r = self.grade()["aggregate"]
        self.assertEqual((r["strictPrefixPresentations"], r["lateSdkCalls"]), (1, 1))
        self.assertIn("incomplete frame export", self.grade(False, writtenFrames=1))
        self.frames[0]["frame"]["sdkWallUs"] = 42
        self.assertIn("inconsistent SDK", self.grade(False))
        del self.frames[0]["frame"]["sdkEndNs"]
        self.assertIn("incomplete SDK", self.grade(False))

    def test_first_read_has_symmetric_guards_and_uses_display_onset(self):
        self.call(74, 1_000_000, [self.digest])
        self.call(75, 42_000_001, [self.digest])
        self.call(330, 1_000_000, [])
        self.call(1100, 3_500_000, [self.digest])
        self.call(1126, 1_000_000, [self.digest])
        r = self.grade()
        self.assertEqual((r["guardMs"], r["firstReadGuardMs"]), (250, 75))
        a = r["aggregate"]
        self.assertEqual(a["firstOnTimeMs"], {"n": 0})
        self.assertEqual(a["firstOnTime75Ms"]["median"], 1103.5)
        self.assertEqual(a["strictPrefix75Presentations"], 0)
        self.assertEqual(a["acquiredByCall75"]["2"], 0)
        self.assertEqual(a["acquiredByCall75"]["3"], 1)
        self.assertEqual(r["sessionSdkWallLate"], 1)
        self.frames.pop(3)
        self.assertEqual(self.grade()["aggregate"]["firstOnTime75Ms"], {"n": 0})


if __name__ == "__main__":
    unittest.main()
