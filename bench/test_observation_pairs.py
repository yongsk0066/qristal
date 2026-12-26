"""An alignment result cannot take credit for a later frame acquisition."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from observation_pairs import compatible, outcome, summarize_sites


def sample(kind, *fields):
    return [kind, "frame", "0", "1", "90", "1000", "2", "22", "23", "0", "3",
            *fields]


def choice(which="Some(12)", status="selected"):
    return sample("Q", "Current", "Some(12)", which, status, "0",
                  "[Offer { module: 12, original: 88, estimate: None }]")


class PairTests(TestCase):
    def test_forced_site_is_an_ordinal_in_the_original_table(self):
        q = choice()
        q[-1] = "[Offer { module: 4, original: 0, estimate: None }, " + q[-1][1:]
        q[11] = "Site(1)"
        search = [sample("W", "search"), sample("W", "no-displacement"), sample("W", "no-return")]
        checked = outcome([q, *search], 0)
        self.assertEqual(checked["eligible"], [[1, 12]])
        self.assertIsNone(checked["verified"])
        for order in ("Site(0)", "Site(2)", "Site(-1)"):
            q[11] = order
            with self.assertRaises(ValueError):
                outcome([q, *search], 0)
        q[11:15] = ["Site(0)", "Some(12)", "None", "no-site"]
        self.assertFalse(outcome([q, sample("W", "no-return")], 0)["searched"])

    def test_bounds_leave_incomplete_or_unpaired_choices_unknown(self):
        def arm(index, verified=None, limited=False, match="paired"):
            base = dict(eligible=[[0, 12], [2, 17]])
            a = dict(**base, order=f"Site({index})", verified=verified, observed_limit=limited,
                     searched=True, site=dict(base["eligible"])[index])
            row = dict(key="k", index=0, match=match, parent="p", presentation="s",
                       base=dict(action=base), variant=dict(action=a))
            return dict(clock="scripted", deadline_us=42000, pairs=[row])

        empty = arm(0)  # A completed search without a patch.
        for other in ([], [arm(2, limited=True)], [arm(2, match="different-prefix")]):
            r = summarize_sites([empty, *other])
            self.assertEqual((r["immediate_lower"], r["immediate_upper"]), (0, 1))
            self.assertEqual(r["frames"][0]["unresolved"], [17])
            self.assertIsNone(r["frames"][0]["attempts"][0]["verified"])
        for hit in (True, False):
            r = summarize_sites([empty, arm(2, verified=hit)])
            self.assertEqual((r["immediate_lower"], r["immediate_upper"]), (hit, hit))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_sites([empty, empty])
        other = arm(2)
        other["pairs"][0]["base"]["frame_success"] = False
        with self.assertRaisesRegex(ValueError, "reference"):
            summarize_sites([empty, other])

    def test_skip_held_and_no_displacement_have_no_verification_label(self):
        for status in ("skipped", "held", "no-site"):
            record = outcome([choice("None", status), sample("W", "no-return")], 0)
            self.assertFalse(record["searched"])
            self.assertIsNone(record["verified"])
            self.assertEqual(record["observed_limit"], status == "held")
        record = outcome([choice(), sample("W", "search"), sample("W", "no-displacement"),
                          sample("W", "no-return")], 0)
        self.assertTrue(record["searched"])
        self.assertIsNone(record["verified"])

    def test_only_the_chosen_site_can_take_credit(self):
        patch = sample("V", *([""]*13), "Some((Adaptive, [1, 0, 3, 0]))", "0")
        rows = [choice(), sample("W", "search"),
                sample("P", "Some(AlignmentProbe { module: 12, xy: [1., 1.] })"),
                sample("W", "verify"), patch, sample("W", "verified")]
        self.assertTrue(outcome(rows, 0)["verified"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            outcome(rows[:-1], 0)
        rows[2][-1] = rows[2][-1].replace("12", "2")
        with self.assertRaisesRegex(ValueError, "wrong alignment"):
            outcome(rows, 0)

    def test_a_cutoff_is_not_a_failed_action(self):
        start = [choice(), sample("W", "search"),
                 sample("P", "Some(AlignmentProbe { module: 12, xy: [1., 1.] })")]
        start[0][15] = "7"
        for reason, measured in (("patch-held", False), ("patch-invalid", False),
                                 ("update-unresolved", True), ("no-format", True)):
            record = outcome(start + [sample("W", reason), sample("W", "no-return")], 0)
            self.assertEqual(record["sampled"], measured)
            self.assertFalse(record["verification_started"])
            self.assertIsNone(record["verified"])
            self.assertEqual(record["pricing_script_us"], 7)
        patch = sample("V", *([""]*13), "None", "0")
        attempted = start + [sample("W", "verify"), patch]
        done = sample("W", "no-return")
        self.assertFalse(outcome(attempted + [done], 0)["verified"])
        for limited in ("limited", "no-return"):
            end = sample("W", limited)
            if limited == "no-return":
                end[9] = "1"
            record = outcome(attempted + [end], 0)
            self.assertTrue(record["verification_started"])
            self.assertTrue(record["observed_limit"])
            self.assertIsNone(record["verified"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            outcome(start + [done], 0)
        with self.assertRaisesRegex(ValueError, "unbound"):
            outcome(start + [patch, sample("W", "verify"), done], 0)
        with self.assertRaisesRegex(ValueError, "mixed intervention"):
            outcome(attempted + [sample("O"), done], 0)
        done[7] = "0"
        with self.assertRaisesRegex(ValueError, "reversed"):
            outcome(attempted + [done], 0)

    def test_matching_keys_and_layout_do_not_suffice(self):
        control = [sample("U"), choice()]
        trial = [sample("U"), choice("None", "skipped")]
        self.assertEqual(compatible((), 0, [], trial), "one-sided")
        self.assertEqual(compatible((), 0, [], []), "unreached")
        trial[0][7] = "30"
        self.assertEqual(compatible((), 0, control, trial), "different-prefix")
        trial[0][7] = control[0][7]
        with TemporaryDirectory() as name:
            roots = [Path(name)/x for x in ("base", "trial")]
            for root in roots:
                (root/"report").mkdir(parents=True)
                for s in ("xy64", "llr", "raw", "nearest", "support", "influence"):
                    (root/"report"/f"000000.0000.{s}").write_bytes(b"abc")
            self.assertEqual(compatible(roots, 0, control, trial), "paired")
            (roots[1]/"report/000000.0000.raw").write_bytes(b"abd")
            with self.assertRaisesRegex(ValueError, "measured parents"):
                compatible(roots, 0, control, trial)
