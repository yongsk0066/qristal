"""Fail-closed, paired single-symbol gray8_receipts comparison.

Each run directory contains results.tsv, results.log and samples/ written under
the same complete action script. The instrumented run also has report/observations.tsv.
No ground truth, raw bytes or engine state is inferred from a CRC. This checks
execution equivalence, not the correctness or cost of the script.
"""
import argparse
import csv
import json
import re
import math
import struct
import zlib
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from observation_samples import audit_planes
from validate_receipts import audit, between, require


EVENT_WIDTHS = {"S": (14,), "E": (12,), "B": (12,), "D": (17,), "U": (21,),
                "W": (12,), "O": (26,), "Q": (17,), "P": (12,), "V": (26,), "A": (13, 19),
                "J": (18,), "M": (18,), "R": (12, 18), "L": (15,), "Y": (12,)}

# The out-of-band study uses Debug for diagnostic structs. Fail on changes
# to the binding format instead of silently accepting only a partial match.
STEP = re.compile(
    r'Some\(GraphStep \{ frame: (\d+), seq: (\d+), root_frame: (\d+), root_seq: (\d+), '
    r'graph: (\d+), predecessor: (\d+), scale_eighths: (\d+), waiting: (\d+), '
    r'source: "([a-z-]+)", admission_us: (\d+), admission_evals: (\d+), limit_us: (\d+), '
    r'evaluations: \[(\d+), (\d+)\], trials: \[(\d+), (\d+)\], spent_q48: \[(\d+), (\d+)\] \}\)'
)


def rows(path):
    with path.open() as file:
        for line in file:
            yield line.rstrip("\r\n").split("\t")


def calls(root):
    return _checked_calls(root, "scripted")


def _checked_calls(root, clock, *, keep_elapsed=False):
    path = root / "results.tsv"
    stats = audit(path)
    require(stats["calls"] == stats[clock] == sum(1 for _ in rows(path))-1,
            f"complete {clock} frames required")
    require(not stats["engine_boundary_unknown"], "missing engine boundary")
    with path.open() as file:
        reader = csv.DictReader(file, delimiter="\t")
        fields = reader.fieldnames
        require(fields and len(set(fields)) == len(fields), "missing or duplicate columns")
        result = list(reader)
    require(result and all(None not in r and None not in r.values() for r in result),
            "empty or malformed calls")
    require(len({r["key"] for r in result}) == len(result), "duplicate frame key")
    for record in result:
        require(record["wrong"] == "0", "unexpected payload")
        # Wall time and acquisition jitter are independent measurements.
        if not keep_elapsed:
            del record["elapsed_us"]
        del record["pace_delta_us"]
    return result


def deadline_profile(records, clock, deadline_us):
    """Grade verified single-symbol calls. Replay process speed is not modeled time."""
    require(deadline_us > 0 and clock in ("measure", "scripted"), "invalid timing contract")
    field = "elapsed_us" if clock == "measure" else "engine_us"
    timely = set()
    late_hits, late_misses, late_negatives, late_context = [], [], [], []
    targets = negatives = 0
    for i, row in enumerate(records):
        us = int(row[field])
        kind = row.get("population")
        require(us >= 0 and row["wrong"] == "0" and row["hit"] in ("0", "1")
                and kind in ("target", "negative", "context"), "unverified timing row")
        if kind == "context":
            if us > deadline_us:
                late_context.append(i)
        elif kind == "negative":
            require(row["hit"] == "0", "symbol on negative frame")
            negatives += 1
            if us > deadline_us:
                late_negatives.append(i)
        else:
            targets += 1
            if us > deadline_us:
                (late_hits if row["hit"] == "1" else late_misses).append(i)
            elif row["hit"] == "1":
                timely.add(i)
    return dict(time_field=field, deadline_us=deadline_us, targets=targets, negatives=negatives,
                on_time=len(timely), late_hits=late_hits, late_misses=late_misses,
                late_negatives=late_negatives, late_context=late_context), timely


def _compare_deadlines(a, b, deadline_us):
    """Compare aligned calls. A deadline can be missed even when neither reader returns a QR."""
    measured, x = deadline_profile(a, "measure", deadline_us)
    scripted, y = deadline_profile(b, "scripted", deadline_us)

    def overruns(profile):
        return {i for field in ("late_hits", "late_misses", "late_negatives", "late_context")
                for i in profile[field]}

    left, right = overruns(measured), overruns(scripted)
    return dict(measured=measured, scripted=scripted,
                on_time_hits=dict(measured_only=sorted(x - y), scripted_only=sorted(y - x)),
                overruns=dict(measured_only=sorted(left - right), scripted_only=sorted(right - left),
                              both=sorted(left & right)))


def check_fit_path(events):
    """Check one measured read, including a possible shadow or alternate fit."""
    if not events:
        return
    first, *tail = events
    require(first[0] == "M" and all(e[3] == first[3] for e in tail), "unbound registration")
    if not tail:
        # The optional direct experiment may be disabled.
        return
    if tail[0][0] == "A":
        rebound = tail.pop(0)
        status = rebound[10]
        require(status in {"held", "missing-centers", "native-source", "verified",
                           "no-read", "conflict", "interrupted"}, "unknown remeasurement")
        measured = status in {"verified", "no-read", "conflict", "interrupted"}
        require((len(rebound) == 19) == measured, "missing or excess remeasurement")
        if len(rebound) == 19:
            require(rebound[12] == "Adaptive" and rebound[13:15] == first[12:14]
                    and rebound[16] == first[15], "remeasurement moved centers")
        if status == "verified":
            require(rebound[15] == first[14], "remeasurement changed symbol")
        elif status != "native-source":
            require(not tail, "unverified remeasurement entered fit")
            return
    require(tail and tail[-1][0] == "R", "missing registration result")
    result = tail.pop()
    template = bool(tail) and tail[0][0] == "L"
    if template:
        fit = tail.pop(0)
        require(int(fit[11]) == int(first[12])**2, "template size mismatch")
        if tail and tail[0][0] == "Y" and tail[0][11] == "try-alternate":
            require(fit[10] == "1" and tail.pop(0)[10], "invalid alternate")
    if result[10] == "verified":
        require(template and not tail and len(result) == 18 and result[11] == "Adaptive"
                and result[12:15] == first[12:15], "unverified registration")
        return
    require(result[10] in ("assessed", "unresolved") and result[11:] == [""],
            "malformed registration result")
    if tail and tail[0][0] == "J":
        require(template and len(tail) == 2 and tail[1][10] in ("CodeChanged", "Unverified"),
                "rejected sample without verification")
        tail.pop(0)
    require(len(tail) == 1 and tail[0][0] == "Y" and tail[0][11] == "stop" and tail[0][10],
            "missing registration cause")


def check_observations(root, calls):
    # The wall reading is local to one invocation. The observation header
    # must bind to that reading even when the paired run takes longer.
    with (root / "results.tsv").open() as source:
        walls = [(row["key"], row["elapsed_us"]) for row in csv.DictReader(source, delimiter="\t")]
    require(len(walls) == len(calls), "wrong wall-time row count")
    admitted = defaultdict(list)
    charges, steps, status = {}, {}, {}
    for r in rows(root / "results.log"):
        if r[0] == "A" and r[5] == "admit":
            admitted[r[1]].append(r[2:5])
        if r[0] == "B":
            charges[r[1]] = [int(r[i]) for i in (4, 6, 7)]
        if r[0] == "J":
            steps[r[1], r[2]] = tuple(r[3:])
        if r[0] == "D":
            status[r[1], r[2]] = r[8]
    stream = iter(rows(root / "report" / "observations.tsv"))
    for index, call in enumerate(calls):
        key = call["key"]
        f = next(stream, [])
        require(len(f) == 21 and f[:3] == ["F", key, str(index)], "missing frame " + key)
        require(walls[index] == (key, f[15]) and f[15].isascii() and f[15].isdecimal(),
                f"wall time does not match call {index}")
        require(int(f[4]) >= 0 and f[5:7] == ["0", "-1"] and f[8] == "1"
                and f[16:20] == ["0"] * 4,
                "incomplete frame " + key)
        require(f[9] == call["engine_us"] and f[20] == call["channel"], "return mismatch " + key)
        require(list(map(int, f[11:14])) == charges[key], "final ledger mismatch " + key)
        started, owner, charge = [], "-", [0, 0, 0, 0]
        fit_path = []
        for j in range(int(f[4])):
            e = next(stream, [])
            require(e and len(e) in EVENT_WIDTHS.get(e[0], ()) and e[1:3] == [key, str(j)],
                    "unknown, malformed or missing event " + key)
            if e[0] == "S":
                require(owner == "-" and e[3] != "-", "overlapping dispatch")
                owner = e[3]
                started.append([owner, *e[10:12]])
            require(e[3] == owner, "wrong dispatch owner")
            if e[0] in ("M", "S", "E"):
                check_fit_path(fit_path)
                fit_path.clear()
            if e[0] in ("M", "A", "L", "Y", "J", "R"):
                fit_path.append(e)
            now = [int(e[k]) for k in (4, 6, 7, 8)]
            require(between(charge, now), "account rollback")
            charge = now
            if e[0] == "E":
                require(owner != "-", "unmatched dispatch end")
                owner = "-"
        check_fit_path(fit_path)
        require(owner == "-" and started == admitted[key], "admission/start mismatch " + key)
        require(between(charge, [int(f[9]), *charges[key]]), "final rollback")
        for j in range(int(call["decisions"])):
            g = next(stream, [])
            require(len(g) == 7 and g[:3] == ["G", key, str(j)],
                    "missing graph binding " + key)
            step = STEP.fullmatch(g[3])
            require(step and step[1] == f[3] and step.groups() == steps.get((key, str(j)))
                    and g[6] == status.get((key, str(j))), "wrong graph binding " + key)
    require(next(stream, None) is None, "orphan observation")


def check_samples(root, results):
    """Require winner inputs. Only a raster read can substitute its actual warp for centers."""
    initial = [r[1] for r in rows(root / "results.log") if r[0] == "E"]
    fit = set(initial)
    require(len(initial) == len(fit), "duplicate fit record")
    files = set()
    folder = root / "samples"
    for i, row in enumerate(results):
        require(row["hit"] in ("0", "1"), "expected single-symbol call")
        if row["hit"] == "0":
            continue
        stem = f"{i:06}."
        files.update([stem + "payload", stem + "layout"])
        n = int(row["qr"])
        layout = (folder / (stem + "layout")).read_text().split(maxsplit=5)
        require(len(layout) == 6 and 1 <= int(layout[0]) <= 40 and 17 + int(layout[0])*4 == n
                and int(layout[1]) in range(4) and int(layout[2]) in range(8)
                and layout[3] in ("false", "true")
                and re.fullmatch(r"Some\([A-Za-z0-9]+\)", layout[4]),
                "invalid sample layout " + row["key"])
        spans = [("llr", 4, "llr_crc")]
        if layout[4] == "Some(Rectified)" and not (folder / (stem + "centers")).exists():
            require(int(row["center_crc"]) == 0, "missing declared centers")
            warp, raster = [folder / (stem + suffix) for suffix in ("warp", "raster")]
            header = struct.Struct("<III13d")
            require(warp.is_file() and warp.stat().st_size >= header.size, "missing warp")
            blob = warp.read_bytes()
            size, grid, crc, *geometry = header.unpack_from(blob)
            require(len(blob) == header.size + grid*grid*8 and geometry[1] > 0
                    and all(map(math.isfinite, geometry))
                    and all(math.isfinite(v) for v, in struct.iter_unpack("<f", blob[header.size:])),
                    "invalid warp")
            require(size and raster.is_file() and raster.stat().st_size == size*size
                    and zlib.crc32(raster.read_bytes()) == crc, "invalid raster")
            files.update([warp.name, raster.name])
        else:
            spans.append(("centers", 8, "center_crc"))
        if row["key"] in fit:
            fit.remove(row["key"])
            spans.extend([("initial", 8, None), ("initial-llr", 4, None)])
        for label, stride, checksum in spans:
            name = stem + label
            files.add(name)
            p = folder / name
            require(p.is_file() and p.stat().st_size == n*n*stride, "invalid sample " + name)
            buf = p.read_bytes()
            if checksum:
                require(zlib.crc32(buf) == int(row[checksum]), "stale sample " + name)
            require(all(math.isfinite(x) for x, in struct.iter_unpack("<f", buf)),
                    "nonfinite sample " + name)
    require(not fit, "orphan fit record")
    require(files == {p.name for p in folder.iterdir()}, "missing or unexpected sample files")
    return files


def traces(root):
    """Yield account-checked, fully recorded scripted frames in order."""
    answers = calls(root)
    check_samples(root, answers)
    check_observations(root, answers)
    audit_planes(root / "report")
    stream = iter(rows(root / "report/observations.tsv"))
    for answer in answers:
        frame = next(stream)
        events = [next(stream) for _ in range(int(frame[4]))]
        for _ in range(int(answer["decisions"])):
            next(stream)
        yield answer, frame, events


def check_pair(control, observed):
    """Locate the first unequal receipt without dumping input IDs or QR contents."""
    left, right = calls(control), calls(observed)
    with (control / "results.log").open("rb") as a, (observed / "results.log").open("rb") as b:
        for line, (x, y) in enumerate(zip_longest(a, b), 1):
            if x == y:
                continue
            if x is None or y is None:
                raise ValueError(f"different receipt counts at line {line}")
            field = next(i for i, (u, v) in enumerate(
                zip_longest(x.split(b"\t"), y.split(b"\t")), 1) if u != v)
            raise ValueError(f"different receipt at line {line}, field {field}")
    for index, (x, y) in enumerate(zip_longest(left, right)):
        require(x is not None and y is not None, f"different call counts at frame {index}")
        if x != y:
            fields = sorted(k for k in x.keys() | y.keys() if k not in x or k not in y or x[k] != y[k])
            raise ValueError(f"different outcomes or costs at frame {index}: {fields}")
    return left, right


def action_splits(control, observed, *, calibration=False, deadline_us=None):
    """Locate the first difference in two traces.

    The ordinary comparison explains different scripted policies or budgets.
    With calibration, the first trace must come from the wall clock. Compare
    the reader's decisions and output bytes even if the script charges an
    unchanged action ID after a different amount of work.
    """
    require(deadline_us is None or (calibration and deadline_us > 0),
            "a common deadline requires calibration and a positive horizon")

    def load(root, clock):
        results = _checked_calls(root, clock, keep_elapsed=deadline_us is not None)
        records = defaultdict(lambda: defaultdict(list))
        for row in rows(root / "results.log"):
            if row[0] in ("C", "B", "N"):
                records[row[1]][row[0]].append(row)
        return results, records

    a, ra = load(control, "measure" if calibration else "scripted")
    b, rb = load(observed, "scripted")
    changes = defaultdict(list)
    if calibration:
        left_files = check_samples(control, a)
        right_files = check_samples(observed, b)
        for name in sorted(left_files | right_files):
            if (name not in left_files or name not in right_files or
                    (control / "samples" / name).read_bytes() !=
                    (observed / "samples" / name).read_bytes()):
                index, suffix = name.split(".", 1)
                changes[int(index)].append(suffix)
    splits = []
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        key = x["key"]
        u, v = ra[key], rb[key]
        require(key == y["key"] and u["N"] == v["N"], f"different frame or track at {i}")
        require(x.get("population") == y.get("population"), f"different population at {i}")
        split = {}
        for j, (left, right) in enumerate(zip_longest(u["C"], v["C"])):
            if left is None or right is None or left[2] != right[2]:
                split["common_actions"] = j
                split["next"] = [r[2] if r else None for r in (left, right)]
                split["before_us"] = [int(s["C"][j-1][4]) if j else 0 for s in (u, v)]
                break
            if left[3] != right[3] and "first_price_change" not in split:
                split["first_price_change"] = j
            if u["B"][j][8:] != v["B"][j][8:] and "first_charge_change" not in split:
                split["first_charge_change"] = j
        if calibration:
            # Compare completion and the winning route separately from cost.
            # Calibration reads a running clock inside each action. A script
            # advances only at action boundaries and can complete more work.
            fields = [k for k in ("channel", "qr", "status", "decisions", "intervals",
                                   "seeds", "rings", "corners", "revised", "surface",
                                   "temporal", "joins") if x.get(k) != y.get(k)]
            if fields:
                split["outcome_fields"] = fields
            if i in changes:
                split["sample_fields"] = changes[i]
        if split or x["hit"] != y["hit"]:
            if calibration and x.get("population") == "context":
                split["context"] = True
            splits.append({"frame": i, "hits": [int(x["hit"]), int(y["hit"])], **split})
    summary = {"calls": len(a), "splits": splits}
    if calibration:
        # Context may affect a later decision but has no expected payload.
        scored = [(x["hit"], y["hit"]) for x, y in zip(a, b, strict=True)
                  if x.get("population") != "context"]
        summary.update(scored=len(scored), measured_only=scored.count(("1", "0")),
                       scripted_only=scored.count(("0", "1")))
        if deadline_us is not None:
            summary["timing"] = _compare_deadlines(a, b, deadline_us)
    return summary


def compare(control, observed):
    left, right = check_pair(control, observed)
    check_observations(observed, right)
    files = check_samples(control, left)
    require(files == check_samples(observed, right), "sample set mismatch")
    for name in sorted(files):
        require((control / "samples" / name).read_bytes() ==
                (observed / "samples" / name).read_bytes(), "different sample " + name)
    return {"calls": len(left), "sample_files": len(files)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("observed", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--explain", action="store_true",
                      help="diagnose different scripted policies or budgets, skip equivalence check")
    mode.add_argument("--calibration", action="store_true",
                      help="diagnose a measured run and its scripted replay, skip equivalence check")
    parser.add_argument("--deadline-us", type=int,
                        help="also compare wall return vs logical return in --calibration")
    args = parser.parse_args()
    if args.deadline_us is not None and (not args.calibration or args.deadline_us <= 0):
        parser.error("--deadline-us needs --calibration and a positive limit")
    if args.explain or args.calibration:
        print(json.dumps(action_splits(args.control, args.observed, calibration=args.calibration,
                                      deadline_us=args.deadline_us)))
    else:
        print(compare(args.control, args.observed))
