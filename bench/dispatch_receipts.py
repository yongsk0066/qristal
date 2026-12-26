"""Check and reduce QRISTAL_DISPATCH=1 from gray8_receipts.

Pair a manifest output .tsv with its .log. Dispatch times use a wall clock
within this call; remaining times use the budget clock. A reduced width is
not necessarily a saving. Neither is the sum of tile durations a wall time
or a CPU measurement. No inference about uninstrumented sequential code.
"""
import argparse
from collections import defaultdict
import csv
from math import isqrt
from pathlib import Path
from sys import stdout

from validate_receipts import require


def join(w, y, call_us):
    require(len(w) == 7 and len(y) == 16 and w[1:3] == y[1:3], "unmatched detail")
    logical, width, n, us = map(int, w[3:])
    _, key, index, stage = y[:4]
    units, start, _, _, stop = y[4:9]
    units, start, stop = map(int, (units, start, stop))
    before, after = y[9:11]
    active, caller, work, finished = map(int, y[11:15])
    mask = y[-1]
    require(stage and units >= 0 and logical >= 1 and 0 <= caller <= min(1, active),
            "invalid job")
    require(0 <= start <= stop <= call_us * 1000 and stop - start < (us + 1) * 1000,
            "invalid span")
    require((before == after == "-" and stage == "map") or
            (stage != "map" and 0 <= int(after) <= int(before)), "invalid allowance")
    first, last = y[6:8]
    if n:
        first, last = map(int, (first, last))
        require(0 < active <= width <= n and (width > 1 or caller == 1),
                "inconsistent participation")
        require(start <= first <= last <= stop and 0 <= work <= active * (last - first),
                "invalid tile durations")
        require(len(mask) == n and set(mask) <= set("01") and finished == mask.count("1"),
                "inconsistent completion")
    else:
        require(first == last == mask == "-" and not any((width, active, work, finished)),
                "empty dispatch")
    return dict(key=key, index=index, stage=stage, units=units, n=n, logical=logical,
                width=width, active=active, caller=caller, finished=finished,
                start_ns=start, stop_ns=stop, dispatch_ns=stop-start,
                to_first_ns=first-start if n else None,
                until_joined_ns=stop-last if n else None, work_ns=work,
                before_us=before, after_us=after,
                until_return_upper_ns=call_us * 1000-stop)


def check_plan(row, flags, announced):
    """Check the two factors against the width that actually ran, including serial gates."""
    row.update(bound=None, gate=None, cap=None, wanted=None, launch_us=None, at_gate_us=None)
    if not flags or row["stage"] == "map":
        require(announced is None, "unexpected tile plan")
        return row
    require(announced is not None and len(announced) == 9 and announced[3:5] == flags,
            "missing or changed tile plan")
    bound, gate, cap, wanted, estimate = map(int, announced[3:8])
    n = row["n"]
    size = min(cap, 1 + isqrt(n-1) if bound and n else n)
    require(1 <= cap <= 32 and wanted == max(1, size) and estimate == (wanted-1)*250,
            "invalid launch estimate")
    at_gate = announced[8]
    if gate and estimate:
        require(at_gate != "-" and int(at_gate) >= int(row["before_us"]), "lost gate time")
        size = 1 if int(at_gate) <= estimate else wanted
    else:
        require(at_gate == "-", "spurious gate time")
    require(size == row["width"], "planned and executed widths differ")
    row.update(bound=bound, gate=gate, cap=cap, wanted=wanted, launch_us=estimate, at_gate_us=at_gate)
    return row


def parse(path):
    events = defaultdict(lambda: defaultdict(dict))
    lengths, factors = {}, {}
    with path.with_suffix(".log").open() as f:
        for line in f:
            r = line.rstrip("\r\n").split("\t")
            if r[0] == "Z":
                require(len(r) in (3, 5) and r[1] not in lengths, "duplicate/missing length")
                factors[r[1]] = r[3:]
                require(set(r[3:]) <= {"0", "1"}, "invalid plan factors")
                lengths[r[1]] = int(r[2])
            elif r[0] in ("W", "Y", "L"):
                target = events[r[1]][r[0]]
                i = int(r[2])
                require(i not in target, "duplicate dispatch")
                target[i] = r
    seen = set()
    with path.open() as tsv:
        for call in csv.DictReader(tsv, delimiter="\t"):
            key = call["key"]
            require(key not in seen and key in lengths, "unpaired call")
            seen.add(key)
            total = lengths[key]
            maps = events[key]
            require(total >= 0 and set(range(total)) == maps["W"].keys() == maps["Y"].keys(),
                    "incomplete dispatch")
            require(maps["L"].keys() <= maps["W"].keys(), "orphan plan")
            for i in range(total):
                row = join(maps["W"][i], maps["Y"][i], int(call["elapsed_us"]))
                yield dict(source=path.name, **check_plan(row, factors[key], maps["L"].get(i)))
    require(seen and lengths.keys() == seen == events.keys(), "unknown call")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tsv", type=Path, nargs="+")
    writer = None
    for file in p.parse_args().tsv:
        for record in parse(file):
            if writer is None:
                writer = csv.DictWriter(stdout, fieldnames=record.keys(), delimiter="\t")
                writer.writeheader()
            writer.writerow(record)
