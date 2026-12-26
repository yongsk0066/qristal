"""Cross-check gray8_receipts stdout against a QRISTAL_DECISIONS=1 stderr.

One TSV/log pair per invocation of the runner, in capture order. Root ids
are session-local. This checks ownership, not optical equality or decoding
truth. Missing calls, truncation, orphan steps and counter rollbacks fail.
N rows bind ownership to a single engine. Earlier logs cannot establish
engine boundaries. If action-clock data are present, incomplete or missing
work and unpaired ledger entries invalidate the comparison.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def require(ok, what):
    if not ok:
        raise ValueError(what)


def between(before, after):
    return all(0 <= l <= r for l, r in zip(before, after, strict=True))


def spans(entries, columns):
    return [(int(row[columns]), int(row[columns]) + int(row[columns+1]), row)
            for row in entries]


def indexed(records):
    out = {int(r[2]): r for r in records}
    require(len(out) == len(records), "duplicate index")
    return out


def audit_frame(rows, call, legacy, roots, graphs, stats):
    require(not rows["O"], "omitted admissions")
    counts = [len(rows[k]) for k in "AIDH"]
    if rows["X"]:
        require(len(rows["X"]) == 1 and list(map(int, rows["X"][0][2:])) == counts+[0]*4,
                "missing or clipped route")
    else:
        require(legacy, "no extent record")
        stats["extent_unknown"] += 1
    require([int(call[k]) for k in ("intervals", "decisions")] == counts[1:3],
            "receipt count mismatch")
    for k in "IDH":
        require(list(indexed(rows[k])) == list(range(len(rows[k]))), "index gap " + k)
    active = {}
    for r in rows["A"]:
        seq = int(r[2])
        require(seq not in active, "offer after admission")
        if r[5] == "admit":
            require(0 < int(r[7]) <= int(r[8]) <= int(r[9]) and int(r[10]) < int(r[11]),
                    "invalid admission")
            active[seq] = r
    steps = indexed(rows["J"])
    projections = indexed(rows["P"])
    decisions = indexed(rows["D"])
    require(steps.keys() == decisions.keys(), "unmatched graph steps")
    require(projections.keys() <= steps.keys() and indexed(rows["R"]).keys() <= steps.keys(),
            "orphan projection or route")
    charge = (0, 0, 0)
    token = None
    for i, d in decisions.items():
        j = steps[i]
        frame, seq, origin, offer, graph, prior, scale, waiting = map(int, j[3:11])
        source = j[11]
        limit, cap, stop = map(int, j[12:15])
        a = active.get(seq)
        require(a and a[3] == "Rung4LatticeChartAtlas", "no admitted lattice job")
        start = int(d[9])
        end = start + int(d[17])
        require(int(a[6]) <= start <= end, "unordered job")
        require(limit > 0 and cap == int(a[11]) and stop > 0, "window mismatch")
        require((token is None or token == frame) and 0 < origin <= frame, "wrong exposure")
        token = frame
        root = origin, offer
        if root == (frame, seq):
            roots.add(root)
        require(root in roots, "unseen root")
        require(0 <= waiting <= 3 and (scale == 0 or 4 <= scale <= 16), "invalid scale or queue")
        require((graph > 0) == (int(d[18]) > 0), "emitted graph mismatch")
        require(graph >= 0 and prior >= 0 and (not graph or graph > prior), "cycle")
        if prior:
            require((*root, prior) in graphs, "unseen parent")
        if source in ("shared", "prior", "remeasure"):
            require(prior > 0, "missing parent")
        elif source in ("detector", "phase-fit"):
            require(prior == 0, "spurious parent")
        else:
            require(source in ("resume", "advance") and graph > 0, "unknown source")
        handoffs = [h for begin, finish, h in spans(rows["H"], 3)
                    if begin <= start and end <= finish]
        require(len(handoffs) == 1, "decision outside handoff")
        require(any(begin <= start and end <= finish and job[3] == a[3] and job[4] == a[4]
                    for begin, finish, job in spans(rows["I"], 5)), "decision outside rung")
        if origin < frame:
            require(handoffs[0][6] == "matched", "cross-frame graph without matching")
            stats["carried"] += 1
        if graph:
            identity = *root, graph
            shape = (prior, scale, d[4], *d[18:22])
            if source in ("resume", "advance"):
                require(graphs.get(identity) == shape, "resumed graph changed")
            else:
                require(identity not in graphs, "graph id reused")
                graphs[identity] = shape
        else:
            stats["no_graph"] += 1
        before, after = tuple(map(int, j[15::2])), tuple(map(int, j[16::2]))
        admitted = int(a[10]), int(a[12]), int(a[13])
        require(between(admitted, before) and between(charge, before) and between(before, after)
                and before[1] <= before[2] and after[1] <= after[2], "counter rollback")
        if i in projections:
            p = projections[i]
            entered, left = tuple(map(int, p[17::2])), tuple(map(int, p[18::2]))
            require(between(before, entered) and between(entered, left) and between(left, after),
                    "projection outside decision charges")
        charge = after
        stats[source] += 1
        stats["decisions"] += 1
        if d[8] == "Accepted":
            stats["accepted_" + source] += 1
    stats["calls"] += 1


def action_key(token):
    """The empty start of an interval means the beginning of this frame."""
    end, separator, start = token.partition("|")
    require(end and "|" not in start, "invalid action key")
    return end, start if separator else None


def check_interval(token, previous, transitions):
    end, start = action_key(token)
    require(start == (previous if transitions else None), "wrong action predecessor")
    return end


def audit_clock(rows, call, stats, transitions):
    require(len(rows["K"]) == 1 and not rows["G"], "incomplete cost coverage")
    mode, count, total = rows["K"][0][2:]
    require(mode in ("measure", "scripted"), "invalid clock mode")
    events = rows["C"]
    require(events and int(count) == len(events) == len(rows["B"]), "unmatched cost or charge")
    elapsed, previous, ids = 0, (0, 0, 0), set()
    last = ""
    for c, b in zip(events, rows["B"], strict=True):
        token, cost, end, source = c[2:]
        last = check_interval(token, last, transitions)
        require(token == b[2] and last not in ids, "missing or duplicated action")
        ids.add(last)
        require(source == ("measured" if mode == "measure" else mode), "mixed clocks")
        elapsed += int(cost)
        require(int(cost) >= 0 and int(end) == elapsed, "invalid elapsed time")
        _, used, _, trials, spent, *delta = map(int, b[3:])
        current = used, trials, spent
        require(between(previous, current) and trials <= spent
                and delta == [v-u for u, v in zip(previous, current, strict=True)],
                "action charge reset")
        previous = current
    require(int(total) == elapsed, "incorrect logical duration")
    if mode == "scripted":
        require(int(call["engine_us"]) == elapsed, "script duration mismatch")
    stats[mode] += 1


def audit(tsv, legacy=False):
    records = defaultdict(lambda: defaultdict(list))
    with tsv.with_suffix(".log").open() as f:
        for line in f:
            row = line.rstrip("\r\n").split("\t")
            if row[0] in set("OXAIHDRJPNTCBKG"):
                records[row[1]][row[0]].append(row)
    roots, graphs, totals, seen = set(), {}, Counter(), set()
    clocked = any(r.keys() & {"K", "C", "B", "T", "G"} for r in records.values())
    transitions = next(("|" in c[2] for r in records.values() for c in r["C"]), False)
    bounded = any(r.get("N") for r in records.values())
    previous, track = "", ""
    with tsv.open() as f:
        for call in csv.DictReader(f, delimiter="\t"):
            key = call["key"]
            require(key not in seen, "duplicate key " + key)
            seen.add(key)
            try:
                rows = records[key]
                if bounded:
                    require(len(rows["N"]) == 1, "missing session record")
                    group, predecessor = rows["N"][0][2:]
                    if group and group == track:
                        require(predecessor == previous, "wrong predecessor")
                    else:
                        require(not predecessor, "inherited work on new engine")
                        roots.clear()
                        graphs.clear()
                        totals["engines"] += 1
                    if clocked:
                        linked = [r[2:] for r in rows["T"]]
                        require(linked == ([[group, predecessor]] if group else []),
                                "clock sequence mismatch")
                    track, previous = group, key
                else:
                    totals["engine_boundary_unknown"] += 1
                if clocked:
                    audit_clock(rows, call, totals, transitions)
                for i, h in enumerate(rows["H"]):
                    if h[7] == "kept-graph":
                        require(h[5] == "none" and h[6] == "fresh" and
                                any(earlier[7] == "graph" for earlier in rows["H"][:i]),
                                "kept graph without an earlier offer")
                        totals["kept_graph"] += 1
                audit_frame(rows, call, legacy, roots, graphs, totals)
            except (ValueError, IndexError) as error:
                raise ValueError(f"{key} {error}") from error
    require(seen and seen == records.keys(), "unpaired exposure")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tsv", nargs="+", type=Path)
    parser.add_argument("--legacy", action="store_true", help="permit missing X extents, no completeness claim")
    args = parser.parse_args()
    for path in args.tsv:
        print(path.name, dict(sorted(audit(path, args.legacy).items())))
