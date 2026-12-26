"""Run one paired Gray8 replay in a new, private directory.

The reader gets the same manifest and action costs on both runs. Inspect
the selected bytes before and after each run, including on misses. This
requires stable input files. It does not guard against concurrent writers.
"""
import argparse
from collections import Counter
import csv
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from compare_observations import action_splits, compare, deadline_profile, rows
from observation_samples import audit_planes
from validate_receipts import action_key, check_interval, require


def feed(digest, path, offset=0, length=None):
    with path.open("rb") as f:
        f.seek(offset)
        while length != 0:
            block = f.read(1 << 20 if length is None else min(length, 1 << 20))
            if not block:
                require(length is None, "truncated input plane")
                break
            digest.update(block)
            if length is not None:
                length -= len(block)
    return digest.hexdigest()


def fingerprint(path):
    return feed(hashlib.sha256(), path)


def inputs(manifest):
    exposures = {}
    planes = hashlib.sha256()
    for i, fields in enumerate(rows(manifest)):
        require(6 <= len(fields) <= 8, f"invalid input columns at frame {i}")
        key, name, offset, width, height, target, *rest = fields
        track = rest[0] if rest else ""
        require(key and key not in exposures, f"empty or duplicate key at frame {i}")
        require(target == "-" or (target == "?" and track) or
                re.fullmatch(r"(?:[0-9a-fA-F]{2})*", target), f"invalid target at frame {i}")
        offset, width, height = map(int, (offset, width, height))
        require(offset >= 0 and min(width, height) > 0, f"invalid dimensions at frame {i}")
        feed(planes, manifest.parent / name, offset, width * height)
        exposures[key] = (track, target)
    require(any(t != "?" for _, t in exposures.values()), "missing scored frames")
    return dict(manifest=fingerprint(manifest), planes=planes.hexdigest()), exposures


def prices_for(script):
    prices = {}
    transitions = None
    for r in rows(script):
        if r[0] == "C":
            _, key, action, delta, _, source = r
            _, start = action_key(action)
            paired = start is not None
            require(transitions is None or transitions == paired, "mixed action key formats")
            transitions = paired
            require((key, action) not in prices and source in ("measured", "scripted")
                    and int(delta) >= 0, "invalid action table")
            prices[key, action] = int(delta)
        require(r[0] != "G" and not (r[0] == "K" and r[2] == "incomplete"),
                "incomplete calibration")
    require(prices, "empty action table")
    return prices


def uses_transitions(prices):
    # prices_for checks the whole table, including unused alternatives.
    require(prices, "empty action table")
    return "|" in next(iter(prices))[1]


def bind(folder, exposures, script):
    """Reject a shared omission, wrong price or wrong returned payload."""
    prices = prices_for(script)
    boundaries = {}
    for r in rows(folder / "results.log"):
        if r[0] == "C":
            require(prices.get((r[1], r[2])) == int(r[3]), "unexpected action price")
        if r[0] == "N":
            require(r[1] not in boundaries, "duplicate engine boundary")
            boundaries[r[1]] = r[2]
    require(boundaries == {k: v[0] for k, v in exposures.items()}, "wrong track or frame")
    hits = 0
    with (folder / "results.tsv").open() as f:
        actual = csv.DictReader(f, delimiter="\t")
        for i, (row, key) in enumerate(zip(actual, exposures, strict=True)):
            target = exposures[key][1]
            pop = {"-": "negative", "?": "context"}.get(target, "target")
            require(row["key"] == key and row["population"] == pop,
                    f"input mismatch at frame {i}")
            if row["hit"] == "1" and pop != "context":
                payload = folder / "samples" / f"{i:06}.payload"
                require(pop == "target" and payload.read_bytes() == bytes.fromhex(target),
                        f"payload mismatch at frame {i}")
                hits += 1
    return hits


def invoke(exe, manifest, deadline, policy, settings, stdout, stderr):
    env = {k: v for k, v in os.environ.items() if not k.startswith("QRISTAL_")}
    env.update(QRISTAL_DECISIONS="1", QRISTAL_RAIL="off", **settings)
    with stdout.open("xb") as results, stderr.open("xb") as log:
        subprocess.run([exe, manifest, str(deadline), policy], cwd=manifest.parent,
                       stdout=results, stderr=log, env=env, check=True)


def measure(dest, run, table, transition_costs):
    """Retain the real call, including a miss that becomes a hit in replay."""
    source = dest / "measurement"
    source.mkdir()
    mode = "measure-transitions" if transition_costs else "measure"
    run(dict(QRISTAL_ACTIONS=mode, QRISTAL_SAMPLES_DIR=str(source / "samples")),
        source / "results.tsv", source / "results.log")
    table.write_bytes((source / "results.log").read_bytes())
    return fingerprint(table)


def report_calibration(dest, control, exposures, table, seed, deadline):
    # Discovery may add prices but must preserve every measured charge.
    source = dest / "measurement"
    require(fingerprint(source / "results.log") == seed, "changed calibration")
    report = action_splits(source, control, calibration=True,
                           deadline_us=deadline * 1000 if deadline else None)
    report["measured_matches"] = bind(source, exposures, table)
    report["scripted_matches"] = bind(control, exposures, table)
    report["sha256"] = dict(measurement=seed, actions=fingerprint(table))
    (dest / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")


def replay(reader, manifest, dest, *, control=None, script=None, deadline=42, policy="ADAPTIVE",
           alignment=None, fill_rounds=0, transition_costs=False):
    require(deadline >= 0, "invalid deadline")
    require(fill_rounds >= 0, "invalid calibration limit")
    manifest = manifest.absolute()
    reader = reader.resolve(strict=True)
    control = control.resolve(strict=True) if control else reader
    dest = dest.absolute()
    dest.mkdir(mode=0o700)
    original, exposures = inputs(manifest)
    binaries = {f: fingerprint(f) for f in {control, reader}}
    costs = dest / "actions.log"

    def run(exe, options, stdout, stderr):
        if alignment:
            options["QRISTAL_ALIGNMENT"] = alignment
        try:
            invoke(exe, manifest, deadline, policy, options, stdout, stderr)
        finally:
            require(inputs(manifest) == (original, exposures), "input changed during replay")
            require(fingerprint(exe) == binaries[exe], "reader changed during replay")

    reference = partial(run, control)
    if script is None:
        seed = measure(dest, reference, costs, transition_costs)
    else:
        costs.write_bytes(script.read_bytes())
    paired = uses_transitions(prices_for(costs))
    require(not transition_costs or paired, "transition costs required")
    if fill_rounds:
        discovery = dest / "calibration"
        discovery.mkdir()
        (discovery / "seed.log").write_bytes(costs.read_bytes())
        extend_table(discovery, reference, costs, exposures, [None], fill_rounds)
    frozen = fingerprint(costs)
    for name, exe in (("control", control), ("observed", reader)):
        folder = dest / name
        folder.mkdir()
        options = dict(QRISTAL_SAMPLES_DIR=str(folder / "samples"), QRISTAL_ACTIONS=str(costs))
        if name == "observed":
            options.update(QRISTAL_STUDY_DIR=str(folder / "report"), QRISTAL_STUDY_SAMPLES="1")
        run(exe, options, folder / "results.tsv", folder / "results.log")
        require(fingerprint(costs) == frozen, "clock changed during replay")

    # compare checks equality of both runs, including sample bytes. Bind
    # that common result to the original manifest and the supplied costs.
    result = compare(dest / "control", dest / "observed")
    result["matches"] = bind(dest / "control", exposures, costs)
    if deadline:
        with (dest / "control/results.tsv").open() as file:
            timing, _ = deadline_profile(csv.DictReader(file, delimiter="\t"),
                                         "scripted", deadline * 1000)
        require(timing["on_time"] + len(timing["late_hits"]) == result["matches"],
                "incorrect match accounting")
        result["timing"] = timing
    result["evidence"] = audit_planes(dest / "observed" / "report")
    if script is None:
        report_calibration(dest, dest / "control", exposures, costs, seed, deadline)
    if alignment:
        result["alignment"] = alignment
    if paired:
        result["cost_key"] = "transition"
    result.update(policy=policy, clock="scripted", deadline_ms=deadline,
                  sha256=dict(**original, actions=frozen, control=binaries[control],
                              observed=binaries[reader]))
    (dest / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def missing_costs(log, prices, keys, *, tracks=None, stopped=False):
    """Only a first missing action with its own measured duration can extend a table."""
    stops, gaps, modes = {}, {}, {}
    linked, visited = [], set()
    last = {}
    counts, elapsed = Counter(), Counter()
    transitions = uses_transitions(prices)
    for row in rows(log):
        if row[0] == "T":
            linked.append(row[1:])
        if row[0] == "C":
            _, key, action, cost, end_us, mode = row
            end = check_interval(action, last.get(key, ""), transitions)
            require(key not in stops and key not in modes and (key, end) not in visited,
                    "action after stop or repeated action")
            visited.add((key, end))
            last[key] = end
            counts[key] += 1
            elapsed[key] += int(cost)
            require(int(cost) >= 0 and elapsed[key] == int(end_us), "wrong discovery duration")
            if mode == "missing":
                stops[key] = action
            else:
                require(mode == "scripted" and prices.get((key, action)) == int(cost),
                        "unexpected discovery price")
        if row[0] == "G":
            _, key, action, wall = row
            require(stops.get(key) == action and key not in modes and
                    (key, action) not in prices and key not in gaps and int(wall) >= 0,
                    "invalid discovery cost")
            gaps[key] = (action, int(wall))
        if row[0] == "K":
            _, key, mode, count, total = row
            require(key not in modes, "duplicate clock result")
            require(counts[key] == int(count) > 0 and elapsed[key] == int(total),
                    "incomplete discovery timeline")
            modes[key] = mode
    if tracks is not None:
        # A missing price invalidates the remainder of that track. Never
        # reuse results beyond the gap or interpret a crash as a price.
        prefix = list(keys)[:len(modes)]
        require(prefix and list(modes) == prefix and
                (stopped or len(prefix) == len(keys)), "incomplete discovery prefix")
        expected = [[k, tracks[k], prefix[i-1] if i and tracks[prefix[i-1]] == tracks[k] else ""]
                    for i, k in enumerate(prefix) if tracks[k]]
        require(linked == expected and
                [k for k in prefix if tracks[k] and k in stops] == ([prefix[-1]] if stopped else []),
                "invalid tracked stop")
        keys = set(prefix)
    require(stops == {k: v[0] for k, v in gaps.items()} and stops.keys() <= keys
            and all(k in keys for k, _ in visited)
            and modes == {k: "incomplete" if k in stops else "scripted" for k in keys},
            "unbound calibration gap")
    return gaps


def extend_table(discovery, run, table, exposures, orders, fill_rounds):
    """Discover on the reference only. Restart at the first row after every edit."""
    prices = prices_for(table)
    require(exposures.keys() <= {k for k, _ in prices}, "frames missing from seed")
    tracks = {key: track for key, (track, _) in exposures.items()}
    added = []
    for order in orders:
        for i in range(fill_rounds):
            prefix = discovery / f"{order or 'control'}-{i}"
            options = dict(QRISTAL_ACTIONS=str(table))
            if order:
                options["QRISTAL_ALIGNMENT"] = order
            log = prefix.with_suffix(".log")
            stopped = False
            try:
                run(options, prefix.with_suffix(".tsv"), log)
            except subprocess.CalledProcessError as error:
                if error.returncode != 3:
                    raise
                stopped = True
            gaps = missing_costs(log, prices, exposures.keys(), tracks=tracks, stopped=stopped)
            if not gaps:
                break
            # Never score this pass or copy the sentinel price of a missing action.
            with table.open("ab+") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
                for key, (action, cost) in gaps.items():
                    added.append((order or "control", i, key, action, cost))
                    prices[key, action] = cost
                    f.write(f"C\t{key}\t{action}\t{cost}\t0\tmeasured\n".encode())
    require(prices_for(table) == prices, "changed price table")
    (discovery / "added.json").write_text(json.dumps(added))
    return len(added)


def sweep(reader, manifest, dest, *, alignments, groups, script=None, fill_rounds=0,
          deadline=42, policy="ADAPTIVE", transition_costs=False):
    """Calibrate first, freeze, then compare independent frames using one executable."""
    import observation_pairs as pairs
    from paired_recovery import read

    names = {"skip", "price", "coverage", "rank", "binary", "symbol", "mixed",
             "optical", "translation", "area"}
    require(alignments and len(alignments) == len(set(alignments)) and
            all(x in names or re.fullmatch(r"site-(?:0|[1-9][0-9]*)", x) for x in alignments),
            "invalid or duplicate intervention")
    require(deadline > 0 and fill_rounds >= 0, "invalid budget or calibration limit")
    reader, manifest, dest = reader.resolve(strict=True), manifest.absolute(), dest.absolute()
    original, exposures = inputs(manifest)
    require(not any(track for track, _ in exposures.values()), "alignment requires cold frames")
    assigned = read(groups)
    require(assigned.keys() == exposures.keys() and
            all(m.get("parent") and m.get("presentation") for m in assigned.values()),
            "unbound frame groups")
    exe, group_hash = fingerprint(reader), fingerprint(groups)
    dest.mkdir(mode=0o700)
    discovery = dest / "calibration"
    discovery.mkdir()
    seed = discovery / "seed.log"
    run = partial(invoke, reader, manifest, deadline, policy)
    if script:
        seed.write_bytes(script.read_bytes())
    else:
        measured = measure(dest, run, seed, transition_costs)
        require(inputs(manifest) == (original, exposures) and fingerprint(reader) == exe,
                "input changed during calibration")
    paired = uses_transitions(prices_for(seed))
    require(not transition_costs or paired, "transition costs required")
    table = dest / "actions.log"
    table.write_bytes(seed.read_bytes())
    orders = ["current", *alignments]
    additions = extend_table(discovery, run, table, exposures, orders, fill_rounds)
    frozen = fingerprint(table)
    arms, on_time = {}, {}
    for order in orders:
        result = replay(reader, manifest, dest / order, deadline=deadline, script=table,
                        policy=policy, alignment=order)
        require(result["sha256"] == dict(**original, control=exe, observed=exe, actions=frozen),
                "inconsistent replay identity")
        arms[order] = result["matches"]
        on_time[order] = result["timing"]["on_time"]
    reports, sites = {}, []
    for order in alignments:
        comparison = pairs.compare((dest / "current/observed", dest / order / "observed"),
                                   assigned, deadline*1000)
        for row in comparison["pairs"]:
            for role, name in (("base", "current"), ("variant", order)):
                first = row[role]["action"]
                expected = ("Site(" + name[5:] + ")" if name.startswith("site-")
                            else name.capitalize())
                require(first is None or first["order"] == expected, "wrong intervention")
        (dest / f"{order}.json").write_text(json.dumps(comparison))
        reports[order] = comparison["matches"]
        if order.startswith("site-"):
            sites.append(comparison)
    if sites:
        (dest / "sites.json").write_text(json.dumps(pairs.summarize_sites(sites)))
    if not script:
        report_calibration(dest, dest / "current" / "control", exposures, table, measured, deadline)
    require(fingerprint(table) == frozen and fingerprint(groups) == group_hash
            and inputs(manifest) == (original, exposures) and fingerprint(reader) == exe,
            "input changed during comparison")
    result = dict(policy=policy, deadline_ms=deadline, clock="scripted", actions_added=additions,
                  sha256=dict(**original, reader=exe, actions=frozen, groups=group_hash,
                              seed=fingerprint(seed)), matches=arms, on_time=on_time, comparisons=reports)
    if paired:
        result["cost_key"] = "transition"
    (dest / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--control", type=Path, help="separate uninstrumented reader")
    parser.add_argument("--script", type=Path, help="frozen action table, otherwise measure once")
    parser.add_argument("--transition-costs", action="store_true",
                        help="measure or require prices keyed by the previous and current action")
    parser.add_argument("--deadline", type=int, default=42, help="reader budget in ms")
    parser.add_argument("--policy", default="ADAPTIVE", choices=["ADAPTIVE", "ANALYTIC", "LEARNED"])
    parser.add_argument("--alignments", nargs="+", help="compare current with these alignment policies")
    parser.add_argument("--groups", type=Path, help="key/parent/presentation TSV for --alignments")
    parser.add_argument("--fill-rounds", type=int, default=0,
                        help="maximum unscored discovery passes per reference policy")
    args = vars(parser.parse_args())
    if args["alignments"]:
        if args.pop("control") or not args["groups"]:
            parser.error("--alignments requires --groups and the same reader in every arm")
        print(json.dumps(sweep(**args)))
    else:
        if args.pop("groups"):
            parser.error("--groups requires --alignments")
        args.pop("alignments")
        print(json.dumps(replay(**args)))
