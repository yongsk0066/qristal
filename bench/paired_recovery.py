"""Pair gray8_receipts or Android RecoveryReplayTest calls, in acquisition order.

Supply groups as TSV with columns key,parent,presentation. The parent is the
independent resampling unit. A presentation is one uninterrupted sequence of
calls on a symbol. A new presentation does not imply a new independent parent.
The two arms of each pair must see exactly the same predecessor calls, including
context and negatives. Context retains timing evidence separately and only
target and negative rows count toward the deadline. Repetitions may reverse presentation order but must be
ordered alike within each presentation. Use a different
invocation for cold and continuing readers and for different clocks/policies.
This scores outcomes, never labels an unstarted action as a failed experiment.
"""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from validate_receipts import audit, require


def read(path):
    with Path(path).open() as file:
        reader = csv.DictReader(file, delimiter="\t")
        names = reader.fieldnames
        require(names and "key" in names and len(names) == len(set(names)), "invalid header")
        rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows), "malformed row")
    result = {r["key"]: r for r in rows}
    require(result and len(rows) == len(result) and all(result), "missing or repeated key")
    return result


def read_run(path, clock):
    """Select one time axis for the whole comparison, including resampling."""
    path = Path(path)
    data = read(path)
    if clock == "wall":
        # A replay TSV still contains process latency. Never interpret that
        # field as the time charged to the actions in the adjacent trace.
        log = path.with_suffix(".log")
        if log.exists():
            with log.open() as stream:
                require(not any(s.startswith(("K\t", "C\t", "G\t", "B\t", "T\t")) for s in stream),
                        "action clock detected, specify --clock measure or --clock scripted")
        return data
    require(clock in ("measure", "scripted"), "invalid clock")
    stats = audit(path)
    require(stats[clock] == stats["calls"] == len(data) and not stats["engine_boundary_unknown"],
            "requested clock does not match a complete run")
    if clock == "scripted":
        return {k: dict(row, elapsed_us=row["engine_us"]) for k, row in data.items()}
    return data


def percentile(xs, q):
    return xs[max(0, math.ceil(len(xs)*q)-1)]


def profile(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return dict(mean=mean(xs), median=median(xs), p95=percentile(xs, .95),
                p99=percentile(xs, .99), maximum=xs[-1])


def summarize(data, groups, deadline):
    require(data.keys() == groups.keys(), "unpaired calls")
    series = defaultdict(list)
    times, late, wrong, false, on_time = [], [], [], [], set()
    context_times, context_late = [], []
    population = {}
    previous = None
    for key, r in data.items():
        m = groups[key]
        require(m["parent"] and m["presentation"], "missing provenance")
        us, count, bad = (int(r[k]) for k in ("elapsed_us", "hit", "wrong"))
        kind = r["population"]
        require(us >= 0 and 0 <= bad <= count <= 1, "not a single-symbol call")
        require(kind in ("context", "target", "negative"), "unknown population")
        population[key] = kind
        if kind == "context":
            previous = None
            context_times.append(us)
            if us > deadline:
                context_late.append(key)
            continue
        times.append(us)
        if us > deadline:
            late.append(key)
        if kind == "negative":
            previous = None
            if count:
                false.append(key)
            continue
        if bad:
            wrong.append(key)
        if count and not bad and us <= deadline:
            on_time.add(key)
        identity = (m["parent"], m["presentation"])
        require(identity not in series or previous == identity, "interleaved presentations")
        previous = identity
        series[identity].append(key)
    first, strict, order = {}, {}, {}
    for k, seq in series.items():
        n = next((i for i, key in enumerate(seq, 1) if key in on_time), None)
        first[k] = n
        strict[k] = n is not None and all(int(data[key]["elapsed_us"]) <= deadline for key in seq[:n])
        order[k] = tuple(seq)
    api = dict(calls=len(data), positives=sum(k == "target" for k in population.values()),
               negatives=sum(k == "negative" for k in population.values()),
               scored_calls=len(times), context=len(context_times), context_late=context_late,
               context_elapsed_us=profile(context_times), exact_on_time=len(on_time),
               late=late, wrong=wrong,
               false_positives=false, elapsed_us=profile(times), presentations=len(series),
               acquired=sum(n is not None for n in first.values()), strict_prefix=sum(strict.values()),
               acquired_by_call={str(i): sum(n is not None and n <= i for n in first.values())
                                 for i in (1, 2, 3, 4, 8)})
    return api, population, order, on_time, first, strict


def paired(runs, groups, deadline, draws=2000, seed=0):
    require(deadline > 0 and draws > 0 and runs, "need pairs, a deadline and draws")
    totals = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    result, reference = [], None
    for base, trial in runs:
        require(list(base) == list(trial), "different predecessor order within pair")
        a, pop, order, ak, af, ap = summarize(base, groups, deadline)
        b, bp, path, bk, bf, bs = summarize(trial, groups, deadline)
        if reference is None:
            reference = pop, order
        require(reference == (bp, path) == (pop, order), "population or call order changed")
        for entry, keys in order.items():
            acc = totals[entry[0]]
            acc[0] += 1
            acc[1] += int(bf[entry] is not None) - int(af[entry] is not None)
            acc[2] += int(bs[entry]) - int(ap[entry])
            acc[3] += len(keys)
            acc[4] += sum(int(k in bk)-int(k in ak) for k in keys)
            acc[5] += sum(int(trial[k]["elapsed_us"])-int(base[k]["elapsed_us"]) for k in keys)
        result.append(dict(control=a, trial=b, gained=sorted(bk-ak), lost=sorted(ak-bk),
                           gained_presentations=sorted(k for k in order if not af[k] and bf[k]),
                           lost_presentations=sorted(k for k in order if af[k] and not bf[k]),
                           gained_strict=sorted(k for k in order if not ap[k] and bs[k]),
                           lost_strict=sorted(k for k in order if ap[k] and not bs[k])))
    require(totals, "no positive presentations")
    # A parent and all its repeated calls travel together. The point estimate
    # remains weighted by observations or presentations. The interval only
    # describes the supplied grouping and runs, not other hardware or sessions.
    data = list(totals.values())
    rng = random.Random(seed)
    def metrics(values):
        n, acq, strict, calls, hits, elapsed = map(sum, zip(*values))
        return [acq/n, strict/n, hits/calls, elapsed/calls]
    delta = metrics(data)
    names = ["acquired", "strict_prefix", "hit", "mean_positive_us"]
    bounds = None
    if len(data) > 1:
        samples = [metrics(rng.choices(data, k=len(data))) for _ in range(draws)]
        bounds = {key: [percentile(sorted(xs), q) for q in (.025, .975)]
                  for key, xs in zip(names, zip(*samples))}
    return dict(deadline_us=deadline, parents=len(data), runs=result,
                delta=dict(zip(names, delta)), parent_bootstrap_95=bounds,
                seed=seed, draws=draws)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("groups", type=Path)
    arg.add_argument("--pair", nargs=2, action="append", required=True, metavar=("BASE", "TRIAL"))
    arg.add_argument("--deadline-ms", type=int, required=True)
    arg.add_argument("--draws", type=int, default=2000)
    arg.add_argument("--clock", choices=("wall", "measure", "scripted"), default="wall",
                     help="use engine_us for scripted deadlines and elapsed_us otherwise")
    args = arg.parse_args()
    result = paired([(read_run(a, args.clock), read_run(b, args.clock)) for a, b in args.pair],
                    read(args.groups), args.deadline_ms * 1000, args.draws)
    result.update(clock=args.clock, time_field="engine_us" if args.clock == "scripted" else "elapsed_us")
    print(json.dumps(result, indent=2))
