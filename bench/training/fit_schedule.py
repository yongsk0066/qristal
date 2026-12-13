"""Small, cost-sensitive policy search on paired observation trials.

Every row belongs to a physical/synthetic source scene. Scores are a proxy
for scheduling decisions. Shared verification state, size aliases, motion,
partial operations and native scheduling need an end-to-end measurement.
See docs/OBSERVATION_POLICY.md for the collection and deployment boundaries.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path

import numpy as np

VIEWS = "NRCMD"  # native, refitted, targets of 11, 13, 15 px/module
ORDERS = ["".join(v) for v in permutations(VIEWS, 3)]
BUDGETS = (12_000, 22_000, 34_000)
TRAIN = "f93d97726cd0e96d9e66669173e1208d634ff441f7845ff24b28e4e08004d435"


def prior(view):
    return {"M": "Z", "D": "K"}.get(view, "W")


def validate(records):
    pixels, scenes, parents, labels = set(), set(), {}, {}
    for row in records:
        identity = row["campaign"], row["key"]
        parent, label, family = row["parent"], row["label"], row["family"]
        if identity in scenes or row["pixels"] in pixels:
            raise ValueError("Repeated pixels or scene within campaign")
        scenes.add(identity)
        pixels.add(row["pixels"])
        if parents.setdefault(parent, (label, family)) != (label, family):
            raise ValueError("Siblings must share their family and payload")
        if labels.setdefault(label, parent) != parent:
            raise ValueError("Duplicate payload across families of images")
        if "span" not in row:
            if "observations" in row:
                raise ValueError("Actions without an entry pose")
            continue
        span = np.asarray(row["span"])
        if span.shape != (3,) or not np.isfinite(span).all() or min(span) <= 0:
            raise ValueError("Bad finder widths")
        if (set(row["observations"]) != set(VIEWS) or not isinstance(row["refine_us"], int)
                or row["refine_us"] < 0):
            raise ValueError("Incomplete view matrix")
        for view, obs in row["observations"].items():
            phase = obs["phase"]
            if not isinstance(obs["us"], int) or obs["us"] <= 0:
                raise ValueError("Unmeasured view cost")
            if not ({"N": -2, "R": -1}.get(view) == phase
                                     if view in "NR" else phase in range(8, 17)):
                raise ValueError("Unmeasured view or invalid phase")
            if not 0 <= obs.get("conflicts", 0) <= obs.get("edges", 0):
                raise ValueError("Bad conflict count")
            values = obs["addresses"]
            expected = {"T", "J", prior(view)} if "edges" in obs else set()
            if obs.get("conflicts"):
                expected.update(["j", prior(view).lower()])
            if set(values) != expected:
                raise ValueError("Incomplete candidate outcomes")
            for tag, value in values.items():
                if len(value) != 8 or not all(map(math.isfinite, value)):
                    raise ValueError("Missing cost, response or score")
                solve, fast, full, ok, hit, score, sites, votes = value
                if (min(solve, fast, full, sites, votes) < 0 or ok not in (0, 1)
                        or (sites > 0 and min(fast, full) == 0)
                        or (not sites and (hit or score or votes))
                        or hit not in (0, 1) or ok > hit or abs(score) > 1.0001
                        or solve != values[tag.upper()][0]):
                    raise ValueError("Invalid trial pair")


def load(path):
    raw = gzip.decompress(path.read_bytes())
    if sha256(raw).hexdigest() != TRAIN:
        raise ValueError("Unknown collection. Keep evaluation splits out of the policy fit.")
    records = json.loads(raw)
    validate(records)
    return records


def region(row):
    """Information available before measuring an address graph."""
    if "span" not in row:
        return -1
    small, medium, large = sorted(row["span"])
    if small >= 43:
        return 3 if small < 0.70 * large and sum(row["span"]) < 3 * 77 else 2
    return int(small < 0.72 * medium and medium >= 0.88 * large)


def probe(row, view, *, conflict=0.125, rescue=0.70, sparse=0.70, second=0.75,
          analytic=False, reverse=False, evidence=None, fixed_order=None):
    """Observed first hit and cost of a view under a particular address policy."""
    obs = row["observations"][view]
    cost = obs["us"] + (row["refine_us"] if view == "R" else 0)
    a = obs["addresses"]
    if not a:
        return cost, False
    high = obs["conflicts"] > conflict * obs["edges"]
    learned = prior(view)
    first = "J" if analytic or reverse else learned
    order = [] if high else ["T"]
    if obs["conflicts"]:
        order.append(first)
        if high and not analytic and a[first][5] >= second:
            order.append(learned if reverse else "J")
    if fixed_order is not None:
        # At initial graph admission use only pre-observation information.
        # L maps to this view's fitted prior. The empty order abandons
        # this graph but still pays its observation cost.
        if not set(fixed_order) <= set("TJL") or len(set(fixed_order)) != len(fixed_order):
            raise ValueError("Unexpected or repeated address action")
        order = [learned if t == "L" else t for t in fixed_order]
    for tag in order:
        cost += a[tag][0]
        for t in (tag, tag.lower()):
            if t != tag and (t not in a or a[tag][5] < sparse):
                continue
            _, fast, full, ok, hit, score, _, _ = a[t]
            if evidence is not None and a[t][6] > 0:
                evidence.append((t, score))
            expand = score >= rescue
            cost += full if expand else fast
            success = hit if expand else ok
            if success:
                return cost, True
    return cost, False


def first_hit(observations, trials, plan):
    time = 0
    phases = set()
    for view in plan:
        phase = observations[view]["phase"]
        if phase in phases:
            continue
        phases.add(phase)
        elapsed, success = trials[view]
        time += elapsed
        if success:
            return time, True
    return time, False


def replay(records, **kwargs):
    """Use within-image outcomes. No marginal independence assumption."""
    time = np.zeros((len(records), len(ORDERS)))
    found = np.zeros_like(time, dtype=bool)
    for i, row in enumerate(records):
        if "span" not in row:
            continue
        trials = {v: probe(row, v, **kwargs) for v in VIEWS}
        for j, plan in enumerate(ORDERS):
            time[i, j], found[i, j] = first_hit(row["observations"], trials, plan)
    return time, found


def value(time, found, budget):
    # Average across three effective time budgets to reduce sensitivity
    # to a single clock sample. No claim about the actual device distribution.
    total = np.zeros_like(time)
    for rate in (0.8, 1.0, 1.2):
        fraction = time / (budget * rate)
        total += (found & (fraction <= 1)) - 0.12 * np.minimum(fraction, 1)
    return total / 3


def weights(records):
    count = Counter(r["parent"] for r in records)
    return np.array([1 / count[r["parent"]] for r in records])


def reference(group, budget):
    """Deployed view order, given a pose. The analytic and fitted priors share it."""
    if not 0 <= group <= 3:
        raise ValueError("A view order requires a pose")
    if budget < 17_000:
        return ["CMD", "MCD", "RCM", "RCM"][group]
    return ["CRM", "MDC", "RCD", "CRN" if budget < 28_000 else "CRD"][group]


def fit(records, time, found):
    groups = np.asarray([region(r) for r in records])
    family = np.asarray([r["family"] for r in records])
    mass = weights(records)
    for budget in BUDGETS:
        scores = value(time, found, budget)
        for group in range(4):
            members = groups == group

            def choose(train):
                return np.argmax(np.average(scores[train], weights=mass[train], axis=0))

            plan = choose(members)
            selected = np.full(len(records), -1)
            orders = []
            for k in sorted(set(family)):
                on_test = members & (family == k)
                j = choose(members & ~on_test)
                selected[on_test] = j
                orders.append(ORDERS[j])
            control = ORDERS.index(reference(group, budget))
            rows = np.flatnonzero(members)
            cv = selected[rows]
            delta = scores[rows, cv] - scores[rows, control]

            def hits(j):
                return int(np.sum(found[rows, j] & (time[rows, j] <= budget)))

            print(budget, group, len(rows), ORDERS[plan], Counter(orders),
                  "cross-fit", hits(cv), "reference", hits(control),
                  "utility change", round(np.average(delta, weights=mass[rows]), 4))


def measure(records, **options):
    """Success increments count new images, conditional on earlier failures.

    Times include missed graphs. Absent entry poses are misses for every plan.
    The fastest successful single view is an informed bound for this address
    policy only. The native engine has additional verified fallback routes.
    """
    total = np.zeros((len(records), len(BUDGETS), 4), dtype=bool)
    for i, row in enumerate(records):
        group = region(row)
        if group < 0:
            continue
        trials = {v: probe(row, v, **options) for v in VIEWS}
        for b, deadline in enumerate(BUDGETS):
            plan = reference(group, deadline)
            for end in range(1, 4):
                elapsed, hit = first_hit(row["observations"], trials, plan[:end])
                total[i, b, end - 1] = hit and elapsed <= deadline
            total[i, b, 3] = any(ok and t <= deadline for t, ok in trials.values())
    if (np.diff(total.astype(int), axis=2) < 0).any():
        raise AssertionError("A new attempt cannot lose an earlier first hit")
    for b, budget in enumerate(BUDGETS):
        prefix = total[:, b].sum(axis=0)
        print(budget, "first, additional second, additional third, missed possible",
              prefix[0], *np.diff(prefix), "total", prefix[2], "of", len(records),
              "parent weighted", round(np.average(total[:, b, 2], weights=weights(records)), 5))
    return total


def overlap(records, *, analytic=False):
    """Contrast paired complementarity with an invalid independence shortcut."""
    rows = [row for row in records if "span" in row]
    matrix = np.array([[probe(r, v, analytic=analytic) for v in VIEWS] for r in rows])
    mass = weights(records)[np.array(["span" in row for row in records])]
    for b in BUDGETS:
        available = (matrix[:, :, 0] <= b) & (matrix[:, :, 1] == 1)
        marginal = np.average(available, axis=0, weights=mass)
        independent = 1 - np.prod(1-marginal)
        actual = np.average(available.any(axis=1), weights=mass)
        print(b, "single-view recalls among poses", VIEWS, marginal.round(3),
              "independent union", round(independent, 3), "paired union", round(actual, 3))


def conditional_gain(records):
    """Additional hits on the same images at each deployed prefix.

    Each view has an observed cost conditional on its own internal read policy.
    A failed prefix is one for which there was no hit and time is still left.
    Reusing a detector phase cannot add a duplicate chance of decoding.
    """
    trials = [(r, {v: probe(r, v) for v in VIEWS}) for r in records if "span" in r]
    for budget in BUDGETS:
        for group in range(4):
            cohort = [(r, t) for r, t in trials if region(r) == group]
            plan = reference(group, budget)
            prefix = ""
            for view in plan:
                gains = Counter()
                remaining = 0
                for row, t in cohort:
                    obs = row["observations"]
                    elapsed, hit = first_hit(obs, t, prefix)
                    if hit or elapsed >= budget:
                        continue
                    remaining += 1
                    already_seen = {obs[v]["phase"] for v in prefix}
                    for v, (cost, ok) in t.items():
                        if (obs[v]["phase"] not in already_seen and ok
                                and elapsed + cost <= budget):
                            gains[v] += 1
                print(budget, group, prefix or "-", "failed with time", remaining,
                      "new hits", dict(gains), "deployed", view, gains[view])
                prefix += view


def read_costs(records):
    """Tabulate reachable read pairs only. Subsets are correlated with dense reads."""
    trials = np.array([x for r in records for obs in r.get("observations", {}).values()
                       for x in obs["addresses"].values() if x[6] > 0])
    print("Matched bounded and full trials", len(trials))
    for lower, upper in zip([-2, .5, .65, .7, .75, .85, .92, .98],
                            [.5, .65, .7, .75, .85, .92, .98, 2]):
        selected = trials[(trials[:, 3] == 0) & (trials[:, 5] >= lower)
                          & (trials[:, 5] < upper)]
        if len(selected):
            print(lower, upper, "extra hits", int(sum(selected[:, 4])), "of", len(selected),
                  "mean extra us", round(np.mean(selected[:, 2] - selected[:, 1])))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("archive", type=Path, nargs="?",
                        default=Path(__file__).with_name("observation_trials.json.gz"))
    samples = load(parser.parse_args().archive)
    print("Rows, distinct parents and missing poses", len(samples),
          len({d["parent"] for d in samples}), sum("span" not in d for d in samples))
    read_costs(samples)
    overlap(samples)
    conditional_gain(samples)
    fit(samples, *replay(samples))
    for options in ({"analytic": True}, {"reverse": True}, {"second": 2}, {"sparse": 2},
                    {"rescue": -2}, {"rescue": 2}, {"conflict": 1}, {}):
        print("Address options", options or "deployed thresholds")
        measure(samples, **options)
