"""Paired first-graph decisions including the opportunity cost of delaying a view.

Only the reference first graph is observed. No ground-truth score, optical
probe, verification cost or later view is available to the selector.
"""
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_continuation import decide
from fit_schedule import (BUDGETS, first_hit, load, probe, reference, region,
                          weights)


ACTIONS = (None, "", "T", "J", "L", "TL", "TJ", "LJ", "JL", "TLJ", "TJL")


def admitted(row, budget):
    g = region(row)
    if g < 0:
        return None
    plan = reference(g, budget)
    view = plan[0]
    obs = row["observations"][view]
    remaining = budget - obs["us"] - (row["refine_us"] if view == "R" else 0)
    if remaining <= 0 or not obs.get("conflicts"):
        return None
    return plan, dict(time_left_ms=remaining / 1000, edges=obs["edges"],
                      conflict=obs["conflicts"] / obs["edges"])


def compare(row, plan, action):
    trials = {view: probe(row, view, fixed_order=action if j == 0 else None)
              for j, view in enumerate(plan)}
    return first_hit(row["observations"], trials, plan)


def evaluate(rows, budget):
    idx = []
    signals = []
    outcomes = []
    for i, row in enumerate(rows):
        gate = admitted(row, budget)
        if gate is None:
            continue
        idx.append(i)
        plan, features = gate
        signals.append(features)
        outcomes.append([compare(row, plan, a) for a in ACTIONS])
    families = np.array([rows[i]["family"] for i in idx])
    w = weights(rows)[idx]
    time, hit = np.array(outcomes).transpose(2, 0, 1)
    success = (time <= budget) & (hit == 1)
    utility = success - .12 * np.minimum(1., time / budget)
    chosen = np.full(len(idx), -1)
    x = {k: np.array([s[k] for s in signals]) for k in signals[0]}
    rules = Counter()
    for family in sorted(set(families)):
        test = families == family
        decisions, reason = decide(~test, utility, x, w, 0)
        chosen[test] = decisions[test]
        rules[reason] += 1
    assert np.all(chosen >= 0)
    p = np.arange(len(idx))
    before, after = success[:, 0], success[p, chosen]
    names = ["ref" if a is None else a or "skip" for a in ACTIONS]
    print(budget, len(idx), "conflicted first graphs", dict(zip(
        names, map(int, success.sum(axis=0)))))
    print("held out", int(after.sum()), "added / lost",
          int((after & ~before).sum()), int((before & ~after).sum()),
          "choices", dict(Counter(names[a] for a in chosen)), dict(rules),
          "parent-weighted change in utility",
          round(np.average(utility[p, chosen] - utility[:, 0], weights=w), 6),
          "hindsight", int(success.any(axis=1).sum()))
    for low, high in ((0, .125), (.125, 1)):
        mask = (x["conflict"] > low) & (x["conflict"] <= high)
        print("conflict", low, high, int(mask.sum()), {
            name: int(success[mask, names.index(name)].sum())
            for name in ("ref", "skip", "T", "J", "L", "TL", "LJ")})


if __name__ == "__main__":
    cohort = load(Path(__file__).with_name("observation_trials.json.gz"))
    for b in BUDGETS:
        evaluate(cohort, b)
