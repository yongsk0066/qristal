"""Should an unsuccessful first lattice view change the next two views?

Replay complete paired measurements on a fixed cohort. Train a single split on
five template groups and score it on the sixth. Do not expose future costs,
geometry, scores, or labels to the decision. This is an experiment, not a
runtime model. All thresholds below are fixed before comparing the folds.
"""
from collections import Counter
from pathlib import Path

import numpy as np

from fit_schedule import (BUDGETS, ORDERS, VIEWS, first_hit, load, probe,
                          reference, region, weights)


# Small, finite class. Avoid a general feature learner on 960 source scenes.
CUTS = {
    "time_left_ms": (4, 6, 9, 12, 16, 20, 24),
    "conflict": (.05, .125, .2, .3, .45),
    "best_support": (0, .5, .65, .7, .75, .85, .92),
    "edges": (1, 1000, 2500, 5000, 8000)
}


def observed(row, first, budget):
    evidence = []
    used, ok = probe(row, first, evidence=evidence)
    if ok or used >= budget:
        return None
    view = row["observations"][first]
    size = view.get("edges", 0)
    return dict(time_left_ms=(budget-used)/1000, edges=size,
                conflict=view.get("conflicts", 0)/max(1, size),
                best_support=max((s for _, s in evidence), default=-1))


def decide(train, utility, features, weight, reference_index):
    # Require at least ten parent-equivalents at either leaf. A switch must
    # beat the reference on the training fold by two weighted hits, and a
    # split must independently clear the same margin over a constant choice.
    def best(mask):
        if weight[mask].sum() < 10:
            return None
        values = weight[mask] @ utility[mask]
        action = int(values.argmax())
        return action, values[action]

    answer = np.full(len(train), reference_index, dtype=int)
    label = "reference"
    opt = best(train)
    if opt is None:
        return answer, label
    base = weight[train] @ utility[train, reference_index]
    if opt[1] > base + 2:
        answer[:] = opt[0]
        label = "constant"
    maximum = opt[1] + 2
    for k, bins in CUTS.items():
        if k not in features:
            continue
        for cut in bins:
            left = features[k] < cut
            lo, hi = best(train & left), best(train & ~left)
            if lo is not None and hi is not None and lo[1] + hi[1] > maximum:
                maximum = lo[1] + hi[1]
                answer = np.where(left, lo[0], hi[0])
                label = f"{k}<{cut}"
    return answer, label


def analyze(rows, budget):
    w = weights(rows)
    for g in range(4):
        base = reference(g, budget)
        plans = [p for p in ORDERS if p[0] == base[0]]
        ref = plans.index(base)
        # Condition only on a failed reference first step and remaining time.
        states = [(i, observed(r, base[0], budget)) for i, r in enumerate(rows)
                  if region(r) == g]
        indices = [i for i, f in states if f is not None]
        if not indices:
            continue
        features = {k: np.array([f[k] for _, f in states if f is not None]) for k in CUTS}
        family = np.array([rows[i]["family"] for i in indices])
        weight = w[indices]
        outcome = np.zeros((len(indices), len(plans)), dtype=bool)
        fraction = np.zeros_like(outcome, dtype=float)
        for j, i in enumerate(indices):
            row = rows[i]
            trials = {a: probe(row, a) for a in VIEWS}
            for col, plan in enumerate(plans):
                elapsed, ok = first_hit(row["observations"], trials, plan)
                outcome[j, col] = ok and elapsed <= budget
                fraction[j, col] = min(1., elapsed/budget)
        utility = outcome - .12*fraction
        picked = np.full(len(family), -1)
        splits = Counter()
        for f in sorted(set(family)):
            action, reason = decide(family != f, utility, features, weight, ref)
            picked[family == f] = action[family == f]
            splits[reason] += 1
        assert np.all(picked >= 0)
        idx = np.arange(len(outcome))
        control, predict = outcome[:, ref], outcome[idx, picked]
        delta = utility[idx, picked] - utility[:, ref]
        print(budget, base, "eligible", len(indices), "ref / cv / oracle",
              int(control.sum()), int(predict.sum()), int(outcome.any(axis=1).sum()),
              "gained / lost", int((predict & ~control).sum()), int((control & ~predict).sum()),
              "parent-weighted delta", round(np.average(delta, weights=weight), 5),
              dict(splits), dict(Counter(plans[j] for j in picked)))


if __name__ == "__main__":
    cohort = load(Path(__file__).with_name("observation_trials.json.gz"))
    for b in BUDGETS:
        analyze(cohort, b)
