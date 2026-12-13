"""Matched conditional action estimates on the *running* R4 implementation.

The host first-probe policy is fixed for all arms and was fitted on these
families. Family exclusion refits the post-probe choice only. Scores here
are conditional development diagnostics, never independent engine results.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from action_trials import require
from fit_decisions import Tree, emit
from fit_jumps import reliability
from route_trials import ARMS, read


def design(archive):
    ids, features, y, prior, due, slack, natural, sizes = ([] for _ in range(8))
    for e in archive["events"]:
        for t, selected, actions in e["states"]:
            u = e["ms"]*1000 - sum(e["resources"][:2]) + t
            require(u >= t > 0, "Impossible remaining time")
            y.append([[int(code == 1 and cost <= u), int(code < 0), min(1., cost/u),
                       int(status == "Complete" and cost <= u), 0.]
                      for code, cost, status, _ in actions])
            x = e["x"].copy()
            x[29] = min(39000, t)
            features.append(x)
            ids.append(e["i"])
            prior.append(selected)
            due.append(e["ms"])
            slack.append(t)
            natural.append(e["resources"][1] == t)
            sizes.append(len(e["states"]))
    root = archive["inputs"]
    parent = np.asarray([root[i]["parent"] for i in ids])
    family = np.asarray([root[i]["family"] for i in ids])
    require(len(set(zip(parent, family))) == len(set(parent)), "Parent crosses family boundary")
    # One unit per parent, equal mass on eligible prefixes within a parent,
    # then equal mass for each imposed waiting time within the prefix.
    counts = Counter(parent[np.asarray(natural)])
    w = np.asarray([1. / (m * counts[p]) for p, m in zip(parent, sizes)])
    return (np.asarray(features, np.float32), np.asarray(y), w, parent, family,
            np.asarray(prior), np.asarray(due), np.asarray(natural), np.asarray(slack))


def score(y, w, prior, selected, parent):
    require(len(y) > 0, "No paired prefix")
    n = np.arange(len(y))
    actual = y[n, selected]
    ref = y[n, prior]
    gain = actual[:, 0] - ref[:, 0]
    parents, idx = np.unique(parent, return_inverse=True)
    diff = np.bincount(idx, weights=w * gain) / np.bincount(idx, weights=w)
    # Parent-level intervals describe paired variation on this diagnostic
    # subset, conditional on the fitted choices. No i.i.d. frame claim.
    rng = np.random.default_rng(1356)
    boot = rng.choice(diff, size=(2000, len(parents))).mean(axis=1)
    return dict(states=len(y), parents=len(parents), hits=int(actual[:, 0].sum()),
                wrong=int(actual[:, 1].sum()), gained=int((gain > 0).sum()),
                lost=int((gain < 0).sum()), parent_delta=float(diff.mean()),
                interval=np.quantile(boot, [.025, .975]).tolist(),
                weighted_cost=float(np.average(actual[:, 2], weights=w)),
                choices=np.bincount(selected, minlength=len(ARMS)).tolist())


def oracle(y):
    # Correct and on time, then avoid any wrong answer and minimize
    # truncated suffix time. This is an upper bound on the three observed
    # continuations, with no access to unmeasured routes.
    return np.argmax(y[..., 0]*4 - y[..., 1]*2 - y[..., 2], axis=1)


def summarize(design, picked):
    x, y, w, parent, family, prior, ms, natural, slack = design
    scopes = {"all": ms > 0}
    for t in (16, 42):
        scopes[f"natural_{t}"] = (ms == t) & natural
    for t in np.unique(slack[~natural]):
        scopes[f"control_{t}"] = (~natural) & (slack == t)
    return {k: score(y[m], w[m], prior[m], picked[m], parent[m])
            for k, m in scopes.items() if m.any()}


def train(design, timing, settings):
    x, y, w, parent, family, *_ = design
    x = x.copy()
    # An evidence-only ranking explicitly excludes measured times. The
    # timed alternative and all its features are refitted separately.
    if not timing:
        x[:, [26, 27, 28, 29, 33]] = 0.
    pick = np.zeros(len(x), dtype=int)
    prob = np.zeros(len(x))
    complete = np.zeros(len(x))
    folds = {}
    for f in np.unique(family):
        fit = family != f
        test = ~fit
        require(set(parent[fit]).isdisjoint(parent[test]), "Leaking parent")
        model = Tree(**settings).fit(x[fit], y[fit], w[fit], parent[fit])
        folds[str(f)] = dict(nodes=len(model.nodes), test=int(test.sum()),
                             parents=len(np.unique(parent[test])))
        for i in np.flatnonzero(test):
            leaf = model.predict(x[i])
            pick[i], prob[i], complete[i] = leaf.best, leaf.probability, leaf.finish
    chosen = y[np.arange(len(y)), pick]
    metrics = dict(correct=reliability(chosen[:, 0], prob, w),
                   terminal=reliability(chosen[:, 3], complete, w))
    return (Tree(**settings).fit(x, y, w, parent), pick,
            dict(calibration=metrics, conditional_folds=folds))


def run(archive, pin, output):
    output.mkdir(parents=True, exist_ok=False)
    data = design(archive)
    x, y, w, parent, family, prior, *_ = data
    baseline = {arm: np.full(len(x), i) for i, arm in enumerate(ARMS)}
    baseline.update(logged=prior, oracle=oracle(y))
    settings = dict(depth=4, min_support=14., prior=.21)
    results = dict(sha256=pin, settings=settings, inputs=len(archive["inputs"]),
                   eligible_prefixes=int(data[7].sum()), parents=len(set(parent)),
                   full_calls=len(archive["events"]), scores={}, models={})
    # Every outcome below comes from a forced arm, including the policy's
    # own pick. This avoids giving the warm control an unequal opportunity.
    for key, timing in (("evidence", False), ("timed", True)):
        model, picked, meta = train(data, timing, settings)
        results["models"][key] = meta
        baseline[key] = picked
        src = emit([model], pin, ("TRANSPORT",)).replace("fit_decisions.py", "fit_routes.py")
        (output / f"{key}.rs").write_text(src)
    for name, picked in baseline.items():
        r = summarize(data, picked)
        results["scores"][name] = r
        print(name, *((k, v["hits"], v["states"], v["gained"], v["lost"])
                       for k, v in r.items() if k in ("all", "natural_16", "natural_42")))
    (output / "conditional.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("pin")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(read(args.archive, args.pin), args.pin, args.output)
