"""Conditional value of another metric after a failed phase read.

The paired experiment measures angular (B), angular-conditioned phase
(Q) and direct phase (D) on the same detector output. Only D's completed
observations are visible at the choice. A new metric shares the detector,
then pays for its own complete tree, integer solve and reads. The suffix
is charged on the SAME exposure after deducting the chosen prefix.

This is a decision to spend time. It never modifies an RS predicate.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from decision_replay import (ARMS, BUDGETS, Result, VIEWS, VIEW_US, canonical, intervention,
                             reference_order, scan, tables)
from fit_decisions import WINDOWS, emit, fit, rollout, strategy
from fit_jumps import reliability
import revisit
import transport_trials


def admission(remaining, z):
    # Lower admission guard, not a bound on CPU cost.
    return remaining >= 2400 + 3 * int(z[3])


def preserves_next_view(remaining, z, r):
    """Residual admission after the first failed probe, on a next-view leaf.

    Guard is a cost estimate in the live decoder's units. The subsequent
    measured cost is charged in full, even if the estimate is too small.
    """
    if not r.reads or not r.support >= .70:
        return False
    fit = max(0, int(z[9]) - int(z[11]))
    read = (r.us + r.reads - 1) // r.reads
    return remaining >= max(VIEW_US) + max(2400 + 3 * int(z[3]), fit + read)


def features(x, z, remaining, r):
    # Exactly 34 values. Nothing from an alternative metric or verifier.
    return [*x, *z, min(remaining, 39000), r.support, r.origin, r.evidence, r.us]


def extra(observed, other):
    """A missing graph costs the attempted acquisition only."""
    assert observed["phase"] == 4 and other["phase"] >= 3
    # The raw angular solver has no reusable phase support. The
    # conditioned solver reports the observed marginal cost instead.
    elapsed = other.get("after_phase_us", other["us"] - observed["sites_us"])
    assert elapsed >= 0
    if other["phase"] < 4:
        return Result(elapsed, 0)
    r = intervention(other, canonical(other, "A"))
    r.us += elapsed
    return r


def alternatives(rows):
    choices = {}
    for i, r in enumerate(rows):
        if r["pose"] is None:
            continue
        for v in VIEWS:
            primary = r["phase"][v]
            if primary["phase"] == 4:
                choices[i, v] = tuple(extra(primary, r[k][v]) for k in ("views", "reciprocal"))
    return choices


def states(rows, entries, other):
    ids, design, targets = [], [], []
    for i, x, views in entries:
        for v in VIEWS:
            g = views[v]
            if "z" not in g:
                continue
            z = g["z"]
            readings = []
            # The six first-solver regimes exist on the very same acquired graph.
            # If they lead to identical observations, count that prefix once.
            for arm in ARMS[:6]:
                first = revisit.primary(arm, z)
                r = g["trials"][ARMS.index(first)]
                if not r.outcome and r not in readings:
                    readings.append(r)
                for peer in revisit.peers(first[-1]):
                    delta = g["extras"].get(first + peer)
                    if delta is not None and not delta.outcome:
                        r2 = Result(r.us + delta.us, 0, delta.support, delta.origin, delta.evidence, peer)
                        if r2 not in readings:
                            readings.append(r2)
            for r in readings:
                for initial in WINDOWS:
                    t = initial - g["us"] - r.us
                    if not admission(t, z):
                        continue

                    def future(time):
                        order = reference_order(x, time) + VIEWS
                        return rollout(views, order, time, 2, {g["key"]})

                    # The last action is the status quo, another view.
                    targets.append([revisit.value(t, a, future) for a in other[i, v]] + [future(t)])
                    ids.append(i)
                    design.append(features(x, z, t, r))
    parents = Counter(row["parent"] for row in rows)
    exposures = Counter(ids)
    weights = [1. / (parents[rows[i]["parent"]] * exposures[i]) for i in ids]
    return (np.asarray(design, dtype=np.float32), np.asarray(targets), np.asarray(weights),
            np.asarray([rows[i]["family"] for i in ids]), np.asarray(ids))


def evaluate(entries, other, model, choose=0, order=None, retry=None):
    """Replay full three-view opportunities after each eligible miss."""
    results = {}
    cases = {}
    for t in BUDGETS:
        prior = {}
        for name, fixed in (("none", 2), ("angular", 0), ("reciprocal", 1), ("learned", None),
                            ("reserved", None)):
            counts = [0] * 3

            def alternate(i, v, x, z, time, r):
                if not admission(time, z):
                    return 0, 0
                pick = model.predict(features(x, z, time, r)).best if fixed is None else fixed
                if name == "reserved" and pick == 2 and preserves_next_view(time, z, r):
                    pick = 1
                counts[pick] += 1
                if pick == 2:
                    return 0, 0
                a = other[i, v][pick]
                return a.us, a.outcome

            rows = scan(entries, t, choose, order, retry, alternate)
            hit = {i for i, code, *_ in rows if code == 1}
            if name == "none":
                prior = hit
            cases[t, name] = hit
            results[t, name] = [
                len(hit), sum(r[1] == -1 for r in rows), sum(r[3] for r in rows),
                sum(r[2] for r in rows), len(hit - prior), len(prior - hit), *counts,
            ]
    return results, cases


def experiment(rows, entries, other, table, settings, folds=None):
    x, y, w, family, _ = table
    cases, calibration = {}, []
    for f in sorted({r["family"] for r in rows}):
        mask = family == f
        model = fit(table, ~mask, rows, settings)
        test = [r for r in entries if rows[r[0]]["family"] == f]
        scores, _ = evaluate(test, other, model)
        if folds is not None:
            # No deployment-fit model can create the replay prefix of a
            # held-out image. Each preceding tree also excludes this family.
            decisions = folds[f]
            order, choose = strategy(*decisions[:2])

            def retry(features):
                return 3 if features[15] >= .75 else decisions[2].predict(features).best

            joint, _ = evaluate(test, other, model, choose, order, retry)
            scores.update({(t, "joint_" + action): v for (t, action), v in joint.items()})
        cases[f] = scores
        nodes = [model.predict(xi) for xi in x[mask]]
        target = y[mask][np.arange(len(nodes)), [z.best for z in nodes]]
        calibration.append(np.c_[target[:, 0], [z.probability for z in nodes],
                                 target[:, 3], [z.finish for z in nodes], w[mask]])
        print("family", f, "nodes", len(model.nodes), [(t, scores[t, "learned"]) for t in BUDGETS],
              flush=True)
    totals = {}
    for k in next(iter(cases.values())):
        total = np.sum([c[k] for c in cases.values()], axis=0).tolist()
        totals[str(k)] = total
        print(*k, *total)
    label, prob, done, complete, weight = np.concatenate(calibration).T
    return dict(columns=["correct", "wrong", "censored", "charged_us", "gain", "loss",
                         "angular", "reciprocal", "skip"], total=totals,
                families={f: {str(k): v for k, v in case.items()} for f, case in cases.items()},
                calibration=dict(correct=reliability(label, prob, weight),
                                 terminal=reliability(done, complete, weight)))


def run(rows, pin, directory, cross=True, depth=4, support=14., prior=.21, folds=None):
    directory.mkdir(exist_ok=True, parents=True)
    entries = tables(transport_trials.project(rows, "phase"), with_extras=True)
    other = alternatives(rows)
    table = states(rows, entries, other)
    print("design", table[0].shape, "mass", table[2].sum(), flush=True)
    settings = dict(depth=depth, min_support=support, prior=prior)
    results = dict(conditions=settings, source=pin)
    if cross:
        results["cross"] = experiment(rows, entries, other, table, settings, folds)
    model = fit(table, np.ones(len(table[2]), dtype=bool), rows, settings)
    source = emit([model], pin, ("TRANSPORT",)).replace("fit_decisions.py", "fit_transport.py")
    results["sha256"] = sha256(source.encode()).hexdigest()
    results["nodes"] = len(model.nodes)
    (directory / "trained_transport.rs").write_text(source)
    (directory / "transport.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--support", type=float, default=14.)
    parser.add_argument("--prior", type=float, default=.21)
    args = parser.parse_args()
    run(transport_trials.load(), transport_trials.PIN, **vars(args))
