"""Out-of-template one-step margins before and after rounding capacities.

These are sampled cuts on matched subgraphs, not a certificate for a decoder.
Reconstruct analytic features from the stored f32 observations. The Rust
analytic implementation retains more precision than this diagnostic.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize
from sklearn.metrics import average_precision_score

from fit_lattice import (emit, fit_rows, observations_by_scene,
                         region_constraints, signed_boundaries)


def slack_loss(c, prior, a, reference_mass):
    # a stores 0.25 times the unsigned mass minus the signed gain.
    deficit = np.maximum(a @ c, 0.) / reference_mass
    loss = 0.5 * np.sum((c - prior) ** 2) + 10 * np.mean(deficit ** 2)
    grad = c - prior + 20 * (deficit / reference_mass) @ a / len(a)
    return loss, grad


def max_surplus(a, b, bounds, gamma):
    """Largest signed gain minus gamma times mass for each cut individually.

    A positive maximum need not be attainable for all cuts simultaneously.
    """
    lower, upper = np.asarray(bounds).T
    coefficient = (.25 - gamma) * b - a
    return (coefficient * np.where(coefficient > 0, upper, lower)).sum(axis=1)


def controls(rows):
    tree, region, _ = fit_rows(rows)
    stats = tree.value[:, 0, :]
    prior = 1 - stats[:, 1] / stats.sum(axis=1)
    a, b = region_constraints(tree, rows)
    bounds = [(max(.025, x - .12), min(1., x + .12)) for x in prior]
    print("individually impossible positive / gamma=.25",
          int(np.sum(max_surplus(a, b, bounds, 0) < -1e-10)),
          int(np.sum(max_surplus(a, b, bounds, .25) < -1e-10)))
    feasible = linprog(np.zeros_like(prior), A_ub=a, b_ub=np.zeros(len(a)),
                       bounds=bounds, method="highs")
    if feasible.status not in (0, 2):
        raise RuntimeError(feasible.message)
    result = minimize(slack_loss, prior, args=(prior, a, b @ prior),
                      jac=True, bounds=bounds, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    print("fit cuts", len(a), "gamma=.25 feasible", feasible.success,
          "fixed slack loss", round(result.fun, 6))
    # Use the same decimal precision as the generated branch function.
    return tree, {k: np.array([float(f"{v:.8f}") for v in c])
                  for k, c in [("class", prior), ("region", region), ("convex", result.x)]}


def cuts(continuous, integer, boundary, diff):
    """Quantization bound for all columns of one signed cut."""
    mass = boundary @ continuous
    gain = diff @ continuous
    qgain = diff @ integer
    eta = boundary @ np.abs(integer - continuous)
    actual = qgain / (boundary @ integer)
    protected = gain > eta
    lower = (gain - eta) / np.maximum(mass + eta, 1e-30)
    if np.any(actual[protected] + 1e-10 < lower[protected]):
        raise AssertionError("Invalid positive quantization bound")
    return np.column_stack([gain, qgain, actual, protected])


def summarize(data, destination=None):
    names = ["raw", "analytic", "class", "region", "convex"]
    results = []
    ranks = []
    changed = np.zeros(len(names), dtype=int)
    different = np.zeros(len(names), dtype=int)
    count = 0
    decreasing = 0
    hard_graphs = 0
    for family in range(6):
        train, test = [], []
        for key, row in data:
            (test if int(key.rsplit("-", 1)[1]) == family else train).append(row)
        tree, values = controls(train)
        for x, residual, start, end in test:
            index = tree.apply(x)
            scale = np.column_stack([np.ones(len(x)),
                                     (1. - x[:, 12].astype(float)) / (1. + x[:, 4]),
                                     *(v[index] for v in values.values())])
            weight = x[:, :1].astype(float)
            v = weight * scale
            q = np.clip(np.rint(v), 1., weight)
            count += len(x)
            changed += (q != weight).sum(0)
            different += (q != q[:, 2:3]).sum(0)
            errors = np.any(residual != 0, axis=1)
            if np.any(errors):
                ranks.append([average_precision_score(errors, 1 - f) for f in scale.T])
            hard = False
            for boundary, diff in signed_boundaries(residual, start, end):
                sel = boundary != 0
                if np.all(diff[sel] == -1):
                    decreasing += 1
                    hard = True
                results.append(cuts(v[sel], q[sel], boundary[sel], diff[sel]))
            hard_graphs += int(hard)
    print("strict descent under all positive edge weights", decreasing,
          "cuts on", hard_graphs, "graphs")
    z = np.asarray(results)
    print("held-out edges", count, "scenes with errors", len(ranks), "signed cuts", len(z))
    for j, name in enumerate(names):
        before, after, margin, bound = z[:, j].T
        print(name, "AP", round(float(np.mean(ranks, axis=0)[j]), 5),
              "changed vs raw / class", changed[j], different[j],
              "positive continuous / protected / quantized", int(sum(before > 0)),
              int(sum(bound)), int(sum(after > 0)), "sign changes incl ties",
              int(sum(np.sign(before) != np.sign(after))),
              "quantized >=.25", int(sum(margin >= .25)),
              "mean squared deficit", round(np.mean(np.maximum(.25 - margin, 0.)**2), 6))
    for j in (2, 3, 4):
        win = z[:, j, 1] > 0
        base = z[:, 2, 1] > 0
        print(names[j], "positive vs class added / lost",
              int(sum(win & ~base)), int(sum(base & ~win)))
    if destination is not None:
        tree, values = controls([r for _, r in data])
        leaves = Counter()
        for _, (x, *_) in data:
            leaves.update(np.unique(tree.apply(x)).tolist())
        print("leaf count / minimum contributing scenes", len(leaves), min(leaves.values()))
        destination.mkdir(exist_ok=True, parents=True)
        for name, v in values.items():
            emit(tree, v, len(data), destination / (name + ".rs"))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--export-controls", type=Path)
    args = parser.parse_args()
    summarize(list(observations_by_scene(args.cohort)), args.export_controls)
