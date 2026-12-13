"""Out-of-template, matched signed cuts for calibration and graph costs.

At the true relative address the nominal residual is r. An alternative offset
a has residual r-a. For a signed unit crossing s, its cost changes by
|r-a+s|-|r-a| in [-1,1]. Thus the sum of absolute changes in masses on the
crossing bounds the gain error even if top-k pruning changes the support.
These are selected tree-error cuts, not a proof of global optimality.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from sklearn.metrics import average_precision_score
from fit_lattice import fit_rows
from fit_jumps import DELTAS, Q, UNKNOWN, fit, load, ranked, reliability


def boundaries(start, end):
    for axis in range(2):
        for level in np.unique(np.r_[start[:, axis], end[:, axis]])[:-1]:
            delta = (end[:, axis] > level).astype(int) - (start[:, axis] > level).astype(int)
            match = delta != 0
            if match.sum() < 4:
                continue
            for sign in (-1, 1):
                yield axis, match, sign * delta[match, None]


def audit(scene, old, model, stats):
    tree, factors, _ = old
    learner, table, unrounded = model
    x, y = scene['x'], scene['y'] != 0
    base = scene['base']
    index = tree.apply(base)
    leaf = learner.apply(x)
    q = table[leaf]
    w = x[:, :1].astype(float)
    scale = np.asarray([float(f"{f:.8f}") for f in factors])[index]
    observed = np.clip(np.rint(w[:, 0]*scale), 1., w[:, 0])
    raw = 1.-q[:, 0]/Q
    stats['targets'].append(y)
    stats['prior'].append(1.-scale)
    stats['prob'].append(raw)
    if y.any():
        stats['ap'].append([average_precision_score(y, p) for p in (1.-scale, raw)])

    # Zero out omitted alternatives at their true coordinates in the table.
    m = np.zeros_like(q)
    chosen = ranked(q)
    np.put_along_axis(m, chosen, np.take_along_axis(q, chosen, axis=1), axis=1)
    m[:, 0] = q[:, 0]
    alpha = w * unrounded[leaf, :UNKNOWN]
    fixed = w * m[:, :UNKNOWN] / Q
    change = np.abs(fixed-alpha)
    original = DELTAS[None, :, :] * scene["signs"][:, None, :]
    original = np.take_along_axis(original, scene["axes"][:, None, :], axis=2)
    r = scene["residual"][:, None, :]-original
    for axis, border, delta in boundaries(scene['start'], scene['end']):
        start = r[border, :, axis]
        diff = np.abs(start+delta)-np.abs(start)
        old_gain = float(observed[border] @ diff[:, 0])
        exact_gain = (alpha[border]*diff).sum()
        gain = (fixed[border]*diff).sum()
        mass = fixed[border].sum()
        eta = change[border].sum()
        assert abs(gain-exact_gain) <= eta+1e-7
        assert exact_gain <= eta or gain > 0
        rigid = bool((diff[:, 0] == -1).all())
        stats['cuts'].append([rigid, old_gain, exact_gain, gain, mass, eta])


def main():
    cli = ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    scenes = load(args.data)
    stats = {k: [] for k in ('targets', 'prior', 'prob', 'cuts', 'ap')}
    for f in range(6):
        train = [s for s in scenes if s["family"] != f]
        rows = [(s["base"], s["residual"], s["start"], s["end"]) for s in train]
        old = fit_rows(rows)
        model = fit(train, with_real_mass=True)
        for scene in scenes:
            if scene["family"] == f:
                audit(scene, old, model, stats)
    hard, old, ideal, gain, mass, eta = np.asarray(stats['cuts']).T
    hard = hard.astype(bool)
    y = np.concatenate(stats['targets'])
    report = dict(
        edges=len(y), cuts=len(hard), strict_descent=int(hard.sum()),
        hard_reversed=int(np.sum(hard & (gain > 0))),
        hard_reversed_with_margin=int(np.sum(hard & (gain > 0) & (gain >= .25*mass))),
        prior_positive=int(np.sum(old > 0)), ideal_positive=int(np.sum(ideal > 0)),
        retained_positive=int(np.sum(gain > 0)), retained_tie=int(np.sum(gain == 0)),
        protected_positive=int(np.sum(ideal > eta)),
        to_positive=int(np.sum((old <= 0) & (gain > 0))),
        from_positive=int(np.sum((old > 0) & (gain <= 0))),
        mean_scene_ap=np.mean(stats['ap'], axis=0).tolist(),
        micro_prior_ap=float(average_precision_score(y, np.concatenate(stats['prior']))),
        micro_jump=reliability(y, np.concatenate(stats['prob'])))
    print({k: v for k, v in report.items() if k != 'micro_jump'})
    args.out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == "__main__":
    main()
