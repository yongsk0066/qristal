"""Fit a proposal prior from a frozen training cohort. See docs/LATTICE_TRANSFER.md.

Inputs are first-observed lattices and simulator corner projections. Only the
generated tree runs in the scanner. Nothing here reads the evaluation cohorts.
"""

from argparse import ArgumentParser
from pathlib import Path
import subprocess

from lattice_data import frozen_graphs

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.tree import DecisionTreeClassifier


def observations(path):
    edges = np.loadtxt(path, dtype=np.int64, ndmin=2)
    vertices = np.loadtxt(path.with_suffix(".v"), ndmin=2)
    if (edges.shape[1] != 5 or vertices.shape[1] != 10 or not len(edges)
            or not np.isfinite(vertices).all()):
        raise ValueError(f"Invalid observations at {path.name}")
    i, j, u, v, weight = edges.T
    if ((edges[:, :2] < 0).any() or (edges[:, :2] >= len(vertices)).any()
            or (i == j).any() or ((u == 0) & (v == 0)).any() or (weight <= 0).any()
            or len(set(zip(np.minimum(i, j), np.maximum(i, j)))) != len(edges)):
        raise ValueError(f"Invalid edge endpoints, jumps or capacities at {path.name}")
    corners = path.parent.parent / "gt" / (path.stem + ".csv")
    reference = np.loadtxt(corners, delimiter=",", ndmin=2)
    side = int(np.sqrt(len(reference)))
    if (reference.shape != (side * side, 2) or side < 22 or side > 178
            or (side - 18) % 4 or not np.isfinite(reference).all()):
        raise ValueError(f"Invalid reference lattice at {path.name}")
    # Sensor coordinates are pixel indices. Simulator probes use pixel edges.
    distance, index = cKDTree(reference).query(vertices[:, :2] + 0.5, k=2)
    address = np.stack([index[:, 0] % side, index[:, 0] // side], axis=1)
    matched = (distance[:, 0] < 1.25) & (distance[:, 1] - distance[:, 0] > 2.5)
    valid = matched[i] & matched[j] & np.any(address[j] != address[i], axis=1)

    z = vertices[:, 2:4]
    frames = vertices[:, 4:8].reshape(-1, 2, 2)
    tree = vertices[:, 8:10].astype(np.int64)
    jump = np.stack([u, v], axis=1)
    left, right = [np.einsum("ijk,ik->ij", frames[idx], jump) for idx in (i, j)]
    dz = z[j] - z[i]
    conflict = np.any(tree[j] - tree[i] != jump, axis=1)
    degree = np.bincount(np.r_[i, j], minlength=len(tree))
    rate = np.bincount(np.r_[i[conflict], j[conflict]], minlength=len(tree)) / np.maximum(degree, 1)
    area = np.abs(np.linalg.det(frames))

    def sq(vectors):
        return np.sum(vectors * vectors, axis=1)

    # Features are computed on the entire observation graph before filtering.
    features = np.column_stack([
        weight, sq(jump), sq(dz - (left + right) / 2),
        np.maximum(sq(dz - left), sq(dz - right)), sq(left - right),
        sq((frames[i] - frames[j]).reshape(-1, 4)), sq(dz) / sq(jump),
        np.minimum(area[i], area[j]) / np.maximum(1e-6, np.maximum(area[i], area[j])),
        conflict, np.minimum(degree[i], degree[j]), np.maximum(degree[i], degree[j]),
        np.minimum(rate[i], rate[j]), np.maximum(rate[i], rate[j]),
    ])
    residual = address[j] - address[i] - jump
    error = tree - address
    return features[valid].astype(np.float32), residual[valid], error[i[valid]], error[j[valid]]


def signed_boundaries(residual, start, end):
    """One-step signed cuts induced by observed tree-coordinate errors."""
    for axis in (0, 1):
        levels = np.unique(np.r_[start[:, axis], end[:, axis]])
        for k in levels[:-1]:
            delta = (end[:, axis] > k).astype(int) - (start[:, axis] > k).astype(int)
            if np.count_nonzero(delta) < 4:
                continue
            boundary = np.abs(delta)
            before = residual[:, axis]
            for sign in (-1, 1):
                yield boundary, np.abs(before + sign * delta) - np.abs(before)


def region_constraints(tree, rows):
    """Group one-step cut costs by leaf so each update is a small matrix product."""
    cuts, totals = [], []
    nodes = getattr(tree, 'tree_', tree).node_count
    for x, residual, start, end in rows:
        leaf = tree.apply(x)
        for boundary, diff in signed_boundaries(residual, start, end):
            mass = (x[:, 0] * boundary).sum()

            def project(values):
                return np.bincount(leaf, weights=values, minlength=nodes) / mass

            totals.append(project(x[:, 0] * boundary))
            cuts.append(project(x[:, 0] * (0.25 * boundary - diff)))
    return np.asarray(cuts), np.asarray(totals)


def margin_loss(c, prior, a, b):
    """Signed cut deficit with normalizer differentiated as part of the loss."""
    mass = b @ c
    deficit = np.maximum(0, a @ c) / mass
    penalty = 0.5 * np.sum((c - prior) ** 2) + 10 * np.mean(deficit ** 2)
    grad = c - prior + 20 * ((deficit / mass) @ a - (deficit ** 2 / mass) @ b) / len(a)
    return penalty, grad


def observations_by_scene(directory):
    """Keep acquisition groups intact so a held-out scene never contributes edges."""
    for path in frozen_graphs(directory):
        x, residual, start, end = observations(path)
        # Weight changes cannot rotate an incorrectly assigned finder basis.
        if len(x) >= 100 and np.mean((residual != 0).any(axis=1)) < 0.4:
            yield path.stem, (x, residual, start, end)


def fit(directory):
    return fit_rows([x for _, x in observations_by_scene(directory)])


def fit_rows(rows):
    if not rows:
        raise ValueError("No usable training observations")
    features = np.vstack([x for x, *_ in rows])
    bad = np.any(np.vstack([r for _, r, *_ in rows]) != 0, axis=1)
    if not bad.any() or bad.all():
        raise ValueError("Training requires both matching and conflicting edge observations")
    sample_weight = np.concatenate([np.full(len(x), 1 / len(x)) for x, *_ in rows])
    tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=500, random_state=7)
    tree.fit(features, bad, sample_weight=sample_weight)
    stats = tree.tree_.value[:, 0, :]
    prior = 1 - stats[:, 1] / stats.sum(axis=1)
    a, b = region_constraints(tree, rows)

    if not len(a):
        raise ValueError("No signed region boundaries with four matched edges")

    bounds = [(max(0.025, x - 0.12), min(1.0, x + 0.12)) for x in prior]
    result = minimize(
        margin_loss, prior, args=(prior, a, b), jac=True, bounds=bounds, method="L-BFGS-B"
    )
    if not result.success:
        raise RuntimeError(result.message)
    print(f"{len(rows)} scenes, {len(bad)} edges, {bad.sum()} disagreements, {len(a)} signed cuts")
    return tree.tree_, result.x, len(rows)


def emit(tree, values, n, output):
    def branch(k):
        left, right = tree.children_left[k], tree.children_right[k]
        if left == -1:
            return f"{values[k]:.8f}"
        return (f"if x[{tree.feature[k]}] <= {float(tree.threshold[k])!r} "
                f"{{ {branch(left)} }} else {{ {branch(right)} }}")

    output.write_text(
        f"// Offline {n}-scene fit. See docs/LATTICE_TRANSFER.md for provenance.\n"
        "// Feature order matches proposal_weights. Training inputs are f32 promoted to f64.\n"
        "pub(super) fn reliability(x: &[f64; 13]) -> f64 {\n" + branch(0) + "\n}\n"
    )
    subprocess.run(["rustfmt", "--edition", "2021", str(output)], check=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("cohort", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    emit(*fit(args.cohort), args.output)
