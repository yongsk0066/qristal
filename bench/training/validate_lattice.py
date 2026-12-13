"""Hold out every entire fold template in turn, refitting the tree and cut loss."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from fit_lattice import fit_rows, observations_by_scene


def evaluate(cohort):
    data = list(observations_by_scene(cohort))
    all_rows = []
    for template in range(6):
        train, test = [], []
        for scene, row in data:
            held_out = int(scene.rsplit("-", 1)[1]) == template
            (test if held_out else train).append(row)
        if not test:
            raise ValueError("No matches for held-out fold")
        tree, values, _ = fit_rows(train)
        report = []
        for x, residual, _, _ in test:
            errors = (residual != 0).any(axis=1)
            if not errors.any():
                continue
            # Ranking metrics only. Neither proposal weight is a probability.
            geometric = 1 - (1 - x[:, 12]) / (1 + x[:, 4])
            learned = 1 - values[tree.apply(x)]
            ap = [average_precision_score(errors, score) for score in (geometric, learned)]
            report.append([np.mean(errors), *ap])
        print("template", template + 1, "test", len(test), "with errors", len(report),
              "prevalence and AP", np.mean(report, axis=0))
        all_rows.extend(report)
    print("Macro-average by scene", len(all_rows), np.mean(all_rows, axis=0))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("cohort", type=Path)
    evaluate(parser.parse_args().cohort)
