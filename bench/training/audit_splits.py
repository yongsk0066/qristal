"""Audit independent sources across fitting, repeated development and evaluation.

Usage: audit_splits.py <edge-training-dir> <schedule-archive> <eval-dir> ...
Each evaluation directory contains fixtures/{scenes.tsv,ablation-*.pgm}.
The archive contains SHA-256 of each source PGM and raw payload. Augmentations
have the same parent. No evaluation record is written to a fitted model.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

from lattice_data import frozen_graphs, verify_source_images
from fit_schedule import load


def images(directory):
    rows = (directory / "fixtures/scenes.tsv").read_text().splitlines()
    for row in rows:
        key, _, _, payload = row.split("\t")
        if Path(key).name != key or not key.startswith("ablation-") or not payload:
            raise ValueError("Bad scene manifest")
        data = (directory / "fixtures" / (key + ".pgm")).read_bytes()
        # Require the same canonical header as the schedule campaign. This
        # makes a PGM hash an unambiguous proxy for dimensions and pixel bytes.
        magic, size, max_value, gray = data.split(b"\n", 3)
        w, h = map(int, size.split())
        if (magic != b"P5" or min(w, h) < 1 or size != f"{w} {h}".encode()
                or max_value != b"255" or len(gray) != w*h):
            raise ValueError(f"Invalid canonical PGM for {key}")
        raw = bytes.fromhex(payload[4:]) if payload.startswith("hex:") else payload.encode()
        yield key, sha256(data).hexdigest(), sha256(raw).hexdigest()


def compare(cohorts):
    seen = []
    for name, rows in cohorts:
        ids, pixels, labels = (set(x) for x in zip(*rows, strict=True))
        if len(ids) != len(rows):
            raise ValueError(f"Duplicate sample names within {name}")
        if len(pixels) != len(rows):
            raise ValueError(f"Duplicate images within {name}")
        print(name, len(rows), "images", len(labels), "distinct payloads")
        for prev, prev_ids, prev_pixels, prev_labels in seen:
            common = len(ids & prev_ids), len(pixels & prev_pixels), len(labels & prev_labels)
            print("  overlaps with", prev, "by ID / pixel / payload", *common)
            if common[1] or common[2]:
                raise ValueError(f"Shared image or payload across {prev} and {name}")
        seen.append((name, ids, pixels, labels))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("evaluation", type=Path, nargs="+")
    args = parser.parse_args()
    verify_source_images(args.train)
    graphs = frozen_graphs(args.train)
    records = load(args.archive)
    print("Observed training graphs", len(graphs))
    print("Number of schedule parents by sibling count",
          Counter(Counter(r["parent"] for r in records).values()))
    schedule = [(r["campaign"] + "/" + r["key"], r["pixels"], r["label"]) for r in records]
    compare([("edge", list(images(args.train))), ("schedule", schedule)]
            + [(path.name, list(images(path))) for path in args.evaluation])


if __name__ == "__main__":
    main()
