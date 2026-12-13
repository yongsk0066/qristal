"""Validate the exact inputs used to reproduce the shipped lattice prior.

Scene names are local to a split. A path or a matching basename cannot
establish that a particular graph was observed on a particular image.
"""

from hashlib import sha256
import re

# Covers scenes.tsv, parameters, all projected lattices (including misses),
# and every paired .v/.e. The source images have a separate fingerprint.
FROZEN_TRAIN = "0070e44ce60d6d1cbc9006575d4ae1dea815ecebf0e2fc260a5139b8e017a1fb"
FROZEN_PIXELS = "124e2bbb6114275aef13059139330ba88c08c5e9ea1e79765e51eaddf9b7a6d1"
_ID = re.compile(r"ablation-fresh-v([2-7])-m([0-7])-([0-5])")


def unique(values, field):
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {field}")


def scene_table(directory):
    labels = (directory / "fixtures/scenes.tsv").read_text().splitlines()
    rows = [x.split("\t") for x in labels]
    if not rows or any(len(row) != 4 or not row[3] for row in rows):
        raise ValueError("Empty or invalid scene table")
    unique([row[0] for row in rows], "scene")
    unique([row[3] for row in rows], "payload")
    params = [x.split() for x in (directory / "params.txt").read_text().splitlines()]
    if any(len(row) < 10 for row in params):
        raise ValueError("Incomplete rendering parameters")
    unique([row[0] for row in params], "parameter record")
    unique([int(row[8]) for row in params], "render seed")
    if {row[0] for row in rows} != {row[0] for row in params}:
        raise ValueError("Parameters and scene table disagree")
    return {row[0]: row[3] for row in rows}


def fingerprint(directory, paths):
    """Hash a length-delimited filename and fixed length digest per input."""
    root = sha256()
    for path in sorted(paths):
        name = path.relative_to(directory).as_posix().encode()
        root.update(len(name).to_bytes(4, "big"))
        root.update(name)
        root.update(sha256(path.read_bytes()).digest())
    return root.hexdigest()


def graph_manifest(directory):
    table = scene_table(directory)
    for key, label in table.items():
        match = _ID.fullmatch(key)
        if not match or not label.startswith(key.removeprefix("ablation-fresh-") + "-"):
            raise ValueError(f"Unknown split or label mismatch for {key}")
    graph_dir = directory / "graphs"
    # Ignore diagnostic exports outside the simulator namespace. They never
    # enter fitting or the manifest. In particular this excludes recaptures.
    edges = sorted(graph_dir.glob("ablation-*.e"))
    vertices = sorted(graph_dir.glob("ablation-*.v"))
    ids = {path.stem for path in edges}
    if not ids <= table.keys() or ids != {path.stem for path in vertices}:
        raise ValueError("Foreign or unpaired observation graph")
    truth = sorted((directory / "gt").glob("ablation-*.csv"))
    if {path.stem for path in truth} != table.keys():
        raise ValueError("Missing or foreign reference lattice")
    inputs = [directory / "fixtures/scenes.tsv", directory / "params.txt", *edges, *vertices, *truth]
    return edges, fingerprint(directory, inputs)


def verify_source_images(directory):
    images = sorted((directory / "fixtures").glob("ablation-*.pgm"))
    if not images or fingerprint(directory, images) != FROZEN_PIXELS:
        raise ValueError("Missing or changed source pixels for the frozen cohort")


def frozen_graphs(directory):
    edges, digest = graph_manifest(directory)
    if digest != FROZEN_TRAIN:
        raise ValueError("Training inputs differ from the frozen cohort. Check split and graph hashes.")
    # A graph-only historical refit remains reproducible. If even one source
    # frame is supplied, it must be part of the complete original set.
    if any((directory / "fixtures").glob("ablation-*.pgm")):
        verify_source_images(directory)
    return edges
