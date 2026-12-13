"""Build a reproducible monitor sequence from the exported simulator and OpenCV curved data."""
import argparse
import csv
import json
from pathlib import Path
from random import Random

parser = argparse.ArgumentParser()
parser.add_argument("synthetic", type=Path)
parser.add_argument("opencv_curved", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
cases = []
def add(name, group, truth, kind, file=None, hz=0.0, amplitude=0.0, seconds=3.2):
    cases.append(dict(id=name, group=group, expected=truth, kind=kind, file=str(file.resolve()) if file else None,
                      hz=hz, amplitude=amplitude, seconds=seconds))
for hz, name in [(0, "static"), (0.4, "slow"), (1.1, "medium"), (2.3, "fast")]:
    add("motion-"+name, "motion", "QRISTAL-MOTION-01", "qr", hz=hz, amplitude=100 if hz else 0, seconds=4.2)
with (args.synthetic/"scenes.tsv").open() as f:
    for name, group, level, truth in csv.reader(f, delimiter="\t"):
        add(name, group, truth, "image", args.synthetic/(name+".png"))
for scene in json.loads((args.opencv_curved/"dataset_config.json").read_text())["test_images"]:
    stem = Path(scene["image_name"]).stem
    add(stem, "opencv_curved", scene["info"], "image", args.opencv_curved/scene["image_name"])
add("blank", "negative", None, "blank")
add("stripes", "negative", None, "stripes")
runs = []
for trial in [1, 2]:
    seq = list(cases)
    Random(40200+trial).shuffle(seq)
    if trial == 1: seq.insert(0, seq.pop(next(i for i,c in enumerate(seq) if c["id"] == "motion-static")))
    runs.extend(dict(c, trial=trial) for c in seq)
args.output.write_text(json.dumps(runs, ensure_ascii=False, indent=2))
