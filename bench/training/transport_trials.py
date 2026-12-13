"""Measure and check three transport hypotheses on a shared sensor.

A row contains three complete action_trials records sharing metadata and
pose. B is the original graph. Q is the reciprocal measurement taken on
the B view. Q.us includes B.us. The two read ledgers are disjoint, so
evaluating B after Q costs the B solve and reads only. D starts at
the finder prior and re-estimates phase on a local median. A missing Q
has no associated verification outcome. Q.after_phase_us is measured
separately after a completed D. It never enters the D features.
"""
from argparse import ArgumentParser
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

from action_trials import COHORTS, EXPOSURES, PARENTS, VIEWS, parse, require, validate
from decision_replay import load as load_reference

PIN = "f8a9e4d2128d712f3ae66d300fe3db9489bba4a964be54bb3904769a7f5d4b66"
FILENAME = Path(__file__).with_name("transport_trials.json.gz")


def split(lns, refits=None):
    """Reassemble solvers regardless of their alternation order."""
    out = {"B": [], "Q": [], "D": []}
    key = None
    for line in lns:
        head, _, rest = line.partition(" ")
        if head in out:
            require(rest.startswith(("MISS ", "GRAPH ")), "Invalid graph start")
            key = head
            out[key].append(rest)
        elif head == "REFIT":
            name, cost = rest.split()
            require(refits is not None and name in VIEWS and name not in refits
                    and cost.isdigit() and int(cost) > 0, "Invalid conditional cost")
            refits[name] = int(cost)
            key = None
        elif head in ("ALL", "ENTRY"):
            key = None
            if head == "ALL":
                require(rest.startswith("MISS "), "Invalid simultaneous failure")
            for dest in out.values():
                dest.append(rest if head == "ALL" else line)
        else:
            require(key in out, "Solver detached from graph")
            out[key].append(line)
    return out["B"], out["Q"], out["D"]


def validate_pairs(rows, reference):
    require(len(rows) == len(reference), "Counterfactual denominator changed")
    other, direct = [], []
    for row, src in zip(rows, reference):
        for k in ("key", "parent", "family", "label", "pixels", "campaign"):
            require(row[k] == src[k], "Unaudited training input")
        other.append(dict(row, views=row["reciprocal"]))
        direct.append(dict(row, views=row["phase"]))
        if row["pose"] is None:
            continue
        for name in VIEWS:
            b = row["views"][name]
            q = row["reciprocal"][name]
            d = row["phase"][name]
            if d["phase"] == 4:
                require(type(q.get("after_phase_us")) is int and q["after_phase_us"] > 0,
                        "Missing conditional refit cost")
            else:
                require("after_phase_us" not in q, "Refit without a previous graph")
            if b["phase"] < 3:
                require(b == d, "Phase graph without sites")
            else:
                require(d["phase"] >= 3, "Missing shared detector")
                if b["phase"] == 3 and d["phase"] == 4:
                    require(b["us"] >= d["sites_us"], "Unpaid angular detector")
                if b["phase"] == 4:
                    require(d["us"] >= b["sites_us"], "Unpaid phase detector")
            if b["phase"] == d["phase"] == 4:
                require(all(b[k] == d[k] for k in
                            ("sites","pitch","n","prepare_us","sites_us")), "Detector mismatch")
            require(q["us"] >= b["us"], "Unpaid acquisition")
            if b["phase"] < 4:
                require(b == q, "Graph without sites")
            elif q["phase"] == 4:
                require(all(b[k] == q[k] for k in
                            ("sites", "pitch", "n", "prepare_us", "sites_us")), "View mismatch")
            else:
                require(q["phase"] == 3, "Impossible graph state")
    parents = validate(rows)
    require(parents == validate(other) == validate(direct), "Unpaired training images")
    return parents


def read_cohort(cohort, reference, logs, source):
    require(cohort in COHORTS, "Only the declared training partition is accepted")
    lines = (logs / (cohort + ".log")).read_text().split("CASE ")
    root = source / cohort / "fixtures"
    truth = {}
    with (root / "scenes.tsv").open() as f:
        for r in csv.reader(f, delimiter="\t"):
            require(r[0] not in truth, "Duplicate scene")
            truth[r[0]] = bytes.fromhex(r[3][4:]) if r[3].startswith("hex:") else r[3].encode()
    require(not lines[0] and len(reference) == len(truth) == len(lines)-1, "Incomplete counterfactuals")
    rows = []
    for src, raw in zip(reference, lines[1:]):
        head, *body = raw.strip().splitlines()
        k = src["key"]
        require(head == f"{k} 0 42" and k in truth, "Changed intervention key")
        magic, dims, peak, plane = (root / (k+".pgm")).read_bytes().split(b"\n", 3)
        w, h = map(int, dims.split())
        require(magic == b"P5" and peak == b"255" and w*h == len(plane), "Invalid exposure")
        require(sha256(plane).hexdigest() == src["pixels"], "Gray8 hash mismatch")
        require(sha256(truth[k]).hexdigest() == src["label"], "Payload hash mismatch")
        refits = {}
        b, q, d = (parse(arm, truth[k]) for arm in split(body, refits))
        require(set(refits) <= q["views"].keys(), "Refit with no camera intervention")
        for name, cost in refits.items():
            q["views"][name]["after_phase_us"] = cost
        require(b["pose"] == q["pose"] == d["pose"], "Different poses on same image")
        require(not b["pose"] or b["pose"][:2] == [w,h], "Pose size mismatch")
        meta = {x: src[x] for x in ("key", "parent", "family", "label", "pixels", "campaign")}
        rows.append(dict(meta, **b, reciprocal=q["views"], phase=d["views"]))
    validate_pairs(rows, reference)
    return rows


def project(rows, name):
    field = {"angular": "views", "reciprocal": "reciprocal", "phase": "phase"}[name]
    # Drop unseen solver logs before calling any policy or feature extractor.
    return [dict({k: v for k, v in row.items() if k not in ("views", "reciprocal", "phase")},
                 views=row[field]) for row in rows]


def load(path=FILENAME):
    raw = gzip.decompress(Path(path).read_bytes())
    require(sha256(raw).hexdigest() == PIN, "Paired trial archive changed")
    records = json.loads(raw)
    require(len(records) == EXPOSURES and validate_pairs(records, load_reference()) == PARENTS,
            "Training manifest incomplete")
    return records


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("logs", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    reference = load_reference()
    rows = []
    for cohort in COHORTS:
        subset = [r for r in reference if r["campaign"] == cohort]
        rows.extend(read_cohort(cohort, subset, args.logs, args.source))
    require(validate_pairs(rows, reference) == PARENTS, "Missing training source")
    raw = json.dumps(rows, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    with args.dest.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))
    print("SHA256", sha256(raw).hexdigest(), "scenes", len(rows))
    print("R4", sum(r["pose"] is not None for r in rows))
