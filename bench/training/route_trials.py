"""Pack matched training routes for the first post-probe decision.

An intervention changes one dispatch. A miss can still be rescued by the
live scheduler. A deadline is a zero for return-by-D and a censored time
for eventual completion. No result from an unlaunched operation is inferred.
"""
from argparse import ArgumentParser
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

from action_trials import require
from decision_replay import load

ARMS = ("angular", "reciprocal", "next")
SLACK = (4500, 6000, 8000, 12000, 18000, 27000)


def identity(rows):
    return [{k: r[k] for k in ("key", "family", "campaign", "parent", "pixels", "label")}
            for r in rows]


def receipt(row, label):
    response = row["bytes"]
    correct = 0
    if response != "-":
        require(response.startswith("x"), "Unknown reply")
        correct = 1 if sha256(bytes.fromhex(response[1:])).hexdigest() == label else -1
    start, duration = int(row["start_us"]), int(row["suffix_us"])
    require(min(start, duration) >= 0, "Negative duration")
    status = row["status"]
    require(status in ("Complete", "BudgetLimited", "DeadlineReached"), "Unknown status")
    path = []
    for step in filter(None, row["decisions"].split(",")):
        phase, view, plan, outcome, us, reads = step.split(":")
        require(int(us) >= 0 and int(reads) >= 0, "Bad trace")
        # The initial decision includes the injected wait. Only the
        # suffix duration may be used for cost after the intervention.
        path.append([phase, view, plan, outcome, int(reads)])
    return [correct, duration, status, path]


def group(i, ms, label, rows):
    require(rows and rows[0]["arm"] == "control" and all(
        int(r["deadline_ms"]) == ms and int(r["row"]) == i for r in rows), "Unpaired prefix")
    first = rows[0]
    require(int(first["remaining_us"]) == 0, "Invalid pilot")
    control = receipt(first, label)
    x, obs, resources = (json.loads(first[k]) for k in ("x", "observation", "resources"))
    if not x:
        require(not obs and not resources and len(rows) == 1 and first["policy"] == "255",
                "Counterfactual without eligible parent")
        return dict(i=i, ms=ms, control=control, states=[])
    require(len(x) == 34 and all(map(math.isfinite, x)) and x[29] == 0 and
            len(obs) == 7 and len(resources) == 6, "Invalid decision snapshot")
    et, available, evaluations, cap, trials, spent = resources
    require(int(first["start_us"]) == et and 0 < et+available <= ms*1000 and
            0 <= evaluations <= cap and 0 <= trials <= spent, "Invalid prefix accounting")
    floor = obs[0]
    require(available >= floor == 2400+3*int(x[20]), "Admission mismatch")
    wanted = {available, *(t for t in SLACK if floor <= t and t + 1000 < available)}
    actions = {}
    for r in rows[1:]:
        t = int(r["remaining_us"])
        arm = r["arm"]
        require(t in wanted and arm in ARMS, "Unknown slack or arm")
        require(all(r[k] == first[k] for k in ("x", "observation", "resources")),
                "Prefix or ledger changed")
        require(int(r["start_us"]) == et + (available-t), "Unequal suffix window")
        chosen = int(r["policy"])
        require(0 <= chosen < len(ARMS), "No recorded recommendation")
        decision, bucket = actions.setdefault(t, (chosen, {}))
        require(decision == chosen and arm not in bucket, "Duplicate or policy mismatch")
        body = receipt(r, label)
        require(control[3] and body[3] and control[3][0] == body[3][0], "Different initial probe")
        bucket[arm] = body
    require(actions.keys() == wanted, "Missing slack")
    states = []
    for t, (selected, a) in sorted(actions.items()):
        require(a.keys() == set(ARMS), "Missing arm")
        if t == available:
            require(int(first["policy"]) == selected, "Natural recommendation changed")
        states.append([t, selected, [a[arm] for arm in ARMS]])
    return dict(i=i, ms=ms, control=control, x=x, obs=obs, resources=resources, states=states)


def pack(folder):
    items = identity(load())
    require(json.loads((folder / "index.json").read_text()) == items, "Not the pinned training set")
    result = []
    for ms in (16, 42):
        with (folder / f"routes-{ms}.tsv").open() as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = [[] for _ in items]
            for r in reader:
                i = int(r["row"])
                require(0 <= i < len(items), "Unknown row")
                rows[i].append(r)
            batch = [group(i, ms, item["label"], rows[i]) for i, item in enumerate(items)]
            print(ms, "inputs", len(batch), "eligible", sum(bool(r["states"]) for r in batch),
                  "slacks", sum(len(r["states"]) for r in batch))
            result.extend(batch)
    sources = {p: sha256((folder / p).read_bytes()).hexdigest()
               for p in ("sha256.txt", "routes-16.tsv", "routes-42.tsv", "index.json")}
    return dict(inputs=items, events=result, sources=sources)


def read(path, pin):
    raw = gzip.decompress(path.read_bytes())
    require(sha256(raw).hexdigest() == pin, "Route archive changed")
    archive = json.loads(raw)
    require(archive["inputs"] == identity(load()), "Mismatched route parents")
    require([(r["ms"], r["i"]) for r in archive["events"]] ==
            [(ms, i) for ms in (16, 42) for i in range(len(archive["inputs"]))],
            "Incomplete denominator")
    return archive


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    raw = json.dumps(pack(a.folder), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    with a.output.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))
    print("SHA256", sha256(raw).hexdigest())
