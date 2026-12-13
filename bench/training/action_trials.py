"""Pack paired action trials from a fixed pre-scheduling finder pose.

The recorder runs in an isolated instrumented checkout with a stopped
admission clock. Costs are measured by a second clock. Counterfactual
reads get independent verification ledgers. Only returned raw bytes are
scored. No image, raw payload or identity enters a deployable feature.
"""
from argparse import ArgumentParser
import csv
import gzip
from hashlib import sha256
import json
import math
import surface_trials
from pathlib import Path

from fit_schedule import load as original_trials

VIEWS = "NCRMD"
ACTIONS = "TALJ"
COHORTS = ("cal", "large", "sensor", "sharp", "rotate", "surface")
EXPOSURES = 2688 + surface_trials.SIZE
PARENTS = 960 + surface_trials.SIZE


def rotated_parents(records, manifest):
    """Bind each synthetic camera render to its original trial and fold."""
    direct = [r for r in records if r["campaign"] in ("cal", "large")]
    require(len(manifest) == len(direct), "Missing camera renders")
    for i, (r, raw) in enumerate(zip(direct, manifest)):
        m = json.loads(raw)
        require(m["source"] == r["pixels"] and m["key"] == "ablation-rotate-"+r["key"][9:]
                and m["seed"] == 0x51906+i
                and all(m[k] == r[k] for k in ("label", "parent", "family")), "Unmatched render")
        yield dict(m, campaign="rotate")


def surface_parents(manifest):
    """Check the whole independent draw. Never sample on graph success."""
    require(len(manifest) == surface_trials.SIZE, "Missing surface renders")
    for (i, k, v, e, mask, seed, raw), line in zip(surface_trials.sources(), manifest):
        m = json.loads(line)
        key = f"ablation-surface-{i:04}"
        require(m["key"] == key and m["parent"] == "surface/"+key
                and m["family"] == k+7 and m["seed"] == seed and m["version"] == v
                and m["mask"] == mask and m["ecc"] == e and m["inverse_error_mod"] < 1e-9
                and m["label"] == sha256(raw).hexdigest(), "Wrong surface provenance")
        yield dict(m, campaign="surface")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def parse(body, expected):
    def score(raw):
        if raw == "-":
            return 0
        require(raw.startswith("x"), "Invalid verifier outcome")
        return 1 if bytes.fromhex(raw[1:]) == expected else -1

    pose = None
    views = {}
    for line in body:
        k, *v = line.split()
        if k == "ENTRY":
            require(pose is None and len(v) == 22, "Duplicate or invalid entry")
            pose = list(map(float, v))
        elif k in {"GRAPH", "MISS"}:
            name = v[0]
            require(name not in views and pose is not None, "Observation without pose")
            obs = dict(us=int(v[1]), phase=int(v[2]) if k == "MISS" else 4)
            views[name] = obs
            if k == "GRAPH":
                n, pitch, sites, edges, conflicts, components, identity, prep, locate = v[2:]
                obs.update(n=int(n), pitch=float(pitch), sites=int(sites), edges=int(edges),
                           conflicts=int(conflicts), components=int(components), id=identity,
                           prepare_us=int(prep), sites_us=int(locate), solves={})
        elif k in {"SKIP", "SOLVE"}:
            action = v[0]
            require(action not in obs["solves"], "Repeated solve")
            obs["solves"][action] = None
            if k == "SOLVE":
                solve = dict(us=int(v[1]), paired=int(v[2]), anchor=float(v[3]), vote=float(v[4]),
                             first=int(v[5]), other=int(v[6]), reads={})
                obs["solves"][action] = solve
        elif k in {"READ", "EMPTY"}:
            require(v[0].upper() == action, "Read without matching solve")
            if k == "READ":
                branch, anchor, sparse, n, rows, votes, signal, mass, measure, fast, deep, a, b, geo, z = v
                key = str(int(branch != action))+sparse
                require(key not in solve["reads"], "Repeated intervention")
                solve["reads"][key] = [int(anchor), int(n), int(rows), int(votes),
                                        float(signal), float(mass), int(measure), int(fast),
                                        int(deep), score(a), score(b), geo, int(z)]
            else:
                branch, sparse, n, rows, us = v
                key = str(int(branch != action))+sparse
                require(key not in solve["reads"], "Repeated mesh failure")
                solve["reads"][key] = [int(us)]
        else:
            raise ValueError("Unrecognized trial "+k)
    require((pose is None and not views) or set(views) == set(VIEWS), "Incomplete view matrix")
    return dict(pose=pose, views=views)


def validate(rows):
    seen, groups, labels = set(), {}, {}
    allowed = set()
    for row in rows:
        parent = row["parent"]
        tag = row["campaign"]
        require(tag in COHORTS, "Non-training cohort")
        require((tag, row["key"]) not in seen, "Repeated scene")
        seen.add((tag, row["key"]))
        require(row["pixels"] not in allowed, "Repeated Gray8 input")
        allowed.add(row["pixels"])
        family = row["family"]
        require(family in (range(7, 13) if tag == "surface" else range(1, 7)), "Unknown family")
        require(groups.setdefault(parent, (row["label"], family)) == (row["label"], family),
                "Sibling leakage")
        require(labels.setdefault(row["label"], parent) == parent, "Repeated payload")
        pose = row["pose"]
        views = row["views"]
        if pose is None:
            require(not views, "Observations attached to missing pose")
            continue
        require(len(pose) == 22 and all(map(math.isfinite, pose)) and min(pose[:4]) > 0, "Invalid pose")
        require(set(views) == set(VIEWS), "Missing camera trial")
        for g in views.values():
            require(g["us"] >= 0 and 1 <= g["phase"] <= 4, "Invalid graph cost")
            if g["phase"] < 4:
                require("solves" not in g, "Solution without graph")
                continue
            require(0 <= g["conflicts"] <= g["edges"] and 0 < g["components"] <= g["sites"]
                    and 0 <= g["prepare_us"] <= g["sites_us"] <= g["us"], "Invalid graph")
            require(set(g["solves"]) == set(ACTIONS), "Incomplete intervention matrix")
            for s in g["solves"].values():
                if s is None:
                    continue
                require(s["us"] >= 0 and s["paired"] >= 0 and s["first"] in (0,1)
                        and s["other"] in (0,1), "Invalid solve")
                for key, r in s["reads"].items():
                    require(key in {"00","01","10","11"} and len(r) in {1,13},
                            "Invalid intervention")
                    if len(r) == 1:
                        require(r[0] >= 0, "Invalid mesh failure")
                        continue
                    require(r[0] == (s["first"] ^ int(key[0])) and int(key[0]) <= s["other"]
                            and 21 <= r[1] <= 177 and 0 < r[12] <= r[2] and r[3] >= 0
                            and math.isfinite(r[4]) and math.isfinite(r[5]) and r[5] >= 0
                            and min(r[6:9]) >= 0 and set(r[9:11]) <= {-1,0,1}, "Invalid read")
    return len(groups)


def pack(records, trial_directory, source):
    result = []
    meta = (source/"rotate"/"meta.jsonl").read_text().splitlines()
    surface = (source/"surface"/"meta.jsonl").read_text().splitlines()
    records = [*records, *rotated_parents(records, meta), *surface_parents(surface)]
    for tag in COHORTS:
        root = source/tag/"fixtures"
        with (root/"scenes.tsv").open() as scenes:
            gold = {r[0]: bytes.fromhex(r[3][4:]) if r[3].startswith("hex:") else r[3].encode()
                    for r in csv.reader(scenes, delimiter="\t")}
        prior = [r for r in records if r["campaign"] == tag]
        text = (trial_directory/(tag+".log")).read_text().split("CASE ")
        require(not text[0] and len(text)-1 == len(prior) == len(gold), "Incomplete run")
        for r, piece in zip(prior, text[1:]):
            first, *body = piece.strip().splitlines()
            key = r["key"]
            require(first == f"{key} 0 42", "Mismatched pose")
            pixels = (root/(key+".pgm")).read_bytes()
            require(sha256(pixels).hexdigest() == r["pixels"], "Exposure mismatch")
            require(sha256(gold[key]).hexdigest() == r["label"], "Payload mismatch")
            row = {k: r[k] for k in ("key","campaign","label","parent","family")}
            row.update(parse(body, gold[key]))
            row["pixels"] = sha256(pixels.split(b'\n',3)[-1]).hexdigest()
            result.append(row)
    require(len(result) == EXPOSURES and validate(result) == PARENTS, "Incomplete sources")
    return result


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("logs", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    trials = original_trials(Path(__file__).with_name("observation_trials.json.gz"))
    rows = pack(trials, args.logs, args.source)
    encoded = json.dumps(rows, sort_keys=True, allow_nan=False, separators=(',',':')).encode()
    args.output.write_bytes(gzip.compress(encoded, mtime=0))
    print("raw SHA256", sha256(encoded).hexdigest())
    print("images",len(rows),"entry",sum(r["pose"] is not None for r in rows))
