"""Pair the first alignment decision of two diagnostic replays.

This is an outcome table for independent, single-symbol *scripted* frames.
An action, a later verified read, and an on-time frame return are different
observations. Unvisited alternatives never receive a negative training label.
The caller must use the same images, reader state, build and action prices.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from compare_observations import traces
from paired_recovery import read
from validate_receipts import require


def first(events):
    return next((i for i, e in enumerate(events) if e[0] == "Q"), None)


def parent(events, i):
    q = events[i]
    for j in range(i-1, -1, -1):
        e = events[j]
        if e[0] == "U":
            require(e[3] == q[3] and e[10] == q[10], "wrong parent")
            return j
        if e[0] in ("S", "E") or e[0] == "W" and e[11] == "enter":
            break
    raise ValueError("missing measured parent")


def option(token):
    if token == "None":
        return None
    match = re.fullmatch(r"Some\((\d+)\)", token)
    require(match, "unknown site")
    return int(match[1])


def offers(q):
    # Compare the physically available dictionary before scores or outcomes.
    items = re.findall(r"Offer \{ module: (\d+), original: (\d+), estimate: ", q[16])
    require(q[16].startswith("[") and q[16].endswith("]") and
            len(items) == q[16].count("Offer") and (items or q[16] == "[]"), "invalid offers")
    result = [(int(module), int(weight)) for module, weight in items]
    require(len(dict(result)) == len(result), "duplicate site")
    return result


def ordinal(order):
    token = re.fullmatch(r"Site\(([0-9]+)\)", order)
    require(token, "expected a site intervention")
    return int(token[1])


def outcome(events, i):
    """Only a verified patch can take credit for that action."""
    q = events[i]
    order, chosen, state = q[11], option(q[13]), q[14]
    require(state in ("selected", "no-site", "held", "skipped") and
            (state == "selected") == (chosen is not None), "bad selection state")
    table = offers(q)
    dictionary = dict(table)
    require(chosen is None or dictionary.get(chosen, 0) > 0, "site unavailable")
    eligible = {k: p for k, (p, weight) in enumerate(table) if weight}
    if order.startswith("Site"):
        require(chosen == eligible.get(ordinal(order)) and state in ("selected", "no-site"),
                "wrong site intervention")
    require(q[15].isdigit(), "invalid pricing time")
    stages, proposal, patch = [], None, None
    for e in events[i+1:]:
        require(e[0] in ("W", "P", "V") and e[3] == q[3] and e[10] == q[10],
                "open alignment or mixed intervention")
        if e[0] == "W":
            stages.append(e[11])
            if stages[-1] in ("verified", "limited", "no-return"):
                break
        elif e[0] == "P":
            require(stages == ["search"] and proposal is None and e[11].startswith(
                f"Some(AlignmentProbe {{ module: {chosen},"), "wrong alignment proposal")
            proposal = e
        else:
            require(stages == ["search", "verify"] and proposal is not None
                    and patch is None, "unbound patch")
            patch = e
    else:
        raise ValueError("incomplete observation")
    # This particular contrast requires rail off. A second verification
    # (including a rail success) must never be credited to the first site.
    path = stages[:-1]
    if chosen is None:
        valid = not path and proposal is None
    elif proposal is None:
        valid = path in (["search", "no-displacement"], ["search", "search-limited"])
    elif patch is None:
        valid = len(path) == 2 and path[0] == "search" and path[1] in (
            "patch-held", "patch-invalid", "no-format", "update-unresolved")
    else:
        valid = path == ["search", "verify"]
    require(valid and path.count("verify") == int(patch is not None),
            "incomplete search or patch")
    verified = patch is not None and patch[24].startswith("Some((")
    require(verified == (stages[-1] == "verified"), "wrong observation outcome")
    # 'no-return' after a budgeted decoder call does not certify exhaustive
    # failure. Keep the outcome and leave unobserved completion unknown.
    limited = state == "held" or e[9] == "1" or any(
        s.endswith(("-held", "-limited", "-unresolved")) or s == "limited"
        for s in stages)
    sampled = patch is not None or "no-format" in path or "update-unresolved" in path
    delta = [int(e[k])-int(q[k]) for k in (4, 6, 7, 8)]
    require(min(delta) >= 0, "reversed decision account")
    return dict(order=order, selection=state, site=chosen, stages=stages,
                eligible=[[k, v] for k, v in eligible.items()],
                searched=chosen is not None, proposed=proposal is not None,
                sampled=sampled, verification_started=patch is not None,
                verified=verified if patch is not None and (verified or not limited) else None,
                observed_limit=limited, pricing_script_us=int(q[15]), script_delta=delta)


def compatible(roots, index, left, right):
    a, b = first(left), first(right)
    if a is None or b is None:
        return "unreached" if a == b else "one-sided"
    x, y = left[a], right[b]
    j, k = parent(left, a), parent(right, b)
    if (a != b or j != k or left[:a] != right[:b] or x[:11] != y[:11] or
            x[12] != y[12] or offers(x) != offers(y)):
        return "different-prefix"
    for suffix in ("xy64", "llr", "raw", "nearest", "support", "influence"):
        name = f"{index:06}.{j:04}.{suffix}"
        one, two = ((r / "report" / name).read_bytes() for r in roots)
        require(one == two, "different measured parents")
    return "paired"


def compare(roots, groups, deadline_us):
    require(deadline_us > 0, "bad horizon")
    total = Counter()
    pairs = []
    for index, (x, y) in enumerate(zip(*map(traces, roots), strict=True)):
        k = x[0]["key"]
        require(k == y[0]["key"] and k in groups and x[0]["population"] == y[0]["population"]
                and x[1][3] == y[1][3], "different inputs")
        m = groups[k]
        require(m["parent"] and m["presentation"], "missing provenance")
        link = compatible(roots, index, x[2], y[2])
        total[link] += 1
        def score(arm):
            answer, _, events = arm
            i = first(events)
            if i is not None and events[i][11].startswith("Site"):
                require(all(e[11] == "Current" for e in events[i+1:] if e[0] == "Q"),
                        "intervention after first choice")
            target = answer["population"] == "target"
            hit = answer["hit"] == "1" and answer["wrong"] == "0"
            require(target or not hit, "non-target returned a symbol")
            return dict(frame_success=hit and int(answer["engine_us"]) <= deadline_us if target else None,
                        action=outcome(events, i) if i is not None else None,
                        decisions=sum(e[0] == "Q" for e in events))
        pairs.append(dict(index=index, key=k, parent=m["parent"], presentation=m["presentation"],
                          match=link, base=score(x), variant=score(y)))
    require(len(pairs) == len(groups), "unexpected inputs")
    return dict(clock="scripted", deadline_us=deadline_us, matches=total, pairs=pairs)


def summarize_sites(comparisons):
    """Bound *immediate* verified patches over the baseline's available actions.

    A completed search without displacement did not supply a patch. It
    contributes no positive result and still has no verifier label. A
    different parent, missing arm or interrupted search remains unresolved.
    """
    require(comparisons, "missing interventions")
    first_run = comparisons[0]
    require(all((c["deadline_us"], c["clock"]) == (first_run["deadline_us"], "scripted")
                for c in comparisons), "different replay settings")
    frames = []
    lower = upper = 0
    for group in zip(*(c["pairs"] for c in comparisons), strict=True):
        row = group[0]
        require(all(all(x[k] == row[k] for k in ("index", "key", "parent", "presentation", "base"))
                    for x in group), "different reference decisions")
        base = row["base"]["action"]
        if base is None:
            frames.append(dict(key=row["key"], reached=False))
            continue
        pending = dict(base["eligible"])
        seen = {}
        for x in group:
            if x["match"] != "paired":
                continue
            a = x["variant"]["action"]
            index = ordinal(a["order"])
            require(a["eligible"] == base["eligible"] and index not in seen,
                    "duplicate intervention or different dictionary")
            seen[index] = a
            if a["site"] is not None and (a["verified"] or not a["observed_limit"]):
                require(pending.pop(index, None) == a["site"], "not a candidate")
        hits = [a["site"] for a in seen.values() if a["verified"]]
        lower += bool(hits)
        upper += bool(hits or pending)
        frames.append(dict(key=row["key"], reached=True, eligible=base["eligible"],
                           attempts=[a for a in seen.values() if a["searched"]],
                           verified=hits, unresolved=list(pending.values())))
    return dict(clock="scripted", deadline_us=first_run["deadline_us"],
                reached=sum(x["reached"] for x in frames),
                immediate_lower=lower, immediate_upper=upper, frames=frames)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("variant", type=Path, nargs="+")
    cli.add_argument("--sites", action="store_true", help="summarize ordinal interventions")
    cli.add_argument("--groups", required=True, type=Path)
    cli.add_argument("--deadline-us", required=True, type=int)
    args = cli.parse_args()
    if not args.sites and len(args.variant) != 1:
        cli.error("multiple interventions require --sites")
    labels = read(args.groups)
    results = [compare((args.base, path), labels, args.deadline_us) for path in args.variant]
    print(json.dumps(summarize_sites(results) if args.sites else results[0]))
