"""Cost of a second address hypothesis after an observed failed read.

The alternatives share the same acquired graph and often the very same
calibration or mesh. No product of per-action success probabilities is
used. Future views in the counterfactual use the analytical reference on
this source, with the spent acquisition and read removed from the budget.
"""
from dataclasses import replace


def peers(first):
    """Keep a deterministic residual dictionary regardless of solver order."""
    return {"A": "LJ", "L": "AJ", "J": "AL"}[first]


def features(z, remaining, history, first, read):
    # All inputs have been measured on the deployment path by this point.
    return [*z, min(remaining, 39000), len(history),
            "ALJ".index(first), read.support, read.origin, read.evidence, read.us]


def prior(a, support):
    # A peer adds a genuinely different law on the same graph. The weak
    # alternative is to return to the outer acquisition policy immediately.
    return int(a == "A") if support >= .75 else 2


def primary(arm, z):
    # A forest remains mandatory when a conflict-free graph has no
    # relaxed solution. Do not manufacture a failed solve in this case.
    start = arm[:2] if arm.startswith("T") else arm[0]
    return "T"+start if len(start) == 1 and start != "J" and z[5] == 0. else start


def augment(raw, trial):
    """Store incremental time only, charged after an observed first miss."""
    extras = {}
    for start in ("A","L","J","TA","TL","TJ"):
        a = start[-1]
        if raw["solves"][a] is None:
            continue
        before = trial(raw, start)
        if before.outcome:
            continue
        for b in peers(a):
            if raw["solves"][b] is None:
                continue
            after = trial(raw, start+b, follow=-3.)
            assert after.us >= before.us
            extras[start+b] = replace(after, us=after.us-before.us)
    return extras


def value(remaining, extra, future):
    """Normalized reference return from a measured failure state."""
    if extra is None:
        return future(remaining)
    if extra.us > remaining:
        return (0.,0.,1.,0.,0.)
    cost = extra.us/remaining
    info = min(1.,extra.evidence*max(0.,extra.support))
    if extra.outcome or extra.us == remaining:
        return (float(extra.outcome == 1),float(extra.outcome < 0),cost,1.,info)
    yes, wrong, suffix, finish, gain = future(remaining-extra.us)
    return (yes, wrong, cost+(1.-cost)*suffix, finish, max(info,gain))


def revisit(g, arm, remaining, history, policy, arms):
    """Use an actually observed prefix, without seeing the peer outcome."""
    z = g["z"]
    start = primary(arm,z)
    r = g["trials"][arms.index(start)]
    if r.outcome or remaining-r.us < 2000 or not g.get("extras"):
        return r
    a = start[-1]
    candidates = peers(a)
    if callable(policy):
        decision = policy(features(z, remaining-r.us, history, a, r))
    elif policy == "strong":
        decision = 3
    else:
        raise ValueError("Unknown continuation")
    if decision == 3:
        decision = prior(a, r.support)
    if decision == 2:
        return r
    delta = g["extras"].get(start+candidates[decision])
    return r if delta is None else replace(delta, us=r.us+delta.us)
