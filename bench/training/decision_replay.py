"""Paired finite-budget counterfactual for qristal's conditional R4 policy.

An action includes a graph, one or more address solves, and the reads from
those solves. Costs are prefix costs. Stop on the first result including a
wrong answer, never count a censored operation as a measured miss. Suffixes
are evaluated on the same source exposure as their prefix.
"""
from collections import Counter
from dataclasses import dataclass, field
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from action_trials import EXPOSURES, PARENTS, validate, VIEWS
import revisit

PIN = "a35e3a0ee29a1712a34b753cc8477cbe18c08a46cffe5d5f6da57b595d248133"
VIEW_US = (6000, 6500, 6000, 9000, 9000)
ARMS = ("A","L","J","TA","TL","TJ","AL","AJ","LA","LJ","JA","JL")
BUDGETS = (12_000, 22_000, 34_000)


def load(path=None):
    raw = gzip.decompress((path or Path(__file__).with_name("action_trials.json.gz")).read_bytes())
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("Unexpected intervention cohort")
    rows = json.loads(raw)
    if len(rows) != EXPOSURES or validate(rows) != PARENTS:
        raise ValueError("Missing parent or exposure")
    return rows


def reference_order(x, time):
    small, medium, large = x[:3]
    scarce = time < 17000
    if small < 43:
        if small < .72*medium and medium >= .88*large:
            return "MCD" if scarce else "MDC"
        return "CMD" if scarce else "CRM"
    if scarce:
        return "RCM"
    if small < .70*large and x[3] < 77.:
        return "CRN" if time < 28000 else "CRD"
    return "RCD"


def pose_features(pose):
    _, _, version, mean = pose[:4]
    a, b, c = (pose[k:k+6] for k in range(4,22,6))
    widths = sorted(f[2] for f in (a,b,c))
    x, y = b[0]-a[0], b[1]-a[1]
    z, t = c[0]-a[0], c[1]-a[1]
    u, v = max(float(np.hypot(x,y)),1.), max(float(np.hypot(z,t)),1.)
    return widths + [
        mean, widths[0]/widths[1], widths[1]/widths[2],
        widths[0]/widths[2], a[2]/widths[2], abs(x*z+y*t)/(u*v),
        min(u,v)/max(u,v), 17.+4.*version, min(f[3] for f in (a,b,c)),
        sum(f[4] for f in (a,b,c)), sum(f[5] for f in (a,b,c)),
        abs(x*t-z*y)/max(u,v)/max(1.,4.*version+10.),
        u/max(mean/7.,1.), v/max(mean/7.,1.)
    ]


def graph_features(view, obs):
    n, sites, edges = obs["n"], obs["sites"], obs["edges"]
    return [
        VIEWS.index(view), n, obs["pitch"], sites, edges,
        obs["conflicts"]/max(1,edges), edges/max(sites,1),
        sites/(n+1)**2, obs["components"]/max(1,sites),
        obs["us"], obs["prepare_us"], obs["sites_us"]
    ]


@dataclass(slots=True)
class Result:
    us: int
    outcome: int
    support: float = -2.
    origin: float = -2.
    evidence: float = 0.
    last: str = ""
    # Execution accounting only. Do not change the canonical training
    # state / weights when equivalent prefixes take different paths.
    reads: int = field(default=0, compare=False)


def intervention(obs, chain, *, rescue=.70, sparse=.70, follow=.75):
    """The observation cost is charged outside, once per graph.

    The second solve after a non-tree read is contingent on evidence.
    A branch with no observation has no score. Distinct address fields
    can share a grid. The key is a diagnostic proxy in this offline model.
    Runtime coalescing uses exact array equality.
    """
    r = Result(0, 0)
    seen = {}
    for i, a in enumerate(chain):
        if i and chain[0] != "T" and r.support < follow:
            break
        s = obs["solves"].get(a)
        if not s:
            continue
        r.us += s["us"]
        r.last = a
        if s["paired"] and min(s["anchor"],s["vote"]) > -2.:
            r.origin = max(r.origin, abs(s["anchor"]-s["vote"]))
        parent_score = -2.
        for key in ("00","01"):
            if key == "01" and parent_score < sparse:
                break
            item = s["reads"].get(key)
            if item is None:
                break
            if len(item) == 1:
                r.us += item[0]
                break
            _, n, rows, _, signal, mass, sample, fast, deep, short, full, fingerprint, z = item
            if a == "T" and rows < 28:
                break
            if (n,fingerprint) in seen:
                parent_score = seen[n,fingerprint]
                continue
            parent_score = signal/mass if mass > 0 else -2.
            seen[n,fingerprint] = parent_score
            r.support = max(r.support, parent_score)
            r.evidence = max(r.evidence, z/max(1,(n+1)**2))
            exhaustive = parent_score >= rescue
            r.reads += 1
            r.us += sample + (deep if exhaustive else fast)
            r.outcome = full if exhaustive else short
            if r.outcome:
                return r
    return r


def canonical(obs, name):
    if obs["conflicts"] <= obs["edges"]//8:
        return "T"+name
    return name if name == "A" else name+"A"


def oracle(obs):
    """Perfect choice of a single available address, origin and verifier.
    Does not know an unobserved address. Sparse and alternate reads still
    owe the solve cost. This bound may skip an earlier costly primary read.
    """
    return min((s["us"] + item[6] + item[7+i]
                for s in obs["solves"].values() if s
                for item in s["reads"].values() if len(item)==13
                for i in (0,1) if item[9+i] == 1), default=10**9)


def tables(rows, *, with_extras=False, **kw):
    entries = []
    for i, row in enumerate(rows):
        if row["pose"] is None:
            continue
        x = pose_features(row["pose"])
        views, keys = {}, {}
        for v in VIEWS:
            g = row["views"][v]
            if g["phase"] == 4:
                # Alias the acquisition only for detail views with matching
                # acquired sites and the same graph statistics.
                key = (g["id"],g["n"],g["sites"],g["conflicts"],g["edges"]) if v in "CMD" else v
                entry = dict(key=keys.setdefault(key,v), us=g["us"], z=graph_features(v,g),
                             oracle=g["us"]+oracle(g),
                             ref=[ARMS.index(canonical(g,a)) for a in "ALJ"],
                             trials=[intervention(g,c,**kw) for c in ARMS])
                if with_extras:
                    entry["extras"] = revisit.augment(g, intervention)
            else:
                entry = dict(key=v,us=g["us"],oracle=10**9)
            views[v]=entry
        entries.append((i,x,views))
    return entries


def scan(entries, budget, pick, rank=None, retry=None, alternate=None):
    """Replay only observable prefixes. Pick can inspect current z, x and past.
    Graph and address choices never receive the untried outcomes as inputs.
    """
    outcomes = []
    for i, x, views in entries:
        done = set()
        time = budget
        history = []
        path = []
        code = 0
        for _ in range(3):
            order = rank(x, time, history) if rank else reference_order(x,budget)
            v = next((k for k in order if views[k]["key"] not in done and
                     (not done or VIEW_US[VIEWS.index(k)] <= time)), None)
            if v is None:
                break
            g = views[v]
            done.add(g["key"])
            time -= g["us"]
            path.append(v)
            if time <= 0:
                break
            if "z" not in g:
                history.append((v, None, None))
                continue
            k = g["ref"][pick] if isinstance(pick, int) else pick(x,g["z"],time,history)
            r = g["trials"][k] if retry is None else revisit.revisit(
                g, ARMS[k], time, history, retry, ARMS)
            time -= r.us
            if time < 0:
                break
            code = r.outcome
            if code or time == 0:
                break
            # Do not charge detection twice. An alternate has no effect
            # on the open-view history except through the remaining time.
            if alternate is not None and not history:
                cost, result = alternate(i, v, x, g["z"], time, r)
                time -= cost
                if time < 0:
                    break
                code = result
                if code or time == 0:
                    break
            history.append((v,g["z"],r))
        outcomes.append((i,code,budget-max(time,0),time<0,"".join(path)))
    return outcomes


if __name__ == "__main__":
    samples = load()
    entries = tables(samples)
    print(len(samples),len(entries),"poses",sum("z" in g for _,_,d in entries for g in d.values()),"graphs")
    for t in BUDGETS:
        print(t, "isolated upper",sum(min(g["oracle"] for g in d.values()) <= t for _,_,d in entries))
        for k in range(-3,len(ARMS)):
            fn = k + 3 if k < 0 else lambda *_: k
            y = scan(entries,t,fn)
            print(t, ("base-"+"ALJ"[k]) if k<0 else ARMS[k],
                  Counter(r[1] for r in y), sum(r[3] for r in y),
                  int(np.mean([r[2] for r in y])))
