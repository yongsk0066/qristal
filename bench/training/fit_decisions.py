"""Source-grouped rollout policy improvement on paired R4 interventions.

At a state s, offer a, then follow the analytical reference on THIS image
for at most two more graphs. Q_ref(s,a) is estimated directly, including
shared graph cost and the first result (including a misdecode). No conditional
independence of outcomes is assumed. A small policy tree maximizes paired
gain. A reference prior regularizes under-supported histories. This is
bounded policy improvement, not the optimal policy of the entire decoder.
"""
from argparse import ArgumentParser
from hashlib import sha256
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json
import math
import revisit

import numpy as np

from decision_replay import (ARMS, BUDGETS, PIN, VIEWS, VIEW_US, load, tables,
                             reference_order, scan)
from fit_jumps import reliability

# The last option is the deployed analytical prior including its cheap
# forest check at low conflict. Open actions are v-first with fallback.
CHOICES = ("A","L","J","TA","TL","TJ","*")
WINDOWS = (9000,12000,16000,22000,28000,34000,39000)


def past_features(history):
    graph = [r[1] for r in history if r[1] is not None]
    seen = [r[2] for r in history if r[2] is not None]
    return [len(history), *(float(any(r[0]==v for r in history)) for v in VIEWS),
            min((z[5] for z in graph),default=-1.),
            max((r.support for r in seen),default=-2.),
            max((r.origin for r in seen),default=-2.),
            max((r.evidence for r in seen),default=0.),
            len(graph)]


def open_x(x, remaining, history):
    return [*x, remaining, *past_features(history)]


def solve_x(x,z,remaining,history):
    return [*x, remaining, *past_features(history), *z]


def empirical(x, z, remaining, history):
    return ARMS.index("TA" if z[5] <= .125 else "A")


def rollout(views, order, available, length, observed, plan=None):
    """Return on-time exact, alert, charged us, terminal, information proxy.

    'terminal' includes a measured no-hit at the horizon. A timeout means
    no measured outcome after that prefix, not a negative example for a
    per-solver acceptance classifier. Do not charge a current graph twice.
    """
    cost = 0
    answer = 0
    evidence = 0.
    taken = set(observed)
    for v in order:
        g = views[v]
        if g["key"] in taken:
            continue
        if plan is None and taken and VIEW_US[VIEWS.index(v)] > available-cost:
            continue
        if len(taken) >= 3 or length == 0:
            break
        taken.add(g["key"])
        length -= 1
        if plan is None:
            cost += g["us"]
        if cost > available:
            break
        if "z" not in g:
            continue
        arm = g["ref"][0] if plan in (None, "*") else ARMS.index(
            revisit.primary(plan, g["z"]))
        r = g["trials"][arm]
        cost += r.us
        plan = None
        if cost > available:
            break
        evidence = max(evidence, r.evidence*max(0.,r.support))
        answer = r.outcome
        if answer:
            break
    return (float(answer==1), float(answer<0), min(cost,available)/available,
            float(cost<=available), min(evidence,1.))


def conditioned(first, x, remaining, history):
    """The same minimax directional sampling prior as live R4."""
    if history or first == "*":
        return first
    w = [float(np.float32(k)) for k in x[:4]]
    ref = reference_order(w, remaining)[0]
    if ref == "M":
        return "D" if first == "D" and remaining >= 17000 else "M"
    if remaining < 17000:
        return first
    if first in "NR":
        if ref == "C":
            cos,u,v = (np.float32(x[i]) for i in (8,15,16))
            area = u*v*np.sqrt(max(np.float32(0), np.float32(1) - cos*cos))
            if area*np.float32(3) >= 2500:
                return "C"
        return first
    if w[0]*w[2] <= 0:
        return first
    d = (11.,13.,15.)["CMD".index(first)]
    squared = (d*w[3])**2/(w[0]*w[2])
    return "D" if squared>13*15 else "M" if squared>11*13 else "C"


def add_retries(g, start, r, after, history, views, used, x):
    """Three alternatives after a measured miss. No current graph cost left."""
    t = after-r.us
    if t<2000 or r.outcome:
        return None
    a = start[-1]
    if not any((start+p) in g["extras"] for p in revisit.peers(a)):
        return None
    seen = used|{g["key"]}
    def future(time):
        suffix = reference_order(x,time)+VIEWS
        return rollout(views,suffix,time,3-len(seen),seen)
    design = revisit.features(g["z"], t, history, a, r)
    outcomes = [revisit.value(t, g["extras"].get(start+b),future) for b in revisit.peers(a)]
    outcomes.append(future(t))
    outcomes.append(outcomes[revisit.prior(a,r.support)])
    if r.support >= .75:
        # At this state the deployment guard always selects the peer prior.
        # All requests have the same result after projection.
        outcomes = [outcomes[-1]]*len(outcomes)
    return design, outcomes


def examples(data, rows, kind):
    """Use only the prefix known to the runtime for each training input.

    Reference trajectories and alternative initial views produce explicit
    failure histories. Repeated budgets and siblings split the same source
    weight. Later actions and alternative histories occur only as targets.
    """
    ids, design, target = [], [], []
    for i,x,views in data:
        for t in WINDOWS:
            order = reference_order(x,t)
            def step(prefix, history, remaining, prior):
                if remaining < 850:
                    return
                used = {views[v]["key"] for v in prefix}
                suffix = "".join(v for v in order+VIEWS if views[v]["key"] not in used)
                choices = "".join(v for v in dict.fromkeys(suffix)
                                  if not used or VIEW_US[VIEWS.index(v)] <= remaining)
                if not choices:
                    return
                if kind == "open":
                    candidates = []
                    for v in VIEWS+"*":
                        v = conditioned(v, x, remaining, history)
                        choice = v if v in choices else choices[0]
                        candidates.append(rollout(views,choice+suffix,remaining,3-len(used),used))
                    ids.append(i)
                    design.append(open_x(x,remaining,history))
                    target.append(candidates)
                # Enumerate the five possible starting observations and
                # conditional failures. A second failure follows ref only.
                for v in (choices if not used else choices[:1]):
                    g = views[v]
                    after = remaining-g["us"]
                    if after <= 0:
                        continue
                    if "z" not in g:
                        if len(used)<2:
                            step(prefix+v,history+[(v,None,None)],after,prior)
                        continue
                    if kind == "solve":
                        ids.append(i)
                        design.append(solve_x(x,g["z"],after,history))
                        target.append([rollout(views,v+suffix,after,3-len(used),used,arm)
                                       for arm in CHOICES])
                    if kind=="retry":
                        for index in g["ref"]:
                            start = revisit.primary(ARMS[index],g["z"])
                            r = g["trials"][ARMS.index(start)]
                            state = add_retries(g,start,r,after,history,views,used,x)
                            if state is not None:
                                ids.append(i)
                                design.append(state[0])
                                target.append(state[1])
                    if len(used)<2:
                        # One deterministic, label-independent rotation
                        # samples alternate failed solvers, keeping the
                        # rollout prior fixed for the remaining suffix.
                        r = g["trials"][g["ref"][prior]]
                        if not r.outcome and r.us<after:
                            step(prefix+v, history+[(v,g["z"],r)],after-r.us,prior)
            step("",[],t,(i+WINDOWS.index(t))%3)
    parent = Counter(row["parent"] for row in rows)
    exposures = Counter(ids)
    factors = [1./(parent[rows[i]["parent"]]*exposures[i]) for i in ids]
    return (np.asarray(design,dtype=np.float32),np.asarray(target),
            np.asarray(factors),np.asarray([rows[i]["family"] for i in ids]),
            np.asarray(ids))


def utility(y):
    # Survival at the deadline and opportunity cost are distinct.
    # The information proxy only breaks ties. It is not k_code.
    return y[...,0]-64.*y[...,1]-.085*y[...,2]+.004*y[...,3]+.002*y[...,4]


@dataclass
class Leaf:
    best: int
    probability: float
    finish: float
    avg: float
    n: int
    gains: list


class Tree:
    def __init__(self, depth=4, min_support=24., prior=.43):
        self.depth = depth
        self.min_support = min_support
        self.prior = prior
        self.nodes = []

    def predict(self, x):
        index = 0
        while True:
            node = self.nodes[index]
            if isinstance(node, Leaf):
                return node
            k, split, left, right = node
            index = left if float(np.float32(x[k])) <= split else right

    def fit(self, x,y,w,parent):
        advantage = utility(y)
        advantage -= advantage[:,-1:]
        weighted = advantage*w[:,None]
        # Ties and small gains belong to the reference. Penalize
        # opening an extra leaf and departing from the reference.
        def score(g):
            return np.maximum(np.max(g[...,:-1],axis=-1)-self.prior,0.)
        def grow(index,depth):
            slot = len(self.nodes)
            self.nodes.append(None)
            z = weighted[index]
            total = z.sum(axis=0)
            best_gain = score(total)
            cut = None
            if depth and w[index].sum() >= 2*self.min_support:
                for k in range(x.shape[1]):
                    values = x[index,k]
                    unique = np.unique(values)
                    if len(unique) < 2:
                        continue
                    if len(unique) > 31:
                        # No outcomes or test families inform split points.
                        borders = np.unique(np.quantile(values, np.arange(1,25)/25))
                    else:
                        borders = .5*(unique[:-1].astype(float)+unique[1:])
                    if not len(borders):
                        continue
                    group = np.searchsorted(borders,values,side="left")
                    size = len(borders)+1
                    mass = np.bincount(group,weights=w[index],minlength=size).cumsum()[:-1]
                    eligible = (mass>=self.min_support)&(w[index].sum()-mass>=self.min_support)
                    if not eligible.any():
                        continue
                    left = np.stack([np.bincount(group,weights=a,minlength=size)
                                     for a in z.T],axis=1).cumsum(axis=0)[:-1]
                    gains = score(left)+score(total-left) - self.prior
                    gains[~eligible] = -np.inf
                    j = int(np.argmax(gains))
                    if gains[j] > best_gain+1e-8:
                        best_gain = gains[j]
                        cut = (k,float(borders[j]))
            if cut is not None:
                k,threshold = cut
                take = x[index,k].astype(float)<=threshold
                a = grow(index[take],depth-1)
                b = grow(index[~take],depth-1)
                self.nodes[slot] = (k,threshold,a,b)
            else:
                best = int(np.argmax(total)) if score(total)>0 else len(total)-1
                mass = w[index].sum()
                avg = (y[index,best]*w[index,None]).sum(axis=0)/mass
                self.nodes[slot] = Leaf(best,(avg[0]*mass+.5)/(mass+1.),
                                        (avg[3]*mass+.5)/(mass+1.),avg[2],
                                        len(set(parent[index])),(total/mass).tolist())
            return slot
        grow(np.arange(len(w)),self.depth)
        return self


def strategy(views, solves):
    def ranking(x,remaining,history):
        item = views.predict(open_x(x,remaining,history))
        order = reference_order(x,remaining)+VIEWS
        first = conditioned((VIEWS+"*")[item.best],x,remaining,history)
        return "".join(dict.fromkeys(("" if first=="*" else first)+order))

    def pick(x,z,remaining,history):
        action = CHOICES[solves.predict(solve_x(x,z,remaining,history)).best]
        if action == "*":
            return empirical(x,z,remaining,history)
        return ARMS.index(revisit.primary(action,z))
    return ranking,pick


def evaluate(entries,fold,rows,forests):
    v, p = strategy(*forests[:2])
    scores = {}
    for t in BUDGETS:
        upper = sum(min(g["oracle"] for g in d.values()) <= t for _,_,d in entries)
        scores[t] = {"upper":upper}
        def retry(x):
            return 3 if x[15] >= .75 else forests[2].predict(x).best
        for key,action,view,post in (
                ("analytic",0,None,None),("edge",1,None,None),("jumps",2,None,None),
                ("views",0,v,None),("solves",p,None,None),("combined",p,v,None),
                ("strong",p,v,"strong"),("conditional",p,v,retry)):
            records = scan(entries,t,action,view,post)
            scores[t][key] = [sum(r[1]==1 for r in records),
                              sum(r[1]==-1 for r in records),
                              sum(r[3] for r in records),
                              sum(r[2] for r in records)]
    return scores



def emit(model, pin=PIN, names=("OPEN","ADDRESS","REVISIT")):
    source = [
        "// Generated by bench/training/fit_decisions.py. Do not edit.",
        "// Action record SHA-256 "+pin,
        "use super::{Branch, Choice};",
    ]
    for name,tree in zip(names,model,strict=True):
        source += ['','#[rustfmt::skip]',f'pub(super) const {name}: [Branch; {len(tree.nodes)}] = [']
        for node in tree.nodes:
            if isinstance(node, Leaf):
                fmt = (node.best,round(node.probability*10000),round(node.finish*10000),
                       round(node.avg*10000),node.n)
                source.append('    Branch::Take(Choice::new(%d, %d, %d, %d, %d)),'%fmt)
            else:
                k,m,l,r=node
                source.append(f'    Branch::Test({k}, {m!r}, {l}, {r}),')
        source.append('];')
    return '\n'.join(source)+'\n'


def fit(table, train, rows, settings):
    x,y,w,_,ids=table
    parents=np.array([r["parent"] for r in rows])
    return Tree(**settings).fit(x[train],y[train],w[train],parents[ids[train]])


def experiment(rows, entries, tables_, settings, *, fold_models=None):
    results={}
    # Every score in 'calibration' refers to a reference continuation
    # after the one recommended action, not the on-device success rate.
    calibration={"open":[],"solve":[],"retry":[]}
    for f in sorted({r["family"] for r in rows}):
        models=[]
        for kind, table in zip(calibration,tables_):
            x,y,w,family,_=table
            model=fit(table,family!=f,rows,settings)
            models.append(model)
            sample=family==f
            leaves=[model.predict(row) for row in x[sample]]
            idx=[leaf.best for leaf in leaves]
            taken=y[sample][np.arange(len(leaves)),idx]
            calibration[kind].append(np.c_[taken[:,0], [s.probability for s in leaves],
                                           taken[:,3], [s.finish for s in leaves],w[sample]])
        chunk=[r for r in entries if rows[r[0]]["family"]==f]
        if fold_models is not None:
            fold_models[f]=models
        results[f]=evaluate(chunk,f,rows,models)
        print("family",f,"trees",[len(m.nodes) for m in models],
              [(t,results[f][t]["analytic"][0],results[f][t]["combined"][0]) for t in BUDGETS],flush=True)
    total={}
    for t in BUDGETS:
        total[t]={}
        for key in results[1][t]:
            score=np.sum([r[t][key] for r in results.values()],axis=0)
            total[t][key]=score.tolist()
        print("out-of-template",t,total[t],flush=True)
    scores={}
    for kind,points in calibration.items():
        y,p,done,c,w=np.concatenate(points).T
        scores[kind]=dict(correct=reliability(y,p,w),terminal=reliability(done,c,w))
    return dict(conditions=settings, by_family=results, total=total, calibration=scores)


def main():
    cli=ArgumentParser()
    cli.add_argument("directory",type=Path)
    cli.add_argument("--cross",action="store_true")
    cli.add_argument("--observation",default="historical",
                     choices=("historical","angular","reciprocal","phase"),
                     help="The historical action archive or a paired measurement")
    cli.add_argument("--paired", action="store_true",
                     help="Fit and cross-evaluate the post-miss action in the same phase folds")
    cli.add_argument("--depth",type=int,default=4)
    cli.add_argument("--support",type=float,default=14.)
    cli.add_argument("--prior",type=float,default=.21)
    args=cli.parse_args()
    if args.paired and (not args.cross or args.observation != "phase"):
        cli.error("--paired requires --observation phase --cross")
    directory=args.directory
    directory.mkdir(exist_ok=True,parents=True)
    settings=dict(depth=args.depth,min_support=args.support,prior=args.prior)
    if args.observation == "historical":
        rows, pin = load(), PIN
    else:
        import transport_trials
        rows = transport_trials.project(transport_trials.load(), args.observation)
        pin = transport_trials.PIN + " (" + args.observation + ")"
    entries=tables(rows,with_extras=True)
    training=[]
    for kind in ("open","solve","retry"):
        table=examples(entries,rows,kind)
        print(kind,table[0].shape,table[2].sum(),flush=True)
        training.append(table)
    folds={} if args.paired else None
    if args.cross:
        results=experiment(rows,entries,training,settings,fold_models=folds)
    else:
        results={"conditions":settings}
    models=[fit(d,np.ones(len(d[2]),dtype=bool),rows,settings) for d in training]
    source=emit(models,pin)
    (directory/"trained_decisions.rs").write_text(source)
    results["observation"]=args.observation
    results["source"]=pin
    results['sha256']=sha256(source.encode()).hexdigest()
    print("node counts",[len(m.nodes) for m in models],results['sha256'],flush=True)
    results['deployment_fit']=evaluate(entries,0,rows,models)
    (directory/"decisions.json").write_text(json.dumps(results,indent=2)+'\n')

    if args.paired:
        # Keep only the cross-fitted decision trees and discard the feature
        # matrices before building the second-stage alternatives.
        del entries, rows, training, table
        import fit_transport
        fit_transport.run(transport_trials.load(), transport_trials.PIN, directory,
                          folds=folds, depth=args.depth, support=args.support, prior=args.prior)


if __name__=="__main__":
    main()
