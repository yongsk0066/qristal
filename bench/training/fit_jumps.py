"""Joint, D4-canonical jump proposals for the optional lattice policy.

The labels, source and training gate are the ones used by fit_lattice.py.
A leaf predicts a DISTRIBUTION over pairs of integers. The overflow bin is
not a jump. Do not silently assign its samples to the nominal class when
reporting accuracy or calibration. The Rust codec never sees these scores.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

from fit_lattice import observations
from lattice_data import frozen_graphs, FROZEN_TRAIN

# Ordered to make ties reproducible across Python/Rust. Zero is always available.
DELTAS = np.asarray([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
                     (-2, 0), (2, 0), (0, -2), (0, 2),
                     (-1, -1), (1, 1), (-1, 1), (1, -1)], dtype=np.int64)
UNKNOWN = len(DELTAS)
Q = 1024


def project(frame, step):
    """Clipped local proposal. A nearly singular frame gets no residual vote."""
    a, b, c, d = frame.reshape(-1, 4).T
    x, y = step.T
    den = a*d-b*c
    ok = np.abs(den) >= 0.04
    val = np.c_[d*x-b*y, a*y-c*x] / np.where(ok, den, 1.)[:, None]
    return np.where(ok[:, None], np.clip(val, -20., 20.), step)


def canonical(jump, dz):
    swap = ((abs(jump[:, 1]) > abs(jump[:, 0])) |
            ((abs(jump[:, 1]) == abs(jump[:, 0])) & (abs(dz[:, 1]) > abs(dz[:, 0]))))
    axes = np.stack([swap, ~swap], axis=1).astype(int)
    forward = np.where(jump != 0, jump, dz)
    sign = np.where(np.take_along_axis(forward, axes, axis=1) < 0, -1, 1)
    return axes, sign


def features(vertices, edges):
    """All arrays before truth matching. The image and payload are never inputs."""
    i, j, du, dv, w = edges.T
    nominal = np.c_[du, dv]
    z = vertices[:, 2:4]
    dz = z[j] - z[i]
    frames = vertices[:, 4:8].reshape(-1, 2, 2)
    tree = vertices[:, 8:10].astype(np.int64)
    axis, sign = canonical(nominal, dz)

    def orient(v):
        return np.take_along_axis(v, axis, axis=1)*sign

    left, right = frames[i], frames[j]
    lengths = np.bincount(np.r_[i, j], minlength=len(z))
    conflict = (tree[j]-tree[i]!=nominal).any(axis=1)
    rates = np.bincount(np.r_[i[conflict], j[conflict]], minlength=len(z))/np.maximum(lengths, 1)
    # One Jacobi smoothing step on the *measured* local bases. Neither a
    # target lattice nor a neighbor's decoded payload may enter a feature.
    avg = np.empty_like(frames)
    for f in range(2):
        for g in range(2):
            values = frames[:, f, g]
            avg[:, f, g] = np.bincount(np.r_[i, j], weights=np.r_[values[j], values[i]],
                                         minlength=len(z))/np.maximum(1, lengths)
    li = orient(project(left, dz)-nominal)
    ri = orient(project(right, dz)-nominal)
    residual = orient(project(0.5*(left+right), dz)-nominal)
    smooth = orient(project(0.5*(avg[i]+avg[j]), dz)-nominal)
    d = orient(dz-nominal)
    step = orient(nominal)
    trace = orient(tree[j]-tree[i]-nominal)
    area = np.abs(np.linalg.det(frames))
    sq = lambda x: np.sum(x*x, axis=1)
    values = np.column_stack((
        w, step, residual, d, trace, np.minimum(li, ri), np.maximum(li, ri), smooth,
        np.minimum(rates[i], rates[j]), np.maximum(rates[i], rates[j]),
        np.minimum(lengths[i], lengths[j]), np.maximum(lengths[i], lengths[j]),
        np.minimum(area[i],area[j]), np.maximum(area[i],area[j]),
        sq((left-right).reshape(-1,4)), np.sum((li-ri)**2,axis=1), conflict,
    )).astype(np.float32)
    assert values.shape == (len(edges),24)
    return values, axis, sign


def labels(residual, axes, signs):
    target = np.take_along_axis(residual, axes, axis=1)*signs
    label = np.full(len(residual), UNKNOWN, dtype=int)
    for k,v in enumerate(DELTAS):
        label[(target == v).all(axis=1)] = k
    return label


def rows(path):
    base, residual, start, end = observations(path)
    e = np.loadtxt(path, dtype=np.int64, ndmin=2)
    v = np.loadtxt(path.with_suffix(".v"), ndmin=2)
    image = np.loadtxt(path.parent.parent/"gt"/(path.stem+".csv"), delimiter=",")
    dist, idx = cKDTree(image).query(v[:, :2]+0.5, k=2)
    ok = (dist[:,0] < 1.25) & (dist[:,1]-dist[:,0] > 2.5)
    i,j=e[:,:2].T
    keep=ok[i]&ok[j]&(idx[i,0]!=idx[j,0])
    # Freeze features for all observed vertices, then filter labels.
    x,axes,signs = (a[keep] for a in features(v,e))
    assert len(x)==len(residual) and np.array_equal(x[:,0],base[:,0])
    y=labels(residual,axes,signs)
    return dict(base=base,x=x,y=y,axes=axes,signs=signs,residual=residual,start=start,end=end)


def load(directory):
    scenes=[]
    for path in frozen_graphs(directory):
        row = rows(path)
        if len(row['y'])<100 or (row['y']!=0).mean()>=0.4:
            continue
        scenes.append(dict(**row,key=path.stem,family=int(path.stem.split('-')[-1])))
    if len(scenes)!=257 or sum(len(r['x']) for r in scenes)!=1685968:
        raise ValueError("Mismatch in frozen labels or graph screening")
    return scenes


def fit(rows,depth=8,with_real_mass=False):
    # Equal total influence per original scene. Class weighting selects
    # splits, then empirical scene-weighted leaf frequencies replace it.
    x=np.concatenate([r['x'] for r in rows])
    y=np.concatenate([r['y'] for r in rows])
    mass=np.concatenate([np.full(len(r['x']),5000./len(r['x'])) for r in rows])
    # Deterministic stride on common observations. Rare observations
    # remain complete. Use the FULL fold for leaf probability estimation.
    take=(y!=0)|(np.arange(len(x))%8==0)
    tree=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=100,min_weight_fraction_leaf=0.00025,
                                random_state=8142)
    tree.fit(x[take],y[take],sample_weight=mass[take]*np.where(y[take]==0,8.,9.))
    leaf=tree.apply(x)
    counts=np.bincount(leaf*(UNKNOWN+1)+y,weights=mass,
                       minlength=tree.tree_.node_count*(UNKNOWN+1)).reshape(-1,UNKNOWN+1)
    prior=counts.sum(axis=0)/mass.sum()
    # Dirichlet shrinkage, then Hamilton quantization with exact mass.
    posterior=(counts+16*prior)/(counts.sum(axis=1)[:,None]+16)
    exact=posterior*Q
    q=np.floor(exact).astype(int)
    for k in np.flatnonzero(tree.tree_.children_left==-1):
        q[k,np.argsort(q[k]-exact[k],kind='stable')[:Q-q[k].sum()]]+=1
        assert q[k].sum()==Q
    return (tree,q,posterior) if with_real_mass else (tree,q)


def reliability(y,p,w=None):
    w=np.ones(len(p)) if w is None else w
    p=np.clip(p.astype(float),1e-6,1-1e-6)
    outcome=np.asarray(y,dtype=float)
    avg=lambda v:float(np.average(v,weights=w))
    bins=[]
    for k in range(10):
        mask=(p>=k/10)&(p<(k+1)/10)
        if mask.any():
            bins.append([k,int(mask.sum()),float(np.average(p[mask],weights=w[mask])),
                         float(np.average(outcome[mask],weights=w[mask])),float(w[mask].sum()/w.sum())])
    return dict(ap=float(average_precision_score(outcome,p,sample_weight=w)),brier=avg((outcome-p)**2),
                log_loss=avg(-outcome*np.log(p)-(1.-outcome)*np.log(1.-p)),
                ece=sum(abs(b[2]-b[3])*b[4] for b in bins),reliability=bins)


def ranked(q):
    # Nominal hypothesis is always retained. No factorization into
    # independent axis probabilities. Pairs with zero posterior mass
    # are not considered an extra hypothesis.
    order=np.argsort(-q[:,1:UNKNOWN],axis=1,kind='stable')[:,:2]+1
    return np.where(np.take_along_axis(q,order,axis=1)>0,order,0)


def metrics(model,data):
    tree,table=model
    y=[];post=[];top=[];weights=[]
    for s in data:
        q=table[tree.apply(s['x'])]
        y.append(s['y']);post.append(q[:,0])
        top.append(ranked(q));weights.append(np.full(len(q),1./len(q)))
    y=np.concatenate(y);p=1.-np.concatenate(post)/Q
    top=np.concatenate(top);w=np.concatenate(weights)
    base=int(sum(y==0));two=int(sum((y==0)|(y==top[:,0])))
    three=int(sum((y==0)|(y==top[:,0])|(y==top[:,1])))
    return dict(graphs=len(data),edges=len(y),bad=len(y)-base,overflow=int(sum(y==UNKNOWN)),
                top1=base,top2=two,top3=three,micro=reliability(y!=0,p),
                macro=reliability(y!=0,p,w)),(y,p,w)


def emit(model):
    tree,table=model; t=tree.tree_
    leaves=[];nodes=[]
    def fragment(i):
        if t.children_left[i]<0:
            ix=len(leaves); leaves.append(table[i])
            return -1-ix
        j=len(nodes);nodes.append(None)
        a=fragment(t.children_left[i]);b=fragment(t.children_right[i])
        nodes[j]=(t.feature[i],t.threshold[i],a,b)
        return j
    assert fragment(0)==0
    out=['// Generated by bench/training/fit_jumps.py. Do not edit.',
         '// Frozen graph manifest '+FROZEN_TRAIN,
         'pub(super) const DELTA: [[i32; 2]; 13] = [']
    out.extend('    [%s, %s],'%tuple(v) for v in DELTAS)
    out+= ['];','#[rustfmt::skip]',f'const SPLITS: [(usize, f64, i16, i16); {len(nodes)}] = [']
    out.extend(f'    ({k}, {float(t)!r}, {l}, {r}),' for k,t,l,r in nodes)
    out+= ['];','#[rustfmt::skip]',f'const MASS: [[u16; 14]; {len(leaves)}] = [']
    out.extend('    ['+', '.join(map(str,v))+'],' for v in leaves)
    out.append('];')
    out+=['','pub(super) fn posterior(x: &[f32; 24]) -> &\'static [u16; 14] {',
           '    let mut k = 0i16;', '    while k >= 0 {',
           '        let (axis, t, left, right) = SPLITS[k as usize];',
           '        k = if f64::from(x[axis]) <= t { left } else { right };','    }',
           '    &MASS[(-1 - k) as usize]', '}']
    return '\n'.join(out)+'\n'


def reference(directory, model, dest):
    """Little-endian cross-check consumed by Rust's ignored fixture test."""
    import struct
    tree,table=model
    paths=list(frozen_graphs(directory))
    with dest.open('wb') as out:
        out.write(struct.pack('<i',len(paths)))
        for path in paths:
            edges=np.loadtxt(path,dtype=np.int64,ndmin=2)
            vertices=np.loadtxt(path.with_suffix('.v'),ndmin=2)
            f, axes, signs=features(vertices,edges)
            q=table[tree.apply(f)]
            top=ranked(q)
            extra=np.take_along_axis(q,top,axis=1)
            extra[top==0]=0
            mass=np.c_[q[:,0],extra].astype('<u2')
            corrections=DELTAS[top]*signs[:,None,:]
            corrections=np.take_along_axis(corrections,axes[:,None,:],axis=2)
            record=np.c_[mass.view(np.uint8),corrections.astype('i1').reshape(-1,4).view(np.uint8)]
            out.write(struct.pack('<ii',len(vertices),len(edges)))
            out.write(vertices[:,2:10].astype('<f8').tobytes())
            out.write(edges.astype('<i4').tobytes())
            out.write(record.tobytes())


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("train",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--metrics",type=Path,required=True)
    cli.add_argument("--cross",action="store_true")
    cli.add_argument("--reference",type=Path)
    args=cli.parse_args()
    data=load(args.train)
    results={}
    if args.cross:
        all_folds=[]
        for f in range(6):
            train=[s for s in data if s['family']!=f]
            test=[s for s in data if s['family']==f]
            model=fit(train)
            record,p=metrics(model,test)
            all_folds.append(p)
            results[str(f)]=record
            print(f,len(train),len(test),record['top1'],record['top3'],record['micro']['ap'],flush=True)
        y,p,w=(np.concatenate(v) for v in zip(*all_folds))
        results['out_of_template']={'micro':reliability(y!=0,p),'macro':reliability(y!=0,p,w)}
    model=fit(data)
    if args.reference:
        reference(args.train,model,args.reference)
    source=emit(model)
    results['sha256']=sha256(source.encode()).hexdigest()
    results['leaves']=int(model[0].get_n_leaves())
    print("leaves",results['leaves'],results['sha256'],flush=True)
    args.out.write_text(source)
    args.metrics.write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
