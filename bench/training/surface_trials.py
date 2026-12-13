"""Independent training scenes for observing address actions.

These are random invertible image deformations. No claim of SO(3)
foldability is intended. No held-out image or label is used to construct
this cohort. Pixel centers are at (i+.5,j+.5) in the corner coordinates.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import itertools
import json
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter

FAMILIES = ("wedge", "fan", "rail", "swell", "ripple", "shutter")
VERSIONS = (1, 2, 3, 4, 5, 7, 9, 11)
SIZE = len(FAMILIES)*len(VERSIONS)*4*8
KEY = b"qristal/measure/sensor-v1"


def sources():
    codes = itertools.product(range(6), VERSIONS, "LMQH", range(8))
    for i, (condition, version, ecc, mask) in enumerate(codes):
        frame = i.to_bytes(4, 'big')
        seed = int.from_bytes(sha256(KEY+b"/optics/"+frame).digest()[:8], 'big')
        data = sha256(KEY+b"/symbol/"+frame).digest()[:7 if version == 1 else 13]
        yield (i, condition, version, ecc, mask, seed, data)


def render(bits, condition, seed):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    size = int(rng.choice([448, 512, 576, 640, 704, 768]))
    n = len(bits)
    target = u(5., 14.)
    theta = u(-np.pi, np.pi)
    c, s = np.cos(theta), np.sin(theta)
    stretch = u(.76, 1.09)
    a, b = u(-.25, .25, 2)
    offset = u(.465, .535, 2)*size
    phi = u(-np.pi, np.pi)
    knots = []
    # A knot affected by earlier warps is not necessarily straight in
    # the source. A monotone normal component gives an exact inverse.
    def bend(angle, scale, at, shear):
        knots.append([angle, scale, at, shear])
    if condition == 0:
        bend(phi, u(.39, .66), u(-.18, .18), u(-.17, .17))
    if condition == 1:
        for j in range(3):
            bend(phi+j*2*np.pi/3+u(-.28,.28),u(.66,.89),u(-.21,.24),u(-.16,.16))
    if condition == 2:
        for j in (-1, 1):
            bend(phi+(j+1)*np.pi/2, u(.41,.77), u(.07,.31), u(-.13,.13))
    if condition == 3:
        bend(phi, u(.63,.9), u(.02,.33), u(-.2,.2))
    if condition == 5:
        bend(phi, u(.54,.98), u(-.24,.24), u(-.15,.15))
    amplitude = [0.,0.,0.,u(.03,.095),u(.012,.04),u(.022,.085)][condition]
    omega = [0.,0.,0.,u(3.,5.),u(9.,17.),u(2.,6.)][condition]
    phase = u(0.,2*np.pi)
    def warp(x, y, inverse=False):
        # A sinusoidal shear is triangular, so the inverse uses the
        # same row address rather than a fixed-point approximation.
        if inverse and amplitude:
            x = x - amplitude*np.cos(omega*y+phase)
        for angle, scale, d, shear in (reversed(knots) if inverse else knots):
            nx, ny = np.cos(angle), np.sin(angle)
            k = np.maximum(0., nx*x+ny*y-d)
            if inverse:
                k = k/(-scale)
            x, y = (x+((scale-1.)*nx-shear*ny)*k,
                    y+((scale-1.)*ny+shear*nx)*k)
        if amplitude and not inverse:
            x = x + amplitude*np.cos(omega*y+phase)
        return x, y
    def project(x, y):
        x, y = warp(x,y)
        q = 1.+a*x+b*y
        assert q.min()>.32
        return (c*stretch*x-s*y)/q, (s*stretch*x+c*y)/q
    def inverse(x, y):
        u, v = (c*x+s*y)/stretch, c*y-s*x
        q = np.maximum(.18, 1.-a*u-b*v)
        return warp(u/q, v/q, True)
    yy, xx = np.mgrid[:2*n+1,:2*n+1].astype(float)/(2*n)-.5
    px, py = project(xx,yy)
    kx, ky = inverse(px,py)
    err = float(n*np.hypot(kx-xx,ky-yy).max())
    assert err<1e-9
    span = min(target*n, .423*size/max(np.abs(px).max(),np.abs(py).max()))
    truth = np.dstack([span*px,span*py])+offset
    move = rng.normal(size=2)*(u(1.,3.) if condition==5 else u(.02,.77))
    sigma = u(.28,1.13)
    noise = u(.5,6.)
    contrast = u(121.,248.)
    low = u(0.,.7*(255.-contrast))
    shade = u(-.33,.33)
    moire = u(0.,.055)
    background = u(.12,1.)
    gamma = u(.68,1.62)
    gy, gx = np.mgrid[:size,:size].astype(np.float32)+.5
    gray = np.zeros_like(gx)
    # 2x2 pixel integration with stratified exposure samples.
    for j, (dx,dy) in enumerate([(-.25,-.25),(.25,.25),(.25,-.25),(-.25,.25)]):
        t = (j-1.5)/2.
        x,y = inverse((gx+dx+move[0]*t-offset[0])/span,(gy+dy+move[1]*t-offset[1])/span)
        x,y = ((v+.5)*n for v in (x,y))
        ix, iy = x.astype(np.int32).clip(0,n-1), y.astype(np.int32).clip(0,n-1)
        cells = 1.-bits[iy,ix]
        exterior = np.maximum(abs(x-.5*n),abs(y-.5*n))-.5*n
        gray += .25*np.where(exterior>3.,background,np.where(exterior>=0.,1.,cells))
    gray *= (1.-moire+moire*np.cos(gx*u(.7,2.7)+gy*u(-.7,.7)))
    light = gaussian_filter(gray,sigma)**gamma
    gray = low+contrast*light*(1.+shade*(gx/size-.5))
    gray += rng.normal(0.,noise,gray.shape)
    source = np.rint(gray.clip(0.,255.)).astype(np.uint8)
    meta = dict(size=size, angle=theta, tilt=[a,b], stretch=stretch, knots=knots,
                folds=len(knots), sigma=sigma, noise=noise, pitch=span/n,
                gain=contrast/255., black=low, gamma=gamma, shade=shade, moire=moire,
                shear=[amplitude,omega,phase], move=move.tolist(), offset=offset.tolist(),
                background=background, inverse_error_mod=err)
    return source,truth,meta


def run(binary,directory):
    stream = ''.join(f"{v} {e} {m} {raw.hex()}\n" for _,_,v,e,m,_,raw in sources())
    records = subprocess.run([binary],input=stream.encode(),check=True,
                             stdout=subprocess.PIPE).stdout.splitlines()
    assert len(records)==SIZE
    directory.mkdir(parents=True,exist_ok=False)
    fixtures=directory/"fixtures"
    fixtures.mkdir()
    gt=directory/"gt"
    gt.mkdir()
    with (fixtures/"scenes.tsv").open("w") as labels, (directory/"meta.jsonl").open("w") as meta:
        for src,s in zip(sources(),records):
            i,k,v,e,m,seed,raw = src
            key=f"ablation-surface-{i:04}"
            bits=(np.frombuffer(s,np.uint8)-48).reshape(17+4*v,17+4*v)
            assert np.max(bits)==1
            pixels, truth, params=render(bits,k,seed)
            h,w=pixels.shape
            pgm=f"P5\n{w} {h}\n255\n".encode()+pixels.tobytes()
            (fixtures/(key+".pgm")).write_bytes(pgm)
            np.save(gt/(key+".npy"),truth,allow_pickle=False)
            print(key,FAMILIES[k],seed,"hex:"+raw.hex(),sep='\t',file=labels)
            print(json.dumps(dict(**params,key=key,parent="surface/"+key,family=k+7,
                                  seed=seed,version=v,ecc=e,mask=m,
                                  bitmap=sha256(bits.tobytes()).hexdigest(),
                                  label=sha256(raw).hexdigest(),pixels=sha256(pgm).hexdigest())),file=meta)
            if i%64==0:
                print(i,flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("encoder",type=Path)
    cli.add_argument("directory",type=Path)
    args=cli.parse_args()
    run(args.encoder,args.directory)
