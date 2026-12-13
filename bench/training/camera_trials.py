"""One rotated sensor exposure per existing policy parent, only for training.

The 960 parents are the original 'large' and 'cal' sources. Evaluation images
and camera captures never enter this process. Corner truth is used solely to
parameterize the rendering, never passed to the recognizer.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv
import json

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from fit_schedule import load


def simulate(source, corners, seed):
    side = int(np.sqrt(len(corners)))
    rng = np.random.default_rng(seed)
    grid = corners.reshape(side,side,2)
    pitch0 = np.median(np.linalg.norm(np.diff(grid,axis=1),axis=2))
    center = np.mean(grid,axis=(0,1))
    size = int(rng.choice([384,448,512,576,640,704,720,768,896]))
    theta = rng.uniform(-np.pi,np.pi)
    rotation = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    target = rng.uniform(4.9,13.1)
    stretch = rng.uniform(.82,1.13)
    tilt = rng.uniform(-.19,.19,2)
    photometric = rng.uniform(.68,1.42)
    blur = rng.uniform(.18,1.04)
    shift = rng.uniform(.45,.55,2)
    noise = rng.uniform(0.,.026)
    radius = (side-1)*pitch0
    linear = rotation@np.diag([stretch,1.])
    normalized = (corners-center)/radius
    def project(d):
        return d@linear.T/(1.+(d@tilt)[:,None])
    extent = np.max(np.abs(project(normalized)))
    scale = min(target*(side-1),.40*size/extent)
    # Analytic inverse of v=A x/(1+h.x).
    def inverse(v):
        a = v@np.linalg.inv(linear).T
        return a/np.maximum(.1,1.-a@tilt)[...,None]
    tx = project(normalized)*scale+shift*size
    assert np.max(np.abs(inverse((tx-shift*size)/scale)-normalized)) < 1e-9

    y,x = np.mgrid[:size,:size].astype(np.float32)+.5
    # Two-dimensional directional motion integrated at three equally
    # spaced points. Intensity is linearized before the optical filtering.
    move = rng.normal(0., .62, 2)
    plane = (source.astype(np.float32)/255.)**photometric
    background = rng.uniform(.18,.95)
    moire = rng.uniform(0.,.065)
    color = np.full_like(plane,1.)
    yy,xx = np.indices(plane.shape,dtype=np.float32)
    color -= moire*(1.+np.sin(xx*rng.uniform(.75,2.55)+yy*rng.uniform(-.26,.26)))
    plane *= color
    image = np.zeros_like(x)
    pos = np.stack((x,y),axis=-1)-shift*size
    for t in (-1.,0.,1.):
        coords = inverse((pos+move*t)/scale)*radius+center-.5
        image += map_coordinates(plane, [coords[...,1],coords[...,0]],order=1,
                                 mode="constant",cval=background)/3.
    image = gaussian_filter(image,blur)
    lift = rng.uniform(-.18,.12)
    gain = rng.uniform(.67,1.42)
    image = lift+gain*image*(1.+rng.uniform(-.34,.34)*(y/size-.5))
    image += rng.normal(0.,noise,image.shape)
    pixels = np.rint(np.clip(image,0.,1.)*255.).astype(np.uint8)
    return pixels,tx,dict(seed=seed,size=size,angle=theta,pitch=scale/(side-1),
                          stretch=stretch,tilt=tilt.tolist(),gamma=photometric,sigma=blur,
                          move=move.tolist(),gain=gain,shift=shift.tolist(),noise=noise,
                          background=background,moire=moire,lift=lift)


def run(source, directory):
    directory.mkdir(parents=True,exist_ok=False)
    fixtures=directory/"fixtures"
    fixtures.mkdir()
    (directory/"gt").mkdir()
    direct=[r for r in load(Path(__file__).with_name("observation_trials.json.gz"))
            if r["campaign"] in ("large","cal")]
    assert len(direct)==len(set(r["parent"] for r in direct))==960
    with (fixtures/"scenes.tsv").open('w') as labels, (directory/"meta.jsonl").open('w') as meta:
        for i,r in enumerate(direct):
            base=source/r['campaign']
            name=r["key"]
            encoded=(base/"fixtures"/(name+".pgm")).read_bytes()
            if sha256(encoded).hexdigest()!=r["pixels"]:
                raise ValueError(name)
            _,wh,_,body=encoded.split(b'\n',3)
            w,h=map(int,wh.split())
            label=next(line[3] for line in csv.reader((base/"fixtures"/"scenes.tsv").open(),
                                                      delimiter="\t") if line[0]==name)
            assert sha256(label.encode()).hexdigest()==r["label"]
            corners=np.loadtxt(base/"gt"/(name+".csv"),delimiter=",")
            pixels,truth,params=simulate(np.frombuffer(body,dtype='u1').reshape(h,w),
                                         corners,0x51906+i)
            key="ablation-rotate-"+name[9:]
            y,x=pixels.shape
            pgm=f"P5\n{x} {y}\n255\n".encode()+pixels.tobytes()
            (fixtures/(key+".pgm")).write_bytes(pgm)
            np.savetxt(directory/"gt"/(key+".csv"),truth,delimiter=',')
            print(key,"rotate",params['seed'],label,sep='\t',file=labels)
            print(json.dumps(dict(**params,key=key,parent=r["parent"],family=r["family"],
                                  source=r["pixels"],label=r["label"],pixels=sha256(pgm).hexdigest())),
                  file=meta)
            if i%64==0:
                print(i,flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("source",type=Path)
    cli.add_argument("directory",type=Path)
    args=cli.parse_args()
    run(args.source,args.directory)
