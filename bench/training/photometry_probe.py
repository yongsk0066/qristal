#!/usr/bin/env python3
"""Generate grouped *evaluation* controls. No decode result or model is an input.

Requires qrcodegen 1.8.0, numpy and opencv-python-headless. The observation
label is the original byte payload, not the altered matrix. Source bit indices
are recovered by probing the encoder, never by calling the reader's tables.
Do not split a parent across training, selection and validation partitions.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from qrcodegen import QrCode, QrSegment

ECC = [QrCode.Ecc.LOW, QrCode.Ecc.MEDIUM, QrCode.Ecc.QUARTILE, QrCode.Ecc.HIGH]
CONDITIONS = ("clean", "bright", "weak", "clipped", "decoy")


class Instrumented(QrCode):
    """Probe isolated basis bit planes through the encoder's placement."""
    def _draw_codewords(self, data: bytes) -> None:
        bits = len(data) * 8
        ids = np.zeros((self._size, self._size), dtype=np.int32)
        for shift in range(bits.bit_length()):
            plane = ((np.arange(1, bits + 1) >> shift) & 1).astype(np.uint8)
            super()._draw_codewords(np.packbits(plane).tobytes())
            ids |= np.array(self._modules, dtype=np.int32) << shift
        ids[np.array(self._isfunction)] = 0
        assert np.array_equal(np.sort(ids[ids != 0]), np.arange(1, bits + 1))
        self.placement = ids - 1
        super()._draw_codewords(data)


def symbol(payload: bytes, version: int, ec: int, mask: int):
    data = [QrSegment.make_bytes(payload)]
    reference = QrCode.encode_segments(data, ECC[ec], version, version, mask, False)
    # The library exposes the final matrix and not the pre-ECC bytes.
    # An arbitrary input with identical layout suffices for the mapping.
    size = QrCode._get_num_data_codewords(version, ECC[ec])
    layout = Instrumented(version, ECC[ec], bytes(size), mask)
    m = np.array(reference._modules, dtype=bool)
    return m, layout.placement


def choose_spots(m, addresses, v, ec, rng):
    count = (int(addresses.max())+1)//8
    k = QrCode._NUM_ERROR_CORRECTION_BLOCKS[ec][v]
    r = QrCode._ECC_CODEWORDS_PER_BLOCK[ec][v]
    short = k - count % k
    main = count//k - r
    # In the last data round, only the long blocks contribute a symbol.
    owners = list(range(k))*main + list(range(short, k)) + list(range(k))*r
    assert len(owners) == count
    ids = np.flatnonzero((m & (addresses >= 0)).ravel())
    pos = [[] for _ in owners]
    for idx in ids:
        pos[addresses.flat[idx]//8].append(idx)
    spots = np.zeros_like(m)
    selected = []
    for block in range(k):
        symbols = [i for i, b in enumerate(owners) if b == block and pos[i]]
        # More distinct symbols than half the parity length, fewer altered
        # bits than the binary dimension of the parity checks.
        errors = min(len(symbols), int(round(1.10*r)))
        assert errors > r//2
        for j in rng.choice(symbols, errors, replace=False):
            loc = rng.choice(pos[j])
            spots.flat[loc] = True
            selected.append((int(loc), block, int(j)))
    return spots, selected


def scene(m, spots, addresses, mode, seed, side):
    rng = np.random.default_rng(seed)
    pitch = 12
    flips = spots if mode not in ("clean", "decoy") else np.zeros_like(m)
    pattern = m & ~flips
    decoy = rng.permutation(m[addresses >= 0])
    if mode == "decoy":
        pattern[addresses >= 0] = decoy
    # Bright and weak preserve optical information. Clipped removes the
    # extra contrast entirely, so an altered cell is an ordinary white.
    delta = {"bright": 9., "weak": 3.}.get(mode, 0.)
    light = rng.uniform(155, 210)
    dark = rng.uniform(12, 45)
    surface = np.where(pattern, dark, light) + delta * flips
    tex = np.pad(surface, 4, constant_values=light).astype("f")
    tex = np.repeat(np.repeat(tex, pitch, 0), pitch, 1)
    w = tex.shape[0]
    box = np.array([[0,0], [1,0], [1,1], [0,1]], dtype="f")
    angle = rng.uniform(-.2,.2)
    R = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    quad = (.5 + (box-.5)@R*rng.uniform(.68,.81) + rng.uniform(-.038,.038,(4,2))) * side
    H = cv2.getPerspectiveTransform(box*w-.5, quad.astype("f"))
    img = cv2.warpPerspective(tex, H, (side, side), flags=cv2.INTER_LINEAR,
                              borderValue=light)
    img = cv2.GaussianBlur(img, (0,0), rng.uniform(.7, 1.4))
    x = np.linspace(-1,1,side)
    y = x[:,None]
    lightfield = 1 + rng.uniform(-.08,.08)*x + rng.uniform(-.08,.08)*y
    lightfield -= .055*(x*x+y*y)+.02*x*y
    img = img*lightfield + rng.normal(0., rng.uniform(.6, 1.8), img.shape)
    return np.clip(np.rint(img),0,255).astype("u1"), H


def generate(dest: Path, seed: int, versions: list[int], side: int):
    cv2.setNumThreads(1)
    dest.mkdir(parents=True, exist_ok=False)
    labels = []
    provenance = []
    with (dest/'images.gray8').open("xb") as data:
        for v in versions:
            for ec in range(4):
                for mask in range(8):
                    key = f"{seed}-{v}-{ec}-{mask}"
                    value = int(hashlib.sha256(key.encode()).hexdigest()[:16],16)
                    rng = np.random.default_rng(value)
                    payload = hashlib.sha256(f"optical-{key}".encode()).digest()[:min(v*3+3,24)]
                    m, addr = symbol(payload,v,ec,mask)
                    spots, changed = choose_spots(m,addr,v,ec,rng)
                    for mode in CONDITIONS:
                        img,H = scene(m,spots,addr,mode,value,side)
                        label = "-" if mode=="decoy" else payload.hex()
                        fields = (f"{mode}/{key}",data.tell(),label)
                        labels.append(f"{fields[0]}\timages.gray8\t{fields[1]}\t{side}\t{side}\t{label}\n")
                        provenance.append(dict(parent=key, observation=fields[0], version=v,
                            ec="LMQH"[ec], mask=mask, perturbation=mode,
                            changed=changed if mode not in ("clean","decoy") else [],
                            transform=H.tolist(), texture_pitch=12, quiet=4,
                            sha256=hashlib.sha256(img.tobytes()).hexdigest(),
                            reference_matrix=hashlib.sha256(m.tobytes()).hexdigest()))
                        data.write(img.tobytes())
    (dest/"provenance.jsonl").write_text("".join(json.dumps(v)+"\n" for v in provenance))
    (dest/"effects.tsv").write_text("".join(labels))
    for mode in CONDITIONS:
        (dest/f"{mode}.tsv").write_text("".join(x for x in labels if x.startswith(mode+"/")))
    hashes=[]
    for p in sorted(dest.iterdir()):
        with p.open("rb") as data:
            h=hashlib.file_digest(data,"sha256").hexdigest()
        hashes.append(f"{h}  {p.name}\n")
    (dest/"hash").write_text("".join(hashes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    parser.add_argument("--seed",required=True,type=int)
    parser.add_argument("--versions",type=int,nargs="+",default=[1,3,5])
    parser.add_argument("--side",type=int,default=456)
    args=parser.parse_args()
    generate(args.dest,args.seed,args.versions,args.side)
