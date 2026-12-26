"""Check the optional native study planes, independently of success scoring.

Pass the new directory produced with QRISTAL_STUDY_SAMPLES=1. A frame is
accepted only if all advertised planes exist and no stale planes were mixed
in. Patch effects are reconstructed from the actual floating point operands.
"""
import argparse
import csv
import json
import math
import struct
import zlib
from collections import Counter
from pathlib import Path

from observation_calibration import Exposure
from validate_receipts import require


def effect_mask(parent, child):
    """One byte per cell. Preserve signed zero for the bitwise LLR delta."""
    before = struct.iter_unpack("<f", parent["llr"])
    after = struct.iter_unpack("<f", child["llr"])
    points = struct.iter_unpack("<dd", parent["xy64"])
    proposed = struct.iter_unpack("<dd", child["xy64"])
    out = bytearray()

    def changed(name, index, width):
        at = index * width
        return parent[name][at:at+width] != child[name][at:at+width]

    for i, ((a,), (b,), x, y) in enumerate(zip(before, after, points, proposed, strict=True)):
        out.append((x != y) | (changed("raw", i, 4) << 1)
                   | (changed("nearest", i, 2) << 2) | (changed("llr", i, 4) << 3)
                   | (((a < 0) != (b < 0)) << 4) | (((abs(a) < 1) != (abs(b) < 1)) << 5))
    return out


def check_order(planes, dark, order):
    """Independently check the clipping premise and cost of every tied module."""
    raw = [y for y, in struct.iter_unpack("<f", planes["raw"])]
    require(raw and all(0 <= y < 255.5 for y in raw), "invalid exposure")
    low = sum(y <= .5 for y in raw)
    high = sum(y >= 254.5 for y in raw)
    require(dark in (0, 1) and bool(dark) == (low > high)
            and 64 * max(low, high) >= len(raw)
            and 4 * min(low, high) < max(low, high), "invalid exposure polarity")
    distances = [y if dark else max(0., 255. - y) for y in raw]
    require(sorted(distances)[len(raw) * 92 // 100] >= 32, "insufficient range")
    require(0 not in order and min(order) < 255, "invalid optical order")
    for d, (llr,), cost in zip(distances, struct.iter_unpack("<f", planes["llr"]), order,
                               strict=True):
        require(math.isfinite(llr), "invalid optical sign")
        # Reproduce f32 rounding of the addition before Rust truncates the cost.
        tier, = struct.unpack("<f", struct.pack("<f", 4 * d + .5))
        expected = 255 if llr == 0 or (llr < 0) != dark else min(255, 1 + int(tier))
        require(expected == cost, "cost not derived from sensor")


def fit_support(template, llr, inverted):
    """Recompute the registration screen independently from the measured LLRs."""
    n = math.isqrt(len(template))
    require(n and n*n == len(template) and len(llr) == 4*n*n, "fit input dimensions")
    wrong = bytes(not math.isfinite(x) or x == 0 or (x < 0) != bool(bit)
                  for bit, (x,) in zip(template, struct.iter_unpack("<f", llr), strict=True))
    errors = sum(wrong)
    if (errors < 4 or 3*errors > n*n or
            (not inverted and (errors < 8 or 80*errors < n*n))):
        return errors, None
    # The reader uses a summed-area table. Check the clipped windows directly.
    supported = bytearray()
    for y in range(n):
        top, bottom = max(0, y-3), min(n, y+4)
        for x in range(n):
            left, right = max(0, x-3), min(n, x+4)
            count = sum(sum(wrong[n*j+left:n*j+right]) for j in range(top, bottom))
            supported.append(count*10 <= (right-left)*(bottom-top))
    return errors, supported


def audit_planes(report):
    expected = {"observations.tsv"}
    summary = Counter()
    index, key, seq = -1, None, 0
    parent = fit_input = None
    ordered = None
    count = 0
    with (report / "observations.tsv").open() as stream:
        for e in csv.reader(stream, delimiter="\t"):
            require(e, "empty row")
            kind = e[0]
            if kind == "F":
                require(seq == count, "missing frame event")
                index += 1
                require(len(e) == 21 and int(e[2]) == index and e[5:7] == ["0", "-1"]
                        and e[8] == "1", "incomplete frame")
                key, seq, count, parent = e[1], 0, int(e[4]), None
                ordered = fit_input = None
                summary["frames"] += 1
                continue
            require(key is not None and e[1] == key, "wrong frame")
            if kind == "G":
                continue
            require(int(e[2]) == seq, "event order")
            seq += 1
            if kind == "W" and e[-1] == "enter":
                parent = ordered = None
            if kind in ("S", "E", "R"):
                fit_input = None
            if kind not in ("U", "V", "M", "R", "J", "A", "O", "L"):
                continue
            start = f"{index:06}.{int(e[2]):04}."

            def read(suffix, length, crc=None):
                path = start + suffix
                file = report / path
                require(file.is_file(), "missing plane " + path)
                blob = file.read_bytes()
                require(len(blob) == length and (crc is None or zlib.crc32(blob) == int(crc)),
                        "invalid plane " + path)
                expected.add(path)
                return blob

            if kind == "L":
                require(fit_input is not None and fit_input[0] == e[3], "unbound fit input")
                require(len(e) == 15 and e[10] in ("0", "1"), "malformed fit input")
                errors, sites = fit_support(read("template", int(e[11]), e[12]),
                                            fit_input[1], e[10] == "1")
                require(errors == int(e[13]) and e[14] == ("-" if sites is None else str(sum(sites))),
                        "fit residual or support mismatch")
                summary["templates"] += 1
                fit_input = None
                continue
            offset = 12 if kind == "A" else 11
            if kind in ("R", "A") and e[offset:] == [""]:
                continue
            source, size, sites, _, xy, llr, taps = e[offset:offset+7]
            n = int(size) ** 2
            require(source and n and int(sites) in (0, n), "invalid sample length")
            planes = {"xy64": read("xy64", int(sites)*16, xy), "llr": read("llr", n*4, llr)}
            if kind == "M" or kind == "A" and e[10] == "verified":
                fit_input = (e[3], planes["llr"])
            summary["samples"] += 1
            if taps != "-":
                parts = taps.split(":")
                require(len(parts) in (1, 2), "unknown tap source")
                planes["raw"] = read("raw", n*4, parts[0])
                summary["raw"] += 1
                if len(parts) == 2:
                    planes["nearest"] = read("nearest", n*2, parts[1])
                    summary["nearest"] += 1
            if kind in ("U", "V", "O"):
                require(source == "Adaptive" and "nearest" in planes and n == int(sites),
                        "missing adaptive patch inputs")
                Exposure.checked(planes)
                summary["adaptive_responses"] += 1
            if kind == "O":
                order = read("order", n, e[21])
                dark = int(e[19])
                check_order(planes, dark, order)
                require(e[18] in ("AfterMotion", "BeforeMotion") and
                        e[20] in ("verified", "interrupted", "no-return"), "unknown order")
                # When motion and clipping both run, they start from exactly
                # the same measured parent. Never bill an order on patched taps.
                if parent:
                    require(e[18] == "AfterMotion" and parent == (e[3], e[10], n, planes),
                            "order changed its parent")
                ordered = (e[3], e[10], n, planes)
                thresholds, admitted, changed = map(json.loads, e[22:25])
                require(len(set(admitted)) == len(admitted) and len(set(changed)) == len(changed)
                        and set(changed) <= set(admitted) and
                        all(0 <= i < n and order[i] < 255 for i in admitted), "unbilled bit")
                if e[20] == "verified":
                    require(e[14] != "None" and thresholds and
                            all(0 <= t < 255 for t in thresholds), "missing verification thresholds")
                else:
                    require(e[14] == "None" and not (thresholds or admitted or changed),
                            "unverified order")
                summary["orders"] += 1
                summary["verified_orders"] += int(e[20] == "verified")
            if kind == "U":
                read("support", n)
                read("influence", n)
                parent = (e[3], e[10], n, planes)
                if ordered:
                    require(parent == ordered, "motion changed its parent")
            if kind == "V":
                require(parent and parent[:3] == (e[3], e[10], n), "wrong patch parent")
                mask = effect_mask(parent[-1], planes)
                require(mask == read("effects", n), "patch mask mismatch " + start)
                counts = [sum(bool(x & bit) for x in mask) for bit in (1, 2, 4, 8, 16, 32)]
                remote = sum(x & 9 == 8 for x in mask)
                require(counts == json.loads(e[21]) and remote == int(e[22]), "effect totals")
                if e[24].startswith("Some((Global,"):
                    read("global-llr", n*4)
                summary["patches"] += 1
                summary["nonlocal_llr"] += remote
    require(index >= 0 and seq == count, "incomplete final frame")
    require({f.name for f in report.iterdir()} == expected, "unexpected evidence file")
    return dict(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(audit_planes(parser.parse_args().report))
