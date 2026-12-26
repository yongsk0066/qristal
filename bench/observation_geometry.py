"""Conditional registration checks on a common set of measured centers.

All inputs are integers in the same fixed-point unit. The evaluator must
obtain independent bounds for the markers and for the variation of the
residual on each link. Neither a matching payload nor the fitter's support
mask supplies such a bound. This module cannot change a returned geometry.
"""
import struct
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import isfinite, isqrt

from compare_observations import traces
from validate_receipts import require


def verified_shadows(root):
    """Yield raw binary64 pairs for successful shadows of the returned read only.

    The chart may be in a different coordinate system from the final grid.
    A checksum, dimensions or a translatable point set cannot bind the two.
    """
    for index, (answer, _, events) in enumerate(traces(root)):
        if answer["hit"] != "1":
            continue

        def plane(e, suffix):
            name = f"{index:06}.{int(e[2]):04}.{suffix}"
            return (root / "report" / name).read_bytes()

        measured = None
        shadow = False
        for event in events:
            if event[0] in ("M", "S", "E"):
                measured = event if event[0] == "M" else None
                shadow = False
            elif event[0] == "A":
                shadow = event[10] in ("verified", "native-source")
                if event[10] == "verified":
                    require(plane(measured, "xy64") == plane(event, "xy64"),
                            "different remeasurement grid")
            elif event[0] == "R" and event[10] == "verified" and shadow:
                count = int(answer["qr"])**2
                require(int(measured[13]) == int(event[13]) == count,
                        "shadow grid size mismatch")
                before, after = [tuple(struct.iter_unpack("<dd", plane(e, "xy64")))
                                 for e in (measured, event)]
                require(all(isfinite(x) for a in (before, after) for p in a for x in p),
                        "nonfinite shadow geometry")
                rounded = b"".join(struct.pack("<ff", *p) for p in before)
                samples = root / "samples"
                require(rounded == (samples / f"{index:06}.centers").read_bytes() and
                        plane(measured, "llr") == (samples / f"{index:06}.llr").read_bytes(),
                        "unbound shadow")
                yield answer["key"], int(event[2]), before, after


def _offset(a, b):
    return a[0] - b[0], a[1] - b[1]


def _squared(p):
    return p[0]*p[0] + p[1]*p[1]


def upper_norm(p):
    s = _squared(p)
    return 0 if s == 0 else isqrt(s - 1) + 1


def _extend(distance, neighbors, component):
    """Min-plus extension. The initial labels can be negative, all links are nonnegative."""
    heap = [(value, i) for i, value in enumerate(distance) if value is not None]
    heapify(heap)
    while heap:
        value, i = heappop(heap)
        if distance[i] != value:
            continue
        for link in neighbors[i]:
            j, cost = link[0], link[component]
            next_value = value + cost
            if distance[j] is None or next_value < distance[j]:
                distance[j] = next_value
                heappush(heap, (next_value, j))


@dataclass(frozen=True)
class Extent:
    before_lower: tuple
    after_upper: tuple

    def compare(self, threshold):
        """Sufficient conditions only, over centers. False means inconclusive."""
        require(type(threshold) is int and threshold >= 0, "invalid distance threshold")
        missing = self.after_upper.count(None)
        before = sum(x > threshold for x in self.before_lower)
        after = sum(x is None or x > threshold for x in self.after_upper)
        return dict(unbounded=missing, before_far_lower=before, after_far_upper=after,
                    peak_nonincrease=missing == 0 and max(self.after_upper) <= max(self.before_lower),
                    count_nonincrease=after <= before)


@dataclass(frozen=True)
class PairedExtent(Extent):
    """Both errors refer to the same unknown physical center in each pair."""
    nonworse: tuple

    def compare(self, threshold):
        counts = super().compare(threshold)
        highest = max(self.before_lower)
        peak, growth = True, 0
        for old, new, safe in zip(self.before_lower, self.after_upper, self.nonworse, strict=True):
            if not safe and (new is None or new > highest):
                peak = False
            if new is not None and new <= threshold:
                growth -= int(old > threshold)
            elif not safe and old <= threshold:
                growth += 1
        counts.update(peak_nonincrease=peak, count_nonincrease=growth <= 0,
                      count_change_upper=growth, centers_nonworse=sum(self.nonworse))
        return counts


def _pair(shift, seeds, neighbors, lower, upper):
    # Keep the residual direction. Combining scalar distances first loses
    # the ability to tell which side of the perpendicular bisector it is on.
    n = len(shift)
    safe = [delta == (0, 0) for delta in shift]
    for site, center, error in seeds:
        reach = [None]*n
        reach[site] = error
        _extend(reach, neighbors, 1)
        for other, point, radius in seeds:
            if reach[other] is not None:
                require(_squared(_offset(center, point)) <= (reach[other] + radius)**2,
                        "incompatible residual markers")
        for i, (delta, radius) in enumerate(zip(shift, reach, strict=True)):
            if radius is None:
                continue
            lower[i] = max(lower[i], isqrt(_squared(_offset(delta, center))) - radius)
            # r is in B(center, radius). The minimum of |r-d|² - |r|²
            # on this disk is |d|² - 2 d.center - 2 radius |d|.
            length2 = _squared(delta)
            slack = length2 - 2*(delta[0]*center[0] + delta[1]*center[1])
            if slack >= 0 and slack*slack >= 4*radius*radius*length2:
                safe[i] = True
    return PairedExtent(tuple(lower), tuple(upper), tuple(safe))


def extent(original, proposed, markers, links, *, paired=False):
    """Bound old error below and new error above without knowing every true center.

    For true centers t, proposed centers q and r=t-q, a marker (i,y,e)
    asserts ||t_i-y|| <= e. A link (i,j,c) asserts ||r_i-r_j|| <= c.
    Omit unjustified links, in particular across visibility boundaries.
    The bounds are conditional on the joint truth of these assertions.
    paired=True adds one shortest-path pass per marker, for offline use.
    """
    n = len(original)
    require(n > 0 and len(proposed) == n, "different or empty center sets")

    def point(p):
        return len(p) == 2 and all(type(x) is int for x in p)

    def valid(i, cost):
        return type(i) is int and 0 <= i < n and type(cost) is int and cost >= 0

    require(all(point(p) for s in (original, proposed) for p in s), "non-integer center")
    shift = [_offset(p, q) for p, q in zip(original, proposed, strict=True)]
    upper, negative_lower = [None]*n, [0]*n
    seeds = []
    for i, y, e in markers:
        require(valid(i, e) and point(y), "invalid marker")
        center = _offset(y, proposed[i])
        if paired:
            seeds.append((i, center, e))
        bound = upper_norm(center) + e
        upper[i] = bound if upper[i] is None else min(upper[i], bound)
        negative_lower[i] = min(negative_lower[i], e - isqrt(_squared(_offset(y, original[i]))))

    neighbors = [[] for _ in range(n)]
    for i, j, c in links:
        require(valid(i, c) and valid(j, c) and i != j, "invalid residual link")
        # t-p = r-(p-q). The old residual varies by at most c + ||d_i-d_j||.
        old_cost = c + upper_norm(_offset(shift[i], shift[j]))
        neighbors[i].append((j, c, old_cost))
        neighbors[j].append((i, c, old_cost))

    _extend(upper, neighbors, 1)
    for i, u in enumerate(upper):
        if u is not None:
            negative_lower[i] = min(negative_lower[i], u - isqrt(_squared(shift[i])))
    _extend(negative_lower, neighbors, 2)
    lower = [-x for x in negative_lower]
    result = (_pair(shift, seeds, neighbors, lower, upper) if paired else
              Extent(tuple(lower), tuple(upper)))
    # A necessary consistency check only. It cannot establish the assumptions.
    require(all(u is None or b <= upper_norm(d) + u
                for u, b, d in zip(result.after_upper, result.before_lower, shift, strict=True)), "inconsistent bounds")
    return result
