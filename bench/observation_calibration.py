"""Reconstruct Adaptive patch LLRs and vary only their exposure levels.

For the direct, unattenuated patch planes U/V/O. Every intermediate in the
threshold calculation rounds to binary32. The integral image uses binary64
in the reader's summation order. The off-diagonal grids are diagnostics,
never observations, proposals, or verification attempts.
"""
import math
from struct import Struct, iter_unpack

from validate_receipts import require


FLOAT = Struct("<f")


def f32(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]


def levels(raw):
    values = sorted(x for x in raw if x != -1)
    m = len(values)
    low, high = ((values[m*15//100], values[m*85//100]) if m >= 16 else (40., 215.))
    return .5*f32(low+high), max(12., .5*f32(high-low))


class Exposure:
    def __init__(self, plane):
        require(len(plane) % 4 == 0, "invalid tap length")
        raw = [v for v, in iter_unpack("<f", plane)]
        n = math.isqrt(len(raw))
        require(n and n <= 177 and n*n == len(raw), "wrong optical grid dimensions")
        require(all(x == -1 or 0 <= x <= 256 for x in raw), "invalid optical tap")
        self.raw = raw
        self.levels = levels(raw)
        self.means = self.local(n)

    def local(self, n):
        stride = n + 1
        totals = [0.] * (stride*stride)
        counts = [0] * (stride*stride)
        for i in range(n):
            row, count = 0., 0
            for j in range(n):
                value = self.raw[i*n+j]
                if value != -1:
                    row += value
                    count += 1
                k = (i+1)*stride+j+1
                totals[k] = totals[k-stride]+row
                counts[k] = counts[k-stride]+count
        means = []
        for i in range(n):
            lo, hi = max(i-5, 0)*stride, min(n, i+6)*stride
            for j in range(n):
                left, right = max(j-5, 0), min(n, j+6)
                count = counts[hi+right]-counts[lo+right]-counts[hi+left]+counts[lo+left]
                total = totals[hi+right]-totals[lo+right]-totals[hi+left]+totals[lo+left]
                # When local support is missing the global midpoint enters twice.
                means.append(f32(total/count) if count >= 9 else None)
        return means

    def render(self, at):
        mid, half = at
        local_weight = f32(.65)
        global_term = f32(f32(.35)*mid)
        result = bytearray(4*len(self.raw))
        for i, (x, mean) in enumerate(zip(self.raw, self.means, strict=True)):
            if x == -1:
                continue
            threshold = f32(f32(local_weight*(mid if mean is None else mean))+global_term)
            score = f32(f32(x-threshold)/half)*4.5
            FLOAT.pack_into(result, 4*i, min(8., max(-8., score)))
        return bytes(result)

    def fixed_signs(self, support, lo, hi, max_half):
        """Return (physical dark bits, known mask) under a common level interval.

        A kept site must have the same tap and the same local statistic throughout
        the comparison. Mask out every site for which this has not been shown.
        Values at unknown sites are placeholders. Format and QR masking are external.
        """
        require(len(support) == len(self.raw) and 0 <= lo <= hi <= 256
                and 12 <= max_half <= 128 and
                all(f32(x) == x for x in (lo, hi, max_half)), "invalid exposure bounds")
        # The score is nonincreasing in midpoint. At fixed sign its magnitude
        # is smallest at the largest half-range. Equality at +/-1 is supported.
        upper = iter_unpack("<f", self.render((lo, max_half)))
        lower = iter_unpack("<f", self.render((hi, max_half)))
        bits, known = bytearray(), bytearray()
        for keep, (a,), (b,) in zip(support, lower, upper, strict=True):
            require(a <= b, "nonmonotone exposure")
            bits.append(bool(keep) and b <= -1)
            known.append(bool(keep) and (b <= -1 or a >= 1))
        return bytes(bits), bytes(known)

    @classmethod
    def checked(cls, planes):
        exposure = cls(planes["raw"])
        require(exposure.render(exposure.levels) == planes["llr"], "adaptive response mismatch")
        return exposure


def cross(parent, child):
    """Rows choose raw taps (including local means), columns choose global levels."""
    u, v = Exposure.checked(parent), Exposure.checked(child)
    require(len(u.raw) == len(v.raw), "different optical grids")
    return ((parent["llr"], u.render(v.levels)), (v.render(u.levels), child["llr"]))
