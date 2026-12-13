//! A module center is always a half-integer pair. For a fixed window,
//! ordering corners by squared distance, row, column is independent of
//! the measured warp. Only the first ten can enter the triangle search
//! or the eight-site affine fit. Preserve the first window containing
//! eight sites, including its truncation at the QR boundary.

use alloc::vec::Vec;

#[derive(Clone, Copy)]
struct Tap {
    radius4: u32,
    dx: i32,
    dy: i32,
}

const fn disk<const N: usize>(r: i32) -> [Tap; N] {
    let mut taps = [Tap {
        radius4: 0,
        dx: 0,
        dy: 0,
    }; N];
    let mut y = -r;
    let mut filled = 0;
    while y <= r + 1 {
        let mut x = -r;
        while x <= r + 1 {
            let u = 2 * x - 1;
            let v = 2 * y - 1;
            let radius4 = (u * u + v * v) as u32;
            let mut at = filled;
            // Strict order preserves the scan order of equally close sites.
            while at > 0 && taps[at - 1].radius4 > radius4 {
                taps[at] = taps[at - 1];
                at -= 1;
            }
            taps[at] = Tap {
                radius4,
                dx: x,
                dy: y,
            };
            filled += 1;
            x += 1;
        }
        y += 1;
    }
    assert!(filled == N);
    taps
}
static LOCAL: [Tap; 36] = disk(2);
static WIDE: [Tap; 100] = disk(4);

// Bit i is the i-th tap in the stable distance order. A six-bit
// horizontal slice has 64 states. OR six independent row contributions.
const fn spread() -> [[u64; 64]; 6] {
    let taps = disk::<36>(2);
    let mut result = [[0; 64]; 6];
    let mut k = 0;
    while k < 36 {
        let t = taps[k];
        let mut pattern = 0;
        while pattern < 64 {
            if pattern & (1 << (t.dx + 2)) != 0 {
                result[(t.dy + 2) as usize][pattern] |= 1 << k;
            }
            pattern += 1;
        }
        k += 1;
    }
    result
}
static SPREAD: [[u64; 64]; 6] = spread();

pub(super) struct Windows {
    patterns: Vec<u8>,
    n: usize,
}
impl Windows {
    pub fn new(grid: &[u32], n: usize) -> Self {
        let mut patterns = alloc::vec![0u8;n*(n+5)];
        for (row, line) in grid.chunks_exact(n + 1).enumerate() {
            let dest = &mut patterns[(row + 2) * n..][..n];
            let mut word = u8::from(line[0] != u32::MAX) << 3
                | u8::from(line[1] != u32::MAX) << 4
                | u8::from(line[2] != u32::MAX) << 5;
            for (p, &slot) in dest.iter_mut().zip(line[3..].iter()) {
                word = (word >> 1) | (u8::from(slot != u32::MAX) << 5);
                *p = word;
            }
            dest[n - 2] = word >> 1;
            dest[n - 1] = word >> 2;
        }
        Self { patterns, n }
    }
    #[inline]
    pub fn nearest(
        &self,
        grid: &[u32],
        z: &[[i32; 2]],
        c: usize,
        r: usize,
        out: &mut Vec<(f64, usize)>,
    ) {
        let n = self.n;
        let stride = n + 1;
        let index = r * n + c;
        let mut bits = 0;
        for (row, lut) in SPREAD.iter().enumerate() {
            bits |= lut[self.patterns[index + row * n] as usize];
        }
        if bits.count_ones() >= 8 {
            out.clear();
            while bits != 0 && out.len() < 10 {
                let tap = LOCAL[bits.trailing_zeros() as usize];
                let col = c.wrapping_add_signed(tap.dx as isize);
                let row = r.wrapping_add_signed(tap.dy as isize);
                let slot = grid[row * stride + col];
                out.push((0.25 * f64::from(tap.radius4), slot as usize));
                bits &= bits - 1;
            }
        } else {
            outer(grid, z, n, c, r, out);
        }
    }
}
#[inline]
fn outer(grid: &[u32], z: &[[i32; 2]], n: usize, c: usize, r: usize, out: &mut Vec<(f64, usize)>) {
    let stride = n + 1;
    {
        out.clear();
        for tap in &WIDE {
            let col = c.wrapping_add_signed(tap.dx as isize);
            let row = r.wrapping_add_signed(tap.dy as isize);
            if row > n || col > n {
                continue;
            }
            let slot = grid[row * stride + col];
            if slot != u32::MAX {
                out.push((0.25 * f64::from(tap.radius4), slot as usize));
                if out.len() == 10 {
                    return;
                }
            }
        }
        if out.len() >= 8 {
            return;
        }
    }
    // Large uncovered regions. Bound the sort, never replace an
    // unmeasured corner with a synthetic support point.
    let mut radius = 8;
    while out.len() < 8 && radius <= n {
        out.clear();
        for row in r.saturating_sub(radius)..=n.min(r + radius + 1) {
            for col in c.saturating_sub(radius)..=n.min(c + radius + 1) {
                let slot = grid[row * stride + col];
                if slot != u32::MAX {
                    let du = col as f64 - (c as f64 + 0.5);
                    let dv = row as f64 - (r as f64 + 0.5);
                    out.push((du * du + dv * dv, slot as usize));
                }
            }
        }
        radius *= 2;
    }
    let cmp = |a: &(f64, usize), b: &(f64, usize)| {
        a.0.total_cmp(&b.0).then_with(|| {
            let [x, y] = z[a.1];
            let [u, v] = z[b.1];
            (y, x).cmp(&(v, u))
        })
    };
    if out.len() > 10 {
        out.select_nth_unstable_by(10, cmp);
        out.truncate(10);
    }
    out.sort_unstable_by(cmp);
}

/// A candidate triangle with barycentric weights >= -1e-4 can
/// extrapolate by at most 2e-4 times a directional range. The four
/// projections below have range <= 354 and distance to a strict
/// separating line >= 0.5. A strict separator rules out every triple.
#[inline]
pub(super) fn separated(z: &[[i32; 2]], near: &[(f64, usize)], c: usize, r: usize) -> bool {
    let mut mask = 255u8;
    for &(_, i) in near {
        let [x, y] = z[i];
        let u = x - c as i32;
        let v = y - r as i32;
        let m = u8::from(u <= 0)
            | u8::from(u > 0) << 1
            | u8::from(v <= 0) << 2
            | u8::from(v > 0) << 3
            | u8::from(u + v < 1) << 4
            | u8::from(u + v > 1) << 5
            | u8::from(u > v) << 6
            | u8::from(u < v) << 7;
        mask &= m;
        if mask == 0 {
            return false;
        }
    }
    mask != 0
}
#[cfg(test)]
mod tests {
    use super::*;

    // Slow independent definition. Duplicated addresses keep their last
    // physical observation, exactly as in the interpolation grid.
    fn brute(grid: &[u32], n: usize, c: usize, r: usize) -> Vec<(f64, usize)> {
        let mut radius = 2;
        let mut result = Vec::new();
        while radius <= n {
            result.clear();
            for y in r.saturating_sub(radius)..=n.min(r + 1 + radius) {
                for x in c.saturating_sub(radius)..=n.min(c + 1 + radius) {
                    let i = grid[y * (n + 1) + x];
                    if i == u32::MAX {
                        continue;
                    }
                    let u = x as f64 - (c as f64 + 0.5);
                    let v = y as f64 - (r as f64 + 0.5);
                    result.push((u * u + v * v, i as usize));
                }
            }
            if result.len() >= 8 {
                break;
            }
            radius *= 2;
        }
        result.sort_by(|a, b| a.0.total_cmp(&b.0));
        result.truncate(10);
        result
    }

    #[test]
    fn distances_and_stable_ties_match_every_boundary() {
        let mut state = 11u32;
        for (n, step) in [(21, 1), (33, 1), (65, 4), (177, 13)] {
            let n = n as usize;
            for density in [0, 1, 15, 73, 161, 256] {
                let mut z = Vec::new();
                let mut grid = vec![u32::MAX; (n + 1) * (n + 1)];
                for y in (0..=n).rev() {
                    for x in 0..=n {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        if state >> 24 >= density {
                            continue;
                        }
                        for _ in 0..=(state & 1) {
                            grid[y * (n + 1) + x] = z.len() as u32;
                            z.push([x as i32, y as i32]);
                        }
                    }
                }
                let windows = Windows::new(&grid, n);
                let mut near = Vec::new();
                let axes = || (0..n).step_by(step).chain([1, 2, 3, n - 3, n - 2, n - 1]);
                for r in axes() {
                    for c in axes() {
                        windows.nearest(&grid, &z, c, r, &mut near);
                        assert_eq!(near, brute(&grid, n, c, r), "{c} {r} of {n}, {density}");
                    }
                }
            }
        }
    }

    #[test]
    fn separator_respects_diagonals_and_zero_barycentric_weights() {
        let z = [
            [0, 1],
            [1, 0],
            [0, 0],
            [1, 1],
            [0, 2],
            [1, 2],
            [0, 177],
            [2, 0],
        ];
        let cut = |ids: [usize; 3]| separated(&z, &ids.map(|i| (0., i)), 0, 0);
        assert!(!cut([0, 1, 2]));
        assert!(!cut([0, 1, 3]));
        assert!(!cut([1, 2, 6]));
        assert!(cut([0, 3, 6]));
        assert!(cut([2, 4, 6]));
        assert!(cut([3, 4, 5]));
        assert!(cut([3, 4, 7]));
    }
}

/// Extrapolate in *relative* image coordinates. Penalizing the intercept of
/// an affine fit pulls missing rows towards the sensor origin. Eliminate it
/// by centering both point sets. If the local addresses span only one axis,
/// the orthogonal derivative is unobservable. Complete that axis with the
/// best direct similarity, which agrees on the observed line.
pub(super) fn extrapolate(
    addresses: &[[i32; 2]],
    pixels: &[[f64; 2]],
    neighbors: &[(f64, usize)],
    target: [f64; 2],
) -> [f64; 2] {
    let anchor = pixels[neighbors[0].1];
    let mut weight = 0.;
    let (mut u, mut v, mut x, mut y) = (0., 0., 0., 0.);
    let (mut uu, mut uv, mut vv) = (0., 0., 0.);
    let (mut ux, mut vx, mut uy, mut vy) = (0., 0., 0., 0.);
    for &(d2, i) in neighbors {
        let w = 1. / (d2 + 0.25);
        let a = f64::from(addresses[i][0]) - target[0];
        let b = f64::from(addresses[i][1]) - target[1];
        let p = pixels[i][0] - anchor[0];
        let q = pixels[i][1] - anchor[1];
        let (wa, wb) = (w * a, w * b);
        weight += w;
        u += wa;
        v += wb;
        x += w * p;
        y += w * q;
        uu += wa * a;
        uv += wa * b;
        vv += wb * b;
        ux += wa * p;
        vx += wb * p;
        uy += wa * q;
        vy += wb * q;
    }
    let mean_u = u / weight;
    let mean_v = v / weight;
    uu -= mean_u * u;
    uv -= mean_u * v;
    vv -= mean_v * v;
    ux -= mean_u * x;
    vx -= mean_v * x;
    uy -= mean_u * y;
    vy -= mean_v * y;
    let trace = uu + vv;
    let det = uu * vv - uv * uv;
    let mean = [anchor[0] + x / weight, anchor[1] + y / weight];
    if trace <= 1e-12 {
        return mean;
    }
    if det <= 1e-5 * trace * trace {
        let a = (ux + vy) / trace;
        let b = (uy - vx) / trace;
        return [
            mean[0] - a * mean_u + b * mean_v,
            mean[1] - b * mean_u - a * mean_v,
        ];
    }
    let du = (vv * mean_u - uv * mean_v) / det;
    let dv = (uu * mean_v - uv * mean_u) / det;
    [mean[0] - ux * du - vx * dv, mean[1] - uy * du - vy * dv]
}

#[cfg(test)]
mod extrapolation {
    use super::extrapolate;

    #[test]
    fn line_support_preserves_translation_and_completes_a_rotated_grid() {
        for z in [
            [[0, 1], [1, 1], [3, 1], [7, 1]],
            [[1, 0], [1, 1], [1, 3], [1, 7]],
            [[0, 0], [1, 1], [3, 3], [7, 7]],
        ] {
            for origin in [[0., 0.], [842., 633.], [-640., 97.]] {
                let project =
                    |a: f64, b: f64| [origin[0] + 3. * a - 4. * b, origin[1] + 4. * a + 3. * b];
                let xy = z.map(|[u, v]| project(f64::from(u), f64::from(v)));
                let p = [3.5, 9.5];
                let neighbors = [(4., 0), (5., 1), (7., 2), (10., 3)];
                let estimate = extrapolate(&z, &xy, &neighbors, p);
                for (a, b) in estimate.into_iter().zip(project(p[0], p[1])) {
                    assert!((a - b).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn full_rank_support_preserves_shear() {
        let z = [[1, 1], [1, 2], [2, 1]];
        let xy = [[7., 4.], [10., 8.], [11., 4.]];
        let p = extrapolate(&z, &xy, &[(0.5, 0), (0.5, 1), (2.5, 2)], [0.5, 1.5]);
        assert!((p[0] - 6.5).abs() < 1e-9 && (p[1] - 6.).abs() < 1e-9);
    }
}
