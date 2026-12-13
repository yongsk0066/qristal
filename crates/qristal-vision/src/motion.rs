//! Register a previously verified grid using the three *current* finder rings.
//! When the exposure straddles two positions, a boundary observation couples
//! two adjacent modules. Recover their min-marginal costs with a two-state chain.
//! No previous payload, signs, or sampled data modules are inputs.
use alloc::vec;
use alloc::vec::Vec;
use qristal_codec::{SoftGrid, Version};
use qristal_hal::BudgetTracker;

fn finder_sites(n: usize) -> impl Iterator<Item = (usize, bool)> {
    [0, n - 7, (n - 7) * n].into_iter().flat_map(move |base| {
        (0..49_usize).map(move |i| {
            let (r, c) = (i / 7, i % 7);
            (base + r * n + c, r.abs_diff(3).max(c.abs_diff(3)) == 2)
        })
    })
}

/// Estimate a displacement from structure only. Search a coarse grid, then
/// center the peak of the full ring response to avoid edge-of-plateau bias.
pub(super) fn register_finders(
    gray: &[u8],
    dims: (usize, usize),
    xy: &[[f64; 2]],
    n: usize,
    pitch: f64,
    budget: &BudgetTracker<'_>,
) -> Option<[isize; 2]> {
    if !(21..=57).contains(&n) || xy.len() != n * n || pitch < 4. || !budget.can_afford_us(3500) {
        return None;
    }
    let (w, h) = dims;
    let radius = (w.min(h) / 4).min(192) as isize;
    let mut lim = [radius; 4];
    let mut points = Vec::with_capacity(147);
    for (idx, white) in finder_sites(n) {
        let [x, y] = xy[idx].map(|v| v.round() as isize);
        if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
            return None;
        }
        lim[0] = lim[0].min(x);
        lim[1] = lim[1].min(w as isize - 1 - x);
        lim[2] = lim[2].min(y);
        lim[3] = lim[3].min(h as isize - 1 - y);
        points.push((y * w as isize + x, if white { 33i32 } else { -16 }));
    }
    let [l, r, t, b] = lim;
    let step = (pitch * 0.38).round().clamp(2., 8.) as isize;
    let contrast = |dx: isize, dy: isize| {
        let off = dy * w as isize + dx;
        let mut sum = 0;
        let mut low = i32::MAX;
        for f in points.chunks_exact(49) {
            let mut score = 0;
            for &(pos, weight) in f {
                score += weight * i32::from(gray[(pos + off) as usize]);
            }
            sum += score;
            low = low.min(score);
        }
        (sum + low, low)
    };
    let mut best = (0, 0, 0);
    // Each coarse stencil has four white and four black taps.
    let taps: Vec<_> = points
        .chunks_exact(49)
        .flat_map(|f| [10, 22, 26, 38, 3, 21, 24, 45].map(|i| f[i].0))
        .collect();
    for y in (-(t / step) * step..=b).step_by(step as usize) {
        if !budget.can_afford_us(2400) {
            return None;
        }
        for x in (-(l / step) * step..=r).step_by(step as usize) {
            let off = y * w as isize + x;
            let mut score = 0;
            for group in taps.chunks_exact(8) {
                let at = |j: usize| i32::from(gray[(group[j] + off) as usize]);
                let response = at(0) + at(1) + at(2) + at(3) - at(4) - at(5) - at(6) - at(7);
                if response < 100 {
                    score = 0;
                    break;
                }
                score += response;
            }
            if score > best.0 {
                best = (score, x, y);
            }
        }
    }
    if best.0 < 600 {
        return None;
    }
    let (_, cx, cy) = best;
    let mut scores = Vec::new();
    best.0 = 0;
    for y in (cy - step).max(-t)..=(cy + step).min(b) {
        for x in (cx - step).max(-l)..=(cx + step).min(r) {
            let (q, min) = contrast(x, y);
            if min >= 45 * 528 {
                scores.push((q, x, y));
                if q > best.0 {
                    best = (q, x, y);
                }
            }
        }
    }
    if best.0 < 4 * 528 * 65 {
        return None;
    }
    let mut acc = [0isize; 3];
    for (score, x, y) in scores {
        if score * 100 >= best.0 * 96 {
            acc[0] += x;
            acc[1] += y;
            acc[2] += 1;
        }
    }
    Some([acc[0], acc[1]].map(|a| (a as f64 / acc[2] as f64).round() as isize))
}

// State order is dark, light. Both quiet-zone endpoints are light. The
// symmetric mixed cost allows either neighbor to dominate an exposure.
fn chain(costs: &[[f32; 3]], prefix: &mut [[f32; 2]], out: &mut [f32]) -> f32 {
    let step = |[a, b]: [f32; 2], [d, m, l]: [f32; 3]| [(a + d).min(b + m), (a + m).min(b + l)];
    let mut forward = [f32::INFINITY, 0.];
    for (dst, &c) in prefix.iter_mut().zip(costs) {
        forward = step(forward, c);
        *dst = forward;
    }
    let energy = step(forward, costs[out.len()])[1];
    let mut backward = [f32::INFINITY, 0.];
    for j in (0..out.len()).rev() {
        backward = step(backward, costs[j + 1]);
        let [d, l] = prefix[j];
        out[j] = ((d + backward[0] - l - backward[1]) * 24.).clamp(-8., 8.);
    }
    energy
}

/// Adjacent phases can agree at every known function module while
/// disagreeing on the data. Retain the best few current-frame chains and
/// let the same bounded verifier distinguish them. No past LLR is reused.
pub(super) struct Exposure {
    pub shift: [f64; 2],
    pub grid: SoftGrid,
    cost: f32,
}

pub(super) fn resolve_exposure(
    gray: &[u8],
    dims: (usize, usize),
    xy: &[[f64; 2]],
    n: usize,
    delta: [isize; 2],
    budget: &BudgetTracker<'_>,
) -> Option<Vec<Exposure>> {
    if !(21..=57).contains(&n) || xy.len() != n * n || !budget.can_afford_us(3000) {
        return None;
    }
    let version = Version::from_matrix_size(n)?;
    let known: Vec<_> = (0..n * n)
        .filter_map(|i| {
            qristal_codec::tables::fixed_function_bit(version, i / n, i % n).map(|b| (i, b != 0))
        })
        .collect();
    let (w, h) = dims;
    let axis =
        |stride: usize| [0, 1].map(|k| (xy[(n - 1) * stride][k] - xy[0][k]) / (n - 1) as f64);
    let projection =
        |[x, y]: [f64; 2]| (x * delta[0] as f64 + y * delta[1] as f64).abs() / x.hypot(y).max(1.);
    let across = projection(axis(1)) >= projection(axis(n));
    let vec = axis(if across { 1 } else { n });
    let index = |line: usize, j: usize| if across { line * n + j } else { j * n + line };
    const LIMIT: usize = 4;
    let mut choices: Vec<Exposure> = Vec::with_capacity(LIMIT);
    let mut costs = vec![[0f32; 3]; n * (n + 1)];
    let mut prefix = vec![[0.; 2]; n];
    let mut line_llr = vec![0.; n];
    let mut llr = vec![0.; n * n];
    let mut levels = vec![0u8; n];
    'shift: for shift in -8..=8 {
        if !budget.can_afford_us(1750) {
            break;
        }
        let delta = vec.map(|v| v * shift as f64 / 6.);
        for j in 0..=n {
            let k = j.clamp(1, n - 1);
            let t = j as f64 - k as f64 + 0.5;
            for (line, dst) in levels.iter_mut().enumerate() {
                let p = xy[index(line, k - 1)];
                let q = xy[index(line, k)];
                let [x, y] = [0, 1].map(|s| (p[s] + t * (q[s] - p[s]) + delta[s]).round());
                if !(x >= 0. && y >= 0. && x < w as f64 && y < h as f64) {
                    continue 'shift;
                }
                *dst = gray[y as usize * w + x as usize];
            }
            let mut white = 0;
            let mut second = 0;
            for &v in &levels {
                second = second.max(v.min(white));
                white = white.max(v);
            }
            let inv = 1. / f32::from(second.saturating_sub(8).max(100));
            for (line, &v) in levels.iter().enumerate() {
                let a = (f32::from(v.saturating_sub(8)) * inv).min(1.);
                let z = a * a * (0.5 + 0.5 * a);
                costs[line * (n + 1) + j] =
                    [z * z, 0.38 * (z - 0.5) * (z - 0.5), (1. - z) * (1. - z)];
            }
        }
        let mut energy = 0.;
        for line in 0..n {
            energy += chain(
                &costs[line * (n + 1)..(line + 1) * (n + 1)],
                &mut prefix,
                &mut line_llr,
            );
            for (j, &v) in line_llr.iter().enumerate() {
                llr[index(line, j)] = v;
            }
        }
        let errors = known
            .iter()
            .filter(|&&(i, dark)| (llr[i] < 0.) != dark)
            .count();
        let score = energy + 0.12 * errors as f32;
        if errors * 10 > known.len() || !score.is_finite() {
            continue;
        }
        let k = choices.partition_point(|v| v.cost <= score);
        if k < LIMIT {
            if choices.len() == LIMIT {
                choices.pop();
            }
            choices.insert(
                k,
                Exposure {
                    shift: delta,
                    grid: SoftGrid {
                        size: n,
                        llr: llr.clone(),
                    },
                    cost: score,
                },
            );
        }
    }
    (!choices.is_empty()).then_some(choices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_quiet_boundaries_and_all_min_marginals_match_enumeration() {
        let costs = [
            [0.21, 0.07, 0.38],
            [0.56, 0.02, 0.52],
            [0.08, 0.07, 0.40],
            [0.61, 0.02, 0.26],
            [0.92, 0.09, 0.03],
        ];
        let mut llr = [0.; 4];
        let energy = chain(&costs, &mut [[0.; 2]; 4], &mut llr);
        let mut conditional = [[f32::INFINITY; 2]; 4];
        for word in 0usize..16 {
            let bits = [1, word & 1, word >> 1 & 1, word >> 2 & 1, word >> 3, 1];
            let cost: f32 = bits
                .windows(2)
                .zip(costs)
                .map(|(b, c)| c[b[0] + b[1]])
                .sum();
            for j in 0..4 {
                let b = bits[j + 1];
                conditional[j][b] = conditional[j][b].min(cost);
            }
        }
        for ([d, l], estimate) in conditional.into_iter().zip(llr) {
            assert!((energy - d.min(l)).abs() < 1e-5);
            assert!((estimate - ((d - l) * 24.).clamp(-8., 8.)).abs() < 1e-5);
        }
    }
}
