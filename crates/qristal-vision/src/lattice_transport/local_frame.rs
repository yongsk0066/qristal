//! Angular statistics for a local lattice frame.
//!
//! With positive determinant, sin²(t-u)-sin²(t-v) has the sign of
//! sin(2t-u-v). The bins assigned to u therefore span a half-period
//! ending at (u+v)/2. For axis (a,b), each bin's loss is
//! w (a sin t - b cos t)² / (a²+b²). Store the three moments of the
//! quadratic form for every half-period once, then evaluate every
//! candidate by a dot product. The real objective is unchanged.
//! This proposal does not certify the winning basis or break a tie
//! between real solutions on the strength of floating point roundoff.

use alloc::vec::Vec;

// Reuse the local fitting storage for every corner in a worker chunk.
// The two axes are capped at 28 independent directions each.
const BINS: usize = 36;
const AXES: usize = 28;
pub(super) struct Scratch {
    axis: [Vec<[f64; 2]>; 2],

    table: [(f64, f64); BINS],
    v_costs: Vec<Direction>,
    v_sh: Vec<f64>,
}
impl Scratch {
    pub(super) fn new() -> Self {
        Self {
            axis: core::array::from_fn(|_| Vec::with_capacity(AXES)),

            table: core::array::from_fn(|i| {
                ((i as f64 + 0.5) * core::f64::consts::PI / BINS as f64).sin_cos()
            }),
            v_costs: Vec::with_capacity(AXES),
            v_sh: Vec::with_capacity(AXES),
        }
    }
}

type Windows = [[f64; 3]; BINS + 1];
type Direction = (f64, [f64; BINS + 1]);

fn angle_windows(hist: &[f64; BINS], table: &[(f64, f64); BINS]) -> Windows {
    let mut moments = [[0.; 3]; BINS + 1];
    for (bin, &w) in hist.iter().enumerate() {
        if w > 1e-6 {
            let (si, co) = table[bin];
            moments[bin + 1] = [w * si * si, w * co * co, -2. * w * si * co];
        }
    }
    for i in 0..BINS {
        for j in 0..3 {
            moments[i + 1][j] += moments[i][j];
        }
    }
    let mut windows = [[0.; 3]; BINS + 1];
    for i in 0..BINS / 2 {
        for j in 0..3 {
            windows[i + BINS / 2][j] = moments[i + BINS / 2][j] - moments[i][j];
            windows[i][j] = moments[BINS][j] - windows[i + BINS / 2][j];
        }
    }
    windows[BINS] = moments[BINS];
    windows
}

fn angular_costs(windows: &Windows, axis: [f64; 2]) -> Direction {
    let angle = axis[1].atan2(axis[0]) * (BINS as f64 / core::f64::consts::PI);
    let aa = axis[0] * axis[0];
    let bb = axis[1] * axis[1];
    let inv = 1. / (aa + bb);
    let coeff = [aa * inv, bb * inv, axis[0] * axis[1] * inv];
    let sums = windows.map(|m| m[0] * coeff[0] + m[1] * coeff[1] + m[2] * coeff[2]);
    (angle, sums)
}

#[inline]
fn pair_cost((u, cu): &Direction, (v, cv): &Direction) -> f64 {
    // Bin centers are k+1/2. Oriented candidate axes have angles in
    // (-pi/2,pi/2) and (0,pi), so a single wrap suffices here.
    let end = (0.5 * (u + v) - 0.5).ceil() as i32;
    let end = if end < 0 { end + BINS as i32 } else { end } as usize;
    (cu[end] + cv[BINS] - cv[end]).max(0.)
}

// A fixed block lets the compiler group the independent residuals.
// Round signed coordinates before squaring. Sum weights in the original
// nearest-neighbor order so that tied directions keep their first winner.
// Missing neighbors contribute exactly zero, including near a crop edge.
#[inline(always)]
fn residual_sum(
    u: [f64; 2],
    v: [f64; 2],
    inv_det: f64,
    offsets: &[[f64; 2]; 16],
    weights: &[f64; 16],
) -> f64 {
    let mut terms = [0.; 16];
    for i in 0..16 {
        let [x, y] = offsets[i];
        let s0 = (v[1] * x - v[0] * y) * inv_det;
        let s1 = (-u[1] * x + u[0] * y) * inv_det;
        // Only the squared distance is used here. At a half-integer
        // either tie rule gives exactly 1/4. Keep round() for *signed*
        // jumps and bin indices, where the selected address matters.
        let r0 = s0 - s0.round_ties_even();
        let r1 = s1 - s1.round_ties_even();
        terms[i] = (r0 * r0 + r1 * r1).min(0.15) * weights[i];
    }
    terms.into_iter().fold(0., |sum, x| sum + x)
}

/// Fits a `GL(2, Z)`-disambiguated local `2x2` lattice basis `[m00, m01, m10, m11]` for one corner
/// from its `<= 16` nearest neighbors in finder-normalized space and its 36-bin edge-tangent histogram.
pub(super) fn fit(rel_neighbors: &[[f64; 2]], hist: &[f64; 36], scratch: &mut Scratch) -> [f64; 4] {
    let axes = &mut scratch.axis;
    axes[0].clear();
    axes[1].clear();
    // Quantized primary in 4..=25, signed transverse in -32..=32
    // by the bounds below. One lane per axis, preserving first occurrence.
    let mut keys = [0_u64; 65];

    let k_n = rel_neighbors.len();
    for a in 0..k_n {
        let [px, py] = rel_neighbors[a];
        for &[qx, qy] in &rel_neighbors[(a + 1)..] {
            let dx = qx - px;
            let dy = qy - py;
            let x = dx.abs();
            let y = dy.abs();
            if x > 0.29 && x < 1.65 && y < 1.25 * x && axes[0].len() < AXES {
                let r = if dx < 0. { -dy } else { dy };
                let bit = 1_u64 << (x / 0.065).round() as usize;
                let cell = &mut keys[((r / 0.065).round() as i32 + 32) as usize];
                if *cell & bit == 0 {
                    *cell |= bit;
                    axes[0].push([x, r]);
                }
            }
            if y > 0.29 && y < 1.65 && x < 1.25 * y && axes[1].len() < AXES {
                let r = if dy < 0. { -dx } else { dx };
                let bit = 1_u64 << (32 + (y / 0.065).round() as usize);
                let cell = &mut keys[((r / 0.065).round() as i32 + 32) as usize];
                if *cell & bit == 0 {
                    *cell |= bit;
                    axes[1].push([r, y]);
                }
            }
        }
    }
    if axes[0].is_empty() {
        axes[0].push([1.0, 0.0]);
    }
    if axes[1].is_empty() {
        axes[1].push([0.0, 1.0]);
    }

    let mut weights = [0.0_f64; 16];
    let mut offsets = [[0.; 2]; 16];
    let n = rel_neighbors.len().min(16);
    offsets[..n].copy_from_slice(&rel_neighbors[..n]);
    let mut w_sum = 0.0_f64;
    for (i, d) in rel_neighbors.iter().take(16).enumerate() {
        let w = (-0.17 * (d[0] * d[0] + d[1] * d[1])).exp();
        weights[i] = w;
        w_sum += w;
    }
    let inv_w_sum = if w_sum > 1e-12 { 1.0 / w_sum } else { 1.0 };

    let mut best = [1.0, 0.0, 0.0, 1.0];
    let mut best_cost = f64::INFINITY;

    let windows = angle_windows(hist, &scratch.table);
    let v_costs = &mut scratch.v_costs;
    let v_sh = &mut scratch.v_sh;
    v_costs.clear();
    v_sh.clear();
    for &v in &axes[1] {
        v_costs.push(angular_costs(&windows, v));
        v_sh.push((v[0] / v[1]).powi(2));
    }
    for u in &axes[0] {
        let u_cost = angular_costs(&windows, *u);
        let sh0 = (u[1] / u[0]).powi(2);
        for (vi, v) in axes[1].iter().enumerate() {
            let det = u[0] * v[1] - v[0] * u[1];
            if det <= 0.12 {
                continue;
            }
            let tang_cost = pair_cost(&u_cost, &v_costs[vi]);
            let shear = sh0 + v_sh[vi];
            // The omitted log and residual penalties are non-negative.
            if 0.0015 * shear + 0.46 * tang_cost >= best_cost {
                continue;
            }
            let penalty = 0.0015 * shear + 0.003 * det.ln().abs() + 0.46 * tang_cost;
            let fit = residual_sum(*u, *v, 1.0 / det, &offsets, &weights) * inv_w_sum;
            let cost = fit + penalty;
            if cost < best_cost {
                best_cost = cost;
                best = [u[0], v[0], u[1], v[1]];
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_residuals_match_ordered_scalar_at_half_integers_and_crop_edges() {
        let mut seed = 7_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 11) as f64 / (1_u64 << 53) as f64
        };
        for n in 0..=16 {
            for test in 0..128 {
                let (u, v) = if test == 0 {
                    ([1., 0.], [0., 1.])
                } else {
                    ([1. + next(), next() - 0.5], [next() - 0.5, 1. + next()])
                };
                let inv = 1. / (u[0] * v[1] - u[1] * v[0]);
                let mut offsets = [[0.; 2]; 16];
                let mut weights = [0.; 16];
                let mut reference = 0.;
                for i in 0..n {
                    let [x, y] = if test == 0 {
                        [i as f64 + 0.5, -0.5]
                    } else {
                        [next() * 8. - 4., next() * 8. - 4.]
                    };
                    offsets[i] = [x, y];
                    weights[i] = next();
                    let a = (v[1] * x - v[0] * y) * inv;
                    let b = (-u[1] * x + u[0] * y) * inv;
                    let da = a - a.round();
                    let db = b - b.round();
                    reference += (da * da + db * db).min(0.15) * weights[i];
                }
                assert_eq!(
                    residual_sum(u, v, inv, &offsets, &weights).to_bits(),
                    reference.to_bits()
                );
            }
        }
    }

    #[test]
    fn three_moments_match_direct_angular_loss() {
        let scratch = Scratch::new();
        for phase in 0..9 {
            let hist = core::array::from_fn(|i| ((i * 7 + phase) % 13) as f64 / 240.);
            let windows = angle_windows(&hist, &scratch.table);
            for a in -22..=22 {
                let u = [1., a as f64 / 18.];
                let cu = angular_costs(&windows, u);
                for b in -22..=22 {
                    let v = [b as f64 / 18., 1.];
                    if u[0] * v[1] - u[1] * v[0] <= 0.12 {
                        continue;
                    }
                    let actual = pair_cost(&cu, &angular_costs(&windows, v));
                    let mut expected = 0.;
                    for (&w, &(s, c)) in hist.iter().zip(&scratch.table) {
                        let direct = |[x, y]: [f64; 2]| (s * x - c * y).powi(2) / (x * x + y * y);
                        expected += w * direct(u).min(direct(v));
                    }
                    assert!((actual - expected).abs() < 4e-15, "{u:?} {v:?}");
                }
            }
        }
    }
    #[test]
    fn reused_basis_storage_has_no_cross_corner_history() {
        let mut scratch = Scratch::new();
        let mut border = Vec::new();
        for x in [0.291, 0.3, 0.5, 1., 1.6499] {
            for r in [1.2499 * x, -1.2499 * x] {
                border.push([x, r]);
                border.push([r, x]);
            }
        }
        let a = fit(&border[..16], &[0.1; BINS], &mut scratch);
        assert_eq!(fit(&[], &[0.; BINS], &mut scratch), [1., 0., 0., 1.]);
        assert_eq!(a, fit(&border[..16], &[0.1; BINS], &mut scratch));
    }
}
