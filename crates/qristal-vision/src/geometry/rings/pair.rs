//! Reobserve a missing ring across a foreshortened plane. Coordinates below
//! use the line through the two observed centers as the local u axis. Its
//! derivative at each end gives the projective, not arithmetic, mean pitch.
//! A true diagonal pair is left to the general two-finder hypothesis.
use super::{
    compute_dlt_homography, map_homography, orient_finder_quad_corners, quad,
    sample_gray_bilinear_clamped, Hom, Pt, Source, Version,
};
use crate::geometry::{closest_qr_version, FinderObs, ProjectedRead};
use alloc::vec::Vec;
use qristal_hal::BudgetTracker;

fn quad_axes(f: &FinderObs, axis: Pt) -> Option<(f64, f64, [Pt; 4])> {
    let q = orient_finder_quad_corners(f, axis, (-axis.1, axis.0))?;
    let u = (
        0.5 * (q[1].0 + q[2].0 - q[0].0 - q[3].0),
        0.5 * (q[1].1 + q[2].1 - q[0].1 - q[3].1),
    );
    let v = (
        0.5 * (q[2].0 + q[3].0 - q[0].0 - q[1].0),
        0.5 * (q[2].1 + q[3].1 - q[0].1 - q[1].1),
    );
    let span = u.0 * axis.0 + u.1 * axis.1;
    let h = v.1 * axis.0 - v.0 * axis.1;
    (span > 20. && h > 9. && span > 0.965 * u.0.hypot(u.1)).then_some((span, h, q))
}

fn pair_dlt(qa: [Pt; 4], qb: [Pt; 4], n: f64) -> Option<Hom> {
    let mut corrs = Vec::new();
    for (offset, q) in [(0., qa), (n - 7., qb)] {
        for ((x, y), p) in [(0., 0.), (7., 0.), (7., 7.), (0., 7.)].into_iter().zip(q) {
            corrs.push(((x + offset, y), p));
        }
    }
    compute_dlt_homography(&corrs)
}

const R: i32 = 12;
const D: usize = (R as usize + 8) * 2 + 1;
const STRIDE: usize = D + 2;

struct HalfGrid(Vec<[f64; 2]>);

impl HalfGrid {
    fn new() -> Self {
        Self(vec![[0.; 2]; STRIDE * STRIDE])
    }
    /// A candidate offset may have either half-module phase on each
    /// axis. Adjacent QR modules are two samples apart. Keep the four
    /// prefix sums interleaved, with two zero rows and columns as padding.
    #[inline]
    fn put(&mut self, x: usize, y: usize, value: f64) {
        let i = (y + 2) * STRIDE + x + 2;
        for (j, p) in [value, value * value].into_iter().enumerate() {
            self.0[i][j] =
                p + self.0[i - 2][j] + self.0[i - 2 * STRIDE][j] - self.0[i - 2 * STRIDE - 2][j];
        }
    }
    #[inline]
    fn square(&self, x: usize, y: usize, size: usize, j: usize) -> f64 {
        let a = y * STRIDE + x;
        let b = a + 2 * size * STRIDE;
        self.0[b + 2 * size][j] - self.0[b][j] - self.0[a + 2 * size][j] + self.0[a][j]
    }
    #[inline]
    fn moments(&self, x: usize, y: usize) -> (f64, f64, f64) {
        let sum = self.square(x, y, 9, 0);
        let energy = self.square(x, y, 9, 1);
        // 9x9 includes the white separator. The 33 dark sites are
        // precisely square(7) minus square(5) plus square(3).
        let dark = self.square(x + 2, y + 2, 7, 0) - self.square(x + 4, y + 4, 5, 0)
            + self.square(x + 6, y + 6, 3, 0);
        (33. * sum - 81. * dark, sum, energy)
    }
}

/// Normalized cross-correlation on the projected half-module grid.
/// Reuse the same O(D^2) scratch storage over all pair hypotheses.
fn search_third(
    s: &Source<'_>,
    m: &Hom,
    u: f64,
    v: f64,
    plane: &mut HalfGrid,
) -> Option<(f64, f64, f64)> {
    for y in 0..D {
        for x in 0..D {
            let (px, py) = map_homography(
                m,
                u + 0.5 * (x as f64 - R as f64 - 8.),
                v + 0.5 * (y as f64 - R as f64 - 8.),
            )?;
            plane.put(x, y, sample_gray_bilinear_clamped(s.img, s.w, s.h, px, py));
        }
    }
    let mut best = (-1., 0., 0.);
    for y in 0..=2 * R as usize {
        for x in 0..=2 * R as usize {
            let (dot, tot, energy) = plane.moments(x, y);
            let var = 81. * energy - tot * tot;
            if var < 81. * 81. * 100. {
                continue;
            }
            let dx = x as f64 - R as f64;
            let dy = y as f64 - R as f64;
            let corr = dot / (var * 33. * 48.).sqrt() - 0.00025 * (dx * dx + dy * dy);
            if corr > best.0 {
                best = (corr, 0.5 * dx, 0.5 * dy);
            }
        }
    }
    Some(best)
}

/// Precompose m with a shear and a scale fixing all points at v = 3.5.
/// The recovered center at v = n - 3.5 moves by (dx,dy) in source modules.
/// The next fit uses image measurements on all three rings.
fn shift_bottom(m: &Hom, dx: f64, dy: f64, n: f64) -> Hom {
    let mut p = *m;
    for i in [0, 3, 6] {
        let a = (dx * m[i] + dy * m[i + 1]) / (n - 7.);
        p[i + 1] += a;
        p[i + 2] -= 3.5 * a;
    }
    p
}

/// If the third finder is below the second one, QR coordinates map to
/// the pair's local frame by (u,v) -> (n-v,u).
fn rotate_ccw(m: &Hom, n: f64) -> Hom {
    let mut p = *m;
    for i in [0, 3, 6] {
        p[i] = m[i + 1];
        p[i + 1] = -m[i];
        p[i + 2] = m[i + 2] + n * m[i];
    }
    p
}

pub(crate) fn recover_adjacent(
    a: &FinderObs,
    b: &FinderObs,
    gray: &[u8],
    w: usize,
    h: usize,
    budget: &BudgetTracker<'_>,
    collect: bool,
) -> Option<(ProjectedRead, [FinderObs; 3])> {
    if w < 2 || h < 2 || w.checked_mul(h)? != gray.len() || !budget.can_afford_us(3000) {
        return None;
    }
    let (d, e) = (b.cx - a.cx, b.cy - a.cy);
    let span = d.hypot(e);
    let axis = (d / span, e / span);
    let (wa, ha, qa) = quad_axes(a, axis)?;
    let (wb, hb, qb) = quad_axes(b, axis)?;
    if (ha + hb) / (wa + wb) > 0.95 || span < 1.55 * wa.max(wb) || wa.max(wb) / wa.min(wb) > 2.0 {
        return None;
    }
    // On a projective line, the secant slope equals the geometric
    // mean of the two endpoint derivatives. Finite finder sides are
    // noisy approximations, hence the neighbouring version tests.
    let size = 7. + 7. * span / (wa * wb).sqrt();
    if size > 78. {
        return None;
    }
    let src = Source {
        img: gray,
        w,
        h,
        focused: false,
    };
    let v0 = closest_qr_version(size).0 as i16;
    let mut candidates = Vec::new();
    let flip = |q: [Pt; 4]| [q[2], q[3], q[0], q[1]];
    let mut plane = HalfGrid::new();
    for (a0, b0, first, second) in [(qa, qb, *a, *b), (flip(qb), flip(qa), *b, *a)] {
        for off in [0, -1, 1, -2, 2] {
            if !budget.can_afford_us(1500) {
                break;
            }
            let Some(ver) = Version::new((v0 + off).clamp(0, 41) as u8) else {
                continue;
            };
            let n = ver.matrix_size() as f64;
            let Some(mut fit) = pair_dlt(a0, b0, n) else {
                continue;
            };
            for _ in 0..2 {
                let Some(g) = src.refine_with(&fit, &[(3.5, 3.5), (n - 3.5, 3.5)], budget) else {
                    break;
                };
                fit = g;
            }
            if quad(&fit, n).is_none() {
                continue;
            }
            for right in [false, true] {
                let u = if right { n - 3.5 } else { 3.5 };
                let v = n - 3.5;
                let Some((score, du, dv)) = search_third(&src, &fit, u, v, &mut plane) else {
                    continue;
                };
                if score < 0.42 {
                    continue;
                }
                let mut m = shift_bottom(&fit, du, dv, n);
                if right {
                    m = rotate_ccw(&m, n);
                }
                // Record the winning offset *before* the final homography
                // refinements. It is an NCC peak, not a detected quad.
                candidates.push((score, ver, m, first, second, fit, right, u + du, v + dv));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (score, ver, mut m, first, second, fit, right, u, v) in candidates.into_iter().take(4) {
        if !budget.can_afford_us(750) {
            break;
        }
        let n = ver.matrix_size();
        for _ in 0..3 {
            let Some(refined) = src.refine(&m, n as f64, budget) else {
                break;
            };
            m = refined;
        }
        if let Some(hit) = src.verify(ver, m, 0.8, budget, collect) {
            // These five sites are already on the sampled grid. Report
            // the aperture of the finder (7 modules) along its two axes.
            let (cx, cy) = map_homography(&fit, u, v)?;
            let span = |x: f64, y: f64| {
                let (a, b) = map_homography(&fit, u - x, v - y)?;
                let (c, d) = map_homography(&fit, u + x, v + y)?;
                Some((a - c).hypot(b - d))
            };
            let peak = FinderObs {
                cx,
                cy,
                size: 0.5 * (span(3.5, 0.)? + span(0., 3.5)?),
                score,
                polarity: first.polarity,
                run_confirmed: false,
                corners: None,
            };
            let ordered = if right {
                [second, peak, first]
            } else {
                [first, second, peak]
            };
            return Some((hit, ordered));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use core::sync::atomic::AtomicBool;
    use qristal_codec::{encode_str, EcLevel, EncodeOptions};
    use qristal_hal::{BudgetPolicy, FixedClock};
    use qristal_trace::SamplingSource;

    #[test]
    fn all_half_phases_match_direct_normalized_pattern_terms() {
        let mut grid = HalfGrid::new();
        let mut raw = [0.; D * D];
        let mut seed = 291737u32;
        for _ in 0..8 {
            for y in 0..D {
                for x in 0..D {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let sample = 255. * f64::from(seed) / f64::from(u32::MAX);
                    grid.put(x, y, sample);
                    raw[y * D + x] = sample;
                }
            }
            for y in 0..=2 * R as usize {
                for x in 0..=2 * R as usize {
                    let (mut dot, mut sum, mut energy) = (0., 0., 0.);
                    for row in 0..9usize {
                        for col in 0..9usize {
                            let p = raw[(y + 2 * row) * D + x + 2 * col];
                            let r = col.abs_diff(4).max(row.abs_diff(4));
                            dot += if r == 4 || r == 2 { 33. * p } else { -48. * p };
                            sum += p;
                            energy += p * p;
                        }
                    }
                    let (a, b, c) = grid.moments(x, y);
                    assert!(
                        (a - dot).abs() < 1e-7
                            && (b - sum).abs() < 1e-8
                            && (c - energy).abs() < 1e-6
                    );
                }
            }
        }
    }

    #[test]
    fn reobserves_both_roles_and_input_orders_on_compressed_planes() {
        let version = Version::new(4).unwrap();
        let qr = encode_str(
            "third finder",
            EncodeOptions {
                version: Some(version),
                ec_level: EcLevel::Q,
                mask: Some(3),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = qr.size;
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let cancel = AtomicBool::new(true);
        let abort =
            BudgetTracker::with_abort(&FixedClock(0), BudgetPolicy::realtime_42ms(), Some(&cancel));
        for (sx, sy) in [(10, 5), (5, 10)] {
            let (w, h) = ((n + 8) * sx, (n + 8) * sy);
            let mut gray = vec![243; w * h];
            for (i, &b) in qr.modules.iter().enumerate() {
                if b == 0 {
                    continue;
                }
                let (x, y) = ((i % n + 4) * sx, (i / n + 4) * sy);
                for row in y..y + sy {
                    gray[row * w + x..row * w + x + sx].fill(9);
                }
            }
            let finder = |x: usize, y: usize| {
                let l = ((x + 4) * sx) as f64 - 0.5;
                let t = ((y + 4) * sy) as f64 - 0.5;
                let r = l + (7 * sx) as f64;
                let b = t + (7 * sy) as f64;
                FinderObs {
                    cx: (l + r) / 2.,
                    cy: (t + b) / 2.,
                    size: (r - l + b - t) / 2.,
                    score: 1.,
                    polarity: 0,
                    run_confirmed: true,
                    corners: Some([(l, t), (r, t), (r, b), (l, b)]),
                }
            };
            let tl = finder(0, 0);
            let tr = finder(n - 7, 0);
            let bl = finder(0, n - 7);
            let pose = crate::geometry::ThreeFinderPose {
                tl,
                tr,
                bl,
                avg_finder_px: tl.size,
                est_version: version,
            };
            let score = crate::geometry::local_border_contrast;
            let base = score(&pose, (&gray, w, h));
            assert!(base > 0.0);
            // Cyclically relabelling the same three observations destroys the
            // local inside/outside evidence. Inverting both sign and pixels
            // preserves it.
            for wrong in [
                crate::geometry::ThreeFinderPose {
                    tl: tr,
                    tr: bl,
                    bl: tl,
                    ..pose
                },
                crate::geometry::ThreeFinderPose {
                    tl: bl,
                    tr: tl,
                    bl: tr,
                    ..pose
                },
            ] {
                assert!(score(&wrong, (&gray, w, h)) < base);
            }
            let mut reverse = pose;
            for f in [&mut reverse.tl, &mut reverse.tr, &mut reverse.bl] {
                f.polarity = 1;
            }
            let inverted: Vec<u8> = gray.iter().map(|&x| 255 - x).collect();
            assert!((score(&reverse, (&inverted, w, h)) - base).abs() < 1e-6);
            assert_eq!(score(&pose, (&gray[1..], w, h)), 0.);
            let other = if sx > sy { tr } else { bl };
            for (a, b) in [(tl, other), (other, tl)] {
                let (read, ordered) = recover_adjacent(&a, &b, &gray, w, h, &budget, true).unwrap();
                for (obs, expected) in ordered.iter().zip([tl, tr, bl]) {
                    assert!(
                        (obs.cx - expected.cx).hypot(obs.cy - expected.cy)
                            < 0.6 * sx.min(sy) as f64
                    );
                }
                assert_eq!(ordered.iter().filter(|f| f.corners.is_none()).count(), 1);
                assert_eq!(read.sampling, SamplingSource::Adaptive);
                let (d, hom, g, xy) = read.hit;
                assert_eq!(d.raw_bytes, b"third finder");
                assert_eq!(hom.version, version);
                assert_eq!(xy.len(), n * n);
                let sampled =
                    crate::chart_atlas::sample_adaptive_soft_grid(&gray, w, h, &xy, n, None);
                assert_eq!(sampled.llr, g.llr);
                for (i, &[x, y]) in xy.iter().enumerate() {
                    assert!((x - ((i % n) as f64 + 4.5) * sx as f64 + 0.5).abs() < 0.55);
                    assert!((y - ((i / n) as f64 + 4.5) * sy as f64 + 0.5).abs() < 0.55);
                }
            }
            assert!(recover_adjacent(&tl, &other, &gray, w, h, &abort, true).is_none());
            assert!(recover_adjacent(&tl, &other, &gray[1..], w, h, &budget, true).is_none());
            assert!(recover_adjacent(&tl, &tl, &gray, w, h, &budget, true).is_none());
            gray.fill(245);
            assert!(recover_adjacent(&tl, &other, &gray, w, h, &budget, true).is_none());
        }
    }
}
