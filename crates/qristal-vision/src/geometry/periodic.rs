//! Global pitch proposals for axis-aligned printed, displayed or resampled
//! symbols. A strong sensor lattice can hide the symbol's fundamental.
//! Correlation on the three measured finder patterns resolves the alias.
//! No quiet-zone size, image center, tile count or aspect ratio is assumed.
use super::{sample_projective_seed, FinderObs, PlanarHomography, ProjectedRead, Version};
use alloc::{vec, vec::Vec};
use core::f64::consts::TAU;
use qristal_codec::{
    decode_soft_grid_with_budget, probe_format_plausibility, ModuleOpticalContext, SoftGrid,
};
use qristal_hal::BudgetTracker;
use qristal_trace::SamplingSource;

mod registered;
const AREA: f64 = 0.46;

struct Spectrum {
    x: Vec<f64>,
    y: Vec<f64>,
}
fn gradients(gray: &[u8], w: usize, h: usize) -> Spectrum {
    let mut x = vec![0.; w];
    let mut y = vec![0.; h];
    for (r, row) in gray.chunks_exact(w).enumerate() {
        if r % ((h / 80).max(1)) == 0 {
            for (col, z) in x[1..].iter_mut().zip(row.windows(2)) {
                *col += f64::from(z[0].abs_diff(z[1]));
            }
        }
        if r > 0 {
            let above = &gray[(r - 1) * w..r * w];
            let mut sum = 0u32;
            for c in (0..w).step_by((w / 80).max(1)) {
                sum += u32::from(row[c].abs_diff(above[c]));
            }
            y[r] = f64::from(sum);
        }
    }
    Spectrum { x, y }
}

/// Evaluate the complex Fourier coefficient directly. Coordinates are the
/// pixel boundaries between samples i-1 and i. We correct the half-pixel
/// convention when converting the phase back to module centers.
fn response(signal: &[f64], p: f64) -> (f64, f64) {
    let (s, c) = (TAU / p).sin_cos();
    let (mut re, mut im) = (0., 0.);
    for &value in signal.iter().rev() {
        (re, im) = (re * c - im * s + value, re * s + im * c);
    }
    (re, im)
}
#[derive(Clone, Copy, Debug)]
struct Peak {
    strength: f64,
    pitch: f64,
    origin: [f64; 2],
}
impl Spectrum {
    fn peaks(&self, budget: &BudgetTracker<'_>) -> Vec<Peak> {
        let energy = self.x.iter().sum::<f64>() * self.y.iter().sum::<f64>();
        let side = self.x.len().min(self.y.len());
        if energy < 1. {
            return Vec::new();
        }
        let mut out = Vec::new();
        let end = (side / 2).min(193);
        for i in 20..=end {
            if i % 24 == 0 && !budget.can_afford_us(1000) {
                return Vec::new();
            }
            let pitch = side as f64 / i as f64;
            let x = response(&self.x, pitch);
            let y = response(&self.y, pitch);
            let strength = x.0.hypot(x.1) * y.0.hypot(y.1) / energy;
            if strength < 0.001 {
                continue;
            }
            let center =
                |(a, b): (f64, f64)| ((b.atan2(a) / TAU + 0.5) * pitch - 0.5).rem_euclid(pitch);
            out.push(Peak {
                strength,
                pitch,
                origin: [center(x), center(y)],
            });
        }
        out.sort_unstable_by(|a, b| b.strength.total_cmp(&a.strength));
        if out.first().is_none_or(|a| a.strength < 0.005) {
            out.clear();
        }
        out.truncate(7);
        out
    }
}
#[derive(Clone, Copy, Debug)]
struct Pose {
    errors: [u8; 3],
    n: usize,
    origin: [f64; 2],
    u: [f64; 2],
    v: [f64; 2],
}
impl Pose {
    /// A fully erased third finder may be predicted for sampling. Do not
    /// expose it as a measured landmark or a motion-registration anchor.
    fn finders(self) -> Vec<FinderObs> {
        let last = self.n - 4;
        [(3, 3), (last, 3), (3, last)]
            .into_iter()
            .zip(self.errors)
            .filter_map(|((c, r), error)| {
                if error > 13 {
                    return None;
                }
                let [cx, cy] =
                    [0, 1].map(|i| self.origin[i] + self.u[i] * c as f64 + self.v[i] * r as f64);
                Some(FinderObs {
                    cx,
                    cy,
                    size: 7. * self.u[0].hypot(self.u[1]),
                    score: 1. - f64::from(error) / 49.,
                    polarity: 0,
                    run_confirmed: false,
                    corners: None,
                })
            })
            .collect()
    }

    fn center(self, c: usize, r: usize) -> [f64; 2] {
        [0, 1].map(|i| self.origin[i] + c as f64 * self.u[i] + r as f64 * self.v[i])
    }

    // Timing runs separate sensor aliases and competing quarter turns.
    // Each stripe is outside the finder and format neighborhoods.
    fn cost(self, gray: &[u8], w: usize, h: usize) -> usize {
        let mut wrong = 0;
        for k in 8..self.n - 8 {
            for (x, y) in [(6, k), (k, 6)] {
                let [a, b] = self.center(x, y).map(|p| p.round() as usize);
                let black = gray[b.min(h - 1) * w + a.min(w - 1)] < 128;
                wrong += usize::from(black != (k % 2 == 0));
            }
        }
        self.errors.iter().map(|&e| usize::from(e)).sum::<usize>() + 35 * wrong / (self.n - 16)
    }

    fn pitch(self) -> f64 {
        self.u[0].hypot(self.u[1])
    }
    #[cfg(test)]
    fn integrate(
        self,
        gray: &[u8],
        w: usize,
        h: usize,
        budget: &BudgetTracker<'_>,
        collect: bool,
    ) -> Option<(SoftGrid, Vec<[f64; 2]>)> {
        self.integrate_at(gray, w, h, budget, collect, AREA)
    }
    /// Use the interior of each measured cell when the sensor pattern
    /// aliases the central pixel. Each returned coordinate is the centroid
    /// of the actual clipped pixel footprint. Only for a bimodal frame.
    fn integrate_at(
        self,
        gray: &[u8],
        w: usize,
        h: usize,
        budget: &BudgetTracker<'_>,
        collect: bool,
        radius_fraction: f64,
    ) -> Option<(SoftGrid, Vec<[f64; 2]>)> {
        let n = self.n;
        let pitch = self.pitch();
        if pitch < 3.0 || !budget.can_afford_us(200 + (n * n) as u64 / 10) {
            return None;
        }
        let radius = radius_fraction * pitch;
        let mut llr = Vec::with_capacity(n * n);
        let mut xy = if collect {
            Vec::with_capacity(n * n)
        } else {
            Vec::new()
        };
        let interval = |a: f64, limit: usize| {
            let lo = ((a - radius).ceil() as usize).min(limit);
            let hi = (((a + radius).floor() as usize).saturating_add(1)).min(limit);
            (lo, hi)
        };
        for r in 0..n {
            if r % 8 == 0 && !budget.can_afford_us(100) {
                return None;
            }
            for c in 0..n {
                let [x, y] = self.center(c, r);
                let (l, q) = interval(x, w);
                let (t, b) = interval(y, h);
                if q <= l || b <= t {
                    return None;
                }
                let mut sum = 0u64;
                for j in t..b {
                    sum += gray[j * w + l..j * w + q]
                        .iter()
                        .map(|&v| u64::from(v))
                        .sum::<u64>();
                }
                let avg = sum as f32 / ((b - t) * (q - l)) as f32;
                llr.push((avg - 127.5) / 22.);
                if collect {
                    xy.push([(l + q - 1) as f64 * 0.5, (t + b - 1) as f64 * 0.5]);
                }
            }
        }
        Some((SoftGrid { size: n, llr }, xy))
    }

    fn homography(self) -> Option<PlanarHomography> {
        let [x, y] = self.origin;
        let [a, b] = self.u;
        let [c, d] = self.v;
        PlanarHomography::from_module_map(
            Version::from_matrix_size(self.n)?,
            [a, c, x - 0.5 * (a + c), b, d, y - 0.5 * (b + d), 0., 0., 1.],
        )
    }
}

fn finder_errors(gray: &[u8], w: usize, h: usize, peak: Peak) -> Option<(usize, usize, Vec<u8>)> {
    let Peak {
        pitch: p,
        origin: [x, y],
        ..
    } = peak;
    let axis = |t: f64, size: usize| {
        (0..256)
            .map(|i| (t + p * i as f64).round() as usize)
            .take_while(|&i| i < size)
            .collect::<Vec<_>>()
    };
    let xs = axis(x, w);
    let ys = axis(y, h);
    let (a, b) = (xs.len(), ys.len());
    if a < 21 || b < 21 || a == 256 || b == 256 {
        return None;
    }
    let mut stripes = vec![0u8; a * b];
    for (r, &y) in ys.iter().enumerate() {
        let mut register = 0u8;
        for (c, &x) in xs.iter().enumerate() {
            register = ((register << 1) | u8::from(gray[y * w + x] < 128)) & 127;
            stripes[r * a + c] = register;
        }
    }
    // Per-position Hamming error of an entire 7x7 finder, independent
    // of its role or orientation. Only compare spatially compatible triples.
    let mut err = vec![49u8; a * b];
    for r in 0..b - 6 {
        for c in 0..a - 6 {
            let offset = r * a + c + 6;
            let mut mismatch = 0;
            for (i, expected) in [127, 65, 93, 93, 93, 65, 127].into_iter().enumerate() {
                mismatch += (stripes[offset + i * a] ^ expected).count_ones();
            }
            err[r * a + c] = mismatch as u8;
        }
    }
    Some((a, b, err))
}

fn hypotheses(
    gray: &[u8],
    w: usize,
    h: usize,
    peak: Peak,
    poses: &mut Vec<Pose>,
    budget: &BudgetTracker<'_>,
) {
    let Some((a, b, err)) = finder_errors(gray, w, h, peak) else {
        return;
    };
    for r in 0..b - 6 {
        if r % 8 == 0 && !budget.can_afford_us(650) {
            return;
        }
        for c in 0..a - 6 {
            let i = r * a + c;
            if err[i] > 16 {
                continue;
            }
            // Start at TL, or at TR when the TL finder is occluded.
            // Two clean 7x7 patterns can supply the pitch, span and role
            // hypothesis. The verifier still sees every actual module.
            for missing_tl in [false, true] {
                if missing_tl && err[i] > 4 {
                    continue;
                }
                for (ux, uy) in [(1, 0), (0, 1), (-1, 0), (0, -1)] {
                    let vx = -uy;
                    let vy = ux;
                    let sx = ux + vx;
                    let sy = uy + vy;
                    let horizontal = if missing_tl { -ux + vx } else { sx };
                    let vertical = if missing_tl { -uy + vy } else { sy };
                    let cols = if horizontal > 0 { a - 7 - c } else { c };
                    let rows = if vertical > 0 { b - 7 - r } else { r };
                    for span in (14..=cols.min(rows).min(170)).step_by(4) {
                        let d = span as i32;
                        let cx = c as i32 - if missing_tl { ux * d } else { 0 };
                        let cy = r as i32 - if missing_tl { uy * d } else { 0 };
                        let error =
                            |dx, dy| err[((cy + dy * d) as usize) * a + (cx + dx * d) as usize];
                        let (tl, tr, bl) = (error(0, 0), error(ux, uy), error(vx, vy));
                        let residual = tl + tr + bl;
                        if missing_tl {
                            if tl <= 16 || tr + bl > 4 {
                                continue;
                            }
                        } else if (residual > 42 || tr.max(bl) > 19) && tl + tr.min(bl) > 4 {
                            continue;
                        }
                        let p = peak.pitch;
                        let origin = [
                            peak.origin[0] + p * (cx + 3 - 3 * sx) as f64,
                            peak.origin[1] + p * (cy + 3 - 3 * sy) as f64,
                        ];
                        poses.push(Pose {
                            n: span + 7,
                            errors: [tl, tr, bl],
                            origin,
                            u: [ux as f64 * p, uy as f64 * p],
                            v: [vx as f64 * p, vy as f64 * p],
                        });
                        if poses.len() >= 128 {
                            return;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
fn probe(
    gray: &[u8],
    w: usize,
    h: usize,
    budget: &BudgetTracker<'_>,
    collect: bool,
) -> Option<(ProjectedRead, Vec<FinderObs>)> {
    probe_with_observations(gray, w, h, budget, collect, false, None).map(|x| (x.read, x.finders))
}
pub(crate) fn probe_with_observations(
    gray: &[u8],
    w: usize,
    h: usize,
    budget: &BudgetTracker<'_>,
    collect: bool,
    record: bool,
    mut measurements: Option<&mut Vec<PlanarHomography>>,
) -> Option<registered::Read> {
    if w.min(h) < 64 || w.checked_mul(h)? != gray.len() || !budget.can_afford_us(2200) {
        return None;
    }
    let mut poses = Vec::new();
    let spectrum = gradients(gray, w, h);
    let peaks = spectrum.peaks(budget);
    for peak in &peaks {
        if poses.len() >= 128 || !budget.can_afford_us(900) {
            break;
        }
        hypotheses(gray, w, h, *peak, &mut poses, budget);
    }
    if !budget.can_afford_us(600) {
        return None;
    }
    poses.sort_by_cached_key(|p| p.cost(gray, w, h));
    let mut soft_slots = 2;
    let sampler = registered::Sampler {
        gray,
        w,
        h,
        budget,
        collect,
        record,
    };
    let mut first = None;
    for (i, pose) in poses.iter().copied().take(5).enumerate() {
        if !budget.can_afford_us(250) {
            return None;
        }
        let Some(hom) = pose.homography() else {
            continue;
        };
        if let Some((d, g, c)) = sample_projective_seed(&hom, gray, w, h, budget, collect) {
            return Some(registered::Read {
                read: ProjectedRead {
                    aperture: None,
                    hit: (d, hom, g, c),
                    sampling: SamplingSource::Adaptive,
                },
                finders: pose.finders(),
                channel: "periodic-grid",
                cells: None,
            });
        }
        let Some(source) = sampler.sample(pose, AREA, true) else {
            continue;
        };
        let soft = &source.signal;
        let (m, t) = soft.structure_match_ratio(0.2);
        if t == 0 || 10 * m < 7 * t || !probe_format_plausibility(soft) {
            continue;
        }
        if 20 * m >= 17 * t {
            if let Some(out) = measurements.as_deref_mut() {
                out.push(hom);
            }
        }
        let rescue = soft_slots > 0 && 20 * m >= 17 * t && budget.can_afford_us(2500);
        let ctx = ModuleOpticalContext::with_ledger(soft, Some(budget.verification_ledger()));
        let ctx = if rescue {
            soft_slots -= 1;
            ctx
        } else {
            ctx.bounded_only()
        };
        let start = budget.elapsed_us();
        if let Some(d) = decode_soft_grid_with_budget(&ctx, rescue, Some(budget)) {
            let cells = sampler.ordinary(&source, budget.elapsed_us().saturating_sub(start));
            return source.success(d, "periodic-area", cells);
        }
        if i == 0 {
            first = Some(source);
        }
    }
    sampler.pool(&poses).or_else(|| sampler.temper(first?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;
    use qristal_codec::{encode_str, EcLevel, EncodeOptions};
    use qristal_hal::{BudgetPolicy, FixedClock};
    #[test]
    fn recovers_translated_pitch_and_physical_centers_in_all_quarter_turns() {
        let version = Version::new(3).unwrap();
        let qr = encode_str(
            "pitch",
            EncodeOptions {
                version: Some(version),
                ec_level: EcLevel::H,
                mask: Some(2),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let (w, h, p, left, top) = (396, 420, 9, 77, 46);
        let n = qr.size;
        for turn in 0..4 {
            let rot = |x: usize, y: usize| match turn {
                0 => (x, y),
                1 => (n - 1 - y, x),
                2 => (n - 1 - x, n - 1 - y),
                _ => (y, n - 1 - x),
            };
            let mut gray = vec![246; w * h];
            for (i, &b) in qr.modules.iter().enumerate() {
                if b == 0 {
                    continue;
                }
                let (x, y) = rot(i % n, i / n);
                for r in top + y * p..top + (y + 1) * p {
                    let start = r * w + left + x * p;
                    gray[start..start + p].fill(9);
                }
            }
            let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
            let (read, finders) = probe(&gray, w, h, &budget, true).unwrap();
            assert_eq!(read.sampling, SamplingSource::Adaptive);
            let (d, hom, g, xy) = read.hit;
            assert_eq!(d.raw_bytes, b"pitch");
            assert_eq!(finders.len(), 3);
            assert_eq!(hom.version, version);
            assert_eq!(xy.len(), n * n);
            for (i, &[x, y]) in xy.iter().enumerate() {
                let (a, b) = rot(i % n, i / n);
                assert!((x - (left + a * p + 4) as f64).abs() < 0.1);
                assert!((y - (top + b * p + 4) as f64).abs() < 0.1);
            }
            let original = crate::chart_atlas::sample_adaptive_soft_grid(&gray, w, h, &xy, n, None);
            assert_eq!(original.llr, g.llr);
            let stop = AtomicBool::new(true);
            let abort = BudgetTracker::with_abort(
                &FixedClock(0),
                BudgetPolicy::realtime_42ms(),
                Some(&stop),
            );
            assert!(probe(&gray, w, h, &abort, false).is_none());
            assert!(probe(&gray[1..], w, h, &budget, false).is_none());
            // A grid hypothesis can be sufficient with a missing finder.
            // Only the two observed rings belong in the detector trace.
            for (dx, dy) in [(0, 0), (n - 7, 0), (0, n - 7)] {
                let mut clipped = gray.clone();
                for v in dy..dy + 7 {
                    for u in dx..dx + 7 {
                        let (x, y) = rot(u, v);
                        for r in top + y * p..top + (y + 1) * p {
                            let start = r * w + left + x * p;
                            clipped[start..start + p].fill(246);
                        }
                    }
                }
                let (hit, measured) = probe(&clipped, w, h, &budget, true).unwrap();
                let d = hit.hit.0;
                assert_eq!(d.raw_bytes, b"pitch");
                assert_eq!(measured.len(), 2);
                let (x, y) = rot(dx + 3, dy + 3);
                assert!(measured.iter().all(|f| (f.cx - (left + x * p + 4) as f64)
                    .hypot(f.cy - (top + y * p + 4) as f64)
                    > 7. * p as f64));
            }
        }
    }
    #[test]
    fn area_read_integrates_the_measured_pixels_instead_of_copying_the_center() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let n = 21;
        let w = 10 * n;
        let mut gray = vec![225; w * w];
        let pose = Pose {
            n,
            origin: [4.5, 4.5],
            u: [10., 0.],
            v: [0., 10.],
            errors: [0; 3],
        };
        for r in 0..n {
            for c in 0..n {
                for y in 4..6 {
                    for x in 4..6 {
                        gray[(r * 10 + y) * w + c * 10 + x] = 0;
                    }
                }
            }
        }
        let (g, xy) = pose.integrate(&gray, w, w, &budget, true).unwrap();
        assert_eq!(xy[3 * n + 5], [54.5, 34.5]);
        assert!(g
            .llr
            .iter()
            .all(|&z| (z - (216. - 127.5) / 22.).abs() < 1e-6));
        let single = crate::chart_atlas::sample_adaptive_soft_grid(&gray, w, w, &xy, n, None);
        assert_ne!(single.llr, g.llr);
        let (h, hidden) = pose.integrate(&gray, w, w, &budget, false).unwrap();
        assert_eq!(h.llr, g.llr);
        assert!(hidden.is_empty());
        let step = Pose {
            origin: [0.5, 0.5],
            ..pose
        };
        let (_, xy) = step.integrate(&gray, w, w, &budget, true).unwrap();
        assert_eq!(xy[0], [2.5, 2.5]);
    }

    #[test]
    fn a_strong_one_dimensional_period_is_insufficient() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let stripes: Vec<u8> = (0..256 * 256)
            .map(|i| if i % 16 < 8 { 0 } else { 255 })
            .collect();
        assert!(probe(&stripes, 256, 256, &budget, true).is_none());
        assert!(probe(&vec![100; 256 * 256], 256, 256, &budget, true).is_none());
    }
}
