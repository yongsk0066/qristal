//! A second way to observe an oriented module chart in the same window.
//! Aggregate signed normal derivatives across prospective outer edges.
//! Unlike a carrier peak this survives strong attenuation of the pitch.
//! The quadrilateral supplies only a seed. Both matrix size and handed
//! roles have to be measured again, before taking any code decision.
use super::{
    compute_dlt_homography, map_homography, quad, Hom, ProjectedRead, Pt, Source, Version,
};
use crate::geometry::FinderObs;
use qristal_hal::BudgetTracker;

pub(crate) struct Located {
    pub read: ProjectedRead,
    pub finders: [FinderObs; 3],
    pub evidence: qristal_trace::BoundaryEvidence,
}

#[derive(Clone, Copy)]
struct Edge {
    position: [f32; 2],
    gradient: [f32; 2],
}
#[derive(Clone, Copy, Debug)]
struct Support {
    corners: [Pt; 4],
    angle: f64,
    merit: f64,
}

struct Envelope {
    edges: Vec<Edge>,
    origin: [f64; 2],
    step: f64,
    support: f32,
}

const SIDE: usize = 128;
const M: usize = 168;
const COUNT: usize = 2 * M + 1;
impl Envelope {
    fn probe(
        sensor: &Source<'_>,
        [left, top, w, h]: [usize; 4],
        budget: &BudgetTracker<'_>,
    ) -> Option<Self> {
        let step = w.min(h) as f64 / SIDE as f64;
        if step < 1.
            || left.checked_add(w)? > sensor.w
            || top.checked_add(h)? > sensor.h
            || w.max(h) > 2 * w.min(h)
        {
            return None;
        }
        let (u, v) = (
            (w as f64 / step).round() as usize,
            (h as f64 / step).round() as usize,
        );
        let ox = left as f64 - 0.5;
        let oy = top as f64 - 0.5;
        let mut lines = vec![0f32; 3 * u];
        let mut energy = 0.;
        let mut fourth = 0.;
        let mut edges = Vec::with_capacity((u - 2) * (v - 2));
        for y in 0..v {
            if y % 16 == 0 && !budget.has_time_budget() {
                return None;
            }
            let xrow = y % 3 * u;
            let yy = oy + (y as f64 + 0.5) * step;
            for x in 0..u {
                let xx = ox + (x as f64 + 0.5) * step;
                lines[xrow + x] =
                    super::sample_gray_bilinear_clamped(sensor.img, sensor.w, sensor.h, xx, yy)
                        as f32;
            }
            if y < 2 {
                continue;
            }
            let mid = (y - 1) % 3 * u;
            let last = (y - 2) % 3 * u;
            for x in 1..u - 1 {
                let a = lines[mid + x + 1] - lines[mid + x - 1];
                let b = lines[xrow + x] - lines[last + x];
                energy += a * a + b * b;
                fourth += (a * a + b * b).powi(2);
                edges.push(Edge {
                    position: [
                        x as f32 + 0.5 - u as f32 / 2.,
                        y as f32 - 0.5 - v as f32 / 2.,
                    ],
                    gradient: [a, b],
                });
            }
        }
        let floor = energy / (edges.len() as f32);
        if floor < 12. {
            return None;
        }
        edges.retain(|e| {
            let [a, b] = e.gradient;
            a * a + b * b > floor
        });
        if edges.len() < 48 {
            return None;
        }
        Some(Self {
            edges,
            support: floor * energy / fourth,
            origin: [ox + step * u as f64 * 0.5, oy + step * v as f64 * 0.5],
            step,
        })
    }

    fn locate(&self, paper: bool, budget: &BudgetTracker<'_>) -> Option<[Option<Support>; 2]> {
        // 128 x 256 bounding rectangle. Even the furthest sample is
        // less than 144 bins from the origin at any tested orientation.
        let mut candidate: [Option<Support>; 2] = [None; 2];
        let mut seed = 0.;
        for i in 0..(if paper { 53 } else { 48 }) {
            if i % 2 == 0 && !budget.can_afford_us(600) {
                return None;
            }
            if i == 48 {
                seed = candidate[1]?.angle;
            }
            let width = core::f64::consts::FRAC_PI_2 / 48.;
            let angle = if i < 48 {
                i as f64 * width
            } else {
                seed + (i as f64 - 50.) * 0.35 * width
            };
            let (s, c) = angle.sin_cos();
            let (u, v) = (c as f32, s as f32);
            let mut a = [0f32; COUNT];
            let mut b = [0f32; COUNT];
            for &Edge {
                position: [x, y],
                gradient: [gx, gy],
            } in &self.edges
            {
                let add = |p: f32, g: f32, acc: &mut [f32; COUNT]| {
                    let t = p + M as f32;
                    let j = t as usize;
                    let v = g * (t - j as f32);
                    acc[j] += g - v;
                    acc[j + 1] += v;
                };
                add(x * u + y * v, gx * u + gy * v, &mut a);
                add(y * u - x * v, gy * u - gx * v, &mut b);
            }
            if paper {
                for x in a.iter_mut().chain(b.iter_mut()) {
                    *x = -*x;
                }
            }
            // One transform, two support statistics. An edge-rich
            // background can bias the coverage estimate outwards.
            // For a bright surround, the detected plateau is itself
            // the exterior and only the local edge statistic is needed.
            for (id, slot) in candidate.iter_mut().enumerate().skip(usize::from(paper)) {
                let Some((m, x0, x1)) = bounds(&a, id == 0) else {
                    continue;
                };
                let Some((n, y0, y1)) = bounds(&b, id == 0) else {
                    continue;
                };
                let (w, h) = (x1 - x0, y1 - y0);
                let ratio = w.min(h) / w.max(h);
                if ratio < 0.45 {
                    continue;
                }
                let merit = (m * n).sqrt() * ratio.powf(0.38);
                if slot.is_none_or(|c| merit > c.merit) {
                    let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)].map(|(x, y)| {
                        (
                            self.origin[0] + self.step * (c * x - s * y),
                            self.origin[1] + self.step * (s * x + c * y),
                        )
                    });
                    *slot = Some(Support {
                        corners,
                        angle,
                        merit,
                    });
                }
            }
        }
        Some(candidate)
    }
}

fn bounds(a: &[f32; COUNT], wide: bool) -> Option<(f64, f64, f64)> {
    let at = |i: usize| 0.25 * (a[i - 1] + a[i + 1]) + 0.5 * a[i];
    let (mut low, mut high) = (M, M);
    if wide {
        // A single finder also has four strong sides. A supporting
        // line should put most other projected gradients on its inside.
        // Let the filtered peak extend two bins without penalizing it.
        let mut total = 0.;
        let mut mass = [0.; COUNT];
        for (m, &x) in mass.iter_mut().zip(a) {
            total += x.abs();
            *m = total;
        }

        let (mut left, mut right) = (0., 0.);
        for i in 2..COUNT - 2 {
            let u = at(i);
            if u < 0. {
                let value = (-u) * (total - mass[i - 2]);
                if value > left {
                    low = i;
                    left = value;
                }
            } else {
                let value = u * mass[i + 2];
                if value > right {
                    high = i;
                    right = value;
                }
            }
        }
    } else {
        for i in 2..COUNT - 2 {
            if i < M + 16 && at(i) < at(low) {
                low = i;
            }
            if i >= M - 16 && at(i) > at(high) {
                high = i;
            }
        }
    }
    if high < low + 15 || at(low) >= 0. || at(high) <= 0. {
        return None;
    }
    let center = |i: usize| {
        let (p, q, r) = (at(i - 1), at(i), at(i + 1));
        let h = 2. * (p + r - 2. * q);
        let shift = if h.abs() <= 1e-6 {
            0.
        } else {
            ((p - r) / h).clamp(-0.5, 0.5)
        };
        (i as f64 - M as f64) + f64::from(shift)
    };
    Some((f64::from(at(high) - at(low)), center(low), center(high)))
}

#[derive(Clone, Copy)]
struct Address {
    version: Version,
    score: f64,
    rotation: usize,
    margin: usize,
    matrix: Hom,
}

impl Source<'_> {
    fn optical_point(&self, m: &Hom, x: f64, y: f64) -> Option<f64> {
        let (a, b) = map_homography(m, x, y)?;
        if !(a >= 0. && b >= 0. && a <= (self.w - 1) as f64 && b <= (self.h - 1) as f64) {
            return None;
        }
        Some(super::sample_gray_bilinear_clamped(
            self.img, self.w, self.h, a, b,
        ))
    }
    fn ring_correlation(&self, m: &Hom, x: f64, y: f64) -> Option<f64> {
        let (mut sum, mut dark, mut sq) = (0., 0., 0.);
        for v in -4i32..=4 {
            for u in -4i32..=4 {
                let z = self.optical_point(m, x + f64::from(u), y + f64::from(v))?;
                sum += z;
                sq += z * z;
                if matches!(u.abs().max(v.abs()), 0 | 1 | 3) {
                    dark += z;
                }
            }
        }
        let d = 33. * sum - 81. * dark;
        let den = (81. * sq - sum * sum).max(4. * 81. * 81.);
        Some(d / (33. * 48. * den).sqrt())
    }
    fn address(
        &self,
        boundary: [Pt; 4],
        paper: bool,
        budget: &BudgetTracker<'_>,
        trials: &mut usize,
    ) -> Option<Address> {
        let step = |a, b| {
            let (x, y): Pt = boundary[a];
            let (z, w): Pt = boundary[b];
            (x - z).hypot(y - w)
        };
        let size = step(0, 1).min(step(0, 3));
        let mut best = 0.53;

        let mut keep = None;
        for number in 1..=40 {
            let v = Version(number);
            let n = v.matrix_size() as f64;
            if size < 2.8 * n || !budget.can_afford_us(450) {
                break;
            }
            if paper && size < 5. * n {
                break;
            }
            let first = usize::from(paper);
            for margin in first..=first * 12 {
                if !budget.has_time_budget() {
                    return None;
                }
                *trials += 1;
                let ratio = margin as f64 / (n + 2. * margin as f64);
                let q = core::array::from_fn::<_, 4, _>(|i| {
                    let (x, y) = boundary[i];
                    let (u, v) = boundary[(i + 2) % 4];
                    (x + ratio * (u - x), y + ratio * (v - y))
                });
                let h = [
                    (q[1].0 - q[0].0) / n,
                    (q[3].0 - q[0].0) / n,
                    q[0].0,
                    (q[1].1 - q[0].1) / n,
                    (q[3].1 - q[0].1) / n,
                    q[0].1,
                    0.,
                    0.,
                    1.,
                ];
                let mut score = [-1.; 4];
                let d = n - 3.5;
                for (i, (x, y)) in [(3.5, 3.5), (d, 3.5), (d, d), (3.5, d)]
                    .into_iter()
                    .enumerate()
                {
                    score[i] = self.ring_correlation(&h, x, y).unwrap_or(-1.);
                }
                for turn in 0..4 {
                    let [a, b, c] = [turn, (turn + 1) % 4, (turn + 3) % 4].map(|i| score[i]);
                    let val = (a + b + c) / 3. + 0.5 * a.min(b).min(c);
                    if val <= best || a.min(b).min(c) < 0.13 {
                        continue;
                    }
                    let controls = [(0., 0.), (n, 0.), (n, n), (0., n)];
                    let corr: [(Pt, Pt); 4] =
                        core::array::from_fn(|i| (controls[i], q[(turn + i) % 4]));
                    let Some(matrix) = compute_dlt_homography(&corr) else {
                        continue;
                    };
                    best = val;
                    keep = Some(Address {
                        version: v,
                        score: val,
                        rotation: turn,
                        margin,
                        matrix,
                    });
                }
            }
        }
        keep
    }

    // The odd part of any centrosymmetric ring remains zero under a
    // centrosymmetric local exposure. Linearize paired samples with
    // equal displacements, and fit a single 2D center correction.
    fn odd_step(&self, m: &Hom, p: Pt, r: i32, h: f64, local: bool) -> Option<Pt> {
        let mut a = 0.;
        let mut b = 0.;
        let mut d = 0.;
        let (mut sx, mut sy) = (0., 0.);
        let mut loss = 0.;
        for j in 0..=r {
            for i in (if j == 0 { 1 } else { -r })..=r {
                let (x, y) = (0.5 * f64::from(i), 0.5 * f64::from(j));
                let diff = |u: f64, v: f64| {
                    Some(
                        self.optical_point(m, p.0 + u + x, p.1 + v + y)?
                            - self.optical_point(m, p.0 + u - x, p.1 + v - y)?,
                    )
                };
                let target = -diff(0., 0.)?;
                loss += target * target;
                let dx = (diff(h, 0.)? - diff(-h, 0.)?) / (2. * h);
                let dy = (diff(0., h)? - diff(0., -h)?) / (2. * h);
                a += dx * dx;
                b += dx * dy;
                d += dy * dy;
                sx += target * dx;
                sy += target * dy;
            }
        }
        if a * d - b * b < 1e-7 * (a + d).powi(2) || (a + d) < 20. {
            return None;
        }
        a += 10.;
        d += 10.;
        let det = a * d - b * b;
        let u = (d * sx - b * sy) / det;
        let v = (a * sy - b * sx) / det;
        // The finite differences are smooth on diffuse edges. Crisp
        // edges can produce a two-cycle. Check the actual paired loss
        // before a large step and shorten the update if needed.
        let mut scale = (0.55 / u.hypot(v)).min(1.);
        // For the margin hypothesis these are only initial centers.
        // Isolated weak gradients there have a noisy local minimum.
        // The shared normal fit uses all observed edges jointly.
        if !local {
            return Some((u * scale, v * scale));
        }
        for _ in 0..5 {
            let (du, dv) = (u * scale, v * scale);
            if du.hypot(dv) < 0.005 {
                return Some((du, dv));
            }
            let mut value = 0.;
            'pairs: for j in 0..=r {
                for i in (if j == 0 { 1 } else { -r })..=r {
                    let (x, y) = (0.5 * f64::from(i), 0.5 * f64::from(j));
                    let a = self.optical_point(m, p.0 + du + x, p.1 + dv + y)?;
                    let b = self.optical_point(m, p.0 + du - x, p.1 + dv - y)?;
                    value += (a - b) * (a - b);
                    if value >= loss {
                        break 'pairs;
                    }
                }
            }
            if value < loss {
                return Some((du, dv));
            }
            scale *= 0.5;
        }
        Some((0., 0.))
    }
    fn recenter(&self, a: Address, budget: &BudgetTracker<'_>) -> Option<(Hom, Vec<[f64; 4]>)> {
        let n = a.version.matrix_size() as f64;
        let center = n - 6.5;
        let refpts = [(3.5, 3.5), (n - 3.5, 3.5), (3.5, n - 3.5), (center, center)];
        let count = if a.version.alignment_centers().is_empty() {
            3
        } else {
            4
        };
        let mut controls = Vec::new();
        let mut h = a.matrix;
        for iter in 0..6 {
            if !budget.can_afford_us(580) {
                return None;
            }
            let mut largest = 0f64;
            let mut correspond = [((0., 0.), (0., 0.)); 4];
            for j in 0..count {
                let p = refpts[j];
                let (u, v) = self.odd_step(
                    &h,
                    p,
                    if j < 3 { 6 } else { 3 },
                    if iter == 0 { 0.30 } else { 0.18 },
                    a.margin == 0,
                )?;
                largest = largest.max(u.hypot(v));
                let (x, y) = map_homography(&h, p.0 + u, p.1 + v)?;
                correspond[j] = (p, (x, y));
                controls.push([p.0, p.1, x, y]);
            }
            if count == 3 {
                // Three independent centers identify an affine proposal.
                // The fourth correspondence is algebraic, not observed.
                let [a, b, c, _] = correspond.map(|v| v.1);
                correspond[3] = ((n - 3.5, n - 3.5), (b.0 + c.0 - a.0, b.1 + c.1 - a.1));
            }
            h = compute_dlt_homography(&correspond)?;
            quad(&h, n)?;
            if largest < 0.005 {
                break;
            }
        }
        Some((h, controls))
    }
}
pub(crate) fn observe(
    gray: &[u8],
    (w, h): (usize, usize),
    rect: [usize; 4],
    budget: &BudgetTracker<'_>,
    retain: bool,
) -> Option<Located> {
    if gray.len() != w.checked_mul(h)? || !budget.can_afford_us(2500) {
        return None;
    }
    let sensor = Source {
        img: gray,
        w,
        h,
        focused: true,
    };
    let start = budget.elapsed_us();
    let mut edge = Envelope::probe(&sensor, rect, budget)?;
    // The effective area of gradient energy is (sum e)^2/sum(e^2).
    // Sparse gradients may mark a bright support rather than dark ink.
    let participation = edge.support;
    let paper = participation < 1. / 16.;
    let mut search = rect;
    if paper {
        let [x, y, u, v] = rect;
        let l = x.saturating_sub(u / 3);
        let t = y.saturating_sub(v / 3);
        search = [l, t, (x + u + u / 3).min(w) - l, (y + v + v / 3).min(h) - t];
        edge = Envelope::probe(&sensor, search, budget)?;
    }
    let candidates = edge.locate(paper, budget)?;
    let t = budget.elapsed_us();
    let mut trials = 0;
    let mut best: Option<(Support, Address)> = None;
    let mut last = None;
    for hypothesis in candidates.into_iter().flatten() {
        if last == Some(hypothesis.corners) {
            continue;
        }
        last = Some(hypothesis.corners);
        if let Some(address) = sensor.address(hypothesis.corners, paper, budget, &mut trials) {
            if best.is_none_or(|(_, a)| address.score > a.score) {
                best = Some((hypothesis, address));
            }
        }
    }
    let (
        Support {
            corners: boundary,
            angle,
            merit: score,
        },
        a,
    ) = best?;
    let next = budget.elapsed_us();
    let (m, controls) = sensor.recenter(a, budget)?;
    let refined = if paper {
        sensor.refine(&m, a.version.matrix_size() as f64, budget)
    } else {
        None
    };
    let m = refined.unwrap_or(m);
    quad(&m, a.version.matrix_size() as f64)?;
    let n = a.version.matrix_size() as f64;
    let at = |x, y| {
        let (cx, cy) = map_homography(&m, x, y)?;
        let (px, py) = map_homography(&m, x + 1., y)?;
        let (vx, vy) = map_homography(&m, x, y + 1.)?;
        Some(FinderObs {
            cx,
            cy,
            size: 3.5 * ((px - cx).hypot(py - cy) + (vx - cx).hypot(vy - cy)),
            score: sensor.ring_correlation(&m, x, y)?,
            polarity: 0,
            corners: None,
            run_confirmed: false,
        })
    };
    let finders = [at(3.5, 3.5)?, at(n - 3.5, 3.5)?, at(3.5, n - 3.5)?];
    let measure = budget.elapsed_us();

    let read = sensor.verify(a.version, m, 0.84, budget, retain)?;
    let elapsed = [
        t - start,
        next - t,
        measure - next,
        budget.elapsed_us() - measure,
    ];

    let evidence = qristal_trace::BoundaryEvidence {
        plane: [w, h],
        initial: rect,
        search,
        participation,
        corners: boundary.map(|(x, y)| [x, y]),
        angle,
        strength: score,
        rotation: a.rotation,
        quiet: a.margin,
        trials,
        address_score: a.score,
        controls,
        edge_refined: refined.is_some(),
        module_to_plane: m,
        durations_us: elapsed,
    };
    Some(Located {
        read,
        finders,
        evidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;
    use qristal_codec::{encode_str, EcLevel, EncodeOptions};
    use qristal_hal::{BudgetPolicy, FixedClock};

    #[test]
    fn odd_controls_measure_the_alignment_only_when_present() {
        let text = "datum";
        for (version, angle, pitch) in [
            (1, 0.19f64, 13.7),
            (2, 1.91, 10.9),
            (5, 3.31, 8.45),
            (7, -1.26, 7.8),
        ] {
            let symbol = encode_str(
                text,
                EncodeOptions {
                    version: Version::new(version),
                    ec_level: EcLevel::M,
                    mask: Some((version + 2) % 8),
                    emit_utf8_eci: false,
                },
            )
            .unwrap();
            let n = symbol.size;
            let (s, c) = angle.sin_cos();
            let extent = (pitch * n as f64 * 1.44).ceil() as usize;
            let rect = [19, 15, extent + 2, extent];
            let (w, h) = (extent + 32, extent + 27);
            let (ox, oy) = (20.13 + extent as f64 / 2., 14.26 + extent as f64 / 2.);
            let mut data = vec![0; w * h];
            for (k, y) in data.iter_mut().enumerate() {
                let mut light = 0;
                for a in 0..3 {
                    for b in 0..3 {
                        let p = (k % w) as f64 - ox + f64::from(a - 1) / 3.;
                        let q = (k / w) as f64 - oy + f64::from(b - 1) / 3.;
                        let u = (c * p + s * q) / pitch + n as f64 / 2.;
                        let v = (c * q - s * p) / pitch + n as f64 / 2.;
                        if u < 0.
                            || v < 0.
                            || u >= n as f64
                            || v >= n as f64
                            || symbol.modules[v as usize * n + u as usize] == 0
                        {
                            light += 1;
                        }
                    }
                }
                *y = 22 + light * 24;
            }
            let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
            let loc = observe(&data, (w, h), rect, &budget, true)
                .unwrap_or_else(|| panic!("no V{version}"));
            assert_eq!(loc.read.hit.0.raw_bytes, text.as_bytes());
            let e = loc.evidence;
            assert_eq!(e.quiet, 0);
            assert_eq!(e.search, rect);
            assert!(e.strength > 0.);
            let stride = if version == 1 { 3 } else { 4 };
            assert_eq!(e.controls.len() % stride, 0);
            for &[u, v, x, y] in &e.controls[e.controls.len() - stride..] {
                let dx = pitch * (u - n as f64 / 2.);
                let dy = pitch * (v - n as f64 / 2.);
                let error = (x - ox - c * dx + s * dy).hypot(y - oy - s * dx - c * dy) / pitch;
                assert!(error < 0.16, "V{version} center {u},{v} err {error}");
                let predicted = map_homography(&e.module_to_plane, u, v).unwrap();
                assert!((predicted.0 - x).hypot(predicted.1 - y) < 1e-6);
            }
        }
    }

    #[test]
    fn no_boundary_for_clipped_roi_rank_one_texture_or_cancelled_job() {
        let clock = FixedClock(0);
        let b = BudgetTracker::new(&clock, BudgetPolicy::exhaustive_offline());
        let (w, h) = (500, 400);
        let mut data = vec![155; w * h];
        let full = [0, 0, w, h];
        for rect in [
            full,
            [usize::MAX, 0, 150, 150],
            [100, 0, 128, 401],
            [1, 1, 50, 50],
            [0, 0, 500, 130],
        ] {
            assert!(observe(&data, (w, h), rect, &b, true).is_none());
        }
        for (i, p) in data.iter_mut().enumerate() {
            *p = if (i % w) % 30 < 7 { 0 } else { 255 };
        }
        assert!(observe(&data, (w, h), full, &b, false).is_none());
        let stop = AtomicBool::new(true);
        let cancel = BudgetTracker::with_abort(&clock, BudgetPolicy::realtime_42ms(), Some(&stop));
        assert!(observe(&data, (w, h), full, &cancel, true).is_none());
        assert!(observe(&data[..data.len() - 1], (w, h), full, &b, true).is_none());
    }
}
