//! Reconstruct a projective module chart from local phases of two reciprocal
//! vectors. No binary finder segmentation or estimate of quiet-zone width.
use super::{householder_qr_rank_and_solve, map_homography, Hom, ProjectedRead, Source, Version};
use crate::arena_pyramid::half_window;
use crate::geometry::FinderObs;
use crate::pose_graph::invert_3x3;
use crate::spectral_cepstrum::fft2d_in_place;
use alloc::{vec, vec::Vec};
use core::f64::consts::TAU;
use qristal_hal::BudgetTracker;
use qristal_trace::{CarrierEvidence, SearchWindow};

pub(crate) struct Located {
    pub read: ProjectedRead,
    pub finders: [FinderObs; 3],
    pub window: SearchWindow,
    pub carrier: CarrierEvidence,
}

type LocatedRead = (ProjectedRead, [FinderObs; 3], [i32; 4]);
const N: usize = 128;
const T: usize = 24;
#[derive(Debug, Clone, Copy)]
struct Peak {
    k: i32,
    l: i32,
    score: f64,
}
#[inline]
fn idx(x: i32, y: i32) -> usize {
    (x as usize & (N - 1)) + (y as usize & (N - 1)) * N
}
fn frequencies(data: &[u8], stride: usize, cx: usize, cy: usize) -> Vec<Peak> {
    let mut a = vec![0f32; N * N];
    let mut b = a.clone();
    for j in 0..N {
        let k = (cy + j - N / 2) * stride + cx - N / 2;
        for i in 0..N {
            let p = data[k + i];
            a[j * N + i] = f32::from(p.abs_diff(data[k + i - 1]));
            b[j * N + i] = f32::from(p.abs_diff(data[k + i - stride]));
        }
    }
    let mut tmp = vec![0.; N * N];
    let mut aux = vec![0.; N * N];
    fft2d_in_place(&mut a, &mut b, &mut tmp, &mut aux, N, false);
    let total = (a[0] + b[0]) as f64;
    if total < 32768. {
        return Vec::new();
    }
    // Pack both unsigned forward differences in one complex transform.
    // F(dx)=(F(k)+conj(F(-k)))/2 and F(dy)=(F(k)-conj(F(-k)))/(2i).
    // Sum of powers, so the half-pixel phase of one derivative cannot
    // cancel the other near Nyquist. Include the self-conjugate bins.
    let power = |x: i32, y: i32| {
        let j = idx(x, y);
        let i = idx(-x, -y);
        let (u, v) = (a[j] + a[i], b[j] - b[i]);
        let (f, g) = (b[j] + b[i], a[i] - a[j]);
        (u * u + v * v + f * f + g * g) as f64
    };
    let mut peaks: Vec<Peak> = Vec::with_capacity(32);
    let threshold = (0.014 * 2. * total).powi(4);
    for k in 3..=64 {
        for l in -k..=k {
            let score = power(k, l) * power(-l, k);
            if score < threshold {
                continue;
            }
            let p = Peak {
                k,
                l,
                score: score.sqrt().sqrt() / (2. * total),
            };
            if let Some(match_p) = peaks
                .iter_mut()
                .find(|r| (r.k - k).abs().max((r.l - l).abs()) < 3)
            {
                if match_p.score < p.score {
                    *match_p = p;
                }
            } else {
                if peaks.len() >= 64 {
                    peaks.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                    peaks.truncate(32);
                }
                peaks.push(p)
            }
        }
    }
    peaks.sort_unstable_by(|u, v| v.score.total_cmp(&u.score));
    peaks
}
#[derive(Clone, Copy)]
struct Patch {
    x: f64,
    y: f64,
    energy: [f64; 2],
    phase: [f64; 2],
    weight: [f64; 2],
}
struct Sensor<'a> {
    data: &'a [u8],
    stride: usize,
    h: usize,
    cx: usize,
    cy: usize,
    rx: usize,
    ry: usize,
}
impl Sensor<'_> {
    // Each component is centered at the midpoint of its two sensor
    // samples. Include that half-pixel explicitly at either sign of k.
    // Demodulate separably, retaining only two moments per tile.
    fn phases(&self, k: f64, l: f64, budget: &BudgetTracker<'_>) -> Option<Vec<Patch>> {
        let size = self.rx.max(self.ry) + 1;
        let trig = |freq: f64| -> Vec<(f32, f32)> {
            (0..=4 * size)
                .map(|i| {
                    let (s, c) = (TAU * freq * (i as f64 * 0.5 - size as f64)).sin_cos();
                    (c as f32, s as f32)
                })
                .collect()
        };
        let a = trig(k);
        let b = trig(l);
        let s = (k * k / (k * k + l * l)) as f32;
        let t = 1. - s;
        let mut patches = Vec::with_capacity(self.rx * self.ry * 4 / (T * T));
        let mut peak = [0f64; 2];
        for j in (0..2 * self.ry).step_by(T) {
            if !budget.can_afford_us(600) {
                return None;
            }
            for i in (0..2 * self.rx).step_by(T) {
                let mut dx = 0f32;
                let mut dy = 0f32;
                let mut u = 0f32;
                let mut v = 0f32;
                let mut w = 0f32;
                let mut z = 0f32;
                for r in j..j + T {
                    let m = (self.cy + r - self.ry) * self.stride + self.cx + i - self.rx;
                    let p = &self.data[m - 1..m + T];
                    let above = &self.data[m - self.stride..m - self.stride + T];
                    let y = 2 * (size + r - self.ry);
                    let (ca, sa) = a[y];
                    let (cb, sb) = b[y];
                    let (cd, sd) = a[y - 1];
                    let (ce, se) = b[y - 1];
                    // Accumulate along a row before applying its shared phase.
                    let mut line = [0f32; 10];
                    let offset = 2 * (size + i - self.rx) - 1;
                    let ax = &a[offset..offset + T * 2];
                    let bx = &b[offset..offset + T * 2];
                    for c in 0..T {
                        let x = f32::from(p[c + 1].abs_diff(p[c]));
                        let y = f32::from(p[c + 1].abs_diff(above[c]));
                        let (a0, a1) = ax[2 * c];
                        let (b0, b1) = bx[2 * c];
                        let (a2, a3) = ax[2 * c + 1];
                        let (b2, b3) = bx[2 * c + 1];
                        line[0] += x * a0;
                        line[1] += x * a1;
                        line[2] += y * a2;
                        line[3] += y * a3;
                        line[4] += x * b0;
                        line[5] -= x * b1;
                        line[6] += y * b2;
                        line[7] -= y * b3;
                        line[8] += x;
                        line[9] += y;
                    }
                    let [a0, a1, a2, a3, b0, b1, b2, b3, x, y] = line;
                    u += s * (a0 * cb - a1 * sb) + t * (a2 * ce - a3 * se);
                    v += s * (a0 * sb + a1 * cb) + t * (a2 * se + a3 * ce);
                    w += t * (b0 * ca - b1 * sa) + s * (b2 * cd - b3 * sd);
                    z += t * (b0 * sa + b1 * ca) + s * (b2 * sd + b3 * cd);
                    dx += x;
                    dy += y;
                }
                let energy = [(dx * s + dy * t) as f64, (dx * t + dy * s) as f64];
                let phase = [v.atan2(u) as f64 / TAU, z.atan2(w) as f64 / TAU];
                let mag2 = [(u * u + v * v) as f64, (w * w + z * z) as f64];
                let weight = core::array::from_fn(|i| mag2[i] / energy[i].max(1.));
                for q in 0..2 {
                    peak[q] = peak[q].max(energy[q]);
                }
                patches.push(Patch {
                    x: (i + T / 2) as f64 - self.rx as f64 - 1.,
                    y: (j + T / 2) as f64 - self.ry as f64 - 1.,
                    energy,
                    phase,
                    weight,
                });
            }
        }
        for patch in &mut patches {
            for j in 0..2 {
                if patch.energy[j] < peak[j] * 0.09 {
                    patch.weight[j] = 0.;
                }
            }
        }
        Some(patches)
    }
}
fn carrier(x: f64, y: f64, k: f64, l: f64) -> [f64; 2] {
    [k * x + l * y, -l * x + k * y]
}
// Let C map local pixels to module coordinates, not yet addressed.
// A boundary p has C_j(p) integral. A tile with phase f at carrier b
// contributes C_j(p) = b.p - f (mod 1). Lift near the preceding
// estimate on progressively larger windows, sharing the projective
// denominator. Ridge rows stabilize an estimator, never an observability
// certificate. A bad lift can only propose a chart for verification.
fn lift(
    patches: &[Patch],
    k: f64,
    l: f64,
    limit: usize,
    budget: &BudgetTracker<'_>,
) -> Option<(Hom, usize, usize)> {
    let mut seed = [[0f64; 2]; 2];
    for a in patches.iter().filter(|p| p.x.abs().max(p.y.abs()) < 64.) {
        for (j, s) in seed.iter_mut().enumerate() {
            let (sin, cos) = (a.phase[j] * TAU).sin_cos();
            let w = (a.weight[j] * a.energy[j]).sqrt();
            s[0] += cos * w;
            s[1] += sin * w;
        }
    }
    let phase = seed.map(|[a, b]| b.atan2(a) / TAU);
    let mut m = [k, l, -phase[0], -l, k, -phase[1], 0., 0., 1.];
    let mut rows = Vec::with_capacity(patches.len() * 16 + 64);
    let mut rhs = Vec::with_capacity(patches.len() * 2 + 8);
    let mut passes = 0;
    let mut active = 0;
    for (step, span) in [64, 64, 80, 112, 150, 196, 252, 340, 380, 380]
        .into_iter()
        .enumerate()
    {
        if !budget.can_afford_us(500) {
            return None;
        }
        if step > 2 && span > limit * 2 {
            break;
        }
        rows.clear();
        rhs.clear();
        active = 0;
        let mut total = 0.;
        for &Patch {
            x,
            y,
            phase,
            weight,
            ..
        } in patches
            .iter()
            .filter(|p| p.x.abs().max(p.y.abs()) < span as f64)
        {
            if weight == [0., 0.] {
                continue;
            }
            active += 1;
            let (u, v) = map_homography(&m, x, y)?;
            let base = carrier(x, y, k, l);
            for (j, val) in [u, v].into_iter().enumerate() {
                if weight[j] <= 0. {
                    continue;
                }
                let d = phase[j] + val - base[j];
                let e = d - d.round();
                let target = val - e;
                let width = if step < 5 { 0.35 } else { 0.25 };
                let w = (weight[j] / (1. + (e / width).powi(2))).sqrt();
                let mut row = [0.; 8];
                row[3 * j] = x * w;
                row[3 * j + 1] = y * w;
                row[3 * j + 2] = w;
                row[6] = -target * x * w;
                row[7] = -target * y * w;
                rows.extend_from_slice(&row);
                rhs.push(target * w);
                total += weight[j];
            }
        }
        if rhs.len() < 8 {
            return None;
        }
        let scale = total.sqrt();
        for (j, value) in [16., 16., 0., 16., 16., 0., 600., 600.]
            .into_iter()
            .enumerate()
        {
            if value == 0. {
                continue;
            }
            let mut row = [0.; 8];
            row[j] = value * scale;
            rows.extend_from_slice(&row);
            rhs.push(if j < 6 { m[j] * row[j] } else { 0. });
        }
        let (rank, theta) = householder_qr_rank_and_solve(&rows, rhs.len(), 8, &rhs, 1e-9);
        if rank != 8 || !theta.iter().all(|x| x.is_finite()) {
            return None;
        }
        m[..8].copy_from_slice(&theta);
        passes += 1;
        if (m[6].abs() + m[7].abs()) * (span as f64) > 0.15 {
            return None;
        }
    }
    Some((m, passes, active))
}

#[derive(Clone, Copy)]
struct Match {
    x: usize,
    y: usize,
    score: f64,
}
fn orient(m: &Hom, ox: f64, oy: f64, du: f64, dv: f64, cx: f64, cy: f64) -> Hom {
    let mut out = *m;
    for j in [0, 3, 6] {
        out[j] = m[j] * du + m[j + 1] * dv;
        out[j + 1] = -m[j] * dv + m[j + 1] * du;
        out[j + 2] = m[j] * ox + m[j + 1] * oy + m[j + 2];
    }
    for i in 0..3 {
        out[i] += out[i + 6] * cx;
        out[i + 3] += out[i + 6] * cy;
    }
    out
}
fn candidates(
    list: &[Match],
    r: usize,
    img: &Sensor<'_>,
    m: &Hom,
    budget: &BudgetTracker<'_>,
    retain: bool,
) -> Option<LocatedRead> {
    let sensor = Source {
        img: img.data,
        w: img.stride,
        h: img.h,
        focused: true,
    };
    for a in list {
        for b in list {
            let dx = b.x as isize - a.x as isize;
            let dy = b.y as isize - a.y as isize;
            if dx != 0 && dy != 0 {
                continue;
            }
            let n = dx.unsigned_abs() + dy.unsigned_abs() + 7;
            if !(21..=177).contains(&n) || n % 4 != 1 {
                continue;
            }
            for c in list {
                if c.x as isize != a.x as isize - dy || c.y as isize != a.y as isize + dx {
                    continue;
                }
                let du = dx.signum() as f64;
                let dv = dy.signum() as f64;
                let ox = a.x as f64 - r as f64 + 3.5 * (1. - du + dv);
                let oy = a.y as f64 - r as f64 + 3.5 * (1. - dv - du);
                let h = orient(m, ox, oy, du, dv, img.cx as f64, img.cy as f64);
                let version = Version::from_matrix_size(n)?;
                if !budget.can_afford_us(450 + (n * n / 10) as u64) {
                    return None;
                }
                let hit = sensor.verify(version, h, 0.82, budget, retain);
                if let Some(read) = hit {
                    let site = |p: &Match| -> Option<FinderObs> {
                        let x = p.x as f64 - r as f64 + 3.5;
                        let y = p.y as f64 - r as f64 + 3.5;
                        let (x0, y0) = map_homography(m, x, y)?;
                        let (x1, y1) = map_homography(m, x + 1., y)?;
                        let (x2, y2) = map_homography(m, x, y + 1.)?;
                        Some(FinderObs {
                            cx: x0 + img.cx as f64,
                            cy: y0 + img.cy as f64,
                            score: p.score,
                            polarity: 0,
                            corners: None,
                            size: 3.5 * ((x1 - x0).hypot(y1 - y0) + (x2 - x0).hypot(y2 - y0)),
                            run_confirmed: false,
                        })
                    };
                    return Some((
                        read,
                        [site(a)?, site(b)?, site(c)?],
                        [ox as i32, oy as i32, du as i32, dv as i32],
                    ));
                }
            }
        }
    }
    None
}
impl Sensor<'_> {
    fn scan(
        &self,
        m: &Hom,
        r: usize,
        budget: &BudgetTracker<'_>,
        retain: bool,
    ) -> Option<LocatedRead> {
        let plane = invert_3x3(m)?;
        let w = 2 * r + 1;
        // A finder spans seven rows. Eight prefix rows suffice for all
        // 7,5,3 squares and both moments, independent of symbol height.
        let mut grid = vec![[0f64; 2]; w * 8];
        let mut matches = Vec::new();
        for v in 0..w - 1 {
            if v % 16 == 0 && !budget.can_afford_us(350) {
                return None;
            }
            let y = (v as f64 - r as f64) + 0.5;
            let mut sum = [0f64; 2];
            let top = (v % 8) * w;
            let bottom = ((v + 1) % 8) * w;
            for j in 0..w - 1 {
                let x = (j as f64 - r as f64) + 0.5;
                let (a, b) = map_homography(&plane, x, y)?;
                let z = super::sample_gray_bilinear_clamped(
                    self.data,
                    self.stride,
                    self.h,
                    a + self.cx as f64,
                    b + self.cy as f64,
                );
                sum[0] += z;
                sum[1] += z * z;
                let last = grid[top + j + 1];
                grid[bottom + j + 1] = [last[0] + sum[0], last[1] + sum[1]];
            }
            if v < 6 {
                continue;
            }
            let y = v - 6;
            for x in 0..w - 7 {
                let sq = |r: usize, j: usize| {
                    let a = ((y + r) % 8) * w + x + r;
                    let l = 7 - 2 * r;
                    let b = ((y + r + l) % 8) * w + x + r;
                    grid[b + l][j] + grid[a][j] - grid[b][j] - grid[a + l][j]
                };
                // White is the annulus 5²−3² (16 cells), black is the
                // remaining 33. Normalize by both centered powers.
                let s = sq(0, 0);
                let m2 = 49. * sq(0, 1) - s * s;
                if m2 < 49. * 49. * 8. * 8. {
                    continue;
                }
                let d = 49. * (sq(1, 0) - sq(2, 0)) - 16. * s;
                if d > 0. && d * d > 0.57 * 0.57 * 16. * 33. * m2 {
                    let site = Match {
                        x,
                        y,
                        score: d / (16. * 33. * m2).sqrt(),
                    };
                    matches.push(site);
                    if matches.len() == 32 {
                        matches.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                        matches.truncate(16);
                    }
                }
            }
        }
        matches.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        matches.truncate(16);
        candidates(&matches, r, self, &plane, budget, retain)
    }
}
pub(crate) fn discover(
    gray: &[u8],
    (w, h): (usize, usize),
    rect: [usize; 4],
    budget: &BudgetTracker<'_>,
    retain: bool,
) -> Option<Located> {
    let [x, y, width, height] = rect;
    if width.min(height) < 146
        || x.checked_add(width)? > w
        || y.checked_add(height)? > h
        || w.checked_mul(h)? != gray.len()
        || !budget.can_afford_us(3200)
    {
        return None;
    }
    let time = budget.elapsed_us();
    let cx = x + width / 2;
    let cy = y + height / 2;
    let ratio = if width.min(height) > 1280 {
        4
    } else if width.min(height) > 704 {
        2
    } else {
        1
    };
    let s = width / ratio;
    let t = height / ratio;
    let zoom = match ratio {
        1 => Vec::new(),
        2 => half_window(gray, w, rect, budget)?,
        _ => {
            let mid = half_window(gray, w, rect, budget)?;
            half_window(&mid, width / 2, [0, 0, width / 2, height / 2], budget)?
        }
    };
    let raw = Sensor {
        data: gray,
        stride: w,
        h,
        cx,
        cy,
        rx: ((s / 2 - 1) / T * T).min((288 / T) * T),
        ry: ((t / 2 - 1) / T * T).min((288 / T) * T),
    };
    let sensor = if ratio == 1 {
        Sensor { ..raw }
    } else {
        Sensor {
            data: &zoom,
            stride: s,
            h: t,
            cx: s / 2,
            cy: t / 2,
            rx: raw.rx,
            ry: raw.ry,
        }
    };
    let mut peaks = frequencies(sensor.data, sensor.stride, sensor.cx, sensor.cy);
    if s.min(t) <= 300 {
        peaks.sort_by_key(|p| p.k * p.k + p.l * p.l < 900)
    }
    let tfft = budget.elapsed_us() - time;
    let mut attempts = 0;
    for p in peaks.into_iter().take(3) {
        // Same power on integer samples. Their module centers differ.
        // Keep both until there are three aligned measured finder scores.
        for (a, b) in [(p.k, p.l), (N as i32 - p.k, -p.l)] {
            let (k, l) = (a as f64 / N as f64, b as f64 / N as f64);
            let q = k.hypot(l);
            if q > 0.75 || q * (s.min(t) as f64) < 17. || q * (s.min(t) as f64) > 490. {
                continue;
            }
            if !budget.can_afford_us(1800) {
                return None;
            }
            attempts += 1;
            let before = budget.elapsed_us();
            let patches = sensor.phases(k, l, budget)?;
            let middle = budget.elapsed_us();
            let Some((demodulation, passes, active)) =
                lift(&patches, k, l, sensor.rx.max(sensor.ry), budget)
            else {
                continue;
            };
            let last = budget.elapsed_us();
            let size = ((q * (s.min(t) as f64) * 0.6).ceil() as usize + 3).min(122);
            // reduced coordinate = (pixel - roi + 0.5) / stride - 0.5
            // Subtract the center of the REDUCED crop, even at odd sizes.
            let mut m = demodulation;
            let offset = [
                cx as f64 - x as f64 + 0.5 - (s / 2) as f64 * ratio as f64 - ratio as f64 * 0.5,
                cy as f64 - y as f64 + 0.5 - (t / 2) as f64 * ratio as f64 - ratio as f64 * 0.5,
            ];
            if ratio != 1 {
                for row in m.chunks_exact_mut(3) {
                    row[0] /= ratio as f64;
                    row[1] /= ratio as f64;
                    row[2] += row[0] * offset[0] + row[1] * offset[1];
                }
            }
            let hit = raw.scan(&m, size, budget, retain);
            if let Some((read, finders, address)) = hit {
                let window = SearchWindow {
                    plane: [w, h],
                    rect,
                    stride: ratio as u8,
                    closed: false,
                    inverted: false,
                };
                let carrier = CarrierEvidence {
                    bins: [a, b],
                    concentration: p.score,
                    patches: active,
                    passes,
                    demodulation,
                    address,
                    durations_us: [
                        tfft,
                        middle - before,
                        last - middle,
                        budget.elapsed_us().saturating_sub(last),
                    ],
                    attempts,
                };
                return Some(Located {
                    read,
                    finders,
                    window,
                    carrier,
                });
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;
    use qristal_codec::{encode_str, EcLevel, EncodeOptions};
    use qristal_hal::{BudgetPolicy, FixedClock};
    #[test]
    fn no_carrier_on_blank_single_axis_cancelled_or_out_of_bounds() {
        let dims = (211, 190);
        let clock = FixedClock(0);
        let budget = BudgetTracker::new(&clock, BudgetPolicy::exhaustive_offline());
        let mut img = vec![192; dims.0 * dims.1];
        let valid = [12, 8, 183, 169];
        for rect in [
            valid,
            [usize::MAX, 1, 168, 170],
            [0, 0, 160, 191],
            [5, 8, 140, 140],
        ] {
            assert!(discover(&img, dims, rect, &budget, true).is_none());
        }
        for (i, v) in img.iter_mut().enumerate() {
            *v = if (i % dims.0) % 6 < 3 { 12 } else { 250 }
        }
        assert!(discover(&img, dims, valid, &budget, true).is_none());
        let stop = AtomicBool::new(true);
        let abort = BudgetTracker::with_abort(&clock, BudgetPolicy::realtime_42ms(), Some(&stop));
        assert!(discover(&img, dims, valid, &abort, true).is_none());
    }
    #[test]
    fn lift_reciprocal_axes_with_rotations_and_sub_nyquist_pitch() {
        // Generate enough ink to fill several independent phase tiles.
        let msg = "A test of aliased frequencies, version 19 and non-axis-aligned camera.";
        let qr = encode_str(
            msg,
            EncodeOptions {
                version: Version::new(19),
                ec_level: EcLevel::H,
                mask: Some(2),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = qr.size;
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        for (pitch, rot) in [
            (2.32f64, 0.17f64),
            (1.63, 1.62),
            (4.36, 3.23),
            (8.83, -1.65),
        ] {
            let m = (pitch * n as f64 * 1.34) as usize | 1;
            let rect = [13, 22, m, m + 2];
            let (w, h) = (m + 29, m + 34);
            let cx = (m / 2 + 13) as f64 + 0.2;
            let cy = (m / 2 + 23) as f64 - 0.15;
            let (s, c) = rot.sin_cos();
            let mut g = vec![240; w * h];
            for j in 0..h {
                for i in 0..w {
                    let x = i as f64 - cx;
                    let y = j as f64 - cy;
                    let u = (c * x + s * y) / pitch + n as f64 * 0.5;
                    let v = (-s * x + c * y) / pitch + n as f64 * 0.5;
                    let count = if pitch < 3. { 4 } else { 1 };
                    let mut black = 0;
                    for a in 0..count {
                        for b in 0..count {
                            let shift = |k: i32| ((k as f64 + 0.5) / count as f64 - 0.5) / pitch;
                            let x = u + shift(a);
                            let y = v + shift(b);
                            if x >= 0.
                                && y >= 0.
                                && x < n as f64
                                && y < n as f64
                                && qr.modules[y as usize * n + x as usize] != 0
                            {
                                black += 1
                            }
                        }
                    }
                    g[j * w + i] = (240 - 216 * black / (count * count)) as u8;
                }
            }
            let loc = discover(&g, (w, h), rect, &budget, true)
                .unwrap_or_else(|| panic!("pitch {pitch}"));
            assert_eq!(loc.read.hit.0.raw_bytes, msg.as_bytes());
            assert_eq!(loc.window.rect, rect);
            assert!(loc.carrier.passes > 0 && loc.carrier.patches > 0);
            assert_eq!(loc.read.hit.3.len(), n * n);
            if pitch < 2. {
                assert!(loc.carrier.bins[0] > 64);
            }
            for (role, obs) in loc.finders.iter().enumerate() {
                let offset = (n as f64 * 0.5 - 3.5) * pitch;
                let dx = if role == 1 { offset } else { -offset };
                let dy = if role == 2 { offset } else { -offset };
                let error = (obs.cx - cx - c * dx + s * dy).hypot(obs.cy - cy - s * dx - c * dy);
                assert!(error < pitch * 0.5, "{role}: {error}");
                assert!(obs.corners.is_none());
            }
        }
    }
}
