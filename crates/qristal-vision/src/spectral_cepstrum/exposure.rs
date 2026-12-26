//! One optical inverse for a uniform exposure of length |v|.
//! For B(x)=integral[-1/2,1/2] I(x+t v)dt,
//! g(x)=v.grad B(x)=I(x+v/2)-I(x-v/2). Telescope g forward and
//! backward, then average over radii j=1..K. Only the two endpoints
//! at each radius are replaced by measured B. This is regularisation,
//! not exact inversion at the zeros of the motion transfer function.
//! No restored pixel is independent evidence in addition to its source.
use super::{fft2d_until, SpectralCepstrumState};
use qristal_hal::BudgetTracker;

pub(crate) const SIDE: usize = 128;
const MAX_RADIUS: i32 = 22;
pub(crate) const SCALE: i32 = 4096;
const STEPS: i32 = 2;
const DELTA: f64 = 1.25;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Exposure {
    pub origin: [usize; 2],
    pub motion: [f64; 2],
    pub peak: f32,
    pub correlation: f64,
    pub violations: f64,
}

impl SpectralCepstrumState {
    /// Locate a displacement in L0 pixels. A radix-2 window is
    /// taken at unit stride. No orientation inference from the pose, which
    /// can be unavailable when the exposure breaks the finder topology.
    pub(crate) fn exposure(
        &mut self,
        gray: &[u8],
        (w, h): (usize, usize),
        [cx, cy]: [usize; 2],
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<Exposure> {
        if w < SIDE || h < SIDE || w.checked_mul(h)? != gray.len() {
            return None;
        }
        let ox = cx.saturating_sub(SIDE / 2).min(w - SIDE);
        let oy = cy.saturating_sub(SIDE / 2).min(h - SIDE);
        let total = SIDE * SIDE;
        let mut sum = 0u32;
        for row in 0..SIDE {
            let p = (oy + row) * w + ox;
            for &g in &gray[p..p + SIDE] {
                sum += u32::from(g);
            }
        }
        let mean = sum as f32 / total as f32;
        let mut power = 0f32;
        for j in 0..SIDE {
            let p = (oy + j) * w + ox;
            for (i, &g) in gray[p..p + SIDE].iter().enumerate() {
                let v = (f32::from(g) - mean) * self.hann_128[j] * self.hann_128[i];
                self.re[j * SIDE + i] = v;
                power += v * v;
            }
        }
        if power < total as f32 * 3. {
            return None;
        }
        self.im[..total].fill(0.);
        fft2d_until(
            &mut self.re,
            &mut self.im,
            &mut self.scratch_re,
            &mut self.scratch_im,
            SIDE,
            false,
            budget,
        )?;
        for k in 0..total {
            self.re[k] = (1. + self.re[k] * self.re[k] + self.im[k] * self.im[k]).ln();
            self.im[k] = 0.;
        }
        fft2d_until(
            &mut self.re,
            &mut self.im,
            &mut self.scratch_re,
            &mut self.scratch_im,
            SIDE,
            true,
            budget,
        )?;
        let at =
            |x: i32, y: i32| -self.re[(y as usize & (SIDE - 1)) * SIDE + (x as usize & (SIDE - 1))];
        // The highest peak can be the pitch of a sharp grid in one
        // direction, with the weaker, transverse exposure peak still
        // present. Resolve the ambiguity in observation space. At most
        // one of these peaks can launch the expensive spatial transform.
        let mut peaks = [(0f32, 0i32, 0i32); 3];
        for y in -MAX_RADIUS..=MAX_RADIUS {
            for x in 0..=MAX_RADIUS {
                if x == 0 && y <= 0 || !(13..=MAX_RADIUS * MAX_RADIUS).contains(&(x * x + y * y)) {
                    continue;
                }
                let v = at(x, y);
                if v < 0.055
                    || v <= peaks[2].0
                    || (-1..=1).any(|j| (-1..=1).any(|i| at(x + i, y + j) > v))
                {
                    continue;
                }
                let mut next = (v, x, y);
                for slot in &mut peaks {
                    if next.0 > slot.0 {
                        core::mem::swap(&mut next, slot);
                    }
                }
            }
        }
        peaks
            .into_iter()
            .filter(|p| p.0 > 0.)
            .find_map(|(peak, x, y)| {
                let [vx, vy] = self.center_peak(peak, x, y);
                let (correlation, violations) = consistent_motion(gray, (w, h), [vx, vy])?;
                Some(Exposure {
                    origin: [ox, oy],
                    motion: [vx, vy],
                    peak,
                    correlation,
                    violations,
                })
            })
    }

    fn center_peak(&self, peak: f32, x: i32, y: i32) -> [f64; 2] {
        let at =
            |x: i32, y: i32| -self.re[(y as usize & (SIDE - 1)) * SIDE + (x as usize & (SIDE - 1))];
        let (mut mass, mut dx, mut dy) = (0., 0., 0.);
        for j in -1..=1 {
            for i in -1..=1 {
                let weight = f64::from((at(x + i, y + j) - 0.2 * peak).max(0.));
                dx += weight * f64::from(i);
                dy += weight * f64::from(j);
                mass += weight;
            }
        }
        let vx = f64::from(x) + dx / mass;
        let vy = f64::from(y) + dy / mass;
        [vx, vy]
    }
}

fn consistent_motion(
    gray: &[u8],
    (w, h): (usize, usize),
    [vx, vy]: [f64; 2],
) -> Option<(f64, f64)> {
    if vx.hypot(vy) < 5.0 {
        return None;
    }
    // The negative cepstral peak may also be an unblurred module
    // pitch. Check the telescoping identity across the frame. Endpoint differences are bounded by the luminance
    // range. g and g(.+v) share an endpoint of opposite sign.
    let step = (w.max(h) / 84).max(3);
    let (x, y) = (vx.round() as isize, vy.round() as isize);
    let (mx, my) = (1 + x.unsigned_abs(), 1 + y.unsigned_abs());
    let lag = y * w as isize + x;
    let measure = |p: usize| {
        let u = f64::from(gray[p + 1]) - f64::from(gray[p - 1]);
        let v = f64::from(gray[p + w]) - f64::from(gray[p - w]);
        (vx * u + vy * v) * 0.5
    };
    let (mut cross, mut norm, mut outside, mut count) = (0., 0., 0usize, 0usize);
    // |g| <= 255 in the ideal model implies sum(g^4) <= 255^2 sum(g^2).
    // A global outlier count alone can be diluted by blank margins.
    // Allow the same empirical factor 1.5 for finite differences,
    // exposure error and shot noise in both tests.
    let mut fourth = 0.;
    let limit = 1.5 * f64::from(u8::MAX);
    for j in (my..h - my).step_by(step) {
        for i in (mx..w - mx).step_by(step) {
            let p = j * w + i;
            let a = measure(p);
            let b = measure(p.wrapping_add_signed(lag));
            cross -= 2. * a * b;
            norm += a * a + b * b;
            fourth += (a * a) * (a * a) + (b * b) * (b * b);
            outside += usize::from(a.abs() > limit) + usize::from(b.abs() > limit);
            count += 2;
        }
    }
    if count < 32 || norm < count as f64 * 64. {
        return None;
    }
    let correlation = cross / norm;
    let violations = outside as f64 / count as f64;
    if correlation < 0. || violations > 0.02 || fourth > limit * limit * norm {
        return None;
    }
    // For short shifts relative to the module pitch, endpoint
    // correlation need not be strongly negative. Test the necessary
    // telescoping amplitude constraint again on a longer interval.
    if correlation < 0.1 {
        let mut energy = 0.;
        let mut energy2 = 0.;
        for j in (my..h - my).step_by(step) {
            for i in (mx..w - mx).step_by(step) {
                let p = j * w + i;
                let delta = measure(p.wrapping_add_signed(-lag))
                    + measure(p)
                    + measure(p.wrapping_add_signed(lag));
                let sq = delta * delta;
                energy += sq;
                energy2 += sq * sq;
            }
        }
        if energy2 > 255. * 255. * energy {
            return None;
        }
    }
    Some((correlation, violations))
}

#[derive(Debug)]
pub(crate) struct Stencil {
    /// One entry per symmetric pair, in pixels, with signed coefficient.
    pub taps: Vec<(i32, i32, i32)>,
    pub center: i32,
    pub margin: [usize; 2],
}

impl Exposure {
    pub(crate) fn stencil(&self) -> Option<Stencil> {
        let [x, y] = self.motion;
        let length = x.hypot(y);
        if !length.is_finite() || !(1.0..=24.).contains(&length) {
            return None;
        }
        let mut terms = Vec::<(i32, i32, f64)>::new();
        let mut pair = |t: f64, w: f64| {
            let (u, v) = (t * x, t * y);
            let (p, q) = (u.floor() as i32, v.floor() as i32);
            let (fx, fy) = (u - f64::from(p), v - f64::from(q));
            for (dy, b) in [(q, 1. - fy), (q + 1, fy)] {
                for (dx, a) in [(p, 1. - fx), (p + 1, fx)] {
                    let (i, j) = if dx < 0 || dx == 0 && dy < 0 {
                        (-dx, -dy)
                    } else {
                        (dx, dy)
                    };
                    if i == 0 && j == 0 {
                        continue;
                    }
                    let add = w * a * b;
                    if let Some((_, _, c)) =
                        terms.iter_mut().find(|(px, py, _)| *px == i && *py == j)
                    {
                        *c += add;
                    } else {
                        terms.push((i, j, add));
                    }
                }
            }
        };
        // Positions t*v include the centered finite-difference offsets.
        // Merge coincident endpoints before rounding the paired stencil.
        for radius in 1..=STEPS {
            let t = f64::from(radius);
            let weight = f64::from(STEPS + 1 - radius) / f64::from(STEPS);
            let scale = weight * length / (4. * DELTA);
            pair(t, 0.5 / f64::from(STEPS));
            pair(t - 0.5 - DELTA / length, scale);
            pair(t - 0.5 + DELTA / length, -scale);
        }
        let mut taps = Vec::with_capacity(terms.len());
        let mut center = SCALE;
        let (mut mx, mut my) = (0, 0);
        for (x, y, c) in terms {
            let m = (c * f64::from(SCALE)).round() as i32;
            if m != 0 {
                mx = mx.max(x.unsigned_abs() as usize);
                my = my.max(y.unsigned_abs() as usize);
                taps.push((x, y, m));
                center -= 2 * m;
            }
        }
        let norm =
            i64::from(center).abs() + taps.iter().map(|t| 2 * i64::from(t.2).abs()).sum::<i64>();
        if norm * 255 + i64::from(SCALE / 2) > i64::from(i32::MAX) {
            return None;
        }
        Some(Stencil {
            taps,
            center,
            margin: [mx, my],
        })
    }
}

/// This single multiply-accumulate is independent across columns. Isolate
/// the lengths so a scalar remainder cannot force bounds checks per tap.
#[inline(never)]
fn accumulate(row: &mut [i32], left: &[u8], right: &[u8], coefficient: i32) {
    assert_eq!(row.len(), left.len());
    assert_eq!(row.len(), right.len());
    for i in 0..row.len() {
        row[i] += coefficient * (i32::from(left[i]) + i32::from(right[i]));
    }
}
impl Stencil {
    /// Full support inside the margin, original observations outside.
    /// Partial writes cannot escape on cancellation.
    pub(crate) fn apply(
        &self,
        gray: &[u8],
        (w, h): (usize, usize),
        budget: &BudgetTracker<'_>,
    ) -> Option<Vec<u8>> {
        let [x, y] = self.margin;
        if 2 * x >= w || 2 * y >= h || w.checked_mul(h)? != gray.len() || !budget.has_time_budget()
        {
            return None;
        }
        let width = w - 2 * x;
        let mut out = gray.to_vec();
        let mut buf = vec![0i32; width];
        let offsets: Vec<_> = self
            .taps
            .iter()
            .map(|&(i, j, c)| ((i as isize + j as isize * w as isize).unsigned_abs(), c))
            .collect();
        for row in y..h - y {
            if row % 16 == 0 && !budget.has_time_budget() {
                return None;
            }
            let start = row * w + x;
            for (s, &a) in buf.iter_mut().zip(&gray[start..start + width]) {
                *s = SCALE / 2 + self.center * i32::from(a);
            }
            for &(d, c) in &offsets {
                let left = &gray[start - d..start - d + width];
                let right = &gray[start + d..start + d + width];
                accumulate(&mut buf, left, right, c);
            }
            for (o, &value) in out[start..start + width].iter_mut().zip(&buf) {
                *o = (value >> SCALE.trailing_zeros()).clamp(0, 255) as u8;
            }
        }
        budget.has_time_budget().then_some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering};
    use qristal_hal::{BudgetPolicy, MonotonicClock};

    struct Clock(AtomicU64, u64);
    impl MonotonicClock for Clock {
        fn now_us(&self) -> u64 {
            self.0.fetch_add(self.1, Ordering::Relaxed)
        }
    }
    fn exposure(v: [f64; 2]) -> Exposure {
        Exposure {
            origin: [0, 0],
            motion: v,
            peak: 1.,
            correlation: 0.5,
            violations: 0.,
        }
    }
    fn noise(len: usize) -> Vec<u8> {
        let mut state = 773u32;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn symmetric_integer_filter_conserves_constant_and_exact_signed_sums() {
        let (w, h) = (169, 134);
        let src = noise(w * h);
        let clock = Clock(AtomicU64::new(0), 0);
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        for [x, y] in [
            [0., 7.],
            [-7.1, 4.55],
            [1.01, 0.],
            [4.3, -11.5],
            [22., 0.],
            [13., 19.],
        ] {
            let k = exposure([x, y]).stencil().unwrap();
            let flat = vec![129; w * h];
            assert_eq!(k.apply(&flat, (w, h), &budget).unwrap(), flat);
            let out = k.apply(&src, (w, h), &budget).unwrap();
            let opposite = exposure([-x, -y]).stencil().unwrap();
            assert_eq!(opposite.apply(&src, (w, h), &budget).unwrap(), out);
            let [a, b] = k.margin;
            for (p, &observed) in out.iter().enumerate() {
                let (col, row) = (p % w, p / w);
                if col < a || row < b || col >= w - a || row >= h - b {
                    assert_eq!(observed, src[p]);
                    continue;
                }
                let mut v = i64::from(k.center) * i64::from(src[p]);
                for &(i, j, c) in &k.taps {
                    let offset = j as isize * w as isize + i as isize;
                    let value = |d| i64::from(src[p.checked_add_signed(d).unwrap()]);
                    v += i64::from(c) * (value(offset) + value(-offset));
                }
                let m = i64::from(SCALE);
                let expected = (v + m / 2).div_euclid(m).clamp(0, 255) as u8;
                assert_eq!(observed, expected);
            }
        }
    }

    #[test]
    fn has_no_partially_derived_plane_after_cancellation_or_bad_dimensions() {
        let (w, h) = (129, 233);
        let src = noise(w * h);
        let clock = Clock(AtomicU64::new(0), 4_000);
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let filter = exposure([6., 2.]).stencil().unwrap();
        assert!(filter.apply(&src, (w, h), &budget).is_none());
        assert!(clock.0.load(Ordering::Relaxed) >= 42_000);
        assert!(filter.apply(&src, (w, h), &budget).is_none());
        assert!(exposure([f64::NAN, 5.]).stencil().is_none());
        assert!(exposure([25., 0.]).stencil().is_none());
        let mut state = SpectralCepstrumState::default();
        assert!(state.exposure(&src[..30], (w, h), [0, 0], None).is_none());
        assert!(state
            .exposure(&src, (usize::MAX, 129), [0, 0], None)
            .is_none());
        assert!(state
            .exposure(&vec![128; w * h], (w, h), [w, h], None)
            .is_none());
    }

    #[test]
    fn uniform_motion_window_measures_a_displacement_at_unit_stride() {
        let (w, h) = (256, 199);
        // Blur a padded scene and only then take the sensor crop. Leaving
        // a frame of unfiltered white noise would violate the motion model.
        let stride = w + 24;
        let src = noise(stride * (h + 24));
        let mut state = SpectralCepstrumState::default();
        for (length, axis) in [(7, 1), (11, stride), (13, 1)] {
            let mut blur = vec![0; w * h];
            for (i, v) in blur.iter_mut().enumerate() {
                let center = (i / w + 12) * stride + i % w + 12;
                let offset = length / 2 * axis;
                let sum: usize = (0..length)
                    .map(|k| src[center - offset + k * axis] as usize)
                    .sum();
                *v = ((sum + length / 2) / length) as u8;
            }
            let report = state.exposure(&blur, (w, h), [w / 2, h / 2], None).unwrap();
            let x = report.motion[0].abs();
            let y = report.motion[1].abs();
            let d = length as f64;
            let err = if axis == 1 {
                (x - d).hypot(y)
            } else {
                x.hypot(y - d)
            };
            assert!(err < 1., "{report:?}");
        }
    }
}
