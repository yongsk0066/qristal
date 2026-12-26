//! Register a verified, but spatially inconsistent, read against the current exposure.
//! The corrected code supplies a *template* of signed edges. Only measured luminance
//! enters the second decode. That decode must independently recover the same code,
//! under the original frame's time, evaluation and verification limits.

use super::{
    build_control_grid_33x33, sample_adaptive_soft_grid, sample_luma, LatticeChartDecodeHit,
};
use alloc::{vec, vec::Vec};
use qristal_codec::{
    decode_soft_grid_with_budget, synthesize_exact_matrix, DecodedQrPayload, ModuleOpticalContext,
    SoftGrid,
};
use qristal_hal::{linalg::solve_damped_linear_system, BudgetTracker};
use qristal_trace::SamplingSource;

type Point = [f64; 2];

/// First condition that stopped a registration attempt. A caller may still
/// try a different radius, so an abandoned fit is not a failed QR decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitStop {
    AlreadyAssessed,
    InvalidGrid,
    IneligibleSource,
    CleanProjective,
    AdmissionTime,
    EvaluationLimit,
    CleanRegular,
    Template,
    Residual,
    Support,
    Pitch,
    SeedTime,
    SeedSolve,
    RefinementTime,
    SparseEdges,
    RefinementSolve,
    PilotTime,
    PilotSupport,
    SamplingTime,
    Orientation,
    LostSupport,
    Outside,
    SignImprovement,
    ContrastTime,
    Contrast,
    VerificationTime,
    Unverified,
    CodeChanged,
}

// A cubic seed has 10 coefficients per axis. The quartic terms are enabled
// only for optical updates. Fitting them to a partial seed is ill conditioned.
const SEED: usize = 10;
const TERMS: usize = 15;
const DOF: usize = 2 * TERMS;
type Basis = [f64; TERMS];
type Map = [Point; TERMS];

#[inline]
fn basis(x: f64, y: f64) -> Basis {
    let (xx, yy, xy) = (x * x, y * y, x * y);
    [
        1.,
        x,
        y,
        xx,
        xy,
        yy,
        x * xx,
        xx * y,
        x * yy,
        y * yy,
        xx * xx,
        xx * xy,
        xx * yy,
        xy * yy,
        yy * yy,
    ]
}

/// Continue each homogeneous term along the tangent to the radial profile.
/// Outside radius R a term of degree k is multiplied by
/// t^(k-1) * (k - (k-1)t), t=R/r. Value and derivative match at R.
/// The continuation stays linear in the coefficients of the optical fit.
#[inline]
fn radial_basis(x: f64, y: f64, radius2: f64) -> Basis {
    let mut phi = basis(x, y);
    let r2 = x * x + y * y;
    if r2 > radius2 {
        let t = (radius2 / r2).sqrt();
        let t2 = t * t;
        for v in &mut phi[3..6] {
            *v *= t * (2. - t);
        }
        for v in &mut phi[6..10] {
            *v *= t2 * (3. - 2. * t);
        }
        for v in &mut phi[10..] {
            *v *= t2 * t * (4. - 3. * t);
        }
    }
    phi
}

/// Use the widest continuation supported by the seed near all four
/// corners. Evaluating these cells only selects a basis. The final map
/// must still pass the per-cell orientation test.
fn radial_limit(map: &Map, n: usize, scale: f64) -> f64 {
    for limit in [1.5, 1.25] {
        let test = |u: usize, v: usize| eval(map, radial_basis(center(u, n), center(v, n), limit));
        let mut valid = true;
        for v in [1, n - 1] {
            for u in [1, n - 1] {
                let z = test(u, v);
                let a = det(sub(z, test(u - 1, v)), sub(z, test(u, v - 1)));
                valid &= a > 0.06 * scale;
            }
        }
        if valid {
            return limit;
        }
    }
    0.75
}

#[inline]
fn eval(map: &Map, phi: Basis) -> Point {
    let mut p = [0., 0.];
    for (a, b) in map.iter().zip(phi) {
        p[0] += a[0] * b;
        p[1] += a[1] * b;
    }
    p
}

#[inline]
fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline]
fn det(a: Point, b: Point) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
#[inline]
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
#[inline]
fn center(i: usize, n: usize) -> f64 {
    (2 * i + 1) as f64 / n as f64 - 1.
}

fn pitch2(xy: &[Point], n: usize) -> Option<f64> {
    let mut d = Vec::with_capacity(2 * (n - 1) * (n - 1));
    for i in (0..xy.len() - n).step_by(n) {
        for k in i..i + n - 1 {
            for j in [k + 1, k + n] {
                let v = sub(xy[j], xy[k]);
                d.push(dot(v, v));
            }
        }
    }
    let mid = d.len() / 2;
    let s = *d.select_nth_unstable_by(mid, f64::total_cmp).1;
    (s.is_finite() && s >= 4.).then_some(s)
}

fn template(payload: &DecodedQrPayload) -> Option<Vec<u8>> {
    let mut bits = synthesize_exact_matrix(
        &payload.data_codewords,
        payload.version,
        payload.ec_level,
        payload.mask,
    )?;
    if payload.transposed {
        let n = payload.version.matrix_size();
        for y in 0..n {
            for x in 0..y {
                bits.swap(y * n + x, x * n + y);
            }
        }
    }
    Some(bits)
}

#[inline]
fn disagrees(l: f32, bit: u8) -> bool {
    !l.is_finite() || l == 0. || (l < 0.) != (bit != 0)
}

fn residual(read: &SoftGrid, bits: &[u8]) -> usize {
    read.llr
        .iter()
        .zip(bits)
        .filter(|&(&l, &b)| disagrees(l, b))
        .count()
}

// A single matching bit carries little registration information. Require
// agreement in a neighborhood the size of a finder, clipping at the boundary.
fn supported(read: &SoftGrid, bits: &[u8]) -> Vec<usize> {
    let n = read.size;
    let w = n + 1;
    let mut prefix = vec![0usize; w * w];
    for y in 0..n {
        let mut sum = 0;
        for x in 0..n {
            let i = y * n + x;
            sum += usize::from(disagrees(read.llr[i], bits[i]));
            prefix[(y + 1) * w + x + 1] = prefix[y * w + x + 1] + sum;
        }
    }
    let mut good = Vec::with_capacity(n * n);
    for y in 0..n {
        let (t, b) = (y.saturating_sub(3), (y + 4).min(n));
        for x in 0..n {
            let (l, r) = (x.saturating_sub(3), (x + 4).min(n));
            let bad = prefix[b * w + r] + prefix[t * w + l] - prefix[b * w + l] - prefix[t * w + r];
            if 10 * bad <= (b - t) * (r - l) {
                good.push(y * n + x);
            }
        }
    }
    good
}

fn seed(
    xy: &[Point],
    n: usize,
    sites: &[usize],
    s2: f64,
    b: &BudgetTracker<'_>,
) -> Result<Map, FitStop> {
    let mut map = [[0.; 2]; TERMS];
    for iteration in 0..4 {
        if !b.can_afford_us(150) {
            return Err(FitStop::SeedTime);
        }
        let mut a = [[0.; SEED]; SEED];
        let mut rhs = [[0.; SEED]; 2];
        let radius2 = s2 * [1., 0.25, 0.0625, 0.04][iteration];
        for &i in sites {
            let phi = basis(center(i % n, n), center(i / n, n));
            let d = sub(eval(&map, phi), xy[i]);
            let w = if iteration == 0 {
                1.
            } else {
                (radius2 / (radius2 + dot(d, d))).powi(2)
            };
            for j in 0..SEED {
                let f = w * phi[j];
                rhs[0][j] += f * xy[i][0];
                rhs[1][j] += f * xy[i][1];
                for k in j..SEED {
                    a[j][k] += f * phi[k];
                }
            }
        }
        for j in 0..SEED {
            for k in 0..j {
                a[j][k] = a[k][j];
            }
        }
        for (axis, r) in rhs.iter().enumerate() {
            let coeff = solve_damped_linear_system(a.as_flattened(), r, SEED, 1e-9)
                .ok_or(FitStop::SeedSolve)?;
            for (pair, v) in map.iter_mut().zip(coeff) {
                pair[axis] = v;
            }
        }
    }
    Ok(map)
}

struct Exposure<'a> {
    gray: &'a [u8],
    width: usize,
    height: usize,
    bits: &'a [u8],
    n: usize,
    radius2: f64,
}

impl Exposure<'_> {
    // Estimate a signed transition along one grid step. The template picks
    // the polarity, never the intensity or a replacement soft bit.
    fn edge(&self, p: Point, step: Point, sign: f64) -> Option<(f64, f64)> {
        let mut sum = 0.;
        let mut moment = 0.;
        let mut prev = 0.;
        for k in -4..=4 {
            let t = k as f64 * 0.1625;
            let lum = sample_luma(
                self.gray,
                self.width,
                self.height,
                [p[0] + t * step[0], p[1] + t * step[1]],
            ) as f64;
            if lum < 0. {
                return None;
            }
            if k > -4 {
                let mag = ((lum - prev) * sign).max(0.);
                sum += mag;
                moment += mag * (t - 0.08125);
            }
            prev = lum;
        }
        if sum <= 30. {
            return None;
        }
        Some((moment / sum, ((sum - 30.) / 170.).min(1.).powi(2)))
    }

    /// Compare measured contrast inside both sides of an expected
    /// transition. A low bit error count alone can hide displaced edges
    /// inside constant regions. Use the same offsets and signs on both maps.
    fn edge_support(&self, xy: &[Point], b: &BudgetTracker<'_>) -> Result<f64, FitStop> {
        let mut score = 0.;
        let n = self.n;
        for row in 0..n {
            if row % 8 == 0 && !b.can_afford_us(100) {
                return Err(FitStop::ContrastTime);
            }
            for i in row * n..(row + 1) * n {
                for j in [i + 1, i + n] {
                    if j >= xy.len() || (j == i + 1 && j % n == 0) || self.bits[i] == self.bits[j] {
                        continue;
                    }
                    let [x, y] = xy[i];
                    let [u, v] = xy[j];
                    for t in [0.23, 0.37] {
                        let sample = |a: f64| {
                            sample_luma(
                                self.gray,
                                self.width,
                                self.height,
                                [x + a * (u - x), y + a * (v - y)],
                            )
                        };
                        let l = sample(t);
                        let r = sample(1. - t);
                        if l >= 0. && r >= 0. {
                            let signed = if self.bits[i] != 0 { r - l } else { l - r };
                            score += f64::from(signed.clamp(0., 225.));
                        }
                    }
                }
            }
        }
        Ok(score)
    }

    fn refine(
        &self,
        map: &mut Map,
        initial: &Map,
        b: &BudgetTracker<'_>,
        cubic: bool,
    ) -> Result<usize, FitStop> {
        let mut a = [[0.; DOF]; DOF];
        let mut rhs = [0.; DOF];
        let n = self.n;
        let h = 1. / n as f64;
        let mut used = 0;
        let features = |u, v| {
            let mut phi = radial_basis(u, v, self.radius2);
            if cubic {
                phi[SEED..].fill(0.);
            }
            phi
        };
        for y in 0..n {
            if y % 4 == 0 && !b.can_afford_us(140) {
                return Err(FitStop::RefinementTime);
            }
            for x in 0..n {
                let i = y * n + x;
                for (axis, neighbor) in [(0, i + 1), (1, i + n)] {
                    if (axis == 0 && x + 1 == n)
                        || neighbor >= n * n
                        || self.bits[neighbor] == self.bits[i]
                    {
                        continue;
                    }
                    let (u, v) = (
                        center(x, n) + if axis == 0 { h } else { 0. },
                        center(y, n) + if axis == 1 { h } else { 0. },
                    );
                    let phi = features(u, v);
                    let p = eval(map, phi);
                    let du = sub(eval(map, features(u + h, v)), eval(map, features(u - h, v)));
                    let dv = sub(eval(map, features(u, v + h)), eval(map, features(u, v - h)));
                    let (step, tangent) = if axis == 0 { (du, dv) } else { (dv, du) };
                    let Some((delta, weight)) =
                        self.edge(p, step, if self.bits[i] != 0 { 1. } else { -1. })
                    else {
                        continue;
                    };
                    let len = dot(tangent, tangent).sqrt().max(1.);
                    let normal = [tangent[1] / len, -tangent[0] / len];
                    let offset = delta * dot(normal, step);
                    // Only the normal displacement is observed along an edge.
                    let mut j = [0.; DOF];
                    for k in 0..TERMS {
                        j[k] = phi[k] * normal[0];
                        j[TERMS + k] = phi[k] * normal[1];
                    }
                    for k in 0..DOF {
                        let f = weight * j[k];
                        rhs[k] += f * offset;
                        for l in k..DOF {
                            a[k][l] += f * j[l];
                        }
                    }
                    used += 1;
                }
            }
        }
        if used < 2 * DOF {
            return Err(FitStop::SparseEdges);
        }
        for j in 0..DOF {
            for k in 0..j {
                a[j][k] = a[k][j];
            }
            rhs[j] += 0.1 * (initial[j % TERMS][j / TERMS] - map[j % TERMS][j / TERMS]);
        }
        let d = solve_damped_linear_system(a.as_flattened(), &rhs, DOF, 0.1)
            .ok_or(FitStop::RefinementSolve)?;
        for j in 0..TERMS {
            map[j][0] += d[j];
            map[j][1] += d[TERMS + j];
        }
        Ok(used)
    }
}

// Sweep away from the two central axes. Project each new corner onto the
// signed-area half-plane determined by the two inward neighbors. This is
// the minimum Euclidean correction for that one inequality. Recheck all
// four Jacobians per bilinear cell before looking at any new soft bits.
fn orient(xy: &mut [Point], n: usize, s2: f64) -> Option<()> {
    let mid = n / 2;
    let floor = 0.16 * s2;
    for sy in [-1isize, 1] {
        for sx in [-1isize, 1] {
            for j in 1..=mid {
                let y = mid.wrapping_add_signed(sy * j as isize);
                for k in 1..=mid {
                    let x = mid.wrapping_add_signed(sx * k as isize);
                    let i = y * n + x;
                    let u = xy[i.wrapping_add_signed(-sx)];
                    let v = xy[i.wrapping_add_signed(-sy * n as isize)];
                    let w = sub(u, v);
                    let sign = (sx * sy) as f64;
                    let g = [sign * w[1], -sign * w[0]];
                    let deficit = floor - dot(sub(xy[i], u), g);
                    if deficit > 0. {
                        let norm = dot(g, g);
                        if norm < 1e-8 || deficit * deficit > 4. * s2 * norm {
                            return None;
                        }
                        xy[i][0] += g[0] * deficit / norm;
                        xy[i][1] += g[1] * deficit / norm;
                    }
                }
            }
        }
    }
    for row in 0..n - 1 {
        for i in row * n..row * n + n - 1 {
            let (a, b, c, d) = (xy[i], xy[i + 1], xy[i + n], xy[i + n + 1]);
            for u in [sub(b, a), sub(d, c)] {
                for v in [sub(c, a), sub(d, b)] {
                    let area = det(u, v);
                    if !area.is_finite() || area < 0.01 * s2 || area > 9. * s2 {
                        return None;
                    }
                }
            }
        }
    }
    Some(())
}

pub(crate) struct Fit {
    #[cfg(feature = "observation-study")]
    raw: Vec<f32>,
    pub centers: Vec<Point>,
    pub read: SoftGrid,
    pub payload: DecodedQrPayload,
    pub support: usize,
    pub edges: usize,
    pub before: usize,
    pub after: usize,
    pub steps: usize,
}

pub(crate) struct Input<'a> {
    pub payload: &'a DecodedQrPayload,
    pub soft_grid: &'a SoftGrid,
    pub module_xy: &'a [Point],
    pub sampling: SamplingSource,
    pub projective: bool,
}

/// Registration may move a poorly observed corner by several modules,
/// but a different address on a well supported patch is ambiguous. Bound
/// the fraction of trusted sites that move farther than one median pitch.
fn keeps_support(
    xy: &[Point],
    centers: impl Fn(usize) -> Point,
    sites: &[usize],
    limit2: f64,
) -> bool {
    let mut allowance = sites.len() / 20;
    for &i in sites {
        let d = sub(centers(i), xy[i]);
        if dot(d, d) > limit2 {
            if allowance == 0 {
                return false;
            }
            allowance -= 1;
        }
    }
    true
}

/// A seed that already displaces trusted sites by a third of a module
/// competes with the measured local geometry. Price one optical update
/// before committing to the remaining iterations. The square-root margin
/// is a scheduling tolerance, with no statistical independence assumption.
fn losing_support(before: usize, trial: usize) -> bool {
    let excess = trial.saturating_sub(before);
    excess.saturating_mul(excess) > before
}

fn has_inverted_cell(xy: &[Point], n: usize) -> bool {
    for y in 0..n - 1 {
        for i in y * n..y * n + n - 1 {
            let (a, b, c, d) = (xy[i], xy[i + 1], xy[i + n], xy[i + n + 1]);
            for u in [sub(b, a), sub(d, c)] {
                if det(u, sub(c, a)) <= 0. || det(u, sub(d, b)) <= 0. {
                    return true;
                }
            }
        }
    }
    false
}

struct Candidate {
    #[cfg(feature = "observation-study")]
    raw: Vec<f32>,
    centers: Vec<Point>,
    read: SoftGrid,
    edges: usize,
    after: usize,
    steps: usize,
}

/// One optional optical fit per stationary geometry. This is scheduling
/// state only. A fresh decode precedes every call, including a skipped fit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Review {
    #[default]
    Pending,
    Assessed,
}

fn retry_cost(count: usize) -> u64 {
    800 + 2 * count as u64
}

#[inline]
pub(crate) fn review_read(
    gray: &[u8],
    width: usize,
    height: usize,
    input: Input<'_>,
    budget: &BudgetTracker<'_>,
    review: &mut Review,
    #[cfg(feature = "observation-study")] study: Option<&crate::study::Study>,
    #[cfg(feature = "observation-study")] channel: &'static str,
) -> Option<Fit> {
    #[cfg(feature = "observation-study")]
    if let Some(s) = study {
        s.record(budget, || crate::study::Evidence::Read {
            channel,
            sample: crate::study::Sample::measured(
                input.module_xy,
                input.soft_grid,
                input.sampling,
                Some(input.payload),
            ),
        });
    }
    measured_fit(
        gray,
        width,
        height,
        input,
        budget,
        review,
        #[cfg(feature = "observation-study")]
        study,
    )
}

#[cfg(feature = "observation-study")]
mod direct;
#[cfg(feature = "observation-study")]
pub(crate) use direct::audit_direct;

fn measured_fit(
    gray: &[u8],
    width: usize,
    height: usize,
    input: Input<'_>,
    budget: &BudgetTracker<'_>,
    review: &mut Review,
    #[cfg(feature = "observation-study")] study: Option<&crate::study::Study>,
) -> Option<Fit> {
    let result = register_once(
        gray,
        width,
        height,
        input,
        budget,
        review,
        #[cfg(feature = "observation-study")]
        study,
    );
    #[cfg(feature = "observation-study")]
    if let (Some(s), Err(stop)) = (study, &result) {
        s.record(budget, || crate::study::Evidence::StoppedFit {
            stop: *stop,
            alternate: false,
        });
    }
    let fit = result.ok();
    #[cfg(feature = "observation-study")]
    if let Some(s) = study {
        s.record(budget, || crate::study::Evidence::Registration {
            outcome: if fit.is_some() {
                "verified"
            } else if matches!(review, Review::Assessed) {
                "assessed"
            } else {
                "unresolved"
            },
            fit: fit.as_ref().map(|x| {
                crate::study::Sample::measured(
                    &x.centers,
                    &x.read,
                    SamplingSource::Adaptive,
                    Some(&x.payload),
                )
                .with_raw(Some(&x.raw))
            }),
        });
    }
    fit
}

#[cfg(test)]
pub(crate) fn register(
    gray: &[u8],
    width: usize,
    height: usize,
    input: Input<'_>,
    budget: &BudgetTracker<'_>,
    review: &mut Review,
) -> Result<Fit, FitStop> {
    register_once(
        gray,
        width,
        height,
        input,
        budget,
        review,
        #[cfg(feature = "observation-study")]
        None,
    )
}

fn register_once(
    gray: &[u8],
    width: usize,
    height: usize,
    hit: Input<'_>,
    budget: &BudgetTracker<'_>,
    review: &mut Review,
    #[cfg(feature = "observation-study")] study: Option<&crate::study::Study>,
) -> Result<Fit, FitStop> {
    if *review == Review::Assessed {
        return Err(FitStop::AlreadyAssessed);
    }
    let n = hit.payload.version.matrix_size();
    let count = n * n;
    let xy = hit.module_xy;
    if hit.soft_grid.size != n || hit.soft_grid.llr.len() != count || xy.len() != count {
        return Err(FitStop::InvalidGrid);
    }
    if !(matches!(
        hit.sampling,
        SamplingSource::Adaptive | SamplingSource::Global
    ) || (hit.projective && hit.sampling == SamplingSource::Joined))
    {
        return Err(FitStop::IneligibleSource);
    }
    if hit.projective && hit.payload.total_rs_errors_corrected == 0 {
        return Err(FitStop::CleanProjective);
    }
    if !budget.can_afford_us(400 + count as u64 / 3) {
        return Err(FitStop::AdmissionTime);
    }
    if budget.evaluations().saturating_add(2) > budget.evaluation_limit() {
        return Err(FitStop::EvaluationLimit);
    }
    let inverted = !hit.projective && has_inverted_cell(xy, n);
    if !inverted && hit.payload.total_rs_errors_corrected == 0 {
        return Err(FitStop::CleanRegular);
    }
    let bits = template(hit.payload).ok_or(FitStop::Template)?;
    let before = residual(hit.soft_grid, &bits);
    let insufficient =
        before < 4 || (!inverted && (before < 8 || before * 80 < count)) || before * 3 > count;
    let sites = (!insufficient).then(|| supported(hit.soft_grid, &bits));
    #[cfg(feature = "observation-study")]
    if let Some(s) = study {
        s.record(budget, || crate::study::Evidence::FitInput {
            inverted,
            template: bits.clone(),
            residual: before,
            support: sites.as_ref().map(Vec::len),
        });
    }
    let sites = sites.ok_or(FitStop::Residual)?;
    if sites.len() * 2 < count {
        return Err(FitStop::Support);
    }
    let scale = pitch2(xy, n).ok_or(FitStop::Pitch)?;
    let pilot = Pilot {
        bits: &bits,
        sites: &sites,
        scale,
        before,
        inverted,
    };
    let fit = fit_supported(
        gray,
        width,
        height,
        hit,
        pilot,
        budget,
        #[cfg(feature = "observation-study")]
        study,
    );
    // Keep the opportunity after an interruption. Only a completed fit
    // or a rejection with headroom for every optical step can retire it.
    if fit.is_ok() || budget.can_afford_us(retry_cost(count)) {
        *review = Review::Assessed;
    }
    fit
}

struct Pilot<'a> {
    bits: &'a [u8],
    sites: &'a [usize],
    scale: f64,
    before: usize,
    inverted: bool,
}
fn fit_supported(
    gray: &[u8],
    width: usize,
    height: usize,
    hit: Input<'_>,
    pilot: Pilot<'_>,
    budget: &BudgetTracker<'_>,
    #[cfg(feature = "observation-study")] study: Option<&crate::study::Study>,
) -> Result<Fit, FitStop> {
    let Pilot {
        bits,
        sites,
        scale,
        before,
        inverted,
    } = pilot;
    let xy = hit.module_xy;
    let n = hit.soft_grid.size;
    let count = n * n;
    let initial = seed(xy, n, sites, scale, budget)?;
    let propose = |radius2| -> Result<Candidate, FitStop> {
        let e = Exposure {
            gray,
            width,
            height,
            bits,
            n,
            radius2,
        };
        let mut map = initial;
        let mut edges = 0;
        let mut steps = 0;
        // A plane has no local curvature information. First recover its
        // lower-order bending, then allow the fourth-degree correction.
        let warm = if hit.projective { 3 } else { 0 };
        let at =
            |m: &Map, i: usize| eval(m, radial_basis(center(i % n, n), center(i / n, n), radius2));
        let contested = !keeps_support(xy, |i| at(&initial, i), sites, scale / 9.);
        let mut centers = Vec::with_capacity(count);
        for iteration in 0..warm + 3 {
            if !budget.can_afford_us(240 + count as u64 / 5) {
                break;
            }
            edges = e.refine(&mut map, &initial, budget, iteration < warm)?;
            steps += 1;
            if contested && steps == 1 {
                if !budget.can_afford_us(180 + count as u64 / 5) {
                    return Err(FitStop::PilotTime);
                }
                centers.extend((0..count).map(|i| at(&map, i)));
                let pilot = sample_adaptive_soft_grid(gray, width, height, &centers, n, None);
                if losing_support(before, residual(&pilot, bits)) {
                    return Err(FitStop::PilotSupport);
                }
                centers.clear();
            }
        }
        if steps == 0 || !budget.can_afford_us(180) {
            return Err(FitStop::SamplingTime);
        }
        centers.extend((0..count).map(|i| at(&map, i)));
        orient(&mut centers, n, scale).ok_or(FitStop::Orientation)?;
        if !keeps_support(xy, |i| centers[i], sites, scale) {
            return Err(FitStop::LostSupport);
        }
        if centers.iter().any(|&[x, y]| {
            x < 0.5 || y < 0.5 || x >= width as f64 - 1.5 || y >= height as f64 - 1.5
        }) {
            return Err(FitStop::Outside);
        }
        #[cfg(not(feature = "observation-study"))]
        let read = sample_adaptive_soft_grid(gray, width, height, &centers, n, None);
        #[cfg(feature = "observation-study")]
        let (read, raw) = super::sample_adaptive_with_raw(gray, width, height, &centers, n, None);
        let after = residual(&read, bits);
        // Cell regularity is necessary but does not establish optical
        // support. Require both lower sign error and stronger edge contrast.
        if after * 2 > before {
            return Err(FitStop::SignImprovement);
        }
        if e.edge_support(&centers, budget)? <= e.edge_support(xy, budget)? {
            return Err(FitStop::Contrast);
        }
        Ok(Candidate {
            #[cfg(feature = "observation-study")]
            raw,
            centers,
            read,
            after,
            edges,
            steps,
        })
    };
    // If extrapolation to the corners lacks support, test the inscribed
    // disk. Reuse the same seed and evidence. Only one result can enter
    // the codec, and a rejected verification never retries that payload.
    let candidate = propose(radial_limit(&initial, n, scale)).or_else(|stop| {
        if !inverted || !budget.can_afford_us(retry_cost(count)) {
            return Err(stop);
        }
        #[cfg(feature = "observation-study")]
        if let Some(s) = study {
            s.record(budget, || crate::study::Evidence::StoppedFit {
                stop,
                alternate: true,
            });
        }
        propose(1.)
    })?;
    let Candidate {
        #[cfg(feature = "observation-study")]
        raw,
        centers,
        read,
        after,
        edges,
        steps,
    } = candidate;
    if !budget.can_afford_us(140) {
        return Err(FitStop::VerificationTime);
    }
    let context = ModuleOpticalContext::with_ledger(&read, Some(budget.verification_ledger()));
    let result = decode_soft_grid_with_budget(&context, true, Some(budget));
    budget.record_evaluation();
    let matches = result.as_ref().is_some_and(|p| same_code(hit.payload, p));
    if !matches {
        #[cfg(feature = "observation-study")]
        if let Some(s) = study {
            s.record(budget, || crate::study::Evidence::RejectedFit {
                reason: if result.is_some() {
                    "conflict"
                } else if !budget.has_budget() {
                    "interrupted"
                } else {
                    "no-read"
                },
                sample: crate::study::Sample::measured(
                    &centers,
                    &read,
                    SamplingSource::Adaptive,
                    result.as_ref(),
                )
                .with_raw(Some(&raw)),
            });
        }
        return Err(if result.is_some() {
            FitStop::CodeChanged
        } else {
            FitStop::Unverified
        });
    }
    let payload = result.ok_or(FitStop::Unverified)?;
    Ok(Fit {
        #[cfg(feature = "observation-study")]
        raw,
        centers,
        read,
        payload,
        support: sites.len(),
        edges,
        before,
        after,
        steps,
    })
}

fn same_code(a: &DecodedQrPayload, b: &DecodedQrPayload) -> bool {
    a.version == b.version
        && a.ec_level == b.ec_level
        && a.mask == b.mask
        && a.transposed == b.transposed
        && a.data_codewords == b.data_codewords
        && a.raw_bytes == b.raw_bytes
}

impl Fit {
    pub(crate) fn evidence(
        &self,
        channel: &'static str,
        sampling: SamplingSource,
        initial_centers: Vec<f32>,
        initial_llr: &[f32],
    ) -> alloc::boxed::Box<qristal_trace::EdgeFitEvidence> {
        alloc::boxed::Box::new(qristal_trace::EdgeFitEvidence {
            channel,
            sampling,
            initial_centers,
            initial_llr: initial_llr.to_vec(),
            support: self.support,
            edges: self.edges,
            steps: self.steps,
            before: self.before,
            after: self.after,
        })
    }

    pub(crate) fn commit(self, hit: &mut LatticeChartDecodeHit) {
        let (grid, corners) = build_control_grid_33x33(&self.centers, self.read.size);
        hit.control_grid_33x33 = grid;
        hit.corners_px = corners;
        hit.module_xy = self.centers;
        hit.soft_grid = self.read;
        hit.payload = self.payload;
        hit.sampling = SamplingSource::Adaptive;
        hit.stage_tag = "chart-edge-registered";
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radial_continuation_matches_value_and_slope_and_stays_linear() {
        let eps = 1e-6;
        for (x, y) in [(1., 0.), (0., -1.), (0.6, -0.8)] {
            let ray = |r| radial_basis(x * r, y * r, 1.);
            let (left, knot, right) = (ray(1. - eps), ray(1.), ray(1. + eps));
            let (far, end) = (ray(2.), ray(3.));
            for i in 0..TERMS {
                assert!((knot[i] - basis(x, y)[i]).abs() < 1e-12);
                let slope = far[i] - knot[i];
                assert!((slope - (knot[i] - left[i]) / eps).abs() < 1e-5);
                assert!((slope - (right[i] - knot[i]) / eps).abs() < 1e-8);
                assert!((end[i] - far[i] - slope).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn a_local_fold_cannot_be_hidden_by_the_average_area() {
        let mut grid: Vec<Point> = (0..25).map(|i| [(i % 5) as f64, (i / 5) as f64]).collect();
        let original = grid.clone();
        assert!(!has_inverted_cell(&grid, 5));
        assert_eq!(orient(&mut grid, 5, 1.), Some(()));
        assert_eq!(grid, original);
        grid.swap(11, 12);
        assert!(has_inverted_cell(&grid, 5));
        assert!(orient(&mut grid, 5, 1.).is_none());
        grid = original;
        grid[12][0] = f64::NAN;
        assert!(orient(&mut grid, 5, 1.).is_none());
    }

    #[test]
    fn pilot_tolerance_does_not_reject_a_small_increase() {
        assert!(!losing_support(16, 12));
        assert!(!losing_support(16, 20));
        assert!(losing_support(16, 21));
    }

    #[test]
    fn supported_addresses_allow_at_most_five_percent_beyond_one_pitch() {
        let xy = vec![[0., 0.]; 21];
        let mut proposal = vec![[3., 4.]; 21];
        let sites: Vec<_> = (0..20).collect();
        proposal[20] = [15., 0.]; // Unobserved
        proposal[4] = [5.01, 0.];
        assert!(keeps_support(&xy, |i| proposal[i], &sites, 25.));
        proposal[8] = [0., -5.01];
        assert!(!keeps_support(&xy, |i| proposal[i], &sites, 25.));
    }
}
