//! Resolve local pitch aliases left by corner-only lattice transport.
//!
//! A step of one cell and a step of two cells can both have a zero
//! integer residual. Reuse the *edge* observations of this same sensor
//! octave. For a row g of the inverse local frame and a measured site z,
//! parallel module edges y should have a common phase g.(y-z) mod 1.
//! Fit the two rows separately. Their phases refine z before constructing
//! the very same Itoh graph as for the initial frame. No previous graph
//! addresses, cut certificate or verification ledger are carried over.

use super::{
    apply_2x2, bands, invert_2x2, AcquisitionStop, BudgetTracker, CellGrid2D, DetectedSites,
    LatticeSites, LatticeTransportState, PreparedLatticeSites, PreparedRoi,
};
use alloc::vec::Vec;
use core::array;
use qristal_trace::MetricSite;

type Matrix = [f64; 4];
type Point = [f64; 2];
#[inline]
fn add([x, y]: Point, [a, b]: Point) -> Point {
    [x + a, y + b]
}
#[inline]
fn sub([x, y]: Point, [a, b]: Point) -> Point {
    [x - a, y - b]
}
#[inline]
fn dot([x, y]: Point, [a, b]: Point) -> f64 {
    x * a + y * b
}
#[inline]
fn scale([x, y]: Point, k: f64) -> Point {
    [x * k, y * k]
}
#[inline]
fn unit(u: Point) -> Point {
    scale(u, 1. / dot(u, u).sqrt().max(1e-9))
}
#[inline]
fn det([a, b, c, d]: Matrix) -> f64 {
    a * d - b * c
}

#[derive(Clone, Copy)]
struct Peak {
    z: Point,
    n: Point,
    w: f64,
}

// 4 modules on either side of z. A projection is quantized to the
// nearest 1/16 module. Test 0.4, 0.5, ..., 3.1 cycles per normalized module.
// This is a proposal bank. Finite resolution and the log prior cannot
// prove that the true frequency is present or that the top peak is unique.
const L: usize = 64;
const F: usize = 28;
const RADIUS: f64 = 4.;
const WIDTH: usize = 2 * L + 1;
struct Harmonics {
    cos: [[f32; F]; L + 1],
    sin: [[f32; F]; L + 1],
    freq: [f32; F],
    log_freq: [f32; F],
    pitch_prior: f32,
}

#[derive(Clone, Copy)]
struct Axis {
    frequency: f64,
    phase: f64,
    concentration_sq: f64,
    measured: bool,
}

impl Harmonics {
    fn new() -> Self {
        let freq = array::from_fn(|i| (i + 4) as f32 * 0.1);
        // The roots repeat after 160 bins for this grid of frequencies.
        let roots: [(f32, f32); 160] = array::from_fn(|j| {
            let t = core::f64::consts::TAU * (j as f64 / 160.);
            (t.sin() as f32, t.cos() as f32)
        });
        Self {
            pitch_prior: 0.18,
            cos: array::from_fn(|j| array::from_fn(|i| roots[j * (i + 4) % 160].1)),
            sin: array::from_fn(|j| array::from_fn(|i| roots[j * (i + 4) % 160].0)),
            freq,
            log_freq: freq.map(f32::ln),
        }
    }
    fn response(&self, hist: &[f32; WIDTH], prior: f64) -> Axis {
        // Pair the even (cos) and odd (sin) parts and reduce in
        // increasing radius order. Adjacent lanes are frequencies.
        let mut re = [hist[L]; F];
        let mut im = [0.; F];
        let mut mass = hist[L];
        for j in 1..=L {
            let (a, b) = (hist[L + j], hist[L - j]);
            // An empty pair contributes to neither mass nor any Fourier
            // coefficient. Keep the radial order of all nonzero terms.
            if a == 0. && b == 0. {
                continue;
            }
            mass += a + b;
            for i in 0..F {
                re[i] += (a + b) * self.cos[j][i];
                im[i] += (a - b) * self.sin[j][i];
            }
        }
        if mass < 1. || !mass.is_finite() {
            return Axis {
                measured: false,
                frequency: prior,
                phase: 0.,
                concentration_sq: 0.,
            };
        }
        let log_prior = (prior as f32).max(0.01).ln();
        let power: [f32; F] = array::from_fn(|i| re[i] * re[i] + im[i] * im[i]);
        let scores: [f32; F] = array::from_fn(|i| {
            // Perfect harmonics tie in a noiseless integer lattice.
            // Prefer the fundamental and impose a bounded pitch prior.
            power[i].sqrt() / mass
                - 0.03 * self.freq[i]
                - self.pitch_prior * (self.log_freq[i] - log_prior).abs().min(1.4)
        });
        let mut k = 0;
        for i in 1..F {
            if scores[i] > scores[k] {
                k = i;
            }
        }
        Axis {
            measured: true,
            frequency: f64::from(self.freq[k]),
            phase: f64::from(im[k]).atan2(f64::from(re[k])) / core::f64::consts::TAU,
            concentration_sq: (f64::from(power[k]) / f64::from(mass * mass)).clamp(0., 1.),
        }
    }
}

#[derive(Clone, Copy)]
struct Fit {
    frame: Matrix,
    phase: Point,
    strength: Point,
    measured: [bool; 2],
}
impl Fit {
    fn prior(frame: Matrix) -> Self {
        Self {
            measured: [false; 2],
            frame,
            phase: [0.; 2],
            strength: [0.; 2],
        }
    }
    // Damp low-coherence votes and cap each step at a quarter module.
    fn delta(self) -> Point {
        apply_2x2(
            self.frame,
            array::from_fn(|k| 0.5 * self.strength[k] * self.phase[k]),
        )
    }
}

fn axes(peak: &[Peak], mut u: Point, mut v: Point) -> [Point; 2] {
    // NMS has no edge polarity. Odd powers orient the normal to the
    // nearer prior axis without giving a sign to the contrast.
    for _ in 0..2 {
        let (mut x, mut y) = ([0., 0.], [0., 0.]);
        for e in peak {
            let a = dot(e.n, u);
            let b = dot(e.n, v);
            let (ax, ay) = if a.abs() >= b.abs() { (a, 0.) } else { (0., b) };
            x = add(x, scale(e.n, e.w * ax * ax.powi(8)));
            y = add(y, scale(e.n, e.w * ay * ay.powi(8)));
        }
        if dot(x, x) > 0.25 {
            u = unit(x);
        }
        if dot(y, y) > 0.25 {
            v = unit(y);
        }
    }
    [u, v]
}

fn estimate(prior: Matrix, peaks: &[Peak], bank: &Harmonics) -> Fit {
    let Some([a, b, c, d]) = invert_2x2(prior) else {
        return Fit::prior(prior);
    };
    let initial = [[a, b], [c, d]];
    let directions = axes(peaks, unit(initial[0]), unit(initial[1]));
    let mut hist = [[0.; WIDTH]; 2];
    for e in peaks {
        let a = dot(e.n, directions[0]).abs();
        let b = dot(e.n, directions[1]).abs();
        let k = usize::from(a < b);
        let w = e.w * (if k == 0 { a } else { b }).powi(10);
        let p = dot(e.z, directions[k]);
        let bin = (p * (L as f64 / RADIUS) + L as f64 + 0.5) as usize;
        hist[k][bin.min(WIDTH - 1)] += w as f32;
    }
    let fit: [Axis; 2] =
        array::from_fn(|k| bank.response(&hist[k], dot(initial[k], initial[k]).sqrt()));
    let [x, y] = scale(directions[0], fit[0].frequency);
    let [z, t] = scale(directions[1], fit[1].frequency);
    let Some(frame) = invert_2x2([x, y, z, t]) else {
        return Fit::prior(prior);
    };
    if !(0.08..=4.5).contains(&det(frame)) {
        return Fit::prior(prior);
    }
    Fit {
        measured: fit.map(|f| f.measured),
        frame,
        phase: fit.map(|f| f.phase),
        strength: fit.map(|f| f.concentration_sq),
    }
}

// Locate a non-maximum-suppressed edge on the signed directional
// derivative. Sample one dominant-axis pixel to either side of the
// center. Interpolate the other coordinate, then fit a parabola.
// Opposite edge polarity gives exactly the same offset in pixels.
pub(super) fn subpixel(rows: [(&[i16], &[i16]); 3], i: usize) -> Option<(Point, Point, f64)> {
    let pair = |row: usize, col: usize| {
        (
            f32::from(rows[row].0[col]) * (1. / 64.),
            f32::from(rows[row].1[col]) * (1. / 64.),
        )
    };
    let (a, b) = pair(1, i);
    let (mx, my) = (a.abs(), b.abs());
    let major = mx.max(my);
    if major == 0. {
        return None;
    }
    let w = mx.min(my) / major;
    let polarity = a.is_sign_negative() == b.is_sign_negative();
    let project = |row, col| {
        let (u, v) = pair(row, col);
        u * a + v * b
    };
    let (l, r, dl, dr, orient) = if mx >= my {
        let (lo, hi) = if polarity { (0, 2) } else { (2, 0) };
        (
            project(1, i - 1),
            project(1, i + 1),
            project(lo, i - 1),
            project(hi, i + 1),
            a,
        )
    } else {
        let (lo, hi) = if polarity {
            (i - 1, i + 1)
        } else {
            (i + 1, i - 1)
        };
        (
            project(0, i),
            project(2, i),
            project(0, lo),
            project(2, hi),
            b,
        )
    };
    let left = l + w * (dl - l);
    let right = r + w * (dr - r);
    let energy = a * a + b * b;
    if energy < left || energy <= right {
        return None;
    }
    let off = 0.5 * (right - left) / ((energy - left) + (energy - right));
    let t = orient.signum() * off / major;
    Some((
        [f64::from(a * t), f64::from(b * t)],
        [f64::from(a), f64::from(b)],
        f64::from(energy.sqrt()),
    ))
}

fn peaks(
    roi: &PreparedRoi,
    sensor: &bands::Features,
    budget: &BudgetTracker<'_>,
) -> Result<Vec<Peak>, AcquisitionStop> {
    let basis = invert_2x2(roi.inv_basis).ok_or(AcquisitionStop::Unsupported)?;
    // Thin the raster in its deterministic edge order. The stride
    // corresponds to about three observations per nominal module.
    let stride = (roi.pitch_px / 3.0).round().clamp(1., 6.) as usize;
    let mut peaks = Vec::with_capacity((roi.rh * roi.rw) / (18 * stride));
    let mut count = 0;
    for band in sensor.ridge_bands(roi, budget) {
        for (index, sample) in band.ok_or(AcquisitionStop::Interrupted)?.iter().enumerate() {
            if index % 512 == 0 && !budget.has_time_budget() {
                return Err(AcquisitionStop::Interrupted);
            }
            count += 1;
            if count < stride {
                continue;
            }
            count = 0;
            let (i, y) = (sample.x as usize, sample.y as usize);
            let (gx, gy) = sensor.gradient_row(y);
            let (dx, dy) = (f32::from(gx[i]) * (1. / 64.), f32::from(gy[i]) * (1. / 64.));
            let (a, b, mass) = (
                f64::from(dx),
                f64::from(dy),
                f64::from((dx * dx + dy * dy).sqrt()),
            );
            let offset = sample.offset.map(f64::from);
            let d = add(
                sub([(roi.x0 + i) as f64, (roi.y0 + y) as f64], roi.tl),
                offset,
            );
            let z = add(apply_2x2(roi.inv_basis, d), [3.5, 3.5]);
            // Points pull back by B^-1. Normals are covectors, B^T n.
            let n = unit([basis[0] * a + basis[2] * b, basis[1] * a + basis[3] * b]);
            peaks.push(Peak {
                z,
                n,
                w: mass * 0.01,
            });
        }
    }
    if peaks.len() < 32 {
        return Err(AcquisitionStop::Unsupported);
    }
    Ok(peaks)
}

fn robust_frame(
    z: &[Point],
    frames: &[Matrix],
    i: usize,
    grid: &CellGrid2D,
    scratch: &mut Vec<(f64, usize)>,
) -> Matrix {
    let p = z[i];
    scratch.clear();
    grid.for_each_in_radius(p[0], p[1], 3.2, |j| {
        let d = sub(z[j], p);
        let r2 = dot(d, d);
        if r2 <= 3.2 * 3.2 {
            scratch.push((r2, j));
        }
    });
    if scratch.len() > 16 {
        scratch.select_nth_unstable_by(16, |a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }
    let n = scratch.len().min(16);
    if n == 0 {
        return frames[i];
    }
    let m = array::from_fn(|k| {
        let mut b = [0.; 16];
        for (x, &(_, j)) in b.iter_mut().zip(scratch.iter()) {
            *x = frames[j][k];
        }
        b[..n].sort_unstable_by(f64::total_cmp);
        0.5 * (b[(n - 1) / 2] + b[n / 2])
    });
    if det(m) > 0.12 {
        m
    } else {
        frames[i]
    }
}

mod waves;
use waves::{Pass, Pending, STRIDE};

struct Batch {
    fits: Vec<Fit>,
    // The priors actually consumed by the second fit. Empty on the pilot
    // pass and when there is no detailed receipt.
    recorded: Vec<Matrix>,
}
pub(crate) struct MetricBranch {
    pub graph: LatticeTransportState,
    pub evidence: Vec<MetricSite>,
    pub peaks: u32,
}

/// Reciprocal measurements use the same unshifted edge maxima and the
/// same detector corner index, whether conditioned on the finder basis
/// or on local angular frames. Nothing after a change of address is kept.
pub(super) struct SpectralSupport {
    // One unconditioned pilot per fixed observation. Angular priors never
    // enter this slot and never consume it.
    pilot: std::sync::OnceLock<Vec<Matrix>>,
    pending: Pending,
    peaks: Vec<Peak>,
    corners: CellGrid2D,
    edges: CellGrid2D,
}

impl SpectralSupport {
    fn measure(
        roi: &PreparedRoi,
        sensor: &bands::Features,
        positions: &[Point],
        budget: &BudgetTracker<'_>,
    ) -> Result<Self, AcquisitionStop> {
        let peaks = peaks(roi, sensor, budget)?;
        let corners = CellGrid2D::build(positions, 2.65);
        let edges = CellGrid2D::from_positions(peaks.iter().map(|p| p.z), 2.);
        if !budget.has_time_budget() {
            return Err(AcquisitionStop::Interrupted);
        }
        Ok(Self {
            pilot: Default::default(),
            pending: Default::default(),
            peaks,
            corners,
            edges,
        })
    }
}

impl DetectedSites<'_> {
    // The borrow rules out frame replacement. Identity also rules out
    // mixing two extant ROIs with identical dimensions but different data.
    pub(super) fn bound_to(&self, roi: &PreparedRoi) -> Result<(), AcquisitionStop> {
        if core::ptr::eq(self.source, roi) {
            Ok(())
        } else {
            Err(AcquisitionStop::Unsupported)
        }
    }
    fn support(
        &self,
        roi: &PreparedRoi,
        budget: &BudgetTracker<'_>,
    ) -> Result<&SpectralSupport, AcquisitionStop> {
        if !budget.has_time_budget() {
            return Err(AcquisitionStop::Interrupted);
        }
        self.bound_to(roi)?;
        if let Some(field) = self.spectral.get() {
            return Ok(field);
        }
        let field = SpectralSupport::measure(roi, &self.sensor, &self.normalized, budget)?;
        // Publish only a complete observation. Fallible initialization
        // must not poison a later attempt after an interrupted measurement.
        Ok(self.spectral.get_or_init(|| Box::new(field)))
    }
}

impl PreparedLatticeSites {
    /// Refit a completed weak-prior observation using the angular prior.
    /// Do not construct or spend time on the unshifted forest, which
    /// cannot be used after phase correction. Retain position ordering.
    #[cfg(feature = "learned-lattice")]
    pub(crate) fn refit_phase<P: qristal_hal::ParallelPool>(
        &self,
        detected: &DetectedSites<'_>,
        budget: &BudgetTracker<'_>,
        pool: &P,
        capture: bool,
    ) -> Result<MetricBranch, AcquisitionStop> {
        let field = detected.support(&self.roi, budget)?;
        let sites = self.complete(detected, budget, pool)?;
        let frames = sites.fit_frames(&field.corners, budget, pool)?;
        self.chart().fit_metric(
            &sites.pts,
            &sites.z_norm,
            Some(&frames),
            field,
            budget,
            pool,
            capture,
        )
    }

    pub(crate) fn reciprocal<P: qristal_hal::ParallelPool>(
        &self,
        g: &LatticeTransportState,
        sensor: &bands::Features,
        budget: &BudgetTracker<'_>,
        pool: &P,
        capture: bool,
    ) -> Result<MetricBranch, AcquisitionStop> {
        self.chart().fit_metric(
            &g.pts,
            &g.z_norm,
            Some(&g.local_frames),
            &SpectralSupport::measure(&self.roi, sensor, &g.z_norm, budget)?,
            budget,
            pool,
            capture,
        )
    }

    /// With no corner-derived basis, start at the finder frame and
    /// estimate the reciprocal field twice. Only the second pass changes
    /// the positions. Both passes see exactly the same peaks and sites.
    pub(crate) fn phase_graph<P: qristal_hal::ParallelPool>(
        &self,
        sites: &DetectedSites<'_>,
        budget: &BudgetTracker<'_>,
        pool: &P,
        capture: bool,
    ) -> Result<MetricBranch, AcquisitionStop> {
        let mut points = sites.pixels.clone();
        self.finish_points(&mut points);
        self.chart().fit_metric(
            &points,
            &sites.normalized,
            None,
            sites.support(&self.roi, budget)?,
            budget,
            pool,
            capture,
        )
    }
}
/// Geometry sufficient for the two fits. Neither the detector raster nor
/// its optical gradients are needed to continue once the ridge positions,
/// normals and relative masses have been measured.
struct MetricFrame<'a> {
    n: usize,
    pitch: f64,
    origin: Point,
    basis: Matrix,
    rings: &'a [super::FinderAnchorRings],
}

impl PreparedLatticeSites {
    fn chart(&self) -> MetricFrame<'_> {
        MetricFrame {
            n: self.rough_n,
            pitch: self.pitch_px,
            origin: self.tl_center,
            basis: self.basis,
            rings: &self.finder_rings,
        }
    }

    /// Consume, never copy, the support paired with these exact sites.
    /// A stale or incomplete detector has no valid metric to continue.
    #[cfg(feature = "learned-lattice")]
    pub(crate) fn checkpoint(&self, detected: DetectedSites<'_>) -> Option<Box<PhaseObservation>> {
        detected.bound_to(&self.roi).ok()?;
        let field = detected.spectral.into_inner()?;
        let mut pts = detected.pixels;
        self.finish_points(&mut pts);
        Some(Box::new(PhaseObservation {
            lens: LatticeSites {
                rough_n: self.rough_n,
                pitch_px: self.pitch_px,
                tl_center: self.tl_center,
                basis: self.basis,
                finder_rings: self.finder_rings.clone(),
                pts,
                z_norm: detected.normalized,
                hists: Vec::new(),
            },
            field,
            attempts: 0,
            held: 0,
        }))
    }
}

/// This only proposes an old geometry to the next registered exposure.
/// Reading, RS verification and the false-positive ledger stay frame-local.
#[cfg(feature = "learned-lattice")]
pub(crate) struct PhaseObservation {
    lens: LatticeSites,
    field: Box<SpectralSupport>,
    attempts: u8,
    held: u8,
}

#[cfg(feature = "learned-lattice")]
impl PhaseObservation {
    pub(crate) fn can_resume(&self) -> bool {
        self.attempts < 2 && self.held < 2
    }
    pub(crate) fn defer(&mut self) -> bool {
        self.held = self.held.saturating_add(1);
        self.can_resume()
    }
    pub(crate) fn resume(
        &mut self,
        budget: &BudgetTracker<'_>,
        pool: &impl qristal_hal::ParallelPool,
        capture: bool,
    ) -> Result<MetricBranch, AcquisitionStop> {
        if !self.can_resume() {
            return Err(AcquisitionStop::Unsupported);
        }
        self.attempts += 1;
        let lens = &self.lens;
        let chart = MetricFrame {
            n: lens.rough_n,
            pitch: lens.pitch_px,
            origin: lens.tl_center,
            basis: lens.basis,
            rings: &lens.finder_rings,
        };
        chart.fit_metric(
            &lens.pts,
            &lens.z_norm,
            None,
            &self.field,
            budget,
            pool,
            capture,
        )
    }
}

impl MetricFrame<'_> {
    fn fit_metric<P: qristal_hal::ParallelPool>(
        &self,
        src: &[Point],
        z_norm: &[Point],
        proposal: Option<&[Matrix]>,
        field: &SpectralSupport,
        budget: &BudgetTracker<'_>,
        pool: &P,
        capture: bool,
    ) -> Result<MetricBranch, AcquisitionStop> {
        if !budget.has_time_budget() {
            return Err(AcquisitionStop::Interrupted);
        }
        let SpectralSupport {
            peaks: pts,
            corners: corner_grid,
            edges: edge_grid,
            pilot,
            pending,
        } = field;
        let mut bank = Harmonics::new();
        // The angular corner estimator fixes a stronger approximate
        // local scale. With only finder coordinates that prior is weak.
        if proposal.is_none() {
            bank.pitch_prior = 0.08;
        }
        let count = src.len();
        let measure = |priors: Option<&[Matrix]>,
                       start: usize,
                       budget: &BudgetTracker<'_>|
         -> Option<Batch> {
            let record = capture && priors.is_some();
            let mut recorded = Vec::with_capacity(if record { STRIDE } else { 0 });
            let mut cols = Vec::with_capacity(STRIDE);
            let mut obs = Vec::with_capacity(192);
            let mut scratch = Vec::with_capacity(48);
            for i in start..(start + STRIDE).min(count) {
                if i % 2 == 0 && !budget.has_time_budget() {
                    return None;
                }
                let v = z_norm[i];
                let d = priors.map_or([1., 0., 0., 1.], |frames| {
                    robust_frame(z_norm, frames, i, corner_grid, &mut scratch)
                });
                obs.clear();
                edge_grid.for_each_in_radius(v[0], v[1], RADIUS, |j| {
                    let e = pts[j];
                    let z = sub(e.z, v);
                    let r2 = dot(z, z);
                    if r2 < RADIUS * RADIUS {
                        obs.push(Peak {
                            z,
                            n: e.n,
                            w: e.w * (1. - r2 * (1. / 24.)).powi(4),
                        });
                    }
                });
                if record {
                    recorded.push(d);
                }
                cols.push(estimate(d, &obs, &bank));
            }
            Some(Batch {
                fits: cols,
                recorded,
            })
        };
        let basis = match proposal {
            Some(frames) => frames,
            None => match pilot.get() {
                Some(done) => done,
                None => {
                    let frames = pending.run(
                        Pass::Pilot,
                        count,
                        budget,
                        pool,
                        |i, window| measure(None, i, window),
                        |parts| {
                            let mut frames = Vec::with_capacity(count);
                            for b in parts.iter().flatten() {
                                frames.extend(b.fits.iter().map(|x| x.frame));
                            }
                            Ok(frames)
                        },
                    )?;
                    pilot.get_or_init(|| frames)
                }
            },
        };
        let pass = if proposal.is_some() {
            Pass::Angular
        } else {
            Pass::Phase { record: capture }
        };
        pending.run(
            pass,
            count,
            budget,
            pool,
            |i, window| measure(Some(basis), i, window),
            |parts| {
                // Do not publish an alternate graph if neither axis in this
                // view was observed. A missing local axis keeps its prior.
                if !parts
                    .iter()
                    .flatten()
                    .flat_map(|b| &b.fits)
                    .any(|x| x.measured.iter().any(|&v| v))
                {
                    return Err(AcquisitionStop::Unsupported);
                }
                let peaks = pts.len() as u32;
                let mut frames = Vec::with_capacity(count);
                let mut points = Vec::with_capacity(count);
                let mut shifted = Vec::with_capacity(count);
                let mut evidence = Vec::with_capacity(if capture { count } else { 0 });
                let mut i = 0;
                for b in parts.iter().flatten() {
                    for (slot, fit) in b.fits.iter().enumerate() {
                        let delta = fit.delta();
                        let point = add(src[i], apply_2x2(self.basis, delta));
                        frames.push(fit.frame);
                        points.push(point);
                        shifted.push(add(z_norm[i], delta));
                        if capture {
                            evidence.push(MetricSite {
                                measured: fit.measured,
                                pilot: basis[i],
                                prior: b.recorded[slot],
                                fitted: fit.frame,
                                before: src[i],
                                after: point,
                                phase: fit.phase.map(|v| v as f32),
                                concentration_sq: fit.strength.map(|v| v as f32),
                            });
                        }
                        i += 1;
                    }
                }
                if !budget.has_time_budget() {
                    return Err(AcquisitionStop::Interrupted);
                }
                // Sites can cross a cell boundary. Never use the old spatial
                // index, forest, flow or interpolation stencils after a shift.
                let corrected_grid = CellGrid2D::build(&shifted, 2.65);
                let mut sites = LatticeSites {
                    rough_n: self.n,
                    pitch_px: self.pitch,
                    tl_center: self.origin,
                    basis: self.basis,
                    finder_rings: self.rings.to_vec(),
                    pts: points,
                    z_norm: shifted,
                    hists: Vec::new(),
                };
                let graph = sites.complete_frames(frames, &corrected_grid, budget)?;
                Ok(MetricBranch {
                    graph,
                    evidence,
                    peaks,
                })
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::FinderObs;
    use crate::lattice_transport::{observation::ObservedScales, prepare_lattice_sites};
    use core::sync::atomic::AtomicBool;
    use qristal_codec::{encode_str, EcLevel, EncodeOptions, Version};
    use qristal_hal::{BudgetPolicy, FixedClock, SequentialPool};

    #[test]
    fn directed_edges_are_contrast_invariant_and_choose_one_side_of_a_plateau() {
        let sample = |k: f32, vert: bool| {
            let [a, b, c] = [1., 4., 4.].map(|v| (v * k * 64.) as i16);
            let flat = [0i16; 3];
            let x = [a, b, c];
            let rows = [[a; 3], [b; 3], [c; 3]];
            if vert {
                subpixel(array::from_fn(|i| (&flat[..], &rows[i][..])), 1)
            } else {
                subpixel([(&x, &flat); 3], 1)
            }
        };
        // A tie on the right belongs to the next pixel.
        for vert in [false, true] {
            assert!(sample(1., vert).is_none());
        }
        let x = [256i16, 256, 64];
        let flat = [0i16; 3];
        let a = subpixel([(&x, &flat); 3], 1).unwrap();
        let b = subpixel([(&x.map(|v| -v), &flat); 3], 1).unwrap();
        assert_eq!(a.0, [-0.5, 0.]);
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1.map(|v| -v));
    }

    #[test]
    fn folded_spectrum_preserves_signed_phase_and_separates_missing_evidence() {
        let bank = Harmonics::new();
        let mut peaks = Vec::new();
        for i in -3..=3 {
            peaks.push(Peak {
                z: [i as f64 + 0.125, 0.],
                n: [1., 0.],
                w: 1.,
            });
            peaks.push(Peak {
                z: [0., i as f64 - 0.25],
                n: [0., -1.],
                w: 1.,
            });
        }
        let prior = [1., 0., 0., 1.];
        let m = estimate(prior, &peaks, &bank);
        assert_eq!(m.measured, [true; 2]);
        assert_eq!(prior, m.frame);
        for (a, b) in m.delta().into_iter().zip([0.0625, -0.125]) {
            assert!((a - b).abs() < 1e-6);
        }
        peaks.retain(|e| e.n[1] == 0.);
        let half = estimate(prior, &peaks, &bank);
        assert_eq!(half.measured, [true, false]);
        assert_eq!(half.delta()[1], 0.);
        let missing = estimate(prior, &[], &bank);
        assert_eq!(missing.measured, [false; 2]);
        assert_eq!(missing.frame, prior);
        assert_eq!(missing.delta(), [0.; 2]);
    }

    #[test]
    fn unobserved_harmonics_are_a_real_ambiguity() {
        // Every alternate edge is absent. Both a unit cell and its
        // double are exact here, so the pitch preference can change the result.
        let mut h = [0.; WIDTH];
        for j in (0..=2 * L).step_by(32) {
            h[j] = 1.;
        }
        let bank = Harmonics::new();
        let a = bank.response(&h, 0.5);
        let b = bank.response(&h, 1.);
        assert_eq!(a.frequency, 0.5);
        assert_eq!(b.frequency, 1.);
        assert_eq!(a.concentration_sq, b.concentration_sq);
    }

    #[cfg(feature = "learned-lattice")]
    struct TileHoles {
        stage: &'static str,
        skipped: std::sync::atomic::AtomicUsize,
        replayed: std::sync::atomic::AtomicUsize,
    }

    #[cfg(feature = "learned-lattice")]
    impl qristal_hal::ParallelPool for TileHoles {
        fn thread_count(&self) -> usize {
            1
        }
        fn map_indexed<T: Sync, R: Send, F: Fn(usize, &T) -> R + Sync>(
            &self,
            items: &[T],
            f: F,
        ) -> Vec<R> {
            SequentialPool.map_indexed(items, f)
        }

        fn map_tiles<T: Sync, R: Send, F: Fn(usize, &T) -> Option<R> + Sync>(
            &self,
            stage: &'static str,
            _: usize,
            items: &[T],
            _: &BudgetTracker<'_>,
            f: F,
        ) -> Vec<Option<R>> {
            use core::sync::atomic::Ordering::Relaxed;
            if stage.ends_with("-resume") {
                self.replayed.fetch_add(items.len(), Relaxed);
            }
            self.map_indexed(items, |i, item| {
                if stage == self.stage && i % 3 == 1 {
                    self.skipped.fetch_add(1, Relaxed);
                    None
                } else {
                    f(i, item)
                }
            })
        }
    }

    #[test]
    fn corrected_grid_is_reindexed_in_both_sensor_and_enlarged_views() {
        let qr = encode_str(
            "one observation",
            EncodeOptions {
                version: Version::new(4),
                ec_level: EcLevel::M,
                mask: Some(3),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = qr.size;
        let w = (n + 8) * 7;
        let mut image = vec![239; w * w];
        for (i, &bit) in qr.modules.iter().enumerate() {
            if bit == 0 {
                continue;
            }
            let x = (i % n + 4) * 7;
            let y = (i / n + 4) * 7;
            for row in y..y + 7 {
                image[row * w + x..row * w + x + 7].fill(12);
            }
        }
        let finders = [(0, 0, 0), (1, n - 7, 0), (2, 0, n - 7)].map(|(role, u, v)| {
            let cx = ((u + 4) * 7 + 24) as f64;
            let cy = ((v + 4) * 7 + 24) as f64;
            (
                role,
                FinderObs {
                    cx,
                    cy,
                    size: 49.,
                    score: 1.,
                    polarity: 0,
                    run_confirmed: true,
                    corners: Some(
                        [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
                            .map(|(dx, dy)| (cx + 24.5 * dx, cy + 24.5 * dy)),
                    ),
                },
            )
        });
        let clock = FixedClock(0);
        let stop = AtomicBool::new(true);
        let b = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let cancel = BudgetTracker::with_abort(&clock, BudgetPolicy::realtime_42ms(), Some(&stop));
        let pool = SequentialPool;
        for detail in [None, Some(11.)] {
            let view = prepare_lattice_sites(
                &image,
                w,
                w,
                &finders,
                &b,
                detail,
                &mut ObservedScales::default(),
            )
            .unwrap();
            let observed = view.detect(&b, &pool, true).unwrap();
            assert!(matches!(
                view.phase_graph(&observed, &cancel, &pool, true),
                Err(AcquisitionStop::Interrupted)
            ));
            assert!(observed.spectral.get().is_none());
            let direct = view.phase_graph(&observed, &b, &pool, true).unwrap();
            #[cfg(feature = "learned-lattice")]
            for stage in ["spectrum", "spectrum-refine"] {
                use core::sync::atomic::Ordering::Relaxed;
                let blocked = TileHoles {
                    stage,
                    skipped: Default::default(),
                    replayed: Default::default(),
                };
                let fresh = view.detect(&b, &pool, true).unwrap();
                assert!(matches!(
                    view.phase_graph(&fresh, &b, &blocked, true),
                    Err(AcquisitionStop::Interrupted)
                ));
                let partial = fresh.spectral.get().unwrap();
                assert_eq!(partial.pilot.get().is_some(), stage == "spectrum-refine");
                let mut checkpoint = view.checkpoint(fresh).unwrap();
                let recomputed = checkpoint.resume(&b, &blocked, true).unwrap();
                assert!(blocked.skipped.load(Relaxed) > 0);
                assert_eq!(
                    blocked.skipped.load(Relaxed),
                    blocked.replayed.load(Relaxed)
                );
                assert_eq!(direct.evidence, recomputed.evidence);
                assert_eq!(direct.graph.edges, recomputed.graph.edges);
                assert_eq!(direct.graph.local_frames, recomputed.graph.local_frames);
                assert_eq!(direct.graph.tree_addresses, recomputed.graph.tree_addresses);
                assert_eq!(direct.graph.pts, recomputed.graph.pts);
            }
            let field = observed.spectral.get().unwrap();
            let other = prepare_lattice_sites(
                &image,
                w,
                w,
                &finders,
                &b,
                detail,
                &mut ObservedScales::default(),
            )
            .unwrap();
            assert!(matches!(
                other.phase_graph(&observed, &b, &pool, true),
                Err(AcquisitionStop::Unsupported)
            ));
            assert!(matches!(
                other.complete(&observed, &b, &pool),
                Err(AcquisitionStop::Unsupported)
            ));
            assert!(core::ptr::eq(field, observed.spectral.get().unwrap()));
            let light = view.phase_graph(&observed, &b, &pool, false).unwrap();
            assert_eq!(observed.len(), direct.graph.pts.len());
            assert_eq!(direct.graph.edges, light.graph.edges);
            assert_eq!(direct.graph.pts, light.graph.pts);
            assert_eq!(direct.graph.tree_addresses, light.graph.tree_addresses);
            assert!(light.evidence.is_empty());
            for (i, site) in direct.evidence.iter().enumerate() {
                assert_eq!(site.after, direct.graph.pts[i]);
                assert_eq!(site.fitted, direct.graph.local_frames[i]);
                let shift = sub(direct.graph.z_norm[i], observed.normalized[i]);
                let point = add(site.before, apply_2x2(view.basis, shift));
                for k in 0..2 {
                    assert!((point[k] - site.after[k]).abs() < 1e-8);
                }
            }
            assert!(matches!(
                view.phase_graph(&observed, &cancel, &pool, true),
                Err(AcquisitionStop::Interrupted)
            ));
            let (mut sites, sensor) = view.observe_sensor(&b, &pool).unwrap();
            let original = sites.fit_transport(&b, &pool).unwrap();
            let before = original.tree_addresses.clone();
            assert!(matches!(
                view.reciprocal(&original, &sensor, &cancel, &pool, true),
                Err(AcquisitionStop::Interrupted)
            ));
            let alt = view
                .reciprocal(&original, &sensor, &b, &pool, true)
                .unwrap();
            #[cfg(feature = "learned-lattice")]
            {
                let fitted = view.refit_phase(&observed, &b, &pool, true).unwrap();
                assert_eq!(alt.graph.edges, fitted.graph.edges);
                assert_eq!(alt.graph.pts, fitted.graph.pts);
                assert_eq!(alt.graph.local_frames, fitted.graph.local_frames);
                assert_eq!(alt.graph.tree_addresses, fitted.graph.tree_addresses);
                assert_eq!(alt.graph.component, fitted.graph.component);
                assert_eq!(alt.evidence, fitted.evidence);
                assert!(core::ptr::eq(field, observed.spectral.get().unwrap()));
                assert!(matches!(
                    view.refit_phase(&observed, &cancel, &pool, true),
                    Err(AcquisitionStop::Interrupted)
                ));
            }
            #[cfg(feature = "learned-lattice")]
            {
                let mut cached = view.checkpoint(observed).expect("current support");
                assert!(cached.defer());
                assert!(matches!(
                    cached.resume(&cancel, &pool, true),
                    Err(AcquisitionStop::Interrupted)
                ));
                let resumed = cached.resume(&b, &pool, true).unwrap();
                assert!(!cached.can_resume());
                assert_eq!(direct.graph.edges, resumed.graph.edges);
                assert_eq!(direct.graph.local_frames, resumed.graph.local_frames);
                assert_eq!(direct.graph.pts, resumed.graph.pts);
                assert_eq!(direct.graph.tree_addresses, resumed.graph.tree_addresses);
                assert_eq!(direct.graph.component, resumed.graph.component);
                assert_eq!(direct.evidence, resumed.evidence);
                assert_eq!(direct.peaks, resumed.peaks);
            }
            assert!(alt.peaks > 32);
            assert_eq!(original.tree_addresses, before);
            let graph = alt.graph;
            assert_eq!(alt.evidence.len(), graph.pts.len());
            let mut moved = 0;
            for (i, e) in alt.evidence.iter().enumerate() {
                assert_eq!(e.before, original.pts[i]);
                assert_eq!(e.pilot, original.local_frames[i]);
                assert_eq!(e.fitted, graph.local_frames[i]);
                assert_eq!(e.after, graph.pts[i]);
                if e.after != e.before {
                    moved += 1;
                }
                let expected = add(
                    graph.tl_center,
                    apply_2x2(graph.basis, sub(graph.z_norm[i], [3.5; 2])),
                );
                let err = sub(expected, e.after);
                assert!(dot(err, err) < 1e-15);
            }
            assert!(moved > 0);
            let proof = view
                .reciprocal(&original, &sensor, &b, &pool, false)
                .unwrap();
            assert!(proof.evidence.is_empty());
            assert_eq!(proof.graph.edges, graph.edges);
            assert_eq!(proof.graph.tree_addresses, graph.tree_addresses);
            assert_eq!(proof.graph.pts, graph.pts);
            for &(i, j, u, v, _) in &graph.edges {
                let diff = sub(graph.z_norm[j], graph.z_norm[i]);
                assert!(dot(diff, diff) <= 2.65 * 2.65);
                let local =
                    array::from_fn(|k| 0.5 * (graph.local_frames[i][k] + graph.local_frames[j][k]));
                assert_eq!(
                    apply_2x2(invert_2x2(local).unwrap(), diff).map(|a| a.round() as i32),
                    [u, v]
                );
            }
        }
    }
}
