//! Spatial support for the existing periodic sampler. The codeword predicate
//! stays in the codec. Here we choose which optical measurements can enter
//! that predicate and which can veto a repeated-symbol hypothesis.
//!
//! In a single appearance with contrast s, local coherence is the mean
//! |s| / max |s| over the clipped 3×3 neighborhood. Its square lowers
//! precision near mixed pixels. In disjoint appearances, square apertures
//! of width 2/3 pitch do not share pixels. Summation models conditionally
//! independent measurements. Correlated noise and coincidentally similar
//! payloads can violate this model. No uniqueness assertion follows.
use super::{FinderObs, Pose, ProjectedRead, AREA};
use alloc::{vec, vec::Vec};
use qristal_codec::{
    block_evidence::support::{Contrast, WordProjection},
    decode_soft_grid_with_budget, probe_format_plausibility,
    tables::zigzag_data_coords,
    DecodedQrPayload, ModuleOpticalContext, SoftGrid,
};
use qristal_hal::BudgetTracker;
use qristal_trace::{CellEvidence, RegisteredCellGrid, SamplingSource};

const INTERIOR: f64 = 1. / 3.;
const MAX_SITES: usize = 6;
const FULL_SCALE: f32 = 127.5 / 22.;

pub(crate) struct Read {
    pub read: ProjectedRead,
    pub finders: Vec<FinderObs>,
    pub channel: &'static str,
    pub cells: Option<CellEvidence>,
}
pub(super) struct Source {
    pub pose: Pose,
    pub signal: SoftGrid,
    pub xy: Vec<[f64; 2]>,
    pub sampling_us: u64,
}

impl Source {
    pub(super) fn evidence(&self) -> RegisteredCellGrid {
        RegisteredCellGrid {
            origin: self.pose.origin,
            u: self.pose.u,
            v: self.pose.v,
            finder_errors: (self.pose.errors != [49; 3]).then_some(self.pose.errors),
            input: self.signal.llr.clone(),
            correlation: None,
            stream_support: None,
            parity_support: Vec::new(),
        }
    }
    pub(super) fn success(
        self,
        d: DecodedQrPayload,
        channel: &'static str,
        cells: Option<CellEvidence>,
    ) -> Option<Read> {
        let hom = self.pose.homography()?;
        Some(Read {
            read: ProjectedRead {
                aperture: None,
                hit: (d, hom, self.signal, self.xy),
                sampling: SamplingSource::Weighted,
            },
            finders: self.pose.finders(),
            channel,
            cells,
        })
    }
}
fn disjoint(a: Pose, b: Pose, p: f64) -> bool {
    let dx = (a.origin[0] - b.origin[0]).abs();
    let dy = (a.origin[1] - b.origin[1]).abs();
    // The pitch axes are signed coordinate axes. Allow only roundoff
    // around an integral span, well outside the last pair of apertures.
    dx.max(dy) >= p * (a.n as f64 - 0.05)
}
fn within(a: Pose, w: usize, h: usize) -> bool {
    let end = a.center(a.n - 1, a.n - 1);
    [w, h]
        .into_iter()
        .enumerate()
        .all(|(i, s)| a.origin[i].min(end[i]) >= -0.5 && a.origin[i].max(end[i]) <= s as f64 - 0.5)
}

/// Only a pair of separately located, nonoverlapping, co-oriented poses
/// can propose a repeat. Translations of that pair and its quarter turns
/// are hypotheses. Never advertise a translated finder as a detection.
fn candidates(poses: &[Pose], w: usize, h: usize) -> Vec<Pose> {
    let Some(&a) = poses.first() else {
        return Vec::new();
    };
    let p = a.pitch();
    if p < 3. || p * a.n as f64 * 1.95 > w.max(h) as f64 {
        return Vec::new();
    }
    let mut out = vec![a];
    for &b in poses.iter().skip(1).take(24) {
        if a.n == b.n && a.u == b.u && a.v == b.v && out.iter().all(|&e| disjoint(e, b, p)) {
            out.push(b);
            if out.len() >= MAX_SITES {
                return out;
            }
        }
    }
    if out.len() < 2 {
        return Vec::new();
    }
    let m = out.len();
    for j in 1..m {
        let dx = out[j].origin[0] - a.origin[0];
        let dy = out[j].origin[1] - a.origin[1];
        for (u, v) in [(dx, dy), (-dy, dx), (dy, -dx), (-dx, -dy)] {
            for t in 0..m {
                let origin = [out[t].origin[0] + u, out[t].origin[1] + v];
                let c = Pose {
                    origin,
                    errors: [49; 3],
                    ..a
                };
                if within(c, w, h) && out.iter().all(|&e| disjoint(e, c, p)) {
                    out.push(c);
                    if out.len() >= MAX_SITES {
                        return out;
                    }
                }
            }
        }
    }
    out
}

fn correlation(indices: &[usize], a: &[f32], b: &[f32]) -> f32 {
    let (mut aa, mut ab, mut bb) = (0., 0., 0.);
    for &i in indices {
        aa += a[i] * a[i];
        ab += a[i] * b[i];
        bb += b[i] * b[i]
    }
    if aa * bb <= 1e-8 {
        return 0.;
    }
    ab / (aa * bb).sqrt()
}
fn coherence(grid: &SoftGrid, i: usize) -> f32 {
    let n = grid.size;
    let (r, c) = (i / n, i % n);
    let mut total = 0.;
    let mut count = 0;
    for y in r.saturating_sub(1)..=(r + 1).min(n - 1) {
        for x in c.saturating_sub(1)..=(c + 1).min(n - 1) {
            total += grid.llr[y * n + x].abs();
            count += 1;
        }
    }
    (total / (FULL_SCALE * count as f32)).clamp(0., 1.)
}
fn cosine(contrast: &Contrast) -> f32 {
    let norm = contrast.energy * contrast.bits as f32;
    if norm <= 0. {
        0.
    } else {
        contrast.dot / norm.sqrt()
    }
}

struct Site {
    source: Source,
    correlation: f32,
}
fn incompatible(idx: &[usize], sites: &[Site]) -> bool {
    idx.iter().any(|&i| {
        let mut signs = 0;
        for site in sites {
            let grid = &site.source.signal;
            if grid.llr[i].abs() >= FULL_SCALE * 0.98 && coherence(grid, i) >= 0.88 {
                signs |= if grid.llr[i] < 0. { 1 } else { 2 };
            }
        }
        signs == 3
    })
}

pub(super) struct Sampler<'a, 'c> {
    pub gray: &'a [u8],
    pub w: usize,
    pub h: usize,
    pub budget: &'a BudgetTracker<'c>,
    pub collect: bool,
    pub record: bool,
}

impl Sampler<'_, '_> {
    pub(super) fn sample(&self, pose: Pose, radius: f64, primary: bool) -> Option<Source> {
        let start = self.budget.elapsed_us();
        let (signal, xy) = pose.integrate_at(
            self.gray,
            self.w,
            self.h,
            self.budget,
            self.collect && primary,
            radius,
        )?;
        Some(Source {
            pose,
            signal,
            xy,
            sampling_us: self.budget.elapsed_us().saturating_sub(start),
        })
    }
    fn check(&self, soft: &SoftGrid) -> Option<DecodedQrPayload> {
        if !self.budget.can_afford_us(2600) || !probe_format_plausibility(soft) {
            return None;
        }
        let ctx = ModuleOpticalContext::with_ledger(soft, Some(self.budget.verification_ledger()));
        decode_soft_grid_with_budget(&ctx, true, Some(self.budget))
    }
    pub(super) fn ordinary(&self, src: &Source, verify_us: u64) -> Option<CellEvidence> {
        self.record.then(|| CellEvidence {
            width: self.w,
            height: self.h,
            r_px: src.pose.pitch() * AREA,
            sources: vec![src.evidence()],
            coherence: Vec::new(),
            durations_us: [src.sampling_us, 0, verify_us, 0],
        })
    }
    /// Restore the sign-preserving local precision only on a measured
    /// failure. No second image read. This is a sibling of the raw view.
    pub(super) fn temper(&self, mut src: Source) -> Option<Read> {
        if !self.budget.can_afford_us(3400) {
            return None;
        }
        let start = self.budget.elapsed_us();
        let raw = &src.signal;
        let (m, t) = raw.structure_match_ratio(0.2);
        if t == 0 || 5 * m < 4 * t || !probe_format_plausibility(raw) {
            return None;
        }
        let mut coherence_map = Vec::with_capacity(raw.llr.len());
        let mut amb = 0;
        for k in 0..raw.llr.len() {
            if k % 1024 == 0 && !self.budget.can_afford_us(2700) {
                return None;
            }
            let weight = coherence(raw, k);
            coherence_map.push(weight);
            amb += usize::from(weight < 0.7);
        }
        if amb * 12 < raw.llr.len() {
            return None;
        }
        let mut cells = self.ordinary(&src, 0);
        for (x, &w) in src.signal.llr.iter_mut().zip(&coherence_map) {
            *x = *x * w * w;
        }
        let now = self.budget.elapsed_us();
        let d = self.check(&src.signal)?;
        if let Some(ref mut e) = cells {
            e.coherence = coherence_map;
            e.durations_us[1] = now.saturating_sub(start);
            e.durations_us[2] = self.budget.elapsed_us().saturating_sub(now);
        }
        src.success(d, "periodic-coherence", cells)
    }

    pub(super) fn pool(&self, poses: &[Pose]) -> Option<Read> {
        let start = self.budget.elapsed_us();
        let accepted = candidates(poses, self.w, self.h);
        if accepted.len() < 2 || !self.budget.can_afford_us(3000) {
            return None;
        }
        let pose = poses[0];
        let n = pose.n;
        let idx = zigzag_data_coords(pose.homography()?.version)
            .into_iter()
            .map(|(y, x)| y as usize * n + x as usize)
            .collect::<Vec<_>>();
        let mut sites: Vec<Site> = Vec::new();
        let mut result = SoftGrid {
            llr: vec![0.; n * n],
            size: n,
        };
        let mut samples = 0;
        for (i, q) in accepted.into_iter().enumerate() {
            if !self.budget.can_afford_us(2800) {
                return None;
            }
            let Some(source) = self.sample(q, INTERIOR, i == 0) else {
                if i == 0 {
                    return None;
                } else {
                    continue;
                }
            };
            samples += source.sampling_us;
            let signal = &source.signal;
            let (m, t) = signal.structure_match_ratio(0.2);
            if t == 0 || 5 * m < 3 * t {
                if i == 0 {
                    return None;
                } else {
                    continue;
                }
            }
            let evidence = if i == 0 {
                1.
            } else {
                let c = correlation(&idx, &signal.llr, &sites[0].source.signal.llr);
                if c < 0.33
                    || sites[1..]
                        .iter()
                        .any(|s| correlation(&idx, &signal.llr, &s.source.signal.llr) < 0.15)
                {
                    continue;
                }
                c
            };
            for (x, y) in result.llr.iter_mut().zip(&signal.llr) {
                *x += y
            }
            sites.push(Site {
                source,
                correlation: evidence,
            });
        }
        if sites.len() < 2 || !sites[1..].iter().any(|s| s.source.pose.errors != [49; 3]) {
            return None;
        }
        let (m, t) = result.structure_match_ratio(0.2);
        if 20 * m < 17 * t || incompatible(&idx, &sites) {
            return None;
        }
        let now = self.budget.elapsed_us();
        let d = self.check(&result)?;
        let checked = self.budget.elapsed_us();
        if !self.budget.can_afford_us(100 + n as u64 * n as u64 / 6) {
            return None;
        }
        let sources = self.bind_word(&sites, &d)?;
        let cells = self.record.then(|| CellEvidence {
            width: self.w,
            height: self.h,
            r_px: pose.pitch() * INTERIOR,
            sources,
            coherence: Vec::new(),
            durations_us: [
                samples,
                now.saturating_sub(start).saturating_sub(samples),
                checked.saturating_sub(now),
                self.budget.elapsed_us().saturating_sub(checked),
            ],
        });
        let mut primary = sites.into_iter().next()?.source;
        primary.signal = result;
        primary.success(d, "periodic-repeat", cells)
    }

    /// Padded or repeated data can correlate without any relationship
    /// between the payloads. Compare every source against the verified
    /// parity in every block. The support cutoffs are empirical vetoes.
    /// These parity bits participated in decoding, so they are not a
    /// held-out confidence interval or a proof of identity.
    fn bind_word(&self, sites: &[Site], d: &DecodedQrPayload) -> Option<Vec<RegisteredCellGrid>> {
        let word = WordProjection::new(d, || self.budget.can_afford_us(70))?;
        let mut sources = Vec::new();
        for s in sites {
            if !self.budget.can_afford_us(60) {
                return None;
            }
            let check = word.compare(&s.source.signal)?;
            let stream = cosine(&check.stream);
            if stream < 0.40
                || check.parity.iter().any(|e| {
                    let c = cosine(e);
                    c < 0.30 || c * c * (e.bits as f32) < 12.
                })
            {
                return None;
            }
            if self.record {
                let mut a = s.source.evidence();
                a.correlation = Some(s.correlation);
                a.stream_support = Some(stream);
                a.parity_support = check.parity.iter().map(cosine).collect();
                sources.push(a);
            }
        }
        Some(sources)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_codec::{encode_bytes, EncodeOptions, Version};
    use qristal_hal::{BudgetPolicy, FixedClock};

    #[test]
    fn complementary_areas_use_real_pixels_once_and_veto_a_different_word() {
        let opts = EncodeOptions {
            version: Version::new(4),
            mask: Some(3),
            ..EncodeOptions::default()
        };
        let a = encode_bytes(b"m1", opts).unwrap();
        let b = encode_bytes(b"m0", opts).unwrap();
        let n = a.size;
        let p = 7;
        let span = p * (n + 5);
        let (w, h) = (span * 2 + 9, span);
        let clock = FixedClock(0);
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let pose = |j| Pose {
            origin: [(j * span + 17) as f64, 17.],
            n,
            u: [p as f64, 0.],
            v: [0., p as f64],
            errors: [0; 3],
        };
        let first = pose(0usize);
        let second = pose(1usize);
        assert!(candidates(&[first, first], w, h).is_empty());
        assert_eq!(candidates(&[first, first, second, second], w, h).len(), 2);
        for (different, no_overlap) in [(false, true), (false, false), (true, false)] {
            let mut gray = vec![255; w * h];
            for (j, qr) in [&a, if different { &b } else { &a }]
                .into_iter()
                .enumerate()
            {
                for (i, &dark) in qr.modules.iter().enumerate() {
                    let (r, c) = (i / n, i % n);
                    let hidden = !different
                        && !qristal_codec::tables::is_function_module(a.version, r, c)
                        && if no_overlap {
                            (c >= n / 2) == (j == 1)
                        } else {
                            (c + 3 * r) % 4 == 2 * j
                        };
                    let value = if hidden {
                        128
                    } else if dark == 1 {
                        0
                    } else {
                        255
                    };
                    let (x, y) = (j * span + 14 + c * p, 14 + r * p);
                    for k in y..y + p {
                        gray[k * w + x..k * w + x + p].fill(value);
                    }
                }
            }
            let s = Sampler {
                gray: &gray,
                w,
                h,
                budget: &budget,
                collect: true,
                record: true,
            };
            let result = s.pool(&[first, second]);
            // A fully complementary pair also covers the whole symbol, but the
            // available observations cannot establish common content.
            if different || no_overlap {
                assert!(result.is_none());
                continue;
            }
            let hit = result.expect("joint measurement");
            assert_eq!(hit.read.hit.0.raw_bytes, b"m1");
            let receipt = hit.cells.unwrap();
            assert_eq!(receipt.sources.len(), 2);
            for (j, source) in receipt.sources.iter().enumerate() {
                assert_eq!(pose(j).origin, source.origin);
                assert!(source.parity_support.iter().all(|&x| x > 0.4));
                for i in 0..n * n {
                    let [x, y] = pose(j).center(i % n, i / n);
                    assert_eq!(
                        source.input[i],
                        (f32::from(gray[y as usize * w + x as usize]) - 127.5) / 22.
                    );
                }
            }
            for i in 0..n * n {
                let total = receipt.sources.iter().map(|s| s.input[i]).sum::<f32>();
                assert_eq!(total.to_bits(), hit.read.hit.2.llr[i].to_bits());
            }
            let silent = Sampler {
                record: false,
                collect: false,
                ..s
            }
            .pool(&[first, second])
            .unwrap();
            assert!(silent.cells.is_none());
            assert_eq!(silent.read.hit.2.llr, hit.read.hit.2.llr);
        }
    }

    #[test]
    fn translated_sites_are_predictions_and_have_no_imagined_finders() {
        let a = Pose {
            n: 25,
            u: [0., 6.],
            v: [-6., 0.],
            origin: [165., 11.],
            errors: [0; 3],
        };
        let b = Pose {
            origin: [345., 11.],
            ..a
        };
        let out = candidates(&[a, b], 360, 360);
        assert_eq!(out.len(), 4);
        assert!(out[2..].iter().all(|p| p.finders().is_empty()));
        for (i, &q) in out.iter().enumerate() {
            assert!(within(q, 360, 360));
            assert!(out[..i].iter().all(|&s| disjoint(q, s, 6.)));
        }
    }
}
