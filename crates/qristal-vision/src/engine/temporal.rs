//! The same scheduler can retain *unsolved* partial observations. Keep
//! optical samples in the vision layer, algebraic rows in the codec. A
//! decoded payload never becomes another frame's sensor evidence.
use super::*;
use qristal_codec::{
    decode_soft_grid_with_budget, rank_soft_format_candidates,
    tables::{fixed_function_bit, is_function_module},
    temporal::{Frame, Intersection, Observation, Source, TrackConstraints},
    ModuleOpticalContext,
};
use qristal_trace::{OpticalFrame, SamplingSource, TemporalEvidence};

const WINDOW: u64 = 3;
struct Geometry {
    hom: PlanarHomography,
    centers: Vec<[f64; 2]>,
    levels: [f32; 2],
}
struct FrameEvidence {
    id: u64,
    dims: (usize, usize),
    geometries: Vec<Geometry>,
}
impl Geometry {
    fn compatible(&self, other: &Geometry) -> bool {
        if self.hom.version != other.hom.version
            || self
                .levels
                .iter()
                .zip(other.levels)
                .any(|(&a, b)| (a - b).abs() > 26.)
        {
            return false;
        }
        let quad = &self.hom.source_quad;
        let pitch =
            (quad[1].0 - quad[0].0).hypot(quad[1].1 - quad[0].1) / self.hom.geom.qr_size as f64;
        pitch >= 2.
            && quad
                .iter()
                .zip(other.hom.source_quad)
                .all(|(&(x, y), (u, v))| (x - u).hypot(y - v) <= pitch * 0.65)
    }
}
pub(super) struct Tracker {
    ordinal: u64,
    epoch: u64,
    active: bool,
    attempted: bool,
    offers: u8,
    timeline: Vec<FrameEvidence>,
    constraints: TrackConstraints,
    #[cfg(not(target_arch = "wasm32"))]
    last: Option<std::time::Instant>,
}
impl Default for Tracker {
    fn default() -> Self {
        Self {
            ordinal: 0,
            epoch: 0,
            active: false,
            attempted: false,
            offers: 0,
            timeline: Vec::new(),
            constraints: TrackConstraints::new(WINDOW, 16),
            #[cfg(not(target_arch = "wasm32"))]
            last: None,
        }
    }
}

impl Tracker {
    fn invalidate(&mut self) {
        self.constraints.reset();
        self.timeline.clear();
        self.epoch = self.epoch.wrapping_add(1);
    }
    pub(super) fn begin(&mut self, enabled: bool) {
        self.ordinal = self.ordinal.wrapping_add(1);
        self.active = enabled;
        self.attempted = false;
        self.offers = 0;
        // A missing observation ends a live track. A later reappearance
        // has to establish a new identity, even if its finder geometry fits.
        if !enabled
            || self
                .timeline
                .last()
                .is_some_and(|p| p.id.checked_add(1) != Some(self.ordinal))
        {
            self.invalidate();
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let now = std::time::Instant::now();
            if self
                .last
                .replace(now)
                .is_some_and(|last| now.duration_since(last).as_millis() > 500)
            {
                self.invalidate();
            }
        }
    }
    pub(super) fn finish(&mut self) {
        self.invalidate();
        self.active = false;
    }
    // A previous footprint only proposes a new *measurement*. Require a
    // fresh grid, fresh BCH, fixed patterns, joint parity and common data.
    pub(super) fn resample(
        &mut self,
        gray: &[u8],
        scale: SensorScale,
        budget: &BudgetTracker<'_>,
        detail: bool,
    ) -> Option<HitDetails> {
        let last = self.timeline.last()?;
        if last.dims != (scale.sensor_w, scale.sensor_h) {
            self.invalidate();
            return None;
        }
        let plans = last.geometries.iter().map(|g| g.hom).collect::<Vec<_>>();
        self.offer(gray, scale, &plans, budget, detail)
    }
    pub(super) fn has_pending(&self) -> bool {
        self.active && !self.timeline.is_empty()
    }
    pub(super) fn offer(
        &mut self,
        gray: &[u8],
        scale: SensorScale,
        plans: &[PlanarHomography],
        budget: &BudgetTracker<'_>,
        detail: bool,
    ) -> Option<HitDetails> {
        if self.attempted
            || !self.active
            || self.offers >= 3
            || plans.is_empty()
            || !budget.can_afford_us(1900)
        {
            return None;
        }
        self.offers += 1;
        self.observe(gray, scale, plans, budget, detail)
    }
    pub(super) fn after_rung(
        &mut self,
        outcome: RungStepOutcome,
        gray: &[u8],
        scale: SensorScale,
        budget: &BudgetTracker<'_>,
        detail: bool,
    ) -> RungStepOutcome {
        if matches!(outcome, RungStepOutcome::Decoded(_)) {
            self.finish();
            return outcome;
        }
        if !self.active || self.attempted || !budget.can_afford_us(1900) {
            return outcome;
        }
        let task = match &outcome {
            RungStepOutcome::Promote(t)
            | RungStepOutcome::SpawnAndPromote { next: Some(t), .. } => t,
            _ => return outcome,
        };
        if task.rung != HypothesisRung::Rung1ProjectiveAndAlign
            || task.plane != SamplePlane::RawL0
            || task.best_corner_ratio < 0.68
            || task.best_struct_ratio < 0.66
        {
            return outcome;
        }
        let (Some(hom), HypothesisKind::ThreeFinder(pose)) = (task.best_hom, &task.kind) else {
            return outcome;
        };
        if hom.geom.qr_size > 57 {
            return outcome;
        }
        let mut plans = vec![hom];
        if task.collinear_seed.is_some() {
            if let Some(other) = build_planar_homography(pose, hom.version, None, None) {
                if hom.rect_to_img != other.rect_to_img {
                    plans.push(other);
                }
            }
        }
        // The affine limit through the three measured centers is an
        // independent origin hypothesis. No extrapolated corner is a datum.
        let n = hom.geom.qr_size as f64;
        let point = |u: f64, v: f64| {
            let (a, b) = ((u - 3.5) / (n - 7.), (v - 3.5) / (n - 7.));
            (
                (1. - a - b) * pose.tl.cx + a * pose.tr.cx + b * pose.bl.cx,
                (1. - a - b) * pose.tl.cy + a * pose.tr.cy + b * pose.bl.cy,
            )
        };
        let quad = [point(0., 0.), point(n, 0.), point(n, n), point(0., n)];
        if let Some(center) = build_planar_homography(pose, hom.version, Some(quad), None) {
            plans.push(center);
        }
        self.offer(gray, scale, &plans, budget, detail)
            .map_or(outcome, RungStepOutcome::Decoded)
    }
    fn observe(
        &mut self,
        gray: &[u8],
        scale: SensorScale,
        plans: &[PlanarHomography],
        budget: &BudgetTracker<'_>,
        detail: bool,
    ) -> Option<HitDetails> {
        let t = budget.elapsed_us();
        let dims = (scale.sensor_w, scale.sensor_h);
        let mut geometries = Vec::new();
        let mut alternatives = Vec::new();
        for &hom in plans {
            if !budget.can_afford_us(1000) {
                return None;
            }
            if let Some((g, obs)) = observe_grid(gray, scale, hom, geometries.len() as u16) {
                // Quotient *equations* only. Small jitter of a footprint
                // changes interpolated confidence without yielding even one
                // additional GF(2) row. Retain the original LLR and footprint
                // of the first measured representative, never their sum.
                if alternatives
                    .iter()
                    .zip(&geometries)
                    .any(|(x, g0): (&Observation, &Geometry)| {
                        g.compatible(g0)
                            && x.format.mask == obs.format.mask
                            && x.format.ec_level == obs.format.ec_level
                            && x.grid.llr.iter().zip(&obs.grid.llr).enumerate().all(
                                |(i, (&a, &b))| {
                                    ((a == 0.) == (b == 0.) && (a < 0.) == (b < 0.))
                                        || is_function_module(
                                            hom.version,
                                            i / x.grid.size,
                                            i % x.grid.size,
                                        )
                                },
                            )
                    })
                {
                    continue;
                }
                geometries.push(g);
                alternatives.push(obs);
            }
        }
        if alternatives.is_empty() {
            return None;
        }
        self.attempted = true;
        // Different pose branches are alternatives, not constraints on one
        // another. Reject a global mismatch here and test every selected
        // transition below, after algebraic conflict filtering.
        if self.timeline.last().is_some_and(|old| {
            old.dims != dims
                || !old
                    .geometries
                    .iter()
                    .any(|a| geometries.iter().any(|b| a.compatible(b)))
        }) {
            self.invalidate();
        }
        let rest = || budget.can_afford_us(480) && budget.elapsed_us().saturating_sub(t) < 1700;
        let id = self.ordinal;
        let frame = Frame {
            track: self.epoch,
            id,
            alternatives,
        };
        let decision = self.constraints.append(frame, rest);
        match decision {
            Intersection::Conflict => {
                self.invalidate();
                return None;
            }
            Intersection::Consistent => {}
            Intersection::Incomplete | Intersection::Duplicate => return None,
        }
        self.timeline.retain(|f| id - f.id < WINDOW);
        self.timeline.push(FrameEvidence {
            id,
            dims,
            geometries,
        });
        if self.timeline.len() < 2 || !rest() {
            return None;
        }
        let paths = self.constraints.paths();
        // All retained ways of interpreting the observations must force
        // the same word (checked below). At least one of them must also
        // have a continuous, well-supported physical witness. A distant
        // sibling alone cannot establish a track.
        let mut witness = None;
        'candidate: for path in paths {
            if path.nullity != 0 {
                return None;
            }
            if path.gain == 0 || path.overlap < 64 {
                continue;
            }
            let n = path.grid().size;
            let (last, previous) = path.choices.split_last()?;
            let a = previous.last()?;
            let mut prior = None;
            for (s, f) in path.choices.iter().zip(&self.timeline) {
                if s.frame != f.id {
                    return None;
                }
                let now = f.geometries.get(s.geometry as usize)?;
                if prior.is_some_and(|old: &Geometry| !old.compatible(now)) {
                    continue 'candidate;
                }
                prior = Some(now);
            }
            let lookup = |s: &Source| {
                self.constraints
                    .frames()
                    .find(|f| f.id == s.frame)?
                    .alternatives
                    .iter()
                    .find(|h| h.geometry == s.geometry)
                    .map(|x| &x.grid)
            };
            let (g, h) = (lookup(last)?, lookup(a)?);
            let mut counts = [0usize; 4];
            for i in path.data_modules() {
                if g.llr[i] != 0. && h.llr[i] != 0. {
                    counts[usize::from(i / n >= n / 2) * 2 + usize::from(i % n >= n / 2)] += 1;
                }
            }
            if counts.iter().filter(|&&v| v >= 8).count() < 3 || counts.iter().sum::<usize>() < 64 {
                continue;
            }
            witness = Some(path);
            break;
        }
        let path = witness?;
        let ctx =
            ModuleOpticalContext::with_ledger(path.grid(), Some(budget.verification_ledger()));
        let dec = decode_soft_grid_with_budget(&ctx, true, Some(budget))?;
        if !self.constraints.unique_in_paths(&dec) || !budget.has_time_budget() {
            return None;
        }
        let geo = self
            .timeline
            .last()?
            .geometries
            .get(path.choices.last()?.geometry as usize)?;
        budget.record_evaluation();
        let mut hit = build_planar_hit_details(
            dec,
            &geo.hom,
            path.grid().clone(),
            scale,
            "temporal-intersection",
            Vec::new(),
        );
        hit.manifold.sampling = SamplingSource::Temporal;
        if detail {
            let frames = path
                .choices
                .iter()
                .zip(&self.timeline)
                .map(|(s, frame)| {
                    let g = &frame.geometries[usize::from(s.geometry)];
                    OpticalFrame {
                        id: s.frame,
                        geometry: s.geometry,
                        centers: sensor_centers(&g.centers, scale),
                    }
                })
                .collect();
            let source = path
                .sources()
                .iter()
                .map(|o| {
                    o.and_then(|s| path.choices.iter().position(|&x| x == s))
                        .map_or(u8::MAX, |u| u as u8)
                })
                .collect();
            // The final signs have different sources. Do not draw them as
            // if they all came from a single camera frame.
            hit.manifold.temporal = Some(Box::new(TemporalEvidence {
                frames,
                source,
                conditional_gain: path.gain,
                remaining: path.nullity,
                overlap: path.overlap,
                paths: paths.len(),
                elapsed_us: budget.elapsed_us().saturating_sub(t),
            }));
        }
        self.finish();
        Some(hit)
    }
}

fn observe_grid(
    gray: &[u8],
    scale: SensorScale,
    hom: PlanarHomography,
    geometry: u16,
) -> Option<(Geometry, Observation)> {
    let n = hom.geom.qr_size;
    if n != hom.version.matrix_size() || n > 57 || gray.len() != scale.l0_w * scale.l0_h {
        return None;
    }
    let center = |i: usize| hom.geom.content_offset + (i as f64 + 0.5) * hom.geom.module_pitch;
    let mut centers = Vec::with_capacity(n * n);
    let mut raw = Vec::with_capacity(n * n);
    let mut inks = [Vec::new(), Vec::new()];
    for r in 0..n {
        for c in 0..n {
            let (x, y) = map_homography(&hom.rect_to_img, center(c), center(r))?;
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            let v = crate::chart_atlas::sample_luma(gray, scale.l0_w, scale.l0_h, [x, y]);
            centers.push([x, y]);
            raw.push(v);
            if let Some(k) = fixed_function_bit(hom.version, r, c) {
                if v >= 0. {
                    inks[k as usize].push(v);
                }
            }
        }
    }
    let mut levels = [0.; 2];
    for (k, ink) in inks.iter_mut().enumerate() {
        let mid = ink.len() / 2;
        if mid < 12 {
            return None;
        }
        levels[k] = *ink.select_nth_unstable_by(mid, f32::total_cmp).1;
    }
    let contrast = levels[0] - levels[1];
    if contrast < 60. {
        return None;
    }
    let mut grid = SoftGrid::new(
        n,
        raw.iter()
            .map(|&v| {
                let l = 8. * (v - (levels[0] + levels[1]) * 0.5) / contrast;
                if v < 0. || l.abs() < 2.4 {
                    0.
                } else {
                    l.clamp(-8., 8.)
                }
            })
            .collect(),
    )?;
    let mut good = 0;
    let mut tested = 0;
    let mut absent = 0;
    let mut total = 0;
    for (i, l) in grid.llr.iter_mut().enumerate() {
        let (r, c) = (i / n, i % n);
        if let Some(bit) = fixed_function_bit(hom.version, r, c) {
            if *l != 0. {
                good += usize::from((*l < 0.) == (bit != 0));
                tested += 1;
            }
        } else if !is_function_module(hom.version, r, c) {
            total += 1;
            absent += usize::from(*l == 0.);
        }
    }
    // The normal verifier has already run. Avoid opening a temporal search
    // when the current read is complete or there is no identity evidence.
    if tested < 80 || good * 100 < tested * 93 || absent * 8 < total || absent * 4 > total * 3 {
        return None;
    }
    let candidates = rank_soft_format_candidates(&grid);
    let &[format] = candidates.as_slice() else {
        return None;
    };
    if format.hamming_errors > 1 {
        return None;
    }
    Some((
        Geometry {
            hom,
            centers,
            levels,
        },
        Observation {
            geometry,
            grid,
            format,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_codec::{encode_bytes, EcLevel, EncodeOptions};
    use qristal_hal::FixedClock;
    use qristal_trace::WinningTraceSink;
    const SCALE: usize = 7;
    const N: usize = 33;
    const W: usize = (N + 8) * SCALE;
    fn scene(bytes: &[u8], arm: usize) -> Vec<u8> {
        let qr = encode_bytes(
            bytes,
            EncodeOptions {
                ec_level: EcLevel::L,
                version: Some(Version(4)),
                mask: Some(2),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let mut a = vec![240; W * W];
        for y in 0..N {
            for x in 0..N {
                let i = y * N + x;
                let category = (x + 3 * y) % 5;
                let erased =
                    !is_function_module(Version(4), y, x) && category < 4 && category / 2 == arm;
                let color = if erased {
                    128
                } else if qr.modules[i] == 1 {
                    16
                } else {
                    240
                };
                for r in (4 + y) * SCALE..(5 + y) * SCALE {
                    a[r * W + (4 + x) * SCALE..r * W + (5 + x) * SCALE].fill(color);
                }
            }
        }
        a
    }
    fn camera(a: &[u8]) -> SensorScale {
        SensorScale::from_view(ImageView::gray8(a, W, W).unwrap())
    }
    fn hom(off: f64) -> PlanarHomography {
        let q = (SCALE * 4) as f64 + off;
        let d = q + (N * SCALE) as f64;
        PlanarHomography {
            version: Version(4),
            geom: RectifiedGeom {
                content_offset: 0.,
                output_size: N * SCALE,
                module_pitch: SCALE as f64,
                qr_size: N,
            },
            source_quad: [(q, q), (d, q), (d, d), (q, d)],
            rect_to_img: [1., 0., q, 0., 1., q, 0., 0., 1.],
            img_to_rect: [1., 0., -q, 0., 1., -q, 0., 0., 1.],
        }
    }
    fn step(tracker: &mut Tracker, image: &[u8], delta: f64) -> Option<HitDetails> {
        tracker.begin(true);
        let b = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        tracker.observe(image, camera(image), &[hom(delta)], &b, true)
    }
    #[test]
    fn measured_samples_have_one_source_and_rollback_after_motion_or_recapture() {
        let a = scene(b"a17q-first", 0);
        let b = scene(b"a17q-first", 1);
        let c = scene(b"b93x-other", 1);
        let mut tracker = Tracker::default();
        assert!(step(&mut tracker, &a, 0.).is_none());
        assert_eq!(tracker.timeline.len(), 1);
        assert!(step(&mut tracker, &a, 0.).is_none());
        assert_eq!(tracker.constraints.paths()[0].gain, 0);
        let hit = step(&mut tracker, &b, 0.).unwrap();
        assert_eq!(hit.symbol.payload.raw_bytes, b"a17q-first");
        assert_eq!(hit.manifold.sampling, SamplingSource::Temporal);
        let proof = hit.manifold.temporal.unwrap();
        assert_eq!((proof.remaining, proof.frames.len()), (0, 3));
        assert!(proof.conditional_gain > 0 && proof.overlap > 64);
        assert!(proof.source.contains(&1) && proof.source.contains(&2));
        assert!(tracker.timeline.is_empty());
        assert!(step(&mut tracker, &a, 0.).is_none());
        assert!(step(&mut tracker, &c, 0.).is_none());
        assert!(tracker.timeline.is_empty());
        // Two different symbols crossed at the same pose. Do not attach
        // their old successful word to the next observation.
        assert!(step(&mut tracker, &a, 0.).is_none());
        tracker.begin(true);
        assert!(step(&mut tracker, &b, 0.).is_none());
        assert_eq!(tracker.timeline.len(), 1);
        let dark: Vec<_> = a.iter().map(|&v| v / 2).collect();
        assert!(step(&mut tracker, &dark, 0.).is_none());
        assert_eq!(tracker.timeline.len(), 1);
        let mut shifted = vec![240; W * W];
        for r in 0..W - 14 {
            shifted[(r + 14) * W + 14..(r + 15) * W].copy_from_slice(&a[r * W..(r + 1) * W - 14]);
        }
        assert!(step(&mut tracker, &shifted, 14.).is_none());
        assert_eq!(tracker.timeline.len(), 1);
        assert!(step(&mut tracker, &b, 0.).is_none());
        assert_eq!(tracker.timeline.len(), 1);
        #[cfg(not(target_arch = "wasm32"))]
        {
            tracker.last = Some(std::time::Instant::now() - std::time::Duration::from_millis(550));
            tracker.begin(true);
            assert!(tracker.timeline.is_empty());
        }
        tracker.begin(false);
        assert!(tracker.timeline.is_empty());
    }

    #[test]
    fn gray8_engine_uses_partial_frames_and_distinguishes_replacements() {
        let mut engine = VisionEngine::new();
        let a = scene(b"a17q-first", 0);
        let b = scene(b"a17q-first", 1);
        let c = scene(b"b93x-other", 1);
        struct Tick(std::sync::atomic::AtomicU64);
        impl qristal_hal::MonotonicClock for Tick {
            fn now_us(&self) -> u64 {
                self.0.fetch_add(12, std::sync::atomic::Ordering::Relaxed)
            }
        }
        let run = |engine: &mut VisionEngine, frame: &[u8]| {
            // This integration test uses a simulated frame clock. Debug
            // builds may take seconds between synthetic exposures.
            #[cfg(not(target_arch = "wasm32"))]
            {
                engine.temporal.last = Some(std::time::Instant::now());
            }
            let mut trace = WinningTraceSink::default();
            let out = engine.decode_with_trace(
                ImageView::gray8(frame, W, W).unwrap(),
                &DecodeConfig::realtime_42ms(),
                &Tick(0.into()),
                &mut trace,
            );
            (out, trace.0)
        };
        assert!(run(&mut VisionEngine::new(), &b).0.symbols.is_empty());
        assert!(run(&mut engine, &a).0.symbols.is_empty());
        assert_eq!(engine.temporal.timeline.len(), 1);

        let (out, t) = run(&mut engine, &b);
        assert_eq!(out.symbols.len(), 1);
        assert_eq!(out.symbols[0].payload.raw_bytes, b"a17q-first");
        assert_eq!(t.winning_channel, "temporal-intersection");
        assert!(!t.rs_blocks.is_empty() && !t.soft_llr.is_empty());
        let m = t.manifold.unwrap();
        assert!(m.module_centers.is_empty() && t.rectified_gray.is_empty());
        assert_eq!(m.temporal.unwrap().frames.len(), 2);
        assert!(run(&mut engine, &a).0.symbols.is_empty());
        assert!(run(&mut engine, &c).0.symbols.is_empty());
    }
}
