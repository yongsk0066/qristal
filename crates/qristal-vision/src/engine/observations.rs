//! Integrate measured finder patterns, projected seeds and lattice jobs into
//! one queue. The image used for detection need not be the sampling image.
pub(super) mod inverted;
pub(super) mod roles;
use super::*;
use qristal_trace::SamplingSource;
pub(super) fn polarity(finders: &[FinderObs]) -> f64 {
    let best = |color| {
        finders
            .iter()
            .filter(|f| f.polarity == color && f.corners.is_some() && f.run_confirmed)
            .map(|f| f.score)
            .fold(0., f64::max)
    };
    best(0) - best(1)
}

/// Multi-symbol cliques are mutually disjoint, but the separately ranked
/// lead can share one of their nodes. Compare physical centers before any
/// role permutation. The packed representation can contain an axis-aligned
/// box for a run. Only the source observation establishes a measured quad.
pub(super) fn independent_support(
    pose: &ThreeFinderPose,
    leaders: &[Option<ThreeFinderPose>; 2],
    observations: &[FinderObs],
) -> bool {
    [&pose.tl, &pose.tr, &pose.bl].into_iter().all(|p| {
        !leaders.iter().flatten().any(|other| {
            [&other.tl, &other.tr, &other.bl]
                .into_iter()
                .any(|q| (p.cx - q.cx).hypot(p.cy - q.cy) < 0.65 * p.size.max(q.size))
        }) && observations.iter().any(|q| {
            q.cx == p.cx && q.cy == p.cy && p.polarity == q.polarity && q.corners.is_some()
        })
    })
}

/// Two confirmed quads localize a pair but cannot disambiguate all
/// adjacent/diagonal role assignments. A run-only third point is still
/// useful to the planar decoder. It does not provide that missing quad.
fn unresolved_pair(finders: &[FinderObs]) -> Option<[&FinderObs; 2]> {
    let mut quads = finders
        .iter()
        .filter(|f| f.polarity == 0 && f.corners.is_some());
    let pair = [quads.next()?, quads.next()?];
    (quads.next().is_none()
        && pair.iter().all(|f| f.run_confirmed)
        && crate::landmark_mesh::plausible_finder_pair(pair[0], pair[1]))
    .then_some(pair)
}

/// A run's bounding box can complete a triangle geometrically without
/// independently measuring its third finder. Look up all three source
/// records before ranking a pair. A missing record (e.g. truncated
/// observation list) does not establish a run either.
pub(super) fn measured_subset(
    pose: &ThreeFinderPose,
    observations: &[FinderObs],
) -> Option<[FinderObs; 2]> {
    let source = |p: FinderObs| {
        observations.iter().copied().find(|o| {
            o.polarity == 0
                && p.polarity == o.polarity
                && p.cx == o.cx
                && p.cy == o.cy
                && p.size == o.size
        })
    };
    let nodes = [source(pose.tl)?, source(pose.tr)?, source(pose.bl)?];
    unresolved_pair(&nodes).map(|pair| pair.map(|p| *p))
}

/// An independent candidate keeps its normal rank, or a single
/// uncorroborated completion waits for the native measurement.
pub(super) struct Corroboration {
    pub first: Option<ThreeFinderPose>,
}

pub(super) fn corroborate(
    cut: crate::pose_graph::CompletionCut,
    original: &[FinderObs],
    added: &ThreeFinderPose,
    select: impl FnOnce() -> Option<ThreeFinderPose>,
) -> Option<Corroboration> {
    use crate::pose_graph::CompletionCut;
    let mut quads = original
        .iter()
        .filter(|f| f.polarity == 0 && f.corners.is_some());
    let first = quads.next()?;
    let additions = [&added.tl, &added.tr, &added.bl];
    if quads.next().is_none() {
        // A dark core can split an elongated ring. A single anchor does
        // not constrain a baseline. Ask for the independent native scale
        // before fixing two new axes at once. An outer contour can be the
        // only evidence left by a clipped, moving exposure.
        return (cut == CompletionCut::Interior
            && first.run_confirmed
            && polarity(original) > 0.
            && !shape(added).balanced
            && additions.iter().all(|o| o.corners.is_some())
            && additions.iter().any(|f| coincident(first, f)))
        .then_some(Corroboration { first: None });
    }
    // An outer cut may link adjacent components. When the alternative
    // depends on the same measured pair, compare the weakest observation
    // in each, not their average over the shared rings.
    if cut != CompletionCut::Envelope || quads.next().is_some() {
        return None;
    }
    let pair = unresolved_pair(original)?;
    let weakest =
        |items: [&FinderObs; 3]| items.iter().map(|f| f.score).fold(f64::INFINITY, f64::min);
    if !measured_pair(pair, additions) {
        return None;
    }
    let prior = select()?;
    let own = [&prior.tl, &prior.tr, &prior.bl];
    (measured_pair(pair, own)
        && own.iter().all(|f| f.run_confirmed)
        && weakest(own) > weakest(additions))
    .then_some(Corroboration { first: Some(prior) })
}

fn coincident(a: &FinderObs, b: &FinderObs) -> bool {
    b.corners.is_some() && (a.cx - b.cx).hypot(a.cy - b.cy) <= 0.5 * a.size.min(b.size)
}

/// Fine discovery can preempt refinements when it supplies a missing
/// measurement. Preserve the rank of a queued observation supported by
/// this pair if it already measures all three quads, or can inspect a
/// native lattice at a third confirmed run. A run does not become a quad.
pub(super) fn needs_native_pair(finders: &[FinderObs], queue: &AnytimeScheduler) -> bool {
    unresolved_pair(finders).is_some_and(|pair| {
        !queue.ready_triples().any(|pose| {
            let triple = [&pose.tl, &pose.tr, &pose.bl];
            measured_pair(pair, triple)
                && (triple.iter().all(|f| f.corners.is_some())
                    || (pose.resolves_native_lattice() && triple.iter().all(|f| f.run_confirmed)))
        })
    })
}

/// A third measurement only completes this pair if the other two
/// observations are still present, independently of their assigned roles.
pub(super) fn completes_pair(finders: &[FinderObs], pose: &ThreeFinderPose) -> bool {
    let triple = [&pose.tl, &pose.tr, &pose.bl];
    triple.iter().all(|f| f.corners.is_some())
        && unresolved_pair(finders).is_some_and(|pair| measured_pair(pair, triple))
}

fn measured_pair(pair: [&FinderObs; 2], triple: [&FinderObs; 3]) -> bool {
    triple.iter().all(|f| f.polarity == 0)
        && pair.iter().all(|a| triple.iter().any(|b| coincident(a, b)))
}

pub(super) fn remember_direct(
    pending: Option<&mut Option<LatticeContinuation>>,
    pose: ThreeFinderPose,
    gray: &[u8],
    (width, height): (usize, usize),
    n: usize,
    centers: &mut Vec<[f64; 2]>,
    retain_centers: bool,
    review: crate::chart_atlas::edge_fit::Review,
    aperture: Option<crate::geometry::rings::AperturePlan>,
) {
    if let Some(slot) = pending {
        if let Some(version) = LatticeContinuation::tracking_version(n, centers, false) {
            if aperture
                .as_ref()
                .is_some_and(|p| p.chart.version != version)
            {
                return;
            }
            let anchors = [
                (pose.tl.cx, pose.tl.cy),
                (pose.tr.cx, pose.tr.cy),
                (pose.bl.cx, pose.bl.cy),
            ];
            let xy = if retain_centers {
                centers.clone()
            } else {
                core::mem::take(centers)
            };
            *slot = Some(LatticeContinuation {
                seed: HypothesisKind::ThreeFinder(ThreeFinderPose {
                    est_version: version,
                    ..pose
                }),
                identity: LatticeImageKey::capture(
                    pose.avg_finder_px / 7.,
                    gray,
                    (width, height),
                    anchors,
                ),
                checkpoint: LatticeCheckpoint::Measured {
                    n,
                    xy,
                    review,
                    plane: aperture.map(Box::new),
                },
            });
        }
    }
}
pub(super) struct FinderShape {
    pub(super) balanced: bool,
    bent: bool,
}
pub(super) fn shape(pose: &ThreeFinderPose) -> FinderShape {
    let sizes = [pose.tl.size, pose.tr.size, pose.bl.size];
    let small = sizes.into_iter().fold(f64::INFINITY, f64::min);
    let large = sizes.into_iter().fold(0.0, f64::max);
    let bent = crate::geometry::bent_finder_axis(&pose.tl, &pose.tr)
        || crate::geometry::bent_finder_axis(&pose.tl, &pose.bl);
    FinderShape {
        balanced: small > 0.8 * large && !bent,
        bent,
    }
}

/// Which observation proposed the current triple. The lattice re-reads
/// full resolution pixels for each, even on a clipped detector.
#[derive(Clone, Copy)]
pub(super) enum Detector {
    Coarse,
    Supplement,
    Packed(usize),
    Native { completed_pair: bool },
    Window(qristal_trace::SearchWindow),
}

/// A second interpretation of the same disjoint finder triple has the
/// same prior as its planar seed. Its different work cost still applies.
pub(super) fn coarse_prior(rank: usize) -> f64 {
    0.82 - (rank as f64 * 0.04).min(0.30)
}

impl VisionEngine {
    /// Primary pair roles use the same sampler and ledger as a full
    /// triangle. Only a single-symbol scan can also own a lattice cursor.
    pub(super) fn offer_primary_pairs(
        &mut self,
        finders: &[FinderObs],
        (width, height): (usize, usize),
        generation: u64,
        packed: Option<usize>,
        accepted: &[[Point2f; 4]],
        budget: &BudgetTracker<'_>,
    ) {
        const ROLES: usize = 4;
        if finders.len() < 2 || !budget.has_time_budget() {
            return;
        }
        let pairs = propose_two_finder_poses(finders, &self.gray, width, height, ROLES);
        for (idx, tp) in pairs.into_iter().enumerate() {
            let slot = packed.unwrap_or_default() * ROLES + idx;
            let task = HypothesisTask::new(
                HypothesisKind::TwoFinder(tp),
                SamplePlane::RawL0,
                "primary-two-finder",
                generation.wrapping_add(25_000 + slot as u64 * 13),
                false,
                0.73 - (idx as f64 * 0.06),
            );
            if is_task_spatially_distinct(&task, accepted) {
                #[cfg(feature = "observation-policy")]
                if packed.is_none() {
                    self.offer_pair(&task, budget, false);
                }
                self.scheduler.push_hypothesis(task);
            }
        }
    }

    /// A ranked adjacent or diagonal pair is an observation in its own
    /// right. Keep its R0 trial intact. The R4 alternative has a different
    /// queue sequence, the same two samples and the original frame ledger.
    #[cfg(feature = "observation-policy")]
    pub(super) fn offer_pair(
        &mut self,
        seed: &HypothesisTask,
        budget: &BudgetTracker<'_>,
        coarse: bool,
    ) {
        let order = self.observation_plan.pairs;
        if order == Pairs::Disabled
            || (coarse && order == Pairs::NativeOnly)
            || !self.lattice_policy.calibrated()
            || !budget.has_time_budget()
            || self.scheduler.ready_triples().next().is_some()
        {
            return;
        }
        let HypothesisKind::TwoFinder(pair) = seed.kind else {
            return;
        };
        if pair.first.polarity != 0
            || pair.second.polarity != 0
            || pair.avg_finder_px < 7. * 2.6
            || (pair.first.corners.is_none() && pair.second.corners.is_none())
        {
            return;
        }
        let mut task = HypothesisTask::new(
            seed.kind.clone(),
            seed.plane,
            "pair-lattice",
            seed.generation_tag,
            false,
            seed.hit_prob,
        );
        task.detail_lattice = true;
        task.rung = HypothesisRung::Rung4LatticeChartAtlas;
        if order == Pairs::Marginal {
            self.scheduler.push_hypothesis(task);
        } else if coarse && order == Pairs::AfterNative {
            self.scheduler.push_after_native(task);
        } else {
            self.scheduler.push_competing_lattice(task, false);
        }
    }

    pub(super) fn offer_lattice(
        &mut self,
        pose: ThreeFinderPose,
        polarity: u8,
        gen: u64,
        (width, height): (usize, usize),
        single_mode: bool,
        allow_continuation: bool,
        scene: &SceneSignature,
        accepted_l0_quads: &[[Point2f; 4]],
        budget: &BudgetTracker<'_>,
        detector: Detector,
    ) {
        let fine = !matches!(
            detector,
            Detector::Coarse | Detector::Supplement | Detector::Packed(_)
        );
        let focused = if let Detector::Window(w) = detector {
            Some(w)
        } else {
            None
        };
        let pitch = pose.avg_finder_px / 7.0;
        if !pitch.is_finite() || pitch < 2.6 {
            return;
        }
        let FinderShape { balanced, bent } = shape(&pose);
        let supported = single_mode
            && self.lattice_policy.calibrated()
            && pitch >= 3.
            && [pose.tl, pose.tr, pose.bl]
                .iter()
                .filter(|f| f.corners.is_some())
                .count()
                >= if balanced || fine { 3 } else { 2 };
        if (fine || balanced) && !supported {
            return;
        }
        let (pose, compressed) =
            crate::geometry::lattice_finder_roles(pose, (&self.gray, width, height));
        // The detector's upsampling limit is independent of whether
        // this triple can support an integer lattice at native scale.
        let detail = fine
            || pitch <= crate::lattice_transport::DETAIL_MAX_PITCH
                && (compressed || bent || pitch <= crate::lattice_transport::DETAIL_MAX_PITCH / 2.);
        // Strongly directional gradients also occur on tilted, blurred
        // planes. Preserve the planar seeds in that case. Their normal
        // promotion to lattice recovery remains available.
        if !detail
            && !balanced
            && !fine
            && (self.lattice_policy == LatticePolicy::Legacy
                || !single_mode
                || scene.prefers_tilt())
        {
            return;
        }
        let mut task = HypothesisTask::new(
            HypothesisKind::ThreeFinder(pose),
            if polarity == 0 {
                SamplePlane::RawL0
            } else {
                SamplePlane::InvertedL0
            },
            if focused.is_some() {
                "window-lattice"
            } else if matches!(detector, Detector::Supplement) {
                "supplemental-lattice"
            } else if fine {
                "fine-lattice"
            } else if detail {
                "coarse-lattice-detail"
            } else {
                "coarse-lattice-native"
            },
            gen,
            false,
            match detector {
                Detector::Packed(rank) => coarse_prior(rank),
                _ => 0.97,
            },
        );
        task.rung = HypothesisRung::Rung4LatticeChartAtlas;
        task.window = focused.map(Box::new);
        task.detail_lattice = detail;
        if is_task_spatially_distinct(&task, accepted_l0_quads) {
            if matches!(detector, Detector::Supplement) {
                self.scheduler.push_after_native(task);
                return;
            }
            if single_mode
                && (self.lattice_policy.adaptive()
                    || budget.remaining_us() <= BudgetPolicy::realtime_42ms().deadline_us)
            {
                if detail
                    && (compressed || bent)
                    && polarity == 0
                    && allow_continuation
                    && self.pending_lattice.is_none()
                {
                    let anchors = [
                        (pose.tl.cx, pose.tl.cy),
                        (pose.tr.cx, pose.tr.cy),
                        (pose.bl.cx, pose.bl.cy),
                    ];
                    self.pending_lattice = Some(LatticeContinuation {
                        seed: HypothesisKind::ThreeFinder(pose),
                        identity: LatticeImageKey::capture(
                            pose.avg_finder_px / 7.,
                            &self.gray,
                            (width, height),
                            anchors,
                        ),
                        checkpoint: LatticeCheckpoint::Pose,
                    });
                }
                // A resolved native lattice is competitive with a full
                // planar seed, even without a missing finder quad.
                let prefer_lattice = compressed
                    || (self.lattice_policy.calibrated()
                        && !scene.prefers_tilt()
                        && native_tree_probe(&pose, self.lattice_policy));
                let newly_supported = matches!(
                    detector,
                    Detector::Native {
                        completed_pair: true
                    }
                );
                self.scheduler.push_competing_lattice(
                    task,
                    !balanced
                        && ((!fine && prefer_lattice) || (newly_supported && (compressed || bent))),
                );
            } else {
                self.scheduler.push_hypothesis(task);
            }
        }
    }
}
pub(super) fn read_coarse_rings(
    #[cfg(feature = "observation-study")] study: Option<&crate::study::Study>,
    focused: Option<qristal_trace::SearchWindow>,
    gray: &[u8],
    pending: Option<&mut Option<LatticeContinuation>>,
    finders: &[FinderObs],
    (w, h): (usize, usize),
    scale: SensorScale,
    budget: &BudgetTracker<'_>,
    retain: bool,
) -> Option<HitDetails> {
    use crate::geometry::rings;
    let polarity = u8::from(focused.is_some_and(|w| w.inverted));
    let mut measured = finders
        .iter()
        .filter(|f| f.polarity == polarity && f.corners.is_some() && f.score >= 0.7)
        .copied();
    let a = measured.next()?;
    let b = measured.next()?;
    // Only a successful, verified grid is reusable. The two-quad route
    // measures the third ring in the image as a correlation peak. Keep
    // that distinction (no invented corners) and the recovered role order.
    // Even an untraced decode needs the pilot centers for optical registration.
    let collect = true;
    let (mut read, seeds, direct, joined) = if let Some(c) = measured.next() {
        let pose = rank_three_finder_poses(&[a, b, c], Some((gray, w, h)))
            .first()?
            .1;
        let read = rings::measured_seed(focused.is_some(), &pose, gray, w, h, budget, collect)?;
        (
            read,
            [pose.tl, pose.tr, pose.bl],
            "finder-ring-projective",
            "finder-ring-phase",
        )
    } else {
        let (read, seeds) = rings::recover_adjacent(&a, &b, gray, w, h, budget, collect)?;
        (read, seeds, "two-finder-reobserved", "two-finder-phase")
    };
    let (payload, hom, grid, xy) = &mut read.hit;
    let [tl, tr, bl] = seeds;
    let pose = ThreeFinderPose {
        tl,
        tr,
        bl,
        est_version: hom.version,
        avg_finder_px: (tl.size + tr.size + bl.size) / 3.,
    };
    let channel = if read.sampling == SamplingSource::Joined {
        joined
    } else {
        direct
    };
    use crate::chart_atlas::edge_fit;
    let input = edge_fit::Input {
        projective: true,
        payload,
        soft_grid: grid,
        module_xy: xy,
        sampling: read.sampling,
    };
    let mut review = edge_fit::Review::default();
    if let Some(mut fit) = edge_fit::review_read(
        gray,
        w,
        h,
        input,
        budget,
        &mut review,
        #[cfg(feature = "observation-study")]
        study,
        #[cfg(feature = "observation-study")]
        channel,
    ) {
        budget.record_evaluation();
        budget.completed("register", "verified-edges", fit.centers.len() as u64);
        let (controls, corners) =
            crate::chart_atlas::build_control_grid_33x33(&fit.centers, grid.size);
        let mut corrected = *hom;
        corrected.source_quad = corners;
        let evidence = retain
            .then(|| fit.evidence(channel, read.sampling, sensor_centers(xy, scale), &grid.llr));
        remember_direct(
            pending,
            pose,
            gray,
            (w, h),
            grid.size,
            &mut fit.centers,
            retain,
            review,
            None,
        );
        let mut hit = build_mesh_hit_details(
            fit.payload,
            &corrected,
            (fit.read, None),
            Vec::new(),
            controls,
            0.,
            0.,
            None,
            scale,
            "ring-edge-registered",
        );
        hit.manifold.sampling = SamplingSource::Adaptive;
        hit.manifold.edge_fit = evidence;
        hit.manifold.window = focused;
        if retain {
            hit.manifold.module_centers = sensor_centers(&fit.centers, scale);
            hit.manifold.pose_finders = pose_roles(&seeds, scale);
        }
        return Some(hit);
    }
    remember_direct(
        pending,
        pose,
        gray,
        (w, h),
        grid.size,
        xy,
        retain,
        review,
        read.aperture
            .as_ref()
            .filter(|a| a.source.is_some())
            .map(|a| rings::AperturePlan {
                chart: *hom,
                fixed: a.response.is_some(),
            }),
    );
    let mut hit = projection(read, scale, channel, budget);
    hit.manifold.window = focused;
    if retain {
        hit.manifold.pose_finders = pose_roles(&seeds, scale);
    }
    Some(hit)
}

pub(super) fn projection(
    read: crate::geometry::ProjectedRead,
    scale: SensorScale,
    channel: &'static str,
    budget: &BudgetTracker<'_>,
) -> HitDetails {
    let (decoded, hom, grid, xy) = read.hit;
    budget.record_evaluation();
    let mut hit = build_planar_hit_details(decoded, &hom, grid, scale, channel, xy);
    hit.manifold.sampling = read.sampling;
    hit.manifold.aperture = read.aperture;
    hit
}

pub(super) fn pose_roles(
    seeds: &[FinderObs; 3],
    scale: SensorScale,
) -> Vec<qristal_trace::PoseFinder> {
    finders_to_trace(seeds, scale)
        .into_iter()
        .enumerate()
        .map(|(role, observation)| qristal_trace::PoseFinder {
            role: role as u8,
            observation,
        })
        .collect()
}

/// Request a new measurement only after the unmodified optical proposal
/// failed. Reuse the same observation, geometric and codec validators.
/// There is no accumulation of likelihoods between the correlated planes.
pub(super) fn read_exposure<S: TraceSink>(
    #[cfg(feature = "observation-study")] study: Option<&crate::study::Study>,
    gray: &[u8],
    (w, h): (usize, usize),
    scale: SensorScale,
    budget: &BudgetTracker<'_>,
    scheduler: &AnytimeScheduler,
    trace: &mut S,
    tile: usize,
) -> Option<HitDetails> {
    let start = budget.elapsed_us();
    let exp = CEPSTRUM.with_borrow_mut(|spectral| {
        spectral.exposure(gray, (w, h), [w / 2, h / 2], Some(budget))
    })?;
    let stencil = exp.stencil()?;
    let after_fit = budget.elapsed_us();
    let price = SensorChannel::CoarseOctavesL3L2L1.estimated_cost_us_for_pixels(gray.len());
    if !budget.can_afford_us(scheduler.frame_cost_us(price + 1150 + gray.len() as u64 / 380)) {
        return None;
    }
    let derived = stencil.apply(gray, (w, h), budget)?;
    let after_inverse = budget.elapsed_us();
    if !budget.can_afford_us(scheduler.frame_cost_us(price + 1150)) {
        return None;
    }
    let extract = |level| {
        let nodes =
            crate::pose_graph::PoseGraphState::optical_rings(&derived, (w, h), budget, level);
        pose_observations(&nodes)
    };
    let mut observed = extract(None);
    let count = |list: &[FinderObs]| {
        list.iter()
            .filter(|f| f.corners.is_some() && f.score >= 0.7)
            .count()
    };
    let coarse = count(&observed);
    let after_coarse = budget.elapsed_us();
    let fine = coarse < 2
        && budget.can_afford_us(scheduler.frame_cost_us(
            SensorChannel::FineL0Raw.estimated_cost_us_for_pixels(gray.len()) + 1150,
        ));
    if fine {
        observed = extract(Some(tile));
    }
    let after_fine = budget.elapsed_us();
    let mut outcome = None;
    if budget.can_afford_us(1150) {
        outcome = read_coarse_rings(
            #[cfg(feature = "observation-study")]
            study,
            None,
            &derived,
            None,
            &observed,
            (w, h),
            scale,
            budget,
            trace.wants_geometry(),
        );
    }
    let end = budget.elapsed_us();
    if let Some(hit) = outcome.as_mut() {
        hit.symbol.channel = match hit.symbol.channel {
            "two-finder-phase" => "motion-two-finder-phase",
            "ring-edge-registered" => "motion-ring-edge-registered",
            "finder-ring-phase" => "motion-finder-ring-phase",
            "two-finder-reobserved" => "motion-two-finder-reobserved",
            _ => "motion-finder-ring-projective",
        };
    }
    if trace.wants_metric_detail() {
        use crate::spectral_cepstrum::exposure::{SCALE, SIDE};
        trace.on_exposure(qristal_trace::ExposureEvidence {
            accepted: outcome.is_some(),
            width: w,
            height: h,
            origin: exp.origin,
            window: SIDE,
            motion: exp.motion,
            peak: exp.peak,
            correlation: exp.correlation,
            violations: exp.violations,
            margin: stencil.margin,
            divisor: SCALE,
            center: stencil.center,
            taps: stencil.taps,
            coarse_rings: coarse,
            native_rings: fine.then(|| count(&observed)),
            durations_us: [
                after_fit.saturating_sub(start),
                after_inverse.saturating_sub(after_fit),
                after_coarse.saturating_sub(after_inverse),
                after_fine.saturating_sub(after_coarse),
                end.saturating_sub(after_fine),
            ],
            reduced: if scale.has_higher_res_sensor() {
                gray.to_vec()
            } else {
                Vec::new()
            },
            plane: derived,
        });
    }
    outcome
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn shared_rings_do_not_double_the_independent_support() {
        use crate::pose_graph::CompletionCut::{Envelope, Interior};
        let anchor = |cx, cy| FinderObs {
            cx,
            cy,
            size: 32.,
            score: 0.95,
            polarity: 0,
            corners: Some([(0., 0.); 4]),
            run_confirmed: true,
        };
        let a = anchor(40., 40.);
        let b = anchor(40., 200.);
        let c = anchor(200., 40.);
        let full = ThreeFinderPose {
            tl: a,
            tr: c,
            bl: b,
            avg_finder_px: 32.,
            est_version: qristal_codec::tables::Version(4),
        };
        let stretched = ThreeFinderPose {
            tr: FinderObs { size: 50., ..c },
            ..full
        };
        let prior = || -> Option<ThreeFinderPose> { panic!("unexpected selection") };
        assert!(corroborate(Interior, &[a], &stretched, prior)
            .unwrap()
            .first
            .is_none());
        for (cut, pose, source) in [
            (Envelope, stretched, a),
            (Interior, full, a),
            (Interior, stretched, FinderObs { cx: 400., ..a }),
            (
                Interior,
                stretched,
                FinderObs {
                    run_confirmed: false,
                    ..a
                },
            ),
        ] {
            assert!(corroborate(cut, &[source], &pose, prior).is_none());
        }
        let run = FinderObs { corners: None, ..c };
        let rings = ThreeFinderPose { tr: run, ..full };
        let more = ThreeFinderPose {
            tr: FinderObs { score: 0.6, ..c },
            ..full
        };
        let weaker = ThreeFinderPose {
            tr: FinderObs { score: 0.5, ..run },
            ..full
        };
        let original = [a, b, run];
        let prefer = corroborate(Envelope, &original, &more, || Some(rings)).unwrap();
        assert!(prefer.first.unwrap().tr.corners.is_none());
        assert!(corroborate(Envelope, &original, &more, || Some(weaker)).is_none());
        assert!(corroborate(Envelope, &original, &full, || Some(rings)).is_none());
        assert!(corroborate(Interior, &original, &more, prior).is_none());
        assert!(corroborate(Envelope, &[a, b, c], &more, prior).is_none());
        assert!(corroborate(Envelope, &[a, b], &more, || None).is_none());
    }

    #[test]
    fn credit_only_unresolved_physical_pair() {
        let anchor = |cx, cy| FinderObs {
            cx,
            cy,
            size: 32.,
            score: 1.,
            polarity: 0,
            corners: Some([(0., 0.); 4]),
            run_confirmed: true,
        };
        let pair = [anchor(40., 40.), anchor(40., 200.)];
        let mut queue = AnytimeScheduler::new();
        let add = |q: &mut AnytimeScheduler, tl, tr, bl, rung| {
            let mut task = HypothesisTask::new(
                HypothesisKind::ThreeFinder(ThreeFinderPose {
                    tl,
                    tr,
                    bl,
                    avg_finder_px: 32.,
                    est_version: qristal_codec::tables::Version(4),
                }),
                SamplePlane::RawL0,
                "fixture",
                9,
                false,
                0.9,
            );
            task.rung = rung;
            q.push_hypothesis(task);
        };
        let third = anchor(200., 40.);
        let lattice = HypothesisRung::Rung4LatticeChartAtlas;
        assert!(needs_native_pair(&pair, &queue));
        add(
            &mut queue,
            pair[0],
            third,
            pair[1],
            HypothesisRung::Rung0SeedProbe,
        );
        add(
            &mut queue,
            anchor(200., 200.),
            anchor(340., 200.),
            anchor(200., 350.),
            lattice,
        );
        add(
            &mut queue,
            pair[0],
            FinderObs {
                corners: None,
                ..third
            },
            pair[1],
            lattice,
        );
        add(
            &mut queue,
            pair[0],
            FinderObs {
                polarity: 1,
                ..third
            },
            pair[1],
            lattice,
        );
        assert!(needs_native_pair(&pair, &queue));
        add(&mut queue, pair[1], anchor(42., 39.), third, lattice);
        assert!(!needs_native_pair(&pair, &queue));
    }
}
