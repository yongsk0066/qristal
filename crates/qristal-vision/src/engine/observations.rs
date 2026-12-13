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
                pose: ThreeFinderPose {
                    est_version: version,
                    ..pose
                },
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
/// Which observation proposed the current triple. The lattice re-reads
/// full resolution pixels for each, even on a clipped detector.
#[derive(Clone, Copy)]
pub(super) enum Detector {
    Coarse,
    Native,
    Window(qristal_trace::SearchWindow),
}
impl VisionEngine {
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
        let fine = !matches!(detector, Detector::Coarse);
        let focused = if let Detector::Window(w) = detector {
            Some(w)
        } else {
            None
        };
        let sizes = [pose.tl.size, pose.tr.size, pose.bl.size];
        let small = sizes.into_iter().fold(f64::INFINITY, f64::min);
        let large = sizes.into_iter().fold(0.0, f64::max);
        let pitch = pose.avg_finder_px / 7.0;
        if !pitch.is_finite() || pitch < 2.6 {
            return;
        }
        let bent = crate::geometry::bent_finder_axis(&pose.tl, &pose.tr)
            || crate::geometry::bent_finder_axis(&pose.tl, &pose.bl);
        let balanced = small > 0.8 * large && !bent;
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
            } else if fine {
                "fine-lattice"
            } else if detail {
                "coarse-lattice-detail"
            } else {
                "coarse-lattice-native"
            },
            gen,
            false,
            0.97,
        );
        task.rung = HypothesisRung::Rung4LatticeChartAtlas;
        task.window = focused.map(Box::new);
        task.detail_lattice = detail;
        if is_task_spatially_distinct(&task, accepted_l0_quads) {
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
                        pose,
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
                self.scheduler
                    .push_competing_lattice(task, !fine && !balanced && prefer_lattice);
            } else {
                self.scheduler.push_hypothesis(task);
            }
        }
    }
}
pub(super) fn read_coarse_rings(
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
    if let Some(mut fit) = edge_fit::register(gray, w, h, input, budget, &mut review) {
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
    gray: &[u8],
    (w, h): (usize, usize),
    scale: SensorScale,
    budget: &BudgetTracker<'_>,
    scheduler: &AnytimeScheduler,
    trace: &mut S,
    tile: usize,
) -> Option<HitDetails> {
    let start = budget.elapsed_us();
    let exp =
        CEPSTRUM.with_borrow_mut(|spectral| spectral.exposure(gray, (w, h), [w / 2, h / 2]))?;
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
