//! R4 orchestration. The owner of each graph moves between its probe,
//! integer repair and surface solver. The only return path is a verified
//! decode of fresh evidence, or an unverified continuation.
use super::*;
pub(super) mod anchors;
mod portfolio;
use portfolio::observe_lattice_views;
#[cfg(feature = "learned-lattice")]
use portfolio::resume_metric;

pub(super) fn native_tree_probe(pose: &ThreeFinderPose, policy: LatticePolicy) -> bool {
    policy != LatticePolicy::Legacy && pose.resolves_native_lattice()
}

impl LatticeCheckpoint {
    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Pose => "pose",
            Self::Filtered(..) => "filtered",
            Self::Sites(..) => "sites",
            Self::Graph(..) => "graph",
            Self::Observe(_) => "observe",
            Self::Measured { plane: Some(_), .. } => "aperture",
            Self::Measured { .. } => "measured",
            Self::Motion { .. } => "motion",
        }
    }
}

impl LatticeSlots<'_> {
    /// First unfinished graph wins ties between independent observations.
    /// An actually decoded grid can always supersede it. The losing root
    /// contributes neither its coordinates nor its image key to the owner.
    pub(super) fn publish(
        &mut self,
        offer: LatticeCheckpoint,
        bind: impl FnOnce(LatticeCheckpoint) -> LatticeContinuation,
    ) -> &'static str {
        if !matches!(offer, LatticeCheckpoint::Measured { .. }) {
            match self.output.as_ref().map(|c| &c.checkpoint) {
                Some(LatticeCheckpoint::Measured { plane: Some(_), .. }) => return "kept-aperture",
                Some(LatticeCheckpoint::Measured { .. }) => return "kept-measured",
                Some(LatticeCheckpoint::Graph(frontier, _)) if frontier.has_other() => {
                    return "kept-graph"
                }
                _ => {}
            }
        }
        let label = offer.label();
        *self.output = Some(bind(offer));
        label
    }
}

/// Rung 4: Unified `Lattice–CHART–GICT` Bottom-Up Integer Lattice Transport + Exact Min-Cut Dual
/// Persistency + CHART Rank-1 Crease Atlas + Sub-Module `SurfaceFieldSolver` PDE Handoff.
pub(super) fn eval_rung4_lattice_chart_atlas<P: ParallelPool>(
    lattice_policy: LatticePolicy,
    task: &mut HypothesisTask,
    gray: &[u8],
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    budget: &BudgetTracker<'_>,
    pool: &P,
    detail: RungContext<'_>,
    mut pending: Option<LatticeSlots<'_>>,
    mut trace: Option<&mut dyn TraceSink>,
) -> Option<HitDetails> {
    let observed = anchors::Anchors::from_seed(&task.kind)?;
    let finders = observed.measured();
    let triple = match &task.kind {
        HypothesisKind::ThreeFinder(p) => Some(p),
        _ => None,
    };
    let pair = cfg!(feature = "observation-policy") && triple.is_none() && task.detail_lattice;
    #[cfg(feature = "observation-study")]
    if let Some(s) = detail.study {
        s.record(budget, || crate::study::Evidence::Bound {
            rings: crate::study::Rings::new(finders),
        });
    }
    // Ordinary promoted pairs still have a planar seed. Only the
    // dedicated observation can own a portfolio or an image key.
    let portfolio = triple.is_some() || pair;
    let anchors = if portfolio { observed.support() } else { None };
    let start = budget.elapsed_us();
    let offered = pending.as_mut().and_then(|p| p.input.take());
    let before = offered
        .as_ref()
        .map_or("none", |prior| prior.checkpoint.label());
    let mut after = "none";
    let retained = offered.filter(|prior| {
        anchors.is_some_and(|a| prior.identity.matches_support(gray, (width, height), a))
            && (!matches!(
                prior.checkpoint,
                LatticeCheckpoint::Measured { .. }
                    | LatticeCheckpoint::Graph(..)
                    | LatticeCheckpoint::Observe(_)
                    | LatticeCheckpoint::Filtered(..)
                    | LatticeCheckpoint::Sites(..)
            ) || prior.identity.stationary(gray, (width, height)))
    });
    let disposition = if retained.is_some() {
        "matched"
    } else if before == "none" {
        "fresh"
    } else {
        "rejected"
    };
    let hit = (|| {
        let inherited = retained.as_ref().is_some_and(|c| {
            matches!(
                &c.checkpoint,
                LatticeCheckpoint::Graph(..)
                    | LatticeCheckpoint::Sites(..)
                    | LatticeCheckpoint::Filtered(..)
            )
        });
        #[cfg(feature = "learned-lattice")]
        let old_frontier = retained
            .as_ref()
            .is_some_and(|c| matches!(&c.checkpoint, LatticeCheckpoint::Graph(..)));
        let mut rings = None;
        let (mut checkpoint, mut identity) = retained.map_or((None, None), |prior| {
            (Some(prior.checkpoint), Some(prior.identity))
        });
        let resumable = pending.is_some();
        let mut remember = |checkpoint| {
            if budget.is_aborted() {
                return;
            }
            // An ordinary measurement can supply a verified geometry, never
            // unfinished work that displaces a dedicated atlas observation.
            let verified = match &checkpoint {
                LatticeCheckpoint::Measured { n, xy, plane, .. } => {
                    let Some(version) =
                        LatticeContinuation::tracking_version(*n, xy, task.detail_lattice)
                    else {
                        return;
                    };
                    if plane.as_ref().is_some_and(|p| p.chart.version != version) {
                        return;
                    }
                    Some(version)
                }
                _ if task.detail_lattice => None,
                _ => return,
            };
            if let (Some(slot), Some(anchors)) = (pending.as_mut(), anchors) {
                after = slot.publish(checkpoint, |checkpoint| {
                    let key = identity.take().unwrap_or_else(|| {
                        let pitch = finders.iter().map(|(_, f)| f.size).sum::<f64>()
                            / (7. * finders.len() as f64);
                        LatticeImageKey::capture_support(pitch, gray, (width, height), anchors)
                    });
                    let mut seed = task.kind.clone();
                    if let Some(version) = verified {
                        match &mut seed {
                            HypothesisKind::ThreeFinder(p) => p.est_version = version,
                            HypothesisKind::TwoFinder(p) => p.est_version = version,
                            HypothesisKind::DirectChart { .. } => unreachable!(),
                        }
                    }
                    LatticeContinuation {
                        seed,
                        checkpoint,
                        identity: key,
                    }
                });
            }
        };
        let make_geom = |qr_size: usize| -> RectifiedGeom {
            let qz = 2usize;
            let mp = crate::pose_graph::resolve_rectified_pitch(qr_size, qz);
            let out_sz = (((qr_size + qz * 2) as f64) * mp).round() as usize;
            RectifiedGeom {
                qr_size,
                output_size: out_sz,
                content_offset: (qz as f64) * mp,
                module_pitch: mp,
            }
        };

        let probe_hit = if matches!(
            checkpoint,
            None | Some(LatticeCheckpoint::Pose | LatticeCheckpoint::Observe(_))
        ) {
            if portfolio {
                // A promoted planar job already has an optical seed to refine.
                // Spend the measurement portfolio on fresh lattice entries.
                if lattice_policy.calibrated() && task.best_hom.is_none() {
                    let hit = observe_lattice_views(
                        gray,
                        width,
                        height,
                        observed,
                        triple,
                        lattice_policy,
                        detail,
                        budget,
                        pool,
                        &mut checkpoint,
                        sensor_scale,
                        &mut rings,
                        &mut trace,
                    );
                    if hit.is_none()
                        && matches!(&checkpoint, Some(LatticeCheckpoint::Graph(..)))
                        && !budget.has_budget()
                    {
                        // There is no second dispatch or attempted read here.
                        // Preserve the cursors without charging an exposure.
                        remember(checkpoint.take()?);
                        return None;
                    }
                    // Every scheduled measurement failed before producing sites.
                    // Do not pay a second time for the default graph.
                    // The current call just spent its budget. Reentering the
                    // checkpoint immediately would repeat the interrupted work
                    // and consume the only owner before the next camera frame.
                    if hit.is_none()
                        && matches!(
                            checkpoint,
                            Some(
                                LatticeCheckpoint::Sites(..)
                                    | LatticeCheckpoint::Filtered(..)
                                    | LatticeCheckpoint::Observe(_)
                            )
                        )
                    {
                        remember(checkpoint.take()?);
                        return None;
                    }
                    if hit.is_none() && matches!(checkpoint, None | Some(LatticeCheckpoint::Pose)) {
                        return None;
                    }
                    hit
                } else if task.detail_lattice
                    && triple.is_some_and(|p| native_tree_probe(p, lattice_policy))
                    && budget.can_afford_us(24_000)
                {
                    crate::lattice_transport::prepare_lattice_sites(
                        gray,
                        width,
                        height,
                        finders,
                        budget,
                        None,
                        &mut Default::default(),
                    )
                    .and_then(|f| f.observe(budget, pool).ok())
                    .and_then(|mut sites| sites.fit_transport(budget, pool).ok())
                    .and_then(|graph| {
                        if detail.geometry {
                            rings = Some(graph.finder_rings.clone());
                        }
                        crate::chart_atlas::probe_view(
                            gray,
                            width,
                            height,
                            &graph,
                            budget,
                            &mut Default::default(),
                            View::Native,
                        )
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let mut review = crate::chart_atlas::edge_fit::Review::default();
        let chart = 'reading: {
            if let Some(hit) = probe_hit {
                crate::chart_atlas::LatticeChartOutcome::Decoded(hit)
            } else if let Some(LatticeCheckpoint::Motion { n, xy, delta }) = checkpoint {
                let hit = crate::chart_atlas::read_moving_lattice(
                    gray, width, height, xy, n, delta, budget,
                )?;
                crate::chart_atlas::LatticeChartOutcome::Decoded(hit)
            } else if let Some(LatticeCheckpoint::Measured {
                n,
                xy,
                plane,
                review: prior,
            }) = checkpoint
            {
                review = prior;
                if let Some(hom) = plane {
                    if let Some(read) =
                        crate::geometry::rings::remeasure(gray, (width, height), *hom, &xy, budget)
                    {
                        let (payload, chart, soft, points) = read.hit;
                        let mut hit = build_planar_hit_details_with_rect(
                            payload,
                            &chart,
                            (soft, read.aperture),
                            Vec::new(),
                            sensor_scale,
                            "projective-remeasured",
                        );
                        hit.manifold.sampling = read.sampling;
                        if detail.geometry {
                            hit.manifold.module_centers = sensor_centers(&points, sensor_scale);
                        }
                        if resumable {
                            remember(LatticeCheckpoint::Measured {
                                n,
                                xy: points,
                                review,
                                plane: Some(hom),
                            });
                        }
                        return Some(hit);
                    }
                }
                // Even when the three finders still match, another symbol may have
                // replaced the previous one. Read the complete current image again.
                let hit =
                    crate::chart_atlas::read_measured_lattice(gray, width, height, xy, n, budget)?;
                crate::chart_atlas::LatticeChartOutcome::Decoded(hit)
            } else {
                let entered_at = budget.elapsed_us();
                let remaining = budget.remaining_us();
                let issued = detail.dispatch.copied().filter(|_| trace.is_some());
                let mut coverage = observation::Coverage::default();
                let mut graphs = match checkpoint {
                    Some(LatticeCheckpoint::Graph(graph, saved)) => {
                        coverage = saved;
                        graph
                    }
                    prior_sites => {
                        // A promoted pose or a saved set of sites has no
                        // graph yet. Its first solve is a new detector
                        // graph, even if the solve starts in advance mode.
                        let mut acquired = transport::Frontier::default();
                        acquired.bind(issued);
                        let step = acquired.start(issued, budget, "detector");
                        let fresh = !matches!(prior_sites, Some(LatticeCheckpoint::Sites(..)));
                        let (mut sites, scale, view) = match prior_sites {
                            Some(LatticeCheckpoint::Sites(sites, scale, view, saved)) => {
                                coverage = saved;
                                (sites, scale, view)
                            }
                            Some(LatticeCheckpoint::Filtered(filtered, view, saved)) => {
                                coverage = saved;
                                (
                                    filtered.observe(budget, pool).ok()?,
                                    filtered.scale_eighths(),
                                    view,
                                )
                            }
                            None
                            | Some(LatticeCheckpoint::Pose | LatticeCheckpoint::Observe(_)) => {
                                let filtered = crate::lattice_transport::prepare_lattice_sites(
                                    gray,
                                    width,
                                    height,
                                    finders,
                                    budget,
                                    task.detail_lattice
                                        .then_some(crate::lattice_transport::DETAIL_MAX_PITCH),
                                    &mut Default::default(),
                                )?;
                                let sites = filtered.observe(budget, pool);
                                let Ok(sites) = sites else {
                                    if matches!(
                                        sites,
                                        Err(crate::lattice_transport::AcquisitionStop::Interrupted)
                                    ) {
                                        remember(LatticeCheckpoint::Filtered(
                                            filtered, None, coverage,
                                        ));
                                    }
                                    return None;
                                };
                                (sites, filtered.scale_eighths(), None)
                            }
                            _ => unreachable!(),
                        };
                        let graph = sites.fit_transport(budget, pool);
                        let Ok(graph) = graph else {
                            if fresh
                                && matches!(
                                    graph,
                                    Err(crate::lattice_transport::AcquisitionStop::Interrupted)
                                )
                            {
                                remember(LatticeCheckpoint::Sites(sites, scale, view, coverage));
                            }
                            return None;
                        };
                        let mut progress =
                            crate::chart_atlas::ChartProgress::with_policy(lattice_policy);
                        acquired.stamp(&mut progress);
                        progress.scale_eighths = scale;
                        progress.record.step = step;
                        if let Some(view) = view {
                            if let Some(hit) = crate::chart_atlas::probe_view(
                                gray,
                                width,
                                height,
                                &graph,
                                budget,
                                &mut progress,
                                view,
                            ) {
                                if detail.geometry {
                                    rings = Some(graph.finder_rings.clone());
                                }
                                if let Some(t) = trace.as_deref_mut() {
                                    let mut r = progress
                                        .take_receipt(&graph, entered_at, remaining, inherited);
                                    transport::Frontier::label(&mut r, &progress);
                                    r.elapsed_us = budget.elapsed_us().saturating_sub(entered_at);
                                    r.status = qristal_trace::DecisionStatus::Accepted;
                                    transport::Frontier::finish(&mut r, budget);
                                    t.on_lattice_decision(&r);
                                }
                                break 'reading crate::chart_atlas::LatticeChartOutcome::Decoded(
                                    hit,
                                );
                            }
                        }
                        acquired.retain(Box::new(GraphCheckpoint {
                            state: graph,
                            progress,
                        }));
                        acquired
                    }
                };
                // One exposure can yield at several logical deadlines. Only
                // taking ownership on a new exposure advances the lifetime.
                graphs.bind(detail.dispatch.copied());
                graphs.begin();
                #[cfg(feature = "learned-lattice")]
                if old_frontier {
                    if let Some(request) = graphs.refit.as_mut() {
                        request.registered_exposure();
                    }
                }
                let mut charged = false;
                #[cfg(feature = "learned-lattice")]
                if let Some((mut phase, view, scale)) = graphs.phase.take() {
                    if !old_frontier || !budget.can_afford_us(800) {
                        if old_frontier && !phase.defer() {
                            if coverage.can_continue() {
                                remember(LatticeCheckpoint::Observe(coverage));
                            }
                            break 'reading crate::chart_atlas::LatticeChartOutcome::Exhausted;
                        }
                        graphs.phase = Some((phase, view, scale));
                        remember(LatticeCheckpoint::Graph(graphs, coverage));
                        break 'reading crate::chart_atlas::LatticeChartOutcome::Exhausted;
                    }
                    let mut row = qristal_trace::DecisionRecord {
                        step: graphs.start(issued, budget, "phase-fit").map(|mut s| {
                            s.scale_eighths = scale;
                            s
                        }),
                        remaining_us: remaining,
                        ..Default::default()
                    };
                    let resumed = transport::resume_phase(
                        &mut phase,
                        view,
                        triple,
                        (width, height),
                        budget,
                        pool,
                        trace.as_deref().is_some_and(|t| t.wants_metric_detail()),
                        &mut row,
                    );
                    budget.completed("phase-fit", view.name(), u64::from(scale));
                    match resumed {
                        Ok(mut job) => {
                            graphs.stamp(&mut job.progress);
                            job.progress.scale_eighths = scale;
                            graphs.refit = triple.and_then(|pose| {
                                observation::decision::History::new(pose, width, height).refit(
                                    view,
                                    scale,
                                    job.progress.ordinal,
                                    true,
                                    false,
                                    &job.state,
                                    &job.progress.record,
                                )
                            });
                            graphs.retain(Box::new(job));
                        }
                        Err(stop) => {
                            use crate::lattice_transport::AcquisitionStop::Interrupted;
                            row.status = if stop == Interrupted {
                                qristal_trace::DecisionStatus::Interrupted
                            } else {
                                qristal_trace::DecisionStatus::NoGraph
                            };
                            row.elapsed_us = budget.elapsed_us().saturating_sub(row.start_us);
                            if let Some(t) = trace.as_deref_mut() {
                                transport::Frontier::finish(&mut row, budget);
                                t.on_lattice_decision(&row);
                            }
                            if stop == Interrupted && phase.can_resume() {
                                graphs.phase = Some((phase, view, scale));
                                remember(LatticeCheckpoint::Graph(graphs, coverage));
                            } else if coverage.can_continue() {
                                remember(LatticeCheckpoint::Observe(coverage));
                            }
                            break 'reading crate::chart_atlas::LatticeChartOutcome::Exhausted;
                        }
                    }
                }
                // A remeasured graph is new even in a registered frontier.
                let old_through = graphs.last_ordinal();
                loop {
                    #[cfg(feature = "learned-lattice")]
                    if old_frontier
                        && graphs.paused() == 0
                        && graphs.refit.as_ref().is_some_and(|r| r.eligible())
                        && budget.has_budget()
                    {
                        if let Some((hit, anchors)) = resume_metric(
                            gray,
                            (width, height),
                            &task.kind,
                            budget,
                            pool,
                            &mut graphs,
                            sensor_scale,
                            &mut trace,
                            detail,
                        ) {
                            rings = anchors;
                            break 'reading crate::chart_atlas::LatticeChartOutcome::Decoded(hit);
                        }
                        charged = true;
                    }
                    let waiting = graphs.paused();
                    let Some(mut job) = graphs.next() else {
                        #[cfg(feature = "learned-lattice")]
                        if graphs
                            .refit
                            .as_ref()
                            .is_some_and(|r| r.retain_after_yield())
                        {
                            remember(LatticeCheckpoint::Graph(graphs, coverage));
                            break 'reading crate::chart_atlas::LatticeChartOutcome::Exhausted;
                        }
                        if lattice_policy.adaptive() && coverage.can_continue() {
                            remember(LatticeCheckpoint::Observe(coverage));
                        }
                        break 'reading crate::chart_atlas::LatticeChartOutcome::Exhausted;
                    };
                    let inherited = inherited && job.progress.ordinal <= old_through;
                    let probe_only = job.progress.pending_probe() && graphs.has_other();
                    if trace.is_some() {
                        let mut receipt = core::mem::take(&mut job.progress.record);
                        if receipt.step.is_none() {
                            let source = if inherited { "resume" } else { "advance" };
                            receipt.step = graphs.start(issued, budget, source);
                        }
                        let step = receipt.step.as_mut();
                        if let Some(step) = step {
                            step.waiting = waiting as u8;
                        }
                        transport::Frontier::label(&mut receipt, &job.progress);
                        job.progress.record = receipt;
                    }
                    if inherited {
                        if let Some(m) = &mut job.progress.metric {
                            m.inherited = true;
                        }
                    }
                    if trace.is_some() && job.progress.record.entered.is_none() {
                        job.progress.record.entered = Some(job.progress.cursor());
                    }
                    graphs.started(&mut job.progress);
                    job.progress.record.resumed = inherited;
                    job.progress.record.phase = if inherited { "resume" } else { "advance" };
                    #[cfg(feature = "observation-policy")]
                    {
                        job.progress.rail = detail.rail;
                    }
                    job.progress.capture_failed =
                        trace.as_ref().is_some_and(|t| t.wants_failed_read());
                    let (start, slack) = if !charged {
                        (entered_at, remaining)
                    } else {
                        (budget.elapsed_us(), budget.remaining_us())
                    };
                    let outcome = if probe_only {
                        crate::chart_atlas::finish_probe(
                            gray,
                            width,
                            height,
                            &job.state,
                            budget,
                            &mut job.progress,
                        )
                    } else {
                        crate::chart_atlas::advance_scheduled_chart(
                            #[cfg(feature = "observation-study")]
                            detail.study,
                            gray,
                            width,
                            height,
                            &job.state,
                            budget,
                            &mut job.progress,
                        )
                    };
                    let complete_probe = probe_only && !job.progress.pending_probe();
                    #[cfg(feature = "learned-lattice")]
                    if complete_probe {
                        if let Some(bid) = graphs
                            .refit
                            .as_mut()
                            .filter(|a| a.waiting && a.parent == job.progress.ordinal)
                        {
                            bid.update(&job.state, &job.progress.record, job.progress.alignable());
                        }
                    }
                    if let Some(t) = trace.as_deref_mut() {
                        use qristal_trace::DecisionStatus;
                        let mut record = job
                            .progress
                            .take_receipt(&job.state, start, slack, inherited);
                        record.status = match &outcome {
                            crate::chart_atlas::LatticeChartOutcome::Decoded(_) => {
                                DecisionStatus::Accepted
                            }
                            _ if complete_probe => DecisionStatus::NoResult,
                            _ if !job.progress.finished() => DecisionStatus::Interrupted,
                            _ => DecisionStatus::NoResult,
                        };
                        record.elapsed_us = budget.elapsed_us().saturating_sub(start);
                        if let Some(d) = &mut record.failed_read {
                            d.input
                                .map_points(|x, y| sensor_scale.map_l0_to_sensor(x, y));
                        }
                        transport::Frontier::finish(&mut record, budget);
                        t.on_lattice_decision(&record);
                    }
                    if !matches!(outcome, crate::chart_atlas::LatticeChartOutcome::Exhausted) {
                        if detail.geometry {
                            rings = Some(job.state.finder_rings.clone());
                        }
                        break 'reading outcome;
                    }
                    if complete_probe && job.progress.resumable() {
                        graphs.retain(job);
                    } else if job.progress.resumable() {
                        graphs.suspend(job);
                        remember(LatticeCheckpoint::Graph(graphs, coverage));
                        break 'reading outcome;
                    } else {
                        #[cfg(feature = "learned-lattice")]
                        graphs.retire(&job.progress);
                    }
                    if graphs.has_other() && !budget.can_afford_us(350) {
                        remember(LatticeCheckpoint::Graph(graphs, coverage));
                        break 'reading outcome;
                    }
                    charged = true;
                }
            }
        };
        let mut decoded = match chart {
            crate::chart_atlas::LatticeChartOutcome::Decoded(mut hit) => {
                use crate::chart_atlas::edge_fit;
                let mut edge_fit = None;
                let input = edge_fit::Input {
                    projective: false,
                    payload: &hit.payload,
                    soft_grid: &hit.soft_grid,
                    module_xy: &hit.module_xy,
                    sampling: hit.sampling,
                };
                if let Some(fit) = edge_fit::review_read(
                    gray,
                    width,
                    height,
                    input,
                    budget,
                    &mut review,
                    #[cfg(feature = "observation-study")]
                    detail.study,
                    #[cfg(feature = "observation-study")]
                    hit.stage_tag,
                ) {
                    if detail.geometry {
                        edge_fit = Some(fit.evidence(
                            hit.stage_tag,
                            hit.sampling,
                            sensor_centers(&hit.module_xy, sensor_scale),
                            &hit.soft_grid.llr,
                        ));
                    }
                    fit.commit(&mut hit);
                    budget.completed("register", "verified-edges", hit.module_xy.len() as u64);
                }
                let qr_size = hit.payload.version.matrix_size();
                let geom = make_geom(qr_size);
                let mut hom = task.best_hom.unwrap_or(PlanarHomography {
                    version: hit.payload.version,
                    geom,
                    img_to_rect: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    rect_to_img: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    source_quad: hit.corners_px,
                });
                hom.version = hit.payload.version;
                hom.geom = geom;
                hom.source_quad = hit.corners_px;
                // Decoding is already complete. This route never sampled a
                // rectified raster. Its coarse display controls are not an input.
                let mut details = build_mesh_hit_details(
                    hit.payload,
                    &hom,
                    (hit.soft_grid, None),
                    Vec::new(),
                    hit.control_grid_33x33,
                    0.0,
                    0.0,
                    None,
                    sensor_scale,
                    hit.stage_tag,
                );
                details.manifold.sampling = hit.sampling;
                if detail.geometry {
                    details.manifold.edge_fit = edge_fit;
                    details.manifold.module_centers = sensor_centers(&hit.module_xy, sensor_scale);
                    details.manifold.chart = hit.chart;
                    details.manifold.addresses = hit.addresses.map(|mut evidence| {
                        evidence.map_points(|x, y| sensor_scale.map_l0_to_sensor(x, y));
                        evidence
                    });
                }
                if resumable {
                    remember(LatticeCheckpoint::Measured {
                        n: qr_size,
                        xy: hit.module_xy,
                        review,
                        plane: None,
                    });
                }
                Some(details)
            }
            crate::chart_atlas::LatticeChartOutcome::SeedPde(mut seed) => {
                if !budget.can_afford_us(3_200) {
                    return None;
                }
                let ver = Version::from_matrix_size(seed.qr_size)?;
                let geom = make_geom(seed.qr_size);
                let missing_finders = !matches!(task.kind, HypothesisKind::ThreeFinder(_));
                let phase = surface::read(
                    gray,
                    width,
                    height,
                    geom,
                    surface::Seed::Mesh(&seed.control_grid_33x33),
                    6,
                    missing_finders,
                    crate::surface_field::coupled::Context {
                        chart: seed.coupling.as_mut(),
                        report: seed.chart.surface.as_mut(),
                        budget,
                    },
                )?;
                let mut hom = task.best_hom.unwrap_or(PlanarHomography {
                    version: ver,
                    geom,
                    img_to_rect: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    rect_to_img: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    source_quad: seed.corners_px,
                });
                hom.version = phase.payload.version;
                hom.geom = geom;
                hom.source_quad = seed.corners_px;
                let mut hit = build_mesh_hit_details(
                    phase.payload,
                    &hom,
                    phase.samples,
                    phase.pixels,
                    phase.coords,
                    0.0,
                    0.0,
                    None,
                    sensor_scale,
                    if seed
                        .chart
                        .surface
                        .as_ref()
                        .is_some_and(|s| s.phase_steps > 0)
                    {
                        "chart-joint-phase"
                    } else {
                        "chart-pde-handoff"
                    },
                );
                if detail.geometry {
                    hit.manifold.chart = Some(seed.chart);
                }
                Some(hit)
            }
            crate::chart_atlas::LatticeChartOutcome::Exhausted => None,
        };
        if let Some(d) = decoded.as_mut() {
            if let Some(rings) = rings {
                d.manifold.rings = rings
                    .into_iter()
                    .map(|mut r| {
                        for p in r.rings.iter_mut().flatten() {
                            (p[0], p[1]) = sensor_scale.map_l0_to_sensor(p[0], p[1]);
                        }
                        (r.role, r.rings)
                    })
                    .collect();
            }
            map_facets(&mut d.manifold.chart, |x, y| {
                sensor_scale.map_l0_to_sensor(x, y)
            });
        }
        decoded
    })();
    if let Some(t) = trace {
        t.on_handoff(&qristal_trace::Handoff {
            start_us: start,
            duration_us: budget.elapsed_us().saturating_sub(start),
            before,
            identity: disposition,
            after,
            result: hit.as_ref().map_or("miss", |h| h.symbol.channel),
        });
    }
    hit
}
