//! Acquire a view once. Metric siblings share its detected sites while
//! in this call. After a yield only registered geometry and decisions
//! survive. The verifier reads from the current optical plane.
use super::*;

fn choice_us(detail: RungContext<'_>, elapsed: u64, remaining: u64) -> u64 {
    detail.dispatch.map_or(remaining, |d| {
        d.offer.choice_us(elapsed, remaining, d.preparation_us)
    })
}

/// After two independent acquisition attempts, price the next
/// speculative pass together with repair on the retained graph. A
/// transferred reservation and a displaced first view take precedence.
/// Skipping the acquisition claims neither a scale nor a failed read.
fn repair_before_acquisition(
    incumbent_us: Option<u64>,
    candidate: View,
    remaining_us: u64,
) -> bool {
    let Some(probe_us) = incumbent_us else {
        return false;
    };
    // As for a same-scale reanchor, one probe per remaining family
    // (integer address repair, surface fit, optical read + verification).
    // A soft estimate, not a verifier grant or deadline guarantee.
    let reserve = probe_us.saturating_mul(3);
    remaining_us < reserve.saturating_add(candidate.admission_us().max(probe_us))
}

fn supported_repair(r: &qristal_trace::DecisionRecord) -> Option<u64> {
    // Use the same dispute boundary as metric remeasurement. A high
    // agreement alone cannot support an unfinished or unobserved read.
    (r.status == qristal_trace::DecisionStatus::NoResult
        && r.reads > 0
        && r.edges > 0
        && r.support.is_some_and(|v| v >= 0.70)
        && u64::from(r.disagreements) * 6 <= u64::from(r.edges))
    .then_some(r.elapsed_us)
}

/// Try complementary measurements before spending the remaining budget on
/// one graph's integer repair. A probe and its continuation share one graph.
/// Alternative views never inherit each other's labels or a previous read.
pub(super) fn observe_lattice_views<P: ParallelPool>(
    gray: &[u8],
    width: usize,
    height: usize,
    measured: anchors::Anchors,
    triple: Option<&ThreeFinderPose>,
    policy: LatticePolicy,
    detail: RungContext<'_>,
    budget: &BudgetTracker<'_>,
    pool: &P,
    checkpoint: &mut Option<LatticeCheckpoint>,
    sensor_scale: SensorScale,
    rings: &mut Option<Vec<crate::lattice_transport::FinderAnchorRings>>,
    sink: &mut Option<&mut dyn TraceSink>,
) -> Option<crate::chart_atlas::LatticeChartDecodeHit> {
    use qristal_trace::{DecisionRecord, DecisionStatus as Status};
    let mut coverage = match checkpoint.as_ref() {
        Some(LatticeCheckpoint::Observe(saved)) => *saved,
        _ => observation::Coverage::default(),
    };
    #[cfg(feature = "observation-study")]
    if triple.is_none() {
        if let Some(s) = detail.study {
            coverage.scales.window = s.settings.pair_window;
        }
    }
    let continuing = coverage.can_continue();
    #[cfg(feature = "learned-lattice")]
    let mut due: Option<observation::Peer> = None;
    let mut graphs = transport::Frontier::default();
    graphs.bind(detail.dispatch.copied());
    let issued = detail.dispatch.copied().filter(|_| sink.is_some());
    let capture = sink.as_deref().is_some_and(|t| t.wants_geometry());
    let metric_detail = sink.as_deref().is_some_and(|t| t.wants_metric_detail());
    let initial = budget.remaining_us();
    let reference = measured.order(triple, initial);
    #[cfg(feature = "learned-lattice")]
    let mut policy_state = triple
        .filter(|_| policy.adaptive())
        .map(|p| observation::decision::History::new(p, width, height));

    let mut attempts = 0;
    let mut count = 0;
    let mut repair_us = None;
    let mut conflict: Option<f32> = None;
    let mut origin: Option<f32> = None;
    let mut support: Option<f32> = None;
    let mut original: Option<View> = None;
    while attempts < 3 && graphs.capacity() && budget.has_time_budget() {
        let remaining = budget.remaining_us();
        let started = budget.elapsed_us();
        let choice = choice_us(detail, started, remaining);
        let mut record = DecisionRecord {
            step: graphs.start(issued, budget, "detector"),
            phase: "probe",
            start_us: started,
            previous_views: coverage.views,
            previous_probes: attempts,
            previous_graphs: count,
            previous_support: support,
            previous_conflict: conflict,
            previous_origin_gap: origin,
            remaining_us: remaining,
            ..Default::default()
        };
        #[cfg(feature = "learned-lattice")]
        let selection = policy_state
            .as_mut()
            .and_then(|h| h.acquisition(choice, &mut record));
        #[cfg(feature = "learned-lattice")]
        let priority = selection.as_ref().map(|s| s.view);
        #[cfg(not(feature = "learned-lattice"))]
        let priority: Option<View> = None;
        let ranked = if policy.adaptive() {
            measured.order(triple, choice)
        } else {
            reference
        };
        let priority = if continuing && attempts == 0 {
            coverage
                .reopening()
                .or_else(|| coverage.complement(|v| budget.can_afford_us(v.admission_us())))
                .or(priority)
        } else {
            priority
        };
        #[cfg(feature = "learned-lattice")]
        let requested_peer = due.take();
        #[cfg(feature = "learned-lattice")]
        let priority = requested_peer.map(|p| p.view).or(priority);
        let restored = original.take();
        let priority = restored.or(priority);
        let mut options = priority
            .into_iter()
            .chain(ranked)
            .chain(observation::VIEWS.into_iter().filter(|_| policy.adaptive()));
        let contest = restored.is_none() && graphs.has_work() && policy.adaptive();
        #[cfg(feature = "learned-lattice")]
        let contest = contest && requested_peer.is_none();
        let Some(view) = options.find(|v| {
            !coverage.includes(*v)
                && (!contest || choice >= v.admission_us())
                && (coverage.views == 0 || budget.can_afford_us(v.admission_us()))
        }) else {
            break;
        };
        if attempts >= 2
            && count > 1
            && contest
            && repair_before_acquisition(repair_us, view, choice)
        {
            break;
        }
        record.view = view.name();
        if record.requested.is_empty() {
            record.requested = "reference";
        }
        record.conditioned = priority.map_or("reference", View::name);
        #[cfg(feature = "learned-lattice")]
        if let Some(peer) = requested_peer {
            let route = record.route.get_or_insert_with(Default::default);
            route.scale_eighths = peer.eighths;
            if peer.view == view {
                route.transfer = "dispatch";
                record.conditioned = "reserved-compact";
            } else {
                route.transfer = "expired";
            }
        }
        let mut anchors = measured;
        if view == View::Refined {
            anchors.refine(gray, width, height);
        }
        let before = coverage;
        coverage.begin(view);
        attempts += 1;
        let filtered = crate::lattice_transport::prepare_lattice_sites(
            gray,
            width,
            height,
            anchors.measured(),
            budget,
            view.target(),
            &mut coverage.scales,
        );
        budget.completed("prepare", view.name(), 0);
        record.prepare_us = budget.elapsed_us().saturating_sub(started);
        let mut done = |budget: &BudgetTracker<'_>, status: Status, mut r: DecisionRecord| {
            r.status = if !budget.can_afford_us(350)
                && matches!(status, Status::NoResult | Status::Unavailable)
            {
                Status::Interrupted
            } else {
                status
            };
            budget.completed("observed", r.phase, u64::from(r.attempted));
            r.elapsed_us = budget.elapsed_us().saturating_sub(r.start_us);
            if let Some(trace) = sink.as_deref_mut() {
                transport::Frontier::finish(&mut r, budget);
                if let Some(chords) = &mut r.chords {
                    chords.map_points(|x, y| sensor_scale.map_l0_to_sensor(x, y));
                }
                trace.on_lattice_decision(&r);
            }
            r
        };
        let Some(filtered) = filtered else {
            let duplicate = coverage.scales.duplicate();
            let r = done(
                budget,
                if duplicate {
                    Status::Duplicate
                } else {
                    Status::Unavailable
                },
                record,
            );
            if r.status == Status::Interrupted && policy.adaptive() {
                coverage = before.interrupted(view).unwrap_or(coverage);
                break;
            }
            if duplicate && policy.adaptive() {
                attempts -= 1;
            }
            #[cfg(feature = "learned-lattice")]
            if !duplicate {
                if let Some(h) = policy_state.as_mut() {
                    h.complete(view, &r);
                }
            }
            let _ = r;
            continue;
        };
        if let Some(s) = record.step.as_mut() {
            s.scale_eighths = filtered.scale_eighths();
        }
        let detect = || filtered.detect(budget, pool, policy.adaptive());
        #[cfg(feature = "observation-study")]
        let observation = match detail
            .study
            .filter(|s| triple.is_none() && (s.settings.share || s.settings.record))
        {
            Some(s) => filtered.detect_pair(s, budget, pool, policy.adaptive()),
            None => detect(),
        };
        #[cfg(not(feature = "observation-study"))]
        let observation = detect();
        budget.completed("sites", view.name(), 0);
        record.sites_us = budget.elapsed_us().saturating_sub(started);
        let mut stalled = None;
        #[cfg(feature = "learned-lattice")]
        let mut phase = None;
        let no_sites = observation.is_err();
        let acquisition = observation.and_then(|points| {
            let basis = transport::Basis::choose(policy);
            let result = transport::Measurement::acquire(
                &filtered,
                &points,
                basis,
                budget,
                pool,
                policy,
                &mut record,
                metric_detail,
                &mut stalled,
            );
            #[cfg(feature = "learned-lattice")]
            if basis == transport::Basis::Phase
                && attempts == 1
                && !graphs.has_work()
                && matches!(
                    result,
                    Err(crate::lattice_transport::AcquisitionStop::Interrupted)
                )
            {
                phase = filtered.checkpoint(points);
                return Err(crate::lattice_transport::AcquisitionStop::Interrupted);
            }
            result.map(|m| (m, points))
        });
        if !no_sites {
            budget.completed("graph", view.name(), 0);
            record.graph_us = budget.elapsed_us().saturating_sub(started);
        }
        let (
            transport::Measurement {
                primary,
                mut parent,
            },
            points,
        ) = match acquisition {
            Ok(result) => result,
            Err(stop) => {
                let status = match stop {
                    crate::lattice_transport::AcquisitionStop::Interrupted => Status::Interrupted,
                    _ if no_sites => Status::NoSites,
                    _ => Status::NoGraph,
                };
                let r = done(budget, status, record);
                if r.status == Status::Interrupted {
                    #[cfg(feature = "learned-lattice")]
                    if let Some(stage) = phase {
                        graphs.phase = Some((stage, view, filtered.scale_eighths()));
                        break;
                    }
                    if policy.adaptive() {
                        coverage = before.interrupted(view).unwrap_or(coverage);
                    } else if !graphs.has_work() {
                        *checkpoint = Some(match stalled {
                            Some(sites) => LatticeCheckpoint::Sites(
                                sites,
                                filtered.scale_eighths(),
                                Some(view),
                                coverage,
                            ),
                            None => LatticeCheckpoint::Filtered(filtered, Some(view), coverage),
                        });
                    } else {
                        // The other graph owns the continuation. This cancelled
                        // sighting remains eligible in the next budget.
                        coverage = before;
                    }
                    break;
                }
                #[cfg(feature = "learned-lattice")]
                if let Some(h) = policy_state.as_mut() {
                    h.complete(view, &r);
                }
                continue;
            }
        };
        // A full buffer alone need not indicate a poor scale. Keep a
        // coherent graph's full probe. For a saturated, disputed graph,
        // reserve the displaced acquisition before fit and verification.
        #[cfg(feature = "learned-lattice")]
        let scoped;
        #[cfg(feature = "learned-lattice")]
        let budget = if let Some((backup, reserve)) = selection
            .filter(|s| before.views == 0 && s.view == view)
            .and_then(|s| {
                s.backup(
                    points.len(),
                    primary.state.tree_conflicts,
                    primary.state.edges.len(),
                )
            }) {
            original = Some(backup);
            scoped = budget.reserving(reserve);
            if let Some(step) = record.step.as_mut() {
                step.limit_us = scoped.limit_elapsed_us();
            }
            &scoped
        } else {
            budget
        };
        #[cfg(feature = "learned-lattice")]
        let sibling = (attempts == 1 && policy.adaptive()).then_some(points);
        #[cfg(not(feature = "learned-lattice"))]
        drop(points);
        let mut job = primary;
        let mut fallback = false;
        let mut predecessor = 0;
        loop {
            let GraphCheckpoint {
                state: graph,
                mut progress,
            } = job;
            transport::describe(&graph, &mut record);
            graphs.stamp(&mut progress);
            progress.scale_eighths = filtered.scale_eighths();
            progress.predecessor = predecessor;
            transport::Frontier::label(&mut record, &progress);
            predecessor = progress.ordinal;
            if fallback {
                progress.plan = Some(transport::fallback(&graph));
            } else {
                #[cfg(feature = "learned-lattice")]
                if let Some(h) = policy_state.as_mut() {
                    progress.plan = h.addresses(view, budget.remaining_us(), &graph, &mut record);
                }
            }
            record.entered = Some(progress.cursor());
            #[cfg(feature = "learned-lattice")]
            transport::offer(
                &mut progress,
                &mut record,
                coverage,
                attempts,
                (width, height),
                measured.measured(),
            );
            progress.record = record;
            let hit = crate::chart_atlas::probe_view(
                gray,
                width,
                height,
                &graph,
                budget,
                &mut progress,
                view,
            );
            let status = if hit.is_some() {
                Status::Accepted
            } else if progress.probe_incomplete() {
                Status::Interrupted
            } else {
                Status::NoResult
            };
            progress.record.exited = Some(progress.cursor());
            #[cfg(feature = "learned-lattice")]
            {
                due = transport::release(&mut progress, budget, hit.is_some());
                let projected = progress.projection_pending();
                if let Some(route) = &mut progress.record.route {
                    route.continuation = if hit.is_some() {
                        "verified"
                    } else if projected {
                        "projection"
                    } else if status == Status::Interrupted {
                        "address"
                    } else {
                        "advance"
                    };
                }
            }
            #[cfg(feature = "learned-lattice")]
            let alternate = if sibling.is_some() && !fallback && hit.is_none() {
                use crate::lattice_transport::observation::decision::Admission;
                let offer = policy_state.as_ref().and_then(|history| {
                    history.refit(
                        view,
                        filtered.scale_eighths(),
                        progress.ordinal,
                        status == Status::Interrupted,
                        progress.alignable(),
                        &graph,
                        &progress.record,
                    )
                });
                offer.and_then(|mut bid| {
                    let (action, forecast) = bid.admit(choice_us(
                        detail,
                        budget.elapsed_us(),
                        budget.remaining_us(),
                    ));
                    if let Some(metric) = &mut progress.record.metric {
                        metric.forecast = forecast;
                    }
                    let route = progress.record.route.get_or_insert_with(Default::default);
                    match action {
                        Admission::Open(mode) => {
                            route.refit = "open";
                            bid.selected(mode);
                            Some((mode, bid))
                        }
                        Admission::Held => {
                            route.refit = if bid.waiting { "after-probe" } else { "held" };
                            graphs.refit = Some(bid);
                            None
                        }
                        Admission::Declined => {
                            route.refit = "declined";
                            None
                        }
                    }
                })
            } else {
                None
            };
            let r = done(budget, status, core::mem::take(&mut progress.record));
            if hit.is_some() {
                if capture {
                    *rings = Some(graph.finder_rings.clone());
                }
                return hit;
            }
            #[cfg(feature = "learned-lattice")]
            if !fallback && r.status != Status::Interrupted {
                if let Some(h) = policy_state.as_mut() {
                    h.complete(view, &r);
                }
            }
            count += 1;
            let c = r.disagreements as f32 / (r.edges.max(1) as f32);
            conflict = Some(conflict.map_or(c, |v| v.min(c)));
            if let Some(v) = r.origin_gap {
                origin = Some(origin.map_or(v, |x| x.max(v)));
            }
            if let Some(s) = r.support {
                support = Some(support.map_or(s, |x| x.max(s)));
            }
            let pending = progress.pending_probe();
            if graphs.retain(Box::new(GraphCheckpoint {
                state: graph,
                progress,
            })) {
                // A new owner always invalidates the old estimate. A
                // same-sites refit does not measure acquisition cost.
                repair_us = if fallback { None } else { supported_repair(&r) };
            }
            let next = |phase| DecisionRecord {
                step: graphs
                    .start(
                        issued,
                        budget,
                        if phase == "parent" { "prior" } else { "shared" },
                    )
                    .map(|mut s| {
                        s.predecessor = predecessor;
                        s.scale_eighths = filtered.scale_eighths();
                        s
                    }),
                phase,
                view: view.name(),
                start_us: budget.elapsed_us(),
                remaining_us: budget.remaining_us(),
                previous_views: coverage.views,
                previous_probes: attempts,
                previous_graphs: count,
                previous_support: support,
                previous_conflict: conflict,
                previous_origin_gap: origin,
                ..Default::default()
            };
            if let Some(price) = parent.as_ref().and_then(transport::parent_price) {
                let state = parent.take().expect("priced graph");
                if pending || !budget.can_afford_us(price) {
                    // The retained parent owns its observed points, independent
                    // of the reciprocal child's pose and numerical cursor.
                    let mut progress = crate::chart_atlas::ChartProgress::with_policy(policy);
                    progress.plan = Some(transport::fallback(&state));
                    progress.predecessor = predecessor;
                    progress.scale_eighths = filtered.scale_eighths();
                    crate::chart_atlas::prepare_probe(&state, &mut progress, view);
                    graphs.retain(Box::new(GraphCheckpoint { state, progress }));
                    break;
                }
                record = next("parent");
                record.metric = r.metric.map(|m| qristal_trace::MetricDecision {
                    outcome: "retry",
                    used: false,
                    alternative: true,
                    cost_us: 0,
                    forecast: None,
                    ..m
                });
                job = GraphCheckpoint {
                    state,
                    progress: crate::chart_atlas::ChartProgress::with_policy(policy),
                };
                fallback = true;
                continue;
            }
            if pending {
                break;
            }
            #[cfg(feature = "learned-lattice")]
            if let Some(((mode, bid), points)) = alternate.zip(sibling.as_ref()) {
                record = next("metric");
                record.requested = mode.name();
                record.conditioned = match mode {
                    observation::decision::Remeasure::Reserved => "reserved-reciprocal",
                    _ => mode.name(),
                };
                let result = transport::Measurement::acquire(
                    &filtered,
                    points,
                    transport::Basis::Refit(mode),
                    budget,
                    pool,
                    LatticePolicy::Analytic,
                    &mut record,
                    metric_detail,
                    &mut None,
                );
                budget.completed("metric", view.name(), u64::from(mode as u8));
                record.graph_us = budget.elapsed_us().saturating_sub(record.start_us);
                if let Some(m) = &mut record.metric {
                    m.cost_us = record.graph_us;
                }
                match result {
                    Ok(other) => {
                        job = other.primary;
                        fallback = true;
                        continue;
                    }
                    Err(stop) => {
                        if matches!(stop, crate::lattice_transport::AcquisitionStop::Interrupted) {
                            graphs.refit = Some(bid);
                            record.route.get_or_insert_with(Default::default).refit = "held";
                        }
                        let status = match stop {
                            crate::lattice_transport::AcquisitionStop::Interrupted => {
                                Status::Interrupted
                            }
                            _ => Status::NoGraph,
                        };
                        done(budget, status, record);
                    }
                }
            }
            break;
        }
        // A partially completed projection owns the continuation.
        // Do not let a later, cheaper view evict that cursor.
        #[cfg(feature = "learned-lattice")]
        if due.is_none() && original.is_none() && graphs.paused() > 0 {
            break;
        }
    }
    if graphs.has_work() {
        *checkpoint = Some(LatticeCheckpoint::Graph(graphs, coverage));
    } else if coverage.reopening().is_some() && attempts > 0 {
        *checkpoint = Some(LatticeCheckpoint::Observe(coverage));
    } else if continuing && matches!(checkpoint, Some(LatticeCheckpoint::Observe(_))) {
        // No fresh measurement could start with the remaining time.
        *checkpoint = if attempts == 0 {
            coverage.defer().map(LatticeCheckpoint::Observe)
        } else {
            None
        };
    }
    None
}

/// A new exposure contributes a fresh optical read under the registered
/// three-finder pose. This routine runs only after the normal identity tests.
#[cfg(feature = "learned-lattice")]
pub(super) fn resume_metric<P: ParallelPool>(
    gray: &[u8],
    (width, height): (usize, usize),
    kind: &HypothesisKind,
    budget: &BudgetTracker<'_>,
    pool: &P,
    graphs: &mut transport::Frontier,
    sensor_scale: SensorScale,
    sink: &mut Option<&mut dyn TraceSink>,
    detail: RungContext<'_>,
) -> Option<(
    crate::chart_atlas::LatticeChartDecodeHit,
    Option<Vec<crate::lattice_transport::FinderAnchorRings>>,
)> {
    use qristal_trace::{DecisionRecord, DecisionStatus as Status};
    let HypothesisKind::ThreeFinder(pose) = kind else {
        return None;
    };
    let request = graphs.refit.as_ref()?;
    if !request.eligible()
        || !budget.can_afford_us(request.floor().max(request.view.admission_us()))
    {
        return None;
    }
    use crate::lattice_transport::observation::decision::Admission;
    let (decision, forecast) = request.admit(choice_us(
        detail,
        budget.elapsed_us(),
        budget.remaining_us(),
    ));
    if matches!(decision, Admission::Held) {
        return None;
    }
    let mut bid = graphs.refit.take()?;
    let mut record = DecisionRecord {
        step: graphs
            .start(
                detail.dispatch.copied().filter(|_| sink.is_some()),
                budget,
                "remeasure",
            )
            .map(|mut s| {
                s.predecessor = bid.parent;
                s
            }),
        start_us: budget.elapsed_us(),
        remaining_us: budget.remaining_us(),
        ..Default::default()
    };
    let metric_detail = sink.as_deref().is_some_and(|s| s.wants_metric_detail());
    let result = transport::refresh(
        &mut bid,
        decision,
        forecast,
        gray,
        width,
        height,
        pose,
        budget,
        pool,
        metric_detail,
        &mut record,
    );
    let mut winner = None;
    let status = match result {
        Err(crate::lattice_transport::AcquisitionStop::Interrupted) => {
            if bid.retain_after_yield() {
                graphs.refit = Some(bid);
                record.route.get_or_insert_with(Default::default).refit = "retry";
            } else {
                record.route.get_or_insert_with(Default::default).refit = "expired";
            }
            Status::Interrupted
        }
        Err(_) => Status::NoGraph,
        Ok(None) => Status::Unavailable,
        Ok(Some(mut job)) => {
            transport::describe(&job.state, &mut record);
            graphs.stamp(&mut job.progress);
            job.progress.predecessor = bid.parent;
            job.progress.scale_eighths = bid.scale;
            transport::Frontier::label(&mut record, &job.progress);
            record.entered = Some(job.progress.cursor());
            record.route.get_or_insert_with(Default::default).refit = "resampled";
            job.progress.record = record;
            let hit = crate::chart_atlas::probe_view(
                gray,
                width,
                height,
                &job.state,
                budget,
                &mut job.progress,
                bid.view,
            );
            record = core::mem::take(&mut job.progress.record);
            record.exited = Some(job.progress.cursor());
            if let Some(hit) = hit {
                winner = Some((hit, detail.geometry.then_some(job.state.finder_rings)));
                Status::Accepted
            } else {
                let status = if job.progress.pending_probe() {
                    Status::Interrupted
                } else {
                    Status::NoResult
                };
                graphs.retain(Box::new(job));
                status
            }
        }
    };
    record.status = status;
    budget.completed("observed", record.phase, u64::from(record.attempted));
    record.elapsed_us = budget.elapsed_us().saturating_sub(record.start_us);
    if let Some(s) = sink.as_deref_mut() {
        transport::Frontier::finish(&mut record, budget);
        if let Some(c) = &mut record.chords {
            c.map_points(|x, y| sensor_scale.map_l0_to_sensor(x, y));
        }
        s.on_lattice_decision(&record);
    }
    winner
}

#[cfg(test)]
mod repair_tests {
    use super::*;

    #[test]
    fn a_new_scale_and_a_reanchor_compete_for_the_same_remaining_time() {
        use View::*;
        for (candidate, threshold) in [
            (Native, 24000),
            (Refined, 24000),
            (Compact, 24500),
            (Medium, 27000),
            (Detail, 27000),
        ] {
            assert!(repair_before_acquisition(
                Some(6000),
                candidate,
                threshold - 1
            ));
            assert!(!repair_before_acquisition(Some(6000), candidate, threshold));
            assert!(!repair_before_acquisition(None, candidate, 0));
        }
        assert!(!repair_before_acquisition(Some(2000), Native, 26000));
    }

    #[test]
    fn only_a_supported_completed_read_can_defer_an_independent_observation() {
        use qristal_trace::{DecisionRecord, DecisionStatus as Status};
        let mut r = DecisionRecord {
            status: Status::Interrupted,
            reads: 1,
            edges: 60,
            disagreements: 10,
            elapsed_us: 2400,
            support: Some(0.70),
            ..Default::default()
        };
        assert_eq!(supported_repair(&r), None);
        r.status = Status::NoResult;
        assert_eq!(supported_repair(&r), Some(2400));
        r.disagreements += 1;
        assert_eq!(supported_repair(&r), None);
        r.disagreements = 0;
        r.reads = 0;
        assert_eq!(supported_repair(&r), None);
        r.reads = 1;
        r.support = None;
        assert_eq!(supported_repair(&r), None);
    }
}
