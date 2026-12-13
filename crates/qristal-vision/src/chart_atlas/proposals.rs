//! Fast address proposals shared by observation selection and graph continuation.
//! The caller owns the cursor. Optical samples never survive a camera frame.
use super::origin_choice::{self, Comparison, Support};
use super::{
    build_control_grid_33x33, dedup_addressed_corners, interpolate_with_dependencies,
    label_lattice_vertices, label_nearby_sizes, BudgetTracker, ChartProgress, LabeledLatticeSet,
    LatticeChartDecodeHit, LatticeRead, LatticeTransportState, Proposal, SampleGeometry, SoftGrid,
    View,
};

pub(super) enum Outcome {
    Decoded(LatticeChartDecodeHit),
    Exhausted,
    Continue(Option<LatticeRead>),
}

/// With widespread inconsistent edge jumps a cheap tree read rarely pays
/// for itself. Keep that tree intact as the base of the canonical solver.
pub(super) fn has_many_conflicts(state: &LatticeTransportState) -> bool {
    state.tree_conflicts > state.edges.len() / 8
}

/// Signed agreement of measured LLRs with *fixed* function modules.
/// No payload, format or error correction output enters the scheduling score.
pub(super) fn function_evidence(grid: &SoftGrid) -> (f32, f32) {
    let n = grid.size;
    let Some(ver) = qristal_codec::Version::from_matrix_size(n) else {
        return (0., 0.);
    };
    let (mut signal, mut mass) = (0., 0.);
    for (i, &v) in grid.llr.iter().enumerate() {
        if let Some(expected) = qristal_codec::tables::fixed_function_bit(ver, i / n, i % n) {
            mass += v.abs();
            signal += if expected == 0 { v } else { -v };
        }
    }
    (signal, mass)
}

fn retain_supported(labels: &mut LabeledLatticeSet, reliable: &[bool]) {
    // Preserve the origin estimated from the entire field. The subset
    // changes only the interpolation, without creating a second gauge.
    let mut len = 0;
    for i in 0..labels.vertex_ids.len() {
        let id = labels.vertex_ids[i];
        if reliable[id] {
            labels.vertex_ids[len] = id;
            labels.z_int[len] = labels.z_int[i];
            labels.p_px[len] = labels.p_px[i];
            len += 1;
        }
    }
    labels.vertex_ids.truncate(len);
    labels.z_int.truncate(len);
    labels.p_px.truncate(len);
}

/// A sparse interpolation plan may change even if the two dense plans
/// are identical. Reuse evidence of the dense plan to test its eligibility.
fn subset(
    labels: &LabeledLatticeSet,
    reliable: Option<&[bool]>,
    support: Support,
    budget: &BudgetTracker<'_>,
) -> Option<LabeledLatticeSet> {
    let mask = reliable?;
    let Support::Measured { signal, mass } = support else {
        return None;
    };
    if signal < 0.70 * mass || !budget.can_afford_us(2200) {
        return None;
    }
    let mut sub = labels.clone();
    retain_supported(&mut sub, mask);
    (sub.z_int.len() >= 24 && sub.z_int.len() != labels.z_int.len()).then_some(sub)
}

pub(super) fn receipt(
    state: &LatticeTransportState,
    labels: LabeledLatticeSet,
    anchored: bool,
    sparse: bool,
    resumed: bool,
    comparison: Comparison,
    read_us: u64,
    verify_us: u64,
    stencils: Vec<qristal_trace::InterpolationStencil>,
) -> Box<qristal_trace::AddressEvidence> {
    let corners = labels
        .vertex_ids
        .into_iter()
        .zip(labels.z_int)
        .zip(labels.p_px)
        .map(
            |((vertex, physical), source)| qristal_trace::AssignedCorner {
                vertex,
                component: state.component[vertex],
                physical,
                source,
            },
        )
        .collect();
    Box::new(qristal_trace::AddressEvidence {
        metric: None,
        anchor_frame: anchored,
        stencils,
        revision: None,
        registration: None,
        sparse,
        resumed,
        shifts: labels.component_shifts,
        corners,
        comparison: comparison.common.map(Support::score),
        common_tests: comparison.paired,
        comparison_us: comparison.cost_us,
        interrupted: comparison.interrupted,
        read_us,
        verify_us,
    })
}

pub(super) fn evaluate(
    gray: &[u8],
    width: usize,
    height: usize,
    state: &LatticeTransportState,
    budget: &BudgetTracker<'_>,
    progress: &mut ChartProgress,
    probing: bool,
) -> Outcome {
    use Outcome::{Decoded, Exhausted};
    // This local read can be reused within the call only. A resumed GICT
    // proposal samples the new image even for a stationary camera.
    let mut current_read = None;
    let mut plans: Vec<(SampleGeometry, Support)> = Vec::new();
    let mut current_support = Support::Missing;

    while (!probing && !progress.origin_queue.is_empty())
        || matches!(
            progress.next,
            Proposal::Rough
                | Proposal::Calibrated
                | Proposal::Geometric
                | Proposal::Relaxed
                | Proposal::Marginal
        )
    {
        if probing && progress.next >= Proposal::Relaxed {
            break;
        }
        let pending = !probing && !progress.origin_queue.is_empty();
        let rough = !pending && progress.next == Proposal::Rough;
        let calibrated = !pending && progress.next == Proposal::Calibrated;
        let geometric = !pending && progress.next == Proposal::Geometric;
        let marginal = !pending && progress.next == Proposal::Marginal;
        let secondary = match progress.plan {
            Some(plan) => plan.second,
            None => (progress.policy != Some(crate::LatticePolicy::Analytic)
                && has_many_conflicts(state))
            .then_some(crate::LatticePolicy::Analytic),
        };
        let joint = progress.policy.is_some_and(crate::LatticePolicy::adaptive)
            || secondary.is_some_and(crate::LatticePolicy::adaptive);
        if !pending && !rough && state.tree_conflicts == 0 && !(joint && (calibrated || marginal)) {
            if joint && progress.next == Proposal::Relaxed {
                progress.next = Proposal::Marginal;
                continue;
            }
            progress.next = Proposal::Reobserve;
            break;
        }
        if !budget.can_afford_us(if rough { 900 } else { 1800 }) {
            return Exhausted;
        }
        let mut next = if rough && progress.policy.is_some() {
            Proposal::Calibrated
        } else if probing && calibrated && secondary.is_some() && budget.can_afford_us(4_000) {
            Proposal::Geometric
        } else if rough || calibrated || geometric {
            Proposal::Relaxed
        } else if joint && !marginal && progress.calibrated.is_some() {
            Proposal::Marginal
        } else {
            Proposal::Reobserve
        };
        let policy = if calibrated {
            progress.policy.unwrap_or(crate::LatticePolicy::Native)
        } else if geometric {
            secondary.unwrap_or(crate::LatticePolicy::Analytic)
        } else {
            crate::LatticePolicy::Native
        };
        let tag = if marginal {
            "lattice-joint-marginal"
        } else if rough {
            progress.view.map_or("lattice-tree-rough", View::tree_tag)
        } else if calibrated || geometric {
            View::prior_tag(progress.view, policy, false)
        } else {
            "lattice-relaxed"
        };
        let solve_start = budget.elapsed_us();
        if !pending {
            let bit = if rough {
                1
            } else if marginal {
                32
            } else if geometric || calibrated {
                if policy.adaptive() {
                    8
                } else if policy == crate::LatticePolicy::Analytic {
                    2
                } else {
                    4
                }
            } else {
                16
            };
            progress.record.attempted |= bit;
        }
        let (addresses, reliable, anchor) = if rough || pending {
            (&state.tree_addresses[..], None, None)
        } else if marginal {
            let base = if secondary.is_some_and(crate::LatticePolicy::adaptive) {
                &mut progress.geometric
            } else {
                &mut progress.calibrated
            };
            let Some(field) = base.as_mut() else {
                progress.next = next;
                continue;
            };
            let Some(solution) = field.marginal(state, budget) else {
                return Exhausted;
            };
            if solution.is_empty() {
                progress.next = next;
                continue;
            }
            (solution, None, None)
        } else {
            let cache = if calibrated {
                &mut progress.calibrated
            } else if geometric {
                &mut progress.geometric
            } else {
                &mut progress.relaxed
            };
            if cache.is_none() {
                let anchors = progress
                    .view
                    .filter(|_| policy.calibrated())
                    .map(|v| v.prior(policy));
                use crate::lattice_transport::potential::{self, Outcome};
                match potential::solve(
                    state,
                    policy,
                    budget,
                    anchors,
                    &mut progress.potential,
                    tag,
                    &mut progress.record,
                ) {
                    Outcome::Ready(field) => *cache = Some(field),
                    Outcome::Interrupted => {
                        progress.record.solve_us += budget.elapsed_us().saturating_sub(solve_start);
                        return Exhausted;
                    }
                    Outcome::Inapplicable => {}
                }
            }
            let Some(field) = cache.as_ref() else {
                if !budget.can_afford_us(450) {
                    return Exhausted;
                }
                progress.next = next;
                continue;
            };
            (
                field.addresses.as_slice(),
                (!field.reliable.is_empty()).then_some(field.reliable.as_slice()),
                if probing { field.anchored(state) } else { None },
            )
        };
        budget.completed("addresses", tag, state.pts.len() as u64);
        let (mut labels, anchored, comparison, tag) =
            if let Some(p) = progress.origin_queue.front().filter(|_| pending) {
                (
                    p.labels.clone(),
                    p.from_anchor,
                    Comparison::default(),
                    p.tag,
                )
            } else if probing {
                let decision = origin_choice::select(
                    gray,
                    width,
                    height,
                    state,
                    anchor,
                    label_nearby_sizes(state, addresses),
                    tag,
                    budget,
                );
                if let Some(mut alt) = decision.second {
                    if !plans
                        .iter()
                        .any(|(g, _)| g.labels.same_assignment(&alt.labels))
                        && !progress
                            .geometry
                            .as_ref()
                            .is_some_and(|g| g.labels.same_assignment(&alt.labels))
                        && !progress
                            .origin_queue
                            .iter()
                            .any(|p| p.labels.same_assignment(&alt.labels))
                    {
                        alt.reliable = reliable.map(<[bool]>::to_vec);
                        alt.sparse_tag = View::prior_tag(progress.view, policy, true);
                        progress.origin_queue.push_back(alt);
                    }
                }
                (
                    decision.primary,
                    decision.anchored,
                    decision.comparison,
                    tag,
                )
            } else {
                (
                    label_lattice_vertices(state, addresses, state.rough_n),
                    false,
                    Comparison::default(),
                    tag,
                )
            };
        let solve_elapsed = budget.elapsed_us().saturating_sub(solve_start);
        progress.record.solve_us += solve_elapsed;
        if comparison.paired > 0 {
            let [a, b] = comparison.common.map(Support::score);
            if let Some((u, v)) = a.zip(b) {
                let gap = (u - v).abs();
                progress.record.origin_gap =
                    Some(progress.record.origin_gap.unwrap_or(0.).max(gap));
            }
        }
        if !pending {
            progress
                .origin_queue
                .retain(|p| !p.labels.same_assignment(&labels));
        }
        let reliable = if pending {
            progress
                .origin_queue
                .front()
                .and_then(|p| p.reliable.as_deref())
        } else {
            reliable
        };
        let n = labels.qr_size;
        let mut sparse = false;
        for attempt in 0..2 {
            debug_assert_eq!(sparse, attempt == 1);
            if rough && labels.z_int.len() < 28 {
                break;
            }
            let started = budget.elapsed_us();
            let earlier = || {
                plans.iter().map(|(p, s)| (p, *s)).chain(
                    progress
                        .geometry
                        .iter()
                        .filter(|_| current_read.is_some())
                        .map(|p| (p, current_support)),
                )
            };
            let seen = earlier()
                .find(|(p, _)| p.labels.same_assignment(&labels))
                .map(|(_, s)| s);
            let mut mesh = None;
            let seen = if seen.is_some() {
                seen
            } else {
                let (z, p, _) =
                    dedup_addressed_corners(&labels.z_int, &labels.p_px, &labels.vertex_ids, None);
                let mut stencils = Vec::new();
                let Some(xy) =
                    interpolate_with_dependencies(&z, &p, n, Some(budget), Some(&mut stencils))
                else {
                    if !budget.has_time_budget() {
                        return Exhausted;
                    }
                    break;
                };
                let prior = earlier()
                    .find(|(g, _)| g.n == n && g.xy == xy)
                    .map(|(_, s)| s);
                mesh = Some((z, xy, stencils));
                prior
            };
            if let Some(s) = seen {
                progress.record.aliases = progress.record.aliases.saturating_add(1);
                progress.record.read_us += budget.elapsed_us().saturating_sub(started);
                if let Support::Measured { signal, mass } = s {
                    next = next.after_measurement(signal, mass);
                }
                if !sparse && (probing || pending) {
                    if let Some(sub) = subset(&labels, reliable, s, budget) {
                        labels = sub;
                        sparse = true;
                        continue;
                    }
                }
                break;
            }
            let Some((z, xy, stencils)) = mesh else {
                break;
            };
            if !budget.can_afford_us(600) {
                if sparse {
                    break;
                }
                return Exhausted;
            }
            let read = LatticeRead::sample(gray, width, height, &xy, n);
            if !budget.can_afford_us(250) {
                if sparse {
                    break;
                }
                return Exhausted;
            }
            let (signal, mass) = function_evidence(&read.adaptive);
            if probing {
                if let Some(score) = Support::measured(signal, mass).score() {
                    progress.agreement = Some(progress.agreement.map_or(score, |v| v.max(score)));
                }
                next = next.after_measurement(signal, mass);
            }
            budget.completed("sample", tag, u64::from(sparse));
            let sampled = budget.elapsed_us();
            let deep = !(probing || pending) || (mass > 0. && signal >= 0.70 * mass);
            progress.record.observed_fraction = progress
                .record
                .observed_fraction
                .max(z.len() as f32 / ((n + 1) * (n + 1)) as f32);
            progress.record.read_us += sampled.saturating_sub(started);
            progress.record.reads = progress.record.reads.saturating_add(1);
            progress.record.support = progress.agreement;
            if deep && budget.can_afford_us(2400) {
                progress.record.deep = progress.record.deep.saturating_add(1);
            }
            let result = read.verify(budget, deep);
            budget.completed("verify", tag, 2 * u64::from(deep) + u64::from(sparse));
            let verify_us = budget.elapsed_us().saturating_sub(sampled);
            progress.record.verify_us += verify_us;
            if let Some((payload, soft_grid, sampling)) = result {
                let (control_grid_33x33, corners_px) = build_control_grid_33x33(&xy, n);
                return Decoded(LatticeChartDecodeHit {
                    sampling,
                    payload,
                    soft_grid,
                    module_xy: xy,
                    addresses: Some(receipt(
                        state,
                        labels,
                        anchored,
                        sparse,
                        pending,
                        comparison,
                        sampled.saturating_sub(started),
                        verify_us,
                        stencils,
                    )),
                    stage_tag: if sparse {
                        if pending {
                            progress.origin_queue[0].sparse_tag
                        } else {
                            View::prior_tag(progress.view, policy, true)
                        }
                    } else {
                        tag
                    },
                    corners_px,
                    control_grid_33x33,
                    facet_count: 1,
                    chart: None,
                });
            }
            let support = Support::measured(signal, mass);
            let sub = if !sparse && (probing || pending) {
                subset(&labels, reliable, support, budget)
            } else {
                None
            };
            let geometry = SampleGeometry {
                n,
                xy,
                corners: z,
                labels,
                anchored,
                sparse,
                stencils,
            };
            // Competing parents are scored on current-frame samples only.
            // Missing support loses to any measured score. A stale parent
            // cannot suppress a newly observed geometry.
            if current_read.is_some() && support.score() <= current_support.score() {
                plans.push((geometry, support));
            } else {
                if let Some(old) = progress.geometry.replace(geometry) {
                    if current_read.is_some() {
                        plans.push((old, current_support));
                    }
                }
                current_read = Some(read);
                current_support = support;
            }
            let Some(other) = sub else {
                break;
            };
            labels = other;
            sparse = true;
        }
        if pending {
            progress.origin_queue.pop_front();
            continue;
        }
        #[cfg(feature = "learned-lattice")]
        if probing && calibrated && progress.plan.is_some_and(|p| p.may_revisit) {
            if let (Some(plan), Some(view)) = (progress.plan.as_mut(), progress.view) {
                let peer = crate::lattice_transport::observation::decision::revisit(
                    view,
                    state,
                    policy,
                    budget.remaining_us(),
                    progress
                        .geometry
                        .as_ref()
                        .is_some_and(|x| super::pursuit::alignable(x.n)),
                    &mut progress.record,
                );
                // A real post-read outcome supersedes the initial portfolio.
                // Only one peer is scheduled. On return, a changed frame
                // cannot trigger a stale post-read decision.
                plan.second = peer;
                next = if peer.is_some() {
                    Proposal::Geometric
                } else {
                    Proposal::Relaxed
                };
            }
        }
        debug_assert!(next > progress.next);
        progress.next = next;
    }
    // All hypotheses share a single optical verification ledger. A
    // registration can only be proposed on a failed current-frame read.
    if probing {
        if let (Some(base), Some(read), Some(score)) =
            (&progress.geometry, &current_read, current_support.score())
        {
            #[cfg(feature = "learned-lattice")]
            let attempt = super::pursuit::Trial {
                gray,
                width,
                height,
                state,
                base,
                budget,
            };
            #[cfg(feature = "learned-lattice")]
            let eligible = {
                use crate::lattice_transport::observation::decision::metric_supported;
                let why = if !progress.pattern_refinement {
                    "disabled"
                } else if progress.project {
                    "terminal"
                } else if !metric_supported(state, &progress.record) {
                    "unsupported"
                } else if progress.record.phase != "metric"
                    && progress.record.previous_support.is_some_and(|p| score <= p)
                {
                    "lower-support"
                } else if !attempt.enabled() {
                    "insufficient-sites"
                } else {
                    "eligible"
                };
                if let Some(p) = &mut progress.record.route {
                    p.projection = why;
                }
                why == "eligible"
            };
            #[cfg(feature = "learned-lattice")]
            let reserve = if eligible {
                super::pursuit::reserve_for_peer(progress.peer, budget)
            } else {
                0
            };
            #[cfg(not(feature = "learned-lattice"))]
            let reserve = 0;
            let shared = budget.reserving(reserve);
            let job = super::registration::Trial {
                gray,
                width,
                height,
                state,
                budget: &shared,
                base,
                read,
                plans: &plans,
            };
            #[cfg(feature = "learned-lattice")]
            if progress.pattern_refinement
                && !progress.project
                && shared.can_afford_us(2200)
                && job.can_refine(score)
            {
                if let Some(hit) = job.landmarks(score, &mut progress.record) {
                    return Decoded(hit);
                }
            }
            #[cfg(feature = "learned-lattice")]
            if eligible {
                use super::pursuit::Outcome;
                if let Some(p) = &mut progress.record.route {
                    p.reserve_us = reserve;
                }
                // A proposal exists independently of whether the current
                // budget permits it. Projected with no fit is a valid PC.
                if !crate::lattice_transport::observation::decision::metric_first(
                    state,
                    &progress.record,
                    budget.remaining_us(),
                ) {
                    if let Some(p) = &mut progress.record.route {
                        p.projection = "time-gate";
                    }
                    progress.next = Proposal::Projected;
                    return Exhausted;
                }
                match attempt.run(
                    &mut progress.record,
                    true,
                    reserve,
                    &mut progress.projection,
                ) {
                    Outcome::Hit(hit) => return Decoded(hit),
                    Outcome::Interrupted | Outcome::Withheld => {
                        progress.next = Proposal::Projected;
                        return Exhausted;
                    }
                    Outcome::Finished => {}
                }
            }
            if score < 0.85 && shared.can_afford_us(2200) {
                if let Some(hit) = job.check(score, &mut progress.record) {
                    return Decoded(hit);
                }
            }
        }
    }
    #[cfg(feature = "learned-lattice")]
    if probing
        && (progress.project
            || progress.projection.is_some()
            || progress.next == Proposal::Projected)
        && progress.next <= Proposal::Relaxed
    {
        if let Some(base) = &progress.geometry {
            let attempt = super::pursuit::Trial {
                gray,
                width,
                height,
                state,
                base,
                budget,
            };
            if attempt.enabled() {
                use super::pursuit::Outcome;
                progress.next = Proposal::Projected;
                match attempt.run(
                    &mut progress.record,
                    !progress.project,
                    0,
                    &mut progress.projection,
                ) {
                    Outcome::Hit(hit) => return Decoded(hit),
                    Outcome::Interrupted | Outcome::Withheld => return Exhausted,
                    Outcome::Finished => {}
                }
            }
        }
        progress.next = Proposal::Relaxed;
    }
    Outcome::Continue(current_read)
}
