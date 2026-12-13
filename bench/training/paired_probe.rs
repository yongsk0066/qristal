//! Runs inside a disposable instrumented vision checkout. No answers
//! enter a graph. Each solver has a fresh verification ledger. Report
//! verifier bytes only to the local scorer, never to a policy feature.
use super::*;
use crate::geometry::ThreeFinderPose;
use crate::lattice_transport::{self as transport, observation::ObservedScales};
use crate::LatticePolicy as Policy;
use qristal_hal::{BudgetPolicy, FixedClock, ParallelPool};
use std::{fmt::Write, time::Instant};
type Point = [f64; 2];

fn us(t: Instant) -> u64 {
    t.elapsed().as_nanos().div_ceil(1000) as u64
}
fn fingerprint(points: &[Point]) -> u64 {
    points
        .iter()
        .flatten()
        .fold(14695981039346656037u64, |h, p| {
            (h ^ p.to_bits()).wrapping_mul(1099511628211)
        })
}

fn isolated(
    gray: &[u8],
    width: usize,
    height: usize,
    mut labels: LabeledLatticeSet,
    name: &str,
    anchor: bool,
    mask: Option<&[bool]>,
    results: &mut String,
) {
    let n = labels.qr_size;
    let clock = FixedClock(0);
    for sparse in [false, true] {
        let timer = Instant::now();
        if sparse {
            let Some(ok) = mask else {
                break;
            };
            let before = labels.z_int.len();
            proposals::retain_supported(&mut labels, ok);
            if labels.z_int.len() < 24 || labels.z_int.len() == before {
                break;
            }
        }
        let rows = labels.vertex_ids.len();
        let (z, p, _) =
            dedup_addressed_corners(&labels.z_int, &labels.p_px, &labels.vertex_ids, None);
        let mut stencils = Vec::new();
        let Some(xy) = interpolate_with_dependencies(&z, &p, n, None, Some(&mut stencils)) else {
            writeln!(
                results,
                "EMPTY {name} {} {n} {rows} {}",
                sparse as u8,
                us(timer)
            )
            .unwrap();
            continue;
        };
        let read = LatticeRead::sample(gray, width, height, &xy, n);
        let (signal, mass) = proposals::function_evidence(&read.adaptive);
        let sampling = us(timer);
        let verify = |allow| {
            let b = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
            let t = Instant::now();
            let dec = read.verify(&b, allow);
            let cost = us(t);
            let encoded = dec.map_or("-".to_owned(), |d| {
                let mut hex = String::from("x");
                for u in &d.0.raw_bytes {
                    write!(hex, "{u:02x}").unwrap();
                }
                hex
            });
            (cost, encoded)
        };
        let (fast, short) = verify(false);
        let (deep, full) = verify(true);
        writeln!(results,"READ {name} {} {} {n} {rows} {} {signal} {mass} {sampling} {fast} {deep} {short} {full} {:016x} {}",anchor as u8,sparse as u8,labels.vote_support,fingerprint(&xy),z.len()).unwrap();
    }
}

fn one(
    gray: &[u8],
    width: usize,
    height: usize,
    state: &LatticeTransportState,
    view: View,
    budget: &BudgetTracker<'_>,
    results: &mut String,
) {
    let start = Instant::now();
    let base = label_nearby_sizes(state, &state.tree_addresses);
    writeln!(results, "SOLVE T {} 0 0 0 0 0", us(start)).unwrap();
    isolated(gray, width, height, base, "T", false, None, results);
    for (action, policy, anchor) in [
        ("A", Policy::Analytic, Policy::Analytic),
        ("L", Policy::Learned, Policy::Learned),
        ("J", Policy::Adaptive, Policy::Adaptive),
    ] {
        let start = Instant::now();
        let anchors = anchor.calibrated().then(|| view.prior(anchor));
        // Use the same iterative solver as an uninterrupted live probe.
        // No cached iterate or verification charge can cross interventions.
        use transport::potential::{self, Outcome};
        let Outcome::Ready(field) = potential::solve(
            state,
            policy,
            budget,
            anchors,
            &mut None,
            action,
            &mut Default::default(),
        ) else {
            writeln!(results, "SKIP {action} {}", us(start)).unwrap();
            continue;
        };
        let decision = origin_choice::select(
            gray,
            width,
            height,
            state,
            field.anchored(state),
            label_nearby_sizes(state, &field.addresses),
            "control",
            budget,
        );
        let solve = us(start);
        let [a, b] = decision.comparison.common.map(|x| x.score().unwrap_or(-2.));
        writeln!(
            results,
            "SOLVE {action} {solve} {} {a} {b} {} {}",
            decision.comparison.paired,
            decision.anchored as u8,
            decision.second.is_some() as u8
        )
        .unwrap();
        let ok = (!field.reliable.is_empty()).then_some(field.reliable.as_slice());
        isolated(
            gray,
            width,
            height,
            decision.primary,
            action,
            decision.anchored,
            ok,
            results,
        );
        if let Some(other) = decision.second {
            isolated(
                gray,
                width,
                height,
                other.labels,
                &action.to_lowercase(),
                other.from_anchor,
                ok,
                results,
            );
        }
    }
}

pub(crate) fn intervene<P: ParallelPool>(
    gray: &[u8],
    width: usize,
    height: usize,
    pose: &ThreeFinderPose,
    pool: &P,
) {
    use View::*;
    let mut results = String::new();
    let clock = FixedClock(0);
    let b = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
    write!(
        results,
        "ENTRY {width} {height} {} {}",
        pose.est_version.0, pose.avg_finder_px
    )
    .unwrap();
    for f in [pose.tl, pose.tr, pose.bl] {
        write!(
            results,
            " {} {} {} {} {} {}",
            f.cx,
            f.cy,
            f.size,
            f.score,
            f.corners.is_some() as u8,
            f.run_confirmed as u8
        )
        .unwrap();
    }
    writeln!(results).unwrap();
    let mut order = [
        ("N", Native),
        ("C", Compact),
        ("R", Refined),
        ("M", Medium),
        ("D", Detail),
    ];
    // Alternate solver order, rotate the view list without using labels.
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let turn = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    order.rotate_left(turn % 5);
    for (j, (name, view)) in order.into_iter().enumerate() {
        let mut a = [(0, pose.tl), (1, pose.tr), (2, pose.bl)];
        let t = Instant::now();
        let mut tried = ObservedScales::default();
        if view == Refined {
            for (_, finder) in &mut a {
                *finder =
                    crate::arena_pyramid::refine_coarse_finder_on_l0(*finder, gray, width, height);
            }
        }
        let Some(roi) = transport::prepare_lattice_sites(
            gray,
            width,
            height,
            &a,
            &b,
            view.target(),
            &mut tried,
        ) else {
            writeln!(results, "ALL MISS {name} {} 1", us(t)).unwrap();
            continue;
        };
        let prep = us(t);
        let Ok(detected) = roi.detect(&b, pool, Policy::Adaptive.adaptive()) else {
            writeln!(results, "ALL MISS {name} {} 2", us(t)).unwrap();
            continue;
        };
        // Both acquisition orders use the same corner indices. Alternate
        // the ordering independently of the hidden label. The clock for
        // each branch excludes work done only for its sibling.
        let obs = us(t);
        let phase = || {
            let stamp = Instant::now();
            let d = roi
                .phase_graph(&detected, &b, pool, false)
                .ok()
                .map(|h| h.graph);
            (d, obs + us(stamp))
        };
        let spatial = || {
            let stamp = Instant::now();
            let mut sites = roi.complete(&detected, &b, pool).unwrap();
            let g = sites.fit_transport(&b, pool).ok();
            let base = obs + us(stamp);
            let q = g
                .as_ref()
                .and_then(|g| roi.reciprocal(g, &detected.sensor, &b, pool, false).ok())
                .map(|h| h.graph);
            let total = if g.is_some() { obs + us(stamp) } else { base };
            ((g, base), (q, total))
        };
        let ((base, conditioned), direct) = if (j + turn) % 2 == 0 {
            (spatial(), phase())
        } else {
            let d = phase();
            (spatial(), d)
        };
        if direct.0.is_some() {
            // D paid for the peaks, corner indices and unshifted edge
            // grid. Charge Q only for its new work. Reusing the solve
            // ledger is sound only when EVERY solver input agrees.
            let stamp = Instant::now();
            let refit = roi.refit_phase(&detected, &b, pool, false).ok();
            let cost = us(stamp);
            match (&conditioned.0, refit) {
                (None, None) => (),
                (Some(orig), Some(after)) => {
                    let g = after.graph;
                    assert_eq!(orig.pts, g.pts);
                    assert_eq!(orig.z_norm, g.z_norm);
                    assert_eq!(orig.local_frames, g.local_frames);
                    assert_eq!(orig.edges, g.edges);
                    assert_eq!(orig.component, g.component);
                    assert_eq!(orig.tree_addresses, g.tree_addresses);
                    assert_eq!(orig.tree_conflicts, g.tree_conflicts);
                    assert_eq!(orig.basis, g.basis);
                    assert_eq!(orig.tl_center, g.tl_center);
                    assert_eq!(orig.pitch_px, g.pitch_px);
                    assert_eq!(orig.rough_n, g.rough_n);
                    assert!(orig
                        .finder_rings
                        .iter()
                        .map(|f| (f.role, f.rings))
                        .eq(g.finder_rings.iter().map(|f| (f.role, f.rings))));
                }
                _ => panic!("Refit changed the observable graph set, collect a fourth ledger"),
            }
            writeln!(results, "REFIT {name} {cost}").unwrap();
        }
        let mut jobs = [("B", base), ("Q", conditioned), ("D", direct)];
        jobs.rotate_left((j + turn) % 3);
        for (key, (other, elapsed)) in jobs {
            let Some(h) = other.as_ref() else {
                writeln!(results, "{key} MISS {name} {elapsed} 3").unwrap();
                continue;
            };
            assert_eq!(h.pts.len(), detected.len());
            writeln!(
                results,
                "{key} GRAPH {name} {elapsed} {} {} {} {} {} {} {:016x} {prep} {obs}",
                h.rough_n,
                h.pitch_px,
                h.pts.len(),
                h.edges.len(),
                h.tree_conflicts,
                h.component
                    .iter()
                    .enumerate()
                    .filter(|(i, j)| *i == **j)
                    .count(),
                fingerprint(&h.pts)
            )
            .unwrap();
            one(gray, width, height, h, view, &b, &mut results);
        }
    }
    eprint!("{results}");
}
