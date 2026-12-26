use super::*;

use qristal_hal::{BudgetPolicy, FixedClock};

fn plane() -> Map {
    Map {
        n: 33,
        count: 0,
        center: [150., 160.],
        scale: 180.,
        lines: [[0.; 3]; 3],
        coef: [
            [1., 0.1, 0.14],
            [-0.02, 1., -0.08],
            [0., 0., 1.],
            [0.; 3],
            [0.; 3],
            [0.; 3],
        ],
    }
}
fn seed() -> Map {
    plane()
        .append([1., 0., -0.07], [-0.1, 0.03, 0.08])
        .append([0., 1., 0.04], [0.015, -0.06, 0.04])
}
fn apply(h: [f64; 9], [u, v]: Point) -> Point {
    let w = h[6] * u + h[7] * v + h[8];
    [
        (h[0] * u + h[1] * v + h[2]) / w,
        (h[3] * u + h[4] * v + h[5]) / w,
    ]
}
fn close(p: Point, q: Point, eps: f64) {
    assert!((p[0] - q[0]).hypot(p[1] - q[1]) <= eps, "{p:?} {q:?}");
}

#[test]
fn crease_basis_glues_and_reports_incidence_and_conditional_rank() {
    let m = seed().append([0.6, 0.8, -0.17], [0.02, 0.01, 0.035]);
    let shape = geometry::Shape::new(&m).unwrap();
    assert_eq!(shape.count(), 7);
    assert_eq!(shape.edges.len(), 9);
    let mut labels = LabeledLatticeSet {
        qr_size: m.n,
        vote_support: 0,
        z_int: Vec::new(),
        p_px: Vec::new(),
        vertex_ids: Vec::new(),
        component_shifts: Vec::new(),
    };
    for x in (0..=33).step_by(3) {
        for y in (0..=33).step_by(3) {
            let p = [x as f64, y as f64];
            let target = m.point(p).unwrap().0;
            close(target, apply(m.transform(m.face(p)), p), 1e-9);
            labels.z_int.push([x, y]);
            labels.p_px.push(target);
        }
    }
    let source = Branch {
        labels: &labels,
        votes: false,
        pins: None,
        initial: seed(),
        model: seed(),
        refinements: 0,
        cost: 0.,
        corner_steps: 0,
    };
    let chart = shape.evidence(&m, &source, 2).unwrap();
    assert_eq!(
        (chart.cycle_rank, chart.geometry_dof, chart.observation_rank),
        (18, 17, 17)
    );
    let stats = chart.surface.unwrap();
    let facets = chart.facets.unwrap();
    assert_eq!(stats.incidence.len(), 3);
    assert_eq!(stats.incidence_edges.len(), 3);
    for (&x, edges) in stats.incidence.iter().zip(&stats.incidence_edges) {
        assert_eq!(edges.len(), 4);
        for &i in edges {
            let [a, b, _] = shape.edges[i];
            close(
                apply(facets.transforms[a], x),
                apply(facets.transforms[b], x),
                1e-9,
            );
        }
    }
    let mut deficient = labels.clone();
    deficient.z_int.fill([0, 0]);
    let low = Branch {
        labels: &deficient,
        ..source
    };
    assert_eq!(shape.evidence(&m, &low, 0).unwrap().observation_rank, 2);
}

#[test]
fn reject_poles_foldovers_and_line_pencils() {
    assert!(geometry::Shape::new(&seed()).is_some());
    let mut pole = plane();
    pole.coef[0][2] = 2.1;
    assert!(geometry::Shape::new(&pole).is_none());
    let folded = plane().append([1., 0., 0.], [-1.5, 0., 0.]);
    assert!(geometry::Shape::new(&folded).is_none());
    // Three full lines through the same point cannot be counted as
    // three independent regular crossings.
    let pencil = plane()
        .append([1., 0., 0.], [0.; 3])
        .append([0., 1., 0.], [0.; 3])
        .append([0.6, 0.8, 0.], [0.; 3]);
    assert!(geometry::Shape::new(&pencil).is_none());
}

#[test]
fn pinning_moves_centers_without_changing_lines_or_denominators() {
    let m = seed();
    let points = [[3.5, 3.5], [29.5, 3.5], [3.5, 29.5]];
    let mut a = core::array::from_fn::<_, 3, _>(|i| (i as u8, m.point(points[i]).unwrap().0));
    a[1].1[0] += 4.;
    let (updated, _) = m.pin(&a, 2.).unwrap();
    let residual = |q: Map| {
        points
            .iter()
            .zip(a)
            .map(|(&z, (_, p))| {
                let d = q.point(z).unwrap().0;
                (p[0] - d[0]).powi(2) + (p[1] - d[1]).powi(2)
            })
            .sum::<f64>()
    };
    assert!(residual(updated) < residual(m) * 0.1);
    assert_eq!(updated.lines, m.lines);
    assert_eq!(updated.coef.map(|x| x[2]), m.coef.map(|x| x[2]));
    assert!(m.pin(&a[..2], 2.).is_none());
    a[1].0 = 0;
    assert!(m.pin(&a, 2.).is_none());
    a[1] = (1, [f64::NAN, 0.]);
    assert!(m.pin(&a, 2.).is_none());
}

#[test]
fn normalized_jacobian_matches_centered_differences_off_seams() {
    let m = seed().append([0.6, 0.8, -0.17], [0.02, 0.01, 0.035]);
    for z in [[27., 29.], [10., 12.], [29., 6.]] {
        let p = m.local(z);
        let b = m.basis(p);
        let (q, w) = m.eval(&b).unwrap();
        let analytic = m.derivative(p, &b, q, w, false);
        for a in 0..fit::DIM {
            let eval = |step: f64| {
                let mut g = m;
                let mut delta = [0.; fit::DIM];
                delta[a] = step;
                g.update(&delta, 1.);
                g.eval(&g.basis(p)).unwrap().0
            };
            let (plus, minus) = (eval(1e-6), eval(-1e-6));
            close(
                [analytic[0][a], analytic[1][a]],
                [0, 1].map(|i| (plus[i] - minus[i]) * 5e5),
                1e-8,
            );
        }
    }
}

#[test]
fn far_marker_preserves_measured_taps_and_never_fills_outside_points() {
    let n = 320;
    let mut data = (0..n * n)
        .map(|i| ((i * 13 + i / n * 17) % 253) as u8)
        .collect::<Vec<_>>();
    let m = seed();
    let clk = FixedClock(0);
    let budget = Tracker::new(&clk, BudgetPolicy::realtime_42ms());
    let beam = search::propose(
        &m,
        Raster {
            gray: &data,
            w: n,
            h: n,
        },
        &budget,
    )
    .unwrap();
    assert!(!beam.rows.is_empty() && beam.rows.len() <= 32);
    let first = &beam.rows[0];
    let taps = beam.taps(&m, first);
    assert_eq!(taps.len(), 25);
    for (i, tap) in taps.iter().enumerate() {
        let z = [
            m.n as f64 - 8.5 + (i % 5) as f64,
            m.n as f64 - 8.5 + (i / 5) as f64,
        ];
        close(first.map(&m).point(z).unwrap().0, tap.sensor, 1e-8);
        assert_eq!(tap.luma, super::super::sample_luma(&data, n, n, tap.sensor));
    }
    data.fill(0);
    assert_eq!(beam.taps(&m, first), taps);
    let mut outside = m;
    outside.center = [-500., -500.];
    let blank = Raster {
        gray: &data,
        w: n,
        h: n,
    };
    assert!(search::propose(&outside, blank, &budget)
        .unwrap()
        .rows
        .is_empty());
    let mut short = BudgetPolicy::realtime_42ms();
    short.deadline_us = 50;
    let expired = Tracker::new(&clk, short);
    assert!(search::propose(&m, blank, &expired).is_none());
    assert!(m.align(blank, &expired).is_none());
    assert!(Map::fit(&[[0, 0]; 12], &[[1., 2.]; 12], 33, &budget).is_none());
    assert!(Map::fit(&[[0, 0]; 12], &[[f64::NAN, 1.]; 12], 33, &budget).is_none());
}

fn projection_input() -> (LatticeTransportState, SampleGeometry) {
    let m = seed();
    let z: Vec<[i32; 2]> = (0..=33)
        .step_by(3)
        .flat_map(|u| (0..=33).step_by(3).map(move |v| [u, v]))
        .collect();
    let pts: Vec<_> = z
        .iter()
        .map(|p| m.point(p.map(f64::from)).unwrap().0)
        .collect();
    let count = z.len();
    let labels = LabeledLatticeSet {
        qr_size: m.n,
        vote_support: count,
        z_int: z.clone(),
        p_px: pts.clone(),
        vertex_ids: (0..count).collect(),
        component_shifts: Vec::new(),
    };
    let base = SampleGeometry {
        n: m.n,
        labels,
        anchored: false,
        sparse: false,
        stencils: Vec::new(),
        xy: m
            .centers(&Tracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms()))
            .unwrap(),
        corners: z.clone(),
    };
    let graph = LatticeTransportState {
        rough_n: m.n,
        pitch_px: 5.,
        basis: [5., 0., 0., 5.],
        tl_center: [20., 20.],
        pts,
        component: vec![0; count],
        finder_rings: Vec::new(),
        tree_addresses: z,
        tree_conflicts: 0,
        edges: Vec::new(),
        local_frames: Vec::new(),
        z_norm: Vec::new(),
    };
    (graph, base)
}

#[test]
fn projected_schedule_limits_the_chain_and_keeps_only_geometric_progress() {
    use core::sync::atomic::{AtomicU64, Ordering};
    struct Clock(AtomicU64);
    impl qristal_hal::MonotonicClock for Clock {
        fn now_us(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
    }
    let (state, base) = projection_input();
    let clk = Clock(AtomicU64::new(0));
    let gray = vec![253; 320 * 320];
    let budget = Tracker::new(&clk, BudgetPolicy::realtime_42ms());
    let trial = Trial {
        gray: &gray,
        width: 320,
        height: 320,
        state: &state,
        base: &base,
        budget: &budget,
    };
    let mut saved = None;
    let mut record = DecisionRecord::default();
    let result = trial.execute(&mut record, true, 6500, &mut saved, |t, _, cursor, work| {
        assert_eq!(t.budget.remaining_us(), 35_500);
        assert!(t
            .budget
            .verification_ledger()
            .try_admit_trial(50, 0)
            .is_some());
        t.budget.record_evaluation();
        work.stage = "base";
        cursor.initial(&base.labels, false, t.budget).unwrap();
        // Charge the completed linear fit once. Instrumentation and checks
        // of the monotonic clock never change the simulated cost.
        clk.0.store(35_530, Ordering::Relaxed);
        assert!(!t.budget.has_budget());
        None
    });
    assert!(matches!(result, Outcome::Interrupted));
    assert_eq!(saved.as_ref().unwrap().available(), 1);
    assert_eq!(budget.remaining_us(), 6470);
    let log = record.projection.unwrap();
    assert_eq!(
        (log.reason, log.outcome, log.stage),
        ("deadline", "interrupted", "base")
    );
    assert_eq!(log.spill_us, 30);
    assert_eq!(log.evaluations, [0, 1]);
    assert_eq!(log.trials, [0, 1]);
    assert_eq!(log.spent_q48, [0, 1]);

    let mut denied = DecisionRecord::default();
    assert!(matches!(
        trial.run(&mut denied, true, 6500, &mut saved),
        Outcome::Withheld
    ));
    assert_eq!(denied.attempted, 0);
    assert_eq!(denied.projection.unwrap().spill_us, 0);
    assert_eq!(saved.as_ref().unwrap().available(), 1);

    let next = Tracker::new(&clk, BudgetPolicy::realtime_42ms());
    let black = vec![4; 320 * 320];
    let retry = Trial {
        budget: &next,
        gray: &black,
        ..trial
    };
    let mut r = DecisionRecord::default();
    assert!(matches!(
        retry.run(&mut r, true, 0, &mut saved),
        Outcome::Finished
    ));
    let w = r.projection.unwrap();
    assert_eq!((w.reused, w.outcome, w.reason), (1, "bounded-miss", ""));
    assert_eq!(w.trials[0], 0);
    assert!(saved.is_none());
}

#[test]
fn projected_deadline_keeps_the_checkpoint_and_does_not_mark_it_done() {
    use super::super::{advance_graph, ChartProgress, LatticeChartOutcome, Proposal};
    let (graph, base) = projection_input();
    let mut progress = ChartProgress {
        geometry: Some(base),
        project: true,
        next: Proposal::Projected,
        ..Default::default()
    };
    let budget = Tracker::new(
        &FixedClock(0),
        BudgetPolicy {
            deadline_us: 80,
            max_hypothesis_evaluations: 36,
        },
    );
    let gray = vec![0; 320 * 320];
    assert!(matches!(
        advance_graph(
            #[cfg(feature = "observation-study")]
            None,
            &gray,
            320,
            320,
            &graph,
            &budget,
            &mut progress
        ),
        LatticeChartOutcome::Exhausted
    ));
    assert_eq!(progress.cursor().proposal, "Projected");
    assert_eq!(progress.record.attempted, 0);
    assert_eq!(
        progress.record.projection.as_ref().unwrap().outcome,
        "withheld"
    );
    assert!(progress.resumable());
}

#[test]
fn reserve_covers_a_distinct_measurement_through_the_admission_boundary() {
    use crate::lattice_transport::observation::{Peer, View};
    use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    struct ActionClock(AtomicU64);
    impl qristal_hal::MonotonicClock for ActionClock {
        fn now_us(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
    }
    let (mut state, base) = projection_input();
    // The synthetic job only consumes the graph size. Each committed
    // block costs 500us, regardless of the number of diagnostic reads.
    state.pts.resize(300, [0.; 2]);
    let peer = Peer {
        view: View::Compact,
        eighths: 9,
    };
    for horizon in [11_899, 11_900, 11_901, 12_000] {
        for protect in [false, true] {
            let clock = ActionClock(AtomicU64::new(0));
            let b = Tracker::new(
                &clock,
                BudgetPolicy {
                    deadline_us: horizon,
                    max_hypothesis_evaluations: 18,
                },
            );
            let trial = Trial {
                gray: &[],
                width: 0,
                height: 0,
                state: &state,
                base: &base,
                budget: &b,
            };
            let reserve = reserve_for_peer(protect.then_some(peer), &b);
            let mut row = DecisionRecord::default();
            let mut saved = None;
            let mut paid = 0;
            let result = trial.execute(&mut row, true, reserve, &mut saved, |t, _, _, _| {
                t.budget.record_evaluation();
                assert!(t
                    .budget
                    .verification_ledger()
                    .try_admit_trial(50, 0)
                    .is_some());
                for _ in 0..16 {
                    if !t.budget.can_afford_us(500) {
                        break;
                    }
                    clock.0.fetch_add(500, Ordering::Relaxed);
                    paid += 500;
                }
                None
            });
            let row = row.projection.unwrap();
            assert_eq!(row.spill_us, 0);
            assert_eq!(row.elapsed_us, paid);
            if !protect {
                assert!(matches!(result, Outcome::Finished));
                assert_eq!(paid, 8000);
            } else if horizon < 11_900 {
                assert!(matches!(result, Outcome::Withheld));
                assert_eq!(paid, 0);
            } else {
                assert!(matches!(result, Outcome::Interrupted));
                assert!(saved.is_some());
                assert!((5000..=5500).contains(&paid));
            }
            assert_eq!(row.trials[1], u64::from(paid > 0));
            assert_eq!(row.evaluations, row.trials);
            assert_eq!(row.spent_q48, row.trials);
            let dispatch = b.can_afford_us(peer.view.admission_us());
            assert_eq!(dispatch, protect);
            if dispatch {
                assert!(b.verification_ledger().try_admit_trial(50, 0).is_some());
                b.record_evaluation();
                clock.0.fetch_add(6000, Ordering::Relaxed);
                assert!(b.has_time_budget());
                assert_eq!(b.verification_ledger().trials(), 1 + usize::from(paid > 0));
            }
        }
    }
    let stop = AtomicBool::new(true);
    let new = || Tracker::with_abort(&FixedClock(0), BudgetPolicy::realtime_42ms(), Some(&stop));
    assert_eq!(reserve_for_peer(Some(peer), &new()), 0);
    stop.store(false, Ordering::Relaxed);
    let b = new();
    assert!(b.verification_ledger().try_admit_trials(26, 0, 4).is_some());
    assert_eq!(b.verification_ledger().remaining_alpha_q48(), 0);
    assert_eq!(reserve_for_peer(Some(peer), &b), 0);
    let b = new();
    for _ in 0..b.evaluation_limit() {
        b.record_evaluation();
    }
    assert_eq!(reserve_for_peer(Some(peer), &b), 0);
}

#[test]
fn an_unstarted_inner_projection_has_a_continuation_without_a_fit() {
    use super::super::{advance_graph, ChartProgress, LatticeChartOutcome, Proposal};
    let (state, base) = projection_input();
    let mut p = ChartProgress {
        next: Proposal::Projected,
        geometry: Some(base),
        ..Default::default()
    };
    assert!(p.projection_pending());
    let b = Tracker::new(
        &FixedClock(0),
        BudgetPolicy {
            deadline_us: 1000,
            max_hypothesis_evaluations: 18,
        },
    );
    let gray = vec![129; 320 * 320];
    assert!(matches!(
        advance_graph(
            #[cfg(feature = "observation-study")]
            None,
            &gray,
            320,
            320,
            &state,
            &b,
            &mut p
        ),
        LatticeChartOutcome::Exhausted
    ));
    assert_eq!(p.record.projection.as_ref().unwrap().outcome, "withheld");
    assert!(p.projection.is_none());
    assert!(p.projection_pending());
    let next = Tracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
    p.record = Default::default();
    let _ = advance_graph(
        #[cfg(feature = "observation-study")]
        None,
        &gray,
        320,
        320,
        &state,
        &next,
        &mut p,
    );
    let receipt = p.record.projection.unwrap();
    assert!(receipt.interior);
    assert_eq!(receipt.outcome, "bounded-miss");
    assert_eq!(receipt.reused, 0);
    assert_eq!(receipt.reserve_us, 0);
}
