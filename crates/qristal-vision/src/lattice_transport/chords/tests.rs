use super::*;
use qristal_hal::{BudgetPolicy, FixedClock};

#[test]
fn inverse_chart_chord_is_projectively_exact_only_on_one_facet() {
    let a = [0.72, -0.11, 0.2, 0.87];
    let b = [1., 2.];
    let w = |p: P| 1. + 0.22 * p[0] + 0.04 * p[1];
    let map = |p| scaled(add(mv(a, p), b), 1. / w(p));
    let derivative = |p, d: P| scaled(sub(mv(a, d), scaled(map(p), w(d) - 1.)), 1. / w(p));
    for i in -4..10 {
        for j in -4..10 {
            let p = [i as f64 / 7., j as f64 / 5.];
            let q = add(p, [2., 1.]);
            let u = derivative(p, sub(q, p));
            let v = derivative(q, sub(q, p));
            let actual = sub(map(q), map(p));
            let h = projective(u, v).unwrap();
            assert!(norm2(sub(h, actual)) < 1e-25);
            assert!(norm2(sub(scaled(add(u, v), 0.5), actual)) > 1e-6);
            assert_eq!(
                projective(scaled(v, -1.), scaled(u, -1.)),
                Some(scaled(h, -1.))
            );
        }
    }
    // x -> x for x <= 1 and x -> 1 + (x-1)/4 otherwise. Endpoints
    // x=0 and x=2 straddle a crease. The actual difference is 1.25.
    let crossed = projective([2., 0.], [0.5, 0.]).unwrap();
    assert_eq!(crossed, [1., 0.]);
    assert_ne!(crossed, [1.25, 0.]);
    assert!(projective([2., 0.], [-2., 0.]).is_none());
    assert!(projective([f64::INFINITY, 0.], [1., 1.]).is_none());
    assert!(projective([f64::NAN, 1.], [1., 1.]).is_none());
}

fn edge(i: u16, j: u16, rounded: [i8; 2], weight: f64) -> Chord {
    Chord {
        i,
        j,
        rounded,
        weight,
    }
}

fn energy(pts: &[P], edges: &[Chord], rows: &[(usize, P, f64)], robust: bool) -> f64 {
    let mut sum = 0.;
    for &e in edges {
        let (i, j) = e.ends();
        let norm = norm2(sub(sub(pts[j], pts[i]), e.rounded.map(f64::from)));
        sum += e.weight
            * if robust {
                (1. + 16. * norm).sqrt() - 1.
            } else {
                norm
            };
    }
    for &(i, p, w) in rows {
        sum += w * norm2(sub(p, pts[i]));
    }
    sum
}

#[test]
fn star_pullback_is_exact_up_to_a_constant_with_unequal_offsets_and_aliased_rows() {
    // 0 and 1 become roots. 0--2 and 1--3 are internal. 1--2 is reversed.
    // A parallel row with a different jump cannot be merged by averaging.
    let edges = [
        edge(0, 1, [2, 0], 0.21),
        edge(0, 2, [1, 0], 0.9),
        edge(0, 3, [2, 1], 0.2),
        edge(1, 2, [-1, 0], 0.2),
        edge(1, 2, [0, 0], 0.19),
        edge(1, 3, [0, 1], 0.8),
        edge(1, 3, [1, 1], 0.1),
        edge(2, 3, [1, 1], 0.2),
        edge(2, 3, [1, 1], 0.1),
    ];
    let g = Partition::stars(5, &edges, 0.3);
    assert_eq!(g.groups, [0, 1, 0, 1, 2]);
    let reduced = g.merge(&edges);
    assert!(reduced.len() < edges.len() - 3);
    assert!(reduced.iter().all(|e| e.i == 0 && e.j == 1));
    let rows = [
        (0, [2., 0.], 2.),
        (2, [1., 1.], 3.),
        (3, [0., 0.], 7.),
        (3, [2., -4.], 1.),
    ];
    let seed = [[0.; 2]; 5];
    let (anchors, base) = g.observations(&rows, &seed);
    assert_eq!(anchors.len(), 2);
    for robust in [false, true] {
        let difference = |v: &[P]| {
            energy(&g.lift(v), &edges, &rows, robust) - energy(v, &reduced, &anchors, robust)
        };
        for i in -10..=10 {
            let v = [[i as f64, -0.3], [i as f64 * 0.8, 2.], [6., 7.]];
            assert!((difference(&base) - difference(&v)).abs() < 1e-11);
        }
    }
}

#[test]
fn incidence_fit_handles_unanchored_components_and_does_not_commit_after_cancel() {
    let edges = [
        edge(0, 1, [2, -1], 1.),
        edge(1, 2, [1, 0], 0.9),
        edge(3, 4, [0, 1], 0.9),
    ];
    let now = FixedClock(0);
    let b = BudgetTracker::new(&now, BudgetPolicy::realtime_42ms());
    let mut x = [[0.; 2]; 6];
    let rows = [(0, [3., 7.], 2.)];
    integrate(&edges, &rows, &mut x, 20, &b, |_, e, _| (1., e)).unwrap();
    assert!(norm2(sub(x[2], [6., 6.])) < 1e-12);
    assert!(norm2(sub(sub(x[4], x[3]), [0., 1.])) < 1e-12);
    assert_eq!(x[5], [0.; 2]);
    let flag = core::sync::atomic::AtomicBool::new(true);
    let stop = BudgetTracker::with_abort(&now, BudgetPolicy::realtime_42ms(), Some(&flag));
    let mut record = ChordTrial::default();
    assert!(controlled_fit(&x, &edges, &rows, &stop, &mut record).is_none());
}

#[test]
fn structural_pixels_can_correct_a_wrong_interior_without_any_payload_bits() {
    let n = 25usize;
    let z: Vec<_> = (0..=n)
        .flat_map(|y| (0..=n).map(move |x| [x as f64, y as f64]))
        .collect();
    let site = z.len();
    let g = LatticeTransportState {
        rough_n: n,
        pitch_px: 1.,
        tl_center: [3.5; 2],
        basis: [1., 0., 0., 1.],
        finder_rings: vec![],
        pts: z.clone(),
        z_norm: z.clone(),
        local_frames: vec![[1., 0., 0., 1.]; site],
        edges: vec![],
        tree_addresses: vec![[0, 0]; site],
        component: vec![0; site],
        tree_conflicts: 0,
    };
    let seed = LabeledLatticeSet {
        qr_size: n,
        vertex_ids: (0..site).collect(),
        p_px: z.clone(),
        z_int: z
            .iter()
            .map(|&[x, y]| [x as i32 + i32::from(x > 10. && y > 10.), y as i32])
            .collect(),
        vote_support: 0,
        component_shifts: vec![],
    };
    let now = FixedClock(0);
    let budget = BudgetTracker::new(&now, BudgetPolicy::realtime_42ms());
    let mut record = ChordTrial::default();
    let sample = |[x, y]: P| {
        if x < 0. || y < 0. || x >= n as f64 || y >= n as f64 {
            return -1.;
        }
        match qristal_codec::tables::fixed_function_bit(Version(2), y as usize, x as usize) {
            Some(1) => 0.,
            Some(0) => 255.,
            _ => 127.,
        }
    };
    let labels = fit(&g, &seed, sample, &budget, &mut record).unwrap();
    assert_eq!(record.patterns.len(), 4);
    assert!(record
        .patterns
        .iter()
        .any(|p| p.width == 5 && p.center == [18.5; 2]));
    assert!(record.chords > record.reduced && record.groups < site);
    assert_eq!(record.moved, 225);
    assert_eq!(labels.z_int.len(), site);
    for (i, &p) in labels.z_int.iter().enumerate() {
        assert_eq!(p.map(f64::from), z[i]);
    }
    let mut empty = ChordTrial::default();
    assert!(fit(&g, &seed, |_| 128., &budget, &mut empty).is_none());
    assert_eq!(empty.outcome, "no-alignment");
    assert!(empty.patterns.is_empty());
}
