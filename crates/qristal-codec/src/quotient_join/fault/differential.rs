use super::tests::block;
use super::*;

fn halves(shift: u32) -> Vec<Half> {
    (0..6u64)
        .map(|k| Half {
            code: k << shift,
            cost: (k * 3 % 5) as f32,
            key: 0,
        })
        .collect()
}

fn candidates(search: &Search<'_, '_>) -> Vec<(u64, usize)> {
    search.found.iter().map(|c| (c.code, c.radius)).collect()
}

fn solver<'a>(
    blocks: &'a [Block],
    l: &'a [Half],
    r: &'a [Half],
    report: &'a mut JoinReport,
) -> Search<'a, 'a> {
    Search {
        projection: None,
        blocks,
        left: l,
        right: r,
        split: 1,
        limits: JoinLimits {
            radius: 2,
            retain: 128,
            work: 2_000_000,
            ..Default::default()
        },
        budget: None,
        stats: report,
        found: Vec::new(),
    }
}

#[test]
fn compare_every_assignment_across_masks_ranges_and_blocks() {
    let (l, r) = (halves(0), halves(4));
    let mut visits = [0; 3];
    let mut checked = 0;
    for (n, ec) in [(9, 3), (12, 6), (24, 14), (36, 24)] {
        for trial in 0..8 {
            let mut blocks = Vec::new();
            for k in 0..=trial % 2 {
                let mask: Vec<u8> = (0..n)
                    .map(|p| match (trial + p + k) % 9 {
                        _ if trial == 0 => 0,
                        0 if trial == 1 => 255,
                        1 => 16,
                        2 => 15,
                        3 => 8,
                        8 => 3,
                        _ => 0,
                    })
                    .collect();
                let v: Vec<Vec<_>> = (0..2)
                    .map(|i| {
                        (0..6)
                            .map(|a| {
                                let mut x = vec![(i + 4, (a * 3 + k) as u8)];
                                if a > 3 {
                                    x.push((8 - i, (a * 11) as u8));
                                }
                                x
                            })
                            .collect()
                    })
                    .collect();
                let mut b = block(
                    ec,
                    mask,
                    &[(trial % 5, 1), (trial + 1, if k == 0 { 0 } else { 8 })],
                    &v,
                );
                if trial % 2 == 1 {
                    let (j, &unknown) = b
                        .unknown
                        .iter()
                        .enumerate()
                        .find(|(_, v)| **v != 0)
                        .unwrap();
                    let bit = 1 << unknown.trailing_zeros();
                    b.conditional.push((k, j, bit, 0b10_1010));
                }
                blocks.push(b);
            }
            for t in 1..=2 {
                let mut report = JoinReport::default();
                let mut s = solver(&blocks, &l, &r, &mut report);
                assert!(s.full(t));
                let expected = candidates(&s);
                visits[t] += expected.len();
                s.found.clear();
                assert!(sieve::probe(&mut s, 0, t));
                assert_eq!(
                    expected,
                    candidates(&s),
                    "sieve n={n} trial={trial} radius={t}"
                );
                s.found.clear();
                assert!(if t == 2 { s.pairs() } else { s.one() });
                assert_eq!(
                    expected,
                    candidates(&s),
                    "adaptive n={n} trial={trial} radius={t}"
                );
                assert!(!s.stats.budget_stop);
                checked += l.len() * r.len();
            }
        }
    }
    assert_eq!(checked, 2304);
    assert!(visits[1] > 5 && visits[2] > 5);
}

#[test]
fn a_truncated_nonpivot_collision_cannot_prove_feasibility() {
    let mut b = block(
        16,
        vec![0; 30],
        &[(1, 7)],
        &[vec![vec![]; 6], vec![vec![]; 6]],
    );
    // All 36 assignments project to a real impulse at position 1.
    // One has a further violation strictly outside the 64-bit sketch.
    let mut high = [0; 16];
    high[14] = 0x80;
    b.deltas[0][1] = Syndrome::from_bytes(&high).unwrap();
    let (l, r) = (halves(0), halves(4));
    let mut report = JoinReport::default();
    let blocks = [b];
    let mut s = solver(&blocks, &l, &r, &mut report);
    assert!(sieve::probe(&mut s, 0, 1));
    assert_eq!(s.stats.checked, 36);
    assert_eq!(s.found.len(), 30);
    assert!(s.found.iter().all(|c| c.code & 15 != 1));
    let expected = candidates(&s);
    s.found.clear();
    assert!(s.full(1));
    assert_eq!(expected, candidates(&s));
}

#[test]
fn a_joint_relaxation_can_exclude_every_support_but_stops_are_incomplete() {
    let b = block(
        12,
        vec![0; 20],
        &[(2, 1), (6, 2), (11, 3)],
        &[vec![vec![], vec![(0, 12)]], vec![vec![]; 6]],
    );
    let (l, r) = (halves(0), halves(4));
    let blocks = [b];
    let mut report = JoinReport {
        formats: 1,
        ..JoinReport::default()
    };
    let mut s = solver(&blocks, &l[..2], &r, &mut report);
    assert!(sieve::probe(&mut s, 0, 2));
    assert_eq!(s.stats.supports_tested, 190);
    assert_eq!(s.stats.supports_pruned, 190);
    assert_eq!(s.stats.checked, 0);
    assert!(s.full(2) && s.found.is_empty());
    let mut report = JoinReport {
        formats: 1,
        ..JoinReport::default()
    };
    let mut s = solver(&blocks, &l[..2], &r, &mut report);
    s.limits.work = 18;
    assert!(!sieve::probe(&mut s, 0, 2));
    report.finish();
    assert_eq!(report.status, JoinStatus::Incomplete);
    assert!(!report.search_complete);
}
