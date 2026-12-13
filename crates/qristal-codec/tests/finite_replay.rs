//! The checked-in table is recomputed by formal/lean4/FiniteReplay.lean.
//! That program enumerates raw values, not packed pivots or GF syndromes.
use qristal_codec::{
    gf_rs::compute_syndromes,
    observability::information_gain,
    syndrome::{BlockQuotient, Feasibility, Syndrome},
    temporal::affine::{AffineIntersection, Equation, Step},
};

fn rs(v: &[u64]) {
    let &[seed, raw, keep, minimum, tier, count, forced] = v else {
        panic!()
    };
    let bytes = (raw as u32).to_le_bytes();
    let unknown = (!(keep as u32)).to_le_bytes();
    let q = BlockQuotient::new(3, &unknown).unwrap();
    let mut syn = [0; 68];
    compute_syndromes(&bytes, 3, &mut syn);
    let s = Syndrome::from_bytes(&syn[..3]).unwrap();
    for radius in 0..=4 {
        let trial = q.search(s, radius, || true);
        match trial {
            Feasibility::Feasible(list) => {
                assert!(minimum <= radius as u64 && list.len() <= radius);
                let mut expanded = unknown;
                for j in list {
                    expanded[j] = 255;
                }
                assert!(BlockQuotient::new(3, &expanded)
                    .unwrap()
                    .remainder(s)
                    .is_zero());
            }
            Feasibility::Inconsistent => assert!(minimum > radius as u64),
            Feasibility::Incomplete => panic!("unbounded RS(4,1) trial was censored"),
        }
    }
    if let Some(w) = q.witness(s) {
        assert_ne!(minimum, 0);
        assert!(w.row.dot(s));
        for (j, &erased) in unknown.iter().enumerate() {
            assert_eq!(w.known_masks[j] & erased, 0);
            for bit in (0..8).map(|k| 1u8 << k) {
                assert_eq!(
                    w.row.dot(q.column(j, bit).unwrap()),
                    w.known_masks[j] & bit != 0
                );
            }
        }
    } else {
        assert_eq!(minimum, 0);
    }
    let tolls: [[u8; 8]; 4] = core::array::from_fn(|j| {
        core::array::from_fn(|b| (((j * 8 + b + 3 * seed as usize) ^ (5 * j)) % 5) as u8)
    });
    match q.first_feasible_tier(s, &tolls, || true) {
        Feasibility::Feasible(None) => {
            assert_eq!((tier, count, forced), (0, 1 << q.erasure_nullity(), 0));
        }
        Feasibility::Feasible(Some(f)) => {
            assert_eq!(tier, 1 + u64::from(f.cost));
            assert_eq!(count, 1 << f.nullity);
            assert_eq!(
                forced,
                u64::from(u32::from_le_bytes(f.forced.try_into().unwrap()))
            );
        }
        _ => panic!("every bit can be reconsidered at the final tier"),
    }
}

fn push(intersection: &mut AffineIntersection, src: u8, rows: &[u64], rhs: u64) -> Step {
    let index = |mask: u64| (0..8).filter(|i| mask & (1 << i) != 0).collect::<Vec<_>>();
    let cols = rows.iter().copied().map(index).collect::<Vec<_>>();
    let locals = (0..6)
        .rev()
        .map(|k| index(((43u64 >> k) & 1) | ((28u64 >> k) & 1) << 1))
        .collect::<Vec<_>>();
    let equations = (0..6)
        .map(|k| Equation {
            common: &cols[k],
            local: &locals[k],
            value: rhs & (1 << (5 - k)) != 0,
        })
        .collect::<Vec<_>>();
    intersection.intersect(src, 2, &equations, || true)
}

fn gain(v: &[u64]) -> usize {
    let &[seed, a, al, prior, post, rhs0, rhs1, n0, n1, sole] = v else {
        panic!()
    };
    let rows: [u64; 12] = core::array::from_fn(|i| {
        let j = i as u64;
        ((((j + 5) * (j + seed + 7) * 47993) ^ (seed * 34571 + j * j * 839)) / 256) % 256
    });
    let info = information_gain(&rows[..3], &rows[3..6], &rows[6..8]);
    assert_eq!(1u64 << info.rank, a);
    assert_eq!(1u64 << (info.rank + info.rank_gain), al);
    assert_eq!(1u64 << info.code_before, prior);
    assert_eq!(1u64 << info.code_after, post);
    let mut system = AffineIntersection::new(8);
    assert!(matches!(
        push(&mut system, 0, &rows[..6], rhs0),
        Step::Committed { .. }
    ));
    assert_eq!(1u64 << system.remaining(), n0);
    let saved = system.rank();
    let status = push(&mut system, 1, &rows[6..], rhs1);
    if n1 == 0 {
        assert!(matches!(status, Step::Conflict(_)));
        assert_eq!(system.rank(), saved);
    } else {
        assert!(matches!(status, Step::Committed { .. }));
        assert_eq!(1u64 << system.remaining(), n1);
        let bits = system.unique().map_or(256, |x| {
            x.iter()
                .enumerate()
                .fold(0, |s, (k, b)| s + (u64::from(*b) << k))
        });
        assert_eq!(bits, sole);
        assert!(system.rollback(saved));
        assert_eq!(1u64 << system.remaining(), n0);
        assert_eq!(push(&mut system, 1, &rows[6..], rhs1), status);
    }
    n1.min(2) as usize
}

#[test]
fn constructive_reference_agrees_with_packed_runtime() {
    let mut coverage = [0; 3];
    let mut rows = 0;
    for (i, line) in include_str!("finite_replay.txt").lines().enumerate() {
        let mut fields = line.split_ascii_whitespace();
        let tag = fields.next().unwrap();
        let v = fields
            .map(|x| x.parse::<u64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(v[0], (i / 2) as u64);
        match tag {
            "rs" if i % 2 == 0 => rs(&v),
            "gain" if i % 2 == 1 => coverage[gain(&v)] += 1,
            _ => panic!("unexpected finite reference protocol"),
        }
        rows += 1;
    }
    assert_eq!(rows, 192);
    assert_eq!(coverage, [16, 23, 57]);
}

/// The formal checker asks the kernel to reduce the BCH long division
/// and compare *every printed word* to this exact table.
#[test]
fn bch_masked_layout_agrees_with_the_separated_code() {
    use qristal_codec::tables::{FORMAT_INFO_MASK, FORMAT_WORDS};
    let checked = include_str!("format_words.txt")
        .split_ascii_whitespace()
        .map(|x| x.parse::<u16>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(checked, FORMAT_WORDS.map(|x| x ^ FORMAT_INFO_MASK));
}
