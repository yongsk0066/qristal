use super::*;
use Feasibility::*;

#[test]
fn shortened_v1l_all_single_symbol_errors() {
    let mut u = [0; 26];
    u[2] = 255;
    u[19] = 255;
    let q = BlockQuotient::new(7, &u).unwrap();
    assert_eq!((q.rank(), q.dimension(), q.erasure_nullity()), (16, 40, 0));
    let e = q.column(2, 42).unwrap() ^ q.column(19, 183).unwrap();
    assert!(q.remainder(e).is_zero());
    let (mut singles, mut doubles) = (0, 0);
    for j in q.known_positions() {
        let v = q.symbol_space(j);
        for x in 1..=255 {
            let s = e ^ q.column(j, x).unwrap();
            let z = q.remainder(s);
            assert!(!z.is_zero());
            assert!(v.reduce(z).is_zero());
            assert!(q.recurrence_key(&q.annihilate(s), j).is_zero());
            assert_eq!(q.search(s, 1, || true), Feasible(vec![j]));
            singles += 1;
        }
        for k in q.known_positions().filter(|&k| k > j) {
            let s = e ^ q.column(j, 43).unwrap() ^ q.column(k, 66).unwrap();
            assert_eq!(q.search(s, 1, || true), Inconsistent);
            let Feasible(mut support) = q.search(s, 2, || true) else {
                panic!()
            };
            support.sort_unstable();
            assert_eq!(support, [j, k]);
            doubles += 1;
        }
    }
    assert_eq!((singles, doubles), (6120, 276));
}

#[test]
fn partial_bits_cannot_be_rounded_to_whole_symbols() {
    let q = BlockQuotient::new(7, &[1, 2, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    let s = q.column(0, 3).unwrap() ^ q.column(1, 6).unwrap();
    assert_eq!(q.locate(s), Location::Zero);
    assert_eq!(q.search(s, 1, || true), Inconsistent);
    assert!(matches!(q.search(s, 2, || true), Feasible(_)));
    let w = q.witness(s).unwrap();
    assert!(w.row.dot(s));
    assert!(w.known_masks[0] & 2 != 0 || w.known_masks[1] & 4 != 0);
    assert!(!w.row.dot(q.column(0, 1).unwrap()) && !w.row.dot(q.column(1, 2).unwrap()));
    assert_eq!(q.search(s, 2, || false), Incomplete);
    let mut n = 0;
    assert_eq!(
        q.search(s, 2, || {
            n += 1;
            n <= 3
        }),
        Incomplete
    );
    assert_eq!(q.search(s, 5, || true), Incomplete);
}

#[test]
fn differential_mixed_shortened_blocks() {
    let mut seed = 227_u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 19) as u8
    };
    for _ in 0..120 {
        let n = 7 + byte() as usize % 5;
        let ec = 2 + byte() as usize % 5;
        let u: Vec<_> = (0..n)
            .map(|_| match byte() % 6 {
                0 => 255,
                1 | 2 => byte(),
                _ => 0,
            })
            .collect();
        let q = BlockQuotient::new(ec, &u).unwrap();
        let mut s = Syndrome::default();
        for j in 0..n {
            s ^= q
                .column(
                    j,
                    if byte() % 4 == 0 {
                        byte()
                    } else {
                        byte() & u[j]
                    },
                )
                .unwrap()
        }
        if let Some(w) = q.witness(s) {
            assert!(w.row.dot(s));
            for i in 0..n {
                for bit in bits(255) {
                    assert_eq!(
                        w.row.dot(q.column(i, bit).unwrap()),
                        w.known_masks[i] & bit != 0
                    );
                    assert_eq!(w.known_masks[i] & u[i], 0);
                }
            }
        } else {
            assert!(q.remainder(s).is_zero())
        }
        for t in 0..=2 {
            // Reference constructs the full erased-column span independently
            // for every support. It never uses the locator or the DFS.
            let mut ok = false;
            for i in 0..n {
                for j in i..n {
                    let mut v = u.clone();
                    if t >= 1 {
                        v[i] = 255
                    }
                    if t >= 2 {
                        v[j] = 255
                    }
                    ok |= BlockQuotient::new(ec, &v).unwrap().remainder(s).is_zero();
                }
            }
            let answer = q.search(s, t, || true);
            assert_ne!(answer, Incomplete);
            assert_eq!(ok, matches!(answer, Feasible(_)));
        }
    }
}

#[test]
fn estimates_and_unsupported_shapes_fail_closed() {
    assert!(BlockQuotient::new(7, &[0; 7]).is_none());
    assert!(BlockQuotient::new(4, &[0; 256]).is_none());
    assert_eq!(Distance::SampledUpper(9).guaranteed(), None);
    assert_eq!(Distance::Unknown.guaranteed(), None);
    assert_eq!(Distance::ProvenLower(2).guaranteed(), Some(2));
    let q = BlockQuotient::new(7, &[255; 26]).unwrap();
    assert_eq!(q.erasure_nullity(), 19 * 8);
    assert_eq!(
        q.search(Syndrome::from_bytes(&[1; 8]).unwrap(), 1, || true),
        Incomplete
    );
}
