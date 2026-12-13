//! Controlled end-to-end counterexamples. The option sets are synthetic
//! LLRs on disjoint RS block supports, not camera performance estimates.
use super::*;

fn pressure<const K: usize, const SCREEN: bool>(
    errors: usize,
    partial: bool,
    collide: bool,
    retain: usize,
    verify: usize,
) -> (JoinReport, Option<QuotientJoinHit>, Vec<u8>) {
    let version = Version::new(5).unwrap();
    let ec = EcLevel::H;
    let layout = BlockLayout::for_version(version, ec);
    assert_eq!(layout.total_blocks, 4);
    let n = version.matrix_size();
    let coords = zigzag_data_coords(version);
    let stream = stream_block_positions(&layout);
    let cell = |k: usize| coords[k].0 as usize * n + coords[k].1 as usize;
    let mut expected = vec![];
    let mut data = vec![];
    let mut offsets = [0, 0];
    for (b, offset) in offsets.iter_mut().enumerate() {
        let len = layout.block_spec(b).0;
        *offset = data.len();
        // Two byte segments use 24 header bits. The next segment starts
        // on a block boundary and can independently invalidate the payload.
        let payload = b'X' + b as u8;
        data.extend([
            0x40,
            0x10 | (payload >> 4),
            (payload << 4) | 4,
            (len - 4) as u8,
        ]);
        data.extend(vec![b'A'; len - 4]);
        expected.push(payload);
        expected.extend(vec![b'A'; len - 4]);
    }
    data.push(0);
    for j in 0..layout.total_data_codewords - data.len() {
        data.push([0xec, 0x11][j % 2]);
    }
    let make = |payload: &[u8]| SoftGrid {
        size: n,
        llr: crate::synthesize_exact_matrix(payload, version, ec, 3)
            .unwrap()
            .into_iter()
            .map(|v| if v == 0 { 10. } else { -10. })
            .collect(),
    };
    let mut base = make(&data);
    let mut erase = vec![0; n * n];
    for (i, &(b, j)) in stream.iter().enumerate() {
        if b == 2 && j < errors {
            base.llr[cell(8 * i)] *= -1.;
        }
        if b == 0 && j == 0 && partial {
            for k in 0..4 {
                erase[cell(8 * i + k)] = 1;
            }
        }
    }
    let mut masks = [vec![0; n * n], vec![0; n * n]];
    for (i, &(b, _)) in stream.iter().enumerate() {
        if b < 2 {
            for bit in 0..8 {
                masks[b][cell(i * 8 + bit)] = 1;
            }
        }
    }

    let mut grids: [Vec<SoftGrid>; 2] = core::array::from_fn(|b| {
        (0..K)
            .map(|a| {
                if a == K - 1 {
                    return base.clone();
                }
                if collide {
                    // Four check bytes are projected per block. Every delta
                    // vanishes on those checks and fails at the fifth.
                    let x = a as u8 + 1;
                    let mut delta = vec![x];
                    delta.extend(crate::gf_rs::rs_encode_parity(&[x], 4));
                    let mut out = base.clone();
                    for (i, &(j, c)) in stream.iter().enumerate() {
                        if j == b && c < delta.len() {
                            for bit in 0..8 {
                                if delta[c] & (128 >> bit) != 0 {
                                    out.llr[cell(i * 8 + bit)] *= -1.;
                                }
                            }
                        }
                    }
                    out
                } else {
                    // Exact RS codewords with a deliberately invalid mode
                    // nibble. Parity alone can never reject any of these.
                    let mut bad = data.clone();
                    bad[offsets[b]] = 0xf0 | a as u8;
                    make(&bad)
                }
            })
            .collect()
    });
    if partial {
        // Alternate between a measured bit and a zero LLR at the same
        // position. Each surviving ID must use its own erasure projection.
        for (a, g) in grids[1].iter_mut().enumerate() {
            if a % 2 == 0 {
                g.llr[cell(8)] = 0.;
            }
        }
    }
    let options: [Vec<IslandShiftOption<'_>>; 2] = core::array::from_fn(|b| {
        grids[b]
            .iter()
            .enumerate()
            .map(|(i, grid)| IslandShiftOption {
                du: i as i8,
                dv: 0,
                grid,
                prior_cost: i as f32,
            })
            .collect()
    });
    let islands = [
        DisconnectedIsland {
            mask: &masks[0],
            options: &options[0],
        },
        DisconnectedIsland {
            mask: &masks[1],
            options: &options[1],
        },
    ];
    let ledger = qristal_hal::VerificationLedger::default();
    let ctx = ModuleOpticalContext::with_ledger(&base, Some(&ledger));
    let mut report = JoinReport::default();
    let hit = search_join::<SCREEN>(
        &ctx,
        &erase,
        &islands,
        JoinLimits {
            radius: errors,
            work: if errors == 2 { 1_000_000 } else { 32_768 },
            retain,
            verify,
        },
        None,
        &mut report,
    );
    (report, hit, expected)
}

fn stress<const K: usize, const SCREEN: bool>(
    collide: bool,
    retain: usize,
    verify: usize,
) -> (JoinReport, Option<QuotientJoinHit>, Vec<u8>) {
    pressure::<K, SCREEN>(0, false, collide, retain, verify)
}

#[test]
fn projected_false_matches_cannot_evict_the_only_full_match() {
    let (r, hit, expected) = stress::<9, true>(true, 64, 12);
    assert_eq!(r.max_key_bits, 128, "{r:?}");
    assert_eq!(r.strict_matches, 81, "{r:?}");
    assert_eq!(r.strict_collisions, 80);
    assert_eq!((r.legacy_unretained, r.legacy_unverified), (17, 52));
    assert_eq!((r.exact_matches, r.dropped, r.verified), (1, 0, 1));
    let hit = hit.unwrap();
    assert_eq!(hit.choices, [8, 8]);
    assert_eq!(hit.payload.raw_bytes, expected);
    assert!(!r.search_complete);
}

#[test]
fn capped_search_never_refutes_a_late_parseable_payload() {
    for (retain, verify, dropped, unverified) in
        [(64, 12, 17, 52), (64, 81, 17, 0), (81, 12, 0, 69)]
    {
        let (r, hit, _) = stress::<9, false>(false, retain, verify);
        assert!(hit.is_none(), "{r:?}");
        assert_eq!(
            (r.strict_matches, r.strict_collisions, r.exact_matches),
            (81, 0, 81),
            "{r:?}"
        );
        assert_eq!(
            (r.dropped, r.unverified, r.verified),
            (dropped, unverified, verify.min(retain))
        );
        assert!(r.clipped && !r.search_complete);
        assert_eq!(r.status, JoinStatus::Feasible);
    }
    let (r, hit, expected) = stress::<9, false>(false, 81, 81);
    assert_eq!(r.verified, 81, "{r:?}");
    let hit = hit.unwrap();
    assert_eq!(hit.choices, [8, 8]);
    assert_eq!(hit.payload.raw_bytes, expected);
}

#[test]
fn syntax_filter_recovers_rank_81_without_changing_caps_or_acceptance() {
    let (r, hit, expected) = stress::<9, true>(false, 64, 12);
    assert_eq!(
        (r.strict_matches, r.strict_collisions, r.exact_matches),
        (81, 0, 81)
    );
    assert_eq!((r.syntax_checked, r.syntax_rejected), (81, 80));
    assert_eq!((r.verified, r.unverified, r.dropped), (1, 0, 0));
    let hit = hit.unwrap();
    assert_eq!(hit.choices, [8, 8]);
    assert_eq!(hit.payload.raw_bytes, expected);
    assert!(!r.search_complete);
}

#[test]
fn selected_bit_masks_and_fault_support_are_lifted_before_parsing() {
    for errors in 0..=2 {
        let (r, hit, expected) = pressure::<4, true>(errors, true, false, 8, 4);
        assert_eq!(
            (r.syntax_checked, r.syntax_rejected),
            (16, 15),
            "{errors}: {r:?}"
        );
        let hit = hit.unwrap();
        assert_eq!(hit.choices, [3, 3]);
        assert_eq!(hit.payload.raw_bytes, expected);
    }
}
