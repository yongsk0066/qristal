use qristal_codec::{
    gf_rs::{decode_rs_block_bounded_distance, rs_encode_parity},
    rank_soft_format_candidates,
    tables::{format_copy2_coord, masked_format_word, FORMAT_COPY1_COORDS},
    BlockLayout, EcLevel, SoftGrid, Version,
};

const LEVELS: [EcLevel; 4] = [EcLevel::L, EcLevel::M, EcLevel::Q, EcLevel::H];

#[test]
fn both_format_copies_recover_every_pattern_with_up_to_three_bit_flips() {
    let mut grid = SoftGrid::new(21, vec![0.0; 21 * 21]).unwrap();
    let errors: Vec<_> = (0u16..1 << 15).filter(|e| e.count_ones() <= 3).collect();
    for level in LEVELS {
        for mask in 0..8 {
            for &flips in &errors {
                let word = masked_format_word(level, mask) ^ flips;
                for (i, &(r, c)) in FORMAT_COPY1_COORDS.iter().enumerate() {
                    let llr = if word & (1 << (14 - i)) != 0 {
                        -8.0
                    } else {
                        8.0
                    };
                    grid.llr[r * grid.size + c] = llr;
                    let (r2, c2) = format_copy2_coord(grid.size, i);
                    grid.llr[r2 * grid.size + c2] = llr;
                }
                let formats = rank_soft_format_candidates(&grid);
                assert_eq!(formats.len(), 1);
                assert_eq!((formats[0].ec_level, formats[0].mask), (level, mask));
            }
        }
    }
}

#[test]
fn shortened_rs_blocks_recover_errors_and_flagged_erasures() {
    let mut state = 0x52f0_2b39_u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for v in 1..=40 {
        for level in LEVELS {
            let layout = BlockLayout::for_version(Version::new(v).unwrap(), level);
            for group in [Some(layout.group1), layout.group2].into_iter().flatten() {
                let ec = layout.ec_per_block;
                let data: Vec<_> = (0..group.data_count).map(|_| next() as u8).collect();
                let mut original = data.clone();
                original.extend(rs_encode_parity(&data, ec));
                // The explicit-erasure path reserves two parity symbols.
                for (errors, erased) in [(ec / 2, 0), (0, ec - 2), (1, ec - 4)] {
                    let mut observed = original.clone();
                    let mut flags = vec![0; observed.len()];
                    let mut order: Vec<_> = (0..observed.len()).collect();
                    for i in 0..errors + erased {
                        let j = i + next() as usize % (order.len() - i);
                        order.swap(i, j);
                        observed[order[i]] ^= (next() % 255 + 1) as u8;
                        flags[order[i]] = u8::from(i < erased);
                    }
                    let decoded = decode_rs_block_bounded_distance(
                        &observed,
                        ec,
                        &flags,
                        &[],
                        &[],
                        &[],
                        false,
                    )
                    .expect("inside the tested error/erasure radius");
                    assert_eq!(
                        decoded.corrected, original,
                        "V{v} {level:?} e={errors} s={erased}"
                    );
                }
            }
        }
    }
}
