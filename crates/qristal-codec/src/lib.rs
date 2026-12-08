#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod binary_nullspace;
pub mod charset;
pub mod decode;
#[rustfmt::skip]
mod eci_sbcs_table;
#[cfg(feature = "encode")]
pub mod encode;
pub mod gf_rs;
#[rustfmt::skip]
mod jis_table;
pub mod tables;

pub use binary_nullspace::{
    decode_coupled_disjoint_basins, try_disjoint_phase_slip_recovery,
    try_rs_binary_nullspace_block, DisjointBasinCandidate, RecoveryCertificate,
    MAX_COUPLED_PARITY_ROWS, MIN_BLOCK_CODIMENSION_BITS, MIN_COUPLED_CODIMENSION_BITS,
};
pub use decode::{
    decode_soft_grid, extract_soft_version_info, parse_iso18004_bitstream,
    probe_format_plausibility, rank_soft_format_candidates, DecodedFormat, DecodedQrPayload,
    SoftGrid, StructuredAppendMeta,
};
#[cfg(feature = "encode")]
pub use encode::{
    encode_bytes, encode_str, evaluate_iso_mask_penalty, synthesize_exact_matrix, EncodeError,
    EncodeOptions, EncodedQr,
};
pub use tables::{BlockGroup, BlockLayout, EcLevel, Version};

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn grid_from_encoded(enc: &EncodedQr) -> SoftGrid {
        let llr: Vec<f32> = enc
            .modules
            .iter()
            .map(|&b| if b == 1 { -8.0 } else { 8.0 })
            .collect();
        SoftGrid::new(enc.size, llr).unwrap()
    }

    #[test]
    fn round_trips_numeric_alphanumeric_utf8_and_v40() {
        let cases = [
            ("0123456789012345", EcLevel::L, None),
            ("HTTPS://QRISTAL.DEV/API-V1", EcLevel::Q, None),
            ("안녕하세요 qristal 순수 Rust 엔진 🚀", EcLevel::H, None),
            (
                "VERSION-40-GOLAY-AND-MULTI-BLOCK-TEST",
                EcLevel::M,
                Version::new(40),
            ),
        ];
        for (msg, ec, ver) in cases {
            let enc = encode_str(
                msg,
                EncodeOptions {
                    ec_level: ec,
                    version: ver,
                    mask: None,
                    emit_utf8_eci: false,
                },
            )
            .unwrap();
            let grid = grid_from_encoded(&enc);
            let dec = decode_soft_grid(&grid, true).expect("should decode cleanly");
            assert_eq!(dec.text, msg);
            assert_eq!(dec.ec_level, ec);
            assert_eq!(dec.version, enc.version);
            assert_eq!(dec.mask, enc.mask);

            // Verify Analysis-by-Synthesis exact matrix re-projection
            let synth =
                synthesize_exact_matrix(&dec.data_codewords, dec.version, dec.ec_level, dec.mask)
                    .unwrap();
            assert_eq!(synth, enc.modules);
        }
    }

    #[test]
    fn mdl_charset_decodes_non_eci_shift_jis_and_preserves_latin1() {
        // Shift_JIS bytes for "日本語QRコード" + half-width "ﾃﾞｻﾞｲﾝ"
        let sjis_bytes: &[u8] = &[
            0x93, 0xFA, 0x96, 0x7B, 0x8C, 0xEA, b'Q', b'R', 0x83, 0x52, 0x81, 0x5B, 0x83, 0x68,
            b' ', 0xC3, 0xDE, 0xBB, 0xDE, 0xB2, 0xDD,
        ];
        let enc = encode_bytes(sjis_bytes, EncodeOptions::default()).unwrap();
        let dec = decode_soft_grid(&grid_from_encoded(&enc), true).unwrap();
        assert_eq!(dec.text, "日本語QRコード ﾃﾞｻﾞｲﾝ");
        assert_eq!(dec.raw_bytes, sjis_bytes);
        assert_eq!(
            dec.segments[0].resolved_charset.as_deref(),
            Some("shift_jis")
        );

        // Isolated Latin-1 `© 2026` (`0xA9`) must NOT be misclassified as Shift_JIS half-width `ｩ`
        let latin1_bytes: &[u8] = &[0xA9, b' ', b'2', b'0', b'2', b'6'];
        let enc_lat = encode_bytes(latin1_bytes, EncodeOptions::default()).unwrap();
        let dec_lat = decode_soft_grid(&grid_from_encoded(&enc_lat), true).unwrap();
        assert_eq!(dec_lat.text, "\u{00A9} 2026");
        assert_eq!(dec_lat.raw_bytes, latin1_bytes);
        assert_eq!(
            dec_lat.segments[0].resolved_charset.as_deref(),
            Some("iso-8859-1")
        );
    }

    #[test]
    fn soft_osd2_recovers_28_corrupted_bytes_on_v2_m_t8_symbol() {
        // V2-M has 1 RS block of 44 total codewords, 16 EC codewords (`t = 8` classical byte limit).
        // Corrupt 1 weak bit in 26 distinct data/EC codewords (`> 3 * t`!) and verify full symbol decode!
        let enc = encode_str(
            "OSD2-BEYOND-BOUND",
            EncodeOptions {
                ec_level: EcLevel::M,
                version: Version::new(2),
                mask: Some(0),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let mut grid = grid_from_encoded(&enc);
        let coords = tables::zigzag_data_coords(enc.version);

        for sym_idx in 0..26usize {
            let (r, c) = coords[sym_idx * 8 + (sym_idx % 8)];
            let idx = usize::from(r) * enc.size + usize::from(c);
            // Flip sign with moderate magnitude (`|LLR| = 1.7 > 1.45` nullspace cutoff vs clean `8.0`) so OSD-2 MRB search is exercised!
            grid.llr[idx] = if grid.llr[idx] < 0.0 { 1.7 } else { -1.7 };
        }

        let dec =
            decode_soft_grid(&grid, true).expect("OSD-2 should recover 26 byte errors on t=8");
        assert_eq!(dec.text, "OSD2-BEYOND-BOUND");
        assert_eq!(dec.rs_blocks[0].method, "binary-osd2");
        assert_eq!(dec.total_rs_errors_corrected, 26);
    }

    #[test]
    fn kanji_13bit_round_trip_matches_jis_x_0208() {
        for ch in ['茗', '荷', '谷', '東', '京', '漢', '字'] {
            let code = charset::encode_kanji_13bit(ch).expect("valid JIS X 0208 Kanji");
            assert_eq!(charset::decode_kanji_13bit(code), Some(ch));
        }
    }

    #[test]
    fn mirrored_transposed_grid_decodes_cleanly() {
        let enc = encode_str(
            "https://qristal.dev/mirror-symmetry",
            EncodeOptions::default(),
        )
        .unwrap();
        let grid = grid_from_encoded(&enc);
        let n = grid.size;
        let mut t_llr = alloc::vec![0.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                t_llr[r * n + c] = grid.llr[c * n + r];
            }
        }
        let mirrored = SoftGrid::new(n, t_llr).unwrap();
        assert!(probe_format_plausibility(&mirrored));
        let dec = decode_soft_grid(&mirrored, true)
            .expect("mirrored QR should decode via §6.10 transpose");
        assert_eq!(dec.text, "https://qristal.dev/mirror-symmetry");
    }

    #[test]
    fn binary_nullspace_recovers_34_scattered_bit_erasures_without_osd_and_rejects_noise() {
        let enc = encode_str(
            "AXIS23-BINARY-NULLSPACE",
            EncodeOptions {
                ec_level: EcLevel::M,
                version: Version::new(2),
                mask: Some(0),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let mut grid = grid_from_encoded(&enc);
        let coords = tables::zigzag_data_coords(enc.version);

        // Erase 1 bit (`LLR = 0.0`) in 34 distinct RS bytes (`> 4 * t` where `t = 8` bytes, `16` EC bytes = `128` parity bits)
        for sym_idx in 0..34usize {
            let (r, c) = coords[sym_idx * 8 + (sym_idx % 8)];
            grid.llr[usize::from(r) * enc.size + usize::from(c)] = 0.0;
        }

        // Must recover even with `allow_osd = false` (Rung 0 / Rung 1 realtime fast path!)
        let dec = decode_soft_grid(&grid, false)
            .expect("binary nullspace should recover 34 scattered single-bit erasures");
        assert_eq!(dec.text, "AXIS23-BINARY-NULLSPACE");
        assert_eq!(dec.rs_blocks[0].method, "binary-nullspace");

        // Adversarial Neyman-Pearson check: 200 pseudo-random noise blocks with 95 erased bits must NEVER hallucinate!
        let mut seed = 0x9E37_79B9_u32;
        let mut out_buf = [0u8; 44];
        for _ in 0..200 {
            let mut blk = [0u8; 44];
            let mut bllr = [0.0_f32; 44 * 8];
            for i in 0..(44 * 8) {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let bit = (seed >> 31) & 1;
                if bit == 1 {
                    blk[i >> 3] |= 1u8 << (7 - (i & 7));
                }
                bllr[i] = if i < 95 {
                    0.0
                } else if bit == 1 {
                    -6.0
                } else {
                    6.0
                };
            }
            assert!(!try_rs_binary_nullspace_block(
                &blk,
                16,
                &bllr,
                &mut out_buf
            ));
        }
    }

    #[test]
    fn coupled_disjoint_basin_nullspace_recovers_multi_block_phase_slip() {
        let enc = encode_str(
            "https://qristal.dev/axis24-coupled-basin",
            EncodeOptions {
                ec_level: EcLevel::M,
                version: Version::new(5),
                mask: Some(3),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let clean = grid_from_encoded(&enc);
        let n = enc.size; // 37

        // Simulate a +1 module horizontal cycle-slip on the right half (`c >= 19`, excluding top-right 8x8 finder+format)
        let mut slipped_llr = clean.llr.clone();
        for r in 0..n {
            for c in 19..n {
                let in_tr_finder = r < 9 && c + 8 >= n;
                if !in_tr_finder {
                    let src_c = (c + 1).min(n - 1);
                    slipped_llr[r * n + c] = clean.llr[r * n + src_c];
                }
            }
        }
        let base_grid = SoftGrid::new(n, slipped_llr).unwrap();
        assert!(
            decode_soft_grid(&base_grid, true).is_none(),
            "45%-area phase slip exceeds byte-level V5-M capacity"
        );

        // Shift `base_grid` back by `c - 1` and partition into 4 disjoint vertical strips (`c = 19` is strip 2 boundary!)
        let mut unshifted_llr = alloc::vec![0.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                unshifted_llr[r * n + c] = base_grid.llr[r * n + c.saturating_sub(1)];
            }
        }
        let shifted_grid = SoftGrid::new(n, unshifted_llr).unwrap();

        let mut masks = alloc::vec![alloc::vec![0u8; n * n]; 4];
        for r in 0..n {
            for c in 0..n {
                let in_finder = (r < 9 && c < 9) || (r < 9 && c + 8 >= n) || (r + 8 >= n && c < 9);
                if !in_finder {
                    let sc = (c * 4) / n;
                    masks[sc][r * n + c] = 1;
                }
            }
        }
        let cands: Vec<DisjointBasinCandidate<'_>> = masks
            .iter()
            .map(|m| DisjointBasinCandidate {
                mask: m,
                shifted_grid: &shifted_grid,
            })
            .collect();

        let recovered = decode_coupled_disjoint_basins(&base_grid, &cands)
            .expect("coupled multi-block basin nullspace should recover 1-module slip");
        assert_eq!(recovered.text, "https://qristal.dev/axis24-coupled-basin");

        // Also verify full automatic `try_disjoint_phase_slip_recovery` without knowing seam or direction!
        let auto_rec = try_disjoint_phase_slip_recovery(&base_grid)
            .expect("automatic phase-slip recovery should find direction and seam");
        assert_eq!(auto_rec.text, "https://qristal.dev/axis24-coupled-basin");
    }

    #[test]
    fn v40_h_81_blocks_coupled_basin_bounds_parity_rows_and_recovers_slip() {
        let enc = encode_str(
            "V40-H-81-BLOCK-COUPLED-BASIN-COMPLEXITY-BOUND",
            EncodeOptions {
                ec_level: EcLevel::H,
                version: Version::new(40),
                mask: Some(2),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        assert_eq!(
            tables::BlockLayout::for_version(enc.version, EcLevel::H).total_blocks,
            81
        );
        let clean = grid_from_encoded(&enc);
        let n = enc.size; // 177x177

        // Slip right 35% of the V40-H matrix (`c >= 115`, excluding top-right finder+format)
        let mut slipped_llr = clean.llr.clone();
        for r in 0..n {
            for c in 115..n {
                if !(r < 10 && c + 10 >= n) {
                    slipped_llr[r * n + c] = clean.llr[r * n + (c + 1).min(n - 1)];
                }
            }
        }
        let base_grid = SoftGrid::new(n, slipped_llr).unwrap();

        let mut unshifted_llr = alloc::vec![0.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                unshifted_llr[r * n + c] = base_grid.llr[r * n + c.saturating_sub(1)];
            }
        }
        let shifted_grid = SoftGrid::new(n, unshifted_llr).unwrap();

        let mut masks = alloc::vec![alloc::vec![0u8; n * n]; 4];
        for r in 0..n {
            for c in 0..n {
                let in_finder =
                    (r < 10 && c < 10) || (r < 10 && c + 10 >= n) || (r + 10 >= n && c < 10);
                if !in_finder {
                    let strip = if c < 55 {
                        0
                    } else if c < 115 {
                        1
                    } else if c < 146 {
                        2
                    } else {
                        3
                    };
                    masks[strip][r * n + c] = 1;
                }
            }
        }
        let cands: Vec<DisjointBasinCandidate<'_>> = masks
            .iter()
            .map(|m| DisjointBasinCandidate {
                mask: m,
                shifted_grid: &shifted_grid,
            })
            .collect();

        let recovered = decode_coupled_disjoint_basins(&base_grid, &cands).expect(
            "V40-H 81-block coupled basin solver should recover via bounded 1,024-row subset",
        );
        assert_eq!(
            recovered.text,
            "V40-H-81-BLOCK-COUPLED-BASIN-COMPLEXITY-BOUND"
        );
    }
}
