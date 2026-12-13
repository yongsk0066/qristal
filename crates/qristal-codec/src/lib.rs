#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod binary_nullspace;
pub mod block_evidence;
pub mod charset;
pub mod decode;
#[rustfmt::skip]
mod eci_sbcs_table;
#[cfg(feature = "encode")]
pub mod encode;
pub mod gf_rs;
pub mod observability;
#[rustfmt::skip]
mod jis_table;
pub mod quotient_join;
pub mod syndrome;
pub mod tables;
pub mod temporal;

pub use binary_nullspace::{
    decode_coupled_disjoint_basins, decode_coupled_disjoint_basins_certified,
    decode_coupled_disjoint_basins_with_context, evaluate_matrix_geometric_observability,
    try_disjoint_phase_slip_recovery, try_disjoint_phase_slip_recovery_with_context,
    try_disjoint_phase_slip_with_budget, try_disjoint_phase_slip_with_grid,
    try_rs_binary_nullspace_block, try_rs_binary_nullspace_block_with_holdout,
    try_rs_binary_nullspace_block_with_ledger, try_rs_walsh_quotient_optical_block,
    try_rs_walsh_quotient_optical_block_certified, DisjointBasinCandidate, MaskObservabilityEntry,
    ModuleOpticalContext, ParityBudgetDecomposition, RecoveryCertificate, TopologicalConstraintSet,
    MAX_COUPLED_PARITY_ROWS, MIN_BLOCK_CODIMENSION_BITS, MIN_COUPLED_CODIMENSION_BITS,
};
pub use decode::{
    decode_anchored_grid_with_budget, decode_ordered_grid_with_budget,
    decode_punctured_grid_with_budget, decode_reobserved_grid_with_budget, decode_soft_grid,
    decode_soft_grid_with_budget, decode_soft_grid_with_context, extract_soft_version_info,
    parse_iso18004_bitstream, probe_format_plausibility, rank_soft_format_candidates,
    DecodedFormat, DecodedQrPayload, FormatSupport, OrderConflict, OrderRevision, OrderedRead,
    Remeasurement, SoftGrid, StructuredAppendMeta, TailChange,
};
#[cfg(feature = "encode")]
pub use encode::{
    encode_bytes, encode_str, evaluate_iso_mask_penalty, synthesize_exact_matrix, EncodeError,
    EncodeOptions, EncodedQr,
};
pub use quotient_join::{
    rank_marginal_module_gain, search_quotient_join, solve_quotient_syndrome_join,
    solve_quotient_syndrome_join_with_evidence, DisconnectedIsland, IslandShiftOption, JoinLimits,
    JoinReport, JoinStatus, MarginalModuleGain, QuotientJoinHit, QuotientJoinStats,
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
        let (auto_rec, observed) =
            try_disjoint_phase_slip_with_grid(&ModuleOpticalContext::plain(&base_grid), &[])
                .expect("automatic phase-slip recovery should find direction and seam");
        assert_ne!(observed.llr, base_grid.llr);
        assert_eq!(
            decode_soft_grid(&observed, true).unwrap().raw_bytes,
            auto_rec.raw_bytes
        );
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
            "V40-H 81-block coupled basin solver should recover via zero-truncation Schur Quotient",
        );
        assert_eq!(
            recovered.text,
            "V40-H-81-BLOCK-COUPLED-BASIN-COMPLEXITY-BOUND"
        );
    }

    #[test]
    fn v20_h_25_block_interior_pleat_recovers_via_full_block_schur_quotient() {
        let msg = "HTTPS://QRISTAL.DEV/GASI/V20H/25-BLOCK-INTERIOR-PINCHED-PLEAT-RECOVERY";
        let enc = encode_str(
            msg,
            EncodeOptions {
                ec_level: EcLevel::H,
                version: Version::new(20),
                mask: Some(2),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let clean = grid_from_encoded(&enc);
        let n = enc.size; // 97x97, 25 interleaved RS blocks!

        // Interior pinched pleat `[0 | +1 | 0]` on columns `24..73` (`50%` of the 97x97 matrix,
        // corrupting ~22 bytes per RS block > V20-H's t=14 byte capacity across all 25 interleaved blocks!).
        let mut pleated = clean.llr.clone();
        for r in 0..n {
            for c in 24..73 {
                let in_finder = (r < 9 && c < 9) || (r < 9 && c + 9 >= n) || (r + 9 >= n && c < 9);
                if !in_finder {
                    pleated[r * n + c] = clean.llr[r * n + (c + 1).min(n - 1)];
                }
            }
        }
        let base_grid = SoftGrid::new(n, pleated).unwrap();
        assert!(decode_soft_grid(&base_grid, true).is_none());

        let auto_rec = try_disjoint_phase_slip_recovery(&base_grid).expect(
            "8-strip BlockSchurQuotientSolver should recover interior pleat across all 25 blocks",
        );
        assert_eq!(auto_rec.text, msg);

        let obs = evaluate_matrix_geometric_observability(
            enc.version,
            EcLevel::H,
            enc.mask,
            &enc.modules,
        )
        .unwrap();
        assert_eq!(obs.horizontal_slip_rank, 4);
        assert_eq!(obs.vertical_slip_rank, 4);
    }

    #[test]
    fn walsh_quotient_4lane_recovers_heavy_2d_psf_blur_beyond_classical_rs_and_osd2() {
        let msg = "V2H-WALSH-2D";
        let enc = encode_str(
            msg,
            EncodeOptions {
                ec_level: EcLevel::H,
                version: Version::new(2),
                mask: Some(2),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = enc.size; // 25x25 (44 bytes = 352 bits, 28 EC bytes = 224 parity rows -> exercises [u64; 4]!)

        // Build severe `5x5` isotropic Gaussian optical blur PSF (`sigma = 0.92` modules, `FWHM = 2.17` modules)
        // + strong 2D linear illumination gradient + 6 glint-erased modules!
        let mut psf = [0.0_f32; 25];
        let mut psum = 0.0_f32;
        for dr in -2isize..=2 {
            for dc in -2isize..=2 {
                let u = 0.590_f32 * ((dr * dr + dc * dc) as f32);
                let w = 1.0 / (1.0 + u + 0.5 * u * u + (u * u * u) / 6.0);
                psf[((dr + 2) * 5 + (dc + 2)) as usize] = w;
                psum += w;
            }
        }
        for w in &mut psf {
            *w /= psum;
        }

        let s_true: Vec<f32> = enc
            .modules
            .iter()
            .map(|&b| if b == 0 { 1.0_f32 } else { -1.0_f32 })
            .collect();
        let mut y_obs = alloc::vec![0.0_f32; n * n];
        let mut blurred_llr = alloc::vec![0.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                let mut conv = 0.0_f32;
                for dr in -2isize..=2 {
                    let rr = (r as isize + dr).clamp(0, (n - 1) as isize) as usize;
                    for dc in -2isize..=2 {
                        let cc = (c as isize + dc).clamp(0, (n - 1) as isize) as usize;
                        conv += psf[((dr + 2) * 5 + (dc + 2)) as usize] * s_true[rr * n + cc];
                    }
                }
                let grad = 0.32 * ((c as f32) / (n as f32) - 0.5)
                    - 0.28 * ((r as f32) / (n as f32) - 0.5)
                    + 0.20;
                y_obs[r * n + c] = conv + grad;
                blurred_llr[r * n + c] = if tables::is_function_module(enc.version, r, c) {
                    s_true[r * n + c] * 4.0
                } else {
                    (conv + grad * 0.65) * 3.2
                };
            }
        }
        let dcoords = tables::zigzag_data_coords(enc.version);
        for k_i in 0..6 {
            let (mr, mc) = dcoords[(k_i * 31 + 5) % (44 * 8)];
            let cell = usize::from(mr) * n + usize::from(mc);
            blurred_llr[cell] = -s_true[cell] * 0.25;
        }

        let grid = SoftGrid::new(n, blurred_llr).unwrap();
        assert!(
            decode_soft_grid(&grid, true).is_none(),
            "FWHM=2.17-module 2D blur + gradient + 6 glints exceeds 1D OSD-2 & BM capacity without 2D PSF Walsh context"
        );
        let ledger = qristal_hal::VerificationLedger::default();
        let ctx =
            ModuleOpticalContext::with_optical(&grid, Some(&y_obs), Some(&psf), Some(&ledger));
        let dec = decode_soft_grid_with_context(&ctx, true).expect(
            "4-Lane Sparse Walsh-Quotient optical solver should recover heavily blurred V2-H",
        );
        assert_eq!(dec.text, msg);

        // Adversarial anti-hallucination check: 500 PSF-blurred non-codeword impostors with valid finders+format must return None!
        let mut seed = 0x1234_5678_u32;
        for _ in 0..500 {
            let mut fake_s = s_true.clone();
            for &(mr, mc) in &dcoords[..(44 * 8)] {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                fake_s[usize::from(mr) * n + usize::from(mc)] =
                    if (seed >> 31) != 0 { -1.0_f32 } else { 1.0_f32 };
            }
            let mut fake_y = alloc::vec![0.0_f32; n * n];
            let mut fake_llr = grid.llr.clone();
            for r in 0..n {
                for c in 0..n {
                    let mut conv = 0.0_f32;
                    for dr in -2isize..=2 {
                        let rr = (r as isize + dr).clamp(0, (n - 1) as isize) as usize;
                        for dc in -2isize..=2 {
                            let cc = (c as isize + dc).clamp(0, (n - 1) as isize) as usize;
                            conv += psf[((dr + 2) * 5 + (dc + 2)) as usize] * fake_s[rr * n + cc];
                        }
                    }
                    fake_y[r * n + c] = conv + 0.15;
                    if !tables::is_function_module(enc.version, r, c) {
                        fake_llr[r * n + c] = conv * 3.0;
                    }
                }
            }
            let fake_g = SoftGrid::new(n, fake_llr).unwrap();
            let led = qristal_hal::VerificationLedger::default();
            let fctx =
                ModuleOpticalContext::with_optical(&fake_g, Some(&fake_y), Some(&psf), Some(&led));
            assert!(decode_soft_grid_with_context(&fctx, true).is_none());
        }
    }

    #[test]
    fn gict_witness_gauge_invariance_topo_soft_fallback_and_ledger_conservation() {
        let msg = "HTTPS://QRISTAL.DEV/GICT/V5H-WITNESS-GAUGE-AND-TOPO-FALLBACK";
        let enc = encode_str(
            msg,
            EncodeOptions {
                ec_level: EcLevel::H,
                version: Version::new(5),
                mask: Some(0),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = enc.size; // 37
        let clean = grid_from_encoded(&enc);

        // Construct 4 localized basins on V5-H (4 RS blocks, ec=22):
        // - Basin 0 (`r in 14..18, c in 12..18`): genuinely slipped by `+1` column!
        // - Basin 1 (`r in 14..18, c in 18..24`): genuinely slipped by `+1` column!
        // - Basin 2 (`r in 22..26, c in 12..18`): unslipped (`z_2 = 0`), coupled smoothly
        // - Basin 3 (`r in 22..24, c in 20..22`): small 4-module patch whose bits inside seam erasures
        //   create a benign gauge degree of freedom (`D_3^obs = 0` outside `U`, `K_gauge != {0}`, `K_alias = {0}`)!
        let mut warped_llr = clean.llr.clone();
        let mut masks = alloc::vec![alloc::vec![0u8; n * n]; 4];
        for r in 14..18 {
            for c in 12..24 {
                if !tables::is_function_module(enc.version, r, c) {
                    warped_llr[r * n + c] = clean.llr[r * n + (c - 1)];
                    if c < 18 {
                        masks[0][r * n + c] = 1;
                    } else {
                        masks[1][r * n + c] = 1;
                    }
                }
            }
        }
        for r in 22..26 {
            for c in 12..18 {
                if !tables::is_function_module(enc.version, r, c) {
                    masks[2][r * n + c] = 1;
                }
            }
        }
        for r in 22..24 {
            for c in 20..22 {
                if !tables::is_function_module(enc.version, r, c) {
                    masks[3][r * n + c] = 1;
                    // Force `|LLR| <= 0.3` erasure on Basin 3 so `D_3` lies 100% inside `U` (`K_gauge`!)
                    warped_llr[r * n + c] = 0.10;
                }
            }
        }

        let base_grid = SoftGrid::new(n, warped_llr).unwrap();
        let mut shifted_llr = alloc::vec![0.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                shifted_llr[r * n + c] = base_grid.llr[r * n + (c + 1).min(n - 1)];
            }
        }
        let shifted_grid = SoftGrid::new(n, shifted_llr).unwrap();
        let cands: Vec<DisjointBasinCandidate<'_>> = masks
            .iter()
            .map(|m| DisjointBasinCandidate {
                mask: m,
                shifted_grid: &shifted_grid,
            })
            .collect();

        // 1. Valid physical `C_T`: `z_0 = z_1` (Rule T2 smooth intra-pleat coupling) + `z_2 = 0` (Rule T1 anchor pin)
        let mut sound_topo = TopologicalConstraintSet::empty();
        sound_topo.pin_zero(2);
        sound_topo.couple_equal(0, 1);
        let ctx_sound = ModuleOpticalContext::plain(&base_grid).with_topological_code(sound_topo);
        let (dec1, cert1) = decode_coupled_disjoint_basins_certified(&ctx_sound, &cands)
            .expect("GICT Tier-1 witness + gauge-invariant solver must recover V5-H");
        assert_eq!(dec1.text, msg);
        assert_eq!(
            cert1.witness_block_count, 4,
            "all 4 V5-H blocks must be MDS Spatial Witnesses"
        );
        assert_eq!(
            cert1.aliasing_nullity, 0,
            "K_alias must be 0 on all-witness symbol"
        );
        assert!(
            cert1.geometric_distance_lb >= 1,
            "Theorem 5 punctured geometric distance lower bound must be positive"
        );

        // 2. Noisy/misclassified `C_T` (`z_0 = 0` falsely pinned on a slipped basin!):
        //    Tier 1 becomes inconsistent and MUST recover seamlessly via Tier-2 soft fallback!
        let mut noisy_topo = TopologicalConstraintSet::empty();
        noisy_topo.pin_zero(0);
        let ctx_noisy = ModuleOpticalContext::plain(&base_grid).with_topological_code(noisy_topo);
        let (dec2, cert2) = decode_coupled_disjoint_basins_certified(&ctx_noisy, &cands)
            .expect("Noisy T z* != b must recover cleanly via Tier-2 soft fallback");
        assert_eq!(dec2.text, msg);
        assert_eq!(cert2.topological_rank_gain, 0);

        // 3. Theorem 6 Two-Phase Multi-Block Ledger Conservation:
        //    A misaligned multi-block pose with corrupted blocks & format errors in fast mode (`allow_osd = false`)
        //    must be pre-rejected in Phase A with ZERO `VerificationLedger` trials burned!
        let mut garbage_llr = clean.llr.clone();
        for (i, slot) in garbage_llr.iter_mut().enumerate() {
            if !tables::is_function_module(enc.version, i / n, i % n) && (i % 3 != 0) {
                *slot = if (i & 1) == 0 { 0.25 } else { -0.25 };
            }
        }
        let garbage_grid = SoftGrid::new(n, garbage_llr).unwrap();
        let led_guard = qristal_hal::VerificationLedger::default();
        let g_ctx = ModuleOpticalContext::with_ledger(&garbage_grid, Some(&led_guard));
        assert!(decode_soft_grid_with_context(&g_ctx, false).is_none());
        assert_eq!(
            led_guard.trials(),
            0,
            "Phase A multi-block deterministic pre-reject must burn 0 VerificationLedger trials"
        );
    }

    #[test]
    fn refinement_rust_kernel_matches_exhaustive_codeword_quotient_and_consistent_wrong_topo_fallback(
    ) {
        let msg_true = "HTTPS://QRISTAL.DEV/GICT/REFINEMENT-TRUE-PAYLOAD";
        let version = Version::new(5).unwrap();
        let ec_level = EcLevel::H;
        let qr_mask = 0u8;
        let enc_true = encode_str(
            msg_true,
            EncodeOptions {
                ec_level,
                version: Some(version),
                mask: Some(qr_mask),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = enc_true.size;
        let clean_true = grid_from_encoded(&enc_true);
        let layout = tables::BlockLayout::for_version(version, ec_level);
        let coords = tables::zigzag_data_coords(version);

        // Helper building a 100% valid 4-block V5-H RS codeword SoftGrid from raw `data_cw`
        let build_rs_codeword_grid = |data_cw: &[u8]| -> SoftGrid {
            let mut data_blocks: Vec<&[u8]> = Vec::with_capacity(layout.total_blocks);
            let mut ec_blocks: Vec<Vec<u8>> = Vec::with_capacity(layout.total_blocks);
            let mut pos = 0usize;
            for bi in 0..layout.total_blocks {
                let (d_cnt, _) = layout.block_spec(bi);
                let slice = &data_cw[pos..(pos + d_cnt)];
                pos += d_cnt;
                ec_blocks.push(gf_rs::rs_encode_parity(slice, layout.ec_per_block));
                data_blocks.push(slice);
            }
            let max_d = layout
                .group2
                .map_or(layout.group1.data_count, |g2| g2.data_count);
            let mut interleaved = Vec::with_capacity(layout.total_codewords);
            for col in 0..max_d {
                for b in &data_blocks {
                    if col < b.len() {
                        interleaved.push(b[col]);
                    }
                }
            }
            for col in 0..layout.ec_per_block {
                for ec in &ec_blocks {
                    interleaved.push(ec[col]);
                }
            }
            let mut llr = clean_true.llr.clone();
            for (bit_idx, &(ru, cu)) in coords.iter().enumerate() {
                let r = usize::from(ru);
                let c = usize::from(cu);
                let byte_idx = bit_idx >> 3;
                let unmasked_bit = if byte_idx < interleaved.len() {
                    (interleaved[byte_idx] >> (7 - (bit_idx & 7))) & 1
                } else {
                    0
                };
                let masked_bit = unmasked_bit ^ u8::from(tables::mask_bit(qr_mask, r, c));
                llr[r * n + c] = if masked_bit == 0 { 4.0 } else { -4.0 };
            }
            SoftGrid::new(n, llr).unwrap()
        };

        // Construct `c_alias`: a distinct valid 4-block V5-H RS codeword (`> 22` changed symbols per block,
        // so ZERO blocks satisfy MDS Spatial Witness!) whose leading ISO mode nibble is `0b1101` / `0b1111`
        // (`0xFF`, invalid ISO/IEC 18004 mode indicator so `parse_iso18004_bitstream` rejects `c_alias`).
        let mut invalid_iso_data = alloc::vec![0u8; layout.total_data_codewords];
        invalid_iso_data[0] = 0xFF;
        for (i, slot) in invalid_iso_data.iter_mut().enumerate().skip(1) {
            *slot = ((i * 73 + 19) & 0xFF) as u8 ^ 0xA5;
        }
        let alias_grid = build_rs_codeword_grid(&invalid_iso_data);

        // Partition non-function modules into 3 disjoint basins:
        // - Basin 2 (`4` interior modules where `clean_true != alias_grid` is NOT touched): genuinely slipped (`z_2 = 1`)
        //   plus 1 seam bit corrupted so `e_tier > 0` is exercised!
        // - Basin 1 (`2` erased seam modules `|LLR| = 0.08` with inverted `alt_grid`): pure `K_gauge` (`F n_1 == 0`)!
        // - Basin 0: all remaining modules where `alias_grid` and `clean_true` differ (`> 22` symbols/block, `G_0 \in im(E)` / `ker(\pi)` -> `k_alias = 1`)!
        let mut masks = alloc::vec![alloc::vec![0u8; n * n]; 3];
        let mut base_llr = alias_grid.llr.clone();
        let mut alt0_llr = clean_true.llr.clone();
        let mut alt1_llr = alias_grid.llr.clone();
        let mut alt2_llr = clean_true.llr.clone();

        // Pick 2 non-function modules for Basin 1 (pure gauge inside erasure set `U`) and 6 for Basin 2 (slipped witness patch)
        let mut b1_cells = Vec::new();
        let mut b2_cells = Vec::new();
        for &(ru, cu) in coords.iter().take(layout.total_codewords * 8) {
            let cell = usize::from(ru) * n + usize::from(cu);
            if (alias_grid.llr[cell] < 0.0) == (clean_true.llr[cell] < 0.0) {
                if b1_cells.len() < 2 {
                    b1_cells.push(cell);
                } else if b2_cells.len() < 6 {
                    b2_cells.push(cell);
                }
            }
        }
        assert_eq!(b1_cells.len(), 2);
        assert_eq!(b2_cells.len(), 6);

        for &cell in &b1_cells {
            masks[1][cell] = 1;
            // Weak `|LLR| = 0.08` places Basin 1 inside `U_b` (`D_1` supported 100% inside `U`, so `z_1` is pure `K_gauge`!)
            base_llr[cell] = 0.08;
            alt1_llr[cell] = -0.08;
        }
        for (idx, &cell) in b2_cells.iter().enumerate() {
            masks[2][cell] = 1;
            // Flip all 6 modules of Basin 2 in `base_llr` so `z_2 = 1` restores `clean_true[cell]`;
            // corrupt `idx == 0` in BOTH `base_llr` and `alt2_llr` (`|LLR| = 0.05`) so `e_tier == 0` cannot solve without `E`!
            if idx == 0 {
                base_llr[cell] = -clean_true.llr[cell].signum() * 0.05;
                alt2_llr[cell] = -clean_true.llr[cell].signum() * 0.05;
            } else {
                base_llr[cell] = -clean_true.llr[cell];
                alt2_llr[cell] = clean_true.llr[cell];
            }
        }
        for &(ru, cu) in coords.iter().take(layout.total_codewords * 8) {
            let cell = usize::from(ru) * n + usize::from(cu);
            if masks[1][cell] == 0
                && masks[2][cell] == 0
                && (alias_grid.llr[cell] < 0.0) != (clean_true.llr[cell] < 0.0)
            {
                masks[0][cell] = 1;
                alt0_llr[cell] = clean_true.llr[cell];
            }
        }

        let base_grid = SoftGrid::new(n, base_llr).unwrap();
        let g0 = SoftGrid::new(n, alt0_llr).unwrap();
        let g1 = SoftGrid::new(n, alt1_llr).unwrap();
        let g2 = SoftGrid::new(n, alt2_llr).unwrap();
        let cands = [
            DisjointBasinCandidate {
                mask: &masks[0],
                shifted_grid: &g0,
            },
            DisjointBasinCandidate {
                mask: &masks[1],
                shifted_grid: &g1,
            },
            DisjointBasinCandidate {
                mask: &masks[2],
                shifted_grid: &g2,
            },
        ];

        // 1. Exhaustive Brute-Force Reference Oracle over all `z = (z_0, z_1, z_2) \in {0, 1}^3`:
        //    For each `z`, toggle the non-erased modules (`|LLR| > 1.15`) according to `z` and solve single-erasure
        //    RS parity across all 4 blocks to count distinct valid RS codewords reachable in `{0, 1}^3`!
        let mut distinct_valid_codewords: Vec<Vec<u8>> = Vec::new();
        let mut valid_z_count = 0usize;
        for z_mask in 0..8u8 {
            let mut trial_llr = base_grid.llr.clone();
            for b_i in 0..3 {
                if ((z_mask >> b_i) & 1) != 0 {
                    for cell in 0..(n * n) {
                        if masks[b_i][cell] != 0 {
                            trial_llr[cell] = cands[b_i].shifted_grid.llr[cell];
                        }
                    }
                }
            }
            // Repair the single erased seam bit `b2_cells[0]` over its 2 binary assignments `{+4.0, -4.0}`
            for sign in [4.0_f32, -4.0_f32] {
                let mut full_llr = trial_llr.clone();
                for &c1 in &b1_cells {
                    // Gauge bits in `b1_cells` must match `c_alias` (if `z_0==0`) or `clean_true` (if `z_0==1`), which are equal on `b1_cells`!
                    full_llr[c1] = clean_true.llr[c1];
                }
                full_llr[b2_cells[0]] = sign;
                // Extract 4 RS blocks and check exact GF(256) syndromes
                let mut stream = alloc::vec![0u8; layout.total_codewords];
                for (bit_idx, &(ru, cu)) in
                    coords.iter().take(layout.total_codewords * 8).enumerate()
                {
                    let r = usize::from(ru);
                    let c = usize::from(cu);
                    let bit = u8::from(full_llr[r * n + c] < 0.0)
                        ^ u8::from(tables::mask_bit(qr_mask, r, c));
                    if bit != 0 {
                        stream[bit_idx >> 3] |= 1u8 << (7 - (bit_idx & 7));
                    }
                }
                let max_d = layout
                    .group2
                    .map_or(layout.group1.data_count, |g2| g2.data_count);
                let mut blks: Vec<Vec<u8>> = (0..layout.total_blocks)
                    .map(|bi| alloc::vec![0u8; layout.block_spec(bi).1])
                    .collect();
                let mut sp = 0usize;
                for col in 0..max_d {
                    for (bi, blk) in blks.iter_mut().enumerate() {
                        if col < layout.block_spec(bi).0 {
                            blk[col] = stream[sp];
                            sp += 1;
                        }
                    }
                }
                for col in 0..layout.ec_per_block {
                    for (bi, blk) in blks.iter_mut().enumerate() {
                        let d_cnt = layout.block_spec(bi).0;
                        blk[d_cnt + col] = stream[sp];
                        sp += 1;
                    }
                }
                let mut syn = [0u8; 68];
                if blks
                    .iter()
                    .all(|blk| gf_rs::compute_syndromes(blk, layout.ec_per_block, &mut syn))
                {
                    valid_z_count += 1;
                    if !distinct_valid_codewords.contains(&stream) {
                        distinct_valid_codewords.push(stream);
                    }
                }
            }
        }
        assert_eq!(
            valid_z_count, 4,
            "brute-force spatial fiber must contain 4 valid z assignments: z_2=1, z_0 in {{0,1}}, z_1 in {{0,1}}"
        );
        assert_eq!(
            distinct_valid_codewords.len(),
            2,
            "exact codeword quotient must contain N_codeword = 2^1 = 2 distinct valid RS codewords"
        );

        // 2. Consistent-But-Wrong Tier-1 Topological Pin (`pin_zero(0)` -> `z_0 = 0`):
        //    Tier 1 is ALGEBRAICALLY CONSISTENT (`z = (0, 0, 1)` produces valid RS codeword `c_alias`!),
        //    fails ISO/IEC 18004 bitstream grammar (`mode = 0xF`), and MUST fall through end-to-end to Tier-2
        //    unpinned `global_q`, which computes exact `aliasing_nullity == 1` (`2^1 == 2 == distinct_valid_codewords.len()`!)
        //    with `witness_block_count == 0` and recovers `msg_true`!
        let mut wrong_consistent_topo = TopologicalConstraintSet::empty();
        wrong_consistent_topo.pin_zero(0);
        let ctx_consistent_wrong =
            ModuleOpticalContext::plain(&base_grid).with_topological_code(wrong_consistent_topo);
        let (dec, cert) =
            decode_coupled_disjoint_basins_certified(&ctx_consistent_wrong, &cands)
                .expect("Consistent-but-wrong Tier-1 pin must fall back end-to-end to Tier-2 unpinned global_q and recover msg_true");
        assert_eq!(dec.text, msg_true);
        assert_eq!(
            cert.witness_block_count, 0,
            "non-witness regime: 0 blocks satisfy MDS Spatial Witness"
        );
        assert_eq!(
            1usize << cert.aliasing_nullity,
            distinct_valid_codewords.len(),
            "production Rust rank(F N_K) must match brute-force N_codeword = 2^{{k_alias}} = 2"
        );
        assert!(
            cert.benign_gauge_nullity >= 1,
            "Basin 1 pure gauge variable must be counted in K_gauge = K \\cap ker F"
        );
        assert_eq!(
            cert.topological_rank_gain, 0,
            "recovery must originate from Tier-2 unpinned fallback (rank gain 0)"
        );

        // 3. Ambiguous Dual-Valid-ISO Safety Gate:
        //    If BOTH `z_0 = 0` and `z_0 = 1` correspond to distinct valid ISO/IEC 18004 QR payloads
        //    passing all RS + anchor gates, `BlockSchurQuotientSolver` must refuse to guess (`None`)!
        let enc_second = encode_str(
            "HTTPS://QRISTAL.DEV/GICT/SECOND-VALID-ISO",
            EncodeOptions {
                ec_level,
                version: Some(version),
                mask: Some(qr_mask),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let second_grid = grid_from_encoded(&enc_second);
        let mut amb_masks = alloc::vec![alloc::vec![0u8; n * n]; 2];
        let mut amb_base = second_grid.llr.clone();
        let mut amb_alt1 = clean_true.llr.clone();
        for (idx, &cell) in b2_cells.iter().enumerate() {
            if (second_grid.llr[cell] < 0.0) == (clean_true.llr[cell] < 0.0) {
                amb_masks[1][cell] = 1;
                if idx == 0 {
                    amb_base[cell] = -clean_true.llr[cell].signum() * 0.05;
                    amb_alt1[cell] = -clean_true.llr[cell].signum() * 0.05;
                } else {
                    amb_base[cell] = -clean_true.llr[cell];
                    amb_alt1[cell] = clean_true.llr[cell];
                }
            }
        }
        for &(ru, cu) in coords.iter().take(layout.total_codewords * 8) {
            let cell = usize::from(ru) * n + usize::from(cu);
            if amb_masks[1][cell] == 0
                && (second_grid.llr[cell] < 0.0) != (clean_true.llr[cell] < 0.0)
            {
                amb_masks[0][cell] = 1;
            }
        }
        let amb_base_grid = SoftGrid::new(n, amb_base).unwrap();
        let amb_g1 = SoftGrid::new(n, amb_alt1).unwrap();
        let amb_cands = [
            DisjointBasinCandidate {
                mask: &amb_masks[0],
                shifted_grid: &clean_true,
            },
            DisjointBasinCandidate {
                mask: &amb_masks[1],
                shifted_grid: &amb_g1,
            },
        ];
        assert!(
            decode_coupled_disjoint_basins_certified(
                &ModuleOpticalContext::plain(&amb_base_grid),
                &amb_cands
            )
            .is_none(),
            "two distinct valid ISO payloads in quotient fiber must be rejected rather than risking a misdecode"
        );
    }

    #[test]
    fn iso18004_finder_stencils_exact_symmetry_across_v1_to_v40() {
        let expected_7x7 = |r: usize, c: usize| -> u8 {
            let dark = r == 0
                || r == 6
                || c == 0
                || c == 6
                || ((2..=4).contains(&r) && (2..=4).contains(&c));
            u8::from(dark)
        };
        for v_num in 1..=40u8 {
            let ver = Version(v_num);
            let n = ver.matrix_size();
            for lr in 0..7 {
                for lc in 0..7 {
                    let want = Some(expected_7x7(lr, lc));
                    assert_eq!(tables::fixed_function_bit(ver, lr, lc), want, "TL v{v_num}");
                    assert_eq!(
                        tables::fixed_function_bit(ver, lr, n - 7 + lc),
                        want,
                        "TR v{v_num} ({lr},{lc})"
                    );
                    assert_eq!(
                        tables::fixed_function_bit(ver, n - 7 + lr, lc),
                        want,
                        "BL v{v_num} ({lr},{lc})"
                    );
                }
            }
            // Verify 8th-module white separators around all 3 finders
            for k in 0..8 {
                assert_eq!(tables::fixed_function_bit(ver, 7, k), Some(0));
                assert_eq!(tables::fixed_function_bit(ver, k, 7), Some(0));
                assert_eq!(tables::fixed_function_bit(ver, 7, n - 8 + k), Some(0));
                assert_eq!(tables::fixed_function_bit(ver, k, n - 8), Some(0));
                assert_eq!(tables::fixed_function_bit(ver, n - 8, k), Some(0));
                assert_eq!(tables::fixed_function_bit(ver, n - 8 + k, 7), Some(0));
            }
        }
    }

    #[test]
    fn meet_in_the_middle_quotient_syndrome_join_solves_six_islands_and_ranks_marginal_gain() {
        let msg = "HTTPS://QRISTAL.DEV/V04/MITM-QUOTIENT-SYNDROME-JOIN";
        let enc = encode_str(
            msg,
            EncodeOptions {
                ec_level: EcLevel::M,
                version: Version::new(5),
                mask: Some(2),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = enc.size; // 37x37
        let clean = grid_from_encoded(&enc);

        let build_shifted = |dr: isize, dc: isize| -> SoftGrid {
            let mut llr = alloc::vec![0.0_f32; n * n];
            for r in 0..n {
                let sr = (r as isize + dr).clamp(0, (n - 1) as isize) as usize;
                for c in 0..n {
                    let sc = (c as isize + dc).clamp(0, (n - 1) as isize) as usize;
                    llr[r * n + c] = clean.llr[sr * n + sc];
                }
            }
            SoftGrid { size: n, llr }
        };

        // 6 spatially disjoint interior islands (`2x3` tiles), each with 5 discrete shift candidates
        // (`5^6 = 15,625` total combinations -> `125 + 125` MITM evaluations!).
        let shift_defs: [(isize, isize); 5] = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)];
        let true_choice = [1usize, 3, 2, 4, 1, 2]; // non-trivial shift on every island!
        let mut base_llr = clean.llr.clone();
        let mut island_masks = alloc::vec![alloc::vec![0u8; n * n]; 6];

        for (ii, &(r0, c0)) in [
            (10usize, 10usize),
            (10, 18),
            (10, 26),
            (20, 10),
            (20, 18),
            (20, 26),
        ]
        .iter()
        .enumerate()
        {
            let (tdr, tdc) = shift_defs[true_choice[ii]];
            for r in r0..(r0 + 7).min(n - 1) {
                for c in c0..(c0 + 7).min(n - 1) {
                    if !tables::is_function_module(enc.version, r, c) {
                        island_masks[ii][r * n + c] = 1;
                        // Corrupt `base_llr` by inverse true shift so applying `(tdr, tdc)` restores `clean`!
                        let sr = (r as isize - tdr).clamp(0, (n - 1) as isize) as usize;
                        let sc = (c as isize - tdc).clamp(0, (n - 1) as isize) as usize;
                        base_llr[r * n + c] = clean.llr[sr * n + sc];
                    }
                }
            }
        }
        // Also add a 12-module seam erasure collar outside the islands to exercise `\pi_U` quotient projection
        let mut erasure_mask = alloc::vec![0u8; n * n];
        let mut seam_cands = Vec::new();
        for c in 10..26 {
            let r = 18usize;
            if !tables::is_function_module(enc.version, r, c) {
                erasure_mask[r * n + c] = 1;
                base_llr[r * n + c] = -base_llr[r * n + c]; // inverted seam noise!
                seam_cands.push((r as u8, c as u8));
            }
        }

        let base_grid = SoftGrid::new(n, base_llr).unwrap();
        assert!(
            decode_soft_grid(&base_grid, false).is_none(),
            "6 shifted islands + inverted seam exceed plain bounded-distance decoding"
        );

        let island_candidate_grids: Vec<Vec<SoftGrid>> = (0..6)
            .map(|ii| {
                let (tdr, tdc) = shift_defs[true_choice[ii]];
                shift_defs
                    .iter()
                    .map(|&(dr, dc)| {
                        // Candidate shift `(dr, dc)` samples physical island at `(r + dr - tdr, c + dc - tdc)`
                        // so when `(dr, dc) == (tdr, tdc)`, all modules inside island `ii` align with `clean`!
                        build_shifted(dr - tdr, dc - tdc)
                    })
                    .collect()
            })
            .collect();

        let opt_lists: Vec<Vec<IslandShiftOption<'_>>> = (0..6)
            .map(|ii| {
                shift_defs
                    .iter()
                    .enumerate()
                    .map(|(oi, &(dr, dc))| IslandShiftOption {
                        du: dc as i8,
                        dv: dr as i8,
                        grid: &island_candidate_grids[ii][oi],
                        prior_cost: if oi == 0 { 0.0 } else { 0.25 },
                    })
                    .collect()
            })
            .collect();
        let islands: Vec<DisconnectedIsland<'_>> = (0..6)
            .map(|ii| DisconnectedIsland {
                mask: &island_masks[ii],
                options: &opt_lists[ii],
            })
            .collect();

        let ledger = qristal_hal::VerificationLedger::default();
        let ctx = ModuleOpticalContext::with_ledger(&base_grid, Some(&ledger));
        let hit = solve_quotient_syndrome_join_with_evidence(&ctx, &erasure_mask, &islands)
            .expect("MITM quotient syndrome join must recover all 6 shifted islands");
        assert_eq!(hit.choices, true_choice);
        assert_eq!(
            decode_soft_grid(&hit.soft_grid, true).unwrap().raw_bytes,
            hit.payload.raw_bytes
        );
        for (i, &erased) in erasure_mask.iter().enumerate() {
            if erased != 0 {
                assert_eq!(hit.soft_grid.llr[i], 0.0);
            }
        }
        assert_eq!(hit.payload.text, msg);
        let stats = hit.stats;
        assert_eq!(stats.left_states, 125);
        assert_eq!(stats.right_states, 125);
        assert!(stats.quotient_key_bits >= 32);

        // Verify Active Marginal Module Gain Oracle (`rank_marginal_module_gain`)
        let gains = rank_marginal_module_gain(enc.version, EcLevel::M, &erasure_mask, &seam_cands);
        assert_eq!(gains.len(), seam_cands.len());
        assert!(
            gains.iter().any(|g| g.parity_rank_gain == 1),
            "non-redundant seam erasures must report parity_rank_gain == 1"
        );
    }
}
