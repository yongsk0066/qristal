#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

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
            // Flip sign with weak glint magnitude (`|LLR| = 0.7` vs clean `8.0`)
            grid.llr[idx] = if grid.llr[idx] < 0.0 { 0.7 } else { -0.7 };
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
}
