use alloc::format;
mod ordered;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
pub use ordered::{
    decode_anchored_grid_with_budget, decode_ordered_grid_with_budget,
    decode_punctured_grid_with_budget, decode_reobserved_grid_with_budget, FormatSupport,
    OrderConflict, OrderRevision, OrderedRead, Remeasurement, TailChange,
};
use qristal_trace::{RsBlockTrace, SegmentTrace};

use crate::binary_nullspace::{
    try_rs_walsh_quotient_optical_block_certified, ModuleOpticalContext,
};
use crate::charset::{decode_byte_segment, decode_kanji_13bit, is_supported_eci};
use crate::gf_rs::{
    decode_rs_block_adaptive_rescue_with_holdout, decode_rs_block_bounded_distance,
    is_block_adaptive_rescue_feasible, RsBlockOutcome,
};
use crate::tables::{
    character_count_bits, format_copy2_coord, mask_bit, visit_finders, visit_fixed_function_bits,
    zigzag_data_coords, BlockLayout, EcLevel, Version, ALPHANUMERIC_CHARS, FORMAT_COPY1_COORDS,
    FORMAT_INFO_MASK, FORMAT_WORDS, VERSION_WORDS,
};

/// Signed module log-likelihood ratio grid (`LLR < 0.0` => dark `1`, `LLR > 0.0` => light `0`, `LLR == 0.0` => erasure).
#[derive(Clone, Debug)]
pub struct SoftGrid {
    pub size: usize,
    pub llr: Vec<f32>,
}

impl SoftGrid {
    #[inline]
    pub fn new(size: usize, llr: Vec<f32>) -> Option<Self> {
        Version::from_matrix_size(size)?;
        if llr.len() < size * size {
            return None;
        }
        Some(Self { size, llr })
    }

    /// Constructs a `SoftGrid` from a tri-state matrix (`1` = dark, `0` = light, `-1` = unknown/erasure).
    pub fn from_tristate(size: usize, tri: &[i8]) -> Option<Self> {
        Version::from_matrix_size(size)?;
        if tri.len() < size * size {
            return None;
        }
        let mut llr = Vec::with_capacity(size * size);
        for &cell in &tri[..size * size] {
            llr.push(match cell {
                1 => -6.0,
                0 => 6.0,
                _ => 0.0,
            });
        }
        Some(Self { size, llr })
    }

    #[inline]
    pub fn to_tristate(&self, erasure_band: f32) -> Vec<i8> {
        self.llr[..self.size * self.size]
            .iter()
            .map(|&l| {
                if l.abs() <= erasure_band {
                    -1
                } else if l < 0.0 {
                    1
                } else {
                    0
                }
            })
            .collect()
    }

    /// Computes fraction of fixed ISO function modules (`finders + separators + timing + alignment`)
    /// matching the expected dark/light polarity (`0.0..=1.0`).
    pub fn structure_match_ratio(&self, erasure_band: f32) -> (usize, usize) {
        let Some(ver) = Version::from_matrix_size(self.size) else {
            return (0, 0);
        };
        let mut matches = 0usize;
        let mut total = 0usize;
        visit_fixed_function_bits(ver, |r, c, gt| {
            total += 1;
            let l = self.llr[r * self.size + c];
            matches += usize::from(l.abs() > erasure_band && u8::from(l < 0.) == gt);
        });
        (matches, total)
    }

    /// Computes fraction of the `3 x 8x8 = 192` anchored corner finder + white-separator modules
    /// matching ISO/IEC 18004 dark/light polarity (`0.0..=1.0`).
    /// Distinguishes genuine 3-finder QR poses (`>= 0.70..0.99` even under extreme barrel/cylinder/crease)
    /// from coin-flip random clutter/Moiré triangles (`~0.50`) in `< 2 us`!
    pub fn corner_finder_match_ratio(&self, erasure_band: f32) -> f64 {
        if Version::from_matrix_size(self.size).is_none() {
            return 0.;
        }
        let mut matches = 0usize;
        visit_finders(self.size, |r, c, gt| {
            let l = self.llr[r * self.size + c];
            matches += usize::from(l.abs() > erasure_band && u8::from(l < 0.) == gt);
        });
        (matches as f64) / (3. * 8. * 8.)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodedFormat {
    pub ec_level: EcLevel,
    pub mask: u8,
    pub hamming_errors: u8,
    pub score: f32,
}

/// Fast plausibility pre-gate checking whether either 15-bit format copy (in normal OR ISO/IEC 18004 §6.10
/// mirrored/transposed orientation) correlates with any valid BCH(15,5) word.
pub fn probe_format_plausibility(grid: &SoftGrid) -> bool {
    if rank_soft_format_candidates_oriented(grid, false)
        .first()
        .is_some_and(|f| f.hamming_errors <= 4 && f.score > 2.0)
    {
        return true;
    }
    rank_soft_format_candidates_oriented(grid, true)
        .first()
        .is_some_and(|f| f.hamming_errors <= 4 && f.score > 2.0)
}

/// Ranks up to top-3 Soft-ML BCH(15,5) `(ec_level, mask)` candidates across Copy 1, Copy 2, and Joint LLR sum.
pub fn rank_soft_format_candidates(grid: &SoftGrid) -> Vec<DecodedFormat> {
    rank_soft_format_candidates_oriented(grid, false)
}

fn rank_soft_format_candidates_oriented(grid: &SoftGrid, transposed: bool) -> Vec<DecodedFormat> {
    let size = grid.size;
    if size < 21 || grid.llr.len() < size * size {
        return Vec::new();
    }
    let mut l1 = [0.0_f32; 15];
    let mut l2 = [0.0_f32; 15];
    for i in 0..15 {
        let (r1, c1) = FORMAT_COPY1_COORDS[i];
        let (r2, c2) = format_copy2_coord(size, i);
        if transposed {
            l1[i] = grid.llr[c1 * size + r1];
            l2[i] = grid.llr[c2 * size + r2];
        } else {
            l1[i] = grid.llr[r1 * size + c1];
            l2[i] = grid.llr[r2 * size + c2];
        }
    }

    // The two Hamming balls are tested before any soft scoring. Each
    // copy's erasures are independent of the candidate word. At distance
    // seven, at most one word per copy can satisfy 2e + s <= 6.
    let pack = |copy: &[f32; 15]| {
        let mut dark = 0u16;
        let mut erased = 0u16;
        for &v in copy {
            dark = (dark << 1) | u16::from(v < 0.);
            erased = (erased << 1) | u16::from(v.abs() <= 0.05);
        }
        (dark, erased)
    };
    let (a, ea) = pack(&l1);
    let (b, eb) = pack(&l2);
    let mut cands = Vec::new();
    for &word in &FORMAT_WORDS {
        let masked_word = word ^ FORMAT_INFO_MASK;
        let err_1 = ((a ^ masked_word) & !ea).count_ones();
        let err_2 = ((b ^ masked_word) & !eb).count_ones();
        if 2 * err_1 + ea.count_ones() > 6 && 2 * err_2 + eb.count_ones() > 6 {
            continue;
        }
        let mut sc_joint = 0.0_f32;
        let mut sc_1 = 0.0_f32;
        let mut sc_2 = 0.0_f32;
        for bit_i in 0..15 {
            let want_one = ((masked_word >> (14 - bit_i)) & 1) != 0;
            let sign = if want_one { -1.0_f32 } else { 1.0_f32 };
            sc_1 += sign * l1[bit_i];
            sc_2 += sign * l2[bit_i];
            sc_joint += sign * (l1[bit_i] + l2[bit_i]);
        }
        let best_score = sc_joint.max(sc_1 * 1.45).max(sc_2 * 1.45);
        let min_err = err_1.min(err_2) as u8;
        let data = (word >> 10) as u8;
        cands.push(DecodedFormat {
            ec_level: EcLevel::from_format_bits(data >> 3),
            mask: data & 0b111,
            hamming_errors: min_err,
            score: best_score,
        });
    }

    cands.sort_by(|a, b| b.score.total_cmp(&a.score));
    cands.truncate(3);
    cands
}

/// Extracts Soft-ML Golay(18,6) version (`7..=40`) from bottom-left and top-right `6x3` blocks.
pub fn extract_soft_version_info(grid: &SoftGrid) -> Option<(Version, u8, f32)> {
    let size = grid.size;
    if size < 45 || grid.llr.len() < size * size {
        return None;
    }
    let mut b1 = [0.0_f32; 18];
    let mut b2 = [0.0_f32; 18];
    for col in 0..6 {
        for row in 0..3 {
            let idx = col * 3 + row;
            b1[idx] = grid.llr[(size - 11 + row) * size + col];
        }
    }
    for row in 0..6 {
        for col in 0..3 {
            let idx = row * 3 + col;
            b2[idx] = grid.llr[row * size + (size - 11 + col)];
        }
    }

    let mut best: Option<(Version, u8, f32)> = None;
    for (vi, &vw) in VERSION_WORDS.iter().enumerate() {
        let ver = Version((vi + 7) as u8);
        let mut sc1 = 0.0_f32;
        let mut sc2 = 0.0_f32;
        let mut e1 = 0u8;
        let mut e2 = 0u8;
        for i in 0..18 {
            let want_one = ((vw >> i) & 1) != 0;
            let s = if want_one { -1.0_f32 } else { 1.0_f32 };
            sc1 += s * b1[i];
            sc2 += s * b2[i];
            if b1[i].abs() > 0.05 && (b1[i] < 0.0) != want_one {
                e1 += 1;
            }
            if b2[i].abs() > 0.05 && (b2[i] < 0.0) != want_one {
                e2 += 1;
            }
        }
        let min_e = e1.min(e2);
        let sc = (sc1 + sc2).max(sc1 * 1.5).max(sc2 * 1.5);
        if min_e <= 3 && sc > 12.0 && best.is_none_or(|(_, _, b_sc)| sc > b_sc) {
            best = Some((ver, min_e, sc));
        }
    }
    best
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StructuredAppendMeta {
    pub symbol_index: u8,
    pub total_symbols: u8,
    pub parity: u8,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedQrPayload {
    pub transposed: bool,
    pub text: String,
    pub raw_bytes: Vec<u8>,
    pub data_codewords: Vec<u8>,
    pub version: Version,
    pub ec_level: EcLevel,
    pub mask: u8,
    pub format_errors: u8,
    pub total_rs_errors_corrected: usize,
    pub structured_append: Option<StructuredAppendMeta>,
    pub fnc1_first_position: bool,
    pub fnc1_second_indicator: Option<String>,
    pub segments: Vec<SegmentTrace>,
    pub rs_blocks: Vec<RsBlockTrace>,
    pub unmasked_bits: Vec<u8>,
}

struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        (self.bytes.len() * 8).saturating_sub(self.bit_pos)
    }

    fn read_bits(&mut self, count: usize) -> Option<u32> {
        if count == 0 {
            return Some(0);
        }
        if count > 32 || self.remaining() < count {
            return None;
        }
        let mut acc = 0u32;
        for _ in 0..count {
            let byte_idx = self.bit_pos >> 3;
            let bit_idx = 7 - (self.bit_pos & 7);
            acc = (acc << 1) | u32::from((self.bytes[byte_idx] >> bit_idx) & 1);
            self.bit_pos += 1;
        }
        Some(acc)
    }
}

fn unescape_gs1_alphanumeric(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'%' {
                out.push('%');
                i += 2;
            } else {
                out.push('\x1d');
                i += 1;
            }
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

/// Extra format evidence for short V1 candidates offered by OSD. Check the complete
/// tail from the actual parsed segment end; occurrences inside payload data do not count.
fn has_recovery_padding(data: &[u8], end: usize) -> bool {
    let padding_start = (end + 4).div_ceil(8);
    if padding_start + 4 > data.len() {
        return false;
    }
    let zero_alignment =
        (end..padding_start * 8).all(|bit| data[bit / 8] & (0x80 >> (bit % 8)) == 0);
    zero_alignment
        && data[padding_start..]
            .iter()
            .enumerate()
            .all(|(i, &v)| v == [0xec, 0x11][i % 2])
}

/// Parses ISO/IEC 18004 §7.4 segments from RS-verified data codewords.
pub fn parse_iso18004_bitstream(
    data_codewords: &[u8],
    version: Version,
) -> Option<(
    String,
    Vec<u8>,
    Vec<SegmentTrace>,
    Option<StructuredAppendMeta>,
    bool,
    Option<String>,
)> {
    let mut reader = BitReader::new(data_codewords);
    let mut full_text = String::new();
    let mut full_raw_bytes: Vec<u8> = Vec::new();
    let mut segments: Vec<SegmentTrace> = Vec::new();
    let mut active_eci: Option<u32> = None;
    let mut structured_append: Option<StructuredAppendMeta> = None;
    let mut fnc1_first = false;
    let mut fnc1_second: Option<String> = None;

    while reader.remaining() >= 4 {
        let seg_start = reader.bit_pos;
        let mode = reader.read_bits(4)? as u8;
        match mode {
            0b0000 => {
                // Terminator
                break;
            }
            0b0011 => {
                // Structured Append: 4-bit seq + 4-bit total-1 + 8-bit parity
                let seq_raw = reader.read_bits(8)? as u8;
                let parity = reader.read_bits(8)? as u8;
                structured_append = Some(StructuredAppendMeta {
                    symbol_index: seq_raw >> 4,
                    total_symbols: (seq_raw & 0x0F) + 1,
                    parity,
                });
                segments.push(SegmentTrace {
                    mode: "structured_append",
                    character_count: 0,
                    bit_offset: seg_start,
                    bit_length: reader.bit_pos - seg_start,
                    eci_designator: active_eci,
                    resolved_charset: None,
                    raw_bytes: Vec::new(),
                    text: String::new(),
                });
            }
            0b0101 => {
                fnc1_first = true;
                segments.push(SegmentTrace {
                    mode: "fnc1_first",
                    character_count: 0,
                    bit_offset: seg_start,
                    bit_length: reader.bit_pos - seg_start,
                    eci_designator: active_eci,
                    resolved_charset: None,
                    raw_bytes: Vec::new(),
                    text: String::new(),
                });
            }
            0b1001 => {
                let ind_byte = reader.read_bits(8)? as u8;
                let ind_str = if ind_byte <= 99 {
                    format!("{ind_byte:02}")
                } else {
                    let ascii = ind_byte.wrapping_sub(100);
                    if ascii.is_ascii_alphabetic() {
                        String::from(ascii as char)
                    } else {
                        return None;
                    }
                };
                fnc1_second = Some(ind_str);
                segments.push(SegmentTrace {
                    mode: "fnc1_second",
                    character_count: 0,
                    bit_offset: seg_start,
                    bit_length: reader.bit_pos - seg_start,
                    eci_designator: active_eci,
                    resolved_charset: None,
                    raw_bytes: Vec::new(),
                    text: String::new(),
                });
            }
            0b0111 => {
                // ECI Assignment Number (1, 2, or 3 bytes)
                let b1 = reader.read_bits(8)?;
                let designator = if (b1 & 0x80) == 0 {
                    b1 & 0x7F
                } else if (b1 & 0xC0) == 0x80 {
                    let b2 = reader.read_bits(8)?;
                    ((b1 & 0x3F) << 8) | b2
                } else if (b1 & 0xE0) == 0xC0 {
                    let b23 = reader.read_bits(16)?;
                    ((b1 & 0x1F) << 16) | b23
                } else {
                    return None;
                };
                if designator > 999_999 || !is_supported_eci(designator) {
                    return None;
                }
                active_eci = Some(designator);
                segments.push(SegmentTrace {
                    mode: "eci",
                    character_count: 0,
                    bit_offset: seg_start,
                    bit_length: reader.bit_pos - seg_start,
                    eci_designator: active_eci,
                    resolved_charset: None,
                    raw_bytes: Vec::new(),
                    text: String::new(),
                });
            }
            0b0001 => {
                // Numeric
                let cc_bits = character_count_bits(mode, version);
                let count = reader.read_bits(cc_bits)? as usize;
                let mut seg_text = String::with_capacity(count);
                let mut rem = count;
                while rem >= 3 {
                    let v = reader.read_bits(10)?;
                    if v >= 1000 {
                        return None;
                    }
                    seg_text.push((b'0' + ((v / 100) as u8)) as char);
                    seg_text.push((b'0' + (((v / 10) % 10) as u8)) as char);
                    seg_text.push((b'0' + ((v % 10) as u8)) as char);
                    rem -= 3;
                }
                if rem == 2 {
                    let v = reader.read_bits(7)?;
                    if v >= 100 {
                        return None;
                    }
                    seg_text.push((b'0' + ((v / 10) as u8)) as char);
                    seg_text.push((b'0' + ((v % 10) as u8)) as char);
                } else if rem == 1 {
                    let v = reader.read_bits(4)?;
                    if v >= 10 {
                        return None;
                    }
                    seg_text.push((b'0' + (v as u8)) as char);
                }
                full_raw_bytes.extend_from_slice(seg_text.as_bytes());
                full_text.push_str(&seg_text);
                segments.push(SegmentTrace {
                    mode: "numeric",
                    character_count: count,
                    bit_offset: seg_start,
                    bit_length: reader.bit_pos - seg_start,
                    eci_designator: active_eci,
                    resolved_charset: Some(String::from("ascii")),
                    raw_bytes: seg_text.as_bytes().to_vec(),
                    text: seg_text,
                });
            }
            0b0010 => {
                // Alphanumeric
                let cc_bits = character_count_bits(mode, version);
                let count = reader.read_bits(cc_bits)? as usize;
                let mut raw_s = String::with_capacity(count);
                let mut rem = count;
                while rem >= 2 {
                    let v = reader.read_bits(11)? as usize;
                    if v >= 45 * 45 {
                        return None;
                    }
                    raw_s.push(ALPHANUMERIC_CHARS[v / 45] as char);
                    raw_s.push(ALPHANUMERIC_CHARS[v % 45] as char);
                    rem -= 2;
                }
                if rem == 1 {
                    let v = reader.read_bits(6)? as usize;
                    if v >= 45 {
                        return None;
                    }
                    raw_s.push(ALPHANUMERIC_CHARS[v] as char);
                }
                let seg_text = if fnc1_first || fnc1_second.is_some() {
                    unescape_gs1_alphanumeric(&raw_s)
                } else {
                    raw_s
                };
                let seg_bytes = seg_text.as_bytes().to_vec();
                full_raw_bytes.extend_from_slice(&seg_bytes);
                full_text.push_str(&seg_text);
                segments.push(SegmentTrace {
                    mode: "alphanumeric",
                    character_count: count,
                    bit_offset: seg_start,
                    bit_length: reader.bit_pos - seg_start,
                    eci_designator: active_eci,
                    resolved_charset: Some(String::from("ascii")),
                    raw_bytes: seg_bytes,
                    text: seg_text,
                });
            }
            0b0100 => {
                // Byte
                let cc_bits = character_count_bits(mode, version);
                let count = reader.read_bits(cc_bits)? as usize;
                if reader.remaining() < count * 8 {
                    return None;
                }
                let mut raw = Vec::with_capacity(count);
                for _ in 0..count {
                    raw.push(reader.read_bits(8)? as u8);
                }
                let (seg_text, charset) = decode_byte_segment(&raw, active_eci)?;
                full_raw_bytes.extend_from_slice(&raw);
                full_text.push_str(&seg_text);
                segments.push(SegmentTrace {
                    mode: "byte",
                    character_count: count,
                    bit_offset: seg_start,
                    bit_length: reader.bit_pos - seg_start,
                    eci_designator: active_eci,
                    resolved_charset: Some(String::from(charset)),
                    raw_bytes: raw,
                    text: seg_text,
                });
            }
            0b1000 => {
                // Kanji (13 bits per double-byte Shift_JIS character)
                let cc_bits = character_count_bits(mode, version);
                let count = reader.read_bits(cc_bits)? as usize;
                if reader.remaining() < count * 13 {
                    return None;
                }
                let mut seg_text = String::with_capacity(count * 3);
                let mut raw_sjis = Vec::with_capacity(count * 2);
                for _ in 0..count {
                    let val = reader.read_bits(13)? as u16;
                    let ch = decode_kanji_13bit(val)?;
                    seg_text.push(ch);
                    let shifted = ((val / 192) << 8) | (val % 192);
                    let sjis = shifted + if shifted < 0x1F00 { 0x8140 } else { 0xC140 };
                    raw_sjis.push((sjis >> 8) as u8);
                    raw_sjis.push((sjis & 0xFF) as u8);
                }
                full_raw_bytes.extend_from_slice(&raw_sjis);
                full_text.push_str(&seg_text);
                segments.push(SegmentTrace {
                    mode: "kanji",
                    character_count: count,
                    bit_offset: seg_start,
                    bit_length: reader.bit_pos - seg_start,
                    eci_designator: active_eci,
                    resolved_charset: Some(String::from("shift_jis")),
                    raw_bytes: raw_sjis,
                    text: seg_text,
                });
            }
            _ => {
                return None;
            }
        }
    }

    // Must have decoded at least one content/header segment, OR if legitimately empty (`""` with
    // immediate `0000` terminator), remaining codewords must match ISO/IEC 18004 §7.4.9 pad bytes
    // (`0xEC, 0x11` or bit-aligned `0x0E, 0xC1, 0x1E` — rejecting trivial all-zero `0x00..` RS codewords!).
    if segments.is_empty() {
        if data_codewords.first().copied().unwrap_or(0xFF) >> 4 != 0 {
            return None;
        }
        let rem = &data_codewords[1..];
        if !rem.is_empty() {
            let iso_pads = rem
                .iter()
                .filter(|&&b| matches!(b, 0xEC | 0x11 | 0xC1 | 0x1E | 0x0E))
                .count();
            if iso_pads * 4 < rem.len() * 3 {
                return None;
            }
        }
    }

    Some((
        full_text,
        full_raw_bytes,
        segments,
        structured_append,
        fnc1_first,
        fnc1_second,
    ))
}

/// Complete Soft-Decision ISO/IEC 18004 QR Grid Decoder (`Soft-ML BCH + Golay + Deinterleave + OSD-2 RS + MDL Bitstream`),
/// including ISO/IEC 18004 §6.10 mirror-transpose symmetry recovery.
#[inline]
pub fn decode_soft_grid(grid: &SoftGrid, allow_osd: bool) -> Option<DecodedQrPayload> {
    decode_soft_grid_with_context(&ModuleOpticalContext::plain(grid), allow_osd)
}

/// Unified GASI Optical–Algebraic Soft-Grid Decoder accepting optional pose-local `5x5` PSF,
/// rectified camera reflectance `y`, and frame-wide `VerificationLedger`.
pub fn decode_soft_grid_with_context(
    ctx: &ModuleOpticalContext<'_>,
    allow_osd: bool,
) -> Option<DecodedQrPayload> {
    decode_soft_grid_with_budget(ctx, allow_osd, None)
}

/// Cooperatively stop *between* format candidates, RS blocks and orientations.
/// One block is still atomic. A deadline cannot turn a partial set of blocks
/// into a payload. Existing ledger reservations are never refunded on exit.
pub fn decode_soft_grid_with_budget(
    ctx: &ModuleOpticalContext<'_>,
    allow_osd: bool,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> Option<DecodedQrPayload> {
    if budget.is_some_and(|b| !b.has_time_budget()) {
        return None;
    }
    let grid = ctx.base_grid;
    if let Some(dec) = decode_soft_grid_single_orientation(ctx, allow_osd, budget) {
        return Some(dec);
    }
    if budget.is_some_and(|b| !b.has_time_budget()) {
        return None;
    }
    // ISO/IEC 18004 §6.10 Mirror-Transpose Fallback: check transposed format plausibility in `< 0.2us`
    let t_cands = rank_soft_format_candidates_oriented(grid, true);
    if let Some(t_top) = t_cands.first() {
        if t_top.hamming_errors <= 3 && t_top.score > 2.0 {
            let norm_top_sc = rank_soft_format_candidates_oriented(grid, false)
                .first()
                .map_or(0.0, |f| f.score);
            let t_allow_osd =
                allow_osd && (t_top.hamming_errors <= 2 || t_top.score >= norm_top_sc - 6.0);
            let size = grid.size;
            let mut t_llr = vec![0.0_f32; size * size];
            for r in 0..size {
                for c in 0..size {
                    t_llr[r * size + c] = grid.llr[c * size + r];
                }
            }
            let t_grid = SoftGrid { size, llr: t_llr };
            let mut t_ctx = ModuleOpticalContext::with_ledger(&t_grid, ctx.ledger);
            t_ctx.bounded_distance_only = ctx.bounded_distance_only;
            return decode_soft_grid_single_orientation(&t_ctx, t_allow_osd, budget).map(
                |mut hit| {
                    hit.transposed = true;
                    hit
                },
            );
        }
    }
    None
}

/// Gather exactly one block before its bounded-distance test. A rejected
/// format has no use for the remaining blocks. Only pending optical
/// rescues need to retain the original hard symbols and signed samples.
#[derive(Default)]
struct BlockSamples {
    bytes: Vec<u8>,
    llr: Vec<f32>,
}

#[derive(Default)]
struct BlockReader {
    samples: BlockSamples,
    erased: Vec<u8>,
    reliability: Vec<f32>,
    weak: Vec<u8>,
}

impl BlockReader {
    fn gather(
        &mut self,
        grid: &SoftGrid,
        coords: &[(u8, u8)],
        mask: u8,
        symbols: impl ExactSizeIterator<Item = usize>,
    ) {
        let count = symbols.len();
        self.samples.bytes.resize(count, 0);
        self.samples.llr.resize(count * 8, 0.);
        self.erased.resize(count, 0);
        self.reliability.resize(count, 0.);
        self.weak.resize(count, 0);
        for (i, pos) in symbols.enumerate() {
            let mut value = 0;
            let mut min_abs = f32::INFINITY;
            let mut sum_abs = 0.;
            // After abs(), unsigned bits have f32::total_cmp order, even for
            // infinities and NaNs. Strict comparison retains bit order on ties.
            let (mut first, mut second) = ((u32::MAX, 0), (u32::MAX, 0));
            for (b, &(row, col)) in coords[pos * 8..pos * 8 + 8].iter().enumerate() {
                let (r, c) = (row as usize, col as usize);
                let raw = grid.llr[r * grid.size + c];
                let sample = if mask_bit(mask, r, c) { -raw } else { raw };
                self.samples.llr[i * 8 + b] = sample;
                let bit = 1 << (7 - b);
                if sample < 0. {
                    value |= bit;
                }
                let a = sample.abs();
                min_abs = min_abs.min(a);
                sum_abs += a;
                let item = (a.to_bits(), bit);
                if item.0 < first.0 {
                    second = first;
                    first = item;
                } else if item.0 < second.0 {
                    second = item;
                }
            }
            self.samples.bytes[i] = value;
            self.erased[i] = u8::from(min_abs <= 0.04);
            self.reliability[i] = ((0.65 * min_abs + 0.35 * (sum_abs * 0.125)) / 4.5).clamp(0., 1.);
            self.weak[i] = first.1
                | if f32::from_bits(second.0) < 2.2 {
                    second.1
                } else {
                    0
                };
        }
    }
}

fn decode_soft_grid_single_orientation(
    ctx: &ModuleOpticalContext<'_>,
    allow_osd: bool,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> Option<DecodedQrPayload> {
    let grid = ctx.base_grid;
    let version = Version::from_matrix_size(grid.size)?;

    // For V7..=V40, verify Golay(18,6) version header does not strongly contradict `version`!
    if version.0 >= 7 {
        if let Some((golay_v, g_err, g_sc)) = extract_soft_version_info(grid) {
            if golay_v != version && g_err <= 1 && g_sc >= 42.0 {
                return None;
            }
        }
    }

    let format_cands = rank_soft_format_candidates(grid);
    if format_cands.is_empty() {
        return None;
    }

    let coords = zigzag_data_coords(version);
    let total_cw = BlockLayout::for_version(version, EcLevel::L).total_codewords;
    if coords.len() < total_cw * 8 {
        return None;
    }

    let top_fmt_errs = format_cands[0].hamming_errors;
    let mut block = BlockReader::default();
    for (fmt_idx, fmt) in format_cands.into_iter().enumerate() {
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }
        let fmt_allow_osd = allow_osd
            && version.0 <= 12
            && fmt.hamming_errors <= 3
            && (fmt_idx == 0 || (fmt_idx == 1 && top_fmt_errs >= 2));
        let layout = BlockLayout::for_version(version, fmt.ec_level);
        let num_blocks = layout.total_blocks;
        let ec_len = layout.ec_per_block;
        let use_2d_psf_first = fmt_allow_osd && fmt.hamming_errors <= 1 && ctx.has_optical_psf();

        // Stage A (`0` VerificationLedger burn): run deterministic bounded-distance recovery across
        // ALL blocks first, aborting immediately on any unfeasible block without spending ledger mass!
        let mut all_blocks_ok = true;
        let mut block_outcomes: Vec<Option<RsBlockOutcome>> = vec![None; num_blocks];
        let mut pending_blocks = Vec::new();
        let mut holdout_rv_bits = 0usize;

        for bi in 0..num_blocks {
            if budget.is_some_and(|b| !b.has_time_budget()) {
                return None;
            }
            let (_, tot_cnt) = layout.block_spec(bi);
            block.gather(grid, &coords, fmt.mask, layout.stream_indices(bi));
            if let Some(out) = decode_rs_block_bounded_distance(
                &block.samples.bytes,
                ec_len,
                &block.erased,
                &block.reliability,
                &block.weak,
                &block.samples.llr,
                fmt_allow_osd,
            ) {
                if out.method == "zero-syndrome" {
                    holdout_rv_bits += ec_len * 8;
                } else if out.method == "berlekamp-massey" {
                    holdout_rv_bits += ec_len.saturating_sub(out.errors_fixed * 2) * 8;
                }
                block_outcomes[bi] = Some(out);
            } else if ctx.bounded_distance_only
                || !is_block_adaptive_rescue_feasible(
                    tot_cnt,
                    ec_len,
                    &block.samples.llr,
                    fmt_allow_osd,
                    use_2d_psf_first,
                )
            {
                all_blocks_ok = false;
                break;
            } else {
                pending_blocks.push((bi, core::mem::take(&mut block.samples)));
            }
        }

        if !all_blocks_ok {
            continue;
        }

        // Stage B: Only reached when EVERY block either succeeded in Stage A or passed the O(1)
        // algebraic feasibility pre-gate (`0` premature ledger burn on misaligned multi-block poses!).
        for (bi, samples) in pending_blocks {
            if budget.is_some_and(|b| !b.has_time_budget()) {
                return None;
            }
            let (_, tot_cnt) = layout.block_spec(bi);
            let mut outcome: Option<RsBlockOutcome> = None;

            if use_2d_psf_first {
                let mut bit_coords = Vec::with_capacity(tot_cnt * 8);
                for sp_idx in layout.stream_indices(bi) {
                    bit_coords.extend_from_slice(&coords[(sp_idx * 8)..((sp_idx + 1) * 8)]);
                }
                let mut walsh_corr = vec![0u8; tot_cnt];
                if try_rs_walsh_quotient_optical_block_certified(
                    &samples.bytes,
                    ec_len,
                    &samples.llr,
                    &bit_coords,
                    fmt.mask,
                    holdout_rv_bits,
                    ctx,
                    &mut walsh_corr,
                )
                .is_some()
                {
                    let fixed = samples
                        .bytes
                        .iter()
                        .zip(walsh_corr.iter())
                        .filter(|&(a, b)| a != b)
                        .count();
                    outcome = Some(RsBlockOutcome {
                        corrected: walsh_corr,
                        errors_fixed: fixed,
                        method: "walsh-quotient-4lane",
                    });
                }
            }

            if outcome.is_none() {
                if budget.is_some_and(|b| !b.has_time_budget()) {
                    return None;
                }
                outcome = decode_rs_block_adaptive_rescue_with_holdout(
                    &samples.bytes,
                    ec_len,
                    &samples.llr,
                    fmt_allow_osd,
                    holdout_rv_bits,
                    ctx.ledger,
                );
            }

            if let Some(out) = outcome {
                block_outcomes[bi] = Some(out);
            } else {
                all_blocks_ok = false;
                break;
            }
        }

        if !all_blocks_ok {
            continue;
        }

        if let Some(payload) = finish_blocks(grid, version, fmt, &layout, block_outcomes) {
            return Some(payload);
        }
    }

    None
}

#[cfg(test)]
mod format_tests {
    use super::*;

    #[test]
    fn local_reads_preserve_short_long_and_parity_positions() {
        for version in 1..=40 {
            for ec in EcLevel::ALL {
                let layout = BlockLayout::for_version(Version(version), ec);
                let mut inverse = Vec::new();
                // Column-major encoder order, independent of the decoder map.
                for col in 0..=layout.group1.data_count {
                    for bi in 0..layout.total_blocks {
                        if col < layout.block_spec(bi).0 {
                            inverse.push((bi, col));
                        }
                    }
                }
                for col in 0..layout.ec_per_block {
                    for bi in 0..layout.total_blocks {
                        inverse.push((bi, layout.block_spec(bi).0 + col));
                    }
                }
                assert_eq!(inverse.len(), layout.total_codewords);
                for b in 0..layout.total_blocks {
                    let order = layout.stream_indices(b);
                    assert_eq!(order.len(), layout.block_spec(b).1);
                    for (col, id) in order.enumerate() {
                        assert_eq!(inverse[id], (b, col));
                    }
                }
            }
        }
    }

    #[test]
    fn block_reader_preserves_signed_samples_ties_and_erasure_boundaries() {
        let mut reader = BlockReader::default();
        let samples = [
            -0.,
            0.,
            -0.04,
            0.04001,
            2.199,
            -2.2,
            3.,
            -3.,
            3.,
            f32::INFINITY,
            f32::NAN,
        ];
        for ver in [1, 5, 10, 40] {
            let version = Version(ver);
            let n = 17 + 4 * usize::from(ver);
            let grid = SoftGrid::new(
                n,
                (0..n * n)
                    .map(|j| samples[(j * 3 + j / 7) % samples.len()])
                    .collect(),
            )
            .unwrap();
            let coords = zigzag_data_coords(version);
            for mask in 0..=7 {
                let layout = BlockLayout::for_version(version, EcLevel::ALL[mask as usize % 4]);
                for bi in 0..layout.total_blocks {
                    reader.gather(&grid, &coords, mask, layout.stream_indices(bi));
                    let mut expected = vec![];
                    for (col, k) in layout.stream_indices(bi).enumerate() {
                        let mut pairs = vec![];
                        let (mut low, mut sum, mut byte, mut missing) =
                            (f32::INFINITY, 0., 0, false);
                        for b in 0..8 {
                            let (row, col) = coords[8 * k + b];
                            let (r, c) = (row as usize, col as usize);
                            let raw = grid.llr[r * n + c];
                            let v = if mask_bit(mask, r, c) { -raw } else { raw };
                            expected.push(v.to_bits());
                            if v < 0. {
                                byte |= 1 << (7 - b);
                            }
                            let a = v.abs();
                            low = low.min(a);
                            sum += a;
                            missing |= a <= 0.04;
                            pairs.push((a, 1 << (7 - b)));
                        }
                        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                        let weak = pairs[0].1 | if pairs[1].0 < 2.2 { pairs[1].1 } else { 0 };
                        let rel = ((0.65 * low + 0.35 * (sum * 0.125)) / 4.5).clamp(0., 1.);
                        assert_eq!(reader.samples.bytes[col], byte);
                        assert_eq!(reader.erased[col], u8::from(missing));
                        assert_eq!(reader.weak[col], weak);
                        let got = reader.reliability[col];
                        assert!(got.to_bits() == rel.to_bits() || got.is_nan() && rel.is_nan());
                    }
                    assert_eq!(
                        reader
                            .samples
                            .llr
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                    );
                }
            }
        }
    }

    // Scalar reference: score every word first, reject on the optical
    // errors/erasures test second. Check both choices of copy and orientation.
    fn reference(a: &[f32; 15], b: &[f32; 15]) -> Vec<DecodedFormat> {
        let mut out = Vec::new();
        for word in FORMAT_WORDS {
            let mut erased = [0; 2];
            let mut errors = [0u8; 2];
            let mut scores = [0f32; 3];
            for i in 0..15 {
                let dark = (word ^ FORMAT_INFO_MASK) & (1 << (14 - i)) != 0;
                let s = if dark { -1. } else { 1. };
                for (k, v) in [a[i], b[i]].into_iter().enumerate() {
                    scores[k] += s * v;
                    if v.abs() <= 0.05 {
                        erased[k] += 1;
                    } else if (v < 0.) != dark {
                        errors[k] += 1;
                    }
                }
                scores[2] += s * (a[i] + b[i]);
            }
            if (0..2).any(|k| 2 * errors[k] + erased[k] <= 6) {
                let data = (word >> 10) as u8;
                out.push(DecodedFormat {
                    ec_level: EcLevel::from_format_bits(data >> 3),
                    mask: data & 7,
                    hamming_errors: errors[0].min(errors[1]),
                    score: scores[2].max(scores[0] * 1.45).max(scores[1] * 1.45),
                });
            }
        }
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        out
    }

    #[test]
    fn packed_gate_preserves_format_distances_scores_and_ties() {
        let n = 25;
        let mut grid = SoftGrid::new(n, alloc::vec![0.; n*n]).unwrap();
        for mask in 0..32768_u32 {
            let mut a = [0.; 15];
            let mut b = [0.; 15];
            let transpose = mask & 1 != 0;
            let mut put = |(r, c), v| {
                grid.llr[if transpose { c * n + r } else { r * n + c }] = v;
            };
            for (i, &coord) in FORMAT_COPY1_COORDS.iter().enumerate() {
                a[i] = if mask >> i & 1 == 0 { 6. } else { -6. };
                let k = (mask.wrapping_mul(0x9e3779b9).rotate_left(3 * i as u32) & 15) as usize;
                b[i] = [
                    -0.05, 0.05, 0., -0., -0.051, 0.051, -1., 1., 3., -3., 7.5, -7.5, 15., -15.,
                    6., -6.,
                ][k];
                put(coord, a[i]);
                put(format_copy2_coord(n, i), b[i]);
            }
            let expected = reference(&a, &b);
            let actual = rank_soft_format_candidates_oriented(&grid, transpose);
            assert_eq!(actual, expected);
            assert!(actual.len() <= 2);
        }
    }
}

#[cfg(all(test, feature = "encode"))]
mod cooperative_tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering};
    use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock, MonotonicClock};
    struct Tick(AtomicU64);
    impl MonotonicClock for Tick {
        fn now_us(&self) -> u64 {
            self.0.fetch_add(1, Ordering::Relaxed)
        }
    }

    #[test]
    fn interrupted_disjoint_search_exits_before_the_next_atomic_step() {
        let grid = SoftGrid {
            size: 57,
            llr: vec![1.0; 57 * 57],
        };
        let mut policy = BudgetPolicy::realtime_42ms();
        policy.deadline_us = 8;
        let ticking = Tick(AtomicU64::new(0));
        let budget = BudgetTracker::new(&ticking, policy);
        let ctx = ModuleOpticalContext::plain(&grid);
        assert!(crate::try_disjoint_phase_slip_with_budget(&ctx, &[], Some(&budget)).is_none());
        assert!(ticking.0.load(Ordering::Relaxed) <= 12);
        let short = SoftGrid {
            size: 57,
            llr: vec![],
        };
        assert!(crate::try_disjoint_phase_slip_with_grid(
            &ModuleOpticalContext::plain(&short),
            &[]
        )
        .is_none());
    }

    #[test]
    fn expiration_between_blocks_never_returns_a_partial_payload() {
        let q = crate::encode_str(
            "complete data",
            crate::EncodeOptions {
                version: Version::new(7),
                mask: Some(2),
                ec_level: EcLevel::H,
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let grid = SoftGrid {
            size: q.size,
            llr: q
                .modules
                .iter()
                .map(|&b| if b == 0 { 6. } else { -6. })
                .collect(),
        };
        let ctx = ModuleOpticalContext::plain(&grid);
        let mut policy = BudgetPolicy::realtime_42ms();
        policy.deadline_us = 5;
        let ticking = Tick(AtomicU64::new(0));
        let expired = BudgetTracker::new(&ticking, policy);
        assert!(decode_soft_grid_with_budget(&ctx, true, Some(&expired)).is_none());
        let ample = BudgetTracker::new(&FixedClock(0), policy);
        let result = decode_soft_grid_with_budget(&ctx, true, Some(&ample)).unwrap();
        assert_eq!(result.raw_bytes, b"complete data");
        assert_eq!(
            result.raw_bytes,
            decode_soft_grid_with_context(&ctx, true).unwrap().raw_bytes
        );
    }
}

// Every correction policy supplies complete deinterleaved RS words to this
// same parser, receipt construction and tail validation. Always preserve
// *observed* source signs for diagnostics, including bits changed by RS.
fn finish_blocks(
    grid: &SoftGrid,
    version: Version,
    fmt: DecodedFormat,
    layout: &BlockLayout,
    block_outcomes: Vec<Option<RsBlockOutcome>>,
) -> Option<DecodedQrPayload> {
    let size = grid.size;
    let num_blocks = layout.total_blocks;
    if block_outcomes.len() != num_blocks {
        return None;
    }
    let mut data_codewords = Vec::with_capacity(layout.total_data_codewords);
    let mut rs_traces = Vec::with_capacity(num_blocks);
    let mut total_rs_fixed = 0usize;
    for (bi, opt_out) in block_outcomes.into_iter().enumerate() {
        let (d_cnt, tot_cnt) = layout.block_spec(bi);
        let out = opt_out?;
        if out.corrected.len() != tot_cnt {
            return None;
        }
        total_rs_fixed += out.errors_fixed;
        data_codewords.extend_from_slice(&out.corrected[..d_cnt]);
        rs_traces.push(RsBlockTrace {
            block_index: bi,
            total_codewords: tot_cnt,
            data_codewords: d_cnt,
            ec_codewords: layout.ec_per_block,
            corrected_errors: out.errors_fixed,
            method: out.method,
            success: true,
        });
    }

    let (text, raw_bytes, segments, structured_append, fnc1_first, fnc1_second) =
        parse_iso18004_bitstream(&data_codewords, version)?;

    if version.0 == 1 && rs_traces.iter().any(|b| b.method == "binary-osd2") {
        let end = segments
            .last()
            .map_or(0, |seg| seg.bit_offset + seg.bit_length);
        if !has_recovery_padding(&data_codewords, end) {
            return None;
        }
    }

    // Materialize unmasked bits (`size * size`) for visualizer diagnostics
    let mut unmasked_bits = vec![0u8; size * size];
    for r in 0..size {
        for c in 0..size {
            let raw_bit = u8::from(grid.llr[r * size + c] < 0.0);
            unmasked_bits[r * size + c] = if crate::tables::is_function_module(version, r, c) {
                raw_bit
            } else {
                raw_bit ^ u8::from(mask_bit(fmt.mask, r, c))
            };
        }
    }

    Some(DecodedQrPayload {
        transposed: false,
        text,
        raw_bytes,
        data_codewords,
        version,
        ec_level: fmt.ec_level,
        mask: fmt.mask,
        format_errors: fmt.hamming_errors,
        total_rs_errors_corrected: total_rs_fixed,
        structured_append,
        fnc1_first_position: fnc1_first,
        fnc1_second_indicator: fnc1_second,
        segments,
        rs_blocks: rs_traces,
        unmasked_bits,
    })
}
