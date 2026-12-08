use crate::eci_sbcs_table::eci_sbcs_lookup;
use crate::jis_table::SHIFT_JIS_BMP_TABLE;
use alloc::string::String;

#[inline]
fn lead_index(lead: u8) -> Option<usize> {
    if (0x81..=0x9F).contains(&lead) {
        Some((lead - 0x81) as usize)
    } else if (0xE0..=0xFC).contains(&lead) {
        Some(31 + (lead - 0xE0) as usize)
    } else {
        None
    }
}

#[inline]
fn trail_index(trail: u8) -> Option<usize> {
    if (0x40..=0x7E).contains(&trail) {
        Some((trail - 0x40) as usize)
    } else if (0x80..=0xFC).contains(&trail) {
        Some(63 + (trail - 0x80) as usize)
    } else {
        None
    }
}

#[inline]
pub fn decode_shift_jis_pair(lead: u8, trail: u8) -> Option<char> {
    let li = lead_index(lead)?;
    let ti = trail_index(trail)?;
    let cp = SHIFT_JIS_BMP_TABLE[li * 188 + ti];
    if cp == 0 {
        None
    } else {
        char::from_u32(u32::from(cp))
    }
}

/// Strict WHATWG `Shift_JIS` byte-slice -> UTF-8 `String` decoder (`0` OS/ICU dependencies).
pub fn decode_shift_jis_strict(bytes: &[u8]) -> Option<String> {
    let mut out = String::with_capacity(bytes.len() * 2);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b <= 0x7F || b == 0x80 {
            // Note: WHATWG maps 0x80 to U+0080, 0x00..0x7F to ASCII
            out.push(b as char);
            i += 1;
        } else if (0xA1..=0xDF).contains(&b) {
            // Half-width Katakana U+FF61..=U+FF9F
            let cp = 0xFF61u32 + u32::from(b - 0xA1);
            out.push(char::from_u32(cp)?);
            i += 1;
        } else if (0x81..=0x9F).contains(&b) || (0xE0..=0xFC).contains(&b) {
            if i + 1 >= bytes.len() {
                return None;
            }
            let ch = decode_shift_jis_pair(b, bytes[i + 1])?;
            out.push(ch);
            i += 2;
        } else {
            return None;
        }
    }
    Some(out)
}

/// Decodes a 13-bit ISO/IEC 18004 Kanji mode (`0b1000`) value into a Unicode `char`.
#[inline]
pub fn decode_kanji_13bit(value: u16) -> Option<char> {
    if value >= 8192 {
        return None;
    }
    let shifted = ((value / 192) << 8) | (value % 192);
    let sjis = shifted.checked_add(if shifted < 0x1F00 { 0x8140 } else { 0xC140 })?;
    if sjis > 0xEBBF {
        return None;
    }
    let lead = (sjis >> 8) as u8;
    let trail = (sjis & 0xFF) as u8;
    decode_shift_jis_pair(lead, trail)
}

/// Encodes a Unicode `char` into a 13-bit ISO/IEC 18004 Kanji mode (`0b1000`) value if representable.
pub fn encode_kanji_13bit(ch: char) -> Option<u16> {
    let cp = ch as u32;
    if !(128..=0xFFFF).contains(&cp) {
        return None;
    }
    let target = cp as u16;
    // Scan valid Kanji 13-bit ranges (`0x8140..=0x9FFC` and `0xE040..=0xEBBF`):
    // `lead_index` 0..31 (`0x81..=0x9F`) and 31..43 (`0xE0..=0xEB`)
    for li in 0..43usize {
        let lead = if li < 31 {
            0x81u16 + (li as u16)
        } else {
            0xE0u16 + ((li - 31) as u16)
        };
        for ti in 0..188usize {
            if SHIFT_JIS_BMP_TABLE[li * 188 + ti] == target {
                let trail = if ti < 63 {
                    0x40u16 + (ti as u16)
                } else {
                    0x80u16 + ((ti - 63) as u16)
                };
                let sjis = (lead << 8) | trail;
                if sjis > 0xEBBF {
                    continue;
                }
                let sub = if sjis <= 0x9FFC {
                    sjis - 0x8140
                } else if sjis >= 0xE040 {
                    sjis - 0xC140
                } else {
                    continue;
                };
                return Some((sub >> 8) * 192 + (sub & 0xFF));
            }
        }
    }
    None
}

#[inline]
pub fn latin1_to_string(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(b as char);
    }
    out
}

/// MDL Bayesian log-odds automaton comparing non-ECI `Shift_JIS` (ISO/IEC 18004:2000 default)
/// against `ISO-8859-1` (ISO/IEC 18004:2015 default) when strict UTF-8 fails.
pub fn infer_non_eci_shift_jis(u8_bytes: &[u8]) -> Option<String> {
    for &b in u8_bytes {
        if b < 0x20 && !matches!(b, 0x09 | 0x0A | 0x0D | 0x1D | 0x1E | 0x04) {
            return None;
        }
    }

    let mut log_odds = 0.0_f64;
    let mut high_entities = 0usize;
    let mut i = 0usize;
    while i < u8_bytes.len() {
        let b = u8_bytes[i];
        if b <= 0x7F {
            if b == 0x7F {
                return None;
            }
            i += 1;
            continue;
        }

        if (0xA1..=0xDF).contains(&b) {
            let mut run_end = i;
            while run_end < u8_bytes.len() && (0xA1..=0xDF).contains(&u8_bytes[run_end]) {
                if run_end + 1 < u8_bytes.len() {
                    let cur = u8_bytes[run_end];
                    let nxt = u8_bytes[run_end + 1];
                    let can_dakuten =
                        cur == 0xB3 || (0xB6..=0xC4).contains(&cur) || (0xCA..=0xCE).contains(&cur);
                    let can_handakuten = (0xCA..=0xCE).contains(&cur);
                    if (nxt == 0xDE && can_dakuten) || (nxt == 0xDF && can_handakuten) {
                        log_odds += 3.6;
                    } else if nxt == 0xB0 && (0xA6..=0xDD).contains(&cur) {
                        log_odds += 2.4;
                    }
                }
                run_end += 1;
            }
            let run_len = run_end - i;
            high_entities += run_len;
            if run_len >= 3 {
                log_odds += (run_len as f64) * 1.15;
            } else if run_len == 2 {
                log_odds += 0.6;
            } else {
                log_odds -= 2.5;
            }
            i = run_end;
            continue;
        }

        if ((0x81..=0x9F).contains(&b) || (0xE0..=0xEF).contains(&b)) && i + 1 < u8_bytes.len() {
            let trail = u8_bytes[i + 1];
            decode_shift_jis_pair(b, trail)?;
            high_entities += 1;
            if (0x81..=0x9F).contains(&b) {
                let is_hiragana = b == 0x82 && (0x9F..=0xF1).contains(&trail);
                let is_katakana = b == 0x83 && (0x40..=0x96).contains(&trail);
                let is_jis_punct = b == 0x81 && (0x40..=0xAC).contains(&trail);
                let is_lvl1_kanji = b >= 0x88;
                log_odds += if is_hiragana || is_katakana || is_jis_punct || is_lvl1_kanji {
                    4.0
                } else {
                    2.2
                };
            } else if b <= 0xEA {
                log_odds += if trail >= 0x80 { 2.2 } else { 0.2 };
            }
            i += 2;
            continue;
        }

        return None;
    }

    if high_entities == 0 || log_odds < 2.5 {
        return None;
    }

    decode_shift_jis_strict(u8_bytes)
}

pub fn is_supported_eci(eci: u32) -> bool {
    matches!(
        eci,
        0..=11 | 13 | 15 | 16 | 20..=27 | 170 | 899
    )
}

/// Decodes raw Byte-mode octets according to either an explicit ECI designator
/// or the deterministic non-ECI MDL automaton (`ASCII -> UTF-8 -> Shift_JIS -> ISO-8859-1`).
pub fn decode_byte_segment(bytes: &[u8], eci: Option<u32>) -> Option<(String, &'static str)> {
    let Some(eci_val) = eci else {
        if bytes.iter().all(|&b| b <= 0x7F) {
            let s = core::str::from_utf8(bytes).ok()?;
            return Some((String::from(s), "ascii"));
        }
        let strip_bom = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            &bytes[3..]
        } else {
            bytes
        };
        if let Ok(utf8_s) = core::str::from_utf8(strip_bom) {
            return Some((String::from(utf8_s), "utf-8"));
        }
        if let Some(sjis) = infer_non_eci_shift_jis(bytes) {
            return Some((sjis, "shift_jis"));
        }
        return Some((latin1_to_string(bytes), "iso-8859-1"));
    };

    match eci_val {
        0..=3 | 899 => Some((latin1_to_string(bytes), "iso-8859-1")),
        27 | 170 => {
            if bytes.iter().all(|&b| b <= 0x7F) {
                Some((latin1_to_string(bytes), "ascii"))
            } else {
                None
            }
        }
        20 => decode_shift_jis_strict(bytes).map(|s| (s, "shift_jis")),
        26 => {
            let strip_bom = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
                &bytes[3..]
            } else {
                bytes
            };
            core::str::from_utf8(strip_bom)
                .ok()
                .map(|s| (String::from(s), "utf-8"))
        }
        25 => {
            // UTF-16BE
            if bytes.len() % 2 != 0 {
                return None;
            }
            let start = if bytes.starts_with(&[0xFE, 0xFF]) {
                2
            } else {
                0
            };
            let iter = bytes[start..]
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]));
            let mut out = String::with_capacity(bytes.len());
            for res in char::decode_utf16(iter) {
                out.push(res.ok()?);
            }
            Some((out, "utf-16be"))
        }
        other => {
            let (label, table) = eci_sbcs_lookup(other)?;
            let mut out = String::with_capacity(bytes.len() * 2);
            for &b in bytes {
                if b < 0x80 {
                    out.push(b as char);
                } else {
                    let cp = table[(b - 0x80) as usize];
                    if cp == 0xFFFF {
                        return None;
                    }
                    out.push(char::from_u32(u32::from(cp))?);
                }
            }
            Some((out, label))
        }
    }
}
