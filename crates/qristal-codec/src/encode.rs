use alloc::vec;
use alloc::vec::Vec;

use crate::gf_rs::rs_encode_parity;
use crate::tables::{
    character_count_bits, fixed_function_bit, format_copy2_coord, is_function_module, mask_bit,
    masked_format_word, zigzag_data_coords, BlockLayout, EcLevel, Version, ALPHANUMERIC_CHARS,
    FORMAT_COPY1_COORDS,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeError {
    PayloadTooLarge,
    InvalidVersion,
    InvalidMask,
}

#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    pub ec_level: EcLevel,
    pub version: Option<Version>,
    pub mask: Option<u8>,
    pub emit_utf8_eci: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            ec_level: EcLevel::M,
            version: None,
            mask: None,
            emit_utf8_eci: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedQr {
    pub version: Version,
    pub ec_level: EcLevel,
    pub mask: u8,
    pub size: usize,
    /// Row-major `size * size` modules (`1` = dark, `0` = light).
    pub modules: Vec<u8>,
    pub penalty_score: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AutoMode {
    Numeric,
    Alphanumeric,
    Byte,
}

#[inline]
fn alphanumeric_index(b: u8) -> Option<u8> {
    ALPHANUMERIC_CHARS
        .iter()
        .position(|&c| c == b)
        .map(|i| i as u8)
}

fn detect_single_mode(data: &[u8]) -> AutoMode {
    if !data.is_empty() && data.iter().all(|b| b.is_ascii_digit()) {
        AutoMode::Numeric
    } else if !data.is_empty() && data.iter().all(|&b| alphanumeric_index(b).is_some()) {
        AutoMode::Alphanumeric
    } else {
        AutoMode::Byte
    }
}

fn payload_bit_len(data: &[u8], mode: AutoMode, ver: Version, utf8_eci: bool) -> usize {
    let eci_bits = if utf8_eci && mode == AutoMode::Byte && data.iter().any(|&b| b > 0x7F) {
        12 // 0111 + 00011010 (ECI 26)
    } else {
        0
    };
    let n = data.len();
    match mode {
        AutoMode::Numeric => {
            4 + character_count_bits(0b0001, ver)
                + (n / 3) * 10
                + match n % 3 {
                    2 => 7,
                    1 => 4,
                    _ => 0,
                }
        }
        AutoMode::Alphanumeric => {
            4 + character_count_bits(0b0010, ver) + (n / 2) * 11 + if n % 2 == 1 { 6 } else { 0 }
        }
        AutoMode::Byte => eci_bits + 4 + character_count_bits(0b0100, ver) + n * 8,
    }
}

struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitWriter {
    fn with_capacity_bytes(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            bit_len: 0,
        }
    }

    fn push_bits(&mut self, val: u32, width: usize) {
        for shift in (0..width).rev() {
            let bit = ((val >> shift) & 1) as u8;
            if (self.bit_len & 7) == 0 {
                self.bytes.push(0);
            }
            let last = self.bytes.len() - 1;
            self.bytes[last] |= bit << (7 - (self.bit_len & 7));
            self.bit_len += 1;
        }
    }
}

fn write_format_bits(grid: &mut [u8], size: usize, ec: EcLevel, mask: u8) {
    let word = masked_format_word(ec, mask);
    for i in 0..15 {
        let bit = ((word >> (14 - i)) & 1) as u8;
        let (r1, c1) = FORMAT_COPY1_COORDS[i];
        grid[r1 * size + c1] = bit;
        let (r2, c2) = format_copy2_coord(size, i);
        grid[r2 * size + c2] = bit;
    }
}

/// Exact ISO/IEC 18004 Section 8.8.2 4-rule mask penalty scorer (`N1=3, N2=3, N3=40, N4=10`).
pub fn evaluate_iso_mask_penalty(grid: &[u8], size: usize, runs_scratch: &mut [u16]) -> u32 {
    const N1: u32 = 3;
    const N2: u32 = 3;
    const N3: u32 = 40;
    const N4: u32 = 10;

    let mut p1 = 0u32;
    let mut p2 = 0u32;
    let mut p3 = 0u32;
    let mut dark = 0u32;
    let total = (size * size) as u32;

    let mut scan_line = |start: usize, step: usize| {
        let mut last = 0usize;
        runs_scratch[0] = size as u16; // Virtual white quiet zone
        let mut consec = 0u32;
        let mut prev = 2u8;
        for i in 0..size {
            let cell = grid[start + i * step];
            if ((last & 1) == 1) == (cell == 1) {
                runs_scratch[last] += 1;
            } else {
                last += 1;
                runs_scratch[last] = 1;
            }
            if cell == prev {
                consec += 1;
                if consec == 5 {
                    p1 += N1;
                } else if consec > 5 {
                    p1 += 1;
                }
            } else {
                consec = 1;
                prev = cell;
            }
        }
        if (last & 1) == 1 {
            last += 1;
            runs_scratch[last] = size as u16;
        } else {
            runs_scratch[last] += size as u16;
        }

        let mut i = 1usize;
        while i + 5 <= last {
            let u = runs_scratch[i];
            if runs_scratch[i + 1] == u
                && runs_scratch[i + 2] == 3 * u
                && runs_scratch[i + 3] == u
                && runs_scratch[i + 4] == u
            {
                let left = runs_scratch[i - 1];
                let right = runs_scratch[i + 5];
                if left >= 4 * u && right >= u {
                    p3 += N3;
                }
                if right >= 4 * u && left >= u {
                    p3 += N3;
                }
            }
            i += 2;
        }
    };

    for y in 0..size {
        let row_off = y * size;
        scan_line(row_off, 1);
        scan_line(y, size);
        for x in 0..size {
            let bit = grid[row_off + x];
            if bit == 1 {
                dark += 1;
            }
            if y > 0
                && x > 0
                && bit == grid[row_off + x - 1]
                && bit == grid[row_off - size + x]
                && bit == grid[row_off - size + x - 1]
            {
                p2 += N2;
            }
        }
    }

    // ceil(|dark*20 - total*10| / total) - 1
    let diff = (dark * 20).abs_diff(total * 10);
    let steps = diff.div_ceil(total).saturating_sub(1);
    let p4 = N4 * steps;

    p1 + p2 + p3 + p4
}

/// Encodes UTF-8 string into an ISO/IEC 18004 Model 2 QR symbol.
#[inline]
pub fn encode_str(text: &str, options: EncodeOptions) -> Result<EncodedQr, EncodeError> {
    encode_bytes(text.as_bytes(), options)
}

/// Encodes arbitrary bytes (auto-selecting Numeric / Alphanumeric / Byte mode) into an ISO/IEC 18004 Model 2 QR symbol.
pub fn encode_bytes(data: &[u8], options: EncodeOptions) -> Result<EncodedQr, EncodeError> {
    if let Some(m) = options.mask {
        if m > 7 {
            return Err(EncodeError::InvalidMask);
        }
    }

    let mode = detect_single_mode(data);
    let version = if let Some(v) = options.version {
        let cap_bits = BlockLayout::for_version(v, options.ec_level).total_data_codewords * 8;
        if payload_bit_len(data, mode, v, options.emit_utf8_eci) > cap_bits {
            return Err(EncodeError::PayloadTooLarge);
        }
        v
    } else {
        let mut chosen = None;
        for v_num in 1..=40u8 {
            let v = Version(v_num);
            let cap_bits = BlockLayout::for_version(v, options.ec_level).total_data_codewords * 8;
            if payload_bit_len(data, mode, v, options.emit_utf8_eci) <= cap_bits {
                chosen = Some(v);
                break;
            }
        }
        chosen.ok_or(EncodeError::PayloadTooLarge)?
    };

    let layout = BlockLayout::for_version(version, options.ec_level);
    let cap_bits = layout.total_data_codewords * 8;
    let mut bw = BitWriter::with_capacity_bytes(layout.total_data_codewords);

    if options.emit_utf8_eci && mode == AutoMode::Byte && data.iter().any(|&b| b > 0x7F) {
        bw.push_bits(0b0111, 4);
        bw.push_bits(26, 8);
    }

    match mode {
        AutoMode::Numeric => {
            bw.push_bits(0b0001, 4);
            bw.push_bits(data.len() as u32, character_count_bits(0b0001, version));
            let mut i = 0usize;
            while i + 3 <= data.len() {
                let v = u32::from(data[i] - b'0') * 100
                    + u32::from(data[i + 1] - b'0') * 10
                    + u32::from(data[i + 2] - b'0');
                bw.push_bits(v, 10);
                i += 3;
            }
            if data.len() - i == 2 {
                let v = u32::from(data[i] - b'0') * 10 + u32::from(data[i + 1] - b'0');
                bw.push_bits(v, 7);
            } else if data.len() - i == 1 {
                bw.push_bits(u32::from(data[i] - b'0'), 4);
            }
        }
        AutoMode::Alphanumeric => {
            bw.push_bits(0b0010, 4);
            bw.push_bits(data.len() as u32, character_count_bits(0b0010, version));
            let mut i = 0usize;
            while i + 2 <= data.len() {
                let a = u32::from(alphanumeric_index(data[i]).unwrap());
                let b = u32::from(alphanumeric_index(data[i + 1]).unwrap());
                bw.push_bits(a * 45 + b, 11);
                i += 2;
            }
            if data.len() - i == 1 {
                let a = u32::from(alphanumeric_index(data[i]).unwrap());
                bw.push_bits(a, 6);
            }
        }
        AutoMode::Byte => {
            bw.push_bits(0b0100, 4);
            bw.push_bits(data.len() as u32, character_count_bits(0b0100, version));
            for &b in data {
                bw.push_bits(u32::from(b), 8);
            }
        }
    }

    // Terminator (up to 4 zero bits)
    let term = (cap_bits - bw.bit_len).min(4);
    bw.push_bits(0, term);
    // Pad to byte boundary
    let align = (8 - (bw.bit_len & 7)) & 7;
    bw.push_bits(0, align);
    // Pad codewords `0xEC, 0x11`
    let mut pad_toggle = false;
    while bw.bytes.len() < layout.total_data_codewords {
        bw.bytes.push(if pad_toggle { 0x11 } else { 0xEC });
        pad_toggle = !pad_toggle;
    }

    assemble_matrix_from_data_codewords(&bw.bytes, version, options.ec_level, options.mask)
}

/// Re-synthesizes the exact binary QR matrix (`size * size`, `1`=dark, `0`=light) from already-known
/// `(data_codewords, version, ec_level, mask)` in `< 5 us`!
/// Powers **Analysis-by-Synthesis** optical PSF & subpixel phase calibration inside `qristal-vision`!
pub fn synthesize_exact_matrix(
    data_codewords: &[u8],
    version: Version,
    ec_level: EcLevel,
    mask: u8,
) -> Option<Vec<u8>> {
    let layout = BlockLayout::for_version(version, ec_level);
    if data_codewords.len() < layout.total_data_codewords || mask > 7 {
        return None;
    }
    assemble_matrix_from_data_codewords(
        &data_codewords[..layout.total_data_codewords],
        version,
        ec_level,
        Some(mask),
    )
    .ok()
    .map(|e| e.modules)
}

fn assemble_matrix_from_data_codewords(
    data_cw: &[u8],
    version: Version,
    ec_level: EcLevel,
    fixed_mask: Option<u8>,
) -> Result<EncodedQr, EncodeError> {
    let layout = BlockLayout::for_version(version, ec_level);
    let num_blocks = layout.total_blocks;
    let mut data_blocks: Vec<&[u8]> = Vec::with_capacity(num_blocks);
    let mut ec_blocks: Vec<Vec<u8>> = Vec::with_capacity(num_blocks);

    let mut pos = 0usize;
    for bi in 0..num_blocks {
        let (d_cnt, _) = layout.block_spec(bi);
        let slice = &data_cw[pos..(pos + d_cnt)];
        pos += d_cnt;
        ec_blocks.push(rs_encode_parity(slice, layout.ec_per_block));
        data_blocks.push(slice);
    }

    let max_data_len = layout
        .group2
        .map_or(layout.group1.data_count, |g2| g2.data_count);
    let mut interleaved = Vec::with_capacity(layout.total_codewords);
    for col in 0..max_data_len {
        for block in &data_blocks {
            if col < block.len() {
                interleaved.push(block[col]);
            }
        }
    }
    for col in 0..layout.ec_per_block {
        for ec in &ec_blocks {
            interleaved.push(ec[col]);
        }
    }

    let size = version.matrix_size();
    let total_cells = size * size;
    let mut base_grid = vec![0u8; total_cells];
    let mut is_fn = vec![false; total_cells];

    for r in 0..size {
        for c in 0..size {
            let idx = r * size + c;
            is_fn[idx] = is_function_module(version, r, c);
            if let Some(b) = fixed_function_bit(version, r, c) {
                base_grid[idx] = b;
            }
        }
    }

    let coords = zigzag_data_coords(version);
    for (bit_idx, &(r_u8, c_u8)) in coords.iter().enumerate() {
        let byte_idx = bit_idx >> 3;
        let bit = if byte_idx < interleaved.len() {
            (interleaved[byte_idx] >> (7 - (bit_idx & 7))) & 1
        } else {
            0 // Remainder bits (`0`)
        };
        base_grid[usize::from(r_u8) * size + usize::from(c_u8)] = bit;
    }

    let mut runs_scratch = vec![0u16; size + 4];
    if let Some(m) = fixed_mask {
        let mut grid = base_grid;
        for r in 0..size {
            for c in 0..size {
                let idx = r * size + c;
                if !is_fn[idx] && mask_bit(m, r, c) {
                    grid[idx] ^= 1;
                }
            }
        }
        write_format_bits(&mut grid, size, ec_level, m);
        let pen = evaluate_iso_mask_penalty(&grid, size, &mut runs_scratch);
        return Ok(EncodedQr {
            version,
            ec_level,
            mask: m,
            size,
            modules: grid,
            penalty_score: pen,
        });
    }

    let mut best_mask = 0u8;
    let mut best_pen = u32::MAX;
    let mut best_grid = Vec::new();
    let mut work = vec![0u8; total_cells];

    for m in 0..8u8 {
        work.copy_from_slice(&base_grid);
        for r in 0..size {
            for c in 0..size {
                let idx = r * size + c;
                if !is_fn[idx] && mask_bit(m, r, c) {
                    work[idx] ^= 1;
                }
            }
        }
        write_format_bits(&mut work, size, ec_level, m);
        let pen = evaluate_iso_mask_penalty(&work, size, &mut runs_scratch);
        if pen < best_pen {
            best_pen = pen;
            best_mask = m;
            best_grid.clone_from(&work);
        }
    }

    Ok(EncodedQr {
        version,
        ec_level,
        mask: best_mask,
        size,
        modules: best_grid,
        penalty_score: best_pen,
    })
}
