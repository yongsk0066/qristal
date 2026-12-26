use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EcLevel {
    L = 0,
    M = 1,
    Q = 2,
    H = 3,
}

impl EcLevel {
    pub const ALL: [Self; 4] = [Self::L, Self::M, Self::Q, Self::H];

    #[inline]
    pub const fn from_format_bits(bits: u8) -> Self {
        match bits & 0b11 {
            0b01 => Self::L,
            0b00 => Self::M,
            0b11 => Self::Q,
            _ => Self::H,
        }
    }

    #[inline]
    pub const fn to_format_bits(self) -> u8 {
        match self {
            Self::L => 0b01,
            Self::M => 0b00,
            Self::Q => 0b11,
            Self::H => 0b10,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::L => "L",
            Self::M => "M",
            Self::Q => "Q",
            Self::H => "H",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version(pub u8);

impl Version {
    #[inline]
    pub const fn new(v: u8) -> Option<Self> {
        if v >= 1 && v <= 40 {
            Some(Self(v))
        } else {
            None
        }
    }

    #[inline]
    pub const fn from_matrix_size(size: usize) -> Option<Self> {
        if size >= 21 && size <= 177 && (size - 17) % 4 == 0 {
            Self::new(((size - 17) / 4) as u8)
        } else {
            None
        }
    }

    #[inline]
    pub const fn matrix_size(self) -> usize {
        17 + 4 * (self.0 as usize)
    }

    #[inline]
    pub fn alignment_centers(self) -> &'static [u8] {
        let row = &ALIGNMENT_CENTERS[(self.0 - 1) as usize];
        let mut len = 0usize;
        while len < 7 && row[len] != 0 {
            len += 1;
        }
        &row[..len]
    }
}

pub const FORMAT_INFO_MASK: u16 = 0x5412;
pub const FORMAT_GENERATOR_POLYNOMIAL: u32 = 0x537;
pub const VERSION_GENERATOR_POLYNOMIAL: u32 = 0x1F25;

pub const ALPHANUMERIC_CHARS: &[u8; 45] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

pub const TOTAL_CODEWORDS: [usize; 40] = [
    26, 44, 70, 100, 134, 172, 196, 242, 292, 346, 404, 466, 532, 581, 655, 733, 815, 901, 991,
    1085, 1156, 1258, 1364, 1474, 1588, 1706, 1828, 1921, 2051, 2185, 2323, 2465, 2611, 2761, 2876,
    3034, 3196, 3362, 3532, 3706,
];

pub const REMAINDER_BITS: [u8; 40] = [
    0, 7, 7, 7, 7, 7, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3,
    3, 3, 0, 0, 0, 0, 0, 0,
];

const BLOCK_COUNT: [[u8; 40]; 4] = [
    // L
    [
        1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8, 8, 9, 9, 10, 12, 12, 12, 13,
        14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25,
    ],
    // M
    [
        1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14, 16, 17, 17, 18, 20, 21, 23,
        25, 26, 28, 29, 31, 33, 35, 37, 38, 40, 43, 45, 47, 49,
    ],
    // Q
    [
        1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 8, 10, 12, 16, 12, 17, 16, 18, 21, 20, 23, 23, 25, 27, 29,
        34, 34, 35, 38, 40, 43, 45, 48, 51, 53, 56, 59, 62, 65, 68,
    ],
    // H
    [
        1, 1, 2, 4, 4, 4, 5, 6, 8, 8, 11, 11, 16, 16, 18, 16, 19, 21, 25, 25, 25, 34, 30, 32, 35,
        37, 40, 42, 45, 48, 51, 54, 57, 60, 63, 66, 70, 74, 77, 81,
    ],
];

const EC_PER_BLOCK: [[u8; 40]; 4] = [
    // L
    [
        7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28, 28, 28, 30,
        30, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30,
    ],
    // M
    [
        10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26, 26, 28, 28,
        28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28,
    ],
    // Q
    [
        13, 22, 18, 26, 18, 24, 18, 22, 20, 24, 28, 26, 24, 20, 30, 24, 28, 28, 26, 30, 28, 30, 30,
        30, 30, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30,
    ],
    // H
    [
        17, 28, 22, 16, 22, 28, 26, 26, 24, 28, 24, 28, 22, 24, 24, 30, 28, 28, 26, 28, 30, 24, 30,
        30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30,
    ],
];

pub const ALIGNMENT_CENTERS: [[u8; 7]; 40] = [
    [0, 0, 0, 0, 0, 0, 0],
    [6, 18, 0, 0, 0, 0, 0],
    [6, 22, 0, 0, 0, 0, 0],
    [6, 26, 0, 0, 0, 0, 0],
    [6, 30, 0, 0, 0, 0, 0],
    [6, 34, 0, 0, 0, 0, 0],
    [6, 22, 38, 0, 0, 0, 0],
    [6, 24, 42, 0, 0, 0, 0],
    [6, 26, 46, 0, 0, 0, 0],
    [6, 28, 50, 0, 0, 0, 0],
    [6, 30, 54, 0, 0, 0, 0],
    [6, 32, 58, 0, 0, 0, 0],
    [6, 34, 62, 0, 0, 0, 0],
    [6, 26, 46, 66, 0, 0, 0],
    [6, 26, 48, 70, 0, 0, 0],
    [6, 26, 50, 74, 0, 0, 0],
    [6, 30, 54, 78, 0, 0, 0],
    [6, 30, 56, 82, 0, 0, 0],
    [6, 30, 58, 86, 0, 0, 0],
    [6, 34, 62, 90, 0, 0, 0],
    [6, 28, 50, 72, 94, 0, 0],
    [6, 26, 50, 74, 98, 0, 0],
    [6, 30, 54, 78, 102, 0, 0],
    [6, 28, 54, 80, 106, 0, 0],
    [6, 32, 58, 84, 110, 0, 0],
    [6, 30, 58, 86, 114, 0, 0],
    [6, 34, 62, 90, 118, 0, 0],
    [6, 26, 50, 74, 98, 122, 0],
    [6, 30, 54, 78, 102, 126, 0],
    [6, 26, 52, 78, 104, 130, 0],
    [6, 30, 56, 82, 108, 134, 0],
    [6, 34, 60, 86, 112, 138, 0],
    [6, 30, 58, 86, 114, 142, 0],
    [6, 34, 62, 90, 118, 146, 0],
    [6, 30, 54, 78, 102, 126, 150],
    [6, 24, 50, 76, 102, 128, 154],
    [6, 28, 54, 80, 106, 132, 158],
    [6, 32, 58, 84, 110, 136, 162],
    [6, 26, 54, 82, 110, 138, 166],
    [6, 30, 58, 86, 114, 142, 170],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockGroup {
    pub blocks: usize,
    pub total_count: usize,
    pub data_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockLayout {
    pub ec_per_block: usize,
    pub group1: BlockGroup,
    pub group2: Option<BlockGroup>,
    pub total_blocks: usize,
    pub total_data_codewords: usize,
    pub total_codewords: usize,
}

impl BlockLayout {
    #[inline]
    pub const fn for_version(version: Version, ec: EcLevel) -> Self {
        let idx = (version.0 - 1) as usize;
        let total = TOTAL_CODEWORDS[idx];
        let count = BLOCK_COUNT[ec as usize][idx] as usize;
        let ec_per_block = EC_PER_BLOCK[ec as usize][idx] as usize;
        let short_size = total / count;
        let long_count = total % count;
        let g1_blocks = count - long_count;
        let g1 = BlockGroup {
            blocks: g1_blocks,
            total_count: short_size,
            data_count: short_size - ec_per_block,
        };
        let (g2, g2_data) = if long_count > 0 {
            (
                Some(BlockGroup {
                    blocks: long_count,
                    total_count: short_size + 1,
                    data_count: short_size + 1 - ec_per_block,
                }),
                long_count * (short_size + 1 - ec_per_block),
            )
        } else {
            (None, 0)
        };
        Self {
            ec_per_block,
            group1: g1,
            group2: g2,
            total_blocks: count,
            total_data_codewords: g1_blocks * g1.data_count + g2_data,
            total_codewords: total,
        }
    }

    #[inline]
    pub const fn block_spec(&self, block_idx: usize) -> (usize, usize) {
        if block_idx < self.group1.blocks {
            (self.group1.data_count, self.group1.total_count)
        } else if let Some(g2) = self.group2 {
            (g2.data_count, g2.total_count)
        } else {
            (0, 0)
        }
    }
    /// Interleaved symbol offsets, in the block's own data/parity order.
    /// All blocks occupy the short data columns. Only long blocks have
    /// the last, compacted column. Parity restarts at full width.
    pub(crate) fn stream_indices(&self, block: usize) -> impl ExactSizeIterator<Item = usize> + '_ {
        let (data, total) = self.block_spec(block);
        (0..total).map(move |col| {
            if col < self.group1.data_count {
                col * self.total_blocks + block
            } else if col < data {
                col * self.total_blocks + (block - self.group1.blocks)
            } else {
                self.total_data_codewords + (col - data) * self.total_blocks + block
            }
        })
    }
}

const fn bch_codeword(data: u32, parity_bits: u32, poly: u32) -> u32 {
    let shifted = data << parity_bits;
    let mut rem = shifted;
    if rem != 0 {
        let mut shift = (31 - rem.leading_zeros()) as i32 - (parity_bits as i32);
        while shift >= 0 {
            if (rem & (1 << (shift as u32 + parity_bits))) != 0 {
                rem ^= poly << (shift as u32);
            }
            shift -= 1;
        }
    }
    shifted | rem
}

const fn build_format_words() -> [u16; 32] {
    let mut out = [0u16; 32];
    let mut i = 0u32;
    while i < 32 {
        out[i as usize] = bch_codeword(i, 10, FORMAT_GENERATOR_POLYNOMIAL) as u16;
        i += 1;
    }
    out
}

const fn build_version_words() -> [u32; 34] {
    let mut out = [0u32; 34];
    let mut i = 0u32;
    while i < 34 {
        out[i as usize] = bch_codeword(i + 7, 12, VERSION_GENERATOR_POLYNOMIAL);
        i += 1;
    }
    out
}

// Constant evaluation on the minimum toolchain cannot read a static.
const FORMAT_TABLE: [u16; 32] = build_format_words();

/// Unmasked 15-bit BCH(15,5) format codewords (`index = (ec_bits << 3) | mask`).
pub static FORMAT_WORDS: [u16; 32] = FORMAT_TABLE;

/// Masked 15-bit BCH(15,5) format codewords as placed in the QR matrix (`FORMAT_WORDS[i] ^ 0x5412`).
pub const fn masked_format_word(ec: EcLevel, mask: u8) -> u16 {
    let data = ((ec.to_format_bits() as usize) << 3) | ((mask & 7) as usize);
    FORMAT_TABLE[data] ^ FORMAT_INFO_MASK
}

/// 18-bit Golay(18,6) version codewords for `V7..=V40` (`index = version - 7`).
pub static VERSION_WORDS: [u32; 34] = build_version_words();

/// Copy 1 format module locations `(row, col)` ordered from bit 0 (`MSB` in ISO Figure 25 string) to bit 14 (`LSB`).
/// Matches `formatExtractor.ts`: `bitIndex 0` -> `(8, 0)` (MSB `1 << 14`), `bitIndex 14` -> `(0, 8)` (LSB `1 << 0`).
pub const FORMAT_COPY1_COORDS: [(usize, usize); 15] = [
    (8, 0),
    (8, 1),
    (8, 2),
    (8, 3),
    (8, 4),
    (8, 5),
    (8, 7),
    (8, 8),
    (7, 8),
    (5, 8),
    (4, 8),
    (3, 8),
    (2, 8),
    (1, 8),
    (0, 8),
];

#[inline]
pub const fn format_copy2_coord(size: usize, bit_index: usize) -> (usize, usize) {
    if bit_index < 7 {
        (size - 1 - bit_index, 8)
    } else {
        (8, size - 15 + bit_index)
    }
}

/// Returns `true` if `(row, col)` is a reserved ISO/IEC 18004 function module (never masked, never data).
pub fn is_function_module(version: Version, row: usize, col: usize) -> bool {
    let size = version.matrix_size();
    // 1. Three 7x7 finders + 1-module separators (`8x8` corners)
    if (row < 8 && col < 8) || (row < 8 && col + 8 >= size) || (row + 8 >= size && col < 8) {
        return true;
    }
    // 2. Format info strips + Dark module `(size - 8, 8)`
    if (row == 8 && (col < 9 || col + 8 >= size)) || (col == 8 && (row < 9 || row + 8 >= size)) {
        return true;
    }
    // 3. Timing patterns
    if row == 6 || col == 6 {
        return true;
    }
    // 4. Version info (`V7..=V40`): bottom-left `3x6` (`rows size-11..size-8, cols 0..6`) & top-right `6x3`
    if version.0 >= 7
        && ((row + 11 >= size && row + 8 < size && col < 6)
            || (col + 11 >= size && col + 8 < size && row < 6))
    {
        return true;
    }
    // 5. Annex E `5x5` alignment patterns (excluding the 3 finder corners)
    alignment_radius(version, row, col).is_some()
}

// A cell can belong to an alignment square only inside a 5-row strip.
// Keep reserved-cell and expected-bit tests on exactly the same footprint.
// On V40 most cells now inspect seven row distances instead of 49 pairs.
#[inline]
fn alignment_radius(version: Version, row: usize, col: usize) -> Option<usize> {
    let size = version.matrix_size();
    let centers = version.alignment_centers();
    for &cy in centers {
        let cy = usize::from(cy);
        let dy = row.abs_diff(cy);
        if dy > 2 {
            continue;
        }
        for &cx in centers {
            let cx = usize::from(cx);
            let dx = col.abs_diff(cx);
            if dx > 2 {
                continue;
            }
            if !overlaps_finder(size, cy, cx) {
                return Some(dx.max(dy));
            }
        }
    }
    None
}

// Coordinates are reflected around the outermost module at each corner.
// A 7 × 7 bullseye and its white separator share this one template.
#[inline]
fn finder_bit(r: usize, c: usize) -> u8 {
    u8::from(matches!(r.abs_diff(3).max(c.abs_diff(3)), 0 | 1 | 3))
}

pub(crate) fn visit_finders(n: usize, mut visit: impl FnMut(usize, usize, u8)) {
    for r in 0..8 {
        for c in 0..8 {
            let bit = finder_bit(r, c);
            visit(r, c, bit);
            visit(r, n - 1 - c, bit);
            visit(n - 1 - r, c, bit);
        }
    }
}

/// Visit each module with a value fixed by the version exactly once, in
/// pattern order. The format, variable data, and remainder bits are excluded.
/// Consumers that accumulate floating point scores in raster order should
/// keep using [`fixed_function_bit`] in their original order.
pub fn visit_fixed_function_bits(version: Version, mut visit: impl FnMut(usize, usize, u8)) {
    let n = version.matrix_size();
    visit_finders(n, &mut visit);
    visit(n - 8, 8, 1);
    for i in 8..n - 8 {
        let bit = u8::from(i % 2 == 0);
        visit(6, i, bit);
        visit(i, 6, bit);
    }
    let centers = version.alignment_centers();
    for &cy in centers {
        let y = usize::from(cy);
        for &cx in centers {
            let x = usize::from(cx);
            if overlaps_finder(n, y, x) {
                continue;
            }
            // Centers are even. Along either timing line a 5×5 pattern
            // agrees exactly with the alternating bits already emitted.
            for r in y - 2..=y + 2 {
                for c in x - 2..=x + 2 {
                    if r != 6 && c != 6 {
                        visit(r, c, u8::from(r.abs_diff(y).max(c.abs_diff(x)) != 1));
                    }
                }
            }
        }
    }
    if version.0 >= 7 {
        let word = VERSION_WORDS[usize::from(version.0) - 7];
        for i in 0..18 {
            let (r, c) = (i / 3, n - 11 + i % 3);
            let bit = ((word >> i) & 1) as u8;
            visit(r, c, bit);
            visit(c, r, bit);
        }
    }
}

#[inline]
fn overlaps_finder(size: usize, cy: usize, cx: usize) -> bool {
    (cy <= 8 && cx <= 8) || (cy <= 8 && cx + 9 >= size) || (cy + 9 >= size && cx <= 8)
}

/// Evaluates known ground-truth bit (`Some(1)` = dark, `Some(0)` = light, `None` = data/format)
/// for fixed geometric function patterns (`finders`, `separators`, `timing`, `dark module`, `alignment`).
pub fn fixed_function_bit(version: Version, row: usize, col: usize) -> Option<u8> {
    let size = version.matrix_size();
    if row >= size || col >= size {
        return None;
    }
    if row < 8 && col < 8 {
        return Some(finder_bit(row, col));
    }
    if row < 8 && col + 8 >= size {
        return Some(finder_bit(row, size - 1 - col));
    }
    if row + 8 >= size && col < 8 {
        return Some(finder_bit(size - 1 - row, col));
    }
    // Dark module
    if row == size - 8 && col == 8 {
        return Some(1);
    }
    // Alignment patterns (check BEFORE timing because center=6 alignment overlaps timing identically!)
    if let Some(d) = alignment_radius(version, row, col) {
        return Some(u8::from(d == 0 || d == 2));
    }
    // Timing strips
    if row == 6 && (8..(size - 8)).contains(&col) {
        return Some(u8::from(col % 2 == 0));
    }
    if col == 6 && (8..(size - 8)).contains(&row) {
        return Some(u8::from(row % 2 == 0));
    }
    // Version blocks (`V7..=V40`)
    if version.0 >= 7 {
        let vw = VERSION_WORDS[(version.0 - 7) as usize];
        // Bottom-left: col 0..6, row size-11..size-8 (`bit_idx = col * 3 + (row - (size - 11))`)
        if row >= size - 11 && row < size - 8 && col < 6 {
            let bit_idx = col * 3 + (row - (size - 11));
            return Some(((vw >> bit_idx) & 1) as u8);
        }
        // Top-right: row 0..6, col size-11..size-8 (`bit_idx = row * 3 + (col - (size - 11))`)
        if col >= size - 11 && col < size - 8 && row < 6 {
            let bit_idx = row * 3 + (col - (size - 11));
            return Some(((vw >> bit_idx) & 1) as u8);
        }
    }
    None
}

#[inline]
pub const fn mask_bit(mask_id: u8, row: usize, col: usize) -> bool {
    match mask_id & 7 {
        0 => (row + col) % 2 == 0,
        1 => row % 2 == 0,
        2 => col % 3 == 0,
        3 => (row + col) % 3 == 0,
        4 => ((row / 2) + (col / 3)) % 2 == 0,
        5 => ((row * col) % 2) + ((row * col) % 3) == 0,
        6 => (((row * col) % 2) + ((row * col) % 3)) % 2 == 0,
        _ => (((row + col) % 2) + ((row * col) % 3)) % 2 == 0,
    }
}

/// Computes the ordered `(row, col)` sequence of all data + ECC + remainder cells in ISO/IEC 18004 zigzag order.
pub fn zigzag_data_coords(version: Version) -> Vec<(u8, u8)> {
    let size = version.matrix_size();
    let mut fn_map = alloc::vec![false; size * size];
    for r in 0..size {
        for c in 0..size {
            fn_map[r * size + c] = is_function_module(version, r, c);
        }
    }
    let mut out = Vec::with_capacity(TOTAL_CODEWORDS[(version.0 - 1) as usize] * 8 + 8);
    let mut upwards = true;
    let mut right = (size - 1) as isize;
    while right > 0 {
        if right == 6 {
            right -= 1;
        }
        let r_col = right as usize;
        let l_col = (right - 1) as usize;
        for offset in 0..size {
            let row = if upwards { size - 1 - offset } else { offset };
            if !fn_map[row * size + r_col] {
                out.push((row as u8, r_col as u8));
            }
            if !fn_map[row * size + l_col] {
                out.push((row as u8, l_col as u8));
            }
        }
        upwards = !upwards;
        right -= 2;
    }
    out
}

/// Character count indicator bit width (ISO/IEC 18004 Table 3).
#[inline]
pub const fn character_count_bits(mode_nibble: u8, version: Version) -> usize {
    let tier = if version.0 <= 9 {
        0
    } else if version.0 <= 26 {
        1
    } else {
        2
    };
    match mode_nibble {
        0b0001 => [10, 12, 14][tier],         // Numeric
        0b0010 => [9, 11, 13][tier],          // Alphanumeric
        0b0100 => [8, 16, 16][tier],          // Byte
        0b1000 | 0b1101 => [8, 10, 12][tier], // Kanji / Hanzi
        _ => 0,
    }
}

#[cfg(test)]
mod fixed_pattern_tests {
    use super::*;
    use crate::decode::SoftGrid;

    #[test]
    fn sparse_support_is_the_scalar_predicate_once_for_every_version() {
        for id in 1..=40 {
            let v = Version::new(id).unwrap();
            let n = v.matrix_size();
            let mut got = alloc::vec![None; n*n];
            visit_fixed_function_bits(v, |r, c, bit| {
                assert!(r < n && c < n);
                assert!(
                    got[r * n + c].replace(bit).is_none(),
                    "duplicate V{id} {r},{c}"
                );
            });
            let mut count = (0, 0);
            let llr = (0..n * n)
                .map(|i| {
                    let expected = fixed_function_bit(v, i / n, i % n);
                    assert_eq!(got[i], expected, "V{id} offset {i}");
                    let l: f32 = [-1., 1., 0., 0.2, -0.2, f32::NAN][i % 6];
                    if let Some(bit) = expected {
                        count.0 += usize::from(l.abs() > 0.2 && u8::from(l < 0.) == bit);
                        count.1 += 1;
                    }
                    l
                })
                .collect();
            assert_eq!(
                SoftGrid::new(n, llr).unwrap().structure_match_ratio(0.2),
                count
            );
        }
    }
}
