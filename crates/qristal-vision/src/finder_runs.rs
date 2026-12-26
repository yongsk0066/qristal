use std::cell::RefCell;

const MAX_RAW_FINDERS: usize = 1024;
const MAX_OUTPUT_FINDERS: usize = 256;
pub const RUN_RECORD_STRIDE: usize = 4;

#[derive(Clone, Copy)]
struct RawRunFinder {
    x: f64,
    y: f64,
    width: f64,
    hits: u32,
    from_hv: bool,
}

#[derive(Default)]
pub struct RunScanner {
    row_words: Vec<u64>,
    found: Vec<RawRunFinder>,
    output: Vec<f64>,
}

#[inline]
fn matches_ratio(a: usize, b: usize, c: usize, d: usize, e: usize) -> bool {
    let total = (a + b + c + d + e) as f64;
    let pitch = total / 7.0;
    let unit_tol = if pitch < 2.8 { 0.92 } else { 0.78 };
    let core_tol = if pitch < 2.8 { 1.45 } else { 1.30 };
    pitch >= 0.8
        && (c as f64 - 3.0 * pitch).abs() <= core_tol * pitch
        && (a as f64 - pitch).abs() <= unit_tol * pitch
        && (b as f64 - pitch).abs() <= unit_tol * pitch
        && (d as f64 - pitch).abs() <= unit_tol * pitch
        && (e as f64 - pitch).abs() <= unit_tol * pitch
}

#[inline]
fn cross_section(
    binary: &[u8],
    center: isize,
    step: isize,
    before: usize,
    after: usize,
    limit: usize,
) -> Option<(f64, f64)> {
    if binary[center as usize] != 0 {
        return None;
    }
    let end_of_band = |mut offset: usize, dir: isize, color: u8, avail: usize| -> usize {
        let last = limit.min(avail);
        while offset <= last {
            let idx = (center + (offset as isize) * dir) as usize;
            if binary[idx] != color {
                break;
            }
            offset += 1;
        }
        offset
    };

    let left_core = end_of_band(1, -step, 0, before);
    let right_core = end_of_band(1, step, 0, after);
    let left_gap = end_of_band(left_core, -step, 255, before);
    let right_gap = end_of_band(right_core, step, 255, after);
    let left_edge = end_of_band(left_gap, -step, 0, before);
    let right_edge = end_of_band(right_gap, step, 0, after);

    let a = left_edge - left_gap;
    let b = left_gap - left_core;
    let c = left_core + right_core - 1;
    let d = right_gap - right_core;
    let e = right_edge - right_gap;
    if !matches_ratio(a, b, c, d, e) {
        return None;
    }
    let shift = (right_core as f64 - left_core as f64) * 0.5;
    let width = (left_edge + right_edge - 1) as f64;
    Some((shift, width))
}

#[inline]
fn verify_core_and_diagonal(
    binary: &[u8],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    size: f64,
) -> bool {
    let ix = cx.round() as isize;
    let iy = cy.round() as isize;
    if ix < 2 || iy < 2 || ix >= (width as isize) - 2 || iy >= (height as isize) - 2 {
        return false;
    }
    let center = iy * (width as isize) + ix;
    if binary[center as usize] != 0 {
        return false;
    }
    let limit = (size * 1.4).ceil() as usize;
    let ux = ix as usize;
    let uy = iy as usize;

    let max_ul = ux.min(uy);
    let max_dr = (width - 1 - ux).min(height - 1 - uy);
    if cross_section(binary, center, (width + 1) as isize, max_ul, max_dr, limit).is_some() {
        return true;
    }

    let max_ur = (width - 1 - ux).min(uy);
    let max_dl = ux.min(height - 1 - uy);
    cross_section(binary, center, (width - 1) as isize, max_ur, max_dl, limit).is_some()
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn pack_row_dark_bits(row: &[u8], words: &mut [u64]) {
    use core::arch::wasm32::*;
    let zeros = u8x16_splat(0);
    let width = row.len();
    words.fill(0);
    let simd_chunks = width / 16;
    for chunk in 0..simd_chunks {
        let base = chunk * 16;
        // SAFETY: base + 16 <= row.len().
        let v = unsafe { v128_load(row.as_ptr().add(base) as *const v128) };
        let mask16 = u8x16_bitmask(u8x16_eq(v, zeros)) as u64;
        words[chunk >> 2] |= mask16 << ((chunk & 3) * 16);
    }
    for x in (simd_chunks * 16)..width {
        if row[x] == 0 {
            words[x >> 6] |= 1u64 << (x & 63);
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn pack_row_dark_bits(row: &[u8], words: &mut [u64]) {
    // Mark *exactly* the zero bytes. Masking off each high bit lets the
    // addition run without carries between lanes. The multiply gathers
    // the low bit of lane i into bit 56+i, in little-endian pixel order.
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    for (word, pixels) in words.iter_mut().zip(row.chunks(64)) {
        let mut packed = 0;
        let mut chunks = pixels.chunks_exact(8);
        for (i, bytes) in chunks.by_ref().enumerate() {
            let x = u64::from_le_bytes(bytes.try_into().unwrap());
            let zeros = !(((x & LOW) + LOW) | x | LOW);
            let mask = (zeros >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56;
            packed |= mask << (i * 8);
        }
        let tail = chunks.remainder();
        let offset = pixels.len() - tail.len();
        for (i, &x) in tail.iter().enumerate() {
            packed |= u64::from(x == 0) << (offset + i);
        }
        *word = packed;
    }
}

/// Exclusive run ends, including the last run even if the word is full.
/// The carry at the left boundary is the first pixel, so zero is never
/// a run. The padded bits beyond the last source pixel are immaterial.
#[inline]
fn run_ends(words: &[u64], width: usize) -> impl Iterator<Item = usize> + '_ {
    let mut previous = words[0] & 1;
    words
        .iter()
        .enumerate()
        .flat_map(move |(i, &word)| {
            let mut changes = word ^ ((word << 1) | previous);
            previous = word >> 63;
            core::iter::from_fn(move || {
                if changes == 0 {
                    return None;
                }
                let pos = i * 64 + changes.trailing_zeros() as usize;
                changes &= changes - 1;
                Some(pos)
            })
        })
        .take_while(move |&p| p < width)
        .chain(core::iter::once(width))
}

impl RunScanner {
    pub fn scan_on(&mut self, binary: &[u8], width: usize, height: usize) -> usize {
        self.scan_on_until(binary, width, height, None)
    }
    pub(crate) fn scan_on_until(
        &mut self,
        binary: &[u8],
        width: usize,
        height: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> usize {
        self.output.clear();
        if width < 7 || height < 7 || binary.len() < width * height {
            return 0;
        }
        let word_count = width.div_ceil(64);
        if self.row_words.len() < word_count {
            self.row_words.resize(word_count, 0);
        }
        self.found.clear();

        let stride = (height / 420).max(1);
        let mut y = 0;
        let mut rows = crate::scan::ScanBatch::linear(width);
        while y < height {
            if rows.starts_stripe() && budget.is_some_and(|b| !b.has_time_budget()) {
                self.found.clear();
                return 0;
            }
            let row_off = y * width;
            pack_row_dark_bits(
                &binary[row_off..(row_off + width)],
                &mut self.row_words[..word_count],
            );

            let mut a = 0usize;
            let mut b = 0usize;
            let mut c = 0usize;
            let mut d = 0usize;
            let mut run_start = 0usize;
            let mut cur_dark = (self.row_words[0] & 1) != 0;
            for pos in run_ends(&self.row_words[..word_count], width) {
                let e = pos - run_start;
                if cur_dark && a > 0 && matches_ratio(a, b, c, d, e) {
                    let cx_f = (pos - e - d) as f64 - ((c + 1) as f64) * 0.5;
                    let cx = cx_f.round() as isize;
                    if cx >= 0 && (cx as usize) < width {
                        let ux = cx as usize;
                        let span = a + b + c + d + e;
                        if let Some((v_shift, v_width)) = cross_section(
                            binary,
                            (row_off + ux) as isize,
                            width as isize,
                            y,
                            height - y - 1,
                            span * 2,
                        ) {
                            let ratio = v_width / (span as f64);
                            if ratio > 0.45 && ratio < 2.2 {
                                let cy = (y as f64 + v_shift).round() as isize;
                                if cy >= 0 && (cy as usize) < height {
                                    let uy = cy as usize;
                                    if let Some((h_shift, h_width)) = cross_section(
                                        binary,
                                        (uy * width + ux) as isize,
                                        1,
                                        ux,
                                        width - ux - 1,
                                        span * 2,
                                    ) {
                                        let px = (ux as f64) + h_shift;
                                        let py = (y as f64) + v_shift;
                                        let size = (v_width + h_width) * 0.5;
                                        if let Some(old) = self.found.iter_mut().find(|p| {
                                            (p.x - px).abs() < size * 0.2
                                                && (p.y - py).abs() < size * 0.2
                                                && (p.width - size).abs() < size * 0.55
                                        }) {
                                            old.hits += 1;
                                            let inv = 1.0 / f64::from(old.hits);
                                            old.x += (px - old.x) * inv;
                                            old.y += (py - old.y) * inv;
                                            old.width += (size - old.width) * inv;
                                        } else if self.found.len() < MAX_RAW_FINDERS {
                                            self.found.push(RawRunFinder {
                                                x: px,
                                                y: py,
                                                width: size,
                                                hits: 1,
                                                from_hv: true,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                a = b;
                b = c;
                c = d;
                d = e;
                run_start = pos;
                cur_dark = !cur_dark;
            }
            y += stride;
        }

        // +45° / -45° orthogonal diagonal 1:1:3:1:1 pass: directly resolves finders rotated near ±45°/±135°
        // (`mc-pos-056`, `mc-pos-080`) where axis-aligned H/V scanlines clip diamond tips.
        let total_diags = width + height - 1;
        let diag_stride = (total_diags / 360).max(2);
        let step_main = (width + 1) as isize;
        let step_anti = (width - 1) as isize;
        let mut d_idx = 0usize;
        let mut diagonals = crate::scan::ScanBatch::filtered(width.min(height));
        while d_idx < total_diags {
            if diagonals.starts_stripe() && budget.is_some_and(|b| !b.has_time_budget()) {
                self.found.clear();
                return 0;
            }
            let (x0, y0) = if d_idx < width {
                (width - 1 - d_idx, 0usize)
            } else {
                (0usize, d_idx - width + 1)
            };
            let len = (width - x0).min(height - y0);
            if len >= 7 {
                let base_idx = y0 * width + x0;
                let mut a = 0usize;
                let mut b = 0usize;
                let mut c = 0usize;
                let mut d = 0usize;
                let mut start = 0usize;
                let mut start_color = binary[base_idx];

                for s in 1..=len {
                    let cur_color = if s < len {
                        binary[base_idx + s * (width + 1)]
                    } else {
                        start_color ^ 255
                    };
                    if s < len && cur_color == start_color {
                        continue;
                    }
                    let e = s - start;
                    if start_color == 0 && a > 0 && matches_ratio(a, b, c, d, e) {
                        let c_step = ((s - e - d) as f64 - ((c + 1) as f64) * 0.5).round() as isize;
                        let ux_i = (x0 as isize) + c_step;
                        let uy_i = (y0 as isize) + c_step;
                        if ux_i >= 1
                            && uy_i >= 1
                            && (ux_i as usize) + 1 < width
                            && (uy_i as usize) + 1 < height
                        {
                            let ux = ux_i as usize;
                            let uy = uy_i as usize;
                            let span = a + b + c + d + e;
                            let max_ur = (width - 1 - ux).min(uy);
                            let max_dl = ux.min(height - 1 - uy);
                            if let Some((anti_shift, anti_steps)) = cross_section(
                                binary,
                                (uy * width + ux) as isize,
                                step_anti,
                                max_ur,
                                max_dl,
                                span * 2,
                            ) {
                                let ratio = anti_steps / (span as f64);
                                if ratio > 0.45 && ratio < 2.2 {
                                    let rx_i = (ux as f64 - anti_shift).round() as isize;
                                    let ry_i = (uy as f64 + anti_shift).round() as isize;
                                    if rx_i >= 1
                                        && ry_i >= 1
                                        && (rx_i as usize) + 1 < width
                                        && (ry_i as usize) + 1 < height
                                    {
                                        let rx = rx_i as usize;
                                        let ry = ry_i as usize;
                                        let max_ul = rx.min(ry);
                                        let max_dr = (width - 1 - rx).min(height - 1 - ry);
                                        if let Some((main_shift, main_steps)) = cross_section(
                                            binary,
                                            (ry * width + rx) as isize,
                                            step_main,
                                            max_ul,
                                            max_dr,
                                            span * 2,
                                        ) {
                                            let px = (ux as f64) - anti_shift + main_shift;
                                            let py = (uy as f64) + anti_shift + main_shift;
                                            let diag_size = (anti_steps + main_steps)
                                                * 0.5
                                                * core::f64::consts::SQRT_2;
                                            if let Some(old) = self.found.iter_mut().find(|p| {
                                                let tol = p.width.max(diag_size) * 0.28;
                                                (p.x - px).abs() < tol
                                                    && (p.y - py).abs() < tol
                                                    && (p.width - diag_size).abs()
                                                        < p.width.max(diag_size) * 0.55
                                            }) {
                                                old.hits += 1;
                                                if !old.from_hv {
                                                    let inv = 1.0 / f64::from(old.hits);
                                                    old.x += (px - old.x) * inv;
                                                    old.y += (py - old.y) * inv;
                                                    old.width += (diag_size - old.width) * inv;
                                                }
                                            } else if self.found.len() < MAX_RAW_FINDERS {
                                                self.found.push(RawRunFinder {
                                                    x: px,
                                                    y: py,
                                                    width: diag_size,
                                                    hits: 1,
                                                    from_hv: false,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    a = b;
                    b = c;
                    c = d;
                    d = e;
                    start = s;
                    start_color = cur_color;
                }
            }
            d_idx += diag_stride;
        }

        self.found.retain(|p| {
            if p.from_hv {
                p.hits >= 2
                    || (p.width < 14.0
                        && verify_core_and_diagonal(binary, width, height, p.x, p.y, p.width))
            } else {
                if p.hits < 2 || p.width < 10.0 {
                    return false;
                }
                let ix = p.x.round() as isize;
                let iy = p.y.round() as isize;
                if ix < 2 || iy < 2 || ix >= (width as isize) - 2 || iy >= (height as isize) - 2 {
                    return false;
                }
                let center = (iy as usize) * width + (ix as usize);
                if binary[center] != 0 {
                    return false;
                }
                // 2D core boundedness invariant: all 4 cardinal rays must exit the dark 3x3 core
                // into the 5x5 white ring within `0.55 * p.width` px (rejects 1D stripes/barcodes!).
                let max_core_r = ((p.width * 0.55).ceil() as isize).max(3);
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let mut hit_white = false;
                    for r in 1..=max_core_r {
                        let nx = ix + dx * r;
                        let ny = iy + dy * r;
                        if nx < 0 || ny < 0 || nx >= (width as isize) || ny >= (height as isize) {
                            break;
                        }
                        if binary[(ny as usize) * width + (nx as usize)] != 0 {
                            hit_white = true;
                            break;
                        }
                    }
                    if !hit_white {
                        return false;
                    }
                }
                let limit = (p.width * 1.5).ceil() as usize;
                let ux = ix as usize;
                let uy = iy as usize;
                cross_section(binary, center as isize, 1, ux, width - 1 - ux, limit).is_some()
                    || cross_section(
                        binary,
                        center as isize,
                        width as isize,
                        uy,
                        height - 1 - uy,
                        limit,
                    )
                    .is_some()
            }
        });
        self.found.sort_by_key(|lhs| std::cmp::Reverse(lhs.hits));
        let count = self.found.len().min(MAX_OUTPUT_FINDERS);
        self.output.reserve(count * RUN_RECORD_STRIDE);
        for item in &self.found[..count] {
            self.output.push(item.x);
            self.output.push(item.y);
            self.output.push(item.width);
            self.output.push(f64::from(item.hits));
        }
        count
    }

    pub fn output_ptr(&self) -> *const f64 {
        self.output.as_ptr()
    }

    pub fn output_slice(&self) -> &[f64] {
        &self.output
    }
}

thread_local! {
    pub static RUNS: RefCell<RunScanner> = RefCell::new(RunScanner::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_runs_agree_with_byte_scans_at_every_word_boundary() {
        for width in 1_usize..=257 {
            for seed in 0..8 {
                let mut x = 1u32;
                let row: Vec<_> = (0..width)
                    .map(|i| {
                        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                        match seed {
                            0 => 0,
                            1 => 255,
                            2 => (i & 1) as u8,
                            3 => ((i / 64) & 1) as u8,
                            4 => ((i / 8) & 1) as u8,
                            5 => (x >> 31) as u8,
                            6 => i as u8,
                            _ => (x >> 24) as u8,
                        }
                    })
                    .collect();
                let mut words = vec![u64::MAX; width.div_ceil(64)];
                pack_row_dark_bits(&row, &mut words);
                for (i, &v) in row.iter().enumerate() {
                    assert_eq!(words[i / 64] >> (i % 64) & 1, u64::from(v == 0));
                }
                let expected = (1..width)
                    .filter(|&i| (row[i - 1] == 0) != (row[i] == 0))
                    .chain(core::iter::once(width));
                assert!(run_ends(&words, width).eq(expected), "{width} {seed}");
            }
        }
    }

    #[test]
    fn bit_packed_scanner_detects_cross_word_finder() {
        let width = 96;
        let height = 96;
        let mut binary = vec![255u8; width * height];
        // Place a 28x28 finder (4px/module) centered around (64, 48) straddling u64 word boundary!
        let ox = 50;
        let oy = 34;
        for my in 0..7 {
            for mx in 0..7 {
                let dark = mx == 0
                    || mx == 6
                    || my == 0
                    || my == 6
                    || ((2..=4).contains(&mx) && (2..=4).contains(&my));
                if dark {
                    for dy in 0..4 {
                        for dx in 0..4 {
                            binary[(oy + my * 4 + dy) * width + (ox + mx * 4 + dx)] = 0;
                        }
                    }
                }
            }
        }
        let mut scanner = RunScanner::default();
        let count = scanner.scan_on(&binary, width, height);
        assert_eq!(count, 1);
        let cx = scanner.output[0];
        let cy = scanner.output[1];
        let w = scanner.output[2];
        assert!((cx - 63.5).abs() < 1.0);
        assert!((cy - 47.5).abs() < 1.0);
        assert!((w - 28.0).abs() < 1.5);
    }
}
