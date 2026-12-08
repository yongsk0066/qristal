/// Stage II Unified `k`-Finder Pose-Clique Graph (`k in {3, 2, 1}`) & Single-Pass Multi-QR Packer.
///
/// Unifies:
/// 1. Multi-plane landmark pooling (`1x` raw, `1x` Retinex, `0.5x` scale-space, Wiener-deblurred,
///    and inverted-polarity `!binary`) in a single resident Rust pass (`< 1.8 ms`).
/// 2. Vertex-disjoint `k = 3` right-angle / projective clique packing for `O(1)` Multi-QR
///    (including mixed normal + inverted symbols on the same frame!).
/// 3. `k = 2` surviving-pair 8-DoF homography + BCH(15,5) verification.
/// 4. `k = 1` surviving single-finder (`12` subpixel concentric corners + Bragg lattice +
///    timing-spine continuation + `5x5` alignment anchor + `< 2us` BCH(15,5) format lock).
use std::cell::RefCell;

// Exact 32 ISO/IEC 18004 unmasked 15-bit BCH(15,5) format codewords (`data << 10 | bch`).
const FORMAT_UNMASKED_WORDS: [u16; 32] = [
    0x0000, 0x0537, 0x0a6e, 0x0f59, 0x11eb, 0x14dc, 0x1b85, 0x1eb2, 0x23d6, 0x26e1, 0x29b8,
    0x2c8f, 0x323d, 0x370a, 0x3853, 0x3d64, 0x429b, 0x47ac, 0x48f5, 0x4dc2, 0x5370, 0x5647,
    0x591e, 0x5c29, 0x614d, 0x647a, 0x6b23, 0x6e14, 0x70a6, 0x7591, 0x7ac8, 0x7fff,
];
const FORMAT_XOR_MASK: u16 = 0x5412;

#[inline]
fn decode_bch15_5_with_erasures(raw_unmasked: u16, known_mask: u16) -> Option<(u8, u32)> {
    let erasures = (!known_mask & 0x7fff).count_ones();
    if erasures > 6 {
        return None;
    }
    let mut best_id = 0u8;
    let mut best_dist = u32::MAX;
    let mut second_dist = u32::MAX;
    for (idx, &cw) in FORMAT_UNMASKED_WORDS.iter().enumerate() {
        let d = ((cw ^ raw_unmasked) & known_mask).count_ones();
        if d < best_dist {
            second_dist = best_dist;
            best_dist = d;
            best_id = idx as u8;
        } else if d < second_dist {
            second_dist = d;
        }
    }
    if 2 * best_dist + erasures <= 6 && best_dist < second_dist {
        Some((best_id, best_dist * 2 + erasures))
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FinderNode {
    pub cx: f64,
    pub cy: f64,
    pub size: f64,
    pub score: f64,
    pub corners: [(f64, f64); 4],
    pub has_quad: bool,
    pub polarity: u8, // 0 = normal dark-on-light, 1 = inverted light-on-dark
}

/// Output record (`20` `f64`s per emitted symbol hypothesis):
/// `[0]`: kind (`3.0` = 3-finder clique, `2.0` = 2-finder homography, `1.0` = 1-finder homography)
/// `[1]`: polarity (`0.0` = normal, `1.0` = inverted)
/// `[2]`: score
/// `[3]`: qr_version (`1..40` when kind is `2` or `1`, else `0` for `3`-finder)
/// For `kind == 3.0`:
///   `[4..7]`: `tl_cx, tl_cy, tl_size`
///   `[7..10]`: `tr_cx, tr_cy, tr_size`
///   `[10..13]`: `bl_cx, bl_cy, bl_size`
///   `[13..20]`: reserved (`0.0`) + detailed 36-float finder quads stored in `clique_finders`!
/// For `kind == 2.0` or `kind == 1.0`:
///   `[4..13]`: `transform[0..9]` mapping source image `(x, y)` -> rectified `(rx, ry)`!
///   `[13]`: `output_size`
///   `[14]`: `module_pitch`
///   `[15]`: `content_offset`
///   `[16..20]`: `[f0_cx, f0_cy, f0_size, bch_cost]`
pub const HYPOTHESIS_STRIDE: usize = 20;

#[derive(Default)]
pub struct PoseGraphState {
    cached_generation: u64,
    cached_width: usize,
    cached_height: usize,
    harvested_tier: isize,
    harvested_inv_raw: bool,
    harvested_inv_ret: bool,
    cached_ret_gray: Option<Vec<u8>>,
    cached_ret_bin: Option<Vec<u8>>,
    cached_half_bin: Vec<u8>,
    cached_half_w: usize,
    cached_half_h: usize,
    nodes: Vec<FinderNode>,
    inv_bin: Vec<u8>,
    shifted_bin: Vec<u8>,
    pub hypotheses: Vec<f64>,
    /// Packed `3 * 12 = 36` `f64`s per `kind == 3` hypothesis (full TL, TR, BL `FinderPattern` records).
    pub clique_finders: Vec<f64>,
}

#[inline]
pub(crate) fn resolve_rectified_pitch(qr_size: usize, quiet_zone: usize) -> f64 {
    let total = qr_size + quiet_zone * 2;
    let target = (970 / total).clamp(5, 10);
    target as f64
}

#[inline]
fn node_quad_axes(n: &FinderNode) -> Option<[(f64, f64); 2]> {
    if !n.has_quad {
        return None;
    }
    let ccw = sort_corners_ccw(n.cx, n.cy, n.corners);
    let e0x = (ccw[1].0 - ccw[0].0) + (ccw[2].0 - ccw[3].0);
    let e0y = (ccw[1].1 - ccw[0].1) + (ccw[2].1 - ccw[3].1);
    let e1x = (ccw[3].0 - ccw[0].0) + (ccw[2].0 - ccw[1].0);
    let e1y = (ccw[3].1 - ccw[0].1) + (ccw[2].1 - ccw[1].1);
    let l0 = e0x.hypot(e0y);
    let l1 = e1x.hypot(e1y);
    if l0 < 1e-6 || l1 < 1e-6 {
        return None;
    }
    Some([(e0x / l0, e0y / l0), (e1x / l1, e1y / l1)])
}

/// `PGL(3)` incidence score in `[0, 4]` for treating `origin` as `TL` with neighbors `a` and `b`.
#[inline]
fn projective_node_alignment(origin: &FinderNode, a: &FinderNode, b: &FinderNode) -> Option<f64> {
    let ao = node_quad_axes(origin)?;
    let aa = node_quad_axes(a)?;
    let ab = node_quad_axes(b)?;
    let ul = (a.cx - origin.cx).hypot(a.cy - origin.cy);
    let vl = (b.cx - origin.cx).hypot(b.cy - origin.cy);
    if ul < 1e-6 || vl < 1e-6 {
        return None;
    }
    let u = ((a.cx - origin.cx) / ul, (a.cy - origin.cy) / ul);
    let v = ((b.cx - origin.cx) / vl, (b.cy - origin.cy) / vl);
    let dot_abs = |p: (f64, f64), q: (f64, f64)| (p.0 * q.0 + p.1 * q.1).abs();
    let origin_fit = (dot_abs(u, ao[0]) + dot_abs(v, ao[1]))
        .max(dot_abs(u, ao[1]) + dot_abs(v, ao[0]));
    let a_fit = dot_abs(u, aa[0]).max(dot_abs(u, aa[1]));
    let b_fit = dot_abs(v, ab[0]).max(dot_abs(v, ab[1]));
    Some(origin_fit + a_fit + b_fit)
}

/// Solves `8 x 8` linear system `A * x = b` via Gaussian elimination with partial pivoting.
fn solve_8x8(mut a: [[f64; 9]; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for r in (col + 1)..8 {
            let v = a[r][col].abs();
            if v > max_v {
                max_v = v;
                piv = r;
            }
        }
        if max_v < 1e-11 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
        }
        let inv_diag = 1.0 / a[col][col];
        for c in col..9 {
            a[col][c] *= inv_diag;
        }
        for r in 0..8 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f.abs() > 1e-15 {
                for c in col..9 {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
    }
    Some([
        a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8],
    ])
}

/// Normalized DLT homography from `>= 4` `(src_x, src_y) -> (dst_x, dst_y)` correspondences.
pub(crate) fn compute_dlt_homography(corrs: &[((f64, f64), (f64, f64))]) -> Option<[f64; 9]> {
    if corrs.len() < 4 {
        return None;
    }
    let nf = corrs.len() as f64;
    let (mut smx, mut smy, mut dmx, mut dmy) = (0.0, 0.0, 0.0, 0.0);
    for &((sx, sy), (dx, dy)) in corrs {
        smx += sx;
        smy += sy;
        dmx += dx;
        dmy += dy;
    }
    smx /= nf;
    smy /= nf;
    dmx /= nf;
    dmy /= nf;

    let (mut sd, mut dd) = (0.0, 0.0);
    for &((sx, sy), (dx, dy)) in corrs {
        sd += (sx - smx).hypot(sy - smy);
        dd += (dx - dmx).hypot(dy - dmy);
    }
    let s_scale = if sd > 1e-9 {
        core::f64::consts::SQRT_2 * nf / sd
    } else {
        return None;
    };
    let d_scale = if dd > 1e-9 {
        core::f64::consts::SQRT_2 * nf / dd
    } else {
        return None;
    };

    // Normal equations `A^T A h = A^T b` with `h_8 = 1`
    let mut ata = [[0.0_f64; 9]; 8];
    for &((raw_sx, raw_sy), (raw_dx, raw_dy)) in corrs {
        let x = (raw_sx - smx) * s_scale;
        let y = (raw_sy - smy) * s_scale;
        let u = (raw_dx - dmx) * d_scale;
        let v = (raw_dy - dmy) * d_scale;
        let row1 = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        let row2 = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
        for row in [row1, row2] {
            for i in 0..8 {
                for j in i..9 {
                    ata[i][j] += row[i] * row[j];
                }
            }
        }
    }
    for i in 0..8 {
        for j in 0..i {
            ata[i][j] = ata[j][i];
        }
    }
    let hn = solve_8x8(ata)?;
    let h = [hn[0], hn[1], hn[2], hn[3], hn[4], hn[5], hn[6], hn[7], 1.0];

    // Denormalize: `H = T_dst^{-1} * H_norm * T_src`
    // T_src = [[s_s, 0, -s_s*smx], [0, s_s, -s_s*smy], [0, 0, 1]]
    let hs = [
        h[0] * s_scale,
        h[1] * s_scale,
        h[2] - s_scale * (h[0] * smx + h[1] * smy),
        h[3] * s_scale,
        h[4] * s_scale,
        h[5] - s_scale * (h[3] * smx + h[4] * smy),
        h[6] * s_scale,
        h[7] * s_scale,
        h[8] - s_scale * (h[6] * smx + h[7] * smy),
    ];
    let inv_ds = 1.0 / d_scale;
    let out = [
        inv_ds * hs[0] + dmx * hs[6],
        inv_ds * hs[1] + dmx * hs[7],
        inv_ds * hs[2] + dmx * hs[8],
        inv_ds * hs[3] + dmy * hs[6],
        inv_ds * hs[4] + dmy * hs[7],
        inv_ds * hs[5] + dmy * hs[8],
        hs[6],
        hs[7],
        hs[8],
    ];
    if out[8].abs() < 1e-12 {
        return None;
    }
    let inv_w = 1.0 / out[8];
    Some(out.map(|v| v * inv_w))
}

#[inline]
pub(crate) fn invert_3x3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let i00 = m[4] * m[8] - m[5] * m[7];
    let i01 = m[2] * m[7] - m[1] * m[8];
    let i02 = m[1] * m[5] - m[2] * m[4];
    let i10 = m[5] * m[6] - m[3] * m[8];
    let i11 = m[0] * m[8] - m[2] * m[6];
    let i12 = m[2] * m[3] - m[0] * m[5];
    let i20 = m[3] * m[7] - m[4] * m[6];
    let i21 = m[1] * m[6] - m[0] * m[7];
    let i22 = m[0] * m[4] - m[1] * m[3];
    let det = m[0] * i00 + m[1] * i10 + m[2] * i20;
    if det.abs() < 1e-14 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        i00 * inv,
        i01 * inv,
        i02 * inv,
        i10 * inv,
        i11 * inv,
        i12 * inv,
        i20 * inv,
        i21 * inv,
        i22 * inv,
    ])
}

#[inline]
pub(crate) fn map_homography(m: &[f64; 9], x: f64, y: f64) -> Option<(f64, f64)> {
    let w = m[6] * x + m[7] * y + m[8];
    if w.abs() < 1e-11 {
        return None;
    }
    let inv_w = 1.0 / w;
    Some(((m[0] * x + m[1] * y + m[2]) * inv_w, (m[3] * x + m[4] * y + m[5]) * inv_w))
}

#[inline]
fn sample_gray_bilinear(
    gray: &[u8],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    polarity: u8,
) -> Option<f64> {
    if !(x >= 0.0 && x < (width - 1) as f64 && y >= 0.0 && y < (height - 1) as f64) {
        return None;
    }
    let ix = x as usize;
    let iy = y as usize;
    let fx = x - ix as f64;
    let fy = y - iy as f64;
    let r0 = iy * width + ix;
    let r1 = r0 + width;
    let top = f64::from(gray[r0]) * (1.0 - fx) + f64::from(gray[r0 + 1]) * fx;
    let bot = f64::from(gray[r1]) * (1.0 - fx) + f64::from(gray[r1 + 1]) * fx;
    let v = top * (1.0 - fy) + bot * fy;
    Some(if polarity == 1 { 255.0 - v } else { v })
}

/// Orders a finder's 4 corners into cyclic CCW order around its centroid `(cx, cy)`.
pub(crate) fn sort_corners_ccw(cx: f64, cy: f64, mut c: [(f64, f64); 4]) -> [(f64, f64); 4] {
    c.sort_by(|a, b| {
        let aa = (a.1 - cy).atan2(a.0 - cx);
        let ab = (b.1 - cy).atan2(b.0 - cx);
        aa.total_cmp(&ab)
    });
    c
}

/// Refines a single surviving `7x7` finder's `12` concentric subpixel corners:
/// - Outer `7x7` ring `[0, 7] x [0, 7]`
/// - Separator `5x5` inner ring `[1, 6] x [1, 6]`
/// - Core `3x3` ring `[2, 5] x [2, 5]`
/// Using 7-ray subpixel gradient-transition line fitting along all 4 sides!
fn refine_concentric_finder_12_corners(
    gray: &[u8],
    width: usize,
    height: usize,
    polarity: u8,
    ccw_outer: [(f64, f64); 4],
    rot: usize,
) -> Option<Vec<((f64, f64), (f64, f64))>> {
    // Initial 4-corner local homography mapping `[0, 7]^2 -> image`
    let q = [
        ccw_outer[rot & 3],
        ccw_outer[(rot + 1) & 3],
        ccw_outer[(rot + 2) & 3],
        ccw_outer[(rot + 3) & 3],
    ];
    let init_corrs = [
        ((0.0, 0.0), q[0]),
        ((7.0, 0.0), q[1]),
        ((7.0, 7.0), q[2]),
        ((0.0, 7.0), q[3]),
    ];
    let h_mod_to_img = compute_dlt_homography(&init_corrs)?;

    // Measure local dark/light contrast inside `[0, 7]^2`
    let (cx, cy) = map_homography(&h_mod_to_img, 3.5, 3.5)?;
    let core_lum = sample_gray_bilinear(gray, width, height, cx, cy, polarity)?;
    let (sx1, sy1) = map_homography(&h_mod_to_img, 1.5, 1.5)?;
    let sep_lum = sample_gray_bilinear(gray, width, height, sx1, sy1, polarity)?;
    if sep_lum - core_lum < 16.0 {
        return None;
    }

    // Fit 12 subpixel lines: for each ring boundary `b in {0.0, 1.0, 2.0, 5.0, 6.0, 7.0}`
    // along horizontal (`y = b`) and vertical (`x = b`), find subpixel maximum directional derivative!
    let find_edge_point = |u_fixed: f64, v_fixed: f64, du: f64, dv: f64, want_dark_to_light: bool, span_lo: f64, span_hi: f64| -> Option<(f64, f64)> {
        let mut best_grad = 0.0_f64;
        let mut best_s = 0.0_f64;
        // Scan s in [-0.65 .. +0.65] modules at 0.0625-module steps
        let steps = 20isize;
        let mut prof = [0.0_f64; 23];
        for k in -1..=steps + 1 {
            let s = -0.65 + (k as f64) * (1.30 / (steps as f64));
            let uu = u_fixed + du * s;
            let vv = v_fixed + dv * s;
            if uu < span_lo || uu > span_hi || vv < span_lo || vv > span_hi {
                return None;
            }
            let (px, py) = map_homography(&h_mod_to_img, uu, vv)?;
            prof[(k + 1) as usize] = sample_gray_bilinear(gray, width, height, px, py, polarity)?;
        }
        for k in 0..=steps {
            let idx = (k + 1) as usize;
            let diff = if want_dark_to_light {
                prof[idx + 1] - prof[idx - 1]
            } else {
                prof[idx - 1] - prof[idx + 1]
            };
            if diff > best_grad {
                best_grad = diff;
                best_s = -0.65 + (k as f64) * (1.30 / (steps as f64));
            }
        }
        if best_grad < 8.0 {
            return None;
        }
        map_homography(&h_mod_to_img, u_fixed + du * best_s, v_fixed + dv * best_s)
    };

    // Fit a 2D line `a*x + b*y + c = 0` via total least squares over `pts`
    let fit_line = |pts: &[(f64, f64)]| -> Option<(f64, f64, f64)> {
        if pts.len() < 3 {
            return None;
        }
        let nf = pts.len() as f64;
        let mx = pts.iter().map(|p| p.0).sum::<f64>() / nf;
        let my = pts.iter().map(|p| p.1).sum::<f64>() / nf;
        let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
        for &(x, y) in pts {
            let dx = x - mx;
            let dy = y - my;
            sxx += dx * dx;
            sxy += dx * dy;
            syy += dy * dy;
        }
        let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        // Normal is perpendicular to major eigenvector `theta`
        let (st, ct) = theta.sin_cos();
        let nx = -st;
        let ny = ct;
        let c = -(nx * mx + ny * my);
        Some((nx, ny, c))
    };

    let intersect = |l1: (f64, f64, f64), l2: (f64, f64, f64)| -> Option<(f64, f64)> {
        let det = l1.0 * l2.1 - l1.1 * l2.0;
        if det.abs() < 1e-9 {
            return None;
        }
        Some(((l1.1 * l2.2 - l1.2 * l2.1) / det, (l1.2 * l2.0 - l1.0 * l2.2) / det))
    };

    let mut out_corrs: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(12);

    // 3 concentric squares:
    // Ring 0: [0.0, 7.0] (inside is dark, outside [-1..0]/[7..8] is white!)
    // Ring 1: [1.0, 6.0] (outside [0..1]/[6..7] is dark, inside [1..2]/[5..6] is white!)
    // Ring 2: [2.0, 5.0] (outside [1..2]/[5..6] is white, inside [2..5] is dark!)
    for &(lo, hi, outward_dark_to_light) in &[
        (0.0_f64, 7.0_f64, true),
        (1.0_f64, 6.0_f64, false),
        (2.0_f64, 5.0_f64, true),
    ] {
        let mut top_pts = Vec::with_capacity(7);
        let mut bot_pts = Vec::with_capacity(7);
        let mut left_pts = Vec::with_capacity(7);
        let mut right_pts = Vec::with_capacity(7);
        for k in 1..=7 {
            let t = lo + (hi - lo) * ((k as f64) / 8.0);
            if let Some(p) = find_edge_point(t, lo, 0.0, -1.0, outward_dark_to_light, -1.2, 8.2) {
                top_pts.push(p);
            }
            if let Some(p) = find_edge_point(t, hi, 0.0, 1.0, outward_dark_to_light, -1.2, 8.2) {
                bot_pts.push(p);
            }
            if let Some(p) = find_edge_point(lo, t, -1.0, 0.0, outward_dark_to_light, -1.2, 8.2) {
                left_pts.push(p);
            }
            if let Some(p) = find_edge_point(hi, t, 1.0, 0.0, outward_dark_to_light, -1.2, 8.2) {
                right_pts.push(p);
            }
        }
        if let (Some(lt), Some(lr), Some(lb), Some(ll)) = (
            fit_line(&top_pts),
            fit_line(&right_pts),
            fit_line(&bot_pts),
            fit_line(&left_pts),
        ) {
            if let (Some(c00), Some(c10), Some(c11), Some(c01)) = (
                intersect(lt, ll),
                intersect(lt, lr),
                intersect(lb, lr),
                intersect(lb, ll),
            ) {
                // `c00..c01` are IMAGE points, `(lo, lo)..` are MODULE points
                out_corrs.push((c00, (lo, lo)));
                out_corrs.push((c10, (hi, lo)));
                out_corrs.push((c11, (hi, hi)));
                out_corrs.push((c01, (lo, hi)));
            }
        }
    }

    if out_corrs.len() >= 4 {
        Some(out_corrs)
    } else {
        None
    }
}

/// Evaluates timing-pattern & BCH(15,5) plausibility of a `img -> rectified` homography.
fn score_pose_homography_bch(
    gray: &[u8],
    width: usize,
    height: usize,
    polarity: u8,
    inv_rect_to_img: &[f64; 9],
    qr_size: usize,
    content_offset: f64,
    module_pitch: f64,
    surviving_mask: u8, // bit 0 = TL, bit 1 = TR, bit 2 = BL
) -> Option<(f64, u32)> {
    let sample_mod = |col: usize, row: usize| -> Option<f64> {
        let rx = content_offset + (col as f64 + 0.5) * module_pitch;
        let ry = content_offset + (row as f64 + 0.5) * module_pitch;
        let (sx, sy) = map_homography(inv_rect_to_img, rx, ry)?;
        sample_gray_bilinear(gray, width, height, sx, sy, polarity)
    };

    // Estimate local threshold from surviving finder(s)
    let mut dark_sum = 0.0;
    let mut light_sum = 0.0;
    let mut cnt = 0usize;
    for (bit, ox, oy) in [(1u8, 0usize, 0usize), (2, qr_size - 7, 0), (4, 0, qr_size - 7)] {
        if (surviving_mask & bit) != 0 {
            let d = sample_mod(ox + 3, oy + 3)?;
            let l = sample_mod(ox + 1, oy + 1)?;
            dark_sum += d;
            light_sum += l;
            cnt += 1;
        }
    }
    if cnt == 0 && surviving_mask == 0 && qr_size >= 25 {
        let ac = qr_size - 7;
        let d = sample_mod(ac, ac)?;
        let l = 0.25
            * (sample_mod(ac - 1, ac)?
                + sample_mod(ac + 1, ac)?
                + sample_mod(ac, ac - 1)?
                + sample_mod(ac, ac + 1)?);
        dark_sum += d;
        light_sum += l;
        cnt += 1;
        // Also average timing dark/light near TL `(8..11)` so linear illumination gradients
        // (`gradientStrength = 0.3`) do not bias global `mid` toward bottom-right `(ac, ac)`!
        if let (Some(td0), Some(tl0), Some(td1), Some(tl1)) = (
            sample_mod(8, 6),
            sample_mod(9, 6),
            sample_mod(6, 8),
            sample_mod(6, 9),
        ) {
            let td = 0.5 * (td0 + td1);
            let tl = 0.5 * (tl0 + tl1);
            if tl - td >= 12.0 {
                dark_sum += td;
                light_sum += tl;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        return None;
    }
    let dark_m = dark_sum / (cnt as f64);
    let light_m = light_sum / (cnt as f64);
    if light_m - dark_m < 18.0 {
        return None;
    }
    let mid = 0.5 * (dark_m + light_m);

    // Estimate local threshold near TL (`Copy 1`) and split TR/BL (`Copy 2`) from adjacent timing pairs
    let mid_tl = match (
        sample_mod(8, 6),
        sample_mod(9, 6),
        sample_mod(6, 8),
        sample_mod(6, 9),
    ) {
        (Some(d1), Some(l1), Some(d2), Some(l2)) if (l1 + l2) - (d1 + d2) >= 20.0 => {
            0.25 * (d1 + l1 + d2 + l2)
        }
        _ => mid,
    };
    let k_far_even = (qr_size - 9) & !1;
    let mid_far = match (
        sample_mod(k_far_even, 6),
        sample_mod(k_far_even - 1, 6),
        sample_mod(6, k_far_even),
        sample_mod(6, k_far_even - 1),
    ) {
        (Some(d1), Some(l1), Some(d2), Some(l2)) if (l1 + l2) - (d1 + d2) >= 20.0 => {
            0.25 * (d1 + l1 + d2 + l2)
        }
        _ => mid,
    };

    // Check timing alternation along row 6 and col 6 SEPARATELY using spatially-interpolated `mid_k`
    // so linear illumination gradients (`grad = 0.30` on `k = 0`) never bias timing verification!
    let mut th_ok = 0usize;
    let mut th_tot = 0usize;
    let mut tv_ok = 0usize;
    let mut tv_tot = 0usize;
    let span_t = (qr_size.saturating_sub(17)).max(1) as f64;
    for k in 8..=(qr_size - 9) {
        let frac = ((k - 8) as f64 / span_t).clamp(0.0, 1.0);
        let mid_k = mid_tl + frac * (mid_far - mid_tl);
        let want_dark = k % 2 == 0;
        if let Some(lh) = sample_mod(k, 6) {
            th_tot += 1;
            if (lh < mid_k) == want_dark {
                th_ok += 1;
            }
        }
        if let Some(lv) = sample_mod(6, k) {
            tv_tot += 1;
            if (lv < mid_k) == want_dark {
                tv_ok += 1;
            }
        }
    }
    if th_tot < 3 || tv_tot < 3 {
        return None;
    }
    let th_ratio = (th_ok as f64) / (th_tot as f64);
    let tv_ratio = (tv_ok as f64) / (tv_tot as f64);
    let min_t_ratio = th_ratio.min(tv_ratio);
    let timing_ratio = ((th_ok + tv_ok) as f64) / ((th_tot + tv_tot) as f64);
    if min_t_ratio < 0.58 || timing_ratio < 0.66 {
        return None;
    }

    // Check outer quiet-zone border contrast (`row/col -1` and `row/col qr_size` should be light!)
    let mut qz_ok = 0usize;
    let mut qz_tot = 0usize;
    for k in (2..qr_size - 2).step_by(3) {
        let frac = (k as f64 / (qr_size as f64)).clamp(0.0, 1.0);
        let mid_qz = mid_tl + frac * (mid_far - mid_tl);
        for (rx, ry) in [
            (content_offset + (k as f64 + 0.5) * module_pitch, content_offset - 1.2 * module_pitch),
            (
                content_offset + (k as f64 + 0.5) * module_pitch,
                content_offset + (qr_size as f64 + 1.2) * module_pitch,
            ),
            (content_offset - 1.2 * module_pitch, content_offset + (k as f64 + 0.5) * module_pitch),
            (
                content_offset + (qr_size as f64 + 1.2) * module_pitch,
                content_offset + (k as f64 + 0.5) * module_pitch,
            ),
        ] {
            if let Some((sx, sy)) = map_homography(inv_rect_to_img, rx, ry) {
                if let Some(v) = sample_gray_bilinear(gray, width, height, sx, sy, polarity) {
                    qz_tot += 1;
                    if v > mid_qz {
                        qz_ok += 1;
                    }
                }
            }
        }
    }
    let qz_ratio = if qz_tot > 0 {
        (qz_ok as f64) / (qz_tot as f64)
    } else {
        0.5
    };
    if qz_tot >= 8 && qz_ratio < 0.55 {
        return None;
    }

    // Evaluate both Format BCH(15,5) copies (`loc1` around TL, `loc2` split BL + TR)
    let loc1: [(usize, usize); 15] = [
        (0, 8),
        (1, 8),
        (2, 8),
        (3, 8),
        (4, 8),
        (5, 8),
        (7, 8),
        (8, 8),
        (8, 7),
        (8, 5),
        (8, 4),
        (8, 3),
        (8, 2),
        (8, 1),
        (8, 0),
    ];
    let loc2: [(usize, usize); 15] = [
        (8, qr_size - 1),
        (8, qr_size - 2),
        (8, qr_size - 3),
        (8, qr_size - 4),
        (8, qr_size - 5),
        (8, qr_size - 6),
        (8, qr_size - 7),
        (qr_size - 8, 8),
        (qr_size - 7, 8),
        (qr_size - 6, 8),
        (qr_size - 5, 8),
        (qr_size - 4, 8),
        (qr_size - 3, 8),
        (qr_size - 2, 8),
        (qr_size - 1, 8),
    ];

    let eval_copy = |coords: &[(usize, usize); 15], local_mid: f64| -> Option<(u8, u32)> {
        let mut raw = 0u16;
        let mut known = 0u16;
        for (i, &(c, r)) in coords.iter().enumerate() {
            let shift = 14 - i;
            if let Some(lum) = sample_mod(c, r) {
                // Treat deeply ambiguous mid-gray bits (`|lum - local_mid| < 6`) as erasures
                if (lum - local_mid).abs() >= 6.0 {
                    known |= 1 << shift;
                    let b = u16::from(lum < local_mid);
                    let unm = b ^ ((FORMAT_XOR_MASK >> shift) & 1);
                    raw |= unm << shift;
                }
            }
        }
        decode_bch15_5_with_erasures(raw, known)
    };

    let c1 = eval_copy(&loc1, mid_tl);
    let c2 = eval_copy(&loc2, mid_far);
    if surviving_mask == 0 {
        let (Some((fmt1, _)), Some((fmt2, _))) = (c1, c2) else {
            return None;
        };
        if fmt1 != fmt2 {
            return None;
        }
    }
    let bch_cost = match (c1, c2) {
        (Some((_, a)), Some((_, b))) => a.min(b),
        (Some((_, a)), None) => a,
        (None, Some((_, b))) => b,
        (None, None) => return None,
    };

    let dark_bonus = if sample_mod(8, qr_size - 8).is_some_and(|v| v < mid) {
        0.35
    } else {
        -0.35
    };

    let score = min_t_ratio * 2.4 + timing_ratio * 3.0 + qz_ratio * 1.4 + dark_bonus
        - (bch_cost as f64) * 0.55;
    Some((score, bch_cost))
}

/// Refines a `k = 1` or `k = 2` homography by locking the `5x5` interior alignment pattern(s)
/// AND subpixel timing-edge transitions along `row 6` and `col 6`!
fn refine_extrapolated_homography(
    base_corrs_mod: &[((f64, f64), (f64, f64))], // (img_pt, (mod_u, mod_v))
    init_img_to_rect: &[f64; 9],
    gray: &[u8],
    width: usize,
    height: usize,
    polarity: u8,
    qr_size: usize,
    content_offset: f64,
    module_pitch: f64,
) -> [f64; 9] {
    let Some(mut cur_inv) = invert_3x3(init_img_to_rect) else {
        return *init_img_to_rect;
    };
    let mut cur_t = *init_img_to_rect;

    let mut corrs_rect: Vec<((f64, f64), (f64, f64))> = base_corrs_mod
        .iter()
        .map(|&(img_pt, (mu, mv))| {
            (
                img_pt,
                (
                    content_offset + mu * module_pitch,
                    content_offset + mv * module_pitch,
                ),
            )
        })
        .collect();

    // 1. Causal 4-module homotopy timing continuation!
    // Walk OUTWARD from the anchored surviving finder(s), re-solving DLT every 4 modules so
    // perspective tilt (`2.6-onlyTL-tilt`) or far-corner extrapolation (`2.2-onlyTR`, `2.4-onlyBL`)
    // never drifts outside the local transition search window!
    let sample_at_mod = |inv: &[f64; 9], mu: f64, mv: f64| -> Option<f64> {
        let rx = content_offset + mu * module_pitch;
        let ry = content_offset + mv * module_pitch;
        let (sx, sy) = map_homography(inv, rx, ry)?;
        sample_gray_bilinear(gray, width, height, sx, sy, polarity)
    };

    // Determine which corner `(ox_min, oy_min)` the base correspondences are anchored near
    let mean_mu = base_corrs_mod.iter().map(|c| c.1.0).sum::<f64>() / (base_corrs_mod.len() as f64);
    let mean_mv = base_corrs_mod.iter().map(|c| c.1.1).sum::<f64>() / (base_corrs_mod.len() as f64);
    let anchored_right = mean_mu > (qr_size as f64) * 0.5;
    let anchored_bottom = mean_mv > (qr_size as f64) * 0.5;

    let h_indices: Vec<usize> = if anchored_right {
        (9..=(qr_size - 8)).rev().collect()
    } else {
        (9..=(qr_size - 8)).collect()
    };
    let v_indices: Vec<usize> = if anchored_bottom {
        (9..=(qr_size - 8)).rev().collect()
    } else {
        (9..=(qr_size - 8)).collect()
    };

    let lock_horiz_step = |k: usize,
                           cur_inv: &[f64; 9],
                           corrs_rect: &mut Vec<((f64, f64), (f64, f64))>| {
        let dark_to_light = k % 2 == 1;
        let kf = k as f64;
        let mut best_g = 0.0_f64;
        let mut best_u = kf;
        for step in -8isize..=8isize {
            let u = kf + (step as f64) * 0.07;
            if let (Some(l_m), Some(l_p)) = (
                sample_at_mod(cur_inv, u - 0.25, 6.5),
                sample_at_mod(cur_inv, u + 0.25, 6.5),
            ) {
                let g = if dark_to_light { l_p - l_m } else { l_m - l_p };
                if g > best_g {
                    best_g = g;
                    best_u = u;
                }
            }
        }
        if best_g >= 20.0 {
            if let Some(img_pt) = map_homography(
                cur_inv,
                content_offset + best_u * module_pitch,
                content_offset + 6.5 * module_pitch,
            ) {
                corrs_rect.push((
                    img_pt,
                    (
                        content_offset + kf * module_pitch,
                        content_offset + 6.5 * module_pitch,
                    ),
                ));
            }
        }
        // Transverse timing-strip edge lock at dark modules (`k % 2 == 0`): constrains `v` under 3D tilt!
        if k % 2 == 0 {
            let uc = kf + 0.5;
            if let Some(l_in) = sample_at_mod(cur_inv, uc, 6.5) {
                for (edge_v, out_v, sign) in [(6.0_f64, 5.35_f64, -1.0_f64), (7.0, 7.65, 1.0)] {
                    if let Some(l_out) = sample_at_mod(cur_inv, uc, out_v) {
                        if l_out - l_in >= 38.0 {
                            let mut bg = 0.0_f64;
                            let mut bv = edge_v;
                            for st in -7isize..=7isize {
                                let vv = edge_v + (st as f64) * 0.07;
                                if let (Some(a), Some(b)) = (
                                    sample_at_mod(cur_inv, uc, vv - 0.22 * sign),
                                    sample_at_mod(cur_inv, uc, vv + 0.22 * sign),
                                ) {
                                    let g = b - a;
                                    if g > bg {
                                        bg = g;
                                        bv = vv;
                                    }
                                }
                            }
                            if bg >= 22.0 {
                                if let Some(img_pt) = map_homography(
                                    cur_inv,
                                    content_offset + uc * module_pitch,
                                    content_offset + bv * module_pitch,
                                ) {
                                    corrs_rect.push((
                                        img_pt,
                                        (
                                            content_offset + uc * module_pitch,
                                            content_offset + edge_v * module_pitch,
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    let lock_vert_step = |k: usize,
                          cur_inv: &[f64; 9],
                          corrs_rect: &mut Vec<((f64, f64), (f64, f64))>| {
        let dark_to_light = k % 2 == 1;
        let kf = k as f64;
        let mut best_gv = 0.0_f64;
        let mut best_v = kf;
        for step in -8isize..=8isize {
            let v = kf + (step as f64) * 0.07;
            if let (Some(l_m), Some(l_p)) = (
                sample_at_mod(cur_inv, 6.5, v - 0.25),
                sample_at_mod(cur_inv, 6.5, v + 0.25),
            ) {
                let g = if dark_to_light { l_p - l_m } else { l_m - l_p };
                if g > best_gv {
                    best_gv = g;
                    best_v = v;
                }
            }
        }
        if best_gv >= 20.0 {
            if let Some(img_pt) = map_homography(
                cur_inv,
                content_offset + 6.5 * module_pitch,
                content_offset + best_v * module_pitch,
            ) {
                corrs_rect.push((
                    img_pt,
                    (
                        content_offset + 6.5 * module_pitch,
                        content_offset + kf * module_pitch,
                    ),
                ));
            }
        }
        // Transverse timing-strip edge lock at dark modules (`k % 2 == 0`): constrains `u` under 3D tilt!
        if k % 2 == 0 {
            let vc = kf + 0.5;
            if let Some(l_in) = sample_at_mod(cur_inv, 6.5, vc) {
                for (edge_u, out_u, sign) in [(6.0_f64, 5.35_f64, -1.0_f64), (7.0, 7.65, 1.0)] {
                    if let Some(l_out) = sample_at_mod(cur_inv, out_u, vc) {
                        if l_out - l_in >= 38.0 {
                            let mut bg = 0.0_f64;
                            let mut bu = edge_u;
                            for st in -7isize..=7isize {
                                let uu = edge_u + (st as f64) * 0.07;
                                if let (Some(a), Some(b)) = (
                                    sample_at_mod(cur_inv, uu - 0.22 * sign, vc),
                                    sample_at_mod(cur_inv, uu + 0.22 * sign, vc),
                                ) {
                                    let g = b - a;
                                    if g > bg {
                                        bg = g;
                                        bu = uu;
                                    }
                                }
                            }
                            if bg >= 22.0 {
                                if let Some(img_pt) = map_homography(
                                    cur_inv,
                                    content_offset + bu * module_pitch,
                                    content_offset + vc * module_pitch,
                                ) {
                                    corrs_rect.push((
                                        img_pt,
                                        (
                                            content_offset + edge_u * module_pitch,
                                            content_offset + vc * module_pitch,
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if anchored_right && !anchored_bottom {
        for (idx, &k) in h_indices.iter().enumerate() {
            lock_horiz_step(k, &cur_inv, &mut corrs_rect);
            if idx % 2 == 1 {
                if let Some(nt) = compute_dlt_homography(&corrs_rect) {
                    if let Some(ni) = invert_3x3(&nt) {
                        cur_t = nt;
                        cur_inv = ni;
                    }
                }
            }
        }
        if let Some(nt) = compute_dlt_homography(&corrs_rect) {
            if let Some(ni) = invert_3x3(&nt) {
                cur_t = nt;
                cur_inv = ni;
            }
        }
        for (idx, &k) in v_indices.iter().enumerate() {
            lock_vert_step(k, &cur_inv, &mut corrs_rect);
            if idx % 2 == 1 {
                if let Some(nt) = compute_dlt_homography(&corrs_rect) {
                    if let Some(ni) = invert_3x3(&nt) {
                        cur_t = nt;
                        cur_inv = ni;
                    }
                }
            }
        }
    } else if anchored_bottom && !anchored_right {
        for (idx, &k) in v_indices.iter().enumerate() {
            lock_vert_step(k, &cur_inv, &mut corrs_rect);
            if idx % 2 == 1 {
                if let Some(nt) = compute_dlt_homography(&corrs_rect) {
                    if let Some(ni) = invert_3x3(&nt) {
                        cur_t = nt;
                        cur_inv = ni;
                    }
                }
            }
        }
        if let Some(nt) = compute_dlt_homography(&corrs_rect) {
            if let Some(ni) = invert_3x3(&nt) {
                cur_t = nt;
                cur_inv = ni;
            }
        }
        for (idx, &k) in h_indices.iter().enumerate() {
            lock_horiz_step(k, &cur_inv, &mut corrs_rect);
            if idx % 2 == 1 {
                if let Some(nt) = compute_dlt_homography(&corrs_rect) {
                    if let Some(ni) = invert_3x3(&nt) {
                        cur_t = nt;
                        cur_inv = ni;
                    }
                }
            }
        }
    } else {
        let len = h_indices.len().min(v_indices.len());
        for idx in 0..len {
            lock_horiz_step(h_indices[idx], &cur_inv, &mut corrs_rect);
            lock_vert_step(v_indices[idx], &cur_inv, &mut corrs_rect);
            if idx % 2 == 1 {
                if let Some(nt) = compute_dlt_homography(&corrs_rect) {
                    if let Some(ni) = invert_3x3(&nt) {
                        cur_t = nt;
                        cur_inv = ni;
                    }
                }
            }
        }
    }

    if let Some(next_t) = compute_dlt_homography(&corrs_rect) {
        if let Some(next_inv) = invert_3x3(&next_t) {
            cur_t = next_t;
            cur_inv = next_inv;
        }
    }

    // 2. For `V2+` (`qr_size >= 25`) when anchored at TL/TR/BL (`!(anchored_right && anchored_bottom)`),
    //    lock the bottom-right `5x5` alignment pattern at `(qr_size - 6.5, qr_size - 6.5)`
    //    over a wide `+-5.0` module capture window so 3D tilted single-finder poses (`2.6-onlyTL-tilt`) snap exact P4!
    if qr_size >= 25 && !(anchored_right && anchored_bottom) {
        let ac = (qr_size - 7) as f64 + 0.5;
        let mut best_sc = 16.0_f64;
        let mut best_pos = None;
        for oy_i in -20isize..=20isize {
            let oy = (oy_i as f64) * 0.25;
            for ox_i in -20isize..=20isize {
                let ox = (ox_i as f64) * 0.25;
                let mx = ac + ox;
                let my = ac + oy;
                let (
                    Some(c0),
                    Some(r1a),
                    Some(r1b),
                    Some(r1c),
                    Some(r1d),
                    Some(r2a),
                    Some(r2b),
                    Some(r2c),
                    Some(r2d),
                ) = (
                    sample_at_mod(&cur_inv, mx, my),
                    sample_at_mod(&cur_inv, mx - 1.0, my),
                    sample_at_mod(&cur_inv, mx + 1.0, my),
                    sample_at_mod(&cur_inv, mx, my - 1.0),
                    sample_at_mod(&cur_inv, mx, my + 1.0),
                    sample_at_mod(&cur_inv, mx - 2.0, my),
                    sample_at_mod(&cur_inv, mx + 2.0, my),
                    sample_at_mod(&cur_inv, mx, my - 2.0),
                    sample_at_mod(&cur_inv, mx, my + 2.0),
                )
                else {
                    continue;
                };
                let ring1 = 0.25 * (r1a + r1b + r1c + r1d);
                let ring2 = 0.25 * (r2a + r2b + r2c + r2d);
                let sc = ring1 - 0.55 * c0 - 0.45 * ring2 - 0.85 * ox.hypot(oy);
                if sc > best_sc {
                    best_sc = sc;
                    best_pos = Some((mx, my));
                }
            }
        }

        if let Some((bmx, bmy)) = best_pos {
            if let Some(al_img) = map_homography(
                &cur_inv,
                content_offset + bmx * module_pitch,
                content_offset + bmy * module_pitch,
            ) {
                let dst = (
                    content_offset + ac * module_pitch,
                    content_offset + ac * module_pitch,
                );
                for _ in 0..6 {
                    corrs_rect.push((al_img, dst));
                }
                if let Some(next_t) = compute_dlt_homography(&corrs_rect) {
                    cur_t = next_t;
                }
            }
        }
    }

    cur_t
}

/// Detects isolated Annex E `5x5` alignment patterns (`1x1` dark core inside a sealed `3x3`
/// 4-connected white ring inside an 8-connected dark ring) for `k = 0` Zero-Finder recovery.
/// Even when the outer `5x5` dark ring merges with adjacent dark data modules, the `3x3` white
/// separator ring (`sep_id`) and `1x1` dark core (`core_id`) remain 100% topologically sealed,
/// allowing rotation-invariant extraction of the `[-1.5, +1.5]^2` subpixel corner quad!
fn detect_isolated_alignment_rings(
    binary: &[u8],
    width: usize,
    height: usize,
) -> Vec<(f64, f64, f64, [(f64, f64); 4])> {
    use super::finder_ccl::{convex_hull, find_root, reduce_hull_to_quad, union_roots, Pt};

    let pixels = width.saturating_mul(height);
    if width < 16 || height < 16 || binary.len() < pixels {
        return Vec::new();
    }

    // 1. 8-connected dark (`0`) component labeling
    let mut dark_lbl = vec![0u32; pixels];
    let mut dark_par: Vec<u32> = vec![0];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            if binary[idx] != 0 {
                continue;
            }
            let mut best = 0u32;
            let mut merge = |nb: u32, par: &mut Vec<u32>| {
                if nb == 0 {
                    return;
                }
                let r = find_root(par, nb);
                if best == 0 {
                    best = r;
                } else if best != r {
                    best = union_roots(par, best, r);
                }
            };
            if y > 0 {
                let pr = row - width;
                if x > 0 {
                    merge(dark_lbl[pr + x - 1], &mut dark_par);
                }
                merge(dark_lbl[pr + x], &mut dark_par);
                if x + 1 < width {
                    merge(dark_lbl[pr + x + 1], &mut dark_par);
                }
            }
            if x > 0 {
                merge(dark_lbl[idx - 1], &mut dark_par);
            }
            if best == 0 {
                let next = dark_par.len() as u32;
                dark_par.push(next);
                dark_lbl[idx] = next;
            } else {
                dark_lbl[idx] = best;
            }
        }
    }
    let mut dark_remap = vec![0u32; dark_par.len()];
    let mut dark_cnt = 0usize;
    for i in 1..dark_par.len() {
        let r = find_root(&mut dark_par, i as u32) as usize;
        if dark_remap[r] == 0 {
            dark_cnt += 1;
            dark_remap[r] = dark_cnt as u32;
        }
        dark_remap[i] = dark_remap[r];
    }
    if dark_cnt < 2 {
        return Vec::new();
    }

    #[derive(Clone, Copy)]
    struct BlobStat {
        area: u32,
        sum_x: f64,
        sum_y: f64,
        min_x: u32,
        min_y: u32,
        max_x: u32,
        max_y: u32,
        touches_border: bool,
    }
    let empty_blob = BlobStat {
        area: 0,
        sum_x: 0.0,
        sum_y: 0.0,
        min_x: u32::MAX,
        min_y: u32::MAX,
        max_x: 0,
        max_y: 0,
        touches_border: false,
    };
    let mut dark_stats = vec![empty_blob; dark_cnt + 1];

    // 2. 4-connected white (`!= 0`) component labeling
    let mut white_lbl = vec![0u32; pixels];
    let mut white_par: Vec<u32> = vec![0];
    for y in 0..height {
        let row = y * width;
        let yf = y as f64;
        let yu = y as u32;
        for x in 0..width {
            let idx = row + x;
            let xu = x as u32;
            if binary[idx] == 0 {
                let id = dark_remap[dark_lbl[idx] as usize];
                dark_lbl[idx] = id;
                let s = &mut dark_stats[id as usize];
                s.area += 1;
                s.sum_x += x as f64;
                s.sum_y += yf;
                s.min_x = s.min_x.min(xu);
                s.max_x = s.max_x.max(xu);
                s.min_y = s.min_y.min(yu);
                s.max_y = s.max_y.max(yu);
                if x == 0 || y == 0 || x + 1 == width || y + 1 == height {
                    s.touches_border = true;
                }
                continue;
            }
            let mut best = 0u32;
            if y > 0 {
                let up = white_lbl[idx - width];
                if up != 0 {
                    best = find_root(&mut white_par, up);
                }
            }
            if x > 0 {
                let lf = white_lbl[idx - 1];
                if lf != 0 {
                    let r = find_root(&mut white_par, lf);
                    best = if best == 0 {
                        r
                    } else if best != r {
                        union_roots(&mut white_par, best, r)
                    } else {
                        best
                    };
                }
            }
            if best == 0 {
                let next = white_par.len() as u32;
                white_par.push(next);
                white_lbl[idx] = next;
            } else {
                white_lbl[idx] = best;
            }
        }
    }
    let mut white_remap = vec![0u32; white_par.len()];
    let mut white_cnt = 0usize;
    for i in 1..white_par.len() {
        let r = find_root(&mut white_par, i as u32) as usize;
        if white_remap[r] == 0 {
            white_cnt += 1;
            white_remap[r] = white_cnt as u32;
        }
        white_remap[i] = white_remap[r];
    }
    if white_cnt == 0 {
        return Vec::new();
    }
    let mut white_stats = vec![empty_blob; white_cnt + 1];
    for y in 0..height {
        let row = y * width;
        let yf = y as f64;
        let yu = y as u32;
        for x in 0..width {
            let idx = row + x;
            let raw = white_lbl[idx];
            if raw == 0 {
                continue;
            }
            let id = white_remap[raw as usize];
            white_lbl[idx] = id;
            let s = &mut white_stats[id as usize];
            let xu = x as u32;
            s.area += 1;
            s.sum_x += x as f64;
            s.sum_y += yf;
            s.min_x = s.min_x.min(xu);
            s.max_x = s.max_x.max(xu);
            s.min_y = s.min_y.min(yu);
            s.max_y = s.max_y.max(yu);
            if x == 0 || y == 0 || x + 1 == width || y + 1 == height {
                s.touches_border = true;
            }
        }
    }

    // 3. Match compact `1x1` dark `core_id` enclosed inside sealed `3x3` white `sep_id` enclosed inside dark `ring_id`
    let max_mod = (width.min(height) as f64 * 0.14).max(4.0);
    let mut best_for_sep: Vec<(usize, f64)> = vec![(0, f64::INFINITY); white_cnt + 1];
    for core_id in 1..=dark_cnt {
        let core = dark_stats[core_id];
        if core.touches_border || core.area < 3 {
            continue;
        }
        let cbw = (core.max_x - core.min_x + 1) as f64;
        let cbh = (core.max_y - core.min_y + 1) as f64;
        if cbw.max(cbh) > max_mod * 2.2 || cbw.max(cbh) / cbw.min(cbh).max(1.0) > 2.6 {
            continue;
        }
        if f64::from(core.area) < 0.36 * cbw * cbh {
            continue;
        }
        let acx = core.sum_x / f64::from(core.area);
        let acy = core.sum_y / f64::from(core.area);
        let sx = acx.round().clamp(1.0, (width - 2) as f64) as isize;
        let sy = acy.round().clamp(1.0, (height - 2) as f64) as isize;
        if dark_lbl[sy as usize * width + sx as usize] != core_id as u32 {
            continue;
        }

        // Cast 4 orthogonal rays: `core_id` -> single white `sep_id` -> single dark `ring_id != core_id`
        let max_ray = ((cbw.max(cbh) * 3.6).ceil() as isize).max(6);
        let mut sep_hits = [0u32; 4];
        let mut ring_hits = [0u32; 4];
        for (di, &(dx, dy)) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)].iter().enumerate() {
            let mut state = 0u8; // 0 = in core, 1 = in white sep
            for step in 1..=max_ray {
                let nx = sx + dx * step;
                let ny = sy + dy * step;
                if nx <= 0 || ny <= 0 || nx >= (width - 1) as isize || ny >= (height - 1) as isize {
                    break;
                }
                let idx = ny as usize * width + nx as usize;
                let dl = dark_lbl[idx];
                let wl = white_lbl[idx];
                if state == 0 {
                    if dl != core_id as u32 {
                        if wl != 0 {
                            sep_hits[di] = wl;
                            state = 1;
                        } else {
                            break;
                        }
                    }
                } else if wl != sep_hits[di] {
                    if dl != 0 && dl != core_id as u32 {
                        ring_hits[di] = dl;
                    }
                    break;
                }
            }
        }
        let sep_id = sep_hits[0];
        if sep_id == 0 || sep_hits.iter().any(|&h| h != sep_id) {
            continue;
        }
        let sep = white_stats[sep_id as usize];
        if sep.touches_border
            || sep.min_x >= core.min_x
            || sep.max_x <= core.max_x
            || sep.min_y >= core.min_y
            || sep.max_y <= core.max_y
        {
            continue;
        }
        // Require >= 3 of 4 orthogonal rays to hit the same enclosing dark `ring_id`
        let mut ring_ok = false;
        for &rh in &ring_hits {
            if rh != 0 && ring_hits.iter().filter(|&&x| x == rh).count() >= 3 {
                ring_ok = true;
                break;
            }
        }
        if !ring_ok {
            continue;
        }

        let total_3x3 = f64::from(sep.area + core.area);
        let ratio = total_3x3 / f64::from(core.area);
        if !(4.0..=19.5).contains(&ratio) {
            continue;
        }
        let mod_est = (total_3x3 / 9.0).sqrt();
        if !(1.8..=max_mod).contains(&mod_est) {
            continue;
        }
        let sbw = (sep.max_x - sep.min_x + 1) as f64;
        let sbh = (sep.max_y - sep.min_y + 1) as f64;
        if sbw.max(sbh) / sbw.min(sbh).max(1.0) > 2.4 {
            continue;
        }
        let scx = (sep.sum_x + core.sum_x) / total_3x3;
        let scy = (sep.sum_y + core.sum_y) / total_3x3;
        let conc = (acx - scx).hypot(acy - scy);
        if conc > 0.60 * mod_est {
            continue;
        }
        // Check 8-point `5x5` outer dark ring perimeter (`r = 2.0 * mod_est`) to separate true
        // Annex E `5x5` alignment patterns (`16/16` dark outer ring) from random `1x1`-in-`3x3` data pockets!
        let mut outer_dark = 0usize;
        let r2 = 2.0 * mod_est;
        for &(ox, oy) in &[
            (r2, 0.0),
            (-r2, 0.0),
            (0.0, r2),
            (0.0, -r2),
            (r2 * 0.85, r2 * 0.85),
            (-r2 * 0.85, r2 * 0.85),
            (r2 * 0.85, -r2 * 0.85),
            (-r2 * 0.85, -r2 * 0.85),
        ] {
            let px = (scx + ox).round() as isize;
            let py = (scy + oy).round() as isize;
            if px >= 0
                && py >= 0
                && px < width as isize
                && py < height as isize
                && binary[py as usize * width + px as usize] == 0
            {
                outer_dark += 1;
            }
        }
        if outer_dark < 5 {
            continue;
        }
        let ring_pen = (8 - outer_dark) as f64 * 0.45;
        let cost = (ratio / 9.0).ln().abs() + conc / mod_est + ring_pen;
        if cost < best_for_sep[sep_id as usize].1 {
            best_for_sep[sep_id as usize] = (core_id, cost);
        }
    }

    let mut results: Vec<(f64, (f64, f64, f64, [(f64, f64); 4]))> = Vec::new();
    let mut boundary: Vec<Pt> = Vec::new();
    for (sep_idx, &(core_id, base_cost)) in best_for_sep.iter().enumerate() {
        if core_id == 0 {
            continue;
        }
        let sep = white_stats[sep_idx];
        let core = dark_stats[core_id];
        let sep_u32 = sep_idx as u32;
        boundary.clear();
        let min_x = sep.min_x as usize;
        let max_x = sep.max_x as usize;
        let min_y = sep.min_y as usize;
        let max_y = sep.max_y as usize;
        for y in min_y..=max_y {
            let row = y * width;
            for x in min_x..=max_x {
                let idx = row + x;
                if white_lbl[idx] != sep_u32 {
                    continue;
                }
                if white_lbl[idx - 1] != sep_u32
                    || white_lbl[idx + 1] != sep_u32
                    || white_lbl[idx - width] != sep_u32
                    || white_lbl[idx + width] != sep_u32
                {
                    boundary.push(Pt {
                        x: x as f64,
                        y: y as f64,
                    });
                }
            }
        }
        let hull = convex_hull(&mut boundary);
        let Some(mut quad) = reduce_hull_to_quad(hull) else {
            continue;
        };
        let mut area2 = 0.0;
        let mut edge_sum = 0.0;
        let mut min_edge = f64::INFINITY;
        let mut max_edge = 0.0_f64;
        for i in 0..4 {
            let p = quad[i];
            let q = quad[(i + 1) % 4];
            area2 += p.x * q.y - q.x * p.y;
            let len = (q.x - p.x).hypot(q.y - p.y);
            min_edge = min_edge.min(len);
            max_edge = max_edge.max(len);
            edge_sum += len;
        }
        let quad_area = 0.5 * area2.abs();
        if quad_area < 6.0 || max_edge < 1e-6 || min_edge < 0.35 * max_edge {
            continue;
        }
        let total_3x3 = f64::from(sep.area + core.area);
        let expanded_area = quad_area + 0.5 * edge_sum + 1.0;
        let fill = total_3x3 / expanded_area;
        if !(0.48..=1.24).contains(&fill) {
            continue;
        }
        let cx = 0.5 * (core.sum_x / f64::from(core.area) + (sep.sum_x + core.sum_x) / total_3x3);
        let cy = 0.5 * (core.sum_y / f64::from(core.area) + (sep.sum_y + core.sum_y) / total_3x3);
        for corner in &mut quad {
            let dx = corner.x - cx;
            let dy = corner.y - cy;
            let d = dx.hypot(dy);
            if d > 1e-6 {
                corner.x += (dx / d) * 0.5;
                corner.y += (dy / d) * 0.5;
            }
        }
        let mod_est = (total_3x3 / 9.0).sqrt();
        let out_quad = [
            (quad[0].x, quad[0].y),
            (quad[1].x, quad[1].y),
            (quad[2].x, quad[2].y),
            (quad[3].x, quad[3].y),
        ];
        results.push((base_cost + (fill - 1.0).abs(), (cx, cy, mod_est, out_quad)));
    }

    results.sort_by(|a, b| a.0.total_cmp(&b.0));
    results.into_iter().map(|(_, v)| v).collect()
}

impl PoseGraphState {
    fn push_raw_record(&mut self, rec: &[f64], scale: f64, offset: f64, polarity: u8) {
        let cx = rec[0] * scale + offset;
        let cy = rec[1] * scale + offset;
        let size = rec[2] * scale;
        if size < 6.0 {
            return;
        }
        let score = rec[3];
        let corners = [
            (rec[4] * scale + offset, rec[5] * scale + offset),
            (rec[6] * scale + offset, rec[7] * scale + offset),
            (rec[8] * scale + offset, rec[9] * scale + offset),
            (rec[10] * scale + offset, rec[11] * scale + offset),
        ];
        let quad_span = (corners[0].0 - corners[2].0).hypot(corners[0].1 - corners[2].1);
        let has_quad = quad_span >= size * 0.45;

        if let Some(existing) = self.nodes.iter_mut().find(|n| {
            n.polarity == polarity
                && (n.cx - cx).hypot(n.cy - cy) < n.size.max(size) * 0.32
                && (n.size - size).abs() < n.size.max(size) * 0.48
        }) {
            if (has_quad && !existing.has_quad) || (has_quad == existing.has_quad && score > existing.score) {
                existing.cx = cx;
                existing.cy = cy;
                existing.size = size;
                existing.score = (existing.score.max(score) + 0.04).min(1.0);
                if has_quad {
                    existing.corners = corners;
                    existing.has_quad = true;
                }
            } else {
                existing.score = (existing.score + 0.03).min(1.0);
            }
        } else if self.nodes.len() < 640 {
            self.nodes.push(FinderNode {
                cx,
                cy,
                size,
                score,
                corners,
                has_quad,
                polarity,
            });
        }
    }

    fn harvest_binary_plane(
        &mut self,
        bin: &[u8],
        w: usize,
        h: usize,
        scale: f64,
        offset: f64,
        polarity: u8,
        run_topo: bool,
    ) {
        let prev_nodes = self.nodes.len();
        // 1. Concentric CCL (8-connected dark pixels only — fast on multi-megapixel planes!)
        super::finder_ccl::CCL.with_borrow_mut(|ccl| {
            let cnt = ccl.detect_on(bin, w, h);
            let slice = &ccl.output[..cnt * 12];
            for i in 0..cnt {
                self.push_raw_record(&slice[i * 12..(i + 1) * 12], scale, offset, polarity);
            }
        });

        // 2. 4-Way Bit-Packed Scanline Runs
        super::finder_runs::RUNS.with_borrow_mut(|runs| {
            let cnt = runs.scan_on(bin, w, h);
            let ptr = runs.output_ptr();
            let slice = unsafe { std::slice::from_raw_parts(ptr, cnt * 4) };
            for i in 0..cnt {
                let rx = slice[i * 4];
                let ry = slice[i * 4 + 1];
                let rw = slice[i * 4 + 2];
                let hits = slice[i * 4 + 3];
                if hits < 2.0 && rw >= 14.0 {
                    continue;
                }
                let hr = rw * 0.5;
                let rec = [
                    rx,
                    ry,
                    rw,
                    (0.55 + 0.06 * hits).min(0.92),
                    rx - hr,
                    ry - hr,
                    rx + hr,
                    ry - hr,
                    rx + hr,
                    ry + hr,
                    rx - hr,
                    ry + hr,
                ];
                let cx = rec[0] * scale + offset;
                let cy = rec[1] * scale + offset;
                let size = rec[2] * scale;
                if let Some(ex) = self.nodes.iter_mut().find(|n| {
                    n.polarity == polarity
                        && (n.cx - cx).hypot(n.cy - cy) < n.size.max(size) * 0.32
                }) {
                    ex.score = (ex.score + 0.08).min(1.0);
                } else if self.nodes.len() < 640 {
                    self.nodes.push(FinderNode {
                        cx,
                        cy,
                        size,
                        score: rec[3],
                        corners: [
                            (cx - size * 0.5, cy - size * 0.5),
                            (cx + size * 0.5, cy - size * 0.5),
                            (cx + size * 0.5, cy + size * 0.5),
                            (cx - size * 0.5, cy + size * 0.5),
                        ],
                        has_quad: false,
                        polarity,
                    });
                }
            }
        });

        // 3. Dual-Polarity `(8, 4)` Jordan Inclusion Tree — invoked ONLY when `run_topo == true`
        //    (and on `> 640x480` planes, only if CCL or RUNS saw at least 1 candidate structure on this plane!).
        if run_topo && (w * h <= 640 * 480 || self.nodes.len() > prev_nodes) {
            super::topo_finder::TOPO.with_borrow_mut(|topo| {
                let cnt = topo.detect_topo_on(bin, w, h);
                let ptr = topo.output_ptr();
                let slice = unsafe { std::slice::from_raw_parts(ptr, cnt * 12) };
                for i in 0..cnt {
                    self.push_raw_record(&slice[i * 12..(i + 1) * 12], scale, offset, polarity);
                }
            });
        }
    }

    /// Executes full Stage II unified `k in {3, 2, 1}` clique extraction & Multi-QR packing!
    #[allow(clippy::too_many_arguments)]
    pub fn extract_pose_graph(
        &mut self,
        gray_1x: &[u8],
        bin_1x: &[u8],
        thr_1x: &[f32],
        width: usize,
        height: usize,
        generation: u64,
        max_symbols: usize,
        include_deep_planes: bool,
    ) -> usize {
        let tier = if include_deep_planes { 3 } else { 4 };
        self.extract_pose_graph_tier(
            gray_1x,
            bin_1x,
            thr_1x,
            width,
            height,
            generation,
            max_symbols,
            max_symbols == 1,
            tier,
        )
    }

    /// Atomic Tiered Pose Extraction (`v6` Bounded Execution Quantum):
    /// - `tier == 0`: 4-octave Raw (`L3=1/8x, L2=1/4x, L1=1/2x, L0=1x`) -> `Pass 1 (k = 3 cliques)` only (`< 2 ms`).
    /// - `tier == 1`: Multi-octave Intrinsic Retinex (`L2..L0`) + Cepstrum Wiener-Deblur -> `Pass 1 (k = 3 cliques)` only (`< 4.5 ms`).
    /// - `tier == 2`: Polarity-inverted + Deep `Pass 2 (k = 1 single-finder)` + `Pass 3 (k = 0 zero-finder)` lattice recovery.
    /// - `tier == 3`: Full all-in-one (`tier 0 + 1 + 2`) for monolithic searches & unit tests.
    /// - `tier == 4`: Pre-conditioned single-plane (`deblur.gray`) full `k in {3, 1, 0}` extraction without redundant Retinex rebuild.
    #[allow(clippy::too_many_arguments)]
    /// Coarse-first `< 1.6 ms` `L3(1/8x) + L2(1/4x) + L1(1/2x)` pose graph extraction.
    /// Does NOT require `bin_1x` (`L0` `2.76MP` binarization/CCL/Jordan contour tree skipped completely!).
    pub fn extract_pose_graph_coarse(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
        max_cliques: usize,
        single_mode: bool,
    ) -> usize {
        self.extract_pose_graph_internal(
            gray_1x,
            &[],
            &[],
            width,
            height,
            generation,
            max_cliques,
            single_mode,
            -1,
        )
    }

    pub fn extract_pose_graph_tier(
        &mut self,
        gray_1x: &[u8],
        bin_1x: &[u8],
        thr_1x: &[f32],
        width: usize,
        height: usize,
        generation: u64,
        max_cliques: usize,
        single_mode: bool,
        tier: usize,
    ) -> usize {
        self.extract_pose_graph_internal(
            gray_1x,
            bin_1x,
            thr_1x,
            width,
            height,
            generation,
            max_cliques,
            single_mode,
            tier as i32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_pose_graph_internal(
        &mut self,
        gray_1x: &[u8],
        bin_1x: &[u8],
        thr_1x: &[f32],
        width: usize,
        height: usize,
        generation: u64,
        max_cliques: usize,
        single_mode: bool,
        tier: i32,
    ) -> usize {
        self.hypotheses.clear();
        self.clique_finders.clear();

        let pixels = width.saturating_mul(height);
        if width < 16
            || height < 16
            || gray_1x.len() < pixels
            || (tier >= 0 && bin_1x.len() < pixels)
        {
            return 0;
        }

        if generation == 0
            || self.cached_generation != generation
            || self.cached_width != width
            || self.cached_height != height
            || tier >= 3
        {
            self.cached_generation = generation;
            self.cached_width = width;
            self.cached_height = height;
            self.harvested_tier = -2;
            self.harvested_inv_raw = false;
            self.harvested_inv_ret = false;
            self.cached_ret_gray = None;
            self.cached_ret_bin = None;
            self.cached_half_bin.clear();
            self.cached_half_w = 0;
            self.cached_half_h = 0;
            self.nodes.clear();
        }

        let want_l0_raw = tier >= 0;
        let want_retinex_deblur = matches!(tier, 1 | 3);
        let want_inverted = matches!(tier, 2 | 3);
        let want_k1_k0 = tier >= 2;
        let skip_k3_cliques = false;

        // 1A. Coarse octaves (`L3=1/8x, L2=1/4x, L1=1/2x`) — harvested AT MOST ONCE per frame (`< 1.4ms`)!
        if self.harvested_tier < -1 {
            let mut raw_oct_planes: Vec<(Vec<u8>, usize, usize, f64, f64)> = Vec::new();
            super::arena_pyramid::PYRAMID.with_borrow_mut(|pyr| {
                if pyr.ensure_raw_octaves(gray_1x, width, height, generation) {
                    // Gate `L3 (1/8x)` and `L2 (1/4x)` on sufficient pixel dimensions so tiny `40x40`
                    // postage-stamp octaves never alias interior QR data modules into fake 5px finders!
                    if pyr.eighth_w >= 84
                        && pyr.eighth_h >= 84
                        && pyr.raw_bin_eighth.len() == pyr.eighth_w * pyr.eighth_h
                    {
                        raw_oct_planes.push((
                            pyr.raw_bin_eighth.clone(),
                            pyr.eighth_w,
                            pyr.eighth_h,
                            8.0,
                            3.5,
                        ));
                    }
                    if pyr.quart_w >= 72
                        && pyr.quart_h >= 72
                        && pyr.raw_bin_quart.len() == pyr.quart_w * pyr.quart_h
                    {
                        raw_oct_planes.push((
                            pyr.raw_bin_quart.clone(),
                            pyr.quart_w,
                            pyr.quart_h,
                            4.0,
                            1.5,
                        ));
                    }
                    if pyr.half_w >= 48
                        && pyr.half_h >= 48
                        && pyr.raw_bin_half.len() == pyr.half_w * pyr.half_h
                    {
                        self.cached_half_bin.resize(pyr.raw_bin_half.len(), 255);
                        self.cached_half_bin.copy_from_slice(&pyr.raw_bin_half);
                        self.cached_half_w = pyr.half_w;
                        self.cached_half_h = pyr.half_h;
                        raw_oct_planes.push((
                            pyr.raw_bin_half.clone(),
                            pyr.half_w,
                            pyr.half_h,
                            2.0,
                            0.5,
                        ));
                    }
                }
            });

            for &(ref p_bin, pw, ph, sc, off) in &raw_oct_planes {
                let run_topo = sc >= 3.5
                    || pw * ph <= 360_000
                    || self.nodes.iter().filter(|n| n.has_quad).count() < 2;
                self.harvest_binary_plane(p_bin, pw, ph, sc, off, 0, run_topo);
            }
            self.harvested_tier = -1;
        }

        // 1B. Fine `L0` (`1x`) raw plane — harvested lazily ONLY when coarse `L3..L1` wasn't enough!
        if want_l0_raw && self.harvested_tier < 0 {
            let topo_1x =
                pixels <= 640 * 480 || self.nodes.iter().filter(|n| n.has_quad).count() < 3;
            self.harvest_binary_plane(bin_1x, width, height, 1.0, 0.0, 0, topo_1x);
            self.harvested_tier = 0;
        }

        // 2. Tier-1 incremental harvest: Multi-octave Intrinsic Retinex (`L2, L1, L0`) + Dual-Tone HDR
        //    + `< 0.75ms` `256x256` `L1` coarse OTF deblur for washed-out blurred finders!
        if want_retinex_deblur && self.harvested_tier < 1 {
            let mut pyr_planes: Vec<(Vec<u8>, usize, usize, f64, f64)> = Vec::new();
            let mut half_for_deblur: Option<(Vec<u8>, usize, usize)> = None;
            super::arena_pyramid::PYRAMID.with_borrow_mut(|pyr| {
                if pyr.ensure_built(gray_1x, width, height, generation) {
                    self.cached_ret_gray = Some(pyr.ret_1x.clone());
                    self.cached_ret_bin = Some(pyr.ret_bin_1x.clone());
                    if pyr.quart_w >= 24
                        && pyr.quart_h >= 24
                        && pyr.ret_bin_quart.len() == pyr.quart_w * pyr.quart_h
                    {
                        pyr_planes.push((
                            pyr.ret_bin_quart.clone(),
                            pyr.quart_w,
                            pyr.quart_h,
                            4.0,
                            1.5,
                        ));
                    }
                    if pyr.half_w >= 16
                        && pyr.half_h >= 16
                        && pyr.ret_bin_half.len() == pyr.half_w * pyr.half_h
                    {
                        pyr_planes.push((
                            pyr.ret_bin_half.clone(),
                            pyr.half_w,
                            pyr.half_h,
                            2.0,
                            0.5,
                        ));
                        half_for_deblur =
                            Some((pyr.raw_half.clone(), pyr.half_w, pyr.half_h));
                    }
                    pyr_planes.push((pyr.ret_bin_1x.clone(), width, height, 1.0, 0.0));
                    if pyr.hdr_bin_1x.len() == pixels {
                        pyr_planes.push((pyr.hdr_bin_1x.clone(), width, height, 1.0, 0.0));
                    }
                }
            });

            // Fast `< 0.75 ms` `256x256` L1 OTF deblur finder discovery when strong frame blur washes out finders
            if let Some((h_gray, hw, hh)) = half_for_deblur {
                if hw >= 48 && hh >= 48 {
                    let deb_half = super::spectral_cepstrum::CEPSTRUM.with_borrow_mut(|cep| {
                        cep.analyze_and_deblur_pose_roi(&h_gray, hw, hh, 0, 0, hw - 1, hh - 1)
                            .map(|(d, dw, dh, _)| (d.to_vec(), dw, dh))
                    });
                    if let Some((dg, dw, dh)) = deb_half {
                        let mut d_bin = vec![255u8; dw * dh];
                        let mut d_thr = vec![128.0f32; dw * dh];
                        let mut grid = super::threshold::ThresholdGrid::default();
                        let tile = if dw.min(dh) < 360 { 8 } else { 16 };
                        grid.apply(&dg, dw, tile, &mut d_bin, &mut d_thr);
                        pyr_planes.push((d_bin, dw, dh, 2.0, 0.5));
                    }
                }
            }

            for (p_bin, pw, ph, sc, off) in pyr_planes {
                let run_topo = pw * ph <= 360_000
                    || (self.nodes.iter().filter(|n| n.has_quad).count() < 2 && !self.nodes.is_empty());
                self.harvest_binary_plane(&p_bin, pw, ph, sc, off, 0, run_topo);
            }

            let norm_quads = self.nodes.iter().filter(|n| n.polarity == 0 && n.has_quad).count();
            if norm_quads < 3 && pixels <= 640 * 480 && thr_1x.len() >= pixels {
                self.shifted_bin.resize(pixels, 255);
                for delta in [-12.0_f32, 12.0_f32] {
                    for i in 0..pixels {
                        let cut = (thr_1x[i] + delta).clamp(1.0, 254.0);
                        self.shifted_bin[i] = if (gray_1x[i] as f32) < cut { 0 } else { 255 };
                    }
                    let sb = self.shifted_bin.clone();
                    self.harvest_binary_plane(&sb, width, height, 1.0, 0.0, 0, false);
                }
            }
            self.harvested_tier = 1;
        }

        // 3. Polarity-inverted planes (`L1=1/2x, L0=1x` + inverted Retinex) harvested lazily in Tier 2 (or Multi-QR)
        // so bogus inverted border cliques never steal budget from normal-polarity GL(2) / Retinex in `42ms` mode!
        if want_inverted && !self.harvested_inv_raw {
            self.harvested_inv_raw = true;
            let inv_half_plane = super::arena_pyramid::PYRAMID.with_borrow(|pyr| {
                if pyr.half_w >= 16
                    && pyr.half_h >= 16
                    && pyr.raw_bin_half.len() == pyr.half_w * pyr.half_h
                {
                    let hpix = pyr.half_w * pyr.half_h;
                    let mut inv_h = vec![0u8; hpix];
                    for i in 0..hpix {
                        inv_h[i] = pyr.raw_bin_half[i] ^ 0xff;
                    }
                    Some((inv_h, pyr.half_w, pyr.half_h))
                } else {
                    None
                }
            });
            if let Some((inv_h, hw, hh)) = inv_half_plane {
                self.harvest_binary_plane(&inv_h, hw, hh, 2.0, 0.5, 1, true);
            }
            self.inv_bin.resize(pixels, 0);
            for i in 0..pixels {
                self.inv_bin[i] = bin_1x[i] ^ 0xff;
            }
            let inv_1x = self.inv_bin.clone();
            let inv_topo_1x = pixels <= 640 * 480
                || self
                    .nodes
                    .iter()
                    .filter(|n| n.polarity == 1 && n.has_quad)
                    .count()
                    < 3;
            self.harvest_binary_plane(&inv_1x, width, height, 1.0, 0.0, 1, inv_topo_1x);
        }
        if want_inverted && !self.harvested_inv_ret {
            let inv_ret_plane = super::arena_pyramid::PYRAMID.with_borrow(|pyr| {
                if pyr.ret_bin_1x.len() == pixels {
                    let mut inv_r = vec![0u8; pixels];
                    for i in 0..pixels {
                        inv_r[i] = pyr.ret_bin_1x[i] ^ 0xff;
                    }
                    Some(inv_r)
                } else {
                    None
                }
            });
            if let Some(inv_r) = inv_ret_plane {
                self.harvested_inv_ret = true;
                self.harvest_binary_plane(&inv_r, width, height, 1.0, 0.0, 1, true);
            }
        }

        // Sort nodes by `(has_quad desc, score desc)`
        self.nodes.sort_by(|a, b| {
            b.has_quad
                .cmp(&a.has_quad)
                .then_with(|| b.score.total_cmp(&a.score))
        });

        let node_count = self.nodes.len();
        let mut claimed = vec![false; node_count];

        // ==================== PASS 1: VERTEX-DISJOINT `k = 3` CLIQUE PACKING ====================
        struct TrioCand {
            tl: usize,
            tr: usize,
            bl: usize,
            polarity: u8,
            score: f64,
        }
        let mut trios: Vec<TrioCand> = Vec::new();

        for pol in [0u8, 1u8] {
            let max_nodes_per_pol = if !single_mode { 256usize } else { 56usize };
            let pol_indices: Vec<usize> = (0..node_count)
                .filter(|&i| self.nodes[i].polarity == pol)
                .take(max_nodes_per_pol)
                .collect();
            let m = pol_indices.len();
            if m < 3 {
                continue;
            }

            // Undirected k-NN Spatial-Adjacency Graph (`O(M * k^2)`):
            // Selects the `top_k` physically closest size-compatible neighbors across ALL `0..m`,
            // then keeps `jb > ia` so each triangle is visited once in `< 0.3ms` even on 60-QR walls!
            let top_k = if m >= 48 { 22usize } else { 28usize };
            let max_span_mult = if m >= 48 { 20.0_f64 } else { 36.0_f64 };
            let max_size_ratio = if m >= 48 { 2.4_f64 } else { 3.8_f64 };
            let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); m];
            for ia in 0..m {
                let na = self.nodes[pol_indices[ia]];
                let mut cand_nb: Vec<(f64, usize)> = Vec::new();
                for jb in 0..m {
                    if jb == ia {
                        continue;
                    }
                    let nb = self.nodes[pol_indices[jb]];
                    let min_s = na.size.min(nb.size);
                    let max_s = na.size.max(nb.size);
                    if max_s > min_s * max_size_ratio {
                        continue;
                    }
                    let d = (na.cx - nb.cx).hypot(na.cy - nb.cy);
                    let avg_s = 0.5 * (na.size + nb.size);
                    if d < avg_s * 1.25 || d > max_s * max_span_mult {
                        continue;
                    }
                    cand_nb.push((d, jb));
                }
                if cand_nb.len() > top_k {
                    cand_nb.sort_by(|a, b| a.0.total_cmp(&b.0));
                    cand_nb.truncate(top_k);
                }
                neighbors[ia] = cand_nb.into_iter().map(|(_, jb)| jb).collect();
            }

            // Emit every triangle reachable from ANY vertex's `top_k` neighborhood (crucially including `u = TL`,
            // whose two orthogonal legs `TR` and `BL` at `1.0 * L` always sit inside `top_k` even when `TR<->BL`
            // hypotenuse `1.414 * L` exceeds `top_k` on 60-QR walls!), then deduplicate packed 24-bit keys in `O(T log T)`.
            let mut tri_keys: Vec<u32> = Vec::with_capacity(m * 64);
            for ia in 0..m {
                let nb_list = &neighbors[ia];
                for pos_b in 0..nb_list.len() {
                    let ib = nb_list[pos_b];
                    for pos_c in (pos_b + 1)..nb_list.len() {
                        let ic = nb_list[pos_c];
                        let mut s = [ia, ib, ic];
                        s.sort_unstable();
                        tri_keys.push(((s[0] as u32) << 16) | ((s[1] as u32) << 8) | (s[2] as u32));
                    }
                }
            }
            tri_keys.sort_unstable();
            tri_keys.dedup();

            for key in tri_keys {
                let ia = ((key >> 16) & 0xFF) as usize;
                let ib = ((key >> 8) & 0xFF) as usize;
                let ic = (key & 0xFF) as usize;
                let idx_set = [pol_indices[ia], pol_indices[ib], pol_indices[ic]];
                        let na = self.nodes[idx_set[0]];
                        let nb = self.nodes[idx_set[1]];
                        let nc = self.nodes[idx_set[2]];
                        let quad_cnt = usize::from(na.has_quad)
                            + usize::from(nb.has_quad)
                            + usize::from(nc.has_quad);
                        if quad_cnt < 2 && (na.score < 0.84 || nb.score < 0.84 || nc.score < 0.84) {
                            continue;
                        }
                        let min_s = na.size.min(nb.size).min(nc.size);
                        let max_s = na.size.max(nb.size).max(nc.size);
                        if max_s > min_s * 3.8 {
                            continue;
                        }
                        // Identify elbow (`TL`) via `PGL(3)` projective quad-edge incidence under steep 3D tilt,
                        // falling back to vertex opposite longest Euclidean side when quad edges are absent/ambiguous.
                        let d01 = (na.cx - nb.cx).hypot(na.cy - nb.cy);
                        let d12 = (nb.cx - nc.cx).hypot(nb.cy - nc.cy);
                        let d02 = (na.cx - nc.cx).hypot(na.cy - nc.cy);
                        let mut pgl_fit = 0.0_f64;
                        let (tl_k, p_k, q_k) = if let (Some(s0), Some(s1), Some(s2)) = (
                            projective_node_alignment(&na, &nb, &nc),
                            projective_node_alignment(&nb, &nc, &na),
                            projective_node_alignment(&nc, &na, &nb),
                        ) {
                            let mut arr = [(s0, 0usize, 1usize, 2usize), (s1, 1, 2, 0), (s2, 2, 0, 1)];
                            arr.sort_by(|x, y| y.0.total_cmp(&x.0));
                            pgl_fit = arr[0].0;
                            if arr[0].0 - arr[1].0 > 0.30 {
                                (arr[0].1, arr[0].2, arr[0].3)
                            } else if d12 >= d01 && d12 >= d02 {
                                (0, 1, 2)
                            } else if d02 >= d01 && d02 >= d12 {
                                (1, 0, 2)
                            } else {
                                (2, 0, 1)
                            }
                        } else if d12 >= d01 && d12 >= d02 {
                            (0, 1, 2)
                        } else if d02 >= d01 && d02 >= d12 {
                            (1, 0, 2)
                        } else {
                            (2, 0, 1)
                        };
                        let tl_idx = idx_set[tl_k];
                        let p_idx = idx_set[p_k];
                        let q_idx = idx_set[q_k];
                        let tl = self.nodes[tl_idx];
                        let p = self.nodes[p_idx];
                        let q = self.nodes[q_idx];

                        // Positive cross product `(TR - TL) x (BL - TL) > 0` in screen coords
                        let cross = (p.cx - tl.cx) * (q.cy - tl.cy) - (p.cy - tl.cy) * (q.cx - tl.cx);
                        let (tr_idx, bl_idx, area2) = if cross >= 0.0 {
                            (p_idx, q_idx, cross)
                        } else {
                            (q_idx, p_idx, -cross)
                        };
                        let tr = self.nodes[tr_idx];
                        let bl = self.nodes[bl_idx];
                        let ux = tr.cx - tl.cx;
                        let uy = tr.cy - tl.cy;
                        let vx = bl.cx - tl.cx;
                        let vy = bl.cy - tl.cy;
                        let u_len = ux.hypot(uy);
                        let v_len = vx.hypot(vy);
                        let avg_s = (tl.size + tr.size + bl.size) / 3.0;
                        if u_len < avg_s * 1.25 || v_len < avg_s * 1.25 {
                            continue;
                        }
                        let aspect = u_len / v_len;
                        let max_aspect = if pgl_fit >= 3.25 { 6.2 } else { 4.5 };
                        if !(1.0 / max_aspect..=max_aspect).contains(&aspect) {
                            continue;
                        }
                        let sin_ang = area2 / (u_len * v_len);
                        let min_sin = if pgl_fit >= 3.25 { 0.20 } else { 0.32 };
                        if sin_ang < min_sin {
                            continue;
                        }
                        let cos_ang = ((ux * vx + uy * vy) / (u_len * v_len)).abs();
                        if m >= 48 && cos_ang > 0.55 {
                            continue;
                        }
                        let mod_px = (avg_s / 7.0).max(1.0);
                        let est_mods = 0.5 * (u_len + v_len) / mod_px + 7.0;
                        if !(17.5..=185.0).contains(&est_mods) {
                            continue;
                        }

                        // Multi-QR Cross-Symbol Guard + Timing Transition Bonus:
                        // Walk along both timing legs (`3` modules inward from `TL->TR` and `TL->BL`);
                        // reject triples that cross wide blank inter-symbol background gaps!
                        // When `tier == -1` (`CoarseOctavesL3L2L1`, before `L0` binarization), sample `cached_half_bin` (`0.5x`)!
                        let (plane_bin, pb_w, pb_h, pb_sc): (&[u8], usize, usize, f64) = if pol == 0 {
                            if bin_1x.len() >= pixels {
                                (bin_1x, width, height, 1.0)
                            } else if !self.cached_half_bin.is_empty()
                                && self.cached_half_bin.len()
                                    >= self.cached_half_w * self.cached_half_h
                            {
                                (
                                    self.cached_half_bin.as_slice(),
                                    self.cached_half_w,
                                    self.cached_half_h,
                                    0.5,
                                )
                            } else {
                                (&[], 0, 0, 1.0)
                            }
                        } else if self.inv_bin.len() >= pixels {
                            (self.inv_bin.as_slice(), width, height, 1.0)
                        } else {
                            (&[], 0, 0, 1.0)
                        };
                        let mut timing_bonus = 0.0_f64;
                        let mut gap_violation = false;
                        if pb_w > 0 && plane_bin.len() >= pb_w * pb_h && mod_px * pb_sc >= 1.1 {
                            for (dx, dy, len, ix, iy) in [
                                (ux / u_len, uy / u_len, u_len, vx / v_len, vy / v_len),
                                (vx / v_len, vy / v_len, v_len, ux / u_len, uy / u_len),
                            ] {
                                let t0 = 4.2 * mod_px;
                                let t1 = len - 4.2 * mod_px;
                                if t1 <= t0 + 2.0 * mod_px {
                                    continue;
                                }
                                let steps = ((t1 - t0).round() as usize).clamp(12, 48);
                                let mut trans = 0usize;
                                let mut max_run = 0usize;
                                let mut cur_run = 0usize;
                                let mut prev = 127u8;
                                for s in 0..=steps {
                                    let t = t0 + (t1 - t0) * ((s as f64) / (steps as f64));
                                    let sx =
                                        ((tl.cx + dx * t + ix * 3.0 * mod_px) * pb_sc).round() as isize;
                                    let sy =
                                        ((tl.cy + dy * t + iy * 3.0 * mod_px) * pb_sc).round() as isize;
                                    if sx < 0
                                        || sy < 0
                                        || sx >= pb_w as isize
                                        || sy >= pb_h as isize
                                    {
                                        break;
                                    }
                                    let b = plane_bin[(sy as usize) * pb_w + (sx as usize)];
                                    if prev != 127 {
                                        if b != prev {
                                            trans += 1;
                                            cur_run = 1;
                                        } else {
                                            cur_run += 1;
                                            max_run = max_run.max(cur_run);
                                        }
                                    } else {
                                        cur_run = 1;
                                    }
                                    prev = b;
                                }
                                let step_px = (t1 - t0) / (steps as f64);
                                let max_run_mods = (max_run as f64 * step_px) / mod_px;
                                if !single_mode && max_run_mods > 7.5 {
                                    gap_violation = true;
                                }
                                let exp_trans = ((t1 - t0) / mod_px).max(4.0);
                                let ratio = (trans as f64) / exp_trans;
                                timing_bonus += if (0.42..=1.65).contains(&ratio) {
                                    0.30
                                } else {
                                    -0.18
                                };
                            }
                        }
                        if gap_violation {
                            continue;
                        }

                        let size_pen = (max_s / min_s - 1.0) * 0.35;
                        let aspect_pen = (u_len.max(v_len) / u_len.min(v_len) - 1.0) * 0.25;
                        let quad_bonus = 0.15
                            * (usize::from(tl.has_quad)
                                + usize::from(tr.has_quad)
                                + usize::from(bl.has_quad)) as f64;
                        let compact_pen = if !single_mode {
                            0.015 * (est_mods - 21.0).max(0.0)
                        } else {
                            0.0
                        };
                        let score = (tl.score + tr.score + bl.score)
                            + quad_bonus
                            + timing_bonus
                            - cos_ang * 0.9
                            - size_pen
                            - aspect_pen
                            - compact_pen;
                        trios.push(TrioCand {
                            tl: tl_idx,
                            tr: tr_idx,
                            bl: bl_idx,
                            polarity: pol,
                            score,
                        });
            }
        }

        trios.sort_by(|a, b| b.score.total_cmp(&a.score));

        let mut emitted = 0usize;
        let mut quad_cliques = 0usize;
        let cap = max_cliques.max(1);
        let mut emitted_triangles: Vec<(u8, [(f64, f64); 3], f64)> = Vec::with_capacity(cap);
        for t in &trios {
            if !skip_k3_cliques && emitted >= cap {
                break;
            }
            if !single_mode && (claimed[t.tl] || claimed[t.tr] || claimed[t.bl]) {
                continue;
            }
            // Wald SPRT Gate Lambda_1: verify concentric 1:1:3:1:1 core-vs-separator grayscale contrast
            // on un-quad-confirmed natural clutter trios (`< 0.01ms`) before emitting `k = 3` cliques!
            let tl = self.nodes[t.tl];
            let tr = self.nodes[t.tr];
            let bl = self.nodes[t.bl];
            if single_mode {
                let cands_pts = [(tl.cx, tl.cy), (tr.cx, tr.cy), (bl.cx, bl.cy)];
                let avg_sz = (tl.size + tr.size + bl.size) / 3.0;
                let is_dup_tri = emitted_triangles.iter().any(|&(epol, ref epts, esz)| {
                    let tol = (0.42 * avg_sz.max(esz)).max(8.0);
                    epol == t.polarity
                        && cands_pts.iter().all(|&(cx, cy)| {
                            epts.iter().any(|&(ex, ey)| (cx - ex).hypot(cy - ey) <= tol)
                        })
                });
                if is_dup_tri {
                    continue;
                }
            }
            let q_cnt =
                usize::from(tl.has_quad) + usize::from(tr.has_quad) + usize::from(bl.has_quad);
            if t.polarity == 1 && q_cnt == 0 {
                continue;
            }
            if q_cnt < 2 {
                let mut ring_verified = 0usize;
                for f in [tl, tr, bl] {
                    let m = (f.size / 7.0).max(1.0);
                    let Some(core) = sample_gray_bilinear(gray_1x, width, height, f.cx, f.cy, t.polarity) else {
                        continue;
                    };
                    let mut sep_sum = 0.0_f64;
                    let mut sep_n = 0usize;
                    for (dx, dy) in [(-2.0, 0.0), (2.0, 0.0), (0.0, -2.0), (0.0, 2.0)] {
                        if let Some(v) = sample_gray_bilinear(
                            gray_1x,
                            width,
                            height,
                            f.cx + dx * m,
                            f.cy + dy * m,
                            t.polarity,
                        ) {
                            sep_sum += v;
                            sep_n += 1;
                        }
                    }
                    if sep_n >= 3 && (sep_sum / (sep_n as f64)) - core >= 12.0 {
                        ring_verified += 1;
                    }
                }
                if ring_verified < 2 {
                    continue;
                }
            }

            if single_mode {
                let avg_sz = (tl.size + tr.size + bl.size) / 3.0;
                emitted_triangles.push((
                    t.polarity,
                    [(tl.cx, tl.cy), (tr.cx, tr.cy), (bl.cx, bl.cy)],
                    avg_sz,
                ));
            } else {
                claimed[t.tl] = true;
                claimed[t.tr] = true;
                claimed[t.bl] = true;

                // Claim any duplicate opposite-polarity / nearby shadow nodes inside the same finder centers
                for (idx, n) in self.nodes.iter().enumerate() {
                    if claimed[idx] {
                        continue;
                    }
                    for f in [tl, tr, bl] {
                        if (n.cx - f.cx).hypot(n.cy - f.cy) < f.size * 0.65 {
                            claimed[idx] = true;
                        }
                    }
                }
            }

            if skip_k3_cliques {
                continue;
            }

            let mut rec = [0.0_f64; HYPOTHESIS_STRIDE];
            rec[0] = 3.0;
            rec[1] = f64::from(t.polarity);
            rec[2] = t.score;
            rec[3] = 0.0;
            rec[4] = tl.cx;
            rec[5] = tl.cy;
            rec[6] = tl.size;
            rec[7] = tr.cx;
            rec[8] = tr.cy;
            rec[9] = tr.size;
            rec[10] = bl.cx;
            rec[11] = bl.cy;
            rec[12] = bl.size;
            self.hypotheses.extend_from_slice(&rec);

            for f in [tl, tr, bl] {
                self.clique_finders.extend_from_slice(&[
                    f.cx,
                    f.cy,
                    f.size,
                    f.score,
                    f.corners[0].0,
                    f.corners[0].1,
                    f.corners[1].0,
                    f.corners[1].1,
                    f.corners[2].0,
                    f.corners[2].1,
                    f.corners[3].0,
                    f.corners[3].1,
                ]);
            }
            emitted += 1;
            if q_cnt >= 2 {
                quad_cliques += 1;
            }
        }

        if !single_mode || !want_k1_k0 {
            return emitted;
        }

        // ==================== PASS 2: `k = 1` SURVIVING SINGLE-FINDER POSE SOLVER ====================
        // In single-symbol mode (`!enforce_disjoint`), ALWAYS evaluate top `has_quad` finders even if
        // a spurious `k = 3` clique was formed (e.g. Axis 8 where 2 of 3 finders are destroyed and
        // data runs mimic missing corners!). Emit up to 3 top distinct `(role_bit, rot)` candidates.
        let single_quads: Vec<usize> = (0..node_count)
            .filter(|&i| {
                (single_mode || !claimed[i])
                    && self.nodes[i].has_quad
                    && self.nodes[i].size >= 8.0
                    && self.nodes[i].polarity == 0
            })
            .take(2)
            .collect();

        if !single_quads.is_empty() {
            let ret_gray_opt = self.cached_ret_gray.as_deref();
            let mut single_cands: Vec<(
                f64,
                u32,
                usize,
                [f64; 9],
                f64,
                f64,
                f64,
                FinderNode,
                u8,
                usize,
            )> = Vec::new();

            for &f_idx in &single_quads {
                let f = self.nodes[f_idx];
                let other_quad: Option<FinderNode> = single_quads
                    .iter()
                    .copied()
                    .find(|&oi| oi != f_idx)
                    .map(|oi| self.nodes[oi]);
                let ccw = sort_corners_ccw(f.cx, f.cy, f.corners);
                let mod_est = (f.size / 7.0).max(1.5);
                let eval_planes: [&[u8]; 2] = [
                    gray_1x,
                    ret_gray_opt.unwrap_or(gray_1x),
                ];
                let num_planes = if ret_gray_opt.is_some() { 2 } else { 1 };

                for rot in 0..4usize {
                    // Test each role: `1 = TL`, `2 = TR`, `4 = BL`
                    for role_bit in [1u8, 2u8, 4u8] {
                        let max_v = (((width.max(height) as f64 / mod_est) - 13.0) / 4.0)
                            .ceil()
                            .clamp(6.0, 15.0) as usize;
                        let mut best_for_role: Option<(
                            f64,
                            u32,
                            usize,
                            [f64; 9],
                            f64,
                            f64,
                            f64,
                            FinderNode,
                            u8,
                            usize,
                        )> = None;

                        for &plane_gray in &eval_planes[..num_planes] {
                            let Some(local_12) = refine_concentric_finder_12_corners(
                                plane_gray, width, height, f.polarity, ccw, rot,
                            ) else {
                                continue;
                            };

                            for ver in 1..=max_v {
                                let qr_size = 17 + 4 * ver;
                                let (ox, oy) = match role_bit {
                                    1 => (0.0, 0.0),
                                    2 => ((qr_size - 7) as f64, 0.0),
                                    _ => (0.0, (qr_size - 7) as f64),
                                };

                                let pitch = resolve_rectified_pitch(qr_size, 2);
                                let offset = 2.0 * pitch;
                                let out_size = ((qr_size + 4) as f64) * pitch;

                                let mut shifted_mod: Vec<((f64, f64), (f64, f64))> = local_12
                                    .iter()
                                    .map(|&(img_pt, (lu, lv))| (img_pt, (ox + lu, oy + lv)))
                                    .collect();
                                let rect_corrs: Vec<((f64, f64), (f64, f64))> = shifted_mod
                                    .iter()
                                    .map(|&(img_pt, (mu, mv))| {
                                        (img_pt, (offset + mu * pitch, offset + mv * pitch))
                                    })
                                    .collect();

                                let Some(init_t) = compute_dlt_homography(&rect_corrs) else {
                                    continue;
                                };
                                let Some(init_inv) = invert_3x3(&init_t) else {
                                    continue;
                                };

                                let mut pair_bonus = 0.0_f64;
                                if let Some(of) = other_quad {
                                    if let Some((orx, ory)) = map_homography(&init_t, of.cx, of.cy) {
                                        let omu = (orx - offset) / pitch;
                                        let omv = (ory - offset) / pitch;
                                        let nf = qr_size as f64;
                                        for &(rb, su, sv) in &[
                                            (1u8, 3.5_f64, 3.5_f64),
                                            (2, nf - 3.5, 3.5),
                                            (4, 3.5, nf - 3.5),
                                        ] {
                                            if rb != role_bit && (omu - su).hypot(omv - sv) <= 6.0 {
                                                pair_bonus = 3.2;
                                                for _ in 0..4 {
                                                    shifted_mod.push(((of.cx, of.cy), (su, sv)));
                                                }
                                                break;
                                            }
                                        }
                                    }
                                }

                                let pre_ok = score_pose_homography_bch(
                                    plane_gray,
                                    width,
                                    height,
                                    f.polarity,
                                    &init_inv,
                                    qr_size,
                                    offset,
                                    pitch,
                                    role_bit,
                                );
                                let refined_t = refine_extrapolated_homography(
                                    &shifted_mod,
                                    &init_t,
                                    plane_gray,
                                    width,
                                    height,
                                    f.polarity,
                                    qr_size,
                                    offset,
                                    pitch,
                                );
                                let Some(ref_inv) = invert_3x3(&refined_t) else {
                                    continue;
                                };
                                let post_eval = score_pose_homography_bch(
                                    plane_gray,
                                    width,
                                    height,
                                    f.polarity,
                                    &ref_inv,
                                    qr_size,
                                    offset,
                                    pitch,
                                    role_bit,
                                );

                                let chosen = match (pre_ok, post_eval) {
                                    (Some((s0, b0)), Some((s1, b1))) => {
                                        if s1 >= s0 {
                                            Some((s1 + pair_bonus, b1, refined_t))
                                        } else {
                                            Some((s0 + pair_bonus, b0, init_t))
                                        }
                                    }
                                    (None, Some((s1, b1))) => Some((s1 + pair_bonus, b1, refined_t)),
                                    (Some((s0, b0)), None) => Some((s0 + pair_bonus, b0, init_t)),
                                    (None, None) => None,
                                };

                                if let Some((sc, bch_cost, best_t)) = chosen {
                                    if best_for_role.as_ref().is_none_or(|cur| sc > cur.0) {
                                        best_for_role = Some((
                                            sc, bch_cost, ver, best_t, out_size, pitch, offset, f,
                                            role_bit, rot,
                                        ));
                                    }
                                }
                            }
                        }

                        if let Some(cand) = best_for_role {
                            single_cands.push(cand);
                        }
                    }
                }
            }

            single_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (sc, bch_cost, ver, best_t, out_size, pitch, offset, f, _, _) in
                single_cands.into_iter().take(3)
            {
                let mut rec = [0.0_f64; HYPOTHESIS_STRIDE];
                rec[0] = 1.0;
                rec[1] = f64::from(f.polarity);
                rec[2] = sc;
                rec[3] = ver as f64;
                rec[4..13].copy_from_slice(&best_t);
                rec[13] = out_size;
                rec[14] = pitch;
                rec[15] = offset;
                rec[16] = f.cx;
                rec[17] = f.cy;
                rec[18] = f.size;
                rec[19] = f64::from(bch_cost);
                self.hypotheses.extend_from_slice(&rec);
                emitted += 1;
            }
        }

        // ==================== PASS 3: `k = 0` ZERO-FINDER (ALL 3 FINDERS DESTROYED) LATTICE RECOVERY ====================
        // When all three `7x7` finders are obliterated (`Axis 8 = 3-allLost` & `Axis 15`), combine:
        //   1. Depth-2 Jordan `1:9` (`1x1` dark core inside sealed `3x3` white ring inside dark ring) Annex E Alignment detector
        //   2. Stage I `128x128` 2D FFT Bragg Lattice vectors `(e1, e2)` + 8-point concentric alignment perimeter lock
        //   3. 4-quadrant timing-spine DLT refinement (`refine_extrapolated_homography`) + dual-copy BCH(15,5) verification!
        if quad_cliques <= 1 && want_k1_k0 && single_mode {
            let ret_gray_opt = self.cached_ret_gray.as_deref();
            let ret_bin_opt = self.cached_ret_bin.as_deref();
            let mut zero_cands: Vec<(f64, u32, usize, [f64; 9], f64, f64, f64, (f64, f64, f64))> =
                Vec::new();
            let k0_planes: [(&[u8], &[u8]); 2] = [
                (gray_1x, bin_1x),
                (
                    ret_gray_opt.unwrap_or(gray_1x),
                    ret_bin_opt.unwrap_or(bin_1x),
                ),
            ];
            let k0_plane_cnt = if ret_gray_opt.is_some() && ret_bin_opt.is_some() {
                2
            } else {
                1
            };

            for &(p_gray, p_bin) in &k0_planes[..k0_plane_cnt] {
                if !zero_cands.is_empty() {
                    break;
                }
                let aln_rings = detect_isolated_alignment_rings(p_bin, width, height);
                if aln_rings.is_empty() {
                    continue;
                }
                let cep = super::spectral_cepstrum::CEPSTRUM.with_borrow_mut(|c| {
                    c.analyze_roi(p_gray, width, height, 0, 0, width - 1, height - 1)
                });
                if cep.lattice_confidence < 2.2 && aln_rings.len() > 16 {
                    continue;
                }

                for &(ax, ay, mod_est, sep_quad) in aln_rings.iter().take(12) {
                // Build candidate 1-module basis pairs:
                // (A) From Bragg reciprocal lattice `(e1, e2)` (plus orthogonalized `(e1, e1_perp)` if `e2` locked a diagonal harmonic!)
                // (B) From the sealed `3x3` white-ring corners (`span = 3.0` modules!)
                let mut bases: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(3);
                let mut q_u = (
                    ((sep_quad[1].0 - sep_quad[0].0) + (sep_quad[2].0 - sep_quad[3].0)) / 6.0,
                    ((sep_quad[1].1 - sep_quad[0].1) + (sep_quad[2].1 - sep_quad[3].1)) / 6.0,
                );
                let mut q_v = (
                    ((sep_quad[3].0 - sep_quad[0].0) + (sep_quad[2].0 - sep_quad[1].0)) / 6.0,
                    ((sep_quad[3].1 - sep_quad[0].1) + (sep_quad[2].1 - sep_quad[1].1)) / 6.0,
                );
                if q_u.0 * q_v.1 - q_u.1 * q_v.0 < 0.0 {
                    std::mem::swap(&mut q_u, &mut q_v);
                }
                if q_u.0.hypot(q_u.1) >= 1.5 && q_v.0.hypot(q_v.1) >= 1.5 {
                    bases.push((q_u, q_v));
                }
                if cep.lattice_confidence >= 2.0 {
                    let mut e1 = cep.lattice_e1;
                    let mut e2 = cep.lattice_e2;
                    let mut len1 = e1.0.hypot(e1.1);
                    let mut len2 = e2.0.hypot(e2.1);
                    if len1 > mod_est * 1.65 {
                        e1 = (e1.0 * 0.5, e1.1 * 0.5);
                        len1 *= 0.5;
                    }
                    if len2 > mod_est * 1.65 {
                        e2 = (e2.0 * 0.5, e2.1 * 0.5);
                        len2 *= 0.5;
                    }
                    if e1.0.hypot(e1.1) >= 1.5 {
                        let e1_perp = (-e1.1, e1.0);
                        let dot_cos = if len1 > 1e-6 && len2 > 1e-6 {
                            ((e1.0 * e2.0 + e1.1 * e2.1) / (len1 * len2)).abs()
                        } else {
                            1.0
                        };
                        if dot_cos > 0.28 || (len2 - len1).abs() > 0.28 * len1 {
                            bases.insert(0, (e1, e1_perp));
                        }
                    }
                    if e1.0 * e2.1 - e1.1 * e2.0 < 0.0 {
                        std::mem::swap(&mut e1, &mut e2);
                    }
                    if e1.0.hypot(e1.1) >= 1.5 && e2.0.hypot(e2.1) >= 1.5 {
                        bases.insert(0, (e1, e2));
                    }
                }

                for &(b1, b2) in &bases {
                    for rot in 0..4usize {
                        let (ux, uy, vx, vy) = match rot {
                            0 => (b1.0, b1.1, b2.0, b2.1),
                            1 => (-b2.0, -b2.1, b1.0, b1.1),
                            2 => (-b1.0, -b1.1, -b2.0, -b2.1),
                            _ => (b2.0, b2.1, -b1.0, -b1.1),
                        };

                        // Refine 8 sub-pixel concentric edges (`0.5` dark->light, `1.5` light->dark) around `(ax, ay)`
                        // AND calibrate the exact local Jacobian scale `(s_u, s_v)` at `(ax, ay)` so global `128x128` FFT
                        // Bragg vectors (measured at QR center) match local foreshortened pitch at bottom-right `(ac, ac)`!
                        let mut local_aln: Vec<((f64, f64), (f64, f64))> =
                            Vec::with_capacity(13);
                        local_aln.push(((ax, ay), (0.0, 0.0)));
                        let mut sum_su = 0.0_f64;
                        let mut cnt_su = 0usize;
                        let mut sum_sv = 0.0_f64;
                        let mut cnt_sv = 0usize;
                        for &(du, dv) in &[
                            (1.0_f64, 0.0_f64),
                            (0.0, 1.0),
                            (-1.0, 0.0),
                            (0.0, -1.0),
                        ] {
                            let mut prev_t = 0.0_f64;
                            for &(tr, d2l) in &[(0.5_f64, true), (1.5_f64, false)] {
                                let lo = (prev_t + 0.25).max(tr * 0.45);
                                let hi = tr * 1.65;
                                let mut bt = tr;
                                let mut bg = 0.0_f64;
                                let mut step = 0usize;
                                while step <= 20 {
                                    let t = lo + (hi - lo) * (step as f64 / 20.0);
                                    let tm = t - 0.18;
                                    let tp = t + 0.18;
                                    if let (Some(l1), Some(l2)) = (
                                        sample_gray_bilinear(
                                            p_gray,
                                            width,
                                            height,
                                            ax + tm * (du * ux + dv * vx),
                                            ay + tm * (du * uy + dv * vy),
                                            0,
                                        ),
                                        sample_gray_bilinear(
                                            p_gray,
                                            width,
                                            height,
                                            ax + tp * (du * ux + dv * vx),
                                            ay + tp * (du * uy + dv * vy),
                                            0,
                                        ),
                                    ) {
                                        let g = if d2l { l2 - l1 } else { l1 - l2 };
                                        if g > bg {
                                            bg = g;
                                            bt = t;
                                        }
                                    }
                                    step += 1;
                                }
                                if bg >= 22.0 {
                                    local_aln.push((
                                        (
                                            ax + bt * (du * ux + dv * vx),
                                            ay + bt * (du * uy + dv * vy),
                                        ),
                                        (tr * du, tr * dv),
                                    ));
                                    if tr > 1.0 {
                                        if du != 0.0 {
                                            sum_su += bt / tr;
                                            cnt_su += 1;
                                        } else {
                                            sum_sv += bt / tr;
                                            cnt_sv += 1;
                                        }
                                    }
                                    prev_t = bt;
                                } else {
                                    break;
                                }
                            }
                        }
                        let su_cal = if cnt_su > 0 {
                            (sum_su / (cnt_su as f64)).clamp(0.75, 1.35)
                        } else {
                            1.0
                        };
                        let sv_cal = if cnt_sv > 0 {
                            (sum_sv / (cnt_sv as f64)).clamp(0.75, 1.35)
                        } else {
                            1.0
                        };
                        let (ux, uy) = (ux * su_cal, uy * su_cal);
                        let (vx, vy) = (vx * sv_cal, vy * sv_cal);
                        // Also add cyclic-sorted `3x3` white-ring corners at `(+-1.5, +-1.5)` so DLT is non-collinear!
                        let det_uv = (ux * vy - uy * vx).max(1e-6);
                        let mut cyc: Vec<((f64, f64), f64)> = sep_quad
                            .iter()
                            .map(|&pt| {
                                let dx = pt.0 - ax;
                                let dy = pt.1 - ay;
                                let lu = (vy * dx - vx * dy) / det_uv;
                                let lv = (-uy * dx + ux * dy) / det_uv;
                                (pt, lv.atan2(lu))
                            })
                            .collect();
                        cyc.sort_by(|a, b| a.1.total_cmp(&b.1));
                        for (idx_c, &(pt, _)) in cyc.iter().enumerate() {
                            let (cu, cv) = match idx_c {
                                0 => (-1.5, -1.5),
                                1 => (1.5, -1.5),
                                2 => (1.5, 1.5),
                                _ => (-1.5, 1.5),
                            };
                            local_aln.push((pt, (cu, cv)));
                        }
                        if local_aln.len() < 7 {
                            continue;
                        }

                        for ver in 2..=8usize {
                            let qr_size = 17 + 4 * ver;
                            let ac = (qr_size - 7) as f64 + 0.5;
                            let pitch = resolve_rectified_pitch(qr_size, 2);
                            let offset = 2.0 * pitch;
                            let out_size = ((qr_size + 4) as f64) * pitch;

                            let mut shifted_mod: Vec<((f64, f64), (f64, f64))> = local_aln
                                .iter()
                                .map(|&(img_pt, (lu, lv))| (img_pt, (ac + lu, ac + lv)))
                                .collect();
                            // Exact 2-DoF projective tangent-space foreshortening lock `(g_u, g_v)` in `PGL(3, R)`:
                            // Any homography passing through `(ax, ay)` with local tangent basis `(u, v)` at `(ac, ac)`
                            // has `x(du, dv) = ax + (ux*du + vx*dv) / (1 + gu*du + gv*dv)`!
                            // Sweep a `9 x 9` physical perspective dome (`|gu|, |gv| <= 0.008` / module) to align
                            // the alternating timing cross (`row 6`, `col 6`) under 3D pitch/yaw before subpixel DLT!
                            let mut best_gu = 0.0_f64;
                            let mut best_gv = 0.0_f64;
                            let mut best_dang = 0.0_f64;
                            let mut best_timing_corr = f64::NEG_INFINITY;
                            for &dang in &[0.0_f64, -0.042, 0.042, -0.084, 0.084] {
                                let (sa, ca) = dang.sin_cos();
                                let rux = ux * ca - uy * sa;
                                let ruy = ux * sa + uy * ca;
                                let rvx = vx * ca - vy * sa;
                                let rvy = vx * sa + vy * ca;
                                for gi in -9isize..=9isize {
                                    let gu = (gi as f64) * 0.0014;
                                    for gj in -9isize..=9isize {
                                        let gv = (gj as f64) * 0.0014;
                                        let proj_pt = |mu: f64, mv: f64| -> Option<(f64, f64)> {
                                            let du = mu - ac;
                                            let dv = mv - ac;
                                            let denom = 1.0 + gu * du + gv * dv;
                                            if denom <= 0.28 {
                                                return None;
                                            }
                                            let inv_d = 1.0 / denom;
                                            Some((
                                                ax + (rux * du + rvx * dv) * inv_d,
                                                ay + (ruy * du + rvy * dv) * inv_d,
                                            ))
                                        };
                                        let mut corr = 0.0_f64;
                                        let mut cnt = 0usize;
                                        for k in 8..=(qr_size - 9) {
                                            let sgn = if k % 2 == 0 { -1.0_f64 } else { 1.0_f64 };
                                            let kf = (k as f64) + 0.5;
                                            if let Some((px, py)) = proj_pt(kf, 6.5) {
                                                if let Some(lum) =
                                                    sample_gray_bilinear(p_gray, width, height, px, py, 0)
                                                {
                                                    corr += sgn * lum;
                                                    cnt += 1;
                                                }
                                            }
                                            if let Some((px, py)) = proj_pt(6.5, kf) {
                                                if let Some(lum) =
                                                    sample_gray_bilinear(p_gray, width, height, px, py, 0)
                                                {
                                                    corr += sgn * lum;
                                                    cnt += 1;
                                                }
                                            }
                                        }
                                        if cnt >= 12 {
                                            let mean_corr = corr / (cnt as f64);
                                            if mean_corr > best_timing_corr {
                                                best_timing_corr = mean_corr;
                                                best_gu = gu;
                                                best_gv = gv;
                                                best_dang = dang;
                                            }
                                        }
                                    }
                                }
                            }
                            if best_timing_corr < 11.0 {
                                continue;
                            }
                            let (bsa, bca) = best_dang.sin_cos();
                            let bux = ux * bca - uy * bsa;
                            let buy = ux * bsa + uy * bca;
                            let bvx = vx * bca - vy * bsa;
                            let bvy = vx * bsa + vy * bca;
                            let proj_seed = |mu: f64, mv: f64| -> (f64, f64) {
                                let du = mu - ac;
                                let dv = mv - ac;
                                let inv_d = 1.0 / (1.0 + best_gu * du + best_gv * dv).max(0.28);
                                (
                                    ax + (bux * du + bvx * dv) * inv_d,
                                    ay + (buy * du + bvy * dv) * inv_d,
                                )
                            };
                            let seed_pts = [
                                (proj_seed(6.5, ac), (6.5, ac)),
                                (proj_seed(ac, 6.5), (ac, 6.5)),
                                (proj_seed(6.5, 6.5), (6.5, 6.5)),
                                (proj_seed(0.5, ac), (0.5, ac)),
                                (proj_seed(ac, 0.5), (ac, 0.5)),
                            ];
                            let mut init_corrs: Vec<((f64, f64), (f64, f64))> = shifted_mod
                                .iter()
                                .chain(seed_pts.iter())
                                .map(|&(img_pt, (mu, mv))| {
                                    (img_pt, (offset + mu * pitch, offset + mv * pitch))
                                })
                                .collect();
                            let Some(init_t) = compute_dlt_homography(&init_corrs) else {
                                continue;
                            };
                            init_corrs.clear();
                            // Keep 3 timing-frame anchors in `shifted_mod` so `refine_extrapolated_homography`
                            // stays non-degenerate across 24+ modules (`V5` 3D tilt)!
                            shifted_mod.push((proj_seed(6.5, ac), (6.5, ac)));
                            shifted_mod.push((proj_seed(ac, 6.5), (ac, 6.5)));
                            shifted_mod.push((proj_seed(6.5, 6.5), (6.5, 6.5)));
                            let refined_t = refine_extrapolated_homography(
                                &shifted_mod,
                                &init_t,
                                p_gray,
                                width,
                                height,
                                0,
                                qr_size,
                                offset,
                                pitch,
                            );
                            shifted_mod.clear();
                            let Some(ref_inv) = invert_3x3(&refined_t) else {
                                continue;
                            };
                            if let Some((sc, bch_cost)) = score_pose_homography_bch(
                                p_gray,
                                width,
                                height,
                                0,
                                &ref_inv,
                                qr_size,
                                offset,
                                pitch,
                                0,
                            ) {
                                zero_cands.push((
                                    sc,
                                    bch_cost,
                                    ver,
                                    refined_t,
                                    out_size,
                                    pitch,
                                    offset,
                                    (ax, ay, mod_est * 5.0),
                                ));
                            }
                        }
                    }
                }
            }
            }

            zero_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (sc, bch_cost, ver, best_t, out_size, pitch, offset, (ax, ay, sz)) in
                zero_cands.into_iter().take(2)
            {
                let mut rec = [0.0_f64; HYPOTHESIS_STRIDE];
                rec[0] = 1.0;
                rec[1] = 0.0;
                rec[2] = sc;
                rec[3] = ver as f64;
                rec[4..13].copy_from_slice(&best_t);
                rec[13] = out_size;
                rec[14] = pitch;
                rec[15] = offset;
                rec[16] = ax;
                rec[17] = ay;
                rec[18] = sz;
                rec[19] = f64::from(bch_cost);
                self.hypotheses.extend_from_slice(&rec);
                emitted += 1;
            }
        }

        emitted
    }

    pub fn hypotheses_slice(&self) -> &[f64] {
        &self.hypotheses
    }

    pub fn clique_finders_slice(&self) -> &[f64] {
        &self.clique_finders
    }

    pub fn nodes_slice(&self) -> &[FinderNode] {
        &self.nodes
    }
}

thread_local! {
    pub(crate) static POSE_GRAPH: RefCell<PoseGraphState> = RefCell::new(PoseGraphState::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bch15_5_table_recovers_errors_and_erasures_uniquely() {
        let masked_m0 = FORMAT_UNMASKED_WORDS[0b00_000] ^ FORMAT_XOR_MASK;
        let raw_unmasked = masked_m0 ^ FORMAT_XOR_MASK;
        // Flip 2 bits + erase 2 bits (`2*2 + 2 = 6 <= 6`)
        let corrupted = raw_unmasked ^ 0b0000_0100_0001_000;
        let known = 0x7fff ^ 0b0100_0000_0000_001;
        let dec = decode_bch15_5_with_erasures(corrupted, known);
        assert_eq!(dec, Some((0, 6)));
    }

    #[test]
    fn dlt_homography_inverts_projective_quad_to_subpixel_precision() {
        let src = [(42.0, 50.0), (190.0, 62.0), (176.0, 210.0), (34.0, 198.0)];
        let dst = [(20.0, 20.0), (220.0, 20.0), (220.0, 220.0), (20.0, 220.0)];
        let corrs: Vec<_> = src.into_iter().zip(dst).collect();
        let h = compute_dlt_homography(&corrs).expect("valid DLT");
        let inv = invert_3x3(&h).expect("invertible");
        for (s, d) in src.into_iter().zip(dst) {
            let m = map_homography(&h, s.0, s.1).unwrap();
            assert!((m.0 - d.0).hypot(m.1 - d.1) < 1e-6);
            let back = map_homography(&inv, d.0, d.1).unwrap();
            assert!((back.0 - s.0).hypot(back.1 - s.1) < 1e-6);
        }
    }

    #[test]
    fn k0_zero_finder_recovers_pose_when_all_three_finders_are_obliterated() {
        // Build a synthetic 29x29 V3 QR grid (`scale = 8 px/mod`, quiet zone `6 mod` => `328 x 328`)
        // with ALL THREE 7x7 finders (`TL`, `TR`, `BL`) completely erased to white (`255`),
        // keeping only the `5x5` alignment pattern at `(20..25, 20..25)`, timing cross (`row/col 6`),
        // dark module `(8, 21)`, and both masked BCH(15,5) format copies (`format_id = 5`)!
        let qr_size = 29usize;
        let qz = 6usize;
        let scale = 8usize;
        let dim = (qr_size + 2 * qz) * scale;
        let mut grid = vec![false; qr_size * qr_size]; // true = dark

        // Timing strips (`row 6`, `col 6` for `8..=qr_size-9`)
        for k in 8..=(qr_size - 9) {
            if k % 2 == 0 {
                grid[6 * qr_size + k] = true;
                grid[k * qr_size + 6] = true;
            }
        }
        // Annex E `5x5` alignment pattern centered at `(22, 22)` (`20..=24`), PLUS adjacent dark data modules
        // touching the outer `5x5` ring to verify sealed `3x3` white-ring extraction under 8-conn merging!
        for dy in -2isize..=2isize {
            for dx in -2isize..=2isize {
                let d = dx.abs().max(dy.abs());
                if d == 0 || d == 2 {
                    let r = (22isize + dy) as usize;
                    let c = (22isize + dx) as usize;
                    grid[r * qr_size + c] = true;
                }
            }
        }
        grid[19 * qr_size + 20] = true;
        grid[22 * qr_size + 25] = true;
        grid[25 * qr_size + 21] = true;

        // Dark module `(8, qr_size - 8)`
        grid[(qr_size - 8) * qr_size + 8] = true;

        // Write valid masked BCH(15,5) format word (`format_id = 5`) into BOTH Copy 1 and Copy 2!
        let masked_fmt = FORMAT_UNMASKED_WORDS[5] ^ FORMAT_XOR_MASK;
        let loc1: [(usize, usize); 15] = [
            (0, 8), (1, 8), (2, 8), (3, 8), (4, 8), (5, 8), (7, 8), (8, 8),
            (8, 7), (8, 5), (8, 4), (8, 3), (8, 2), (8, 1), (8, 0),
        ];
        let loc2: [(usize, usize); 15] = [
            (8, qr_size - 1), (8, qr_size - 2), (8, qr_size - 3), (8, qr_size - 4),
            (8, qr_size - 5), (8, qr_size - 6), (8, qr_size - 7), (qr_size - 8, 8),
            (qr_size - 7, 8), (qr_size - 6, 8), (qr_size - 5, 8), (qr_size - 4, 8),
            (qr_size - 3, 8), (qr_size - 2, 8), (qr_size - 1, 8),
        ];
        for (i, &(c, r)) in loc1.iter().enumerate() {
            grid[r * qr_size + c] = ((masked_fmt >> (14 - i)) & 1) == 1;
        }
        for (i, &(c, r)) in loc2.iter().enumerate() {
            grid[r * qr_size + c] = ((masked_fmt >> (14 - i)) & 1) == 1;
        }

        // Pseudo-random interior data modules (outside destroyed 8x8 finder corners & reserved zones)
        for r in 9..(qr_size - 8) {
            for c in 9..(qr_size - 8) {
                if (20..=24).contains(&r) && (20..=24).contains(&c) {
                    continue;
                }
                if ((r * 37 + c * 19 + 7) % 5) < 2 {
                    grid[r * qr_size + c] = true;
                }
            }
        }

        let mut gray = vec![240u8; dim * dim];
        let mut bin = vec![255u8; dim * dim];
        let thr = vec![128.0f32; dim * dim];
        for r in 0..qr_size {
            for c in 0..qr_size {
                if !grid[r * qr_size + c] {
                    continue;
                }
                for py in 0..scale {
                    for px in 0..scale {
                        let y = (qz + r) * scale + py;
                        let x = (qz + c) * scale + px;
                        gray[y * dim + x] = 18;
                        bin[y * dim + x] = 0;
                    }
                }
            }
        }

        let rings = detect_isolated_alignment_rings(&bin, dim, dim);
        assert!(!rings.is_empty(), "Sealed 3x3 white alignment ring should be detected");

        let mut state = PoseGraphState::default();
        let emitted = state.extract_pose_graph(&gray, &bin, &thr, dim, dim, 1, 1, true);
        assert!(emitted >= 1, "k=0 Pass 3 should recover V3 pose with all 3 finders obliterated!");
        assert_eq!(state.hypotheses[3] as usize, 3, "Recovered version should be V3 (29x29)");
    }
}
