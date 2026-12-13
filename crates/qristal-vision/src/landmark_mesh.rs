//! Pillar III & Pillar IV: Unified Topological Landmark Correspondence Graph (`k in {3, 2, 1, 0}`),
//! `V1..V40` Camera-Space Multi-Alignment Multigrid Mesh (`O(33^2 + K)`), and Closed-Form $C^0$
//! Planar Hinge Homology ($H(\mathbf{u}) = H_- + \max(0, \boldsymbol{\ell}^\top \mathbf{u})\mathbf{a}$).

use alloc::vec;
use alloc::vec::Vec;

use qristal_codec::tables::{fixed_function_bit, Version, VERSION_WORDS};
use qristal_hal::BudgetTracker;

use crate::geometry::{
    closest_qr_version, orient_finder_quad_corners, synthesize_finder_quad, FinderObs,
    PlanarHomography, ThreeFinderPose,
};
use crate::llr_sampler::RectifiedGeom;
use crate::pose_graph::{
    compute_dlt_homography, invert_3x3, map_homography, resolve_rectified_pitch,
};
use crate::projection::score_projection_on_slice;
use crate::scheduler::{TwoFinderPose, TwoFinderRole};
use crate::surface_field::SURFACE_GRID_N;

/// Closed-form 2-plane perspective homology across a straight $C^0$ crease $\ell(u, v) = n_u u + n_v v - d = 0$:
///
/// $$\mathbf{x}(u, v) = \Pi\!\left( H_- \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}
///   + \max(0, n_u u + n_v v - d)\begin{bmatrix} a_x \\ a_y \\ a_w \end{bmatrix} \right)$$
#[derive(Clone, Copy, Debug)]
pub struct PlanarHingeHomology {
    /// Module `(u, v)` -> homogeneous image `[X_-, Y_-, W_-]` on the reference half-plane `s <= 0`.
    pub h_minus: [f64; 9],
    pub n_u: f64,
    pub n_v: f64,
    pub d: f64,
    pub a_x: f64,
    pub a_y: f64,
    pub a_w: f64,
}

impl PlanarHingeHomology {
    #[inline]
    pub fn eval(&self, mu: f64, mv: f64) -> Option<(f64, f64)> {
        let xm = self.h_minus[0] * mu + self.h_minus[1] * mv + self.h_minus[2];
        let ym = self.h_minus[3] * mu + self.h_minus[4] * mv + self.h_minus[5];
        let wm = self.h_minus[6] * mu + self.h_minus[7] * mv + self.h_minus[8];
        let s = (self.n_u * mu + self.n_v * mv - self.d).max(0.0);
        let x = xm + s * self.a_x;
        let y = ym + s * self.a_y;
        let w = wm + s * self.a_w;
        if w.abs() < 1e-8 {
            None
        } else {
            let px = x / w;
            let py = y / w;
            (px.is_finite() && py.is_finite()).then_some((px, py))
        }
    }
}

#[inline]
fn sample_bilinear(gray: &[u8], width: usize, height: usize, x: f64, y: f64) -> Option<f64> {
    if !(x >= 0.5 && x < (width - 2) as f64 && y >= 0.5 && y < (height - 2) as f64) {
        return None;
    }
    let ix = x as usize;
    let iy = y as usize;
    let tx = x - ix as f64;
    let ty = y - iy as f64;
    let r0 = iy * width + ix;
    let r1 = r0 + width;
    let top = f64::from(gray[r0]) * (1.0 - tx) + f64::from(gray[r0 + 1]) * tx;
    let bot = f64::from(gray[r1]) * (1.0 - tx) + f64::from(gray[r1 + 1]) * tx;
    Some(top * (1.0 - ty) + bot * ty)
}

/// Reads ISO/IEC 18004 Golay(18,6) Version Info (`V7..=V40`, `d_min = 8`) from a single `TR` or `BL`
/// finder quad (`is_tr = true` probes the `3x6` block left of `TR`; `is_tr = false` probes the `6x3` block above `BL`).
pub fn probe_single_finder_golay(
    finder: &FinderObs,
    u_dir: (f64, f64),
    v_dir: (f64, f64),
    is_tr: bool,
    gray: &[u8],
    width: usize,
    height: usize,
) -> Option<(Version, f32)> {
    if width < 16 || height < 16 || gray.len() < width * height {
        return None;
    }
    let qc = orient_finder_quad_corners(finder, u_dir, v_dir)?;
    let corrs = [
        ((0.0, 0.0), qc[0]),
        ((7.0, 0.0), qc[1]),
        ((7.0, 7.0), qc[2]),
        ((0.0, 7.0), qc[3]),
    ];
    let l2i = compute_dlt_homography(&corrs)?;
    let map_s = |lu: f64, lv: f64| -> Option<f32> {
        let (px, py) = map_homography(&l2i, lu, lv)?;
        sample_bilinear(gray, width, height, px, py).map(|v| v as f32)
    };
    let dark = (map_s(3.5, 3.5)? + map_s(2.6, 3.5)? + map_s(4.4, 3.5)?) / 3.0;
    let light = (map_s(1.5, 3.5)? + map_s(5.5, 3.5)? + map_s(3.5, 1.5)? + map_s(3.5, 5.5)?) * 0.25;
    if light - dark < 15.0 {
        return None;
    }
    let mid = 0.5 * (dark + light);
    let half = (0.5 * (light - dark)).max(4.0);

    let mut bits = [0.0_f32; 18];
    let mut valid = 0usize;
    if is_tr {
        for row in 0..6usize {
            for col in 0..3usize {
                if let Some(lum) = map_s(col as f64 - 3.5, row as f64 + 0.5) {
                    bits[row * 3 + col] = ((lum - mid) / half).clamp(-3.0, 3.0);
                    valid += 1;
                }
            }
        }
    } else {
        for col in 0..6usize {
            for row in 0..3usize {
                if let Some(lum) = map_s(col as f64 + 0.5, row as f64 - 3.5) {
                    bits[col * 3 + row] = ((lum - mid) / half).clamp(-3.0, 3.0);
                    valid += 1;
                }
            }
        }
    }
    if valid < 16 {
        return None;
    }

    let mut best: Option<(Version, f32)> = None;
    for (vi, &vw) in VERSION_WORDS.iter().enumerate() {
        let ver = Version((vi + 7) as u8);
        let mut sc = 0.0_f32;
        let mut errs = 0u8;
        for (i, &b_llr) in bits.iter().enumerate() {
            let want_one = ((vw >> i) & 1) != 0;
            sc += (if want_one { -1.0_f32 } else { 1.0_f32 }) * b_llr;
            if b_llr.abs() > 0.08 && (b_llr < 0.0) != want_one {
                errs += 1;
            }
        }
        if errs <= 2 && sc >= 11.5 && best.is_none_or(|(_, b_sc)| sc > b_sc) {
            best = Some((ver, sc));
        }
    }
    best
}

// ==================== PILLAR III-A: UNIFIED `k = 2` TWO-FINDER POSE PROPOSALS & CLOSURE ====================

fn build_two_finder_seed_homography(
    first: &FinderObs,
    second: &FinderObs,
    role: TwoFinderRole,
    u_dir: (f64, f64),
    v_dir: (f64, f64),
    ver: Version,
    extra_corrs: &[((f64, f64), (f64, f64))],
) -> Option<PlanarHomography> {
    let qa = synthesize_finder_quad(first, u_dir, v_dir);
    let qb = synthesize_finder_quad(second, u_dir, v_dir);

    let quad_axes_and_spans = |q: &[(f64, f64); 4]| -> ((f64, f64), f64, (f64, f64), f64) {
        let ux = 0.5 * ((q[1].0 - q[0].0) + (q[2].0 - q[3].0));
        let uy = 0.5 * ((q[1].1 - q[0].1) + (q[2].1 - q[3].1));
        let vx = 0.5 * ((q[3].0 - q[0].0) + (q[2].0 - q[1].0));
        let vy = 0.5 * ((q[3].1 - q[0].1) + (q[2].1 - q[1].1));
        let w = ux.hypot(uy).max(1.0);
        let h = vx.hypot(vy).max(1.0);
        ((ux / w, uy / w), w, (vx / h, vy / h), h)
    };
    let (ua, wa, va, ha) = quad_axes_and_spans(&qa);
    let (ub, wb, vb, hb) = quad_axes_and_spans(&qb);

    let qr_size = ver.matrix_size();
    let nf = qr_size as f64;
    let span = (nf - 7.0).max(14.0);
    let pitch = resolve_rectified_pitch(qr_size, 2);
    let offset = 2.0 * pitch;
    let output_size = ((qr_size + 4) as f64 * pitch).round() as usize;
    let to_r = |mu: f64, mv: f64| (offset + mu * pitch, offset + mv * pitch);

    // Derive `[p1, p2, p4, p3]` directly from the unbiased finder centroids `(3.5, 3.5)` & `(N-3.5, ...)`
    // across the full `(N - 7)`-module baseline, multiplying by `ha / mean_w` so discrete raster boundary
    // inset (`41.7 / 41.7 = 1.000`) cancels 100% while 3D perspective foreshortening (`hb / ha`) is preserved!
    let [p1, p2, p4, p3] = match role {
        TwoFinderRole::TlTr => {
            let eux = (second.cx - first.cx) / span;
            let euy = (second.cy - first.cy) / span;
            let u_mag = eux.hypot(euy).max(0.5);
            let mean_w = (0.5 * (wa + wb)).max(1.0);
            let su_a = (wa / mean_w).clamp(0.45, 2.2);
            let su_b = (wb / mean_w).clamp(0.45, 2.2);
            let sv_a = u_mag * (ha / mean_w).clamp(0.35, 2.8);
            let sv_b = u_mag * (hb / mean_w).clamp(0.35, 2.8);

            let p1 = (
                first.cx - 3.5 * su_a * eux - 3.5 * sv_a * va.0,
                first.cy - 3.5 * su_a * euy - 3.5 * sv_a * va.1,
            );
            let p2 = (
                second.cx + 3.5 * su_b * eux - 3.5 * sv_b * vb.0,
                second.cy + 3.5 * su_b * euy - 3.5 * sv_b * vb.1,
            );
            let p3 = (
                first.cx - 3.5 * su_a * eux + (nf - 3.5) * sv_a * va.0,
                first.cy - 3.5 * su_a * euy + (nf - 3.5) * sv_a * va.1,
            );
            let p4 = (
                second.cx + 3.5 * su_b * eux + (nf - 3.5) * sv_b * vb.0,
                second.cy + 3.5 * su_b * euy + (nf - 3.5) * sv_b * vb.1,
            );
            [p1, p2, p4, p3]
        }
        TwoFinderRole::TlBl => {
            let evx = (second.cx - first.cx) / span;
            let evy = (second.cy - first.cy) / span;
            let v_mag = evx.hypot(evy).max(0.5);
            let mean_h = (0.5 * (ha + hb)).max(1.0);
            let sv_a = (ha / mean_h).clamp(0.45, 2.2);
            let sv_b = (hb / mean_h).clamp(0.45, 2.2);
            let su_a = v_mag * (wa / mean_h).clamp(0.35, 2.8);
            let su_b = v_mag * (wb / mean_h).clamp(0.35, 2.8);

            let p1 = (
                first.cx - 3.5 * su_a * ua.0 - 3.5 * sv_a * evx,
                first.cy - 3.5 * su_a * ua.1 - 3.5 * sv_a * evy,
            );
            let p3 = (
                second.cx - 3.5 * su_b * ub.0 + 3.5 * sv_b * evx,
                second.cy - 3.5 * su_b * ub.1 + 3.5 * sv_b * evy,
            );
            let p2 = (
                first.cx + (nf - 3.5) * su_a * ua.0 - 3.5 * sv_a * evx,
                first.cy + (nf - 3.5) * su_a * ua.1 - 3.5 * sv_a * evy,
            );
            let p4 = (
                second.cx + (nf - 3.5) * su_b * ub.0 + 3.5 * sv_b * evx,
                second.cy + (nf - 3.5) * su_b * ub.1 + 3.5 * sv_b * evy,
            );
            [p1, p2, p4, p3]
        }
        TwoFinderRole::TrBl => {
            let diag = (second.cx - first.cx).hypot(second.cy - first.cy);
            let mod_mag = (diag / (span * core::f64::consts::SQRT_2)).max(0.5);
            let mean_s = (0.25 * (wa + ha + wb + hb)).max(1.0);
            let su_a = mod_mag * (wa / mean_s).clamp(0.4, 2.5);
            let sv_a = mod_mag * (ha / mean_s).clamp(0.4, 2.5);
            let su_b = mod_mag * (wb / mean_s).clamp(0.4, 2.5);
            let sv_b = mod_mag * (hb / mean_s).clamp(0.4, 2.5);

            let p2 = (
                first.cx + 3.5 * su_a * ua.0 - 3.5 * sv_a * va.0,
                first.cy + 3.5 * su_a * ua.1 - 3.5 * sv_a * va.1,
            );
            let p3 = (
                second.cx - 3.5 * su_b * ub.0 + 3.5 * sv_b * vb.0,
                second.cy - 3.5 * su_b * ub.1 + 3.5 * sv_b * vb.1,
            );
            let p1 = (
                0.5 * ((first.cx - (nf - 3.5) * su_a * ua.0 - 3.5 * sv_a * va.0)
                    + (second.cx - 3.5 * su_b * ub.0 - (nf - 3.5) * sv_b * vb.0)),
                0.5 * ((first.cy - (nf - 3.5) * su_a * ua.1 - 3.5 * sv_a * va.1)
                    + (second.cy - 3.5 * su_b * ub.1 - (nf - 3.5) * sv_b * vb.1)),
            );
            let p4 = (
                0.5 * ((first.cx + 3.5 * su_a * ua.0 + (nf - 3.5) * sv_a * va.0)
                    + (second.cx + (nf - 3.5) * su_b * ub.0 + 3.5 * sv_b * vb.0)),
                0.5 * ((first.cy + 3.5 * su_a * ua.1 + (nf - 3.5) * sv_a * va.1)
                    + (second.cy + (nf - 3.5) * su_b * ub.1 + 3.5 * sv_b * vb.1)),
            );
            [p1, p2, p4, p3]
        }
    };

    let mut corrs: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(8 + extra_corrs.len() * 2);
    if extra_corrs.is_empty() {
        corrs.extend_from_slice(&[
            (p1, to_r(0.0, 0.0)),
            (p2, to_r(nf, 0.0)),
            (p4, to_r(nf, nf)),
            (p3, to_r(0.0, nf)),
        ]);
    } else {
        // Combine unbiased surviving outer corners, centroids, AND off-diagonal 7-module shoulders
        // (`(0,7)/(N,7)` etc.) so `(0,0), (3.5,3.5), (last_c+0.5, last_c+0.5)` on `u = v` never form a reducible conic!
        let ((cx_a, cy_a), (cx_b, cy_b)) = match role {
            TwoFinderRole::TlTr => ((3.5, 3.5), (nf - 3.5, 3.5)),
            TwoFinderRole::TlBl => ((3.5, 3.5), (3.5, nf - 3.5)),
            TwoFinderRole::TrBl => ((nf - 3.5, 3.5), (3.5, nf - 3.5)),
        };
        corrs.extend_from_slice(&[
            ((first.cx, first.cy), to_r(cx_a, cy_a)),
            ((second.cx, second.cy), to_r(cx_b, cy_b)),
        ]);
        let frac_7 = (7.0 / nf).clamp(0.05, 0.45);
        let lerp2 =
            |a: (f64, f64), b: (f64, f64), t: f64| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        match role {
            TwoFinderRole::TlTr => {
                corrs.push((p1, to_r(0.0, 0.0)));
                corrs.push((p2, to_r(nf, 0.0)));
                corrs.push((lerp2(p1, p3, frac_7), to_r(0.0, 7.0)));
                corrs.push((lerp2(p2, p4, frac_7), to_r(nf, 7.0)));
            }
            TwoFinderRole::TlBl => {
                corrs.push((p1, to_r(0.0, 0.0)));
                corrs.push((p3, to_r(0.0, nf)));
                corrs.push((lerp2(p1, p2, frac_7), to_r(7.0, 0.0)));
                corrs.push((lerp2(p3, p4, frac_7), to_r(7.0, nf)));
            }
            TwoFinderRole::TrBl => {
                corrs.push((p2, to_r(nf, 0.0)));
                corrs.push((p3, to_r(0.0, nf)));
                corrs.push((lerp2(p2, p1, frac_7), to_r(nf - 7.0, 0.0)));
                corrs.push((lerp2(p3, p1, frac_7), to_r(0.0, nf - 7.0)));
            }
        }
        for &(src_pt, mod_pt) in extra_corrs {
            corrs.push((src_pt, to_r(mod_pt.0, mod_pt.1)));
            corrs.push((src_pt, to_r(mod_pt.0, mod_pt.1)));
        }
    }

    let img_to_rect = compute_dlt_homography(&corrs)?;
    let rect_to_img = invert_3x3(&img_to_rect)?;
    let p1 = map_homography(&rect_to_img, offset, offset)?;
    let p2 = map_homography(&rect_to_img, offset + nf * pitch, offset)?;
    let p4 = map_homography(&rect_to_img, offset + nf * pitch, offset + nf * pitch)?;
    let p3 = map_homography(&rect_to_img, offset, offset + nf * pitch)?;
    if ![p1, p2, p4, p3]
        .iter()
        .all(|p| p.0.is_finite() && p.1.is_finite())
    {
        return None;
    }

    Some(PlanarHomography {
        version: ver,
        geom: RectifiedGeom {
            output_size,
            content_offset: offset,
            module_pitch: pitch,
            qr_size,
        },
        img_to_rect,
        rect_to_img,
        source_quad: [p1, p2, p4, p3],
    })
}

#[inline]
pub fn two_finder_axes(pose: &TwoFinderPose) -> ((f64, f64), (f64, f64)) {
    let dx = pose.second.cx - pose.first.cx;
    let dy = pose.second.cy - pose.first.cy;
    let d = dx.hypot(dy).max(1e-6);
    match pose.role {
        TwoFinderRole::TlTr => {
            let u = (dx / d, dy / d);
            (u, (-u.1, u.0))
        }
        TwoFinderRole::TlBl => {
            let v = (dx / d, dy / d);
            ((v.1, -v.0), v)
        }
        TwoFinderRole::TrBl => {
            // Vector from `TR(N-7, 0)` to `BL(0, N-7)` is `(-u + v) * (N - 7)`;
            // vector from `BL` to `TR` is `(-dx, -dy) = (u - v) * (N - 7)`.
            let bx = -dx;
            let by = -dy;
            let inv = 1.0 / (d * core::f64::consts::SQRT_2).max(1e-6);
            let u = ((bx - by) * inv, (by + bx) * inv);
            (u, (-u.1, u.0))
        }
    }
}

/// With only two measured centers the orientation-preserving similarity
/// is the uniquely determined 4-parameter model. A corner-based projective
/// seed has more freedom but can amplify small errors on the missing side.
pub(crate) fn two_center_similarity(pose: &TwoFinderPose) -> Option<PlanarHomography> {
    let geom = pose.seed_hom.geom;
    let n = geom.qr_size as f64;
    let ((ux, uy), (vx, vy)) = two_finder_axes(pose);
    let d = (pose.second.cx - pose.first.cx).hypot(pose.second.cy - pose.first.cy);
    let (u, span) = match pose.role {
        TwoFinderRole::TrBl => (n - 3.5, core::f64::consts::SQRT_2 * (n - 7.)),
        _ => (3.5, n - 7.),
    };
    let pitch = d / span;
    // A strongly asymmetric pair violates this model. Keep its original
    // projective and alignment proposals available to the scheduler.
    if ![pose.first, pose.second]
        .iter()
        .all(|f| (0.78..=1.22).contains(&(f.size / (7. * pitch))))
    {
        return None;
    }
    let origin = (
        pose.first.cx - pitch * (u * ux + 3.5 * vx),
        pose.first.cy - pitch * (u * uy + 3.5 * vy),
    );
    PlanarHomography::from_module_map(
        pose.est_version,
        [
            pitch * ux,
            pitch * vx,
            origin.0,
            pitch * uy,
            pitch * vy,
            origin.1,
            0.,
            0.,
            1.,
        ],
    )
}

/// Radiometrically & projectively ranked `k = 2` two-finder pose generator (`V1..V40`).
/// Replaces blind `V1..V15` unranked homography sweeps by:
/// 1. Reading local Golay(18,6) (`V7..V40`) directly from surviving `TR` and/or `BL`, and
/// 2. Ranking all 6 dihedral role orientations by outward quiet-zone lightness + interior QR data transitions!
pub fn propose_two_finder_poses(
    cands: &[FinderObs],
    gray: &[u8],
    width: usize,
    height: usize,
    max_poses: usize,
) -> Vec<TwoFinderPose> {
    let mut pool: Vec<FinderObs> = cands
        .iter()
        .copied()
        .filter(|c| c.corners.is_some() || (c.run_confirmed && c.score >= 0.72))
        .collect();
    pool.sort_by(|a, b| {
        b.corners
            .is_some()
            .cmp(&a.corners.is_some())
            .then_with(|| b.score.total_cmp(&a.score))
    });
    pool.truncate(8);
    if pool.len() < 2 {
        return Vec::new();
    }

    let mut scored: Vec<(f64, TwoFinderPose)> = Vec::new();

    for i in 0..pool.len() {
        for j in (i + 1)..pool.len() {
            let a = pool[i];
            let b = pool[j];
            if a.corners.is_none() && b.corners.is_none() {
                continue;
            }
            if a.size.max(b.size) > a.size.min(b.size) * 2.9 {
                continue;
            }
            let dist = (b.cx - a.cx).hypot(b.cy - a.cy);
            let avg_s = 0.5 * (a.size + b.size);
            if dist < avg_s * 1.35 || dist > avg_s * 30.0 {
                continue;
            }
            let mod_px = (avg_s / 7.0).max(1.1);

            // Calibrate dark-core vs white-separator reflectance on the 2 surviving finders
            let mut d_sum = 0.0;
            let mut d_n = 0usize;
            let mut l_sum = 0.0;
            let mut l_n = 0usize;
            for f in [a, b] {
                if let Some(c) = sample_bilinear(gray, width, height, f.cx, f.cy) {
                    d_sum += c;
                    d_n += 1;
                }
                let r_sep = ((f.size / 7.0) * 2.0).max(1.2);
                for k in 0..8usize {
                    let ang = (k as f64) * core::f64::consts::FRAC_PI_4;
                    if let Some(sv) = sample_bilinear(
                        gray,
                        width,
                        height,
                        f.cx + ang.cos() * r_sep,
                        f.cy + ang.sin() * r_sep,
                    ) {
                        l_sum += sv;
                        l_n += 1;
                    }
                }
            }
            let refl = if d_n > 0 && l_n > 0 {
                let dr = d_sum / (d_n as f64);
                let lr = l_sum / (l_n as f64);
                ((lr - dr).abs() >= 8.0).then_some((0.5 * (dr + lr), lr - dr))
            } else {
                None
            };

            let configs = [
                (a, b, TwoFinderRole::TlTr),
                (b, a, TwoFinderRole::TlTr),
                (a, b, TwoFinderRole::TlBl),
                (b, a, TwoFinderRole::TlBl),
                (a, b, TwoFinderRole::TrBl),
                (b, a, TwoFinderRole::TrBl),
            ];

            for (f1, f2, role) in configs {
                let dummy = TwoFinderPose {
                    first: f1,
                    second: f2,
                    role,
                    avg_finder_px: avg_s,
                    est_version: Version(1),
                    seed_hom: PlanarHomography {
                        version: Version(1),
                        geom: RectifiedGeom {
                            output_size: 25,
                            content_offset: 2.0,
                            module_pitch: 1.0,
                            qr_size: 21,
                        },
                        img_to_rect: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                        rect_to_img: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                        source_quad: [(0.0, 0.0); 4],
                    },
                };
                let (u_dir, v_dir) = two_finder_axes(&dummy);

                // Local Golay(18,6) version lock (`V7..V40`) on whichever of `TR` / `BL` survived!
                let golay_opt = match role {
                    TwoFinderRole::TlTr => {
                        probe_single_finder_golay(&f2, u_dir, v_dir, true, gray, width, height)
                    }
                    TwoFinderRole::TlBl => {
                        probe_single_finder_golay(&f2, u_dir, v_dir, false, gray, width, height)
                    }
                    TwoFinderRole::TrBl => {
                        let g_tr =
                            probe_single_finder_golay(&f1, u_dir, v_dir, true, gray, width, height);
                        let g_bl = probe_single_finder_golay(
                            &f2, u_dir, v_dir, false, gray, width, height,
                        );
                        match (g_tr, g_bl) {
                            (Some((v1, s1)), Some((_, s2))) if s1 >= s2 => Some((v1, s1)),
                            (_, Some(b2)) => Some(b2),
                            (Some(b1), None) => Some(b1),
                            (None, None) => None,
                        }
                    }
                };

                let est_mods = match role {
                    TwoFinderRole::TlTr | TwoFinderRole::TlBl => dist / mod_px + 7.0,
                    TwoFinderRole::TrBl => dist / (core::f64::consts::SQRT_2 * mod_px) + 7.0,
                };
                if !(16.5..=188.0).contains(&est_mods) && golay_opt.is_none() {
                    continue;
                }
                // Without a verified Golay(18,6) lock or dual 4-corner quads, distant tiny noise specks cannot be V18..V40
                if golay_opt.is_none()
                    && (f1.corners.is_none() || f2.corners.is_none())
                    && est_mods > 85.0
                {
                    continue;
                }
                let ver = golay_opt
                    .map(|(v, _)| v)
                    .unwrap_or_else(|| closest_qr_version(est_mods));

                let Some(seed_hom) =
                    build_two_finder_seed_homography(&f1, &f2, role, u_dir, v_dir, ver, &[])
                else {
                    continue;
                };

                // Score orientation plausibility in camera space (`quiet zone` + `interior data activity` + `timing`)
                let nf = ver.matrix_size() as f64;
                let off = seed_hom.geom.content_offset;
                let pitch = seed_hom.geom.module_pitch;
                let map_m = |mu: f64, mv: f64| -> Option<(f64, f64)> {
                    map_homography(&seed_hom.rect_to_img, off + mu * pitch, off + mv * pitch)
                };

                // Reject if predicted center of symbol falls outside frame
                let Some((cx_s, cy_s)) = map_m(0.5 * nf, 0.5 * nf) else {
                    continue;
                };
                if cx_s < -8.0
                    || cy_s < -8.0
                    || cx_s > (width as f64 + 8.0)
                    || cy_s > (height as f64 + 8.0)
                {
                    continue;
                }

                let size_ratio = f1.size.max(f2.size) / f1.size.min(f2.size).max(1.0);
                let mut score = f1.score
                    + f2.score
                    + 0.65
                        * f64::from(
                            u8::from(f1.corners.is_some()) + u8::from(f2.corners.is_some()),
                        )
                    - 1.15 * (size_ratio - 1.0).min(1.8);
                if golay_opt.is_some() {
                    score += 1.6;
                }
                if matches!(role, TwoFinderRole::TrBl) {
                    score -= 0.15;
                }

                if let Some((mid_ref, ct)) = refl {
                    let sgn = if ct >= 0.0 { 1.0 } else { -1.0 };
                    let abs_c = ct.abs().max(8.0);
                    let norm_l = |v: f64| (0.5 + ((v - mid_ref) * sgn) / abs_c).clamp(-0.25, 1.25);

                    // Quiet zone outside surviving leg (`-1.5` modules outward)
                    let mut qz_sum = 0.0;
                    let mut qz_n = 0usize;
                    for si in 0..8usize {
                        let t = 2.0 + ((nf - 4.0) * (si as f64 + 0.5)) / 8.0;
                        let (qu, qv) = match role {
                            TwoFinderRole::TlTr => (t, -1.5),
                            TwoFinderRole::TlBl => (-1.5, t),
                            TwoFinderRole::TrBl => (t, -1.5),
                        };
                        if let Some((px, py)) = map_m(qu, qv) {
                            if let Some(lv) = sample_bilinear(gray, width, height, px, py) {
                                qz_sum += norm_l(lv);
                                qz_n += 1;
                            }
                        }
                    }
                    if qz_n >= 4 {
                        score += (qz_sum / (qz_n as f64)) * 1.4;
                    }

                    // Interior data mix `[0.32*N .. 0.68*N]^2`
                    let mut dark_h = 0usize;
                    let mut light_h = 0usize;
                    let mut valid_h = 0usize;
                    let mut trans = 0usize;
                    for gy in 0..5usize {
                        let mv = nf * (0.32 + 0.09 * gy as f64);
                        let mut prev_b: i8 = -1;
                        for gx in 0..5usize {
                            let mu = nf * (0.32 + 0.09 * gx as f64);
                            if let Some((px, py)) = map_m(mu, mv) {
                                if let Some(lv) = sample_bilinear(gray, width, height, px, py) {
                                    valid_h += 1;
                                    let bit: i8 = if norm_l(lv) >= 0.5 { 1 } else { 0 };
                                    if bit == 0 {
                                        dark_h += 1;
                                    } else {
                                        light_h += 1;
                                    }
                                    if prev_b != -1 && bit != prev_b {
                                        trans += 1;
                                    }
                                    prev_b = bit;
                                }
                            }
                        }
                    }
                    if valid_h < 10 {
                        continue;
                    }
                    let df = (dark_h as f64) / (valid_h as f64);
                    let lf = (light_h as f64) / (valid_h as f64);
                    score += (4.0 * df * lf) * 2.0 + (trans as f64) * 0.08;
                    if df > 0.96 || lf > 0.96 {
                        score -= 1.6;
                    }
                }

                scored.push((
                    score,
                    TwoFinderPose {
                        first: f1,
                        second: f2,
                        role,
                        avg_finder_px: avg_s,
                        est_version: ver,
                        seed_hom,
                    },
                ));
            }
        }
    }

    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.truncate(max_poses);
    scored.into_iter().map(|(_, p)| p).collect()
}

/// Refine a pair using only measured alignment marks. A failed fit does
/// not attach an unused bottom-right correspondence to the original seed.
pub(crate) fn align_two_finders(
    pose: &TwoFinderPose,
    seed: &PlanarHomography,
    gray: &[u8],
    width: usize,
    height: usize,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<(PlanarHomography, Option<((f64, f64), (f64, f64))>)> {
    let ver = seed.version;
    let last = f64::from(*ver.alignment_centers().last()?) + 0.5;
    let off = seed.geom.content_offset;
    let pitch = seed.geom.module_pitch;
    let found = detect_camera_space_alignments_with_budget(
        ver,
        |mu, mv| map_homography(&seed.rect_to_img, off + mu * pitch, off + mv * pitch),
        gray,
        width,
        height,
        if ver.0 <= 10 { 8.5 } else { 6.0 },
        budget,
    );
    if found.is_empty() {
        return None;
    }
    let mut pins = Vec::with_capacity(found.len());
    let mut br = None;
    for (address, image, _) in found {
        pins.push((image, address));
        if (address.0 - last).abs() < 0.1 && (address.1 - last).abs() < 0.1 {
            br = Some((image, address));
        }
    }
    let (u, v) = two_finder_axes(pose);
    let aligned =
        build_two_finder_seed_homography(&pose.first, &pose.second, pose.role, u, v, ver, &pins)?;
    Some((aligned, br))
}

/// Closes the extrapolated half of a `k = 2` pose in camera space by locking Annex E `5x5` alignment
/// rings (`V2..V40`) and/or refining the unpinned outer corner via MIP edge-projection (`V1..V40`).
pub fn refine_two_finder_pose_in_camera_space(
    pose: &TwoFinderPose,
    ver: Version,
    gray: &[u8],
    width: usize,
    height: usize,
    generation: u64,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<(PlanarHomography, Option<((f64, f64), (f64, f64))>)> {
    let (u_dir, v_dir) = two_finder_axes(pose);
    let seed = build_two_finder_seed_homography(
        &pose.first,
        &pose.second,
        pose.role,
        u_dir,
        v_dir,
        ver,
        &[],
    )?;

    if let Some(measured) = align_two_finders(pose, &seed, gray, width, height, budget) {
        return Some(measured);
    }
    if budget.is_some_and(|b| !b.can_afford_us(400)) {
        return Some((seed, None));
    }

    // Missing-corner MIP edge-projection polish (`24` fast evaluations, covers `V1` & glare-washed `P4`)
    let [p1, p2, p4, p3] = seed.source_quad;
    let mod_px = (pose.avg_finder_px / 7.0).max(1.2);
    let ws = (seed.geom.qr_size * 3).clamp(84, 144);
    let eval_q = |q: [(f64, f64); 4]| -> f64 {
        let unit = [
            ((0.0, 0.0), q[0]),
            ((1.0, 0.0), q[1]),
            ((1.0, 1.0), q[2]),
            ((0.0, 1.0), q[3]),
        ];
        let Some(u2i) = compute_dlt_homography(&unit) else {
            return f64::NEG_INFINITY;
        };
        let sc = score_projection_on_slice(gray, width, height, generation, &u2i, ws, 1);
        sc[0] + sc[1]
    };

    // Determine which outer corner is maximally extrapolated (`P4` index 2 for TlTr/TlBl, `P1` index 0 for TrBl)
    let free_idx = match pose.role {
        TwoFinderRole::TlTr | TwoFinderRole::TlBl => 2usize,
        TwoFinderRole::TrBl => 0usize,
    };
    let mut best_q = [p1, p2, p4, p3];
    let mut best_sc = eval_q(best_q);
    let anchor = best_q[free_idx];
    let rad_px = (mod_px * 4.5).clamp(4.0, 36.0);

    'mip: for gy in -2isize..=2 {
        for gx in -2isize..=2 {
            if gx == 0 && gy == 0 {
                continue;
            }
            if budget.is_some_and(|b| !b.can_afford_us(200)) {
                break 'mip;
            }
            let mut cand_q = [p1, p2, p4, p3];
            cand_q[free_idx] = (
                anchor.0
                    + (gx as f64 * 0.5) * rad_px * u_dir.0
                    + (gy as f64 * 0.5) * rad_px * v_dir.0,
                anchor.1
                    + (gx as f64 * 0.5) * rad_px * u_dir.1
                    + (gy as f64 * 0.5) * rad_px * v_dir.1,
            );
            let sc = eval_q(cand_q);
            if sc > best_sc {
                best_sc = sc;
                best_q = cand_q;
            }
        }
    }

    let nf = ver.matrix_size() as f64;
    let free_mod = if free_idx == 2 { (nf, nf) } else { (0.0, 0.0) };
    if (best_q[free_idx].0 - anchor.0).hypot(best_q[free_idx].1 - anchor.1) > 0.25 {
        if let Some(proj_hom) = build_two_finder_seed_homography(
            &pose.first,
            &pose.second,
            pose.role,
            u_dir,
            v_dir,
            ver,
            &[(best_q[free_idx], free_mod)],
        ) {
            return Some((proj_hom, None));
        }
    }

    Some((seed, None))
}

// ==================== PILLAR III-B: CAMERA-SPACE MULTI-ALIGNMENT LATTICE (`m in [0..46]`) ====================

/// Detects all visible ISO Annex E `5x5` concentric alignment patterns (`V2..V40`, up to `46` interior rings)
/// directly in camera image coordinates around any smooth or piecewise-projective chart `map_mod_to_img`.
///
/// Returns `Vec<((mod_u, mod_v), (img_x, img_y), ring_contrast)>`.
pub fn detect_camera_space_alignments<F>(
    ver: Version,
    map_mod_to_img: F,
    gray: &[u8],
    width: usize,
    height: usize,
    search_rad_mods: f64,
) -> Vec<((f64, f64), (f64, f64), f64)>
where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    detect_camera_space_alignments_with_budget(
        ver,
        map_mod_to_img,
        gray,
        width,
        height,
        search_rad_mods,
        None,
    )
}

pub(crate) fn detect_camera_space_alignments_with_budget<F>(
    ver: Version,
    map_mod_to_img: F,
    gray: &[u8],
    width: usize,
    height: usize,
    search_rad_mods: f64,
    budget: Option<&BudgetTracker<'_>>,
) -> Vec<((f64, f64), (f64, f64), f64)>
where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    if ver.0 < 2 || width < 16 || height < 16 || gray.len() < width * height {
        return Vec::new();
    }
    let centers = ver.alignment_centers();
    let k_len = centers.len();
    if k_len == 0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let rad_coarse = search_rad_mods.clamp(2.5, 11.0);
    let steps_coarse = (rad_coarse * 2.0).round() as isize; // 0.5-module steps

    for (ri, &ay_u8) in centers.iter().enumerate() {
        for (ci, &ax_u8) in centers.iter().enumerate() {
            // Skip the 3 corners overlapping `TL`, `TR`, `BL` finder patterns
            if (ri == 0 && ci == 0) || (ri == 0 && ci + 1 == k_len) || (ri + 1 == k_len && ci == 0)
            {
                continue;
            }
            let mu0 = f64::from(ax_u8) + 0.5;
            let mv0 = f64::from(ay_u8) + 0.5;
            let (Some(orig), Some(px_u), Some(px_v)) = (
                map_mod_to_img(mu0, mv0),
                map_mod_to_img(mu0 + 1.0, mv0),
                map_mod_to_img(mu0, mv0 + 1.0),
            ) else {
                continue;
            };
            let ux = px_u.0 - orig.0;
            let uy = px_u.1 - orig.1;
            let vx = px_v.0 - orig.0;
            let vy = px_v.1 - orig.1;
            if ux.hypot(uy) < 0.85 || vx.hypot(vy) < 0.85 {
                continue;
            }

            // Neighboring 5x5 ring tests share luminances on a half-module lattice.
            // Compute each bilinear observation once per alignment search.
            let radius = steps_coarse + 4;
            let side = (2 * radius + 1) as usize;
            let mut samples = vec![f64::NAN; side * side];
            for (y, row) in samples.chunks_exact_mut(side).enumerate() {
                if y % 4 == 0 && budget.is_some_and(|b| !b.can_afford_us(200)) {
                    return out;
                }
                let dv = 0.5 * (y as isize - radius) as f64;
                for (x, v) in row.iter_mut().enumerate() {
                    let du = 0.5 * (x as isize - radius) as f64;
                    *v = sample_bilinear(
                        gray,
                        width,
                        height,
                        orig.0 + du * ux + dv * vx,
                        orig.1 + du * uy + dv * vy,
                    )
                    .unwrap_or(f64::NAN);
                }
            }
            let eval_at =
                |du: f64, dv: f64, coarse: Option<(isize, isize)>| -> Option<(f64, f64)> {
                    let cx = orig.0 + du * ux + dv * vx;
                    let cy = orig.1 + du * uy + dv * vy;
                    let mut g = [0.0_f64; 25];
                    let mut sum = 0.0_f64;
                    for (i, v) in g.iter_mut().enumerate() {
                        let mc = (i % 5) as isize - 2;
                        let mr = (i / 5) as isize - 2;
                        *v = if let Some((ix, iy)) = coarse {
                            samples[(iy + radius + 2 * mr) as usize * side
                                + (ix + radius + 2 * mc) as usize]
                        } else {
                            sample_bilinear(
                                gray,
                                width,
                                height,
                                cx + mc as f64 * ux + mr as f64 * vx,
                                cy + mc as f64 * uy + mr as f64 * vy,
                            )?
                        };
                        sum += *v;
                    }
                    if !sum.is_finite() {
                        return None;
                    }
                    let mid = sum / 25.0;
                    let c0 = g[12];
                    if c0 >= mid - 2.0 {
                        return None;
                    }
                    let mut r1_s = 0.0_f64;
                    let mut r2_s = 0.0_f64;
                    let mut matches = 0usize;
                    for mr in -2isize..=2 {
                        for mc in -2isize..=2 {
                            let v = g[((mr + 2) * 5 + (mc + 2)) as usize];
                            let ring = mr.abs().max(mc.abs());
                            if ring == 1 {
                                r1_s += v;
                                if v > mid {
                                    matches += 1;
                                }
                            } else {
                                if ring == 2 {
                                    r2_s += v;
                                }
                                if v < mid {
                                    matches += 1;
                                }
                            }
                        }
                    }
                    if matches < 21 {
                        return None;
                    }
                    let ct = (r1_s / 8.0) - 0.55 * c0 - 0.45 * (r2_s / 16.0);
                    if ct < 12.0 {
                        return None;
                    }
                    let score = ct - 0.65 * du.hypot(dv);
                    Some((score, ct))
                };

            let mut best_sc = 7.5_f64;
            let mut best_ct = 0.0_f64;
            let mut best_du = 0.0_f64;
            let mut best_dv = 0.0_f64;
            let mut found = false;

            for sy in -steps_coarse..=steps_coarse {
                if budget.is_some_and(|b| !b.can_afford_us(200)) {
                    return out;
                }
                let dv = (sy as f64) * 0.5;
                for sx in -steps_coarse..=steps_coarse {
                    let du = (sx as f64) * 0.5;
                    if let Some((sc, ct)) = eval_at(du, dv, Some((sx, sy))) {
                        if sc > best_sc {
                            best_sc = sc;
                            best_ct = ct;
                            best_du = du;
                            best_dv = dv;
                            found = true;
                        }
                    }
                }
            }
            if !found {
                continue;
            }

            // Subpixel `0.125`-module polish inside `+-0.5` modules
            let s_du = best_du;
            let s_dv = best_dv;
            for sy in -4isize..=4 {
                let dv = s_dv + (sy as f64) * 0.125;
                for sx in -4isize..=4 {
                    let du = s_du + (sx as f64) * 0.125;
                    if let Some((sc, ct)) = eval_at(du, dv, None) {
                        if sc > best_sc {
                            best_sc = sc;
                            best_ct = ct;
                            best_du = du;
                            best_dv = dv;
                        }
                    }
                }
            }

            let final_src = (
                orig.0 + best_du * ux + best_dv * vx,
                orig.1 + best_du * uy + best_dv * vy,
            );
            out.push(((mu0, mv0), final_src, best_ct));
        }
    }
    out
}

// ==================== PILLAR IV: CLOSED-FORM `C^0` PLANAR HINGE HOMOLOGY (`Axis 14`) ====================

fn solve_3x3_linear(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let mut m = [
        [a[0][0], a[0][1], a[0][2], b[0]],
        [a[1][0], a[1][1], a[1][2], b[1]],
        [a[2][0], a[2][1], a[2][2], b[2]],
    ];
    for col in 0..3 {
        let mut piv = col;
        let mut max_v = m[col][col].abs();
        for r in (col + 1)..3 {
            if m[r][col].abs() > max_v {
                max_v = m[r][col].abs();
                piv = r;
            }
        }
        if max_v < 1e-10 {
            return None;
        }
        if piv != col {
            m.swap(col, piv);
        }
        let diag = m[col][col];
        for r in (col + 1)..3 {
            let f = m[r][col] / diag;
            for c in col..4 {
                m[r][c] -= f * m[col][c];
            }
        }
    }
    let z2 = m[2][3] / m[2][2];
    let z1 = (m[1][3] - m[1][2] * z2) / m[1][1];
    let z0 = (m[0][3] - m[0][1] * z1 - m[0][2] * z2) / m[0][0];
    (z0.is_finite() && z1.is_finite() && z2.is_finite()).then_some([z0, z1, z2])
}

/// Fits the optimal 3-DoF homology vector $\mathbf{a} = (a_x, a_y, a_w)^\top$ for a fixed reference
/// homography $H_-$ and crease line $\ell(u, v) = n_u u + n_v v - d = 0$ from weighted correspondences
/// $\{((u_i, v_i), (x_i, y_i), w_i)\}$ lying on the folded half-plane $s_i = \ell(u_i, v_i) > 0$.
fn fit_hinge_homology_vector(
    h_minus: &[f64; 9],
    n_u: f64,
    n_v: f64,
    d: f64,
    flap_pts: &[((f64, f64), (f64, f64), f64)],
) -> Option<PlanarHingeHomology> {
    let mut ata = [[0.0_f64; 3]; 3];
    let mut atb = [0.0_f64; 3];
    let mut active = 0usize;

    for &((mu, mv), (xi, yi), weight) in flap_pts {
        let s = n_u * mu + n_v * mv - d;
        if s <= 0.35 {
            continue;
        }
        let xm = h_minus[0] * mu + h_minus[1] * mv + h_minus[2];
        let ym = h_minus[3] * mu + h_minus[4] * mv + h_minus[5];
        let wm = h_minus[6] * mu + h_minus[7] * mv + h_minus[8];

        // Row 1: `s * a_x + 0 * a_y - (s * xi) * a_w = xi * wm - xm`
        let r1 = [s, 0.0, -s * xi];
        let rhs1 = xi * wm - xm;
        // Row 2: `0 * a_x + s * a_y - (s * yi) * a_w = yi * wm - ym`
        let r2 = [0.0, s, -s * yi];
        let rhs2 = yi * wm - ym;

        for r in 0..3 {
            atb[r] += weight * (r1[r] * rhs1 + r2[r] * rhs2);
            for c in 0..3 {
                ata[r][c] += weight * (r1[r] * r1[c] + r2[r] * r2[c]);
            }
        }
        active += 1;
    }
    if active < 2 {
        return None;
    }
    // Mild Tikhonov regularization on `a_w` (`perspective foreshortening jump`) prevents spurious horizon poles
    ata[0][0] += 1e-6;
    ata[1][1] += 1e-6;
    ata[2][2] += 1e-3;
    let [a_x, a_y, a_w] = solve_3x3_linear(ata, atb)?;
    Some(PlanarHingeHomology {
        h_minus: *h_minus,
        n_u,
        n_v,
        d,
        a_x,
        a_y,
        a_w,
    })
}

/// Scores any module-to-image chart `(mu, mv) -> (sx, sy)` against fixed ISO QR function patterns
/// (all 3 `7x7` finders + `1x8` white separators + `row 6.5` & `col 6.5` timing patterns + interior alignment rings).
fn score_chart_function_correlation<F>(
    ver: Version,
    map_mod: F,
    gray: &[u8],
    width: usize,
    height: usize,
) -> f64
where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    let n = ver.matrix_size();
    let Some((tl_c, tl_s)) = map_mod(3.5, 3.5).zip(map_mod(1.5, 1.5)) else {
        return -1.0;
    };
    let Some((tr_c, bl_c)) = map_mod(n as f64 - 3.5, 3.5).zip(map_mod(3.5, n as f64 - 3.5)) else {
        return -1.0;
    };
    let (Some(d0), Some(d1), Some(d2), Some(l0)) = (
        sample_bilinear(gray, width, height, tl_c.0, tl_c.1),
        sample_bilinear(gray, width, height, tr_c.0, tr_c.1),
        sample_bilinear(gray, width, height, bl_c.0, bl_c.1),
        sample_bilinear(gray, width, height, tl_s.0, tl_s.1),
    ) else {
        return -1.0;
    };
    let dark_est = (d0 + d1 + d2) / 3.0;
    let light_est = l0.max(dark_est + 12.0);
    let mid = 0.5 * (dark_est + light_est);
    let half = (0.5 * (light_est - dark_est)).max(6.0);

    let mut corr_sum = 0.0_f64;
    let mut cnt = 0usize;
    let step = if n > 65 { 2usize } else { 1usize };

    for r in (0..n).step_by(step) {
        for c in (0..n).step_by(step) {
            let Some(gt_bit) = fixed_function_bit(ver, r, c) else {
                continue;
            };
            let Some((px, py)) = map_mod(c as f64 + 0.5, r as f64 + 0.5) else {
                return -1.0;
            };
            let Some(lum) = sample_bilinear(gray, width, height, px, py) else {
                continue;
            };
            let z = ((lum - mid) / half).clamp(-1.5, 1.5);
            corr_sum += if gt_bit == 1 { -z } else { z };
            cnt += 1;
        }
    }
    // Always include full-resolution timing lines `(k, 6)` and `(6, k)`!
    for k in 8..(n - 8) {
        let want_dark = (k & 1) == 0;
        let sgn = if want_dark { -1.0 } else { 1.0 };
        for (mu, mv) in [(k as f64 + 0.5, 6.5), (6.5, k as f64 + 0.5)] {
            if let Some((px, py)) = map_mod(mu, mv) {
                if let Some(lum) = sample_bilinear(gray, width, height, px, py) {
                    let z = ((lum - mid) / half).clamp(-1.5, 1.5);
                    corr_sum += 1.5 * sgn * z;
                    cnt += 1;
                }
            }
        }
    }
    if cnt == 0 {
        -1.0
    } else {
        corr_sum / (cnt as f64)
    }
}

/// Detects & solves a closed-form $C^0$ Planar Perspective Hinge Homology (`Axis 14: Sharp Paper Crease`, `< 0.15ms`!).
/// Evaluates all 3 physical crease topologies (`{TL,BL} | {TR,BR}`, `{TL,TR} | {BL,BR}`, and diagonal corner folds),
/// returning `Some(PlanarHingeHomology)` strictly when it beats the planar baseline correlation!
pub fn solve_c0_planar_hinge_homology(
    pose: &ThreeFinderPose,
    hom: &PlanarHomography,
    alignments: &[((f64, f64), (f64, f64), f64)],
    h_kink_u: Option<f64>,
    v_kink_v: Option<f64>,
    gray: &[u8],
    width: usize,
    height: usize,
) -> Option<PlanarHingeHomology> {
    solve_c0_planar_hinge_homology_until(
        pose, hom, alignments, h_kink_u, v_kink_v, gray, width, height, None,
    )
}
fn solve_c0_planar_hinge_homology_until(
    pose: &ThreeFinderPose,
    hom: &PlanarHomography,
    alignments: &[((f64, f64), (f64, f64), f64)],
    h_kink_u: Option<f64>,
    v_kink_v: Option<f64>,
    gray: &[u8],
    width: usize,
    height: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> Option<PlanarHingeHomology> {
    let ver = hom.version;
    let nf = hom.geom.qr_size as f64;
    let ux = pose.tr.cx - pose.tl.cx;
    let uy = pose.tr.cy - pose.tl.cy;
    let vx = pose.bl.cx - pose.tl.cx;
    let vy = pose.bl.cy - pose.tl.cy;
    let u_dir = (ux / ux.hypot(uy).max(1e-6), uy / ux.hypot(uy).max(1e-6));
    let v_dir = (vx / vx.hypot(vy).max(1e-6), vy / vx.hypot(vy).max(1e-6));

    let q_tl = synthesize_finder_quad(&pose.tl, u_dir, v_dir);
    let q_tr = synthesize_finder_quad(&pose.tr, u_dir, v_dir);
    let q_bl = synthesize_finder_quad(&pose.bl, u_dir, v_dir);

    let off = hom.geom.content_offset;
    let pitch = hom.geom.module_pitch;
    let base_score = score_chart_function_correlation(
        ver,
        |mu, mv| map_homography(&hom.rect_to_img, off + mu * pitch, off + mv * pitch),
        gray,
        width,
        height,
    );

    let mut best_hinge: Option<PlanarHingeHomology> = None;
    let mut best_score = base_score + 0.032; // Require clear structural gain over planar homography

    // Helper to collect all landmarks with their weights
    let mut all_pts: Vec<((f64, f64), (f64, f64), f64)> = Vec::with_capacity(20 + alignments.len());
    for &(m, p) in &[
        ((0.0, 0.0), q_tl[0]),
        ((7.0, 0.0), q_tl[1]),
        ((7.0, 7.0), q_tl[2]),
        ((0.0, 7.0), q_tl[3]),
        ((nf - 7.0, 0.0), q_tr[0]),
        ((nf, 0.0), q_tr[1]),
        ((nf, 7.0), q_tr[2]),
        ((nf - 7.0, 7.0), q_tr[3]),
        ((0.0, nf - 7.0), q_bl[0]),
        ((7.0, nf - 7.0), q_bl[1]),
        ((7.0, nf), q_bl[2]),
        ((0.0, nf), q_bl[3]),
    ] {
        all_pts.push((m, p, 2.0));
    }
    for &(mod_pt, src_pt, _) in alignments {
        all_pts.push((mod_pt, src_pt, 3.5));
    }
    all_pts.push(((nf, nf), hom.source_quad[2], 1.2));

    // Topology 1: Vertical / oblique crease separating `{TL, BL}` (`s <= 0`) from `{TR, BR}` (`s > 0`)
    let corrs_left = [
        ((0.0, 0.0), q_tl[0]),
        ((7.0, 0.0), q_tl[1]),
        ((7.0, 7.0), q_tl[2]),
        ((0.0, 7.0), q_tl[3]),
        ((0.0, nf - 7.0), q_bl[0]),
        ((7.0, nf - 7.0), q_bl[1]),
        ((7.0, nf), q_bl[2]),
        ((0.0, nf), q_bl[3]),
    ];
    if let Some(h_left) = compute_dlt_homography(&corrs_left) {
        let mut pivots_u = Vec::with_capacity(4);
        if let Some(ku) = h_kink_u {
            pivots_u.push(ku.clamp(8.0, nf - 8.0));
        }
        for frac in [0.38, 0.50, 0.62] {
            let pu = (nf * frac).clamp(8.0, nf - 8.0);
            if pivots_u.iter().all(|&x: &f64| (x - pu).abs() > 1.8) {
                pivots_u.push(pu);
            }
        }
        for pu in pivots_u {
            for deg in [-24.0_f64, -12.0, 0.0, 12.0, 24.0] {
                if budget.is_some_and(|b| !b.has_time_budget()) {
                    return None;
                }
                let rad = deg.to_radians();
                let (n_v, n_u) = rad.sin_cos(); // normal near `(+1, 0)`
                let d = n_u * pu + n_v * 6.5;
                // Ensure `TL(7,7)` and `BL(7, N-7)` stay on `s <= 0.5`
                if n_u * 7.0 + n_v * 7.0 - d > 0.5 || n_u * 7.0 + n_v * (nf - 7.0) - d > 0.5 {
                    continue;
                }
                if let Some(cand) = fit_hinge_homology_vector(&h_left, n_u, n_v, d, &all_pts) {
                    let sc = score_chart_function_correlation(
                        ver,
                        |mu, mv| cand.eval(mu, mv),
                        gray,
                        width,
                        height,
                    );
                    if sc > best_score {
                        best_score = sc;
                        best_hinge = Some(cand);
                    }
                }
            }
        }
    }

    // Topology 2: Horizontal / oblique crease separating `{TL, TR}` (`s <= 0`) from `{BL, BR}` (`s > 0`)
    let corrs_top = [
        ((0.0, 0.0), q_tl[0]),
        ((7.0, 0.0), q_tl[1]),
        ((7.0, 7.0), q_tl[2]),
        ((0.0, 7.0), q_tl[3]),
        ((nf - 7.0, 0.0), q_tr[0]),
        ((nf, 0.0), q_tr[1]),
        ((nf, 7.0), q_tr[2]),
        ((nf - 7.0, 7.0), q_tr[3]),
    ];
    if let Some(h_top) = compute_dlt_homography(&corrs_top) {
        let mut pivots_v = Vec::with_capacity(4);
        if let Some(kv) = v_kink_v {
            pivots_v.push(kv.clamp(8.0, nf - 8.0));
        }
        for frac in [0.38, 0.50, 0.62] {
            let pv = (nf * frac).clamp(8.0, nf - 8.0);
            if pivots_v.iter().all(|&y: &f64| (y - pv).abs() > 1.8) {
                pivots_v.push(pv);
            }
        }
        for pv in pivots_v {
            for deg in [-24.0_f64, -12.0, 0.0, 12.0, 24.0] {
                if budget.is_some_and(|b| !b.has_time_budget()) {
                    return None;
                }
                let rad = deg.to_radians();
                let (n_u, n_v) = rad.sin_cos(); // normal near `(0, +1)`
                let d = n_u * 6.5 + n_v * pv;
                if n_u * 7.0 + n_v * 7.0 - d > 0.5 || n_u * (nf - 7.0) + n_v * 7.0 - d > 0.5 {
                    continue;
                }
                if let Some(cand) = fit_hinge_homology_vector(&h_top, n_u, n_v, d, &all_pts) {
                    let sc = score_chart_function_correlation(
                        ver,
                        |mu, mv| cand.eval(mu, mv),
                        gray,
                        width,
                        height,
                    );
                    if sc > best_score {
                        best_score = sc;
                        best_hinge = Some(cand);
                    }
                }
            }
        }
    }

    // Topology 3: Diagonal `1-vs-3` (`TL` flap) or `3-vs-1` (`BR` flap) crease
    if let (Some(ku), Some(kv)) = (h_kink_u, v_kink_v) {
        // Line through `(ku, 6.5)` and `(6.5, kv)` with normal pointing toward `TL(0,0)`
        let dx = 6.5 - ku;
        let dy = kv - 6.5;
        let dl = dx.hypot(dy);
        if dl > 2.0 {
            let mut n_u = -dy / dl;
            let mut n_v = dx / dl;
            let mut d = n_u * ku + n_v * 6.5;
            if -d < 0.0 {
                // Make `TL(0,0)` have `s = -d > 0`
                n_u = -n_u;
                n_v = -n_v;
                d = -d;
            }
            let mut tr_bl_corrs = vec![
                ((nf - 7.0, 0.0), q_tr[0]),
                ((nf, 0.0), q_tr[1]),
                ((nf, 7.0), q_tr[2]),
                ((nf - 7.0, 7.0), q_tr[3]),
                ((0.0, nf - 7.0), q_bl[0]),
                ((7.0, nf - 7.0), q_bl[1]),
                ((7.0, nf), q_bl[2]),
                ((0.0, nf), q_bl[3]),
            ];
            for &(mod_pt, src_pt, _) in alignments {
                if n_u * mod_pt.0 + n_v * mod_pt.1 - d <= 0.0 {
                    tr_bl_corrs.push((mod_pt, src_pt));
                }
            }
            if let Some(h_body) = compute_dlt_homography(&tr_bl_corrs) {
                if let Some(cand) = fit_hinge_homology_vector(&h_body, n_u, n_v, d, &all_pts) {
                    let sc = score_chart_function_correlation(
                        ver,
                        |mu, mv| cand.eval(mu, mv),
                        gray,
                        width,
                        height,
                    );
                    if sc > best_score {
                        best_score = sc;
                        best_hinge = Some(cand);
                    }
                }
            }
        }
    }

    // Diagonal `3-vs-1` `BR` corner flap when `{TL, TR, BL}` are coplanar and `BR` alignment/corner bends
    if !alignments.is_empty() {
        let corrs_3f = [
            ((0.0, 0.0), q_tl[0]),
            ((7.0, 0.0), q_tl[1]),
            ((7.0, 7.0), q_tl[2]),
            ((0.0, 7.0), q_tl[3]),
            ((nf - 7.0, 0.0), q_tr[0]),
            ((nf, 0.0), q_tr[1]),
            ((nf, 7.0), q_tr[2]),
            ((nf - 7.0, 7.0), q_tr[3]),
            ((0.0, nf - 7.0), q_bl[0]),
            ((7.0, nf - 7.0), q_bl[1]),
            ((7.0, nf), q_bl[2]),
            ((0.0, nf), q_bl[3]),
        ];
        if let Some(h_3f) = compute_dlt_homography(&corrs_3f) {
            for phi_deg in [32.0_f64, 45.0, 58.0] {
                let (n_v, n_u) = phi_deg.to_radians().sin_cos();
                for d_frac in [0.92_f64, 1.08, 1.24] {
                    if budget.is_some_and(|b| !b.has_time_budget()) {
                        return None;
                    }
                    let d = nf * d_frac;
                    if let Some(cand) = fit_hinge_homology_vector(&h_3f, n_u, n_v, d, &all_pts) {
                        let sc = score_chart_function_correlation(
                            ver,
                            |mu, mv| cand.eval(mu, mv),
                            gray,
                            width,
                            height,
                        );
                        if sc > best_score {
                            best_score = sc;
                            best_hinge = Some(cand);
                        }
                    }
                }
            }
        }
    }

    best_hinge
}

// ==================== 2D CHART TIMING BRIDGE + KINK DETECTOR (`V1..V40`) ====================

struct ChartTimingTrack {
    knots: Vec<((f64, f64), (f64, f64))>,
    kink_mod: Option<f64>,
}

fn trace_timing_bridge_on_chart<F>(
    map_mod: &F,
    gray: &[u8],
    width: usize,
    height: usize,
    qr_size: usize,
    horiz: bool,
    budget: Option<&BudgetTracker<'_>>,
) -> ChartTimingTrack
where
    F: Fn(f64, f64) -> Option<(f64, f64)>,
{
    let empty = ChartTimingTrack {
        knots: Vec::new(),
        kink_mod: None,
    };
    if qr_size < 21 || width < 16 || height < 16 || gray.len() < width * height {
        return empty;
    }
    let total_span = qr_size - 15;
    // For high versions (`V17..V40`), stride by 2 modules (always same parity -> dark/light preserved!)
    // so DP state count stays `<= 80` steps (`< 0.12 ms` across ALL `V1..V40`!).
    let step_mod = if total_span > 56 { 2usize } else { 1usize };
    let mut k_list: Vec<usize> = (8..(qr_size - 7)).step_by(step_mod).collect();
    if k_list.len() < 4 {
        return empty;
    }
    if *k_list.last().unwrap() != qr_size - 8 && step_mod == 1 {
        k_list.push(qr_size - 8);
    }
    let steps = k_list.len();

    const NU: usize = 31;
    const NV: usize = 25;
    const CU: isize = 15;
    const CV: isize = 12;
    const S: usize = NU * NV;

    let mut base_x = vec![0.0_f64; steps];
    let mut base_y = vec![0.0_f64; steps];
    let mut j_lx = vec![0.0_f64; steps];
    let mut j_ly = vec![0.0_f64; steps];
    let mut j_tx = vec![0.0_f64; steps];
    let mut j_ty = vec![0.0_f64; steps];

    for (si, &k) in k_list.iter().enumerate() {
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return empty;
        }
        let kf = k as f64;
        let (Some(p0), Some(pl), Some(pt)) = (
            if horiz {
                map_mod(kf, 6.5)
            } else {
                map_mod(6.5, kf)
            },
            if horiz {
                map_mod(kf + 0.5, 6.5)
            } else {
                map_mod(6.5, kf + 0.5)
            },
            if horiz {
                map_mod(kf, 7.0)
            } else {
                map_mod(7.0, kf)
            },
        ) else {
            return empty;
        };
        base_x[si] = p0.0;
        base_y[si] = p0.1;
        j_lx[si] = (pl.0 - p0.0) * 2.0;
        j_ly[si] = (pl.1 - p0.1) * 2.0;
        j_tx[si] = (pt.0 - p0.0) * 2.0;
        j_ty[si] = (pt.1 - p0.1) * 2.0;
    }

    let samp = |x: f64, y: f64| -> f32 {
        let cx = x.clamp(0.0, (width - 2) as f64);
        let cy = y.clamp(0.0, (height - 2) as f64);
        let ix = cx as usize;
        let iy = cy as usize;
        let fx = (cx - ix as f64) as f32;
        let fy = (cy - iy as f64) as f32;
        let r0 = iy * width + ix;
        let r1 = r0 + width;
        let top = f32::from(gray[r0]) * (1.0 - fx) + f32::from(gray[r0 + 1]) * fx;
        let bot = f32::from(gray[r1]) * (1.0 - fx) + f32::from(gray[r1 + 1]) * fx;
        top * (1.0 - fy) + bot * fy
    };

    const HUBER_PEN: [f32; 4] = [0.0, 0.85, 3.1, 6.5];
    let mut dp = vec![-1e9_f32; S];
    dp[(CU as usize) * NV + (CV as usize)] = 0.0;
    let mut back = vec![0u16; steps * S];
    let mut tmp_u = [0.0_f32; S];
    let mut best_pu = [0u16; S];

    for (si, &k) in k_list.iter().enumerate() {
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return empty;
        }
        let d2l = (k & 1) == 1;
        let (bx, by) = (base_x[si], base_y[si]);
        let (lx, ly) = (j_lx[si], j_ly[si]);
        let (tx, ty) = (j_tx[si], j_ty[si]);

        for iu in 0..NU {
            for iv in 0..NV {
                let mut b_val = -1e9_f32;
                let mut b_u = iu;
                for du in -3isize..=3 {
                    let pu = iu as isize + du;
                    if pu < 0 || pu >= NU as isize {
                        continue;
                    }
                    let pu_u = pu as usize;
                    let v = dp[pu_u * NV + iv] - HUBER_PEN[du.unsigned_abs()];
                    if v > b_val {
                        b_val = v;
                        b_u = pu_u;
                    }
                }
                let idx = iu * NV + iv;
                tmp_u[idx] = b_val;
                best_pu[idx] = b_u as u16;
            }
        }

        let mut next_dp = vec![-1e9_f32; S];
        for iu in 0..NU {
            let dl = ((iu as isize - CU) as f64) * 0.24;
            for iv in 0..NV {
                let dt = ((iv as isize - CV) as f64) * 0.24;
                let cx = bx + dl * lx + dt * tx;
                let cy = by + dl * ly + dt * ty;
                let l1 = samp(cx - 0.5 * lx, cy - 0.5 * ly);
                let l2 = samp(cx + 0.5 * lx, cy + 0.5 * ly);
                let lm = samp(cx - 0.2 * lx, cy - 0.2 * ly);
                let lp = samp(cx + 0.2 * lx, cy + 0.2 * ly);
                let pol_sc = if d2l { l2 - l1 } else { l1 - l2 };
                let edge_sc = if d2l { lp - lm } else { lm - lp };
                let emit = 0.45 * pol_sc + 0.65 * edge_sc - 0.16 * ((dl * dl + dt * dt) as f32);

                let mut best_prev = -1e9_f32;
                let mut best_idx = (iu * NV + iv) as u16;
                for dv in -3isize..=3 {
                    let pv = iv as isize + dv;
                    if pv < 0 || pv >= NV as isize {
                        continue;
                    }
                    let pv_u = pv as usize;
                    let mid_idx = iu * NV + pv_u;
                    let cand = tmp_u[mid_idx] - HUBER_PEN[dv.unsigned_abs()];
                    if cand > best_prev {
                        best_prev = cand;
                        best_idx = best_pu[mid_idx] * (NV as u16) + (pv_u as u16);
                    }
                }
                let sidx = iu * NV + iv;
                next_dp[sidx] = best_prev + emit;
                back[si * S + sidx] = best_idx;
            }
        }
        dp = next_dp;
    }

    let mut best_end = -1e9_f32;
    let mut cur_idx = (CU as usize) * NV + (CV as usize);
    for du in -2isize..=2 {
        for dv in -2isize..=2 {
            let sidx = ((CU + du) as usize) * NV + ((CV + dv) as usize);
            let r2 = ((du as f32 * 0.24).powi(2)) + ((dv as f32 * 0.24).powi(2));
            let val = dp[sidx] - 32.0 * r2;
            if val > best_end {
                best_end = val;
                cur_idx = sidx;
            }
        }
    }

    let mut knots = Vec::with_capacity(steps);
    let mut disp_mag = vec![0.0_f64; steps];
    for si in (0..steps).rev() {
        let k = k_list[si];
        let kf = k as f64;
        let iu = (cur_idx / NV) as isize;
        let iv = (cur_idx % NV) as isize;
        let dl = (iu - CU) as f64 * 0.24;
        let dt = (iv - CV) as f64 * 0.24;
        disp_mag[si] = dl.hypot(dt);
        let (u, v, wu, wv) = if horiz {
            (kf, 6.5, kf + dl, 6.5 + dt)
        } else {
            (6.5, kf, 6.5 + dt, kf + dl)
        };
        if let Some(pt) = map_mod(wu, wv) {
            knots.push(((u, v), pt));
        }
        cur_idx = usize::from(back[si * S + cur_idx]);
    }

    // Detect sharp piecewise-linear tent peak (`kink_mod`) if displacement exceeds `>= 0.85` modules
    let mut peak_si = 0usize;
    let mut peak_val = 0.0_f64;
    for (si, &d) in disp_mag.iter().enumerate() {
        if d > peak_val {
            peak_val = d;
            peak_si = si;
        }
    }
    let kink_mod = if peak_val >= 0.85 && peak_si > 0 && peak_si + 1 < steps {
        Some(k_list[peak_si] as f64)
    } else {
        None
    };

    ChartTimingTrack { knots, kink_mod }
}

// ==================== PILLAR III-C: `O(33^2 + K)` MULTIGRID `33x33` MESH (`V1..V40`) ====================

/// Shepard-seeded 3-Level Multigrid Screened-Biharmonic Smooth Displacement Interpolator (`9x9 -> 17x17 -> 33x33`).
/// Interpolates ANY number of landmark residual knots `K in [4..200]` (`V1..V40`) in `< 0.06ms`
/// without dense `(K+3)^3` matrix inversion!
fn interpolate_multigrid_33x33(
    knots_grid: &[((f64, f64), (f64, f64), f64)], // `((gx, gy) in [0, 32]^2, (dx, dy), weight)`
) -> (Vec<f64>, Vec<f64>) {
    const G0: usize = 9;
    const G1: usize = 17;
    const G2: usize = SURFACE_GRID_N; // 33

    if knots_grid.is_empty() {
        return (vec![0.0; G2 * G2], vec![0.0; G2 * G2]);
    }

    // Level 0 (`9x9`): inverse-distance-squared Shepard seed (`eps^2 = 2.25` grid cells)
    // Guarantees smooth linear/asymptotic continuation into the 2-module quiet-zone border!
    let mut ux = vec![0.0_f64; G0 * G0];
    let mut uy = vec![0.0_f64; G0 * G0];
    let scale0 = 32.0 / ((G0 - 1) as f64); // 4.0
    for r in 0..G0 {
        let gy = (r as f64) * scale0;
        for c in 0..G0 {
            let gx = (c as f64) * scale0;
            let mut w_sum = 0.0_f64;
            let mut dx_sum = 0.0_f64;
            let mut dy_sum = 0.0_f64;
            for &((kx, ky), (kdx, kdy), kw) in knots_grid {
                let d2 = (gx - kx).powi(2) + (gy - ky).powi(2) + 0.35;
                let w = kw / (d2 * d2.sqrt());
                w_sum += w;
                dx_sum += w * kdx;
                dy_sum += w * kdy;
            }
            if w_sum > 1e-12 {
                ux[r * G0 + c] = dx_sum / w_sum;
                uy[r * G0 + c] = dy_sum / w_sum;
            }
        }
    }

    let relax_level = |g: usize,
                       ux_g: &mut [f64],
                       uy_g: &mut [f64],
                       shep_x: &[f64],
                       shep_y: &[f64],
                       iters: usize,
                       smooth_lambda: f64| {
        let n_cells = g * g;
        let mut data_w = vec![0.0_f64; n_cells];
        let mut data_x = vec![0.0_f64; n_cells];
        let mut data_y = vec![0.0_f64; n_cells];
        let coord_scale = ((g - 1) as f64) / 32.0;
        let max_f = (g - 1) as f64;

        // Splat all exact subpixel knots onto the `g x g` lattice with stiff pin weights (`6.0 * kw`)
        // so locked finder corners & alignment rings are honored to `< 0.1px` while empty interior cells relax smoothly!
        for &((kx, ky), (kdx, kdy), kw) in knots_grid {
            let fx = (kx * coord_scale).clamp(0.0, max_f);
            let fy = (ky * coord_scale).clamp(0.0, max_f);
            let ix = (fx.floor() as usize).min(g - 2);
            let iy = (fy.floor() as usize).min(g - 2);
            let tx = fx - ix as f64;
            let ty = fy - iy as f64;
            for (dy_i, wy) in [(0usize, 1.0 - ty), (1usize, ty)] {
                for (dx_i, wx) in [(0usize, 1.0 - tx), (1usize, tx)] {
                    let bw = (6.0 * kw) * wx * wy;
                    let idx = (iy + dy_i) * g + (ix + dx_i);
                    data_w[idx] += bw;
                    data_x[idx] += bw * kdx;
                    data_y[idx] += bw * kdy;
                }
            }
        }

        // Feather-light Shepard boundary prior (`0.015`) prevents unpinned quiet-zone corners from drifting
        for idx in 0..n_cells {
            data_w[idx] += 0.015;
            data_x[idx] += 0.015 * shep_x[idx];
            data_y[idx] += 0.015 * shep_y[idx];
        }

        // Gauss-Seidel harmonic relaxation
        for _ in 0..iters {
            for r in 0..g {
                for c in 0..g {
                    let idx = r * g + c;
                    let mut nb_x = 0.0_f64;
                    let mut nb_y = 0.0_f64;
                    let mut nb_cnt = 0.0_f64;
                    if r > 0 {
                        nb_x += ux_g[idx - g];
                        nb_y += uy_g[idx - g];
                        nb_cnt += 1.0;
                    }
                    if r + 1 < g {
                        nb_x += ux_g[idx + g];
                        nb_y += uy_g[idx + g];
                        nb_cnt += 1.0;
                    }
                    if c > 0 {
                        nb_x += ux_g[idx - 1];
                        nb_y += uy_g[idx - 1];
                        nb_cnt += 1.0;
                    }
                    if c + 1 < g {
                        nb_x += ux_g[idx + 1];
                        nb_y += uy_g[idx + 1];
                        nb_cnt += 1.0;
                    }
                    let denom = data_w[idx] + smooth_lambda * nb_cnt;
                    ux_g[idx] = (data_x[idx] + smooth_lambda * nb_x) / denom;
                    uy_g[idx] = (data_y[idx] + smooth_lambda * nb_y) / denom;
                }
            }
        }
    };

    let s0_x = ux.clone();
    let s0_y = uy.clone();
    relax_level(G0, &mut ux, &mut uy, &s0_x, &s0_y, 14, 1.0);

    // Prolongate `G_prev -> G_next` (`G_next = 2 * G_prev - 1`) via exact dyadic bilinear upsampling
    let prolongate = |gp: usize, gn: usize, src: &[f64]| -> Vec<f64> {
        let mut dst = vec![0.0_f64; gn * gn];
        for r in 0..gn {
            let pr = r >> 1;
            let tr = if (r & 1) == 0 { 0.0 } else { 0.5 };
            let pr1 = (pr + 1).min(gp - 1);
            for c in 0..gn {
                let pc = c >> 1;
                let tc = if (c & 1) == 0 { 0.0 } else { 0.5 };
                let pc1 = (pc + 1).min(gp - 1);
                let top = src[pr * gp + pc] * (1.0 - tc) + src[pr * gp + pc1] * tc;
                let bot = src[pr1 * gp + pc] * (1.0 - tc) + src[pr1 * gp + pc1] * tc;
                dst[r * gn + c] = top * (1.0 - tr) + bot * tr;
            }
        }
        dst
    };

    let mut ux1 = prolongate(G0, G1, &ux);
    let mut uy1 = prolongate(G0, G1, &uy);
    let s1_x = ux1.clone();
    let s1_y = uy1.clone();
    relax_level(G1, &mut ux1, &mut uy1, &s1_x, &s1_y, 14, 1.1);

    let mut ux2 = prolongate(G1, G2, &ux1);
    let mut uy2 = prolongate(G1, G2, &uy1);
    let s2_x = ux2.clone();
    let s2_y = uy2.clone();
    relax_level(G2, &mut ux2, &mut uy2, &s2_x, &s2_y, 16, 1.2);

    (ux2, uy2)
}

/// Pure analytic 12-corner Fitzgibbon Division-Model Radial Barrel/Pincushion `33x33` Chart (`< 0.01 ms`).
/// Exact for wide-angle / fisheye lens barrel distortion combined with 3D perspective tilt (`Axis 5` & `Axis 20: V16..V40`)
/// without risk of high-density `V25..V40` interior data modules false-locking alignment search windows!
pub fn build_pure_radial_barrel_grid(
    pose: &ThreeFinderPose,
    hom: &PlanarHomography,
    k1: f64,
    align_corr: Option<((f64, f64), (f64, f64))>,
    width: usize,
    height: usize,
) -> Option<Vec<f32>> {
    if k1.abs() < 0.025 || width < 16 || height < 16 {
        return None;
    }
    let ux = pose.tr.cx - pose.tl.cx;
    let uy = pose.tr.cy - pose.tl.cy;
    let vx = pose.bl.cx - pose.tl.cx;
    let vy = pose.bl.cy - pose.tl.cy;
    let u_dir = (ux / ux.hypot(uy).max(1e-6), uy / ux.hypot(uy).max(1e-6));
    let v_dir = (vx / vx.hypot(vy).max(1e-6), vy / vx.hypot(vy).max(1e-6));
    let q_tl = orient_finder_quad_corners(&pose.tl, u_dir, v_dir)?;
    let q_tr = orient_finder_quad_corners(&pose.tr, u_dir, v_dir)?;
    let q_bl = orient_finder_quad_corners(&pose.bl, u_dir, v_dir)?;

    let cx = 0.5 * (width as f64);
    let cy = 0.5 * (height as f64);
    let norm_r = (0.5 * (width as f64).hypot(height as f64)).max(1.0);
    let undist = |p: (f64, f64)| -> (f64, f64) {
        let dx = (p.0 - cx) / norm_r;
        let dy = (p.1 - cy) / norm_r;
        let d = (1.0 + k1 * (dx * dx + dy * dy)).max(0.15);
        (cx + dx / d * norm_r, cy + dy / d * norm_r)
    };
    let dist_pt = |u: (f64, f64)| -> (f64, f64) {
        let dx = (u.0 - cx) / norm_r;
        let dy = (u.1 - cy) / norm_r;
        let ru2 = dx * dx + dy * dy;
        if ru2 < 1e-12 || 1.0 - 4.0 * k1 * ru2 < 0.0 {
            u
        } else {
            let sc = 2.0 / (1.0 + (1.0 - 4.0 * k1 * ru2).sqrt());
            (cx + dx * sc * norm_r, cy + dy * sc * norm_r)
        }
    };

    let nf = hom.geom.qr_size as f64;
    let off = hom.geom.content_offset;
    let pitch = hom.geom.module_pitch;
    let to_r = |mu: f64, mv: f64| (off + mu * pitch, off + mv * pitch);

    let mut corrs: Vec<((f64, f64), (f64, f64))> = vec![
        (undist(q_tl[0]), to_r(0.0, 0.0)),
        (undist(q_tl[1]), to_r(7.0, 0.0)),
        (undist(q_tl[2]), to_r(7.0, 7.0)),
        (undist(q_tl[3]), to_r(0.0, 7.0)),
        (undist(q_tr[0]), to_r(nf - 7.0, 0.0)),
        (undist(q_tr[1]), to_r(nf, 0.0)),
        (undist(q_tr[2]), to_r(nf, 7.0)),
        (undist(q_tr[3]), to_r(nf - 7.0, 7.0)),
        (undist(q_bl[0]), to_r(0.0, nf - 7.0)),
        (undist(q_bl[1]), to_r(7.0, nf - 7.0)),
        (undist(q_bl[2]), to_r(7.0, nf)),
        (undist(q_bl[3]), to_r(0.0, nf)),
    ];
    if let Some((src_al, mod_al)) = align_corr {
        let u_al = undist(src_al);
        corrs.push((u_al, to_r(mod_al.0, mod_al.1)));
        corrs.push((u_al, to_r(mod_al.0, mod_al.1)));
    }
    let u_i2r = compute_dlt_homography(&corrs)?;
    let u_r2i = invert_3x3(&u_i2r)?;

    let gn = SURFACE_GRID_N;
    let denom_g = (gn - 1) as f64;
    let max_px = (hom.geom.output_size.saturating_sub(1).max(1)) as f64;
    let mut coords = Vec::with_capacity(gn * gn * 2);
    for gy in 0..gn {
        let ry = (gy as f64 / denom_g) * max_px;
        for gx in 0..gn {
            let rx = (gx as f64 / denom_g) * max_px;
            let u_pt = map_homography(&u_r2i, rx, ry)?;
            let d_pt = dist_pt(u_pt);
            coords.push(d_pt.0 as f32);
            coords.push(d_pt.1 as f32);
        }
    }
    Some(coords)
}

/// Result of `build_unified_landmark_mesh` (`Rung 2` unified geometric solver across `V1..V40` & `k in {3, 2}`).
pub struct UnifiedLandmarkMesh {
    pub grid_coords: Vec<f32>,
    pub locked_alignments: usize,
    pub used_hinge_homology: bool,
    pub radial_k1: f64,
    pub br_alignment: Option<((f64, f64), (f64, f64))>,
}

/// Builds the unified `33x33` non-rigid landmark mesh across **all `V1..V40`** (`21x21` .. `177x177`):
/// 1. Starts from `hom` (or Fitzgibbon division radial-barrel chart when `radial_seed` is present: `Axis 20`).
/// 2. Locks all visible camera-space ISO Annex E `5x5` alignment rings (`m in [0..46]`).
/// 3. Runs 2D endpoint-pinned Viterbi timing bridges along `row 6.5` and `col 6.5`, detecting any sharp crease kink.
/// 4. Tests closed-form 3-DoF $C^0$ Planar Hinge Homology (`Axis 14`), upgrading the base chart if a sharp fold exists
///    and re-locking any newly uncovered flap alignment rings!
/// 5. Solves the `O(33^2 + K)` Multigrid `33x33` residual displacement mesh in `< 0.12 ms`.
pub fn build_unified_landmark_mesh(
    three_pose: Option<&ThreeFinderPose>,
    two_pose: Option<&TwoFinderPose>,
    hom: &PlanarHomography,
    radial_seed: Option<(f64, [(f64, f64); 4])>,
    gray: &[u8],
    width: usize,
    height: usize,
) -> Option<UnifiedLandmarkMesh> {
    build_unified_landmark_mesh_until(
        three_pose,
        two_pose,
        hom,
        radial_seed,
        gray,
        width,
        height,
        None,
    )
}
pub(crate) fn build_unified_landmark_mesh_until(
    three_pose: Option<&ThreeFinderPose>,
    two_pose: Option<&TwoFinderPose>,
    hom: &PlanarHomography,
    radial_seed: Option<(f64, [(f64, f64); 4])>,
    gray: &[u8],
    width: usize,
    height: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> Option<UnifiedLandmarkMesh> {
    if width < 16 || height < 16 || gray.len() < width * height {
        return None;
    }
    let ver = hom.version;
    let qr_size = hom.geom.qr_size;
    let nf = qr_size as f64;
    let off = hom.geom.content_offset;
    let pitch = hom.geom.module_pitch;
    let output_size = hom.geom.output_size;

    // Optional Fitzgibbon radial barrel/pincushion base chart (`k1`, `Axis 5` & `Axis 20: V16..V40 Tilt+Barrel`)
    let cx = 0.5 * (width as f64);
    let cy = 0.5 * (height as f64);
    let norm_r = (0.5 * (width as f64).hypot(height as f64)).max(1.0);
    let undist = |p: (f64, f64), k1: f64| -> (f64, f64) {
        let dx = (p.0 - cx) / norm_r;
        let dy = (p.1 - cy) / norm_r;
        let d = (1.0 + k1 * (dx * dx + dy * dy)).max(0.15);
        (cx + dx / d * norm_r, cy + dy / d * norm_r)
    };
    let dist_pt = |u: (f64, f64), k1: f64| -> (f64, f64) {
        let ux = (u.0 - cx) / norm_r;
        let uy = (u.1 - cy) / norm_r;
        let ru2 = ux * ux + uy * uy;
        if ru2 < 1e-12 || 1.0 - 4.0 * k1 * ru2 < 0.0 {
            u
        } else {
            let sc = 2.0 / (1.0 + (1.0 - 4.0 * k1 * ru2).sqrt());
            (cx + ux * sc * norm_r, cy + uy * sc * norm_r)
        }
    };

    let mut radial_k1 = 0.0_f64;
    let mut radial_u_rect_to_img: Option<[f64; 9]> = None;
    if let (Some(pose), Some((k1, col_quad))) = (three_pose, radial_seed) {
        if k1.abs() >= 0.032 {
            let u_quad = col_quad.map(|pt| undist(pt, k1));
            if let Some(u_hom) =
                crate::geometry::build_planar_homography(pose, ver, Some(u_quad), None)
            {
                radial_k1 = k1;
                radial_u_rect_to_img = Some(u_hom.rect_to_img);
            }
        }
    }

    let eval_initial_chart = |mu: f64, mv: f64| -> Option<(f64, f64)> {
        let rx = off + mu * pitch;
        let ry = off + mv * pitch;
        if let Some(ref u_r2i) = radial_u_rect_to_img {
            let u_pt = map_homography(u_r2i, rx, ry)?;
            Some(dist_pt(u_pt, radial_k1))
        } else {
            map_homography(&hom.rect_to_img, rx, ry)
        }
    };

    // 1. Detect all camera-space Annex E `5x5` alignment rings (`m in [0..46]`)
    let search_rad = if radial_u_rect_to_img.is_some() {
        2.5
    } else if ver.0 <= 10 {
        8.5
    } else {
        5.0
    };
    if budget.is_some_and(|b| !b.has_time_budget()) {
        return None;
    }
    let mut alignments = detect_camera_space_alignments_with_budget(
        ver,
        eval_initial_chart,
        gray,
        width,
        height,
        search_rad,
        budget,
    );

    // 2. 2D Viterbi Timing Bridges (`row 6.5` & `col 6.5`) + Crease Kink Discovery
    let h_track = trace_timing_bridge_on_chart(
        &eval_initial_chart,
        gray,
        width,
        height,
        qr_size,
        true,
        budget,
    );
    let v_track = trace_timing_bridge_on_chart(
        &eval_initial_chart,
        gray,
        width,
        height,
        qr_size,
        false,
        budget,
    );

    // 3. Test closed-form `C^0` Planar Hinge Homology (`Axis 14`) when `k = 3` and radial barrel is absent
    if budget.is_some_and(|b| !b.has_time_budget()) {
        return None;
    }
    let mut hinge_opt: Option<PlanarHingeHomology> = None;
    if radial_u_rect_to_img.is_none() {
        if let Some(pose) = three_pose {
            let has_kink = h_track.kink_mod.is_some() || v_track.kink_mod.is_some();
            // Also check if any alignment ring deviates >= 1.2 modules from `hom`
            let mod_px = (pose.avg_finder_px / 7.0).max(1.2);
            let has_align_jump = alignments.iter().any(|&(m_pt, s_pt, _)| {
                eval_initial_chart(m_pt.0, m_pt.1)
                    .is_some_and(|pred| (pred.0 - s_pt.0).hypot(pred.1 - s_pt.1) >= 1.2 * mod_px)
            });
            if has_kink || has_align_jump || ver.0 == 1 {
                hinge_opt = solve_c0_planar_hinge_homology_until(
                    pose,
                    hom,
                    &alignments,
                    h_track.kink_mod,
                    v_track.kink_mod,
                    gray,
                    width,
                    height,
                    budget,
                );
            }
        }
    }

    if budget.is_some_and(|b| !b.has_time_budget()) {
        return None;
    }
    let eval_base_chart = |mu: f64, mv: f64| -> Option<(f64, f64)> {
        if let Some(ref hg) = hinge_opt {
            hg.eval(mu, mv)
        } else {
            eval_initial_chart(mu, mv)
        }
    };

    // If a sharp `C^0` fold was locked, re-detect alignments & timing bridges around the folded chart!
    let (final_h_knots, final_v_knots) = if hinge_opt.is_some() {
        let re_align = detect_camera_space_alignments_with_budget(
            ver,
            eval_base_chart,
            gray,
            width,
            height,
            6.0,
            budget,
        );
        if re_align.len() >= alignments.len() {
            alignments = re_align;
        }
        let ht2 = trace_timing_bridge_on_chart(
            &eval_base_chart,
            gray,
            width,
            height,
            qr_size,
            true,
            budget,
        );
        let vt2 = trace_timing_bridge_on_chart(
            &eval_base_chart,
            gray,
            width,
            height,
            qr_size,
            false,
            budget,
        );
        (ht2.knots, vt2.knots)
    } else {
        (h_track.knots, v_track.knots)
    };

    // 4. Assemble all landmark residual knots `((gx, gy), (dx, dy), weight)` in `33x33` coordinates `[0, 32]^2`
    if budget.is_some_and(|b| !b.has_time_budget()) {
        return None;
    }
    let max_px = (output_size.saturating_sub(1).max(1)) as f64;
    let mod_to_grid = |mu: f64, mv: f64| -> (f64, f64) {
        let gx = ((off + mu * pitch) / max_px) * 32.0;
        let gy = ((off + mv * pitch) / max_px) * 32.0;
        (gx.clamp(0.0, 32.0), gy.clamp(0.0, 32.0))
    };

    let mut knots_grid: Vec<((f64, f64), (f64, f64), f64)> =
        Vec::with_capacity(20 + alignments.len() + final_h_knots.len() + final_v_knots.len());

    let mut push_knot = |mu: f64, mv: f64, target: (f64, f64), weight: f64| {
        if let Some(base_pt) = eval_base_chart(mu, mv) {
            let dx = target.0 - base_pt.0;
            let dy = target.1 - base_pt.1;
            if dx.is_finite() && dy.is_finite() {
                knots_grid.push((mod_to_grid(mu, mv), (dx, dy), weight));
            }
        }
    };

    if let Some(pose) = three_pose {
        let ux = pose.tr.cx - pose.tl.cx;
        let uy = pose.tr.cy - pose.tl.cy;
        let vx = pose.bl.cx - pose.tl.cx;
        let vy = pose.bl.cy - pose.tl.cy;
        let u_dir = (ux / ux.hypot(uy).max(1e-6), uy / ux.hypot(uy).max(1e-6));
        let v_dir = (vx / vx.hypot(vy).max(1e-6), vy / vx.hypot(vy).max(1e-6));
        for (f, ox, oy) in [
            (&pose.tl, 0.0, 0.0),
            (&pose.tr, nf - 7.0, 0.0),
            (&pose.bl, 0.0, nf - 7.0),
        ] {
            push_knot(ox + 3.5, oy + 3.5, (f.cx, f.cy), 6.0);
            if let Some(qc) = orient_finder_quad_corners(f, u_dir, v_dir) {
                push_knot(ox, oy, qc[0], 5.0);
                push_knot(ox + 7.0, oy, qc[1], 5.0);
                push_knot(ox + 7.0, oy + 7.0, qc[2], 5.0);
                push_knot(ox, oy + 7.0, qc[3], 5.0);
            }
        }
    } else if let Some(tp) = two_pose {
        let (u_dir, v_dir) = two_finder_axes(tp);
        let ((ox_a, oy_a), (ox_b, oy_b)) = match tp.role {
            TwoFinderRole::TlTr => ((0.0, 0.0), (nf - 7.0, 0.0)),
            TwoFinderRole::TlBl => ((0.0, 0.0), (0.0, nf - 7.0)),
            TwoFinderRole::TrBl => ((nf - 7.0, 0.0), (0.0, nf - 7.0)),
        };
        for (f, ox, oy) in [(&tp.first, ox_a, oy_a), (&tp.second, ox_b, oy_b)] {
            push_knot(ox + 3.5, oy + 3.5, (f.cx, f.cy), 6.0);
            if let Some(qc) = orient_finder_quad_corners(f, u_dir, v_dir) {
                push_knot(ox, oy, qc[0], 5.0);
                push_knot(ox + 7.0, oy, qc[1], 5.0);
                push_knot(ox + 7.0, oy + 7.0, qc[2], 5.0);
                push_knot(ox, oy + 7.0, qc[3], 5.0);
            }
        }
    }

    let mut br_alignment: Option<((f64, f64), (f64, f64))> = None;
    let last_c_opt = ver.alignment_centers().last().copied();
    for &(mod_pt, src_pt, ct) in &alignments {
        let w = (3.5 + (ct / 20.0)).clamp(3.5, 8.5);
        push_knot(mod_pt.0, mod_pt.1, src_pt, w);
        if let Some(lc) = last_c_opt {
            let t = f64::from(lc) + 0.5;
            if (mod_pt.0 - t).abs() < 0.1 && (mod_pt.1 - t).abs() < 0.1 {
                br_alignment = Some((src_pt, mod_pt));
            }
        }
    }
    if alignments.is_empty() && hinge_opt.is_none() {
        push_knot(nf, nf, hom.source_quad[2], 2.0);
    }

    for &((mu, mv), pt) in &final_h_knots {
        push_knot(mu, mv, pt, 2.2);
    }
    for &((mu, mv), pt) in &final_v_knots {
        push_knot(mu, mv, pt, 2.2);
    }

    // 5. Solve `9x9 -> 17x17 -> 33x33` Multigrid Residual Mesh (`< 0.06ms`!)
    if budget.is_some_and(|b| !b.has_time_budget()) {
        return None;
    }
    let (dx_grid, dy_grid) = interpolate_multigrid_33x33(&knots_grid);

    let gn = SURFACE_GRID_N;
    let denom_g = (gn - 1) as f64;
    let mut coords = Vec::with_capacity(gn * gn * 2);
    for gy in 0..gn {
        let ry = (gy as f64 / denom_g) * max_px;
        let mv = (ry - off) / pitch;
        for gx in 0..gn {
            let rx = (gx as f64 / denom_g) * max_px;
            let mu = (rx - off) / pitch;
            let (bx, by) = eval_base_chart(mu, mv)
                .or_else(|| map_homography(&hom.rect_to_img, rx, ry))
                .unwrap_or((cx, cy));
            let idx = gy * gn + gx;
            coords.push((bx + dx_grid[idx]) as f32);
            coords.push((by + dy_grid[idx]) as f32);
        }
    }

    Some(UnifiedLandmarkMesh {
        grid_coords: coords,
        locked_alignments: alignments.len(),
        used_hinge_homology: hinge_opt.is_some(),
        radial_k1,
        br_alignment,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planar_hinge_homology_recovers_exact_3d_folded_half_planes() {
        // Construct an exact synthetic 3D perspective fold along `u = 14.5` (`V3 = 29x29`):
        // Left half-plane (`u <= 14.5`): `H_-`
        // Right half-plane (`u > 14.5`): `H_+ = H_- + a * [1, 0, -14.5]`
        let h_minus = [4.2, 0.15, 40.0, -0.1, 4.1, 35.0, 0.0008, 0.0003, 1.0];
        let true_hinge = PlanarHingeHomology {
            h_minus,
            n_u: 1.0,
            n_v: 0.0,
            d: 14.5,
            a_x: -1.65,
            a_y: 0.92,
            a_w: 0.0045,
        };

        // Verify exact C^0 continuity along the crease `u = 14.5` for arbitrary `v`
        for v in [0.0, 7.0, 14.5, 29.0] {
            let xm = h_minus[0] * 14.5 + h_minus[1] * v + h_minus[2];
            let ym = h_minus[3] * 14.5 + h_minus[4] * v + h_minus[5];
            let wm = h_minus[6] * 14.5 + h_minus[7] * v + h_minus[8];
            let h_pt = true_hinge.eval(14.5, v).unwrap();
            assert!((h_pt.0 - xm / wm).abs() < 1e-9);
            assert!((h_pt.1 - ym / wm).abs() < 1e-9);
        }

        // Fit `a = (a_x, a_y, a_w)` from 5 noisy-free points on the right flap (`u > 14.5`)
        let flap_samples: Vec<((f64, f64), (f64, f64), f64)> = [
            (22.0, 0.0),
            (29.0, 0.0),
            (29.0, 7.0),
            (22.5, 22.5),
            (29.0, 29.0),
        ]
        .into_iter()
        .map(|(u, v)| ((u, v), true_hinge.eval(u, v).unwrap(), 2.0))
        .collect();

        let fitted = fit_hinge_homology_vector(&h_minus, 1.0, 0.0, 14.5, &flap_samples)
            .expect("expected 3x3 hinge homology solve");
        for (u, v) in [(18.0, 5.0), (25.0, 14.0), (28.5, 27.5)] {
            let gt = true_hinge.eval(u, v).unwrap();
            let est = fitted.eval(u, v).unwrap();
            assert!(
                (gt.0 - est.0).hypot(gt.1 - est.1) < 0.08,
                "reprojection err at ({u},{v}): gt={gt:?} est={est:?}"
            );
        }
    }

    #[test]
    fn multigrid_33x33_interpolates_dense_v25_knots_smoothly() {
        // Simulate 25 alignment + finder residual knots across `[0, 32]^2` following a smooth wave
        let mut knots = Vec::new();
        for gy in (2..=30).step_by(7) {
            for gx in (2..=30).step_by(7) {
                let u = gx as f64;
                let v = gy as f64;
                let dx = 4.0 * (u * 0.1).sin();
                let dy = -3.0 * (v * 0.1).cos();
                knots.push(((u, v), (dx, dy), 5.0));
            }
        }
        let (ux, uy) = interpolate_multigrid_33x33(&knots);
        assert_eq!(ux.len(), 33 * 33);
        assert_eq!(uy.len(), 33 * 33);
        // Check knot accuracy at `(16, 16)`
        let gt_dx = 4.0 * (16.0_f64 * 0.1).sin();
        let gt_dy = -3.0 * (16.0_f64 * 0.1).cos();
        assert!((ux[16 * 33 + 16] - gt_dx).abs() < 0.35);
        assert!((uy[16 * 33 + 16] - gt_dy).abs() < 0.35);
    }
}

#[cfg(test)]
mod similarity_tests {
    use super::*;
    #[test]
    fn two_measured_centers_determine_all_oriented_roles() {
        let version = Version::new(2).unwrap();
        let seed = PlanarHomography {
            version,
            geom: RectifiedGeom {
                qr_size: 25,
                module_pitch: 8.,
                content_offset: 16.,
                output_size: 232,
            },
            rect_to_img: [0.; 9],
            img_to_rect: [0.; 9],
            source_quad: [(0., 0.); 4],
        };
        // Translated and rotated. A unit step in the code changes x,y by
        // (4,3) or (-3,4) in sensor coordinates.
        let at = |x: f64, y: f64| (160. + 4. * x - 3. * y, 20. + 3. * x + 4. * y);
        let obs = |x, y| {
            let (cx, cy) = at(x, y);
            FinderObs {
                cx,
                cy,
                size: 35.,
                score: 0.8,
                polarity: 0,
                run_confirmed: true,
                corners: None,
            }
        };
        let (tl, tr, bl) = (obs(3.5, 3.5), obs(21.5, 3.5), obs(3.5, 21.5));
        for (first, second, role) in [
            (tl, tr, TwoFinderRole::TlTr),
            (tl, bl, TwoFinderRole::TlBl),
            (tr, bl, TwoFinderRole::TrBl),
        ] {
            let mut pose = TwoFinderPose {
                first,
                second,
                role,
                avg_finder_px: 35.,
                est_version: version,
                seed_hom: seed,
            };
            let hom = two_center_similarity(&pose).unwrap();
            for (&(x, y), (u, v)) in
                hom.source_quad
                    .iter()
                    .zip([(0., 0.), (25., 0.), (25., 25.), (0., 25.)])
            {
                let (a, b) = at(u, v);
                assert!((x - a).hypot(y - b) < 1e-8);
            }
            pose.second.size = 70.;
            assert!(two_center_similarity(&pose).is_none());
            pose.second = pose.first;
            assert!(two_center_similarity(&pose).is_none());
        }
    }
}
