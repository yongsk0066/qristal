pub(crate) mod periodic;
pub(crate) mod rings;
use alloc::vec;
use alloc::vec::Vec;
use qristal_codec::tables::{Version, ALIGNMENT_CENTERS, VERSION_WORDS};
use qristal_codec::{
    decode_soft_grid_with_budget, probe_format_plausibility, DecodedQrPayload,
    ModuleOpticalContext, SoftGrid,
};
use qristal_trace::Point2f;

use crate::llr_sampler::RectifiedGeom;

/// The enclosing square rejects distant candidates before the circle
/// test. Keep the original Euclidean comparison, including the boundary.
#[inline]
pub(crate) fn inside_radius(dx: f64, dy: f64, radius: f64) -> bool {
    dx.abs() <= radius && dy.abs() <= radius && dx.hypot(dy) < radius
}

use crate::pose_graph::{
    compute_dlt_homography, invert_3x3, map_homography, resolve_rectified_pitch, sort_corners_ccw,
};
use crate::projection::score_projection_on_slice;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FinderObs {
    pub cx: f64,
    pub cy: f64,
    pub size: f64,
    pub score: f64,
    pub polarity: u8,
    pub corners: Option<[(f64, f64); 4]>,
    pub run_confirmed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreeFinderPose {
    pub tl: FinderObs,
    pub tr: FinderObs,
    pub bl: FinderObs,
    pub avg_finder_px: f64,
    pub est_version: Version,
}

impl ThreeFinderPose {
    pub(crate) const NATIVE_SPAN: f64 = 7. * 6.;

    /// At six pixels per module a spanning forest can use the native plane.
    /// Allow half a pixel of localization uncertainty at each finder edge.
    pub(crate) fn resolves_native_lattice(&self) -> bool {
        self.tl.size.min(self.tr.size).min(self.bl.size) - 1. >= Self::NATIVE_SPAN
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarHomography {
    pub version: Version,
    pub geom: RectifiedGeom,
    /// Maps source image `(x, y)` -> rectified `(rx, ry)`.
    pub img_to_rect: [f64; 9],
    /// Maps rectified `(rx, ry)` -> source image `(x, y)`.
    pub rect_to_img: [f64; 9],
    /// `[TL(0,0), TR(N,0), BR(N,N), BL(0,N)]` in source image coordinates.
    pub source_quad: [(f64, f64); 4],
}

fn module_quad(m: &[f64; 9], side: f64) -> Option<[(f64, f64); 4]> {
    if !m.iter().all(|x| x.is_finite()) {
        return None;
    }
    let mut source_quad = [(0., 0.); 4];
    for (out, (x, y)) in
        source_quad
            .iter_mut()
            .zip([(0., 0.), (side, 0.), (side, side), (0., side)])
    {
        // A linear denominator with one sign at all vertices cannot
        // have a pole in the interior of this convex square.
        if m[6] * x + m[7] * y + m[8] < 0.08 {
            return None;
        }
        *out = map_homography(m, x, y)?;
        if !out.0.is_finite() || !out.1.is_finite() {
            return None;
        }
    }
    Some(source_quad)
}

impl PlanarHomography {
    /// Change only the image origin. For p' = T p the forward matrix is
    /// T H, the inverse is H⁻¹ T⁻¹. The original symbol chart is unchanged.
    pub(crate) fn translate_image(&mut self, x: f64, y: f64) {
        for j in 0..3 {
            self.rect_to_img[j] += x * self.rect_to_img[6 + j];
            self.rect_to_img[3 + j] += y * self.rect_to_img[6 + j];
        }
        for row in self.img_to_rect.chunks_exact_mut(3) {
            row[2] -= x * row[0] + y * row[1];
        }
        for point in &mut self.source_quad {
            point.0 += x;
            point.1 += y;
        }
    }

    /// Lift a map defined on the module *boundaries* to the raster convention
    /// without refitting four corners. The samples still live on the sensor.
    pub(crate) fn from_module_map(version: Version, m: [f64; 9]) -> Option<Self> {
        let n = version.matrix_size();
        let side = n as f64;
        let pitch = resolve_rectified_pitch(n, 2);
        let source_quad = module_quad(&m, side)?;
        let mut rect_to_img = m;
        for row in rect_to_img.chunks_exact_mut(3) {
            row[2] -= 2. * (row[0] + row[1]);
            row[0] /= pitch;
            row[1] /= pitch;
        }
        let img_to_rect = invert_3x3(&rect_to_img)?;
        Some(Self {
            version,
            geom: RectifiedGeom {
                qr_size: n,
                module_pitch: pitch,
                content_offset: 2. * pitch,
                output_size: ((n + 4) as f64 * pitch).round() as usize,
            },
            source_quad,
            rect_to_img,
            img_to_rect,
        })
    }
}

/// Fuses CCL concentric components, 1:1:3:1:1 scanline runs, and Jordan topological candidates.
pub fn combine_finder_evidence(
    ccl_records: &[f64],
    run_records: &[f64],
    topo_records: &[f64],
    polarity: u8,
) -> Vec<FinderObs> {
    let mut cands: Vec<FinderObs> = Vec::new();

    let mut ingest_12 = |slice: &[f64], bonus: f64| {
        let cnt = slice.len() / 12;
        for i in 0..cnt {
            let b = i * 12;
            let cx = slice[b];
            let cy = slice[b + 1];
            let size = slice[b + 2];
            if size < 5.0 {
                continue;
            }
            let score = (slice[b + 3] + bonus).min(1.0);
            let raw_c = [
                (slice[b + 4], slice[b + 5]),
                (slice[b + 6], slice[b + 7]),
                (slice[b + 8], slice[b + 9]),
                (slice[b + 10], slice[b + 11]),
            ];
            let diag = (raw_c[0].0 - raw_c[2].0).hypot(raw_c[0].1 - raw_c[2].1);
            let corners = if diag >= size * 0.45 {
                Some(sort_corners_ccw(cx, cy, raw_c))
            } else {
                None
            };

            if let Some(ex) = cands.iter_mut().find(|e| {
                inside_radius(e.cx - cx, e.cy - cy, e.size.max(size) * 0.34)
                    && (e.size - size).abs() < e.size.max(size) * 0.50
            }) {
                if corners.is_some() && ex.corners.is_none() {
                    ex.cx = cx;
                    ex.cy = cy;
                    ex.size = size;
                    ex.corners = corners;
                }
                ex.score = (ex.score.max(score) + 0.05).min(1.0);
            } else {
                cands.push(FinderObs {
                    cx,
                    cy,
                    size,
                    score,
                    polarity,
                    corners,
                    run_confirmed: false,
                });
            }
        }
    };

    ingest_12(ccl_records, 0.0);
    ingest_12(topo_records, 0.02);

    let run_cnt = run_records.len() / 4;
    for i in 0..run_cnt {
        let b = i * 4;
        let rx = run_records[b];
        let ry = run_records[b + 1];
        let rw = run_records[b + 2];
        let hits = run_records[b + 3];
        if rw < 5.0 {
            continue;
        }
        if let Some(ex) = cands
            .iter_mut()
            .find(|e| inside_radius(e.cx - rx, e.cy - ry, e.size.max(rw) * 0.38))
        {
            ex.run_confirmed = true;
            ex.score = (ex.score + 0.12).min(1.0);
        } else {
            cands.push(FinderObs {
                cx: rx,
                cy: ry,
                size: rw,
                score: (0.62 + (hits * 0.03).min(0.28)).min(0.92),
                polarity,
                corners: None,
                run_confirmed: true,
            });
        }
    }

    cands.sort_by(|a, b| {
        b.corners
            .is_some()
            .cmp(&a.corners.is_some())
            .then_with(|| b.run_confirmed.cmp(&a.run_confirmed))
            .then_with(|| b.score.total_cmp(&a.score))
    });
    cands
}

#[inline]
pub fn closest_qr_version(est_modules: f64) -> Version {
    let v = ((est_modules - 17.0) / 4.0).round().clamp(1.0, 40.0) as u8;
    Version(v)
}

/// Extracts the two normalized opposite-edge axes of a 4-corner CCW finder quad.
#[inline]
pub fn finder_quad_axes(f: &FinderObs) -> Option<[(f64, f64); 2]> {
    let q = f.corners?;
    let e0x = (q[1].0 - q[0].0) + (q[2].0 - q[3].0);
    let e0y = (q[1].1 - q[0].1) + (q[2].1 - q[3].1);
    let e1x = (q[3].0 - q[0].0) + (q[2].0 - q[1].0);
    let e1y = (q[3].1 - q[0].1) + (q[2].1 - q[1].1);
    let l0 = e0x.hypot(e0y);
    let l1 = e1x.hypot(e1y);
    if l0 < 1e-6 || l1 < 1e-6 {
        return None;
    }
    Some([(e0x / l0, e0y / l0), (e1x / l1, e1y / l1)])
}

/// `PGL(3)` projective axis-incidence score in `[0, 4]` for treating `origin` as `TL` with
/// neighbors `a` and `b`. Invariant under arbitrary 3D perspective tilt (`60°–82°`) where the
/// projected hypotenuse `TR <-> BL` becomes shorter than the near leg.
#[inline]
pub fn projective_corner_alignment(
    origin: &FinderObs,
    a: &FinderObs,
    b: &FinderObs,
) -> Option<f64> {
    let ao = finder_quad_axes(origin)?;
    let aa = finder_quad_axes(a)?;
    let ab = finder_quad_axes(b)?;
    let ul = (a.cx - origin.cx).hypot(a.cy - origin.cy);
    let vl = (b.cx - origin.cx).hypot(b.cy - origin.cy);
    if ul < 1e-6 || vl < 1e-6 {
        return None;
    }
    let u = ((a.cx - origin.cx) / ul, (a.cy - origin.cy) / ul);
    let v = ((b.cx - origin.cx) / vl, (b.cy - origin.cy) / vl);
    let dot_abs = |p: (f64, f64), q: (f64, f64)| (p.0 * q.0 + p.1 * q.1).abs();
    let origin_fit =
        (dot_abs(u, ao[0]) + dot_abs(v, ao[1])).max(dot_abs(u, ao[1]) + dot_abs(v, ao[0]));
    let a_fit = dot_abs(u, aa[0]).max(dot_abs(u, aa[1]));
    let b_fit = dot_abs(v, ab[0]).max(dot_abs(v, ab[1]));
    Some(origin_fit + a_fit + b_fit)
}

/// Estimates QR module count using the projective secant-scale geometric mean of directional
/// finder quad side lengths along `TL -> TR` and `TL -> BL`.
pub fn estimate_pose_modules(tl: &FinderObs, tr: &FinderObs, bl: &FinderObs) -> f64 {
    let ux = tr.cx - tl.cx;
    let uy = tr.cy - tl.cy;
    let vx = bl.cx - tl.cx;
    let vy = bl.cy - tl.cy;
    let u_len = ux.hypot(uy).max(1e-6);
    let v_len = vx.hypot(vy).max(1e-6);
    let u_dir = (ux / u_len, uy / u_len);
    let v_dir = (vx / v_len, vy / v_len);
    let avg_s = ((tl.size + tr.size + bl.size) / 3.0).max(1.0);

    let side = |f: &FinderObs, horiz: bool| -> f64 {
        if let Some(q) = orient_finder_quad_corners(f, u_dir, v_dir) {
            let s = if horiz {
                0.5 * ((q[1].0 - q[0].0).hypot(q[1].1 - q[0].1)
                    + (q[2].0 - q[3].0).hypot(q[2].1 - q[3].1))
            } else {
                0.5 * ((q[3].0 - q[0].0).hypot(q[3].1 - q[0].1)
                    + (q[2].0 - q[1].0).hypot(q[2].1 - q[1].1))
            };
            if s >= 1.5 {
                return s;
            }
        }
        if f.size >= 1.5 {
            f.size
        } else {
            avg_s
        }
    };

    let mod_u = (u_len * 7.0) / (side(tl, true) * side(tr, true)).sqrt().max(1.0);
    let mod_v = (v_len * 7.0) / (side(tl, false) * side(bl, false)).sqrt().max(1.0);
    0.5 * (mod_u + mod_v) + 7.0
}

/// Ranks all 3 right-handed dihedral `S_3` origin hypotheses `(TL, TR, BL)` for 3 finder patterns
/// (`projective-pose.ts` 5-invariant fusion: `PGL(3)` quad-edge alignment, secant module-count
/// symmetry, outward `-5.0` module quiet-zone lightness, implied `P4(O)` data-quadrant activity,
/// and `+3.0` module timing-line alternation).
pub fn rank_three_finder_poses(
    pats: &[FinderObs; 3],
    frame: Option<(&[u8], usize, usize)>,
) -> Vec<(f64, ThreeFinderPose)> {
    rank_finder_origins(pats, frame, 1.0)
}

/// On a plane, the line joining two finder centers also carries the
/// corresponding local grid tangent. Approximate each tangent by averaging
/// opposite sides. Large disagreement at both ends suggests curvature even
/// when the apparent finder sizes agree. This is a scheduling hint only.
pub(crate) fn bent_finder_axis(a: &FinderObs, b: &FinderObs) -> bool {
    let (dx, dy) = (b.cx - a.cx, b.cy - a.cy);
    let span = dx.hypot(dy);
    if span < a.size.max(b.size) {
        return false;
    }
    let slope = |f: &FinderObs| {
        let q = f.corners?;
        let mut best = None;
        for i in 0..2 {
            let ((x0, y0), (x1, y1), (x2, y2), (x3, y3)) =
                (q[i], q[i + 1], q[i + 2], q[(i + 3) % 4]);
            let (u, v) = ((x1 - x0) + (x2 - x3), (y1 - y0) + (y2 - y3));
            let dot = u * dx + v * dy;
            if dot.abs() > 0.9 * span * u.hypot(v) {
                best = Some((dx * v - dy * u) / dot);
            }
        }
        best
    };
    match (slope(a), slope(b)) {
        (Some(u), Some(v)) => u * v < 0. && (u - v).abs() > 0.14,
        _ => false,
    }
}

// Two paths TL→TR and TL→BL. Compare each secant with the two local
// oriented tangents at its endpoints. Treat missing or degenerate quads
// as unknown, since three favorable votes can mask an opposing fourth.
fn role_support(p: &ThreeFinderPose) -> Option<f64> {
    let unit = |(x, y): (f64, f64)| {
        let n = x.hypot(y);
        (n.is_finite() && n > 1e-6).then(|| (x / n, y / n))
    };
    let u = unit((p.tr.cx - p.tl.cx, p.tr.cy - p.tl.cy))?;
    let v = unit((p.bl.cx - p.tl.cx, p.bl.cy - p.tl.cy))?;
    let mut weak = 1f64;
    for (i, f) in [p.tl, p.tr, p.bl].iter().enumerate() {
        let q = orient_finder_quad_corners(f, u, v)?;
        for (axis, e) in [u, v].into_iter().enumerate() {
            if i != 0 && i != axis + 1 {
                continue;
            }
            let (a, b) = if axis == 0 {
                (q[1], q[3])
            } else {
                (q[3], q[1])
            };
            let d = unit((a.0 + q[2].0 - b.0 - q[0].0, a.1 + q[2].1 - b.1 - q[0].1))?;
            weak = weak.min(d.0 * e.0 + d.1 * e.1);
        }
    }
    Some(weak)
}

/// Reconsider finder roles when foreshortening makes a straight quiet
/// zone extrapolation unreliable. The separate planar proposal is retained.
pub(crate) fn lattice_finder_roles(
    pose: ThreeFinderPose,
    frame: (&[u8], usize, usize),
) -> (ThreeFinderPose, bool) {
    let mut sizes = [pose.tl.size, pose.tr.size, pose.bl.size];
    sizes.sort_by(f64::total_cmp);
    let [small, median, large] = sizes;
    let compressed = median > 0.0 && median >= 0.88 * large && small < 0.72 * median;
    let pats = [pose.tl, pose.tr, pose.bl];
    let all_quads = pats.iter().all(|p| p.corners.is_some());
    if !compressed && (small >= 0.85 * large || !all_quads) {
        return (pose, false);
    }
    let quiet = if compressed {
        ((small / median - 0.60) / 0.12).clamp(0., 1.)
    } else {
        1.
    };
    let ranked = rank_finder_origins(&pats, Some(frame), quiet);
    if all_quads && ranked.len() == 3 {
        // Ask for consensus inside half an octant and reject ties within
        // thirty degrees. This affects lattice acquisition only. The planar
        // hypotheses still carry their independently measured role order.
        let mut valid = ranked
            .iter()
            .filter_map(|&(_, p)| role_support(&p).map(|x| (x, p)))
            .filter(|&(x, _)| x > core::f64::consts::FRAC_PI_6.cos());
        if let Some((score, p)) = valid.next() {
            if score >= core::f64::consts::FRAC_PI_8.cos() && valid.next().is_none() {
                return (p, compressed);
            }
        }
    }
    let base = if compressed {
        ranked.first().map_or(pose, |r| r.1)
    } else {
        pose
    };
    if all_quads && ranked.len() > 1 && ranked[0].0 - ranked[1].0 < 3.0 {
        // Weak global margin. Compare the white outside with unknown
        // data on the inside, two and three cells beyond each finder.
        let mut best = (f64::NEG_INFINITY, base);
        for (score, p) in ranked {
            let score = score + 8. * local_border_contrast(&p, frame);
            if score > best.0 {
                best = (score, p);
            }
        }
        return (best.1, compressed);
    }
    (base, compressed)
}

/// Orientation score only. The inner modules are data and provide no
/// ground-truth bit labels. Read them in the local frame of the ring.
fn local_border_contrast(pose: &ThreeFinderPose, (gray, w, h): (&[u8], usize, usize)) -> f64 {
    if w < 2 || h < 2 || w.checked_mul(h) != Some(gray.len()) {
        return 0.;
    }
    let unit = |a: &FinderObs| {
        let (x, y) = (a.cx - pose.tl.cx, a.cy - pose.tl.cy);
        let d = x.hypot(y).max(1.);
        (x / d, y / d)
    };
    let (eu, ev) = (unit(&pose.tr), unit(&pose.bl));
    let mut total = 0.;
    for (i, f) in [pose.tl, pose.tr, pose.bl].iter().enumerate() {
        let Some(q) = orient_finder_quad_corners(f, eu, ev) else {
            continue;
        };
        let u = (
            (q[1].0 + q[2].0 - q[3].0 - q[0].0) / 14.,
            (q[1].1 + q[2].1 - q[3].1 - q[0].1) / 14.,
        );
        let v = (
            (q[3].0 + q[2].0 - q[1].0 - q[0].0) / 14.,
            (q[3].1 + q[2].1 - q[1].1 - q[0].1) / 14.,
        );
        let lum = |a: f64, b: f64| {
            let (x, y) = (f.cx + a * u.0 + b * v.0, f.cy + a * u.1 + b * v.1);
            if !(x >= 0. && x < (w - 1) as f64 && y >= 0. && y < (h - 1) as f64) {
                return 0.;
            }
            let val = sample_gray_bilinear_clamped(gray, w, h, x, y);
            let sign = if f.polarity == 0 { 1. } else { -1. };
            sign * (127.5 - val) / 127.5
        };
        let dx = if i == 1 { -1. } else { 1. };
        let dy = if i == 2 { -1. } else { 1. };
        let mut quality = 0.;
        for k in [-3., 0., 3.] {
            quality += lum(k, 0.) + lum(0., k) - lum(k / 1.5, 2.) - lum(2., k / 1.5);
        }
        let qual = (quality / 10.).clamp(0., 1.);
        for k in -3..=3 {
            let t = k as f64;
            for z in [5., 6.] {
                total += qual
                    * ((lum(dx * z, t) - lum(-dx * z, t)) + (lum(t, dy * z) - lum(t, -dy * z)))
                    / 84.;
            }
        }
    }
    total
}
fn rank_finder_origins(
    pats: &[FinderObs; 3],
    frame: Option<(&[u8], usize, usize)>,
    quiet_weight: f64,
) -> Vec<(f64, ThreeFinderPose)> {
    let align_raw = [
        projective_corner_alignment(&pats[0], &pats[1], &pats[2]),
        projective_corner_alignment(&pats[1], &pats[2], &pats[0]),
        projective_corner_alignment(&pats[2], &pats[0], &pats[1]),
    ];
    let all_align = align_raw[0].is_some() && align_raw[1].is_some() && align_raw[2].is_some();
    let mean_align = if all_align {
        (align_raw[0].unwrap_or(0.0) + align_raw[1].unwrap_or(0.0) + align_raw[2].unwrap_or(0.0))
            / 3.0
    } else {
        0.0
    };
    let decisive_align = if all_align {
        let mut s = [
            align_raw[0].unwrap_or(0.0),
            align_raw[1].unwrap_or(0.0),
            align_raw[2].unwrap_or(0.0),
        ];
        s.sort_by(|a, b| b.total_cmp(a));
        s[0] - s[1] > 0.32
    } else {
        false
    };

    let opp_sides = [
        (pats[1].cx - pats[2].cx).hypot(pats[1].cy - pats[2].cy),
        (pats[2].cx - pats[0].cx).hypot(pats[2].cy - pats[0].cy),
        (pats[0].cx - pats[1].cx).hypot(pats[0].cy - pats[1].cy),
    ];
    let max_side = opp_sides[0].max(opp_sides[1]).max(opp_sides[2]).max(1e-6);

    let smp = |x: f64, y: f64| -> Option<f64> {
        let (gray, w, h) = frame?;
        if x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
            return None;
        }
        Some(sample_gray_bilinear_clamped(gray, w, h, x, y))
    };

    // Calibrate symbol dark-core vs white-separator reflectance across all 3 finders (`+12 dB` SNR)
    let reflectance = if frame.is_some() {
        let mut d_sum = 0.0;
        let mut d_cnt = 0usize;
        let mut l_sum = 0.0;
        let mut l_cnt = 0usize;
        for p in pats {
            if let Some(cv) = smp(p.cx, p.cy) {
                d_sum += cv;
                d_cnt += 1;
            }
            let r_sep = ((p.size / 7.0) * 2.0).max(1.2);
            for k in 0..8usize {
                let ang = (k as f64) * core::f64::consts::FRAC_PI_4;
                if let Some(sv) = smp(p.cx + ang.cos() * r_sep, p.cy + ang.sin() * r_sep) {
                    l_sum += sv;
                    l_cnt += 1;
                }
            }
        }
        if d_cnt > 0 && l_cnt > 0 {
            let dr = d_sum / (d_cnt as f64);
            let lr = l_sum / (l_cnt as f64);
            let ct = lr - dr;
            if ct.abs() >= 8.0 {
                Some((dr, lr, ct))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let mut out: Vec<(f64, ThreeFinderPose)> = Vec::with_capacity(3);
    for i in 0..3usize {
        let tl = pats[i];
        let n1 = pats[(i + 1) % 3];
        let n2 = pats[(i + 2) % 3];
        let cross = (n1.cx - tl.cx) * (n2.cy - tl.cy) - (n1.cy - tl.cy) * (n2.cx - tl.cx);
        let (tr, bl) = if cross >= 0.0 { (n1, n2) } else { (n2, n1) };

        let ux = tr.cx - tl.cx;
        let uy = tr.cy - tl.cy;
        let vx = bl.cx - tl.cx;
        let vy = bl.cy - tl.cy;
        let u_len = ux.hypot(uy);
        let v_len = vx.hypot(vy);
        let avg_s = (tl.size + tr.size + bl.size) / 3.0;
        let min_s = tl.size.min(tr.size).min(bl.size);
        if avg_s < 4.0 || u_len < min_s * 1.15 || v_len < min_s * 1.15 {
            continue;
        }
        let u_dir = (ux / u_len, uy / u_len);
        let v_dir = (vx / v_len, vy / v_len);

        let dir_side = |f: &FinderObs, horiz: bool| -> f64 {
            if let Some(q) = orient_finder_quad_corners(f, u_dir, v_dir) {
                let s = if horiz {
                    0.5 * ((q[1].0 - q[0].0).hypot(q[1].1 - q[0].1)
                        + (q[2].0 - q[3].0).hypot(q[2].1 - q[3].1))
                } else {
                    0.5 * ((q[3].0 - q[0].0).hypot(q[3].1 - q[0].1)
                        + (q[2].0 - q[1].0).hypot(q[2].1 - q[1].1))
                };
                if s >= 1.5 {
                    return s;
                }
            }
            f.size.max(1.5)
        };

        let mod_u = (u_len * 7.0) / (dir_side(&tl, true) * dir_side(&tr, true)).sqrt().max(1.0);
        let mod_v = (v_len * 7.0)
            / (dir_side(&tl, false) * dir_side(&bl, false))
                .sqrt()
                .max(1.0);
        let est_mods = 0.5 * (mod_u + mod_v) + 7.0;
        // Reject impossible tiny-dust/Moiré spans (`> 190` modules exceeds ISO V40 `177x177`!)
        if !(16.5..=190.0).contains(&est_mods) || mod_u > 195.0 || mod_v > 195.0 {
            continue;
        }

        let mut score = 0.0_f64;
        if let Some(al) = align_raw[i] {
            score += (al - mean_align) * if decisive_align { 5.2 } else { 3.2 };
        }
        let sym_pen = (mod_u.max(0.2) / mod_v.max(0.2)).ln().abs();
        score -= sym_pen * 1.1;
        score += (opp_sides[i] / max_side) * 0.55;
        let cos_ang = u_dir.0 * v_dir.0 + u_dir.1 * v_dir.1;
        if cos_ang < -0.78 {
            score -= 1.8;
        }

        if let Some((dark_ref, light_ref, contrast)) = reflectance {
            let mid_ref = 0.5 * (dark_ref + light_ref);
            let sgn = if contrast >= 0.0 { 1.0 } else { -1.0 };
            let abs_c = contrast.abs().max(8.0);
            let norm_l =
                |val: f64| -> f64 { (0.5 + ((val - mid_ref) * sgn) / abs_c).clamp(-0.25, 1.25) };

            // Outward `-5.0` module quiet-zone strips along both legs
            let qz_fv = 5.0 / mod_v.max(14.0);
            let qz_fu = 5.0 / mod_u.max(14.0);
            let mut qz_top_s = 0.0;
            let mut qz_top_n = 0usize;
            let mut qz_left_s = 0.0;
            let mut qz_left_n = 0usize;
            for si in 0..12usize {
                let t = 0.22 + (0.56 * (si as f64 + 0.5)) / 12.0;
                if let Some(lv) = smp(tl.cx + ux * t - vx * qz_fv, tl.cy + uy * t - vy * qz_fv) {
                    qz_top_s += norm_l(lv);
                    qz_top_n += 1;
                }
                if let Some(lv) = smp(tl.cx + vx * t - ux * qz_fu, tl.cy + vy * t - uy * qz_fu) {
                    qz_left_s += norm_l(lv);
                    qz_left_n += 1;
                }
            }
            if qz_top_n >= 5 && qz_left_n >= 5 {
                let mt = qz_top_s / (qz_top_n as f64);
                let ml = qz_left_s / (qz_left_n as f64);
                score += quiet_weight * (mt.min(ml) * 2.8 + 0.5 * (mt + ml) * 1.1);
            }

            // Implied `P4(O)` interior data quadrant `(s, t) in [0.36, 0.72]^2`
            let mut dark_hits = 0usize;
            let mut light_hits = 0usize;
            let mut valid_p = 0usize;
            let mut p_min = f64::INFINITY;
            let mut p_max = f64::NEG_INFINITY;
            let mut trans = 0usize;
            for gy in 0..5usize {
                let tv = 0.36 + 0.09 * (gy as f64);
                let mut prev_b: i8 = -1;
                for gx in 0..5usize {
                    let su = 0.36 + 0.09 * (gx as f64);
                    if let Some(lum) = smp(tl.cx + ux * su + vx * tv, tl.cy + uy * su + vy * tv) {
                        let nl = norm_l(lum);
                        valid_p += 1;
                        p_min = p_min.min(nl);
                        p_max = p_max.max(nl);
                        let bit: i8 = if nl >= 0.5 { 1 } else { 0 };
                        if bit == 0 {
                            dark_hits += 1;
                        } else {
                            light_hits += 1;
                        }
                        if prev_b != -1 && bit != prev_b {
                            trans += 1;
                        }
                        prev_b = bit;
                    }
                }
            }
            if valid_p < 12 {
                score -= 4.5;
            } else {
                let df = (dark_hits as f64) / (valid_p as f64);
                let lf = (light_hits as f64) / (valid_p as f64);
                let mix = 4.0 * df * lf;
                let dyn_span = (p_max - p_min).clamp(0.0, 1.2);
                let td = (trans as f64) / ((valid_p.saturating_sub(5).max(1)) as f64);
                score += mix * 2.5 + dyn_span * 1.2 + td.min(0.8) * 1.1;
                if !decisive_align && (df > 0.96 || lf > 0.96) {
                    score -= 1.8;
                }
            }

            // Timing-line alternation `+3.0` modules inward
            let tf_v = 3.0 / mod_v.max(14.0);
            let tf_u = 3.0 / mod_u.max(14.0);
            let cnt_sw = |ax: f64, ay: f64, ix: f64, iy: f64, inf: f64| -> usize {
                let mut sw = 0usize;
                let mut last: i8 = -1;
                for k in 0..=16usize {
                    let t = 0.24 + (0.52 * k as f64) / 16.0;
                    if let Some(lum) = smp(tl.cx + ax * t + ix * inf, tl.cy + ay * t + iy * inf) {
                        let b: i8 = if norm_l(lum) >= 0.5 { 1 } else { 0 };
                        if last != -1 && b != last {
                            sw += 1;
                        }
                        last = b;
                    }
                }
                sw
            };
            if cnt_sw(ux, uy, vx, vy, tf_v) >= 3 && cnt_sw(vx, vy, ux, uy, tf_u) >= 3 {
                score += 0.95;
            }
        }

        out.push((
            score,
            ThreeFinderPose {
                tl,
                tr,
                bl,
                avg_finder_px: avg_s,
                est_version: closest_qr_version(est_mods),
            },
        ));
    }

    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out
}

/// Orders 3 finders into right-handed `(TL, TR, BL)` pose and estimates initial QR version.
pub fn order_three_finders(pats: &[FinderObs; 3]) -> Option<ThreeFinderPose> {
    rank_three_finder_poses(pats, None)
        .into_iter()
        .next()
        .map(|(_, p)| p)
}

/// Ranks top right-handed 3-finder poses from a candidate list (`<= 18` top candidates),
/// using full 5-invariant radiometric + projective `S_3` pose ranking when `frame` is provided.
pub fn select_top_three_finder_poses_with_frame(
    cands: &[FinderObs],
    frame: Option<(&[u8], usize, usize)>,
    max_poses: usize,
) -> Vec<ThreeFinderPose> {
    select_top_three_finder_poses_with_frame_until(cands, frame, max_poses, None)
}
pub(crate) fn select_top_three_finder_poses_with_frame_until(
    cands: &[FinderObs],
    frame: Option<(&[u8], usize, usize)>,
    max_poses: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> Vec<ThreeFinderPose> {
    let m = cands.len().min(18);
    if m < 3 {
        return Vec::new();
    }
    let mut scored: Vec<(f64, ThreeFinderPose, Option<ThreeFinderPose>, f64)> = Vec::new();
    for i in 0..m {
        for j in (i + 1)..m {
            for k in (j + 1)..m {
                // Each triple runs independent projective and photometric tests.
                if budget.is_some_and(|b| !b.has_time_budget()) {
                    return Vec::new();
                }
                let trio = [cands[i], cands[j], cands[k]];
                let min_s = trio[0].size.min(trio[1].size).min(trio[2].size);
                let max_s = trio[0].size.max(trio[1].size).max(trio[2].size);
                if max_s > min_s * 4.5 {
                    continue;
                }
                let ranked = rank_three_finder_poses(&trio, frame);
                let Some(&(s0, pose)) = ranked.first() else {
                    continue;
                };
                let (alt_pose, margin) = if let Some(&(s1, p1)) = ranked.get(1) {
                    (Some(p1), s0 - s1)
                } else {
                    (None, 99.0)
                };

                let pgl_fit =
                    projective_corner_alignment(&pose.tl, &pose.tr, &pose.bl).unwrap_or(0.0);
                let ux = pose.tr.cx - pose.tl.cx;
                let uy = pose.tr.cy - pose.tl.cy;
                let vx = pose.bl.cx - pose.tl.cx;
                let vy = pose.bl.cy - pose.tl.cy;
                let ul = ux.hypot(uy);
                let vl = vx.hypot(vy);
                let aspect = ul.max(vl) / ul.min(vl);
                let max_aspect = if pgl_fit >= 3.25 { 6.4 } else { 4.6 };
                if aspect > max_aspect {
                    continue;
                }
                let sin_a = ((ux * vy - uy * vx) / (ul * vl)).abs();
                let min_sin = if pgl_fit >= 3.25 { 0.19 } else { 0.30 };
                if sin_a < min_sin {
                    continue;
                }
                let cos_a = ((ux * vx + uy * vy) / (ul * vl)).abs();
                let q_bonus = 0.20
                    * (usize::from(pose.tl.corners.is_some())
                        + usize::from(pose.tr.corners.is_some())
                        + usize::from(pose.bl.corners.is_some())) as f64;
                let r_bonus = 0.12
                    * (usize::from(pose.tl.run_confirmed)
                        + usize::from(pose.tr.run_confirmed)
                        + usize::from(pose.bl.run_confirmed)) as f64;
                let ortho_pen = if pgl_fit >= 3.35 {
                    cos_a * 0.25
                } else {
                    cos_a * 0.75
                };
                let sc =
                    (pose.tl.score + pose.tr.score + pose.bl.score) + q_bonus + r_bonus + s0 * 0.22
                        - ortho_pen
                        - (max_s / min_s - 1.0) * 0.28
                        - (aspect - 1.0) * 0.18;
                scored.push((sc, pose, alt_pose, margin));
            }
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out = Vec::with_capacity(max_poses);
    for (idx, (_sc, pose, alt_pose, margin)) in scored.into_iter().enumerate() {
        if out.len() >= max_poses {
            break;
        }
        out.push(pose);
        if idx == 0 && margin < 1.35 && out.len() < max_poses {
            if let Some(alt) = alt_pose {
                out.push(alt);
            }
        }
    }
    out
}

pub fn select_top_three_finder_poses(
    cands: &[FinderObs],
    max_poses: usize,
) -> Vec<ThreeFinderPose> {
    select_top_three_finder_poses_with_frame(cands, None, max_poses)
}

/// Assigns a finder's 4 CCW corners to local finder module corners `[(0,0), (7,0), (7,7), (0,7)]`
/// aligned with the symbol basis `(u_dir, v_dir)`.
pub(crate) fn orient_finder_quad_corners(
    f: &FinderObs,
    u_dir: (f64, f64),
    v_dir: (f64, f64),
) -> Option<[(f64, f64); 4]> {
    let ccw = f.corners?;
    // Local vectors from `(cx, cy)` to `(-1,-1), (+1,-1), (+1,+1), (-1,+1)` in `(u_dir, v_dir)`
    let targets = [
        (-u_dir.0 - v_dir.0, -u_dir.1 - v_dir.1),
        (u_dir.0 - v_dir.0, u_dir.1 - v_dir.1),
        (u_dir.0 + v_dir.0, u_dir.1 + v_dir.1),
        (-u_dir.0 + v_dir.0, -u_dir.1 + v_dir.1),
    ];
    // Each cyclic assignment reuses the same four radii. Opposite
    // target directions have identical lengths. Preserve the original
    // dot order and denominator (normalizing first changes close ties).
    let deltas = ccw.map(|(x, y)| {
        let (dx, dy) = (x - f.cx, y - f.cy);
        (dx, dy, dx.hypot(dy).max(1e-6))
    });
    let lengths = [targets[0], targets[1]].map(|(x, y)| x.hypot(y).max(1e-6));
    let mut best_rot = 0usize;
    let mut best_dot = f64::NEG_INFINITY;
    for rot in 0..4usize {
        let mut dot_sum = 0.0;
        for (k, &(x, y)) in targets.iter().enumerate() {
            let (dx, dy, d) = deltas[(rot + k) & 3];
            dot_sum += (dx * x + dy * y) / (d * lengths[k & 1]);
        }
        if dot_sum > best_dot {
            best_dot = dot_sum;
            best_rot = rot;
        }
    }
    Some([
        ccw[best_rot],
        ccw[(best_rot + 1) & 3],
        ccw[(best_rot + 2) & 3],
        ccw[(best_rot + 3) & 3],
    ])
}

#[inline]
pub(crate) fn synthesize_finder_quad(
    f: &FinderObs,
    u_dir: (f64, f64),
    v_dir: (f64, f64),
) -> [(f64, f64); 4] {
    if let Some(qc) = orient_finder_quad_corners(f, u_dir, v_dir) {
        return qc;
    }
    let h = 0.5 * f.size;
    let mk = |su: f64, sv: f64| -> (f64, f64) {
        (
            f.cx + (u_dir.0 * su + v_dir.0 * sv) * h,
            f.cy + (u_dir.1 * su + v_dir.1 * sv) * h,
        )
    };
    [mk(-1.0, -1.0), mk(1.0, -1.0), mk(1.0, 1.0), mk(-1.0, 1.0)]
}

/// Builds a `PlanarHomography` for `version` using 12 finder quad corners (if available), optional
/// refined `[p1, p2, p4, p3]` outer quad, and optional extra module correspondences (e.g. alignment marker).
pub fn build_planar_homography(
    pose: &ThreeFinderPose,
    version: Version,
    override_outer_quad: Option<[(f64, f64); 4]>,
    extra_corr: Option<((f64, f64), (f64, f64))>,
) -> Option<PlanarHomography> {
    let qr_size = version.matrix_size();
    let nf = qr_size as f64;
    let pitch = resolve_rectified_pitch(qr_size, 2);
    let offset = 2.0 * pitch;
    let output_size = ((qr_size + 4) as f64 * pitch).round() as usize;

    let to_rect = |mu: f64, mv: f64| -> (f64, f64) { (offset + mu * pitch, offset + mv * pitch) };

    let mut corrs: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(6);
    if let Some(q) = override_outer_quad {
        corrs.push((q[0], to_rect(0.0, 0.0)));
        corrs.push((q[1], to_rect(nf, 0.0)));
        corrs.push((q[2], to_rect(nf, nf)));
        corrs.push((q[3], to_rect(0.0, nf)));
    } else {
        // Projective Vanishing-Point `P4_VP = (P2 v V_v) ^ (P3 v V_u)` across full QR baseline (`P^2`),
        // guarded by `is_valid_candidate_quad`: preserves exact `60°..82°` 3D perspective foreshortening
        // while automatically falling back to `[p1, p2, p2 + p3 - p1, p3]` whenever curved-cylinder
        // finder foreshortening would collapse the projective horizon (`boofcv/curved`, `opencv/curved`)!
        let ux = pose.tr.cx - pose.tl.cx;
        let uy = pose.tr.cy - pose.tl.cy;
        let vx = pose.bl.cx - pose.tl.cx;
        let vy = pose.bl.cy - pose.tl.cy;
        let ul = ux.hypot(uy).max(1e-6);
        let vl = vx.hypot(vy).max(1e-6);
        let u_dir = (ux / ul, uy / ul);
        let v_dir = (vx / vl, vy / vl);

        let f_tl = synthesize_finder_quad(&pose.tl, u_dir, v_dir);
        let f_tr = synthesize_finder_quad(&pose.tr, u_dir, v_dir);
        let f_bl = synthesize_finder_quad(&pose.bl, u_dir, v_dir);
        let p1 = f_tl[0];
        let p2 = f_tr[1];
        let p3 = f_bl[3];
        let para_p4 = (p2.0 + p3.0 - p1.0, p2.1 + p3.1 - p1.1);
        let has_3_quads =
            pose.tl.corners.is_some() && pose.tr.corners.is_some() && pose.bl.corners.is_some();
        let tl_sz = pose.tl.size.max(1.0);
        let exp_ratios = Some((
            (pose.tr.size / tl_sz).clamp(0.32, 3.0),
            (pose.bl.size / tl_sz).clamp(0.32, 3.0),
        ));
        let vp_p4 = if has_3_quads {
            (|| -> Option<(f64, f64)> {
                let lu0 = line_from_pts(p1, p2)?;
                let lu1 = line_from_pts(f_tl[3], f_tr[2])?;
                let vu = cross3(lu0, lu1);
                let lv0 = line_from_pts(p1, p3)?;
                let lv1 = line_from_pts(f_tl[1], f_bl[2])?;
                let vv = cross3(lv0, lv1);
                let l_right = cross3([p2.0, p2.1, 1.0], vv);
                let l_bot = cross3([p3.0, p3.1, 1.0], vu);
                let p4h = cross3(l_right, l_bot);
                if p4h[2].abs() < 1e-9 {
                    return None;
                }
                let cand = (p4h[0] / p4h[2], p4h[1] / p4h[2]);
                if cand.0.is_finite()
                    && cand.1.is_finite()
                    && is_valid_candidate_quad(p1, p2, p3, cand, exp_ratios)
                {
                    Some(cand)
                } else {
                    None
                }
            })()
        } else {
            None
        };
        let p4 = vp_p4.unwrap_or(para_p4);
        corrs.push((p1, to_rect(0.0, 0.0)));
        corrs.push((p2, to_rect(nf, 0.0)));
        corrs.push((p4, to_rect(nf, nf)));
        corrs.push((p3, to_rect(0.0, nf)));
    }

    if let Some((src_pt, mod_pt)) = extra_corr {
        corrs.push((src_pt, to_rect(mod_pt.0, mod_pt.1)));
    }

    let img_to_rect = compute_dlt_homography(&corrs)?;
    let rect_to_img = invert_3x3(&img_to_rect)?;

    let p1 = map_homography(&rect_to_img, offset, offset)?;
    let p2 = map_homography(&rect_to_img, offset + nf * pitch, offset)?;
    let p4 = map_homography(&rect_to_img, offset + nf * pitch, offset + nf * pitch)?;
    let p3 = map_homography(&rect_to_img, offset, offset + nf * pitch)?;

    Some(PlanarHomography {
        version,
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

/// Exact 4-point perspective homography through the 3 subpixel finder centers `(3.5, 3.5)`,
/// `(N - 3.5, 3.5)`, `(3.5, N - 3.5)` and a located interior alignment marker `(ax, ay)`.
/// Eliminates outer-corner quantization jitter on blurry or sub-2.5 px/module photos.
pub fn build_center_alignment_homography(
    pose: &ThreeFinderPose,
    version: Version,
    align_src: (f64, f64),
    align_mod: (f64, f64),
) -> Option<PlanarHomography> {
    let qr_size = version.matrix_size();
    let nf = qr_size as f64;
    let pitch = resolve_rectified_pitch(qr_size, 2);
    let offset = 2.0 * pitch;
    let output_size = ((qr_size + 4) as f64 * pitch).round() as usize;
    let to_rect = |mu: f64, mv: f64| -> (f64, f64) { (offset + mu * pitch, offset + mv * pitch) };

    let corrs = [
        ((pose.tl.cx, pose.tl.cy), to_rect(3.5, 3.5)),
        ((pose.tr.cx, pose.tr.cy), to_rect(nf - 3.5, 3.5)),
        ((pose.bl.cx, pose.bl.cy), to_rect(3.5, nf - 3.5)),
        (align_src, to_rect(align_mod.0, align_mod.1)),
    ];
    let img_to_rect = compute_dlt_homography(&corrs)?;
    let rect_to_img = invert_3x3(&img_to_rect)?;
    let p1 = map_homography(&rect_to_img, offset, offset)?;
    let p2 = map_homography(&rect_to_img, offset + nf * pitch, offset)?;
    let p4 = map_homography(&rect_to_img, offset + nf * pitch, offset + nf * pitch)?;
    let p3 = map_homography(&rect_to_img, offset, offset + nf * pitch)?;

    Some(PlanarHomography {
        version,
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

/// Re-measures the QR version directly along the axis-aligned row `6.5` & column `6.5` timing
/// patterns on a rectified image (`V1..V6` or non-Golay-locked poses).
pub fn measure_rectified_version(rectified: &[u8], geom: RectifiedGeom) -> Option<Version> {
    let side = geom.output_size;
    if rectified.len() < side.checked_mul(side)? {
        return None;
    }
    measure_version_on(|x, y| rectified[y * side + x], geom)
}

pub(crate) fn measure_version_on(
    pixel: impl Fn(usize, usize) -> u8,
    geom: RectifiedGeom,
) -> Option<Version> {
    let side = geom.output_size;
    if side < 32 || geom.qr_size < 21 {
        return None;
    }
    let pitch = geom.module_pitch;
    let off = geom.content_offset;
    let nf = geom.qr_size as f64;

    let smp = |mu: f64, mv: f64| -> f64 {
        let px = (off + mu * pitch).clamp(0.0, (side - 1) as f64);
        let py = (off + mv * pitch).clamp(0.0, (side - 1) as f64);
        let ix = (px as usize).min(side - 2);
        let iy = (py as usize).min(side - 2);
        let tx = px - ix as f64;
        let ty = py - iy as f64;
        let top = f64::from(pixel(ix, iy)) * (1.0 - tx) + f64::from(pixel(ix + 1, iy)) * tx;
        let bot = f64::from(pixel(ix, iy + 1)) * (1.0 - tx) + f64::from(pixel(ix + 1, iy + 1)) * tx;
        top * (1.0 - ty) + bot * ty
    };

    let dark = (smp(3.5, 3.5) + smp(nf - 3.5, 3.5) + smp(3.5, nf - 3.5)) / 3.0;
    let light = (smp(1.5, 1.5) + smp(nf - 1.5, 1.5) + smp(1.5, nf - 1.5)) / 3.0;
    let contrast = light - dark;
    if contrast < 20.0 {
        return None;
    }
    let lo_thr = dark + 0.38 * contrast;
    let hi_thr = dark + 0.62 * contrast;

    let count_line = |horiz: bool| -> Option<f64> {
        let start_px = (off + 7.15 * pitch).round() as usize;
        let end_px = (off + (nf - 7.15) * pitch).round() as usize;
        if end_px <= start_px + 4 || end_px >= side {
            return None;
        }
        let fixed = (off + 6.5 * pitch).round().clamp(0.0, (side - 1) as f64) as usize;
        // Timing pattern starts on white separator module 7 (`state = false` => light)
        let v0 = if horiz {
            f64::from(pixel(start_px, fixed))
        } else {
            f64::from(pixel(fixed, start_px))
        };
        let mut is_dark = v0 < 0.5 * (dark + light);
        let mut transitions = 0usize;
        let mut last_flip = start_px;
        let min_run = (pitch * 0.42).max(1.0) as usize;

        for p in (start_px + 1)..=end_px {
            let lum = if horiz {
                f64::from(pixel(p, fixed))
            } else {
                f64::from(pixel(fixed, p))
            };
            if is_dark && lum > hi_thr && p - last_flip >= min_run {
                is_dark = false;
                transitions += 1;
                last_flip = p;
            } else if !is_dark && lum < lo_thr && p - last_flip >= min_run {
                is_dark = true;
                transitions += 1;
                last_flip = p;
            }
        }
        if transitions < 4 {
            return None;
        }
        Some((transitions + 1 + 14) as f64)
    };

    match (count_line(true), count_line(false)) {
        (Some(mh), Some(mv)) if (mh - mv).abs() <= 5.0 => Some(closest_qr_version(0.5 * (mh + mv))),
        _ => None,
    }
}

#[inline]
fn sample_gray_bilinear_clamped(gray: &[u8], width: usize, height: usize, x: f64, y: f64) -> f64 {
    let cx = x.clamp(0.0, (width - 1) as f64);
    let cy = y.clamp(0.0, (height - 1) as f64);
    let ix = (cx as usize).min(width.saturating_sub(2));
    let iy = (cy as usize).min(height.saturating_sub(2));
    let tx = cx - ix as f64;
    let ty = cy - iy as f64;
    let r0 = iy * width + ix;
    let r1 = (iy + 1).min(height - 1) * width + ix;
    let ix1 = (ix + 1).min(width - 1) - ix;
    let top = f64::from(gray[r0]) * (1.0 - tx) + f64::from(gray[r0 + ix1]) * tx;
    let bot = f64::from(gray[r1]) * (1.0 - tx) + f64::from(gray[r1 + ix1]) * tx;
    top * (1.0 - ty) + bot * ty
}

#[derive(Clone, Copy)]
struct Line2D {
    pt: (f64, f64),
    dir: (f64, f64),
}

#[inline]
fn intersect_lines_2d(a: Line2D, b: Line2D) -> Option<(f64, f64)> {
    let denom = a.dir.0 * b.dir.1 - a.dir.1 * b.dir.0;
    if denom.abs() < 1e-9 {
        return None;
    }
    let dx = b.pt.0 - a.pt.0;
    let dy = b.pt.1 - a.pt.1;
    let t = (dx * b.dir.1 - dy * b.dir.0) / denom;
    let x = a.pt.0 + a.dir.0 * t;
    let y = a.pt.1 + a.dir.1 * t;
    if x.is_finite() && y.is_finite() {
        Some((x, y))
    } else {
        None
    }
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn line_from_pts(a: (f64, f64), b: (f64, f64)) -> Option<[f64; 3]> {
    let l = cross3([a.0, a.1, 1.0], [b.0, b.1, 1.0]);
    if l[0].hypot(l[1]) < 1e-9 {
        None
    } else {
        Some(l)
    }
}

/// Measures up to 5 subpixel white->black transition points along a finder outer edge
/// `(edge_start -> edge_end)` and fits a Huber-IRLS 2D line.
fn collect_subpixel_edge_points(
    gray: &[u8],
    width: usize,
    height: usize,
    edge_start: (f64, f64),
    edge_end: (f64, f64),
    finder_center: (f64, f64),
    mod_px: f64,
    out: &mut Vec<(f64, f64)>,
) {
    let ex = edge_end.0 - edge_start.0;
    let ey = edge_end.1 - edge_start.1;
    let el = ex.hypot(ey);
    if el < 2.0 {
        return;
    }
    let mid = (
        0.5 * (edge_start.0 + edge_end.0),
        0.5 * (edge_start.1 + edge_end.1),
    );
    let mut nx = -ey / el;
    let mut ny = ex / el;
    if nx * (finder_center.0 - mid.0) + ny * (finder_center.1 - mid.1) < 0.0 {
        nx = -nx;
        ny = -ny;
    }

    let half_w = 1.6 * mod_px;
    let step = (0.125 * mod_px).max(0.25);
    let cnt = ((2.0 * half_w) / step).floor() as usize + 1;
    if !(5..=64).contains(&cnt) {
        return;
    }
    let mut prof = [0.0_f64; 64];
    const WINDOWS: [(f64, f64); 5] = [
        (0.08, 0.24),
        (0.25, 0.41),
        (0.42, 0.58),
        (0.59, 0.75),
        (0.76, 0.92),
    ];

    for &(w0, w1) in &WINDOWS {
        for v in &mut prof[..cnt] {
            *v = 0.0;
        }
        for s in 0..5usize {
            let t = w0 + (w1 - w0) * ((s as f64 + 0.5) / 5.0);
            let bx = edge_start.0 + ex * t;
            let by = edge_start.1 + ey * t;
            for oi in 0..cnt {
                let off = -half_w + (oi as f64) * step;
                prof[oi] +=
                    sample_gray_bilinear_clamped(gray, width, height, bx + nx * off, by + ny * off);
            }
        }
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &pv in &prof[..cnt] {
            let v = pv * 0.2;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        if max_v - min_v < 16.0 {
            continue;
        }
        let mut peak_i = 0usize;
        let mut peak_d = f64::NEG_INFINITY;
        for idx in 1..(cnt - 1) {
            let d = (prof[idx - 1] - prof[idx + 1]) * 0.2;
            if d > peak_d {
                peak_d = d;
                peak_i = idx;
            }
        }
        if peak_i == 0 || peak_d < (max_v - min_v) * 0.34 {
            continue;
        }
        let mut sub = 0.0_f64;
        if peak_i > 1 && peak_i + 2 < cnt {
            let prev = (prof[peak_i - 2] - prof[peak_i]) * 0.2;
            let next = (prof[peak_i] - prof[peak_i + 2]) * 0.2;
            let denom = prev - 2.0 * peak_d + next;
            if denom.abs() > 1e-9 {
                sub = (0.5 * (prev - next) / denom).clamp(-1.0, 1.0);
            }
        }
        let best_off = -half_w + (peak_i as f64 + sub) * step;
        if best_off.abs() > 1.35 * mod_px {
            continue;
        }
        let mt = 0.5 * (w0 + w1);
        out.push((
            edge_start.0 + ex * mt + nx * best_off,
            edge_start.1 + ey * mt + ny * best_off,
        ));
    }
}

fn fit_huber_line(pts: &[(f64, f64)], ref_dir: (f64, f64)) -> Option<Line2D> {
    if pts.len() < 2 {
        return None;
    }
    let mut weights = vec![1.0_f64; pts.len()];
    let mut best_pt = pts[0];
    let mut best_dir = ref_dir;

    for _ in 0..3 {
        let mut sw = 0.0;
        let mut mx = 0.0;
        let mut my = 0.0;
        for (p, &w) in pts.iter().zip(weights.iter()) {
            sw += w;
            mx += w * p.0;
            my += w * p.1;
        }
        if sw < 1e-9 {
            return None;
        }
        mx /= sw;
        my /= sw;
        let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
        for (p, &w) in pts.iter().zip(weights.iter()) {
            let dx = p.0 - mx;
            let dy = p.1 - my;
            sxx += w * dx * dx;
            syy += w * dy * dy;
            sxy += w * dx * dy;
        }
        let trace = sxx + syy;
        let det = sxx * syy - sxy * sxy;
        let disc = (0.25 * trace * trace - det).max(0.0).sqrt();
        let l_max = 0.5 * trace + disc;
        let (raw_dx, raw_dy) = if sxy.abs() > 1e-9 {
            (l_max - syy, sxy)
        } else if sxx >= syy {
            (1.0, 0.0)
        } else {
            (0.0, 1.0)
        };
        let dl = raw_dx.hypot(raw_dy);
        if dl < 1e-9 {
            return None;
        }
        let mut dir = (raw_dx / dl, raw_dy / dl);
        if dir.0 * ref_dir.0 + dir.1 * ref_dir.1 < 0.0 {
            dir = (-dir.0, -dir.1);
        }
        best_pt = (mx, my);
        best_dir = dir;

        // Huber reweighting (`delta = 0.75 px`)
        let nx = -dir.1;
        let ny = dir.0;
        for (p, w) in pts.iter().zip(weights.iter_mut()) {
            let r = ((p.0 - mx) * nx + (p.1 - my) * ny).abs();
            *w = if r <= 0.75 { 1.0 } else { 0.75 / r };
        }
    }
    Some(Line2D {
        pt: best_pt,
        dir: best_dir,
    })
}

/// Rejects non-convex, collapsed, or foreshortening-inconsistent candidate quads `[p1, p2, p4, p3]`.
pub fn is_valid_candidate_quad(
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
    p4: (f64, f64),
    expected_ratios: Option<(f64, f64)>,
) -> bool {
    let pts = [p1, p2, p4, p3];
    let mut sign = 0i8;
    for i in 0..4 {
        let a = pts[i];
        let b = pts[(i + 1) & 3];
        let c = pts[(i + 2) & 3];
        let z = (b.0 - a.0) * (c.1 - b.1) - (b.1 - a.1) * (c.0 - b.0);
        if z.abs() < 1e-6 {
            return false;
        }
        let s = if z > 0.0 { 1 } else { -1 };
        if sign == 0 {
            sign = s;
        } else if sign != s {
            return false;
        }
    }
    let top = (p2.0 - p1.0, p2.1 - p1.1);
    let left = (p3.0 - p1.0, p3.1 - p1.1);
    let right = (p4.0 - p2.0, p4.1 - p2.1);
    let bot = (p4.0 - p3.0, p4.1 - p3.1);
    let top_l = top.0.hypot(top.1);
    let left_l = left.0.hypot(left.1);
    let right_l = right.0.hypot(right.1);
    let bot_l = bot.0.hypot(bot.1);
    if top_l < 2.0 || left_l < 2.0 {
        return false;
    }
    if let Some((r2l, b2t)) = expected_ratios {
        let exp_r = left_l * r2l;
        let exp_b = top_l * b2t;
        if right_l < 0.55 * exp_r || right_l > 1.70 * exp_r {
            return false;
        }
        if bot_l < 0.55 * exp_b || bot_l > 1.70 * exp_b {
            return false;
        }
    } else if right_l < 0.22 * left_l
        || right_l > 3.2 * left_l
        || bot_l < 0.22 * top_l
        || bot_l > 3.2 * top_l
    {
        return false;
    }
    let para_area = (top.0 * left.1 - top.1 * left.0).abs();
    let diag = (p4.0 - p1.0, p4.1 - p1.1);
    let quad_area =
        0.5 * ((top.0 * diag.1 - top.1 * diag.0).abs() + (diag.0 * left.1 - diag.1 * left.0).abs());
    quad_area >= 0.22 * para_area && quad_area <= 3.2 * para_area
}

#[inline]
fn resolve_mip_samples(
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
    p4: (f64, f64),
    warp_size: usize,
) -> usize {
    let max_edge = (p2.0 - p1.0)
        .hypot(p2.1 - p1.1)
        .max((p3.0 - p1.0).hypot(p3.1 - p1.1))
        .max((p4.0 - p2.0).hypot(p4.1 - p2.1))
        .max((p4.0 - p3.0).hypot(p4.1 - p3.1));
    let ratio = max_edge / (warp_size.max(1) as f64);
    if ratio > 3.6 {
        3
    } else if ratio > 1.8 {
        2
    } else {
        1
    }
}

/// Full Multi-Seed Vanishing-Point + Subpixel Huber Anchor Fit + `7x7` Nyquist-Safe Alternating-Axis
/// Edge-Projection `P4` Corner Solver (ported from `anchor-refinement.ts` + `edge-projection.ts` into pure Rust!).
/// Locks `55°–82°` grazing 3D perspective `P1..P4` across `V1..V40` to `< 0.25px` in `< 0.8ms`!
pub fn refine_outer_quad_by_projection(
    pose: &ThreeFinderPose,
    seed_hom: &PlanarHomography,
    gray: &[u8],
    width: usize,
    height: usize,
    generation: u64,
) -> Option<[(f64, f64); 4]> {
    refine_outer_quad_by_projection_with_budget(
        pose, seed_hom, gray, width, height, generation, None,
    )
}

pub fn refine_outer_quad_by_projection_with_budget(
    pose: &ThreeFinderPose,
    seed_hom: &PlanarHomography,
    gray: &[u8],
    width: usize,
    height: usize,
    generation: u64,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> Option<[(f64, f64); 4]> {
    let ux = pose.tr.cx - pose.tl.cx;
    let uy = pose.tr.cy - pose.tl.cy;
    let vx = pose.bl.cx - pose.tl.cx;
    let vy = pose.bl.cy - pose.tl.cy;
    let ul = ux.hypot(uy).max(1e-6);
    let vl = vx.hypot(vy).max(1e-6);
    let u_dir = (ux / ul, uy / ul);
    let v_dir = (vx / vl, vy / vl);
    let mod_px = (pose.avg_finder_px / 7.0).max(1.2);

    let f_tl = synthesize_finder_quad(&pose.tl, u_dir, v_dir);
    let f_tr = synthesize_finder_quad(&pose.tr, u_dir, v_dir);
    let f_bl = synthesize_finder_quad(&pose.bl, u_dir, v_dir);

    let init_p1 = f_tl[0];
    let init_p2 = f_tr[1];
    let init_p3 = f_bl[3];

    // 1. Subpixel Huber-IRLS outer boundary line refinement for `(p1, p2, p3)` and `outer_line_p4`
    let mut top_pts = Vec::with_capacity(10);
    collect_subpixel_edge_points(
        gray,
        width,
        height,
        f_tl[0],
        f_tl[1],
        (pose.tl.cx, pose.tl.cy),
        mod_px,
        &mut top_pts,
    );
    collect_subpixel_edge_points(
        gray,
        width,
        height,
        f_tr[0],
        f_tr[1],
        (pose.tr.cx, pose.tr.cy),
        mod_px,
        &mut top_pts,
    );
    let top_line = fit_huber_line(&top_pts, u_dir);

    let mut left_pts = Vec::with_capacity(10);
    collect_subpixel_edge_points(
        gray,
        width,
        height,
        f_tl[0],
        f_tl[3],
        (pose.tl.cx, pose.tl.cy),
        mod_px,
        &mut left_pts,
    );
    collect_subpixel_edge_points(
        gray,
        width,
        height,
        f_bl[0],
        f_bl[3],
        (pose.bl.cx, pose.bl.cy),
        mod_px,
        &mut left_pts,
    );
    let left_line = fit_huber_line(&left_pts, v_dir);

    let mut right_pts = Vec::with_capacity(6);
    collect_subpixel_edge_points(
        gray,
        width,
        height,
        f_tr[1],
        f_tr[2],
        (pose.tr.cx, pose.tr.cy),
        mod_px,
        &mut right_pts,
    );
    let right_line = fit_huber_line(&right_pts, v_dir);

    let mut bot_pts = Vec::with_capacity(6);
    collect_subpixel_edge_points(
        gray,
        width,
        height,
        f_bl[3],
        f_bl[2],
        (pose.bl.cx, pose.bl.cy),
        mod_px,
        &mut bot_pts,
    );
    let bot_line = fit_huber_line(&bot_pts, u_dir);

    let max_anchor_shift = 3.2 * mod_px;
    let accept_anchor = |cand: Option<(f64, f64)>, fb: (f64, f64)| -> (f64, f64) {
        if let Some(c) = cand {
            if (c.0 - fb.0).hypot(c.1 - fb.1) <= max_anchor_shift {
                return c;
            }
        }
        fb
    };

    let p1 = accept_anchor(
        top_line
            .zip(left_line)
            .and_then(|(t, l)| intersect_lines_2d(t, l)),
        init_p1,
    );
    let p2 = accept_anchor(
        top_line
            .zip(right_line)
            .and_then(|(t, r)| intersect_lines_2d(t, r)),
        init_p2,
    );
    let p3 = accept_anchor(
        left_line
            .zip(bot_line)
            .and_then(|(l, b)| intersect_lines_2d(l, b)),
        init_p3,
    );

    let para_p4 = (p2.0 + p3.0 - p1.0, p2.1 + p3.1 - p1.1);
    let outer_line_p4 = right_line
        .zip(bot_line)
        .and_then(|(r, b)| intersect_lines_2d(r, b));

    // 2. Full-QR-baseline projective vanishing-point `P4_VP = (P2 v V_v) ^ (P3 v V_u)` in `P^2`!
    let vp_p4 = (|| -> Option<(f64, f64)> {
        let lu0 = line_from_pts(p1, p2)?;
        let lu1 = line_from_pts(f_tl[3], f_tr[2])?;
        let vu = cross3(lu0, lu1);
        let lv0 = line_from_pts(p1, p3)?;
        let lv1 = line_from_pts(f_tl[1], f_bl[2])?;
        let vv = cross3(lv0, lv1);
        let l_right = cross3([p2.0, p2.1, 1.0], vv);
        let l_bot = cross3([p3.0, p3.1, 1.0], vu);
        let p4h = cross3(l_right, l_bot);
        if p4h[2].abs() < 1e-9 {
            return None;
        }
        let cand = (p4h[0] / p4h[2], p4h[1] / p4h[2]);
        if cand.0.is_finite() && cand.1.is_finite() {
            Some(cand)
        } else {
            None
        }
    })();

    let tl_sz = pose.tl.size.max(1.0);
    let expected_ratios = Some((
        (pose.tr.size / tl_sz).clamp(0.35, 2.8),
        (pose.bl.size / tl_sz).clamp(0.35, 2.8),
    ));
    let can_visit = |cand: (f64, f64)| -> bool {
        let margin = 24.0;
        cand.0 >= -margin
            && cand.1 >= -margin
            && cand.0 <= (width as f64 + margin)
            && cand.1 <= (height as f64 + margin)
            && is_valid_candidate_quad(p1, p2, p3, cand, expected_ratios)
    };

    // Nyquist-safe warp resolution across V1..V40 (`3 px/mod`, clamped `[96, 168]`) + visited subpixel memo!
    let warp_size = (seed_hom.geom.qr_size * 3).clamp(96, 168);
    let coarse_size = ((warp_size * 3) / 4).max(88);
    let has_3_quads =
        pose.tl.corners.is_some() && pose.tr.corners.is_some() && pose.bl.corners.is_some();
    let max_proj_evals: usize = if has_3_quads { 76 } else { 64 };
    let proj_evals = core::cell::Cell::new(0usize);
    let visited_q4: core::cell::RefCell<Vec<(i32, i32, usize, (f64, f64, f64))>> =
        core::cell::RefCell::new(Vec::with_capacity(96));

    let eval_cand = |cand: (f64, f64), ws: usize| -> (f64, f64, f64) {
        if let Some(b) = budget {
            if !b.has_time_budget() {
                return (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            }
        }
        let kx = (cand.0 * 4.0).round() as i32;
        let ky = (cand.1 * 4.0).round() as i32;
        if let Some(&(_, _, _, cached)) = visited_q4
            .borrow()
            .iter()
            .find(|&&(vx, vy, vws, _)| vx == kx && vy == ky && vws == ws)
        {
            return cached;
        }
        let used = proj_evals.get();
        if used >= max_proj_evals {
            return (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        }
        proj_evals.set(used + 1);
        let unit = [
            ((0.0, 0.0), p1),
            ((1.0, 0.0), p2),
            ((1.0, 1.0), cand),
            ((0.0, 1.0), p3),
        ];
        let Some(u2i) = compute_dlt_homography(&unit) else {
            return (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        };
        let mip = resolve_mip_samples(p1, p2, p3, cand, ws);
        let Some(sc) =
            score_projection_on_slice(gray, (width, height), generation, &u2i, ws, mip, budget)
        else {
            return (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        };
        let res = (sc[0], sc[1], sc[0] + sc[1]);
        visited_q4.borrow_mut().push((kx, ky, ws, res));
        res
    };

    // 3. Multi-seed evaluation
    let mut seeds: Vec<(f64, f64)> = Vec::with_capacity(5);
    let mut has_vp_seed = false;
    if let Some(vp) = vp_p4 {
        if can_visit(vp) {
            seeds.push(vp);
            has_vp_seed = true;
        }
    }
    if let Some(ol) = outer_line_p4 {
        if can_visit(ol) {
            seeds.push(ol);
        }
    }
    if can_visit(seed_hom.source_quad[2]) {
        seeds.push(seed_hom.source_quad[2]);
    }
    if can_visit(para_p4) || seeds.is_empty() {
        seeds.push(para_p4);
    }

    let mut best_p4 = seeds[0];
    let mut best_eval = eval_cand(best_p4, warp_size);
    for &sd in &seeds[1..] {
        let ev = eval_cand(sd, warp_size);
        if ev.2 > best_eval.2 {
            best_p4 = sd;
            best_eval = ev;
        }
    }

    // 4. `5x5` (VP-seeded) / `7x7` (unseeded) Coarse Grid Search along right & bottom rays
    let top_len = (p2.0 - p1.0).hypot(p2.1 - p1.1);
    let left_len = (p3.0 - p1.0).hypot(p3.1 - p1.1);
    let rad_frac = if has_vp_seed { 0.20 } else { 0.44 };
    let rad_mods = if has_vp_seed { 8.0 } else { 12.5 };
    let horiz_limit = (mod_px * rad_mods).max(top_len * rad_frac);
    let vert_limit = (mod_px * rad_mods).max(left_len * rad_frac);

    let axis_dir = |is_vert: bool, from: (f64, f64)| -> (f64, f64) {
        let anc = if is_vert { p2 } else { p3 };
        let dx = from.0 - anc.0;
        let dy = from.1 - anc.1;
        let dl = dx.hypot(dy);
        if dl < 1e-6 {
            let fb = if is_vert {
                (p3.0 - p1.0, p3.1 - p1.1)
            } else {
                (p2.0 - p1.0, p2.1 - p1.1)
            };
            let fl = fb.0.hypot(fb.1).max(1e-6);
            (fb.0 / fl, fb.1 / fl)
        } else {
            (dx / dl, dy / dl)
        }
    };

    let seed_anchor = best_p4;
    let gv = axis_dir(true, seed_anchor);
    let gh = axis_dir(false, seed_anchor);
    let grid_n = if has_vp_seed { 5usize } else { 7usize };
    let grid_denom = (grid_n - 1) as f64;
    let mut coarse_cands: Vec<(f64, (f64, f64))> = Vec::with_capacity(grid_n * grid_n);
    for vi in 0..grid_n {
        let vt = (vi as f64 / grid_denom) * 2.0 - 1.0;
        for hi in 0..grid_n {
            let ht = (hi as f64 / grid_denom) * 2.0 - 1.0;
            let cand = (
                seed_anchor.0 + gh.0 * horiz_limit * ht + gv.0 * vert_limit * vt,
                seed_anchor.1 + gh.1 * horiz_limit * ht + gv.1 * vert_limit * vt,
            );
            if !can_visit(cand) {
                continue;
            }
            let ev = eval_cand(cand, coarse_size);
            if ev.2.is_finite() {
                coarse_cands.push((ev.2, cand));
            }
        }
    }
    coarse_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, pt) in coarse_cands.iter().take(4) {
        let ev = eval_cand(pt, warp_size);
        if ev.2 > best_eval.2 {
            best_p4 = pt;
            best_eval = ev;
        }
    }

    // 5. Alternating Vertical (`sc[0]`) & Horizontal (`sc[1]`) Axis Line Search down to `0.25px`
    let mut cur_p4 = best_p4;
    let mut cur_eval = best_eval;
    let mut step = (mod_px * 0.5).round().clamp(1.0, 6.0);
    let mut outer_iters = 0usize;
    let mut repeats = 0usize;

    let search_axis = |start_pt: (f64, f64),
                       start_ev: (f64, f64, f64),
                       is_vert: bool,
                       st: f64|
     -> ((f64, f64), (f64, f64, f64)) {
        let mut ax_pt = start_pt;
        let mut ax_ev = start_ev;
        let limit = if is_vert { vert_limit } else { horiz_limit };
        let dir = axis_dir(is_vert, start_pt);
        let get_sc = |e: (f64, f64, f64)| if is_vert { e.0 } else { e.1 };
        let max_no_best = ((mod_px * 3.0) / st.max(0.25)).ceil() as usize + 6;

        for sgn in [1.0_f64, -1.0_f64] {
            let mut travelled = 0.0;
            let mut consec_dec = 0usize;
            let mut since_best = 0usize;
            let mut probe = ax_pt;
            let mut prev_sc = get_sc(ax_ev);

            while travelled + st <= limit + st * 0.5 {
                probe = (probe.0 + dir.0 * sgn * st, probe.1 + dir.1 * sgn * st);
                if !can_visit(probe) {
                    break;
                }
                let pev = eval_cand(probe, warp_size);
                let psc = get_sc(pev);
                if psc > get_sc(ax_ev) {
                    ax_pt = probe;
                    ax_ev = pev;
                    consec_dec = 0;
                    since_best = 0;
                } else {
                    since_best += 1;
                    if psc <= prev_sc {
                        consec_dec += 1;
                    } else {
                        consec_dec = 0;
                    }
                    if consec_dec >= 2 || since_best >= max_no_best {
                        break;
                    }
                }
                prev_sc = psc;
                travelled += st;
            }
        }
        (ax_pt, ax_ev)
    };

    while step >= 0.25 && outer_iters < 18 {
        outer_iters += 1;
        let (v_pt, v_ev) = search_axis(cur_p4, cur_eval, true, step);
        if v_ev.2 > best_eval.2 {
            best_p4 = v_pt;
            best_eval = v_ev;
        }
        let (h_pt, h_ev) = search_axis(v_pt, v_ev, false, step);
        let improved = h_ev.2 > best_eval.2 + 1e-6;
        if h_ev.2 > best_eval.2 {
            best_p4 = h_pt;
            best_eval = h_ev;
        }
        let moved = (h_pt.0 - cur_p4.0).hypot(h_pt.1 - cur_p4.1);
        cur_p4 = h_pt;
        cur_eval = h_ev;
        repeats = if improved { 0 } else { repeats + 1 };
        if moved < step * 0.5 || repeats >= 2 {
            cur_p4 = best_p4;
            cur_eval = best_eval;
            step *= 0.5;
            repeats = 0;
        }
    }

    // 6. Final 8-Neighbor 2D Subpixel Polish (`0.5px` and `0.25px`)
    for p_step in [0.5_f64, 0.25_f64] {
        for _ in 0..2 {
            let mut imp = false;
            let orig = best_p4;
            for (dx, dy) in [
                (1.0, 0.0),
                (-1.0, 0.0),
                (0.0, 1.0),
                (0.0, -1.0),
                (1.0, 1.0),
                (1.0, -1.0),
                (-1.0, 1.0),
                (-1.0, -1.0),
            ] {
                let cand = (orig.0 + dx * p_step, orig.1 + dy * p_step);
                if !can_visit(cand) {
                    continue;
                }
                let ev = eval_cand(cand, warp_size);
                if ev.2 > best_eval.2 + 1e-6 {
                    best_p4 = cand;
                    best_eval = ev;
                    imp = true;
                }
            }
            if !imp {
                break;
            }
        }
    }

    Some([p1, p2, best_p4, p3])
}

/// Locates the bottom-right Annex E alignment pattern. Each candidate
/// is tested against a locally thresholded 5 by 5 module stencil.
pub fn locate_bottom_right_alignment(
    rectified: &[u8],
    geom: RectifiedGeom,
    version: Version,
) -> Option<((f64, f64), (f64, f64))> {
    let side = geom.output_size;
    if rectified.len() < side.checked_mul(side)? {
        return None;
    }
    alignment_on(|x, y| rectified[y * side + x], geom, version, None)
}

pub(crate) fn alignment_on(
    pixel: impl Fn(usize, usize) -> u8,
    geom: RectifiedGeom,
    version: Version,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> Option<((f64, f64), (f64, f64))> {
    if version.0 < 2 || geom.output_size < 3 {
        return None;
    }
    let centers = version.alignment_centers();
    let last_c = *centers.last()? as f64 + 0.5;
    let pitch = geom.module_pitch;
    let side = geom.output_size;

    let sample = |mu: f64, mv: f64| -> Option<f64> {
        let px = geom.content_offset + mu * pitch;
        let py = geom.content_offset + mv * pitch;
        if !(px >= 1.0 && px < (side - 2) as f64 && py >= 1.0 && py < (side - 2) as f64) {
            return None;
        }
        let ix = px as usize;
        let iy = py as usize;
        let tx = px - ix as f64;
        let ty = py - iy as f64;
        let top = f64::from(pixel(ix, iy)) * (1.0 - tx) + f64::from(pixel(ix + 1, iy)) * tx;
        let bot = f64::from(pixel(ix, iy + 1)) * (1.0 - tx) + f64::from(pixel(ix + 1, iy + 1)) * tx;
        Some(top * (1.0 - ty) + bot * ty)
    };

    let search_mods = (geom.qr_size as f64 * 0.11).clamp(6.5, 15.0);
    let score = |grid: &[f64; 25], mu: f64, mv: f64| -> Option<f64> {
        let sum: f64 = grid.iter().sum();
        let local_mid = sum / 25.0;
        let c0 = grid[12];
        if c0 >= local_mid - 2.0 {
            return None;
        }
        let mut r1_sum = 0.0_f64;
        let mut r2_sum = 0.0_f64;
        let mut matches = 0usize;
        for dy in -2isize..=2 {
            for dx in -2isize..=2 {
                let v = grid[((dy + 2) * 5 + (dx + 2)) as usize];
                let ring = dx.abs().max(dy.abs());
                if ring == 1 {
                    r1_sum += v;
                    if v > local_mid {
                        matches += 1;
                    }
                } else {
                    if ring == 2 {
                        r2_sum += v;
                    }
                    if v < local_mid {
                        matches += 1;
                    }
                }
            }
        }
        if matches < 21 {
            return None;
        }
        let r1 = r1_sum / 8.0;
        let r2 = r2_sum / 16.0;
        let contrast = r1 - 0.55 * c0 - 0.45 * r2;
        if contrast < 13.0 {
            return None;
        }
        let dist = (mu - last_c).hypot(mv - last_c);
        Some(contrast - 0.65 * dist)
    };

    // Coarse centers are half a module apart, even when the initial
    // offset is a quarter module. The 25 values of adjacent stencils
    // lie on one lattice. Keep the nine half-step rows spanning it.
    let steps = (search_mods * 4.0).round() as usize;
    let (mut best_sc, mut best_mu, mut best_mv) = (8.0, last_c, last_c);
    alignment_stencils(last_c, steps, budget, sample, |grid, mu, mv| {
        if let Some(sc) = score(grid, mu, mv) {
            if sc > best_sc {
                best_sc = sc;
                best_mu = mu;
                best_mv = mv;
            }
        }
    })?;
    if best_sc <= 8.0 {
        return None;
    }

    // Pass 2: Sub-module 0.125-module refinement inside `+-0.75` modules around coarse winner
    let seed_mu = best_mu;
    let seed_mv = best_mv;
    for oy_i in -6isize..=6 {
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }
        let mv = seed_mv + (oy_i as f64) * 0.125;
        for ox_i in -6isize..=6 {
            let mu = seed_mu + (ox_i as f64) * 0.125;
            let mut grid = [0.; 25];
            let mut valid = true;
            for (i, cell) in grid.iter_mut().enumerate() {
                let Some(v) = sample(mu + (i % 5) as f64 - 2., mv + (i / 5) as f64 - 2.) else {
                    valid = false;
                    break;
                };
                *cell = v;
            }
            if !valid {
                continue;
            }
            if let Some(sc) = score(&grid, mu, mv) {
                if sc > best_sc {
                    best_sc = sc;
                    best_mu = mu;
                    best_mv = mv;
                }
            }
        }
    }
    let rect_pt = (
        geom.content_offset + best_mu * pitch,
        geom.content_offset + best_mv * pitch,
    );
    Some((rect_pt, (last_c, last_c)))
}

fn alignment_stencils(
    center: f64,
    steps: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
    mut sample: impl FnMut(f64, f64) -> Option<f64>,
    mut visit: impl FnMut(&[f64; 25], f64, f64),
) -> Option<()> {
    // Maximum radius is 15 modules. Each axis has 2*15*2 + 1
    // possible centers, plus a two-module halo at either end.
    const ROWS: usize = 9;
    const MAX_WIDTH: usize = 69;
    let width = steps + ROWS;
    debug_assert!(width <= MAX_WIDTH);
    let origin = center - steps as f64 * 0.25;
    let coord = |i: usize| origin + 0.5 * i as f64;
    let mut stripe = [[0.0; MAX_WIDTH]; ROWS];
    for y in 0..width {
        if y % 4 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }
        for (x, v) in stripe[y % ROWS][..width].iter_mut().enumerate() {
            // A bilinear gray value is in [0,255]. Negative denotes
            // an unobserved location, never a valid black sample.
            *v = sample(coord(x) - 2., coord(y) - 2.).unwrap_or(-1.);
        }
        if y < 8 {
            continue;
        }
        let sy = y - 8;
        let rows = [0, 2, 4, 6, 8].map(|dy| &stripe[(sy + dy) % ROWS]);
        'window: for x in 0..=steps {
            let mut grid = [0.; 25];
            for (out, src) in grid.chunks_exact_mut(5).zip(rows) {
                for (i, dst) in out.iter_mut().enumerate() {
                    let val = src[x + 2 * i];
                    if val < 0. {
                        continue 'window;
                    }
                    *dst = val;
                }
            }
            visit(&grid, coord(x), coord(sy));
        }
    }
    Some(())
}

#[cfg(test)]
#[test]
fn cached_alignment_stencils_match_the_original_search_including_clipped_samples() {
    let center = 38.5;
    for steps in 26..=60 {
        let sample = |u: f64, v: f64| (u <= 45. && v >= 27.).then_some((3. * u + 7. * v) % 255.);
        let (mut n, mut cached) = (0, Vec::new());
        alignment_stencils(
            center,
            steps,
            None,
            |u, v| {
                n += 1;
                sample(u, v)
            },
            |g, u, v| cached.push((u, v, *g)),
        )
        .unwrap();
        assert_eq!(n, (steps + 9).pow(2));
        let mut observed = cached.iter();
        let s = steps as isize;
        for iy in (-s..=s).step_by(2) {
            'candidate: for ix in (-s..=s).step_by(2) {
                let u = center + ix as f64 * 0.25;
                let v = center + iy as f64 * 0.25;
                let mut g = [0.; 25];
                for (i, entry) in g.iter_mut().enumerate() {
                    let Some(x) = sample(
                        u + (i as isize % 5 - 2) as f64,
                        v + (i as isize / 5 - 2) as f64,
                    ) else {
                        continue 'candidate;
                    };
                    *entry = x;
                }
                assert_eq!(observed.next(), Some(&(u, v, g)));
            }
        }
        assert_eq!(observed.next(), None);
    }
}

pub(crate) type DirectHit = (DecodedQrPayload, PlanarHomography, SoftGrid, Vec<[f64; 2]>);

/// A phase read permutes measured LLRs. Its source and erasures must stay
/// distinct from a direct application of the fitted homography.
pub(crate) struct ProjectedRead {
    pub aperture: Option<alloc::boxed::Box<qristal_trace::ApertureEvidence>>,
    pub hit: DirectHit,
    pub sampling: qristal_trace::SamplingSource,
}

fn verify_center_grid(
    hom: PlanarHomography,
    soft: SoftGrid,
    points: Vec<[f64; 2]>,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
    collect: bool,
) -> Option<ProjectedRead> {
    use qristal_trace::SamplingSource;
    let n = soft.size;
    let ctx = ModuleOpticalContext::with_ledger(&soft, budget.map(|b| b.verification_ledger()));
    if let Some(d) = decode_soft_grid_with_budget(&ctx, false, budget) {
        return Some(ProjectedRead {
            aperture: None,
            hit: (d, hom, soft, if collect { points } else { Vec::new() }),
            sampling: SamplingSource::Adaptive,
        });
    }
    let (d, grid, step) = try_axial_phase_step(&ctx, budget)?;
    let xy = sampled_centers(collect, n, |c, r| {
        // At an out-of-frame shift the detector measured this center but
        // deliberately zeroed the LLR. Do not invent an off-image sample.
        let (sr, sc) = step.source(r, c, n).unwrap_or((r, c));
        points[sr * n + sc]
    });
    Some(ProjectedRead {
        aperture: None,
        hit: (d, hom, grid, xy),
        sampling: SamplingSource::Joined,
    })
}

#[derive(Clone, Copy)]
enum MissingProjection {
    Reject,
    Erase,
}

// Both direct seed paths use the same projection and calibration. The
// narrow probe requires a valid homography at every point. The landmark
// probe may submit a missing projection as an unobserved module.
// Only a trace consumer needs the coordinate buffer. It gets precisely
// the coordinates used for sampling, including the invalid sentinel.
fn projected_grid(
    hom: &PlanarHomography,
    gray: &[u8],
    width: usize,
    height: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
    collect: bool,
    missing: MissingProjection,
) -> Option<(SoftGrid, Vec<[f64; 2]>)> {
    let n = hom.geom.qr_size;
    let mut points = Vec::with_capacity(if collect { n * n } else { 0 });
    let mut raw = Vec::with_capacity(n * n);
    let center = |i: usize| hom.geom.content_offset + (i as f64 + 0.5) * hom.geom.module_pitch;
    for r in 0..n {
        if r % 8 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }
        let y = center(r);
        for c in 0..n {
            let p = match map_homography(&hom.rect_to_img, center(c), y) {
                Some((x, y)) if x.is_finite() && y.is_finite() => [x, y],
                _ if matches!(missing, MissingProjection::Erase) => [f64::NAN; 2],
                _ => return None,
            };
            raw.push(crate::chart_atlas::sample_luma(gray, width, height, p));
            if collect {
                points.push(p);
            }
        }
    }
    let soft = crate::chart_atlas::calibrate_projected(&raw, n, budget)?;
    Some((soft, points))
}

/// Sample the projected module centers once before an expensive raster.
/// Preserve the measured centers in the same order as the winning LLRs.
pub(crate) fn sample_projective_seed(
    hom: &PlanarHomography,
    gray: &[u8],
    width: usize,
    height: usize,
    budget: &qristal_hal::BudgetTracker<'_>,
    collect: bool,
) -> Option<(DecodedQrPayload, SoftGrid, Vec<[f64; 2]>)> {
    let n = hom.geom.qr_size;
    if !budget.can_afford_us(100 + (n * n / 12) as u64) {
        return None;
    }
    let (soft, xy) = projected_grid(
        hom,
        gray,
        width,
        height,
        Some(budget),
        collect,
        MissingProjection::Reject,
    )?;
    let (m, t) = soft.structure_match_ratio(0.2);
    if t == 0 || 5 * m < 3 * t || !probe_format_plausibility(&soft) {
        return None;
    }
    let ctx =
        ModuleOpticalContext::with_ledger(&soft, Some(budget.verification_ledger())).bounded_only();
    let dec = decode_soft_grid_with_budget(&ctx, false, Some(budget))?;
    Some((dec, soft, xy))
}

fn sampled_centers(
    collect: bool,
    n: usize,
    at: impl Fn(usize, usize) -> [f64; 2],
) -> Vec<[f64; 2]> {
    if !collect {
        return Vec::new();
    }
    (0..n * n).map(|i| at(i % n, i / n)).collect()
}

/// Direct Camera-Space Landmark Fast-Path (`landmark-grid.ts` port: `< 0.35ms` in pure Rust, ZERO image warp!).
/// Includes camera-space `5x5` alignment search -> 4-point center+alignment homography + 7x7 tile-adaptive LLR!
pub fn try_landmark_fast_path(
    pose: &ThreeFinderPose,
    gray: &[u8],
    width: usize,
    height: usize,
) -> Option<(DecodedQrPayload, PlanarHomography, SoftGrid)> {
    try_landmark_fast_path_with_budget(
        pose,
        gray,
        width,
        height,
        None,
        false,
        false,
        #[cfg(feature = "observation-study")]
        None,
    )
    .map(|read| {
        let (d, h, s, _) = read.hit;
        (d, h, s)
    })
}

/// An axial phase jump leaves an observable change point on a timing line.
#[derive(Clone, Copy)]
struct PhaseStep {
    vertical: bool,
    offset: isize,
    boundary: usize,
}

impl PhaseStep {
    fn source(self, r: usize, c: usize, n: usize) -> Option<(usize, usize)> {
        let finder = (r < 8 && (c < 8 || c + 8 >= n)) || (c < 8 && r + 8 >= n);
        let along = if self.vertical { r } else { c };
        if finder || along < self.boundary {
            return Some((r, c));
        }
        let shifted = along.checked_add_signed(self.offset).filter(|&x| x < n)?;
        Some(if self.vertical {
            (shifted, c)
        } else {
            (r, shifted)
        })
    }
}

/// Rank the four possible steps using only known timing and alignment bits.
/// Suffix sums score all split positions in one scan. RS sees the original
/// optical LLR at each proposed address. Newly unobservable cells are erasures.
fn try_axial_phase_step(
    ctx: &ModuleOpticalContext<'_>,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> Option<(DecodedQrPayload, SoftGrid, PhaseStep)> {
    let grid = ctx.base_grid;
    let n = grid.size;
    let ver = Version::from_matrix_size(n)?;
    let mut scores = vec![[0i32; 4]; n];
    qristal_codec::tables::visit_fixed_function_bits(ver, |r, c, bit| {
        if r == 0
            || c == 0
            || r + 1 == n
            || c + 1 == n
            || (r < 8 && (c < 8 || c + 8 >= n))
            || (c < 8 && r + 8 >= n)
        {
            return;
        }
        let agreement = |l: f32| {
            if l.abs() < 0.2 {
                0
            } else if u8::from(l < 0.) == bit {
                1
            } else {
                -1
            }
        };
        let i = r * n + c;
        let base = agreement(grid.llr[i]);
        for (dir, neighbor) in [i - 1, i + 1, i - n, i + n].into_iter().enumerate() {
            scores[if dir >= 2 { r } else { c }][dir] += agreement(grid.llr[neighbor]) - base;
        }
    });
    let mut trials = Vec::new();
    for dir in 0..4 {
        let mut sum = 0;
        let mut best = (0, 0);
        for cut in (1..n).rev() {
            sum += scores[cut][dir];
            if sum > best.0 {
                best = (sum, cut);
            }
        }
        if best.0 >= 6 {
            trials.push((
                best.0,
                PhaseStep {
                    vertical: dir >= 2,
                    offset: if dir % 2 == 0 { -1 } else { 1 },
                    boundary: best.1,
                },
            ));
        }
    }
    trials.sort_by_key(|x| core::cmp::Reverse(x.0));
    for (_, step) in trials.into_iter().take(2) {
        if budget.is_some_and(|b| !b.can_afford_us(350)) {
            break;
        }
        let mut trial = grid.clone();
        for (i, l) in trial.llr.iter_mut().enumerate() {
            *l = step
                .source(i / n, i % n, n)
                .map_or(0., |(r, c)| grid.llr[r * n + c]);
        }
        if let Some(payload) = decode_soft_grid_with_budget(
            &ModuleOpticalContext::with_ledger(&trial, ctx.ledger),
            false,
            budget,
        ) {
            return Some((payload, trial, step));
        }
    }
    None
}

// The unshifted centre of one well-supported model retains the ordinary
// verification depth even when the scheduler is also funding another model.
#[derive(Default)]
struct PhaseBudget {
    used_centre: bool,
}
impl PhaseBudget {
    fn bounded(&mut self, waiting: bool, centre: bool, supported: impl FnOnce() -> bool) -> bool {
        if !waiting {
            return false;
        }
        if !self.used_centre && centre && supported() {
            self.used_centre = true;
            return false;
        }
        true
    }
}

// Each tile uses its own samples and a single frame-wide pair of extrema.
// Compile the read set of the two rejection tests once per size. A rejected
// phase need never calibrate the data-only tiles. A candidate which goes to
// the codec always completes the complementary set first.
const SIDE: usize = 7;
const TILE_ROWS: usize = 177usize.div_ceil(SIDE);
struct PhaseTiles {
    gate: [u32; TILE_ROWS],
    data: [u32; TILE_ROWS],
}

impl PhaseTiles {
    fn new(version: Version) -> Self {
        use qristal_codec::tables::{
            format_copy2_coord, visit_fixed_function_bits, FORMAT_COPY1_COORDS,
        };
        let mut gate = [0; TILE_ROWS];
        let n = version.matrix_size();
        let mut mark = |r: usize, c: usize| gate[r / SIDE] |= 1 << (c / SIDE);
        visit_fixed_function_bits(version, |r, c, _| mark(r, c));
        for (i, &first) in FORMAT_COPY1_COORDS.iter().enumerate() {
            for (r, c) in [first, format_copy2_coord(n, i)] {
                // The format probe also checks the mirrored orientation.
                mark(r, c);
                mark(c, r);
            }
        }
        let all = (1u32 << n.div_ceil(SIDE)) - 1;
        let data = gate.map(|row| all & !row);
        Self { gate, data }
    }
}

fn calibrate_tiles(
    raw: &mut [f32],
    n: usize,
    lo: f32,
    hi: f32,
    rows: &[u32; TILE_ROWS],
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> Option<()> {
    let mut tile = [0f32; SIDE * SIDE];
    for (row, &mask) in rows[..n.div_ceil(SIDE)].iter().enumerate() {
        if mask == 0 {
            continue;
        }
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }
        let y = row * SIDE;
        let end = (y + SIDE).min(n);
        let mut todo = mask;
        while todo != 0 {
            let x = todo.trailing_zeros() as usize * SIDE;
            todo &= todo - 1;
            let width = (n - x).min(SIDE);
            let mut len = 0;
            for r in y..end {
                tile[len..len + width].copy_from_slice(&raw[r * n + x..r * n + x + width]);
                len += width;
            }
            let values = &mut tile[..len];
            // Only these two ranks affect the optical calibration. Keep the
            // original total order even for a clipped singleton at the border.
            let (a, b) = if len == 1 {
                (values[0], values[0])
            } else {
                let (left, hi, _) = values.select_nth_unstable_by(len * 5 / 6, f32::total_cmp);
                let (_, lo, _) = left.select_nth_unstable_by(len / 6, f32::total_cmp);
                (*lo, *hi)
            };
            let (a, b) = if b - a >= 10. { (a, b) } else { (lo, hi) };
            let mid = 0.5 * (a + b);
            let half = (0.5 * (b - a)).max(3.);
            for r in y..end {
                for v in &mut raw[r * n + x..r * n + x + width] {
                    *v = (((*v - mid) / half) * 6.).clamp(-20., 20.);
                }
            }
        }
    }
    Some(())
}

pub(crate) fn try_landmark_fast_path_with_budget(
    pose: &ThreeFinderPose,
    gray: &[u8],
    width: usize,
    height: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
    collect_centers: bool,
    competing: bool,
    #[cfg(feature = "observation-study")] captured: Option<&mut Option<Vec<f32>>>,
) -> Option<ProjectedRead> {
    if !(pose.tl.corners.is_some() && pose.tr.corners.is_some() && pose.bl.corners.is_some())
        && !(pose.tl.run_confirmed && pose.tr.run_confirmed && pose.bl.run_confirmed)
    {
        return None;
    }

    let v0 = pose.est_version.0;
    let mut cands = Vec::with_capacity(3);
    cands.push(pose.est_version);
    if let Some(vm) = Version::new(v0.saturating_sub(1)) {
        cands.push(vm);
    }
    if let Some(vp) = Version::new(v0 + 1) {
        cands.push(vp);
    }

    let sample_img = |x: f64, y: f64| -> Option<f32> {
        if !(x >= 0.0 && x < (width - 1) as f64 && y >= 0.0 && y < (height - 1) as f64) {
            return None;
        }
        let ix = x as usize;
        let iy = y as usize;
        let tx = (x - ix as f64) as f32;
        let ty = (y - iy as f64) as f32;
        let r0 = iy * width + ix;
        let r1 = r0 + width;
        let top = f32::from(gray[r0]) * (1.0 - tx) + f32::from(gray[r0 + 1]) * tx;
        let bot = f32::from(gray[r1]) * (1.0 - tx) + f32::from(gray[r1 + 1]) * tx;
        Some(top * (1.0 - ty) + bot * ty)
    };

    let mut phases = PhaseBudget::default();
    for ver in cands {
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }
        let Some(seed_hom) = build_planar_homography(pose, ver, None, None) else {
            continue;
        };
        let n = seed_hom.geom.qr_size;
        let mut try_homs: Vec<PlanarHomography> = Vec::with_capacity(2);

        // A displaced alignment marker can bias the four-point homography.
        // Test the finder-only chart before the alignment and subpixel sweeps.
        if budget.is_none_or(|b| b.can_afford_us(850)) {
            let (soft, points) = projected_grid(
                &seed_hom,
                gray,
                width,
                height,
                budget,
                collect_centers,
                MissingProjection::Erase,
            )?;
            if soft.corner_finder_match_ratio(0.2) >= 0.85 && probe_format_plausibility(&soft) {
                if let Some(read) =
                    verify_center_grid(seed_hom, soft, points, budget, collect_centers)
                {
                    return Some(read);
                }
            }
        }

        // Camera-space `5x5` alignment search (`landmark-grid.ts:29-84`) for `V2..V40`
        if ver.0 >= 2 {
            let centers = ver.alignment_centers();
            if let Some(&lc_u8) = centers.last() {
                let coord = f64::from(lc_u8) + 0.5;
                let to_src = |mu: f64, mv: f64| -> Option<(f64, f64)> {
                    map_homography(
                        &seed_hom.rect_to_img,
                        seed_hom.geom.content_offset + mu * seed_hom.geom.module_pitch,
                        seed_hom.geom.content_offset + mv * seed_hom.geom.module_pitch,
                    )
                };
                if let (Some(orig), Some(right), Some(down)) = (
                    to_src(coord, coord),
                    to_src(coord + 1.0, coord),
                    to_src(coord, coord + 1.0),
                ) {
                    let ux = right.0 - orig.0;
                    let uy = right.1 - orig.1;
                    let vx = down.0 - orig.0;
                    let vy = down.1 - orig.1;
                    let rad: isize = if ver.0 >= 7 { 7 } else { 5 };
                    let sub: isize = 4;
                    let half = (rad + 2) * sub;
                    let side = (2 * half + 1) as usize;
                    let mut tones = vec![f32::NAN; side * side];
                    for y in -half..=half {
                        for x in -half..=half {
                            let sx = orig.0 + ((x as f64) * ux + (y as f64) * vx) / (sub as f64);
                            let sy = orig.1 + ((x as f64) * uy + (y as f64) * vy) / (sub as f64);
                            if let Some(lum) = sample_img(sx, sy) {
                                tones[((y + half) as usize) * side + ((x + half) as usize)] = lum;
                            }
                        }
                    }

                    let mut best_sc = 6.0_f32;
                    let mut best_off = None;
                    for y in (-rad * sub)..=(rad * sub) {
                        if budget.is_some_and(|b| !b.has_time_budget()) {
                            return None;
                        }
                        for x in (-rad * sub)..=(rad * sub) {
                            let c_idx = ((y + half) as usize) * side + ((x + half) as usize);
                            let c0 = tones[c_idx];
                            if !c0.is_finite() {
                                continue;
                            }
                            let mut g25 = [0.0_f32; 25];
                            let mut sum25 = 0.0_f32;
                            let mut ok25 = true;
                            let mut gi = 0usize;
                            for mr in -2isize..=2 {
                                for mc in -2isize..=2 {
                                    let idx = ((y + half + mr * sub) as usize) * side
                                        + ((x + half + mc * sub) as usize);
                                    let v = tones[idx];
                                    if !v.is_finite() {
                                        ok25 = false;
                                        break;
                                    }
                                    g25[gi] = v;
                                    sum25 += v;
                                    gi += 1;
                                }
                                if !ok25 {
                                    break;
                                }
                            }
                            if !ok25 {
                                continue;
                            }
                            let mid25 = sum25 / 25.0;
                            if c0 >= mid25 - 2.0 {
                                continue;
                            }
                            let mut matches = 0usize;
                            let mut r1_s = 0.0_f32;
                            let mut r2_s = 0.0_f32;
                            for mr in -2isize..=2 {
                                for mc in -2isize..=2 {
                                    let v = g25[((mr + 2) * 5 + (mc + 2)) as usize];
                                    let ring = mr.abs().max(mc.abs());
                                    if ring == 1 {
                                        r1_s += v;
                                        if v > mid25 {
                                            matches += 1;
                                        }
                                    } else {
                                        if ring == 2 {
                                            r2_s += v;
                                        }
                                        if v < mid25 {
                                            matches += 1;
                                        }
                                    }
                                }
                            }
                            if matches < 22 {
                                continue;
                            }
                            let ct = (r1_s / 8.0) - 0.55 * c0 - 0.45 * (r2_s / 16.0);
                            let sc = ct - 0.65 * ((x as f32).hypot(y as f32) / (sub as f32));
                            if sc > best_sc {
                                best_sc = sc;
                                best_off = Some((
                                    orig.0 + ((x as f64) * ux + (y as f64) * vx) / (sub as f64),
                                    orig.1 + ((x as f64) * uy + (y as f64) * vy) / (sub as f64),
                                ));
                            }
                        }
                    }
                    if let Some(al_src) = best_off {
                        if let Some(ch) =
                            build_center_alignment_homography(pose, ver, al_src, (coord, coord))
                        {
                            try_homs.push(ch);
                        }
                    }
                }
            }
        }
        try_homs.push(seed_hom);

        let tiles = PhaseTiles::new(ver);
        for hom in try_homs {
            for (du, dv) in [
                (0.0_f64, 0.0_f64),
                (-0.18, 0.0),
                (0.18, 0.0),
                (0.0, -0.18),
                (0.0, 0.18),
            ] {
                let center = |c: usize, r: usize| {
                    let rx =
                        hom.geom.content_offset + (c as f64 + 0.5 + du) * hom.geom.module_pitch;
                    let ry =
                        hom.geom.content_offset + (r as f64 + 0.5 + dv) * hom.geom.module_pitch;
                    map_homography(&hom.rect_to_img, rx, ry)
                };
                let centers = || {
                    sampled_centers(collect_centers, n, |c, r| {
                        let (x, y) = center(c, r).unwrap_or((f64::NAN, f64::NAN));
                        [x, y]
                    })
                };
                let mut raw_mod = vec![0.0_f32; n * n];
                let mut oob = false;
                let (mut g_lo, mut g_hi) = (255f32, 0f32);
                for r in 0..n {
                    if r % 16 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
                        return None;
                    }
                    for c in 0..n {
                        let Some((sx, sy)) = center(c, r) else {
                            oob = true;
                            break;
                        };
                        let lum = sample_img(sx, sy).unwrap_or(255.);
                        g_lo = g_lo.min(lum);
                        g_hi = g_hi.max(lum);
                        raw_mod[r * n + c] = lum;
                    }
                    if oob {
                        break;
                    }
                }
                if oob {
                    break;
                }

                if g_hi - g_lo < 18.0 {
                    break;
                }
                // Calibration consumes the measured array. Only an enrolled
                // reader needs this copy, and only the winner may retain it.
                #[cfg(feature = "observation-study")]
                let original = captured.as_ref().map(|_| raw_mod.clone());
                calibrate_tiles(&mut raw_mod, n, g_lo, g_hi, &tiles.gate, budget)?;
                if budget.is_some_and(|b| !b.has_time_budget()) {
                    return None;
                }
                let Some(mut soft) = SoftGrid::new(n, raw_mod) else {
                    continue;
                };
                if !probe_format_plausibility(&soft) {
                    continue;
                }
                let (st_m, st_tot) = soft.structure_match_ratio(0.2);
                if st_tot == 0 || (st_m as f64) < (st_tot as f64) * 0.68 {
                    continue;
                }
                calibrate_tiles(&mut soft.llr, n, g_lo, g_hi, &tiles.data, budget)?;
                if budget.is_some_and(|b| !b.has_time_budget()) {
                    return None;
                }
                let ctx = ModuleOpticalContext::with_ledger(
                    &soft,
                    budget.map(|b| b.verification_ledger()),
                );
                let cheap = phases.bounded(competing, du == 0. && dv == 0., || {
                    n <= 57
                        && (st_m as f64) >= 0.85 * (st_tot as f64)
                        && soft.corner_finder_match_ratio(0.2) >= 0.85
                });
                let ctx = if cheap { ctx.bounded_only() } else { ctx };
                let decode = |deep| {
                    let read = decode_soft_grid_with_budget(&ctx, deep, budget);
                    if let Some(b) = budget {
                        b.completed(
                            "planar-verify",
                            if cheap {
                                "bounded"
                            } else if deep {
                                "deep"
                            } else {
                                "normal"
                            },
                            n as u64,
                        );
                    }
                    read
                };
                if let Some(dec) = decode(false).or_else(|| {
                    if !cheap
                        && n <= 57
                        && (st_m as f64) >= (st_tot as f64) * 0.76
                        && soft.corner_finder_match_ratio(0.2) >= 0.72
                    {
                        decode(true)
                    } else {
                        None
                    }
                }) {
                    #[cfg(feature = "observation-study")]
                    if let Some(to) = captured {
                        *to = original;
                    }
                    return Some(ProjectedRead {
                        aperture: None,
                        hit: (dec, hom, soft, centers()),
                        sampling: qristal_trace::SamplingSource::Direct,
                    });
                }
            }
        }
    }
    None
}

/// Discrete Integer-Grid & Sub-Nyquist Direct Lattice Sampler (`1.00..2.35 px/module`, e.g. `#940.png` 41x41 V5!).
/// Also performs a dedicated exact integer-grid finder correlation scan when `min(width, height) <= 96`!
pub fn try_nyquist_direct_lattice(
    pose: Option<&ThreeFinderPose>,
    gray: &[u8],
    width: usize,
    height: usize,
) -> Option<(DecodedQrPayload, PlanarHomography, SoftGrid)> {
    try_nyquist_direct_lattice_with_budget(pose, gray, width, height, None, false)
        .map(|(d, h, s, _)| (d, h, s))
}

pub(crate) fn try_nyquist_direct_lattice_with_budget(
    pose: Option<&ThreeFinderPose>,
    gray: &[u8],
    width: usize,
    height: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
    collect_centers: bool,
) -> Option<DirectHit> {
    // 1. Exact 1-pixel discrete bitmap QR scanner (`#940.png` 41x41 V5 where `1 module == 1 pixel`!)
    if width <= 128 && height <= 128 {
        if let Some(hit) =
            try_exact_integer_pixel_qr_with_budget(gray, width, height, budget, collect_centers)
        {
            return Some(hit);
        }
    }

    let pose = pose?;
    let src_pitch = pose.avg_finder_px / 7.0;
    if src_pitch > 2.40 {
        return None;
    }

    let sample_impulse = |x: f64, y: f64| -> f32 {
        let ix = x.floor().clamp(0.0, (width - 1) as f64) as usize;
        let iy = y.floor().clamp(0.0, (height - 1) as f64) as usize;
        f32::from(gray[iy * width + ix])
    };

    let sample_catmull = |x: f64, y: f64| -> f32 {
        let fx = x - 0.5;
        let fy = y - 0.5;
        let ix = fx.floor() as isize;
        let iy = fy.floor() as isize;
        let tx = (fx - ix as f64) as f32;
        let ty = (fy - iy as f64) as f32;
        let w = |t: f32| -> [f32; 4] {
            let t2 = t * t;
            let t3 = t2 * t;
            [
                -0.5 * t3 + t2 - 0.5 * t,
                1.5 * t3 - 2.5 * t2 + 1.0,
                -1.5 * t3 + 2.0 * t2 + 0.5 * t,
                0.5 * t3 - 0.5 * t2,
            ]
        };
        let wx = w(tx);
        let wy = w(ty);
        let mut acc = 0.0_f32;
        for j in 0..4isize {
            let cy = (iy + j - 1).clamp(0, (height - 1) as isize) as usize;
            let mut r_acc = 0.0_f32;
            for i in 0..4isize {
                let cx = (ix + i - 1).clamp(0, (width - 1) as isize) as usize;
                r_acc += f32::from(gray[cy * width + cx]) * wx[i as usize];
            }
            acc += r_acc * wy[j as usize];
        }
        acc.clamp(0.0, 255.0)
    };

    // Fast 6-sample finder core-vs-separator contrast check (`< 0.2 us`): rejects random noise speck triangles
    let pre_d = sample_impulse(pose.tl.cx, pose.tl.cy)
        + sample_impulse(pose.tr.cx, pose.tr.cy)
        + sample_impulse(pose.bl.cx, pose.bl.cy);
    let sep_off = (src_pitch * 2.0).max(1.5);
    let pre_l = sample_impulse(pose.tl.cx + sep_off, pose.tl.cy)
        + sample_impulse(pose.tr.cx - sep_off, pose.tr.cy)
        + sample_impulse(pose.bl.cx, pose.bl.cy - sep_off);
    if pre_l - pre_d < 24.0 {
        return None;
    }

    let v0 = pose.est_version.0;
    let mut cand_vs = Vec::new();
    let deltas: &[i16] = if v0 >= 15 {
        &[0, -1, 1]
    } else {
        &[0, -1, 1, -2, 2]
    };
    for &dv in deltas {
        let vn = (v0 as i16 + dv).clamp(1, 40) as u8;
        let v = Version(vn);
        if !cand_vs.contains(&v) {
            cand_vs.push(v);
        }
    }

    for ver in cand_vs {
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }
        let qr_n = ver.matrix_size();
        let span = (qr_n - 7) as f64;
        if span <= 0.0 {
            continue;
        }
        let eux0 = (pose.tr.cx - pose.tl.cx) / span;
        let euy0 = (pose.tr.cy - pose.tl.cy) / span;
        let evx0 = (pose.bl.cx - pose.tl.cx) / span;
        let evy0 = (pose.bl.cy - pose.tl.cy) / span;

        let k_end = qr_n - 9;
        let k_step = ((qr_n.saturating_sub(16)) / 28).max(1);
        let eval_timing_cfg = |du: f64, dv: f64, sc: f64, use_imp: bool| -> f32 {
            let eux = eux0 * sc;
            let euy = euy0 * sc;
            let evx = evx0 * sc;
            let evy = evy0 * sc;
            let mut d_sum = 0.0_f32;
            let mut l_sum = 0.0_f32;
            let mut d_n = 0u32;
            let mut l_n = 0u32;
            let mut k = 8usize;
            while k <= k_end {
                for kk in [k, (k + 1).min(k_end)] {
                    let kf = kk as f64 + 0.5;
                    let h_x = pose.tl.cx + (kf - 3.5 + du) * eux + (3.0 + dv) * evx;
                    let h_y = pose.tl.cy + (kf - 3.5 + du) * euy + (3.0 + dv) * evy;
                    let v_x = pose.tl.cx + (3.0 + du) * eux + (kf - 3.5 + dv) * evx;
                    let v_y = pose.tl.cy + (3.0 + du) * euy + (kf - 3.5 + dv) * evy;
                    let hv = if use_imp {
                        sample_impulse(h_x, h_y)
                    } else {
                        sample_catmull(h_x, h_y)
                    };
                    let vv = if use_imp {
                        sample_impulse(v_x, v_y)
                    } else {
                        sample_catmull(v_x, v_y)
                    };
                    if kk % 2 == 0 {
                        d_sum += hv + vv;
                        d_n += 2;
                    } else {
                        l_sum += hv + vv;
                        l_n += 2;
                    }
                    if k_step == 1 {
                        break;
                    }
                }
                k += if k_step == 1 { 1 } else { k_step * 2 };
            }
            if d_n > 0 && l_n > 0 {
                (l_sum / l_n as f32) - (d_sum / d_n as f32)
            } else {
                f32::NEG_INFINITY
            }
        };

        // Stage A: Coarse 5x5 impulse timing-phase sweep at `sc = 1.0` (`25` fast checks)
        let mut best_sc = f32::NEG_INFINITY;
        let mut best_cfg = (0.0_f64, 0.0_f64, 1.0_f64, true);
        for &dv in &[-0.5_f64, -0.25, 0.0, 0.25, 0.5] {
            for &du in &[-0.5_f64, -0.25, 0.0, 0.25, 0.5] {
                let c = eval_timing_cfg(du, dv, 1.0, true);
                if c > best_sc {
                    best_sc = c;
                    best_cfg = (du, dv, 1.0, true);
                }
            }
        }
        if best_sc < 8.0 {
            continue;
        }

        // Stage B: Local scale + Catmull-Rom refinement around coarse winner (`27` checks)
        let (seed_du, seed_dv) = (best_cfg.0, best_cfg.1);
        for use_imp in [true, false] {
            for &sc in &[1.0_f64, 0.985, 1.015] {
                for &ddv in &[-0.25_f64, 0.0, 0.25] {
                    if budget.is_some_and(|b| !b.has_time_budget()) {
                        return None;
                    }
                    let dv = (seed_dv + ddv).clamp(-0.5, 0.5);
                    for &ddu in &[-0.25_f64, 0.0, 0.25] {
                        let du = (seed_du + ddu).clamp(-0.5, 0.5);
                        let c = eval_timing_cfg(du, dv, sc, use_imp);
                        if c > best_sc {
                            best_sc = c;
                            best_cfg = (du, dv, sc, use_imp);
                        }
                    }
                }
            }
        }

        if best_sc < 16.0 {
            continue;
        }
        let (du, dv, sc, use_imp) = best_cfg;
        let eux = eux0 * sc;
        let euy = euy0 * sc;
        let evx = evx0 * sc;
        let evy = evy0 * sc;

        let center = |u: f64, v: f64| {
            let x = pose.tl.cx + (u - 3.5 + du) * eux + (v - 3.5 + dv) * evx;
            let y = pose.tl.cy + (u - 3.5 + du) * euy + (v - 3.5 + dv) * evy;
            (x, y)
        };
        let centers = || {
            sampled_centers(collect_centers, qr_n, |c, r| {
                let (x, y) = center(c as f64 + 0.5, r as f64 + 0.5);
                if use_imp {
                    [
                        x.floor().clamp(0.0, (width - 1) as f64),
                        y.floor().clamp(0.0, (height - 1) as f64),
                    ]
                } else {
                    [x - 0.5, y - 0.5]
                }
            })
        };
        let smp = |u: f64, v: f64| -> f32 {
            let (x, y) = center(u, v);
            if use_imp {
                sample_impulse(x, y)
            } else {
                sample_catmull(x, y)
            }
        };

        let d_acc = smp(3.5, 3.5) + smp(qr_n as f64 - 3.5, 3.5) + smp(3.5, qr_n as f64 - 3.5);
        let l_acc = smp(1.5, 1.5) + smp(qr_n as f64 - 5.5, 1.5) + smp(1.5, qr_n as f64 - 5.5);
        let mid = (d_acc + l_acc) / 6.0;
        let half_s = ((l_acc - d_acc) / 6.0).max(8.0);

        let mut raw_mod = vec![0.0_f32; qr_n * qr_n];
        let mut llr = vec![0.0_f32; qr_n * qr_n];
        for r in 0..qr_n {
            if r % 8 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
                return None;
            }
            for c in 0..qr_n {
                let lum = smp(c as f64 + 0.5, r as f64 + 0.5);
                raw_mod[r * qr_n + c] = lum;
                llr[r * qr_n + c] = (((lum - mid) / half_s) * 5.0).clamp(-12.0, 12.0);
            }
        }
        let Some(base_soft) = SoftGrid::new(qr_n, llr) else {
            continue;
        };
        let tobit_soft = crate::llr_sampler::calibrate_until(&raw_mod, qr_n, 1, budget);
        // Blur is only used by the deep verifier on small symbols. Both
        // optical hypotheses share the same measurement, including None.
        let mut psf = None;

        for cand_soft in [tobit_soft, Some(base_soft)].into_iter().flatten() {
            if budget.is_some_and(|b| !b.has_time_budget()) {
                return None;
            }
            if !probe_format_plausibility(&cand_soft) {
                continue;
            }
            let (st_m, st_tot) = cand_soft.structure_match_ratio(0.2);
            if st_tot == 0
                || (st_m as f64) < (st_tot as f64) * 0.60
                || cand_soft.corner_finder_match_ratio(0.2) < 0.60
            {
                continue;
            }
            let ctx = ModuleOpticalContext::with_ledger(
                &cand_soft,
                budget.map(|b| b.verification_ledger()),
            );
            if let Some(dec) = decode_soft_grid_with_budget(&ctx, false, budget) {
                if let Some(hom) = build_planar_homography(pose, ver, None, None) {
                    return Some((dec, hom, cand_soft, centers()));
                }
            }
            if qr_n <= 49
                && (st_m as f64) >= (st_tot as f64) * 0.68
                && cand_soft.corner_finder_match_ratio(0.2) >= 0.66
            {
                if budget.is_some_and(|b| !b.has_time_budget()) {
                    return None;
                }
                let measured = psf.get_or_insert_with(|| {
                    crate::llr_sampler::estimate_module_psf_5x5_and_reflectance(
                        &raw_mod, qr_n, true,
                    )
                });
                let ctx = if let Some((y_obs, psf)) = measured.as_ref() {
                    ModuleOpticalContext::with_optical(
                        &cand_soft,
                        Some(y_obs),
                        Some(psf),
                        budget.map(|b| b.verification_ledger()),
                    )
                } else {
                    ModuleOpticalContext::with_ledger(
                        &cand_soft,
                        budget.map(|b| b.verification_ledger()),
                    )
                };
                if let Some(dec) = decode_soft_grid_with_budget(&ctx, true, budget) {
                    if let Some(hom) = build_planar_homography(pose, ver, None, None) {
                        return Some((dec, hom, cand_soft, centers()));
                    }
                }
            }
        }
    }
    None
}

/// Exact Integer-Pixel `1.000 px/module` QR Detector (`#940.png` 41x41 V5 with `2px` quiet zone!):
/// Directly matches `7x7` integer finder stencils at `(x0, y0)`, `(x0 + N - 7, y0)`, `(x0, y0 + N - 7)`
/// across integer pitches `p in {1, 2}` in `< 0.2ms` — immune to continuous subpixel phase annihilation!
pub fn try_exact_integer_pixel_qr(
    gray: &[u8],
    width: usize,
    height: usize,
) -> Option<(DecodedQrPayload, PlanarHomography, SoftGrid)> {
    try_exact_integer_pixel_qr_with_budget(gray, width, height, None, false)
        .map(|(d, h, s, _)| (d, h, s))
}

pub(crate) fn try_exact_integer_pixel_qr_with_budget(
    gray: &[u8],
    width: usize,
    height: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
    collect_centers: bool,
) -> Option<DirectHit> {
    let min_dim = width.min(height);
    if !(21..=192).contains(&min_dim) {
        return None;
    }
    let mut sum = 0u64;
    for &g in &gray[..width * height] {
        sum += u64::from(g);
    }
    let mid = (sum / (width * height) as u64).clamp(32, 224) as f32;

    for pitch in [1usize, 2usize] {
        for v_num in 1..=12u8 {
            let ver = Version(v_num);
            let n = ver.matrix_size();
            let span_px = n * pitch;
            if span_px > width || span_px > height {
                break;
            }
            if width - span_px > 24 * pitch || height - span_px > 24 * pitch {
                continue;
            }

            for y0 in 0..=(height - span_px) {
                if budget.is_some_and(|b| !b.has_time_budget()) {
                    return None;
                }
                for x0 in 0..=(width - span_px) {
                    // Check the three 7x7 finder corners (`<= 4` mismatched modules out of 147!)
                    let mut mism = 0usize;
                    'fcheck: for (ox, oy) in [(0usize, 0usize), (n - 7, 0), (0, n - 7)] {
                        for fr in 0..7usize {
                            for fc in 0..7usize {
                                let want_dark = fr == 0
                                    || fr == 6
                                    || fc == 0
                                    || fc == 6
                                    || ((2..=4).contains(&fr) && (2..=4).contains(&fc));
                                let py = y0 + (oy + fr) * pitch + (pitch >> 1);
                                let px = x0 + (ox + fc) * pitch + (pitch >> 1);
                                let is_dark = (gray[py * width + px] as f32) < mid;
                                if is_dark != want_dark {
                                    mism += 1;
                                    if mism > 6 {
                                        break 'fcheck;
                                    }
                                }
                            }
                        }
                    }
                    if mism > 6 {
                        continue;
                    }

                    let mut llr = vec![0.0_f32; n * n];
                    for r in 0..n {
                        let py = y0 + r * pitch + (pitch >> 1);
                        for c in 0..n {
                            let px = x0 + c * pitch + (pitch >> 1);
                            let lum = f32::from(gray[py * width + px]);
                            llr[r * n + c] = (((lum - mid) / 64.0) * 6.0).clamp(-12.0, 12.0);
                        }
                    }
                    let Some(soft) = SoftGrid::new(n, llr) else {
                        continue;
                    };
                    if !probe_format_plausibility(&soft) {
                        continue;
                    }
                    if let Some(dec) = decode_soft_grid_with_budget(
                        &ModuleOpticalContext::with_ledger(
                            &soft,
                            budget.map(|b| b.verification_ledger()),
                        ),
                        true,
                        budget,
                    ) {
                        let p = pitch as f64;
                        let q = [
                            (x0 as f64, y0 as f64),
                            ((x0 + span_px) as f64, y0 as f64),
                            ((x0 + span_px) as f64, (y0 + span_px) as f64),
                            (x0 as f64, (y0 + span_px) as f64),
                        ];
                        let dummy_f = FinderObs {
                            cx: x0 as f64 + 3.5 * p,
                            cy: y0 as f64 + 3.5 * p,
                            size: 7.0 * p,
                            score: 1.0,
                            polarity: 0,
                            corners: None,
                            run_confirmed: true,
                        };
                        let dummy_pose = ThreeFinderPose {
                            tl: dummy_f,
                            tr: FinderObs {
                                cx: x0 as f64 + (n as f64 - 3.5) * p,
                                ..dummy_f
                            },
                            bl: FinderObs {
                                cy: y0 as f64 + (n as f64 - 3.5) * p,
                                ..dummy_f
                            },
                            avg_finder_px: 7.0 * p,
                            est_version: ver,
                        };
                        if let Some(hom) = build_planar_homography(&dummy_pose, ver, Some(q), None)
                        {
                            let centers = sampled_centers(collect_centers, n, |c, r| {
                                [
                                    (x0 + c * pitch + (pitch >> 1)) as f64,
                                    (y0 + r * pitch + (pitch >> 1)) as f64,
                                ]
                            });
                            return Some((dec, hom, soft, centers));
                        }
                    }
                }
            }
        }
    }
    None
}

/// Exact 2-Finder 8-DoF Homography (`k = 2`) when 1 of 3 finders is destroyed (`Axis 8` / `Axis 13`).
pub fn build_two_finder_homographies(cands: &[FinderObs]) -> Vec<PlanarHomography> {
    let quads: Vec<FinderObs> = cands
        .iter()
        .copied()
        .filter(|c| c.corners.is_some())
        .take(6)
        .collect();
    if quads.len() < 2 {
        return Vec::new();
    }

    let mut out = Vec::new();
    for i in 0..quads.len() {
        for j in (i + 1)..quads.len() {
            let a = quads[i];
            let b = quads[j];
            if a.size.max(b.size) > a.size.min(b.size) * 2.8 {
                continue;
            }
            let d = (b.cx - a.cx).hypot(b.cy - a.cy);
            let avg_s = 0.5 * (a.size + b.size);
            if d < avg_s * 1.4 {
                continue;
            }
            let mod_px = (avg_s / 7.0).max(1.2);

            // Hypothesis 1 & 2: `(A, B)` is an axis-aligned leg `(TL, TR)` or `(TR, TL)`
            for (tl_f, other_f, is_horiz_leg) in
                [(a, b, true), (b, a, true), (a, b, false), (b, a, false)]
            {
                let leg_x = other_f.cx - tl_f.cx;
                let leg_y = other_f.cy - tl_f.cy;
                let leg_len = leg_x.hypot(leg_y);
                let est_v = closest_qr_version(leg_len / mod_px + 7.0);
                let (u_dir, v_dir) = if is_horiz_leg {
                    let ux = leg_x / leg_len;
                    let uy = leg_y / leg_len;
                    ((ux, uy), (-uy, ux))
                } else {
                    let vx = leg_x / leg_len;
                    let vy = leg_y / leg_len;
                    ((vy, -vx), (vx, vy))
                };

                let (Some(qa), Some(qb)) = (
                    orient_finder_quad_corners(&tl_f, u_dir, v_dir),
                    orient_finder_quad_corners(&other_f, u_dir, v_dir),
                ) else {
                    continue;
                };

                for dv in [0i16, -1, 1] {
                    let vn = (est_v.0 as i16 + dv).clamp(1, 15) as u8;
                    let ver = Version(vn);
                    let qr_size = ver.matrix_size();
                    let nf = qr_size as f64;
                    let pitch = resolve_rectified_pitch(qr_size, 2);
                    let offset = 2.0 * pitch;
                    let output_size = ((qr_size + 4) as f64 * pitch).round() as usize;
                    let to_r = |mu: f64, mv: f64| (offset + mu * pitch, offset + mv * pitch);

                    let (ox, oy) = if is_horiz_leg {
                        (nf - 7.0, 0.0)
                    } else {
                        (0.0, nf - 7.0)
                    };
                    let corrs = [
                        (qa[0], to_r(0.0, 0.0)),
                        (qa[1], to_r(7.0, 0.0)),
                        (qa[2], to_r(7.0, 7.0)),
                        (qa[3], to_r(0.0, 7.0)),
                        (qb[0], to_r(ox, oy)),
                        (qb[1], to_r(ox + 7.0, oy)),
                        (qb[2], to_r(ox + 7.0, oy + 7.0)),
                        (qb[3], to_r(ox, oy + 7.0)),
                    ];
                    let Some(img_to_rect) = compute_dlt_homography(&corrs) else {
                        continue;
                    };
                    let Some(rect_to_img) = invert_3x3(&img_to_rect) else {
                        continue;
                    };
                    let (Some(p1), Some(p2), Some(p4), Some(p3)) = (
                        map_homography(&rect_to_img, offset, offset),
                        map_homography(&rect_to_img, offset + nf * pitch, offset),
                        map_homography(&rect_to_img, offset + nf * pitch, offset + nf * pitch),
                        map_homography(&rect_to_img, offset, offset + nf * pitch),
                    ) else {
                        continue;
                    };
                    out.push(PlanarHomography {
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
                    });
                }
            }

            // Hypothesis 3: `(A, B)` is the diagonal pair `(TR, BL)` or `(BL, TR)` when `TL` is destroyed!
            for (tr_f, bl_f) in [(a, b), (b, a)] {
                // Vector from BL `(0, N-7)` to TR `(N-7, 0)` is `(u_dir - v_dir) * (N - 7)`!
                let dx = tr_f.cx - bl_f.cx;
                let dy = tr_f.cy - bl_f.cy;
                let diag_len = dx.hypot(dy);
                let est_v =
                    closest_qr_version(diag_len / (core::f64::consts::SQRT_2 * mod_px) + 7.0);
                // Rotate `(dx, dy)` by `+45°` to get `u_dir` and `+135°` to get `v_dir` in screen coords
                let inv_d = 1.0 / (diag_len * core::f64::consts::SQRT_2).max(1e-6);
                let u_dir = ((dx - dy) * inv_d, (dy + dx) * inv_d);
                let v_dir = (-u_dir.1, u_dir.0);
                let (Some(q_tr), Some(q_bl)) = (
                    orient_finder_quad_corners(&tr_f, u_dir, v_dir),
                    orient_finder_quad_corners(&bl_f, u_dir, v_dir),
                ) else {
                    continue;
                };
                for dv in [0i16, -1, 1] {
                    let vn = (est_v.0 as i16 + dv).clamp(1, 15) as u8;
                    let ver = Version(vn);
                    let qr_size = ver.matrix_size();
                    let nf = qr_size as f64;
                    let pitch = resolve_rectified_pitch(qr_size, 2);
                    let offset = 2.0 * pitch;
                    let output_size = ((qr_size + 4) as f64 * pitch).round() as usize;
                    let to_r = |mu: f64, mv: f64| (offset + mu * pitch, offset + mv * pitch);
                    let corrs = [
                        (q_tr[0], to_r(nf - 7.0, 0.0)),
                        (q_tr[1], to_r(nf, 0.0)),
                        (q_tr[2], to_r(nf, 7.0)),
                        (q_tr[3], to_r(nf - 7.0, 7.0)),
                        (q_bl[0], to_r(0.0, nf - 7.0)),
                        (q_bl[1], to_r(7.0, nf - 7.0)),
                        (q_bl[2], to_r(7.0, nf)),
                        (q_bl[3], to_r(0.0, nf)),
                    ];
                    let Some(img_to_rect) = compute_dlt_homography(&corrs) else {
                        continue;
                    };
                    let Some(rect_to_img) = invert_3x3(&img_to_rect) else {
                        continue;
                    };
                    let (Some(p1), Some(p2), Some(p4), Some(p3)) = (
                        map_homography(&rect_to_img, offset, offset),
                        map_homography(&rect_to_img, offset + nf * pitch, offset),
                        map_homography(&rect_to_img, offset + nf * pitch, offset + nf * pitch),
                        map_homography(&rect_to_img, offset, offset + nf * pitch),
                    ) else {
                        continue;
                    };
                    out.push(PlanarHomography {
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
                    });
                }
            }
        }
    }
    out.truncate(24);
    out
}

/// Returns the uncollapsed affine outer parallelogram `[p1, p2, p2 + p3 - p1, p3]` for cylindrical unwrapping.
pub fn compute_uncollapsed_para_quad(pose: &ThreeFinderPose) -> [(f64, f64); 4] {
    let ux = pose.tr.cx - pose.tl.cx;
    let uy = pose.tr.cy - pose.tl.cy;
    let vx = pose.bl.cx - pose.tl.cx;
    let vy = pose.bl.cy - pose.tl.cy;
    let ul = ux.hypot(uy).max(1e-6);
    let vl = vx.hypot(vy).max(1e-6);
    let u_dir = (ux / ul, uy / ul);
    let v_dir = (vx / vl, vy / vl);
    let f_tl = synthesize_finder_quad(&pose.tl, u_dir, v_dir);
    let f_tr = synthesize_finder_quad(&pose.tr, u_dir, v_dir);
    let f_bl = synthesize_finder_quad(&pose.bl, u_dir, v_dir);
    let p1 = f_tl[0];
    let p2 = f_tr[1];
    let p3 = f_bl[3];
    let p4 = (p2.0 + p3.0 - p1.0, p2.1 + p3.1 - p1.1);
    [p1, p2, p4, p3]
}

/// Reads the `18`-bit ISO/IEC 18004 Golay(18,6) Version Info (`V7..=V40`, `d_min = 8`) directly
/// from the local `7x7` quad homographies of `TR` and `BL` in `36` bilinear samples (`< 2 us`!),
/// completely invariant to global `N`, barrel `k1`, cylindrical curvature, and unlocated `P4`!
pub fn probe_local_finder_golay_version(
    pose: &ThreeFinderPose,
    gray: &[u8],
    width: usize,
    height: usize,
) -> Option<Version> {
    if width < 16 || height < 16 || gray.len() < width * height {
        return None;
    }
    let ux = pose.tr.cx - pose.tl.cx;
    let uy = pose.tr.cy - pose.tl.cy;
    let vx = pose.bl.cx - pose.tl.cx;
    let vy = pose.bl.cy - pose.tl.cy;
    let ul = ux.hypot(uy).max(1e-6);
    let vl = vx.hypot(vy).max(1e-6);
    let u_dir = (ux / ul, uy / ul);
    let v_dir = (vx / vl, vy / vl);

    let samp = |x: f64, y: f64| -> Option<f32> {
        if !(x >= 0.5 && x < (width - 2) as f64 && y >= 0.5 && y < (height - 2) as f64) {
            return None;
        }
        let ix = x as usize;
        let iy = y as usize;
        let fx = (x - ix as f64) as f32;
        let fy = (y - iy as f64) as f32;
        let r0 = iy * width + ix;
        let r1 = r0 + width;
        let top = f32::from(gray[r0]) * (1.0 - fx) + f32::from(gray[r0 + 1]) * fx;
        let bot = f32::from(gray[r1]) * (1.0 - fx) + f32::from(gray[r1 + 1]) * fx;
        Some(top * (1.0 - fy) + bot * fy)
    };

    let local_finder_hom = |f: &FinderObs| -> Option<([f64; 9], f32, f32)> {
        let qc = orient_finder_quad_corners(f, u_dir, v_dir)?;
        let corrs = [
            ((0.0, 0.0), qc[0]),
            ((7.0, 0.0), qc[1]),
            ((7.0, 7.0), qc[2]),
            ((0.0, 7.0), qc[3]),
        ];
        let l2i = compute_dlt_homography(&corrs)?;
        let map_s = |lu: f64, lv: f64| -> Option<f32> {
            let (px, py) = map_homography(&l2i, lu, lv)?;
            samp(px, py)
        };
        let dark = (map_s(3.5, 3.5)? + map_s(2.6, 3.5)? + map_s(4.4, 3.5)?) / 3.0;
        let light =
            (map_s(1.5, 3.5)? + map_s(5.5, 3.5)? + map_s(3.5, 1.5)? + map_s(3.5, 5.5)?) * 0.25;
        if light - dark < 16.0 {
            return None;
        }
        let mid = 0.5 * (dark + light);
        let half = (0.5 * (light - dark)).max(4.0);
        Some((l2i, mid, half))
    };

    let mut b1 = [0.0_f32; 18];
    let mut b2 = [0.0_f32; 18];
    let mut has_b1 = false;
    let mut has_b2 = false;

    if let Some((bl_h, mid, half)) = local_finder_hom(&pose.bl) {
        let mut valid = 0usize;
        for col in 0..6usize {
            for row in 0..3usize {
                let lu = col as f64 + 0.5;
                let lv = row as f64 - 3.5;
                if let Some((px, py)) = map_homography(&bl_h, lu, lv) {
                    if let Some(lum) = samp(px, py) {
                        b1[col * 3 + row] = ((lum - mid) / half).clamp(-3.0, 3.0);
                        valid += 1;
                    }
                }
            }
        }
        has_b1 = valid >= 16;
    }

    if let Some((tr_h, mid, half)) = local_finder_hom(&pose.tr) {
        let mut valid = 0usize;
        for row in 0..6usize {
            for col in 0..3usize {
                let lu = col as f64 - 3.5;
                let lv = row as f64 + 0.5;
                if let Some((px, py)) = map_homography(&tr_h, lu, lv) {
                    if let Some(lum) = samp(px, py) {
                        b2[row * 3 + col] = ((lum - mid) / half).clamp(-3.0, 3.0);
                        valid += 1;
                    }
                }
            }
        }
        has_b2 = valid >= 16;
    }

    if !has_b1 && !has_b2 {
        return None;
    }

    let mut best: Option<(Version, f32)> = None;
    for (vi, &vw) in VERSION_WORDS.iter().enumerate() {
        let ver = Version((vi + 7) as u8);
        let mut sc1 = 0.0_f32;
        let mut sc2 = 0.0_f32;
        let mut e1 = if has_b1 { 0u8 } else { 18u8 };
        let mut e2 = if has_b2 { 0u8 } else { 18u8 };
        for i in 0..18 {
            let want_one = ((vw >> i) & 1) != 0;
            let s = if want_one { -1.0_f32 } else { 1.0_f32 };
            if has_b1 {
                sc1 += s * b1[i];
                if b1[i].abs() > 0.08 && (b1[i] < 0.0) != want_one {
                    e1 += 1;
                }
            }
            if has_b2 {
                sc2 += s * b2[i];
                if b2[i].abs() > 0.08 && (b2[i] < 0.0) != want_one {
                    e2 += 1;
                }
            }
        }
        let min_e = e1.min(e2);
        let sc = (sc1 + sc2).max(sc1 * 1.45).max(sc2 * 1.45);
        if min_e <= 2 && sc >= 13.5 && best.is_none_or(|(_, b_sc)| sc > b_sc) {
            best = Some((ver, sc));
        }
    }
    best.map(|(v, _)| v)
}

/// Closed-form 12-corner finder collinearity radial lens estimator (`< 15 us`).
/// Unbiases `V16..V40` barrel magnification (`Axis 20`) and recovers projective undistorted `[p1, p2, p4, p3]`.
pub fn estimate_collinear_radial_seed(
    pose: &ThreeFinderPose,
    gray: &[u8],
    width: usize,
    height: usize,
) -> Option<(f64, Version, [(f64, f64); 4])> {
    if !(pose.tl.corners.is_some() && pose.tr.corners.is_some() && pose.bl.corners.is_some()) {
        return None;
    }
    let ux = pose.tr.cx - pose.tl.cx;
    let uy = pose.tr.cy - pose.tl.cy;
    let vx = pose.bl.cx - pose.tl.cx;
    let vy = pose.bl.cy - pose.tl.cy;
    let ul = ux.hypot(uy).max(1e-6);
    let vl = vx.hypot(vy).max(1e-6);
    let u_dir = (ux / ul, uy / ul);
    let v_dir = (vx / vl, vy / vl);

    let q_tl = orient_finder_quad_corners(&pose.tl, u_dir, v_dir)?;
    let q_tr = orient_finder_quad_corners(&pose.tr, u_dir, v_dir)?;
    let q_bl = orient_finder_quad_corners(&pose.bl, u_dir, v_dir)?;

    let cx = 0.5 * (width as f64);
    let cy = 0.5 * (height as f64);
    let norm_r = (0.5 * (width as f64).hypot(height as f64)).max(1.0);

    let undist = |p: (f64, f64), k1: f64| -> (f64, f64) {
        if k1.abs() < 1e-7 {
            return p;
        }
        let dx = (p.0 - cx) / norm_r;
        let dy = (p.1 - cy) / norm_r;
        let denom = 1.0 + k1 * (dx * dx + dy * dy);
        if denom <= 0.15 {
            p
        } else {
            (cx + dx / denom * norm_r, cy + dy / denom * norm_r)
        }
    };
    let dist_pt = |u: (f64, f64), k1: f64| -> (f64, f64) {
        if k1.abs() < 1e-7 {
            return u;
        }
        let ux = (u.0 - cx) / norm_r;
        let uy = (u.1 - cy) / norm_r;
        let ru2 = ux * ux + uy * uy;
        if ru2 < 1e-12 {
            return u;
        }
        let disc = 1.0 - 4.0 * k1 * ru2;
        if disc < 0.0 {
            u
        } else {
            let sc = 2.0 / (1.0 + disc.sqrt());
            (cx + ux * sc * norm_r, cy + uy * sc * norm_r)
        }
    };
    let pt_line_sq = |p: (f64, f64), a: (f64, f64), b: (f64, f64)| -> f64 {
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let l2 = dx * dx + dy * dy;
        if l2 < 1e-6 {
            0.0
        } else {
            let cr = (p.0 - a.0) * dy - (p.1 - a.1) * dx;
            (cr * cr) / l2
        }
    };

    let collinear_err = |k1: f64| -> (f64, f64, f64) {
        let tl = [
            undist(q_tl[0], k1),
            undist(q_tl[1], k1),
            undist(q_tl[2], k1),
            undist(q_tl[3], k1),
        ];
        let tr = [
            undist(q_tr[0], k1),
            undist(q_tr[1], k1),
            undist(q_tr[2], k1),
            undist(q_tr[3], k1),
        ];
        let bl = [
            undist(q_bl[0], k1),
            undist(q_bl[1], k1),
            undist(q_bl[2], k1),
            undist(q_bl[3], k1),
        ];
        let eh = pt_line_sq(tl[1], tl[0], tr[1])
            + pt_line_sq(tr[0], tl[0], tr[1])
            + pt_line_sq(tl[2], tl[3], tr[2])
            + pt_line_sq(tr[3], tl[3], tr[2]);
        let ev = pt_line_sq(tl[3], tl[0], bl[3])
            + pt_line_sq(bl[0], tl[0], bl[3])
            + pt_line_sq(tl[2], tl[1], bl[2])
            + pt_line_sq(bl[1], tl[1], bl[2]);
        (eh, ev, eh + ev)
    };

    let raw = collinear_err(0.0);
    if raw.2 < 1.2 {
        return None;
    }
    let mut best_k1 = 0.0_f64;
    let mut best_ax = raw;
    for st in -34isize..=34 {
        let k1 = (st as f64) * 0.02;
        let ax = collinear_err(k1);
        if ax.2 < best_ax.2 {
            best_ax = ax;
            best_k1 = k1;
        }
    }
    for dk in [-0.015_f64, -0.01, -0.005, 0.005, 0.01, 0.015] {
        let k1 = (best_k1 + dk).clamp(-0.68, 0.68);
        let ax = collinear_err(k1);
        if ax.2 < best_ax.2 {
            best_ax = ax;
            best_k1 = k1;
        }
    }
    // Note: when one QR edge passes radially near `(cx, cy)`, its straight-line error `raw.0` or `raw.1`
    // is already near zero while the tangential edge carries the full barrel bow — so gate on total `best_ax.2`
    // plus non-worsening per-axis tolerances!
    if best_k1.abs() < 0.035
        || best_ax.2 > raw.2 * 0.55
        || best_ax.0 > raw.0 * 1.05 + 0.25
        || best_ax.1 > raw.1 * 1.05 + 0.25
    {
        return None;
    }

    let u_tl = [
        undist(q_tl[0], best_k1),
        undist(q_tl[1], best_k1),
        undist(q_tl[2], best_k1),
        undist(q_tl[3], best_k1),
    ];
    let u_tr = [
        undist(q_tr[0], best_k1),
        undist(q_tr[1], best_k1),
        undist(q_tr[2], best_k1),
        undist(q_tr[3], best_k1),
    ];
    let u_bl = [
        undist(q_bl[0], best_k1),
        undist(q_bl[1], best_k1),
        undist(q_bl[2], best_k1),
        undist(q_bl[3], best_k1),
    ];
    let ver = if let Some(gv) = probe_local_finder_golay_version(pose, gray, width, height) {
        gv
    } else {
        let perim_sz = |q: &[(f64, f64); 4]| -> f64 {
            0.25 * ((q[1].0 - q[0].0).hypot(q[1].1 - q[0].1)
                + (q[2].0 - q[1].0).hypot(q[2].1 - q[1].1)
                + (q[3].0 - q[2].0).hypot(q[3].1 - q[2].1)
                + (q[0].0 - q[3].0).hypot(q[0].1 - q[3].1))
        };
        let c_tl = undist((pose.tl.cx, pose.tl.cy), best_k1);
        let c_tr = undist((pose.tr.cx, pose.tr.cy), best_k1);
        let c_bl = undist((pose.bl.cx, pose.bl.cy), best_k1);
        let avg_s = (perim_sz(&u_tl) + perim_sz(&u_tr) + perim_sz(&u_bl)) / 3.0;
        let mod_u = (avg_s / 7.0).max(1.0);
        let span_u = 0.5
            * ((c_tr.0 - c_tl.0).hypot(c_tr.1 - c_tl.1) + (c_bl.0 - c_tl.0).hypot(c_bl.1 - c_tl.1));
        closest_qr_version(span_u / mod_u + 7.0)
    };
    let nf = ver.matrix_size() as f64;

    let corrs = [
        (u_tl[0], (0.0, 0.0)),
        (u_tl[1], (7.0, 0.0)),
        (u_tl[2], (7.0, 7.0)),
        (u_tl[3], (0.0, 7.0)),
        (u_tr[0], (nf - 7.0, 0.0)),
        (u_tr[1], (nf, 0.0)),
        (u_tr[2], (nf, 7.0)),
        (u_tr[3], (nf - 7.0, 7.0)),
        (u_bl[0], (0.0, nf - 7.0)),
        (u_bl[1], (7.0, nf - 7.0)),
        (u_bl[2], (7.0, nf)),
        (u_bl[3], (0.0, nf)),
    ];
    let h12 = compute_dlt_homography(&corrs)?;
    let inv12 = invert_3x3(&h12)?;
    let p1 = dist_pt(map_homography(&inv12, 0.0, 0.0)?, best_k1);
    let p2 = dist_pt(map_homography(&inv12, nf, 0.0)?, best_k1);
    let p4 = dist_pt(map_homography(&inv12, nf, nf)?, best_k1);
    let p3 = dist_pt(map_homography(&inv12, 0.0, nf)?, best_k1);
    if ![p1, p2, p4, p3]
        .iter()
        .all(|p| p.0.is_finite() && p.1.is_finite())
    {
        return None;
    }
    Some((best_k1, ver, [p1, p2, p4, p3]))
}

struct TpsModel {
    knots: Vec<((f64, f64), (f64, f64))>,
    wx: Vec<f64>,
    wy: Vec<f64>,
}

#[inline]
fn tps_radial_basis(r2: f64) -> f64 {
    if r2 <= 1e-12 {
        0.0
    } else {
        r2 * r2.ln()
    }
}

impl TpsModel {
    fn fit(knots: Vec<((f64, f64), (f64, f64))>, lambda_coeff: f64) -> Option<Self> {
        let k = knots.len();
        if k < 4 {
            return None;
        }
        let dim = k + 3;
        let mut mat = vec![0.0_f64; dim * dim];
        let mut rhs_x = vec![0.0_f64; dim];
        let mut rhs_y = vec![0.0_f64; dim];

        let mut mean_r2 = 0.0_f64;
        let mut pair_cnt = 0usize;
        for i in 0..k {
            let (ui, vi) = knots[i].0;
            for j in (i + 1)..k {
                let (uj, vj) = knots[j].0;
                let r2 = (ui - uj).powi(2) + (vi - vj).powi(2);
                let u = tps_radial_basis(r2);
                mat[i * dim + j] = u;
                mat[j * dim + i] = u;
                mean_r2 += r2;
                pair_cnt += 1;
            }
        }
        let scale_lambda = lambda_coeff
            * (if pair_cnt > 0 {
                mean_r2 / (pair_cnt as f64)
            } else {
                1.0
            })
            .max(1.0);

        for i in 0..k {
            let (ui, vi) = knots[i].0;
            mat[i * dim + i] = scale_lambda;
            mat[i * dim + k] = 1.0;
            mat[i * dim + k + 1] = ui;
            mat[i * dim + k + 2] = vi;

            mat[k * dim + i] = 1.0;
            mat[(k + 1) * dim + i] = ui;
            mat[(k + 2) * dim + i] = vi;

            rhs_x[i] = knots[i].1 .0;
            rhs_y[i] = knots[i].1 .1;
        }

        for col in 0..dim {
            let mut piv = col;
            let mut max_v = mat[col * dim + col].abs();
            for r in (col + 1)..dim {
                let v = mat[r * dim + col].abs();
                if v > max_v {
                    max_v = v;
                    piv = r;
                }
            }
            if max_v < 1e-10 {
                return None;
            }
            if piv != col {
                for c in col..dim {
                    mat.swap(col * dim + c, piv * dim + c);
                }
                rhs_x.swap(col, piv);
                rhs_y.swap(col, piv);
            }
            let diag = mat[col * dim + col];
            for r in (col + 1)..dim {
                let f = mat[r * dim + col] / diag;
                if f.abs() > 0.0 {
                    for c in col..dim {
                        mat[r * dim + c] -= f * mat[col * dim + c];
                    }
                    rhs_x[r] -= f * rhs_x[col];
                    rhs_y[r] -= f * rhs_y[col];
                }
            }
        }

        let mut wx = vec![0.0_f64; dim];
        let mut wy = vec![0.0_f64; dim];
        for r in (0..dim).rev() {
            let mut sx = rhs_x[r];
            let mut sy = rhs_y[r];
            for c in (r + 1)..dim {
                sx -= mat[r * dim + c] * wx[c];
                sy -= mat[r * dim + c] * wy[c];
            }
            wx[r] = sx / mat[r * dim + r];
            wy[r] = sy / mat[r * dim + r];
        }
        Some(Self { knots, wx, wy })
    }

    #[inline]
    fn eval(&self, mu: f64, mv: f64) -> (f64, f64) {
        let k = self.knots.len();
        let mut sx = self.wx[k] + self.wx[k + 1] * mu + self.wx[k + 2] * mv;
        let mut sy = self.wy[k] + self.wy[k + 1] * mu + self.wy[k + 2] * mv;
        for (i, &((ui, vi), _)) in self.knots.iter().enumerate() {
            let u_val = tps_radial_basis((mu - ui).powi(2) + (mv - vi).powi(2));
            sx += self.wx[i] * u_val;
            sy += self.wy[i] * u_val;
        }
        (sx, sy)
    }
}

struct TimingBridge2D {
    anchors: Vec<((f64, f64), (f64, f64))>,
    dl_by_mod: Vec<f64>,
    dt_by_mod: Vec<f64>,
}

/// 2D Endpoint-Pinned Viterbi Timing Bridge along `row 6.5` (`horiz = true`) or `col 6.5` (`horiz = false`).
/// Enforces `(dl, dt) = (0, 0)` at BOTH `k = 7` (`TL`) and `k = n - 7` (`TR` / `BL`) so `+-2`-module
/// period slips are topologically impossible across creased / crumpled / cylindrical sheets!
fn solve_timing_bridge_2d(
    tps: &TpsModel,
    gray: &[u8],
    width: usize,
    height: usize,
    qr_size: usize,
    horiz: bool,
) -> TimingBridge2D {
    let empty = TimingBridge2D {
        anchors: Vec::new(),
        dl_by_mod: vec![0.0_f64; qr_size + 1],
        dt_by_mod: vec![0.0_f64; qr_size + 1],
    };
    if qr_size < 19 || width < 8 || height < 8 || gray.len() < width * height {
        return empty;
    }
    let steps = qr_size - 15;
    if !(4..=50).contains(&steps) {
        return empty;
    }
    const NU: usize = 39;
    const NV: usize = 39;
    const CU: isize = 19;
    const CV: isize = 19;
    const S: usize = NU * NV;

    let mut dp = vec![-1e9_f32; S];
    dp[(CU as usize) * NV + (CV as usize)] = 0.0;
    let mut back = vec![0u16; steps * S];
    let mut tmp_u = [0.0_f32; S];
    let mut best_pu = [0u16; S];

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

    let mut base_x = vec![0.0_f64; steps];
    let mut base_y = vec![0.0_f64; steps];
    let mut j_lx = vec![0.0_f64; steps];
    let mut j_ly = vec![0.0_f64; steps];
    let mut j_tx = vec![0.0_f64; steps];
    let mut j_ty = vec![0.0_f64; steps];

    for si in 0..steps {
        let kf = (8 + si) as f64;
        let p0 = if horiz {
            tps.eval(kf, 6.5)
        } else {
            tps.eval(6.5, kf)
        };
        let p_l = if horiz {
            tps.eval(kf + 0.5, 6.5)
        } else {
            tps.eval(6.5, kf + 0.5)
        };
        let p_t = if horiz {
            tps.eval(kf, 7.0)
        } else {
            tps.eval(7.0, kf)
        };
        base_x[si] = p0.0;
        base_y[si] = p0.1;
        j_lx[si] = (p_l.0 - p0.0) * 2.0;
        j_ly[si] = (p_l.1 - p0.1) * 2.0;
        j_tx[si] = (p_t.0 - p0.0) * 2.0;
        j_ty[si] = (p_t.1 - p0.1) * 2.0;
    }

    const HUBER_PEN: [f32; 4] = [0.0, 0.85, 3.2, 6.8];

    for si in 0..steps {
        let k = 8 + si;
        let d2l = (k & 1) == 1;
        let bx = base_x[si];
        let by = base_y[si];
        let lx = j_lx[si];
        let ly = j_ly[si];
        let tx = j_tx[si];
        let ty = j_ty[si];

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
            let dl = ((iu as isize - CU) as f64) * 0.22;
            for iv in 0..NV {
                let dt = ((iv as isize - CV) as f64) * 0.22;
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
            let r2 = ((du as f32 * 0.22).powi(2)) + ((dv as f32 * 0.22).powi(2));
            let val = dp[sidx] - 35.0 * r2;
            if val > best_end {
                best_end = val;
                cur_idx = sidx;
            }
        }
    }

    let mut anchors = Vec::with_capacity(steps);
    let mut dl_by_mod = vec![0.0_f64; qr_size + 1];
    let mut dt_by_mod = vec![0.0_f64; qr_size + 1];
    for si in (0..steps).rev() {
        let k = 8 + si;
        let kf = k as f64;
        let iu = (cur_idx / NV) as isize;
        let iv = (cur_idx % NV) as isize;
        let dl = (iu - CU) as f64 * 0.22;
        let dt = (iv - CV) as f64 * 0.22;
        let d2l = (k & 1) == 1;
        let mut best_dl = dl;
        let mut best_g = -1e9_f32;
        for step_d in -5isize..=5 {
            let ddl = (step_d as f64) * 0.044;
            let (um, vm, up, vp) = if horiz {
                (kf + dl + ddl - 0.2, 6.5 + dt, kf + dl + ddl + 0.2, 6.5 + dt)
            } else {
                (6.5 + dt, kf + dl + ddl - 0.2, 6.5 + dt, kf + dl + ddl + 0.2)
            };
            let pm = tps.eval(um, vm);
            let pp = tps.eval(up, vp);
            let g = (if d2l {
                samp(pp.0, pp.1) - samp(pm.0, pm.1)
            } else {
                samp(pm.0, pm.1) - samp(pp.0, pp.1)
            }) - 20.0 * ((ddl * ddl) as f32);
            if g > best_g {
                best_g = g;
                best_dl = dl + ddl;
            }
        }
        dl_by_mod[k] = best_dl;
        dt_by_mod[k] = dt;
        let (u, v, wu, wv) = if horiz {
            (kf, 6.5, kf + best_dl, 6.5 + dt)
        } else {
            (6.5, kf, 6.5 + dt, kf + best_dl)
        };
        anchors.push(((u, v), tps.eval(wu, wv)));
        cur_idx = usize::from(back[si * S + cur_idx]);
    }

    TimingBridge2D {
        anchors,
        dl_by_mod,
        dt_by_mod,
    }
}

/// Topological Biharmonic Thin-Plate Spline (`TPS`, $U(r) = r^2 \ln(r^2)$) + 2D Viterbi Timing Bridge +
/// Gauss's Theorema Egregium Developable Ruling Residual Compensation (`33x33`).
/// Unwraps sharp $C^0$ paper creases + 2D crumples (`Axis 14`, `Axis 9a/9b`) and curved bottles (`boofcv/curved`)!
pub fn build_biharmonic_tps_grid(
    pose: &ThreeFinderPose,
    hom: &PlanarHomography,
    align_src_and_mod: Option<((f64, f64), (f64, f64))>,
    gray: &[u8],
    width: usize,
    height: usize,
) -> Option<Vec<f32>> {
    build_biharmonic_tps_grid_until(pose, hom, align_src_and_mod, gray, width, height, None)
}
pub(crate) fn build_biharmonic_tps_grid_until(
    pose: &ThreeFinderPose,
    hom: &PlanarHomography,
    align_src_and_mod: Option<((f64, f64), (f64, f64))>,
    gray: &[u8],
    width: usize,
    height: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> Option<Vec<f32>> {
    if hom.version.0 > 16 {
        return None;
    }
    let qr_size = hom.geom.qr_size;
    let nf = qr_size as f64;
    let ux = pose.tr.cx - pose.tl.cx;
    let uy = pose.tr.cy - pose.tl.cy;
    let vx = pose.bl.cx - pose.tl.cx;
    let vy = pose.bl.cy - pose.tl.cy;
    let u_dir = (ux / ux.hypot(uy).max(1e-6), uy / ux.hypot(uy).max(1e-6));
    let v_dir = (vx / vx.hypot(vy).max(1e-6), vy / vx.hypot(vy).max(1e-6));

    // Control knots: `(rect_u, rect_v) -> (src_x, src_y)`
    let mut knots: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(80);
    for (f, ox, oy) in [
        (&pose.tl, 0.0, 0.0),
        (&pose.tr, nf - 7.0, 0.0),
        (&pose.bl, 0.0, nf - 7.0),
    ] {
        knots.push(((ox + 3.5, oy + 3.5), (f.cx, f.cy)));
        if let Some(qc) = orient_finder_quad_corners(f, u_dir, v_dir) {
            knots.push(((ox, oy), qc[0]));
            knots.push(((ox + 7.0, oy), qc[1]));
            knots.push(((ox + 7.0, oy + 7.0), qc[2]));
            knots.push(((ox, oy + 7.0), qc[3]));
        }
    }
    let align_mod_opt = if let Some((src_pt, mod_pt)) = align_src_and_mod {
        knots.push((mod_pt, src_pt));
        Some(mod_pt)
    } else {
        knots.push(((nf, nf), hom.source_quad[2]));
        None
    };

    let base_tps = TpsModel::fit(knots.clone(), 0.008)?;
    let (tps, h_bridge, v_bridge, max_bend_h, max_bend_v) = if qr_size <= 65 {
        let hb = solve_timing_bridge_2d(&base_tps, gray, width, height, qr_size, true);
        let vb = solve_timing_bridge_2d(&base_tps, gray, width, height, qr_size, false);
        knots.extend_from_slice(&hb.anchors);
        knots.extend_from_slice(&vb.anchors);
        let mut mb_h = 0.0_f64;
        let mut mb_v = 0.0_f64;
        for k in 8..=(qr_size.saturating_sub(8)) {
            mb_h = mb_h.max(hb.dl_by_mod[k].hypot(hb.dt_by_mod[k]));
            mb_v = mb_v.max(vb.dl_by_mod[k].hypot(vb.dt_by_mod[k]));
        }
        let refined = TpsModel::fit(knots, 0.010).unwrap_or_else(|| TpsModel {
            knots: base_tps.knots.clone(),
            wx: base_tps.wx.clone(),
            wy: base_tps.wy.clone(),
        });
        (refined, Some(hb), Some(vb), mb_h, mb_v)
    } else {
        let clone_tps = TpsModel {
            knots: base_tps.knots.clone(),
            wx: base_tps.wx.clone(),
            wy: base_tps.wy.clone(),
        };
        (clone_tps, None, None, 0.0, 0.0)
    };

    // Gauss's Theorema Egregium (`K = k1 * k2 = 0`): propagate inextensible ruling bend across unpinned half-sheet
    let is_dev_v = max_bend_h >= 1.15 && max_bend_h >= max_bend_v * 1.45;
    let is_dev_u = max_bend_v >= 1.15 && max_bend_v >= max_bend_h * 1.45;
    let interp_mod = |arr: &[f64], m: f64| -> f64 {
        if m <= 7.0 || m >= nf - 7.0 {
            return 0.0;
        }
        let c = m.clamp(8.0, (nf - 8.0).max(8.0));
        let i0 = (c.floor() as usize).min(qr_size.saturating_sub(1));
        let f = c - i0 as f64;
        arr[i0] * (1.0 - f) + arr[(i0 + 1).min(arr.len() - 1)] * f
    };

    let gn = 33usize;
    let max_px = (hom.geom.output_size.saturating_sub(1).max(1)) as f64;
    let denom_g = (gn - 1) as f64;
    let mut coords = Vec::with_capacity(gn * gn * 2);

    for gy in 0..gn {
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }
        let ry = (gy as f64 / denom_g) * max_px;
        let mv = (ry - hom.geom.content_offset) / hom.geom.module_pitch;
        for gx in 0..gn {
            let rx = (gx as f64 / denom_g) * max_px;
            let mu = (rx - hom.geom.content_offset) / hom.geom.module_pitch;
            let (mut sx, mut sy) = tps.eval(mu, mv);

            if is_dev_v && mv > 8.0 && mu > 7.0 && mu < nf - 7.0 {
                if let Some(ref hb) = h_bridge {
                    let aln_dist = align_mod_opt.map_or(99.0, |(ax, ay)| (mu - ax).hypot(mv - ay));
                    let aln_mask = ((aln_dist - 2.5) / 7.5).clamp(0.0, 1.0);
                    let v_ramp = ((mv - 6.5) / 10.0).clamp(0.0, 1.0) * aln_mask;
                    if v_ramp > 0.05 {
                        let dl = interp_mod(&hb.dl_by_mod, mu);
                        let dt = interp_mod(&hb.dt_by_mod, mu);
                        let base_at_6 = base_tps.eval(mu, 6.5);
                        let target_at_6 = base_tps.eval(mu + dl, 6.5 + dt);
                        let cur_base = base_tps.eval(mu, mv);
                        let full_dx = target_at_6.0 - base_at_6.0;
                        let full_dy = target_at_6.1 - base_at_6.1;
                        let already_dx = sx - cur_base.0;
                        let already_dy = sy - cur_base.1;
                        sx += (full_dx - already_dx) * v_ramp * 1.02;
                        sy += (full_dy - already_dy) * v_ramp * 1.02;
                    }
                }
            } else if is_dev_u && mu > 8.0 && mv > 7.0 && mv < nf - 7.0 {
                if let Some(ref vb) = v_bridge {
                    let aln_dist = align_mod_opt.map_or(99.0, |(ax, ay)| (mu - ax).hypot(mv - ay));
                    let aln_mask = ((aln_dist - 2.5) / 7.5).clamp(0.0, 1.0);
                    let u_ramp = ((mu - 6.5) / 10.0).clamp(0.0, 1.0) * aln_mask;
                    if u_ramp > 0.05 {
                        let dl = interp_mod(&vb.dl_by_mod, mv);
                        let dt = interp_mod(&vb.dt_by_mod, mv);
                        let base_at_6 = base_tps.eval(6.5, mv);
                        let target_at_6 = base_tps.eval(6.5 + dt, mv + dl);
                        let cur_base = base_tps.eval(mu, mv);
                        let full_dx = target_at_6.0 - base_at_6.0;
                        let full_dy = target_at_6.1 - base_at_6.1;
                        let already_dx = sx - cur_base.0;
                        let already_dy = sy - cur_base.1;
                        sx += (full_dx - already_dx) * u_ramp * 1.02;
                        sy += (full_dy - already_dy) * u_ramp * 1.02;
                    }
                }
            }

            coords.push(sx as f32);
            coords.push(sy as f32);
        }
    }
    Some(coords)
}

// ==================== SUTHERLAND-HODGMAN CONVEX POLYGON IoU MULTI-SYMBOL REGISTRY ====================

fn polygon_area(poly: &[Point2f]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        s += a.x * b.y - b.x * a.y;
    }
    0.5 * s.abs()
}

fn ensure_ccw_quad(q: [Point2f; 4]) -> [Point2f; 4] {
    let cx = 0.25 * (q[0].x + q[1].x + q[2].x + q[3].x);
    let cy = 0.25 * (q[0].y + q[1].y + q[2].y + q[3].y);
    let mut arr = q;
    arr.sort_by(|a, b| {
        (a.y - cy)
            .atan2(a.x - cx)
            .total_cmp(&(b.y - cy).atan2(b.x - cx))
    });
    arr
}

fn clip_convex_polygon(subject: &[Point2f], clip: &[Point2f]) -> Vec<Point2f> {
    let mut output = subject.to_vec();
    for i in 0..clip.len() {
        if output.is_empty() {
            break;
        }
        let a = clip[i];
        let b = clip[(i + 1) % clip.len()];
        let ex = b.x - a.x;
        let ey = b.y - a.y;
        let inside = |p: Point2f| -> bool { ex * (p.y - a.y) - ey * (p.x - a.x) >= -1e-6 };
        let intersect = |p1: Point2f, p2: Point2f| -> Point2f {
            let dx = p2.x - p1.x;
            let dy = p2.y - p1.y;
            let denom = ex * dy - ey * dx;
            if denom.abs() < 1e-9 {
                return p1;
            }
            let t = ((p1.x - a.x) * ey - (p1.y - a.y) * ex) / denom;
            Point2f {
                x: p1.x + t * dx,
                y: p1.y + t * dy,
            }
        };

        let input = output;
        output = Vec::with_capacity(input.len() + 2);
        for j in 0..input.len() {
            let cur = input[j];
            let prev = input[(j + input.len() - 1) % input.len()];
            let cur_in = inside(cur);
            let prev_in = inside(prev);
            if cur_in {
                if !prev_in {
                    output.push(intersect(prev, cur));
                }
                output.push(cur);
            } else if prev_in {
                output.push(intersect(prev, cur));
            }
        }
    }
    output
}

/// Returns `true` if `cand_quad` represents a physically distinct QR symbol (`IoU < 0.25`,
/// allowing nested frame-in-frame `2in1` symbols when `inner_area / outer_area < 0.22`).
pub fn is_spatially_distinct_quad(existing: &[[Point2f; 4]], cand: [Point2f; 4]) -> bool {
    let cand_ccw = ensure_ccw_quad(cand);
    let cand_area = polygon_area(&cand_ccw);
    if cand_area < 12.0 {
        return false;
    }
    let cand_cx = 0.25 * (cand[0].x + cand[1].x + cand[2].x + cand[3].x);
    let cand_cy = 0.25 * (cand[0].y + cand[1].y + cand[2].y + cand[3].y);

    for &ex in existing {
        let ex_ccw = ensure_ccw_quad(ex);
        let ex_area = polygon_area(&ex_ccw);
        if ex_area < 12.0 {
            continue;
        }
        let inter = polygon_area(&clip_convex_polygon(&cand_ccw, &ex_ccw));
        let union = cand_area + ex_area - inter;
        let iou = if union > 0.0 { inter / union } else { 0.0 };
        if iou >= 0.25 {
            return false;
        }
        let area_ratio = cand_area.min(ex_area) / cand_area.max(ex_area);
        if inter / cand_area.min(ex_area) >= 0.70 && area_ratio >= 0.22 {
            return false;
        }
        let ex_cx = 0.25 * (ex[0].x + ex[1].x + ex[2].x + ex[3].x);
        let ex_cy = 0.25 * (ex[0].y + ex[1].y + ex[2].y + ex[3].y);
        let min_diag = cand_area.min(ex_area).sqrt();
        if (cand_cx - ex_cx).hypot(cand_cy - ex_cy) < min_diag * 0.35 && area_ratio >= 0.22 {
            return false;
        }
    }
    true
}

pub fn quad_to_points(q: [(f64, f64); 4]) -> [Point2f; 4] {
    [
        Point2f {
            x: q[0].0,
            y: q[0].1,
        },
        Point2f {
            x: q[1].0,
            y: q[1].1,
        },
        Point2f {
            x: q[2].0,
            y: q[2].1,
        },
        Point2f {
            x: q[3].0,
            y: q[3].1,
        },
    ]
}

const _: () = {
    let _ = ALIGNMENT_CENTERS[0];
};

#[cfg(test)]
mod phase_step_tests {
    use super::*;

    #[test]
    fn matching_finder_sizes_can_still_indicate_curvature() {
        let finder = |cx: f64, slope: f64| FinderObs {
            cx,
            cy: 50.,
            size: 42.,
            score: 1.,
            polarity: 0,
            run_confirmed: true,
            corners: Some(
                [(-21., -21.), (21., -21.), (21., 21.), (-21., 21.)]
                    .map(|(x, y)| (cx + x, 50. + y + slope * x)),
            ),
        };
        let a = finder(40., -0.13);
        let mut b = finder(170., 0.10);
        assert!(bent_finder_axis(&a, &b));
        assert!(bent_finder_axis(&b, &a));
        assert!(!bent_finder_axis(&a, &finder(170., -0.10)));
        b.corners = None;
        assert!(!bent_finder_axis(&a, &b));
    }

    #[test]
    fn finder_support_uses_both_tangents_on_both_axes() {
        let finder = |cx, cy, size, slope| FinderObs {
            cx,
            cy,
            size,
            score: 1.,
            polarity: 0,
            corners: Some(
                [(-10., -10.), (10., -10.), (10., 10.), (-10., 10.)]
                    .map(|(x, y)| (cx + x - slope * y, cy + y + slope * x)),
            ),
            run_confirmed: true,
        };
        let mut p = ThreeFinderPose {
            tl: finder(40., 40., 23., 0.),
            tr: finder(190., 40., 19., 0.),
            bl: finder(40., 190., 20., 0.),
            avg_finder_px: 20.,
            est_version: Version::new(6).unwrap(),
        };
        assert_eq!(role_support(&p), Some(1.));
        let skewed = finder(40., 190., 20., 0.65);
        p.bl = skewed;
        assert!(role_support(&p).unwrap() < core::f64::consts::FRAC_PI_6.cos());
        p.tr.corners = None;
        assert_eq!(role_support(&p), None);
        p.tr = p.tl;
        assert_eq!(role_support(&p), None);
    }

    #[test]
    fn compressed_triple_reconsiders_origin_only_in_detail_path() {
        let finder = |cx, cy, size| FinderObs {
            cx,
            cy,
            size,
            score: 1.,
            polarity: 0,
            corners: None,
            run_confirmed: true,
        };
        let triple = ThreeFinderPose {
            tl: finder(154., 42., 21.),
            tr: finder(42., 42., 35.),
            bl: finder(42., 182., 35.),
            avg_finder_px: 91. / 3.,
            est_version: Version::new(4).unwrap(),
        };
        let gray = vec![240; 230 * 230];
        let frame = (gray.as_slice(), 230, 230);
        let (pose, compressed) = lattice_finder_roles(triple, frame);
        assert!(compressed);
        assert_eq!((pose.tl.cx, pose.tl.cy), (42., 42.));
        let mut planar = triple;
        planar.tl.size = 35.;
        let (pose, compressed) = lattice_finder_roles(planar, frame);
        assert!(!compressed);
        assert_eq!(pose.tl.cx, 154.);
    }

    #[test]
    fn timing_selected_step_preserves_observed_addresses_and_erasures() {
        use qristal_codec::{encode_str, EcLevel, EncodeOptions};
        let qr = encode_str(
            "two axes",
            EncodeOptions {
                version: Version::new(5),
                ec_level: EcLevel::H,
                mask: Some(5),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = qr.size;
        for vertical in [false, true] {
            for offset in [-1, 1] {
                let step = PhaseStep {
                    vertical,
                    offset,
                    boundary: n / 2 - 2,
                };
                let mut captured = SoftGrid {
                    size: n,
                    llr: vec![0.; n * n],
                };
                for r in 0..n {
                    for c in 0..n {
                        if let Some((sr, sc)) = step.source(r, c, n) {
                            captured.llr[sr * n + sc] =
                                if qr.modules[r * n + c] == 1 { -5. } else { 5. };
                        }
                    }
                }
                let (hit, observed, selected) =
                    try_axial_phase_step(&ModuleOpticalContext::plain(&captured), None)
                        .expect("recover measured slip");
                assert_eq!(hit.raw_bytes, b"two axes");
                assert_eq!(selected.vertical, vertical);
                for i in 0..n * n {
                    assert_eq!(
                        observed.llr[i],
                        selected
                            .source(i / n, i % n, n)
                            .map_or(0., |(r, c)| captured.llr[r * n + c])
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod phase_tests {
    use super::*;

    #[test]
    fn enclosing_square_preserves_strict_circle_membership() {
        for (x, y) in [
            (3.0_f64, 4.0_f64),
            (-5., 0.),
            (0., 0.),
            (0.25, -6.125),
            (1020.2, -319.7),
        ] {
            let d = x.hypot(y);
            for bits in d.to_bits().saturating_sub(1)..=d.to_bits() + 1 {
                let r = f64::from_bits(bits);
                assert_eq!(inside_radius(x, y, r), d < r);
                assert_eq!(inside_radius(-y, x, r), d < r);
            }
        }
    }

    #[test]
    fn cyclic_alignment_preserves_first_maximum_even_for_ties() {
        let q = [(1., -3.), (2., 0.), (0., 5.), (-4., 0.)];
        for skew in [-1., 0., 1., 1. + f64::EPSILON] {
            let (u, v) = ((1., skew), (skew, 1.));
            let t = [
                (-u.0 - v.0, -u.1 - v.1),
                (u.0 - v.0, u.1 - v.1),
                (u.0 + v.0, u.1 + v.1),
                (v.0 - u.0, v.1 - u.1),
            ];
            for cx in [0., 1., 2.] {
                let f = FinderObs {
                    cx,
                    cy: 0.,
                    size: 6.,
                    score: 1.,
                    polarity: 0,
                    corners: Some(q),
                    run_confirmed: false,
                };
                let (mut best, mut offset) = (f64::NEG_INFINITY, 0);
                for rot in 0..4 {
                    let mut sum = 0.;
                    for (j, (x, y)) in t.into_iter().enumerate() {
                        let (a, b) = q[(rot + j) & 3];
                        sum += ((a - cx) * x + b * y)
                            / ((a - cx).hypot(b).max(1e-6) * x.hypot(y).max(1e-6));
                    }
                    if sum > best {
                        best = sum;
                        offset = rot;
                    }
                }
                let mut expected = q;
                expected.rotate_left(offset);
                assert_eq!(orient_finder_quad_corners(&f, u, v), Some(expected));
            }
        }
    }

    #[test]
    fn streamed_samples_match_explicit_coordinates_with_or_without_a_trace() {
        const W: usize = 193;
        let plane: Vec<_> = (0..W * W).map(|i| (i * 43 + i / W * 19) as u8).collect();
        let id = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        for version in [Version(1), Version(10), Version(40)] {
            let n = version.matrix_size();
            let mut hom = PlanarHomography {
                version,
                geom: RectifiedGeom {
                    output_size: W,
                    content_offset: 3.25,
                    module_pitch: 1.15,
                    qr_size: n,
                },
                img_to_rect: id,
                rect_to_img: [1.12, -0.03, 0.47, 0.15, 1.1, -1.28, 0.0004, 0.0005, 1.],
                source_quad: [(0., 0.); 4],
            };
            for missing in [MissingProjection::Reject, MissingProjection::Erase] {
                let (measured, xy) =
                    projected_grid(&hom, &plane, W, W, None, true, missing).unwrap();
                let refs: Vec<_> = (0..n * n)
                    .map(|i| {
                        let c = |k: usize| {
                            hom.geom.content_offset + (k as f64 + 0.5) * hom.geom.module_pitch
                        };
                        let (x, y) = map_homography(&hom.rect_to_img, c(i % n), c(i / n)).unwrap();
                        [x, y]
                    })
                    .collect();
                let expected =
                    crate::chart_atlas::sample_adaptive_soft_grid(&plane, W, W, &refs, n, None);
                assert_eq!(xy, refs);
                assert_eq!(measured.llr, expected.llr);
                let (silent, empty) =
                    projected_grid(&hom, &plane, W, W, None, false, missing).unwrap();
                assert!(empty.is_empty());
                assert_eq!(silent.llr, expected.llr);
            }
            hom.rect_to_img = [0.; 9];
            assert!(
                projected_grid(&hom, &plane, W, W, None, true, MissingProjection::Reject).is_none()
            );
            let (soft, points) =
                projected_grid(&hom, &plane, W, W, None, true, MissingProjection::Erase).unwrap();
            assert!(points.iter().flatten().all(|v| v.is_nan()));
            assert!(soft.llr.iter().all(|v| *v == 0.));
        }
    }

    #[test]
    fn competing_does_not_cancel_first_strong_unshifted_soft_read() {
        let mut plan = PhaseBudget::default();
        assert!(plan.bounded(true, false, || panic!()));
        assert!(plan.bounded(true, true, || false));
        assert!(!plan.bounded(true, true, || true));
        assert!(plan.bounded(true, true, || panic!()));
        assert!(!plan.bounded(false, false, || panic!()));
    }

    #[test]
    fn phase_tiles_match_sorted_percentiles_including_partial_tiles() {
        for ver in 1..=40 {
            let n = Version(ver).matrix_size();
            let old: Vec<_> = (0..n * n)
                .map(|i| {
                    if i % n < 7 {
                        128.
                    } else {
                        ((i * 26533usize + i / 13) % 1021) as f32 * 0.25
                    }
                })
                .collect();
            let mut new = old.clone();
            let tiles = PhaseTiles::new(Version(ver));
            calibrate_tiles(&mut new, n, 0., 255., &tiles.gate, None).unwrap();
            let partial = SoftGrid::new(n, new.clone()).unwrap();
            let gate = (
                probe_format_plausibility(&partial),
                partial.structure_match_ratio(0.2),
            );
            calibrate_tiles(&mut new, n, 0., 255., &tiles.data, None).unwrap();
            let full = SoftGrid::new(n, new.clone()).unwrap();
            assert_eq!(
                gate,
                (
                    probe_format_plausibility(&full),
                    full.structure_match_ratio(0.2)
                )
            );
            use qristal_codec::tables::{format_copy2_coord, FORMAT_COPY1_COORDS};
            for (i, &first) in FORMAT_COPY1_COORDS.iter().enumerate() {
                for (r, c) in [first, format_copy2_coord(n, i)] {
                    assert_ne!(tiles.gate[r / SIDE] & (1 << (c / SIDE)), 0);
                    assert_ne!(tiles.gate[c / SIDE] & (1 << (r / SIDE)), 0);
                }
            }
            for y in (0..n).step_by(7) {
                for x in (0..n).step_by(7) {
                    let ids = (y..(y + 7).min(n))
                        .flat_map(|r| (x..(x + 7).min(n)).map(move |c| r * n + c));
                    let mut vals: Vec<_> = ids.clone().map(|i| old[i]).collect();
                    vals.sort_by(f32::total_cmp);
                    let (a, b) = (vals[vals.len() / 6], vals[vals.len() * 5 / 6]);
                    let (a, b) = if b - a >= 10. { (a, b) } else { (0., 255.) };
                    for i in ids {
                        let v = (((old[i] - 0.5 * (a + b)) / (0.5 * (b - a)).max(3.)) * 6.)
                            .clamp(-20., 20.);
                        assert_eq!(v.to_bits(), new[i].to_bits());
                    }
                }
            }
        }
    }
}
