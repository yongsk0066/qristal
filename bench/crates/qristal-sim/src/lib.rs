//! Zero-dependency pure-Rust 3D optical QR scene simulator and theoretical ablation generator.
//!
//! Renders physically grounded projective + non-planar (`C^0` multi-crease origami, cylindrical,
//! `C^2` crumple, rolling shutter, discontinuous phase-basin slip) + radiometric (Lambertian,
//! cast shadow, specular saturation glare, lens PSF, shallow DoF, curved shutter motion blur,
//! Moire chirp, shot/Gaussian sensor noise) scenes into canonical `Gray8` and `RGBA8` buffers.

use qristal_codec::tables::zigzag_data_coords;
use qristal_codec::{encode_str, EcLevel, EncodeOptions, Version};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Splat {
    pub u: f64,
    pub v: f64,
    pub radius: f64,
    pub luminance: f64,
    pub opacity: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct CreaseFold {
    /// Crease normal angle in degrees in `(u, v)` card plane (`0` = vertical hinge along `x`, `90` = horizontal hinge along `y`).
    pub angle_deg: f64,
    /// Hinge intercept in `[0, 1]` along the crease normal direction.
    pub hinge: f64,
    /// Dihedral fold angle in degrees.
    pub fold_deg: f64,
}

/// Kinematics model used for multi-crease (`extra_creases`) paper folding.
/// - `LegacyPiecewiseAffine`: Preserves exact backward compatibility with historical `Axis 22` scenes.
/// - `RigidSo3`: Exact 3D `SO(3)` Rodrigues dihedral rotation around each rigidly transported hinge line
///   (exact facet-wise isometry: `||J_x|| = ||J_y|| = 1`, `J_x · J_y = 0`, zero seam tearing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OrigamiKinematics {
    #[default]
    LegacyPiecewiseAffine,
    RigidSo3,
}

/// Exact 3D `SO(3)` Rodrigues rotation of vector `v` around unit axis `k` by angle `theta` (rad).
#[inline]
fn rodrigues_rotate(v: [f64; 3], k: [f64; 3], theta: f64) -> [f64; 3] {
    let (s, c) = theta.sin_cos();
    let kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    let cx = k[1] * v[2] - k[2] * v[1];
    let cy = k[2] * v[0] - k[0] * v[2];
    let cz = k[0] * v[1] - k[1] * v[0];
    let one_m_c = 1.0 - c;
    [
        v[0] * c + cx * s + k[0] * kv * one_m_c,
        v[1] * c + cy * s + k[1] * kv * one_m_c,
        v[2] * c + cz * s + k[2] * kv * one_m_c,
    ]
}

/// Applies a sequence of non-crossing origami creases using exact isometric 3D `SO(3)` Rodrigues
/// hinge rotations in the rigidly transported 3D frame.
///
/// Every point `(lx0, ly0, lz0)` on any flat facet undergoes an exact composition of rigid `SE(3)`
/// motions (`J^T J = I_2`), while every crease line remains `C^0`-continuous (`||ΔP|| = 0`).
pub fn apply_rigid_so3_creases(
    lx0: f64,
    ly0: f64,
    lz0: f64,
    qr_half: f64,
    creases: &[CreaseFold],
) -> [f64; 3] {
    let mut p = [lx0, ly0, lz0];
    // Pre-track how prior folds transport subsequent crease hinge origins & tangent axes
    let n = creases.len();
    let mut origins = Vec::with_capacity(n);
    let mut axes = Vec::with_capacity(n);
    let mut norms = Vec::with_capacity(n);
    let mut hinges = Vec::with_capacity(n);
    let mut thetas = Vec::with_capacity(n);

    for fold in creases {
        let (ny, nx) = fold.angle_deg.to_radians().sin_cos();
        let hinge_pos = (fold.hinge - 0.5) * 2.0 * qr_half;
        origins.push([hinge_pos * nx, hinge_pos * ny, 0.0]);
        // Unit tangent along crease line (`k · n = 0`): rotating `+n` by `fold_deg` lifts `+n` toward `+z`!
        axes.push([ny, -nx, 0.0]);
        norms.push([nx, ny]);
        hinges.push(hinge_pos);
        thetas.push(fold.fold_deg.to_radians());
    }

    for m in 0..n {
        let [nx, ny] = norms[m];
        let s_m = lx0 * nx + ly0 * ny - hinges[m];
        let o_m = origins[m];
        let k_m = axes[m];
        let theta_m = thetas[m];

        if s_m > 0.0 {
            let rel = [p[0] - o_m[0], p[1] - o_m[1], p[2] - o_m[2]];
            let rot = rodrigues_rotate(rel, k_m, theta_m);
            p = [o_m[0] + rot[0], o_m[1] + rot[1], o_m[2] + rot[2]];
        }

        // Rigidly transport any later crease whose flat-paper anchor lies in the rotated half-space
        for j in (m + 1)..n {
            let [jnx, jny] = norms[j];
            let j_anchor_x = hinges[j] * jnx;
            let j_anchor_y = hinges[j] * jny;
            if j_anchor_x * nx + j_anchor_y * ny - hinges[m] > 0.0 {
                let rel_o = [
                    origins[j][0] - o_m[0],
                    origins[j][1] - o_m[1],
                    origins[j][2] - o_m[2],
                ];
                let rot_o = rodrigues_rotate(rel_o, k_m, theta_m);
                origins[j] = [o_m[0] + rot_o[0], o_m[1] + rot_o[1], o_m[2] + rot_o[2]];
                axes[j] = rodrigues_rotate(axes[j], k_m, theta_m);
            }
        }
    }
    p
}

#[derive(Clone, Copy, Debug)]
pub struct DisjointBasinSlip {
    /// Seam normal angle in degrees in `(u, v)` card plane.
    pub seam_angle_deg: f64,
    /// Seam position in `[0, 1]`.
    pub seam_hinge: f64,
    /// Optional upper seam position in `[0, 1]` for an interior pinched pleat `[0 | slip | 0]`.
    pub seam_end_hinge: Option<f64>,
    /// Discontinuous shift in module units `(du_mod, dv_mod)` applied inside the slipped basin.
    pub slip_du_modules: f64,
    pub slip_dv_modules: f64,
}

#[derive(Clone, Debug)]
pub struct ExtraSymReq {
    pub matrix_n: usize,
    pub matrix: Vec<u8>,
    pub center_u: f64,
    pub center_v: f64,
    pub fill_ratio: f64,
    pub pitch_deg: f64,
    pub yaw_deg: f64,
    pub roll_deg: f64,
    pub quiet_zone_modules: f64,
    pub invert: bool,
}

#[derive(Clone, Debug)]
pub struct SceneReq {
    pub width: usize,
    pub height: usize,
    pub has_text: bool,
    pub matrix_n: usize,
    pub matrix: Vec<u8>,
    pub has_cam_pos: bool,
    pub cam_pos: [f64; 3],
    pub fov_deg: f64,
    pub box_size: f64,
    pub quiet_zone_modules: f64,
    pub fill_ratio: f64,
    pub pitch_deg: f64,
    pub yaw_deg: f64,
    pub roll_deg: f64,
    pub focal_scale: f64,
    pub background: u8,
    pub subsamples: u8,
    pub blur_sigma: f64,
    pub has_motion_blur: bool,
    pub motion_angle_deg: f64,
    pub motion_length_px: f64,
    pub noise_sigma: f64,
    pub shot_noise_gain: f64,
    pub contrast: f64,
    pub brightness: f64,
    pub has_gradient: bool,
    pub grad_dir: [f64; 2],
    pub grad_strength: f64,
    pub has_cast_shadow: bool,
    pub shadow_split: f64,
    pub shadow_dark_factor: f64,
    pub shadow_angle_deg: f64,
    pub has_glare: bool,
    pub glare_u: f64,
    pub glare_v: f64,
    pub glare_strength: f64,
    pub glare_sigma: f64,
    pub barrel_k1: f64,
    pub cyl_axis: u8,
    pub cyl_radius: f64,
    pub crease_axis: u8,
    pub crease_hinge: f64,
    pub crease_fold_deg: f64,
    pub extra_creases: Vec<CreaseFold>,
    pub origami_kinematics: OrigamiKinematics,
    pub disjoint_basin_slip: Option<DisjointBasinSlip>,
    pub has_moire: bool,
    pub moire_period_px: f64,
    pub moire_amplitude: f64,
    pub has_dot_radius: bool,
    pub dot_radius: f64,
    pub invert: bool,
    pub mirror: bool,
    pub seed: u32,
    pub splats: Vec<Splat>,
    pub center_u: f64,
    pub center_v: f64,
    pub motion_curve_deg: f64,
    pub finder_mask_bits: u8,
    pub has_crumple: bool,
    pub crumple_amp_u: f64,
    pub crumple_amp_v: f64,
    pub crumple_freq_u: f64,
    pub crumple_freq_v: f64,
    pub crumple_s_curve_beta: f64,
    pub crumple_rolling_shear: f64,
    pub glint_coords: Vec<(usize, usize)>,
    pub glint_saturate_white: bool,
    pub glint_hard_flip: bool,
    pub extra_symbols: Vec<ExtraSymReq>,
    pub has_shallow_dof: bool,
    pub dof_near_sigma: f64,
    pub dof_far_sigma: f64,
    pub dof_angle_deg: f64,
    pub lambertian_strength: f64,
    pub moire_chirp: f64,
    pub is_negative_target: bool,
}

impl Default for SceneReq {
    fn default() -> Self {
        Self {
            width: 560,
            height: 560,
            has_text: true,
            matrix_n: 0,
            matrix: Vec::new(),
            has_cam_pos: false,
            cam_pos: [0.0, 0.0, 2.4],
            fov_deg: 45.0,
            box_size: 1.0,
            quiet_zone_modules: 4.0,
            fill_ratio: 0.68,
            pitch_deg: 0.0,
            yaw_deg: 0.0,
            roll_deg: 0.0,
            focal_scale: 1.15,
            background: 0,
            subsamples: 2,
            blur_sigma: 0.35,
            has_motion_blur: false,
            motion_angle_deg: 0.0,
            motion_length_px: 0.0,
            noise_sigma: 2.0,
            shot_noise_gain: 0.0,
            contrast: 1.0,
            brightness: 1.0,
            has_gradient: false,
            grad_dir: [1.0, 0.0],
            grad_strength: 0.0,
            has_cast_shadow: false,
            shadow_split: 0.5,
            shadow_dark_factor: 0.3,
            shadow_angle_deg: 0.0,
            has_glare: false,
            glare_u: 0.5,
            glare_v: 0.5,
            glare_strength: 0.0,
            glare_sigma: 0.16,
            barrel_k1: 0.0,
            cyl_axis: 0,
            cyl_radius: 0.0,
            crease_axis: 0,
            crease_hinge: 0.5,
            crease_fold_deg: 0.0,
            extra_creases: Vec::new(),
            origami_kinematics: OrigamiKinematics::LegacyPiecewiseAffine,
            disjoint_basin_slip: None,
            has_moire: false,
            moire_period_px: 0.0,
            moire_amplitude: 0.0,
            has_dot_radius: false,
            dot_radius: 0.5,
            invert: false,
            mirror: false,
            seed: 42,
            splats: Vec::new(),
            center_u: 0.5,
            center_v: 0.5,
            motion_curve_deg: 0.0,
            finder_mask_bits: 0,
            has_crumple: false,
            crumple_amp_u: 0.0,
            crumple_amp_v: 0.0,
            crumple_freq_u: 1.0,
            crumple_freq_v: 1.0,
            crumple_s_curve_beta: 0.0,
            crumple_rolling_shear: 0.0,
            glint_coords: Vec::new(),
            glint_saturate_white: false,
            glint_hard_flip: false,
            extra_symbols: Vec::new(),
            has_shallow_dof: false,
            dof_near_sigma: 0.0,
            dof_far_sigma: 0.0,
            dof_angle_deg: 0.0,
            lambertian_strength: 0.0,
            moire_chirp: 0.0,
            is_negative_target: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SceneResp {
    pub has_corners: bool,
    pub corners: [Point; 4],
    pub min_projected_pitch_px: f64,
    pub gray: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct AblationScene {
    pub id: String,
    pub axis: &'static str,
    pub level: usize,
    pub description: String,
    pub expected_payload: String,
    pub width: usize,
    pub height: usize,
    pub corners: [Point; 4],
    pub rgba: Vec<u8>,
}

/// Expands single-channel `Gray8` into canonical `RGBA8` (`R = G = B = Y, A = 255`),
/// guaranteeing exact BT.601 fixed-point round-trip `((77*Y + 150*Y + 29*Y + 128) >> 8) == Y`.
pub fn gray_to_rgba8(gray: &[u8]) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(gray.len() * 4);
    for &y in gray {
        rgba.extend_from_slice(&[y, y, y, 255]);
    }
    rgba
}

struct Mulberry32(u32);

impl Mulberry32 {
    #[inline]
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut t = (self.0 ^ (self.0 >> 15)).wrapping_mul(1 | self.0);
        t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t))) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    #[inline]
    fn sample_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-7);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[inline]
fn euler_rotation(pitch_deg: f64, yaw_deg: f64, roll_deg: f64) -> [f64; 9] {
    let px = pitch_deg.to_radians();
    let py = yaw_deg.to_radians();
    let pz = roll_deg.to_radians();
    let (sx, cx) = px.sin_cos();
    let (sy, cy) = py.sin_cos();
    let (sz, cz) = pz.sin_cos();
    [
        cz * cy,
        cz * sy * sx - sz * cx,
        cz * sy * cx + sz * sx,
        sz * cy,
        sz * sy * sx + cz * cx,
        sz * sy * cx - cz * sx,
        -sy,
        cy * sx,
        cy * cx,
    ]
}

#[inline]
fn unit_quad_img_to_unit(p1: Point, p2: Point, p3: Point, p4: Point) -> Option<[f64; 9]> {
    let dx1 = p2.x - p4.x;
    let dx2 = p3.x - p4.x;
    let sx = p1.x - p2.x + p4.x - p3.x;
    let dy1 = p2.y - p4.y;
    let dy2 = p3.y - p4.y;
    let sy = p1.y - p2.y + p4.y - p3.y;
    let den = dx1 * dy2 - dx2 * dy1;
    if den.abs() < 1e-12 {
        return None;
    }
    let g = (sx * dy2 - sy * dx2) / den;
    let h = (dx1 * sy - dy1 * sx) / den;
    let a = p2.x - p1.x + g * p2.x;
    let b = p3.x - p1.x + h * p3.x;
    let c = p1.x;
    let d = p2.y - p1.y + g * p2.y;
    let e = p3.y - p1.y + h * p3.y;
    let f = p1.y;
    let i00 = e - f * h;
    let i01 = c * h - b;
    let i02 = b * f - c * e;
    let i10 = f * g - d;
    let i11 = a - c * g;
    let i12 = c * d - a * f;
    let i20 = d * h - e * g;
    let i21 = b * g - a * h;
    let i22 = a * e - b * d;
    let det = a * i00 + b * i10 + c * i20;
    if det.abs() < 1e-15 {
        return None;
    }
    Some([i00, i01, i02, i10, i11, i12, i20, i21, i22])
}

#[inline]
fn apply_homography(m: &[f64; 9], x: f64, y: f64) -> (f64, f64) {
    let raw_w = m[6] * x + m[7] * y + m[8];
    let w = raw_w.abs().max(1e-12) * raw_w.signum();
    let inv_w = if w == 0.0 { 1e12 } else { 1.0 / w };
    (
        (m[0] * x + m[1] * y + m[2]) * inv_w,
        (m[3] * x + m[4] * y + m[5]) * inv_w,
    )
}

#[inline]
fn background_lum(kind: u8, x: usize, y: usize, width: usize, height: usize, invert: bool) -> f64 {
    if invert {
        return 20.0;
    }
    match kind {
        1 => 0.0,
        2 => {
            let nx = x as f64 / (width.max(1) as f64);
            let ny = y as f64 / (height.max(1) as f64);
            (22.0 + 16.0 * nx + 12.0 * ny).round()
        }
        3 => {
            let gx = (x as f64 * 0.19).sin() * (y as f64 * 0.17).cos();
            let band = if ((x / 26) + (y / 31)) % 3 == 0 {
                48.0
            } else {
                175.0
            };
            (band + 35.0 * gx).round().clamp(8.0, 245.0)
        }
        4 => {
            if ((x / 8) + (y / 8)) % 2 == 0 {
                238.0
            } else {
                18.0
            }
        }
        5 => {
            let xf = x as f64;
            let yf = y as f64;
            let o1 = (xf * 0.031 + yf * 0.023).sin() * (xf * 0.019 - yf * 0.029).cos();
            let o2 = 0.52 * (xf * 0.089 - yf * 0.071 + 1.3).sin() * (xf * 0.063 + yf * 0.097).cos();
            let o3 = 0.27 * (xf * 0.23 + yf * 0.19 - 0.7).sin() * (xf * 0.17 - yf * 0.27).sin();
            let o4 = 0.14 * (xf * 0.61 - yf * 0.53 + 2.1).cos();
            let edge = (((xf * 0.043 + 0.5 * (yf * 0.037).cos()).sin() - 0.15) * 4.5).tanh();
            let v = 126.0 + 58.0 * o1 + 36.0 * o2 + 24.0 * o3 + 14.0 * o4 + 28.0 * edge;
            v.round().clamp(6.0, 248.0)
        }
        _ => 236.0,
    }
}

fn gaussian_blur_2d(src: &[f32], width: usize, height: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.05 {
        return src.to_vec();
    }
    let radius = ((sigma * 3.0).ceil() as usize).max(1);
    let klen = radius * 2 + 1;
    let mut kernel = vec![0.0f32; klen];
    let mut sum = 0.0f64;
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    for (idx, slot) in kernel.iter_mut().enumerate() {
        let d = idx as f64 - radius as f64;
        let w = (-d * d * inv2s2).exp();
        *slot = w as f32;
        sum += w;
    }
    let inv_sum = (1.0 / sum) as f32;
    for w in &mut kernel {
        *w *= inv_sum;
    }

    let mut tmp = vec![0.0f32; width * height];
    for y in 0..height {
        let row = &src[y * width..(y + 1) * width];
        let dst = &mut tmp[y * width..(y + 1) * width];
        for (x, d_slot) in dst.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = (x as isize + ki as isize - radius as isize).clamp(0, (width - 1) as isize)
                    as usize;
                acc += row[sx] * kw;
            }
            *d_slot = acc;
        }
    }

    let mut out = vec![0.0f32; width * height];
    for y in 0..height {
        let dst = &mut out[y * width..(y + 1) * width];
        for (ki, &kw) in kernel.iter().enumerate() {
            let sy = (y as isize + ki as isize - radius as isize).clamp(0, (height - 1) as isize)
                as usize;
            let srow = &tmp[sy * width..(sy + 1) * width];
            for (d, &s) in dst.iter_mut().zip(srow.iter()) {
                *d += s * kw;
            }
        }
    }
    out
}

#[inline]
fn sample_bilinear_f32(buf: &[f32], width: usize, height: usize, x: f64, y: f64) -> f32 {
    let cx = x.clamp(0.0, (width - 1) as f64);
    let cy = y.clamp(0.0, (height - 1) as f64);
    let x0 = cx as usize;
    let y0 = cy as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = (cx - x0 as f64) as f32;
    let fy = (cy - y0 as f64) as f32;
    let r0 = buf[y0 * width + x0] * (1.0 - fx) + buf[y0 * width + x1] * fx;
    let r1 = buf[y1 * width + x0] * (1.0 - fx) + buf[y1 * width + x1] * fx;
    r0 * (1.0 - fy) + r1 * fy
}

enum CameraModel {
    LookAt {
        cam: [f64; 3],
        r0: [f64; 3],
        u0: [f64; 3],
        f: [f64; 3],
        focal_px: f64,
        cx: f64,
        cy: f64,
        local_o: [f64; 3],
    },
    Euler {
        rot: [f64; 9],
        distance: f64,
        focal: f64,
        cx: f64,
        cy: f64,
        local_o: [f64; 3],
    },
}

impl CameraModel {
    #[inline]
    fn project_world(&self, wx: f64, wy: f64, wz: f64) -> Point {
        match *self {
            Self::LookAt {
                cam,
                r0,
                u0,
                f,
                focal_px,
                cx,
                cy,
                ..
            } => {
                let dx = wx - cam[0];
                let dy = -wy - cam[1];
                let dz = (wz + 0.05) - cam[2];
                let x_cam = r0[0] * dx + r0[1] * dy + r0[2] * dz;
                let y_cam = u0[0] * dx + u0[1] * dy + u0[2] * dz;
                let z_depth = (f[0] * dx + f[1] * dy + f[2] * dz).max(0.05);
                Point {
                    x: cx + (focal_px * x_cam) / z_depth,
                    y: cy - (focal_px * y_cam) / z_depth,
                }
            }
            Self::Euler {
                rot,
                distance,
                focal,
                cx,
                cy,
                ..
            } => {
                let rx = rot[0] * wx + rot[1] * wy + rot[2] * wz;
                let ry = rot[3] * wx + rot[4] * wy + rot[5] * wz;
                let rz = (rot[6] * wx + rot[7] * wy + rot[8] * wz + distance).max(0.05);
                Point {
                    x: cx + (focal * rx) / rz,
                    y: cy + (focal * ry) / rz,
                }
            }
        }
    }

    #[inline]
    fn local_ray(&self, px_u: f64, py_u: f64) -> ([f64; 3], [f64; 3]) {
        match *self {
            Self::LookAt {
                r0,
                u0,
                f,
                focal_px,
                cx,
                cy,
                local_o,
                ..
            } => {
                let nx = (px_u - cx) / focal_px;
                let ny = -(py_u - cy) / focal_px;
                let dwx = nx * r0[0] + ny * u0[0] + f[0];
                let dwy = nx * r0[1] + ny * u0[1] + f[1];
                let dwz = nx * r0[2] + ny * u0[2] + f[2];
                (local_o, [dwx, -dwy, dwz])
            }
            Self::Euler {
                rot,
                focal,
                cx,
                cy,
                local_o,
                ..
            } => {
                let nx = (px_u - cx) / focal;
                let ny = (py_u - cy) / focal;
                let dx = rot[0] * nx + rot[3] * ny + rot[6];
                let dy = rot[1] * nx + rot[4] * ny + rot[7];
                let dz = rot[2] * nx + rot[5] * ny + rot[8];
                (local_o, [dx, dy, dz])
            }
        }
    }
}

/// Renders a full 3D non-planar + radiometric QR scene deterministically.
pub fn render_scene(req: &SceneReq) -> SceneResp {
    render_scene_projected(req, &[], &mut Vec::new())
}

/// Project normalized, unmirrored card coordinates with the same camera and surface as the renderer.
/// Coordinates use continuous image edges; a pixel at index (x, y) has center (x+0.5, y+0.5).
pub fn render_scene_with_probes(req: &SceneReq, uv: &[(f64, f64)]) -> (SceneResp, Vec<Point>) {
    let mut projected = Vec::with_capacity(uv.len());
    let image = render_scene_projected(req, uv, &mut projected);
    (image, projected)
}

fn render_scene_projected(
    req: &SceneReq,
    uv: &[(f64, f64)],
    projected: &mut Vec<Point>,
) -> SceneResp {
    let w = req.width;
    let h = req.height;
    let mut rng = Mulberry32(req.seed);

    if !req.has_text {
        let mut gray = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut g = background_lum(req.background, x, y, w, h, false);
                if req.noise_sigma > 0.0 {
                    g += rng.sample_gaussian() * req.noise_sigma;
                }
                gray[y * w + x] = g.round().clamp(0.0, 255.0) as u8;
            }
        }
        return SceneResp {
            has_corners: false,
            corners: [Point::default(); 4],
            min_projected_pitch_px: 0.0,
            gray,
        };
    }

    let n = req.matrix_n;
    let mut glint_mask = vec![0u8; n * n];
    for &(gr, gc) in &req.glint_coords {
        if gr < n && gc < n {
            glint_mask[gr * n + gc] = 1;
        }
    }

    let total_card_modules = n as f64 + req.quiet_zone_modules * 2.0;
    let cx = w as f64 * req.center_u;
    let cy = h as f64 * req.center_v;
    let optical_cx = w as f64 * 0.5;
    let optical_cy = h as f64 * 0.5;
    let norm_r = (0.5 * (w as f64).hypot(h as f64)).max(1.0);

    let (camera, qr_half) = if req.has_cam_pos {
        let [cam_x, cam_y, cam_z] = req.cam_pos;
        let f_len = (cam_x * cam_x + cam_y * cam_y + cam_z * cam_z)
            .sqrt()
            .max(1e-12);
        let f = [-cam_x / f_len, -cam_y / f_len, -cam_z / f_len];
        let (mut sx, sy, mut sz) = (-f[2], 0.0, f[0]);
        let s_len = sx.hypot(sz);
        if s_len < 1e-6 {
            sx = 1.0;
            sz = 0.0;
        } else {
            sx /= s_len;
            sz /= s_len;
        }
        let ux = sy * f[2] - sz * f[1];
        let uy = sz * f[0] - sx * f[2];
        let uz = sx * f[1] - sy * f[0];
        let (sr, cr) = req.roll_deg.to_radians().sin_cos();
        let r0 = [cr * sx + sr * ux, cr * sy + sr * uy, cr * sz + sr * uz];
        let u0 = [-sr * sx + cr * ux, -sr * sy + cr * uy, -sr * sz + cr * uz];
        let focal_px = (h as f64 * 0.5) / (req.fov_deg.to_radians() * 0.5).tan();
        let half = (req.box_size * 0.5) * (n as f64 / total_card_modules);
        (
            CameraModel::LookAt {
                cam: [cam_x, cam_y, cam_z],
                r0,
                u0,
                f,
                focal_px,
                cx,
                cy,
                local_o: [cam_x, -cam_y, cam_z - 0.05],
            },
            half,
        )
    } else {
        let rot = euler_rotation(req.pitch_deg, req.yaw_deg, req.roll_deg);
        let distance = 2.4;
        let min_side = (w.min(h)) as f64;
        let focal = req.focal_scale * min_side;
        let half = ((req.fill_ratio * min_side) / (2.0 * focal)) * distance;
        (
            CameraModel::Euler {
                rot,
                distance,
                focal,
                cx,
                cy,
                local_o: [-distance * rot[6], -distance * rot[7], -distance * rot[8]],
            },
            half,
        )
    };

    let has_barrel = req.barrel_k1.abs() > 1e-6;
    let has_cyl = req.cyl_axis != 0 && req.cyl_radius > 0.0;
    let has_crease = req.crease_axis != 0;
    let has_extra_creases = !req.extra_creases.is_empty();
    let has_crumple = req.has_crumple;
    let has_nonlinear_surface = has_crumple || has_extra_creases;
    let cyl_r = if has_cyl {
        req.cyl_radius * 2.0 * qr_half
    } else {
        0.0
    };
    let crease_rad = req.crease_fold_deg.to_radians();
    let (crease_sin, crease_cos) = crease_rad.sin_cos();
    let crease_h = (req.crease_hinge - 0.5) * 2.0 * qr_half;
    let inv_2half = 1.0 / (2.0 * qr_half);
    let qz_frac = req.quiet_zone_modules / (n as f64);

    let surface_local_3d = |u: f64, v: f64| -> [f64; 3] {
        let mut uu = u;
        let mut vv = v;
        let mut lz = 0.0;

        if has_crumple {
            let tau = std::f64::consts::TAU;
            let du = req.crumple_amp_u
                * (tau * (req.crumple_freq_u * u + 0.35 * req.crumple_freq_v * v) + 0.4).sin()
                + 0.45
                    * req.crumple_amp_u
                    * (tau * (2.0 * req.crumple_freq_u * u - req.crumple_freq_v * v) + 1.1).sin();
            let dv = req.crumple_amp_v
                * (tau * (req.crumple_freq_v * v + 0.35 * req.crumple_freq_u * u) + 0.9).sin()
                + 0.45
                    * req.crumple_amp_v
                    * (tau * (req.crumple_freq_u * u + 1.7 * req.crumple_freq_v * v) - 0.5).cos();
            uu += du;
            vv += dv;
            lz += (req.crumple_amp_u + req.crumple_amp_v)
                * qr_half
                * (tau * (req.crumple_freq_u * u + req.crumple_freq_v * v)).sin()
                + req.crumple_s_curve_beta * 2.0 * qr_half * 4.0 * (u - 0.5).powi(3);
        }

        let mut lx = (uu - 0.5) * 2.0 * qr_half;
        let mut ly = (vv - 0.5) * 2.0 * qr_half;

        if has_cyl {
            if req.cyl_axis == 1 {
                let ang = lx / cyl_r;
                lx = cyl_r * ang.sin();
                lz += cyl_r * (1.0 - ang.cos());
            } else {
                let ang = ly / cyl_r;
                ly = cyl_r * ang.sin();
                lz += cyl_r * (1.0 - ang.cos());
            }
        }
        if has_crease {
            if req.crease_axis == 1 {
                let diff = lx - crease_h;
                let d = diff.abs();
                lz += d * crease_sin;
                lx = crease_h + diff.signum() * d * crease_cos;
            } else {
                let diff = ly - crease_h;
                let d = diff.abs();
                lz += d * crease_sin;
                ly = crease_h + diff.signum() * d * crease_cos;
            }
        }
        if !req.extra_creases.is_empty() {
            match req.origami_kinematics {
                OrigamiKinematics::LegacyPiecewiseAffine => {
                    for fold in &req.extra_creases {
                        let (ny, nx) = fold.angle_deg.to_radians().sin_cos();
                        let hinge_pos = (fold.hinge - 0.5) * 2.0 * qr_half;
                        let proj = lx * nx + ly * ny;
                        let diff = proj - hinge_pos;
                        if diff > 0.0 {
                            let (fs, fc) = fold.fold_deg.to_radians().sin_cos();
                            let new_proj = hinge_pos + diff * fc;
                            let delta = new_proj - proj;
                            lx += delta * nx;
                            ly += delta * ny;
                            lz += diff * fs;
                        }
                    }
                }
                OrigamiKinematics::RigidSo3 => {
                    let [rx, ry, rz] =
                        apply_rigid_so3_creases(lx, ly, lz, qr_half, &req.extra_creases);
                    lx = rx;
                    ly = ry;
                    lz = rz;
                }
            }
        }
        [lx, ly, lz]
    };

    let project_uv = |u: f64, v: f64| -> Point {
        let [lx, ly, lz] = surface_local_3d(u, v);
        let mut pt = camera.project_world(lx, ly, lz);
        if has_barrel {
            let ux = (pt.x - optical_cx) / norm_r;
            let uy = (pt.y - optical_cy) / norm_r;
            let ru2 = ux * ux + uy * uy;
            let disc = 1.0 - 4.0 * req.barrel_k1 * ru2;
            if disc > 0.0 && ru2 > 1e-12 {
                let scale = 2.0 / (1.0 + disc.sqrt());
                pt = Point {
                    x: optical_cx + ux * scale * norm_r,
                    y: optical_cy + uy * scale * norm_r,
                };
            }
        }
        if req.crumple_rolling_shear.abs() > 1e-6 {
            let ny_rs = pt.y / (h as f64);
            pt.x += req.crumple_rolling_shear
                * (w as f64)
                * ((ny_rs - 0.5) + 0.35 * (std::f64::consts::PI * ny_rs).sin());
        }
        pt
    };

    projected.extend(uv.iter().map(|&(u, v)| project_uv(u, v)));
    let p1 = project_uv(0.0, 0.0);
    let p2 = project_uv(1.0, 0.0);
    let p3 = project_uv(0.0, 1.0);
    let p4 = project_uv(1.0, 1.0);
    let e0 = (p2.x - p1.x).hypot(p2.y - p1.y);
    let e1 = (p4.x - p3.x).hypot(p4.y - p3.y);
    let e2 = (p3.x - p1.x).hypot(p3.y - p1.y);
    let e3 = (p4.x - p2.x).hypot(p4.y - p2.y);
    let min_projected_pitch_px = e0.min(e1).min(e2).min(e3) / (n as f64);
    let img_to_unit_opt = unit_quad_img_to_unit(p1, p2, p3, p4);

    let card_white = if req.invert { 18.0 } else { 246.0 };
    let card_black = if req.invert { 242.0 } else { 16.0 };
    let finder_cut = 7.85 / (n as f64);

    let apply_lambertian = |u: f64, v: f64, lum: f64| -> f64 {
        if req.lambertian_strength <= 1e-6 {
            return lum;
        }
        let d_uv = 1e-3;
        let pu1 = surface_local_3d(u + d_uv, v);
        let pu0 = surface_local_3d(u - d_uv, v);
        let pv1 = surface_local_3d(u, v + d_uv);
        let pv0 = surface_local_3d(u, v - d_uv);
        let dux = pu1[0] - pu0[0];
        let duy = pu1[1] - pu0[1];
        let duz = pu1[2] - pu0[2];
        let dvx = pv1[0] - pv0[0];
        let dvy = pv1[1] - pv0[1];
        let dvz = pv1[2] - pv0[2];
        let nx = duy * dvz - duz * dvy;
        let ny = duz * dvx - dux * dvz;
        let nz = dux * dvy - duy * dvx;
        let n_len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
        let ndotl = ((nx * 0.36 - ny * 0.42 + nz * 0.833_066_6) / n_len).max(0.0);
        let diffuse = (0.25 + 0.90 * ndotl).clamp(0.24, 1.12);
        lum * (1.0 - req.lambertian_strength + req.lambertian_strength * diffuse)
    };

    let sample_card = |u_raw: f64, v_raw: f64, x_px: usize, y_px: usize| -> f64 {
        let mut u = u_raw + 1.37e-9;
        let mut v = v_raw + 1.37e-9;

        // Disjoint-basin phase cycle-slip (models discontinuous parallax / wrinkle overhang across a seam)
        if let Some(slip) = req.disjoint_basin_slip {
            let (ny, nx) = slip.seam_angle_deg.to_radians().sin_cos();
            let proj = (u - 0.5) * nx + (v - 0.5) * ny;
            let seam = slip.seam_hinge - 0.5;
            // Leave the three 7x7 finder + separator anchors intact so the pose anchor establishes
            // the baseline basin while the interior/opposite data basin experiences the 1-module slip.
            let in_finder = (u < finder_cut && v < finder_cut)
                || (u > 1.0 - finder_cut && v < finder_cut)
                || (u < finder_cut && v > 1.0 - finder_cut);
            let in_band = match slip.seam_end_hinge {
                Some(end_h) => proj > seam && proj < (end_h - 0.5),
                None => proj > seam,
            };
            if in_band && !in_finder {
                u += slip.slip_du_modules / (n as f64);
                v += slip.slip_dv_modules / (n as f64);
            }
        }

        if u < -qz_frac || u >= 1.0 + qz_frac || v < -qz_frac || v >= 1.0 + qz_frac {
            return background_lum(req.background, x_px, y_px, w, h, req.invert);
        }
        if req.finder_mask_bits != 0 {
            let masked = ((req.finder_mask_bits & 1) != 0 && u < finder_cut && v < finder_cut)
                || ((req.finder_mask_bits & 2) != 0 && u > 1.0 - finder_cut && v < finder_cut)
                || ((req.finder_mask_bits & 4) != 0 && u < finder_cut && v > 1.0 - finder_cut);
            if masked {
                return apply_lambertian(u, v, card_white);
            }
        }
        let mut base = card_white;
        if (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v) {
            let mx = u * (n as f64) + 1.37e-7;
            let my = v * (n as f64) + 1.37e-7;
            let col = (mx.floor().max(0.0) as usize).min(n - 1);
            let row = (my.floor().max(0.0) as usize).min(n - 1);
            let mcol = if req.mirror { n - 1 - col } else { col };
            let is_dark = req.matrix[row * n + mcol] == 1;
            if is_dark {
                if req.has_dot_radius {
                    let d = (mx - (col as f64 + 0.5)).hypot(my - (row as f64 + 0.5));
                    base = if d <= req.dot_radius {
                        card_black
                    } else {
                        card_white
                    };
                } else {
                    base = card_black;
                }
            }
            if glint_mask[row * n + mcol] == 1 {
                if req.glint_saturate_white {
                    base = 253.0;
                } else if req.glint_hard_flip {
                    base = if is_dark { card_white } else { card_black };
                } else {
                    let d = (mx - (col as f64 + 0.5)).hypot(my - (row as f64 + 0.5));
                    if d <= 0.78 {
                        let mid = 0.5 * (card_white + card_black);
                        let sign = if card_white > card_black { 1.0 } else { -1.0 };
                        base = if is_dark {
                            mid + sign * 24.0
                        } else {
                            mid - sign * 24.0
                        };
                    }
                }
            }
        }
        for sp in &req.splats {
            let d = (u - sp.u).hypot(v - sp.v);
            if d <= sp.radius {
                let op = sp.opacity * (1.0 - 0.35 * (d / sp.radius.max(1e-6)));
                base = base * (1.0 - op) + sp.luminance * op;
            }
        }
        apply_lambertian(u, v, base)
    };

    let invert_pixel = |px: f64, py: f64| -> Option<(f64, f64)> {
        if has_nonlinear_surface {
            let m = img_to_unit_opt?;
            let (mut u, mut v) = apply_homography(&m, px, py);
            if !(-0.65..=1.65).contains(&u) || !(-0.65..=1.65).contains(&v) {
                return None;
            }
            let eps = 1e-4;
            let mut converged = false;
            for _ in 0..12 {
                let cur = project_uv(u, v);
                let ex = px - cur.x;
                let ey = py - cur.y;
                if ex * ex + ey * ey < 1e-4 {
                    converged = true;
                    break;
                }
                let pu = project_uv(u + eps, v);
                let pv = project_uv(u, v + eps);
                let j00 = (pu.x - cur.x) / eps;
                let j10 = (pu.y - cur.y) / eps;
                let j01 = (pv.x - cur.x) / eps;
                let j11 = (pv.y - cur.y) / eps;
                let det = j00 * j11 - j01 * j10;
                if det.abs() < 1e-9 {
                    break;
                }
                u += ((j11 * ex - j01 * ey) / det).clamp(-0.35, 0.35);
                v += ((-j10 * ex + j00 * ey) / det).clamp(-0.35, 0.35);
            }
            if !converged {
                let chk = project_uv(u, v);
                let ex = px - chk.x;
                let ey = py - chk.y;
                if ex * ex + ey * ey >= 0.09 {
                    return None;
                }
            }
            return Some((u, v));
        }

        if !has_barrel && !has_cyl && !has_crease {
            let m = img_to_unit_opt?;
            return Some(apply_homography(&m, px, py));
        }

        let (px_u, py_u) = if has_barrel {
            let dx = (px - optical_cx) / norm_r;
            let dy = (py - optical_cy) / norm_r;
            let r2 = dx * dx + dy * dy;
            let denom = 1.0 + req.barrel_k1 * r2;
            if denom <= 0.05 {
                return None;
            }
            let inv = 1.0 / denom;
            (
                optical_cx + dx * inv * norm_r,
                optical_cy + dy * inv * norm_r,
            )
        } else {
            (px, py)
        };

        let (o, d) = camera.local_ray(px_u, py_u);

        if !has_cyl && !has_crease {
            if d[2].abs() < 1e-12 {
                return None;
            }
            let t = -o[2] / d[2];
            if t <= 0.05 {
                return None;
            }
            let lx = o[0] + t * d[0];
            let ly = o[1] + t * d[1];
            return Some((0.5 + lx * inv_2half, 0.5 + ly * inv_2half));
        }

        if has_cyl && !has_crease {
            let oz = o[2] - cyl_r;
            let (oa, da) = if req.cyl_axis == 1 {
                (o[0], d[0])
            } else {
                (o[1], d[1])
            };
            let a = da * da + d[2] * d[2];
            if a < 1e-12 {
                return None;
            }
            let b = 2.0 * (oa * da + oz * d[2]);
            let c = oa * oa + oz * oz - cyl_r * cyl_r;
            let disc = b * b - 4.0 * a * c;
            if disc < 0.0 {
                return None;
            }
            let sq = disc.sqrt();
            let inv2a = 0.5 / a;
            let t1 = (-b - sq) * inv2a;
            let t2 = (-b + sq) * inv2a;
            let roots = if t1 <= t2 { [t1, t2] } else { [t2, t1] };
            for t in roots {
                if t <= 0.05 {
                    continue;
                }
                let lx = o[0] + t * d[0];
                let ly = o[1] + t * d[1];
                let lz = o[2] + t * d[2];
                let (u, v) = if req.cyl_axis == 1 {
                    let ang = lx.atan2(cyl_r - lz);
                    (0.5 + (cyl_r * ang) * inv_2half, 0.5 + ly * inv_2half)
                } else {
                    let ang = ly.atan2(cyl_r - lz);
                    (0.5 + lx * inv_2half, 0.5 + (cyl_r * ang) * inv_2half)
                };
                if u >= -qz_frac && u < 1.0 + qz_frac && v >= -qz_frac && v < 1.0 + qz_frac {
                    return Some((u, v));
                }
            }
            return None;
        }

        if has_crease && !has_cyl {
            let (oa, da, ob, db) = if req.crease_axis == 1 {
                (o[0], d[0], o[1], d[1])
            } else {
                (o[1], d[1], o[0], d[0])
            };
            let mut best_t = f64::INFINITY;
            let mut best_uv = None;
            for side in [-1.0f64, 1.0f64] {
                let na = -side * crease_sin;
                let nz = crease_cos;
                let denom = da * na + d[2] * nz;
                if denom.abs() < 1e-12 {
                    continue;
                }
                let t = -((oa - crease_h) * na + o[2] * nz) / denom;
                if t <= 0.05 || t >= best_t {
                    continue;
                }
                let pa = oa + t * da;
                let pb = ob + t * db;
                let pz = o[2] + t * d[2];
                let dist_along = side * (pa - crease_h) * crease_cos + pz * crease_sin;
                if dist_along < -1e-9 {
                    continue;
                }
                let orig_a = crease_h + side * dist_along;
                let (u, v) = if req.crease_axis == 1 {
                    (0.5 + orig_a * inv_2half, 0.5 + pb * inv_2half)
                } else {
                    (0.5 + pb * inv_2half, 0.5 + orig_a * inv_2half)
                };
                if u >= -qz_frac && u < 1.0 + qz_frac && v >= -qz_frac && v < 1.0 + qz_frac {
                    best_t = t;
                    best_uv = Some((u, v));
                }
            }
            return best_uv;
        }

        if d[2].abs() < 1e-12 {
            return None;
        }
        let t0 = -o[2] / d[2];
        if t0 <= 0.05 {
            return None;
        }
        let mut u = 0.5 + (o[0] + t0 * d[0]) * inv_2half;
        let mut v = 0.5 + (o[1] + t0 * d[1]) * inv_2half;
        if !(-0.6..=1.6).contains(&u) || !(-0.6..=1.6).contains(&v) {
            return None;
        }
        let eps = 1e-4;
        for _ in 0..8 {
            let cur = project_uv(u, v);
            let ex = px - cur.x;
            let ey = py - cur.y;
            if ex * ex + ey * ey < 1e-4 {
                break;
            }
            let pu = project_uv(u + eps, v);
            let pv = project_uv(u, v + eps);
            let j00 = (pu.x - cur.x) / eps;
            let j10 = (pu.y - cur.y) / eps;
            let j01 = (pv.x - cur.x) / eps;
            let j11 = (pv.y - cur.y) / eps;
            let det = j00 * j11 - j01 * j10;
            if det.abs() < 1e-9 {
                break;
            }
            u += (j11 * ex - j01 * ey) / det;
            v += (-j10 * ex + j00 * ey) / det;
        }
        Some((u, v))
    };

    let mut raw = vec![0.0f32; w * h];
    let offsets: &[f64] = if req.subsamples <= 1 {
        &[0.0]
    } else {
        &[-0.25, 0.25]
    };
    let inv_samples = 1.0 / ((offsets.len() * offsets.len()) as f64);

    let q0 = -qz_frac - 0.08;
    let q1 = 1.0 + qz_frac + 0.08;
    let boundary_pts = [
        project_uv(q0, q0),
        project_uv(0.5, q0),
        project_uv(q1, q0),
        project_uv(q1, 0.5),
        project_uv(q1, q1),
        project_uv(0.5, q1),
        project_uv(q0, q1),
        project_uv(q0, 0.5),
        project_uv(0.5, 0.5),
    ];
    let b_min_x = boundary_pts
        .iter()
        .map(|p| p.x)
        .fold(f64::INFINITY, f64::min);
    let b_max_x = boundary_pts
        .iter()
        .map(|p| p.x)
        .fold(f64::NEG_INFINITY, f64::max);
    let b_min_y = boundary_pts
        .iter()
        .map(|p| p.y)
        .fold(f64::INFINITY, f64::min);
    let b_max_y = boundary_pts
        .iter()
        .map(|p| p.y)
        .fold(f64::NEG_INFINITY, f64::max);
    let pad_px = ((b_max_x - b_min_x).max(b_max_y - b_min_y) * 0.22).max(24.0);
    let card_x0 = (b_min_x - pad_px).floor().max(0.0) as usize;
    let card_x1 = ((b_max_x + pad_px).ceil() as usize).min(w.saturating_sub(1));
    let card_y0 = (b_min_y - pad_px).floor().max(0.0) as usize;
    let card_y1 = ((b_max_y + pad_px).ceil() as usize).min(h.saturating_sub(1));

    for y in 0..h {
        let row_off = y * w;
        if y < card_y0 || y > card_y1 {
            for x in 0..w {
                raw[row_off + x] = background_lum(req.background, x, y, w, h, req.invert) as f32;
            }
            continue;
        }
        for x in 0..w {
            if x < card_x0 || x > card_x1 {
                raw[row_off + x] = background_lum(req.background, x, y, w, h, req.invert) as f32;
                continue;
            }
            let mut sum = 0.0;
            for &sy in offsets {
                let py = y as f64 + 0.5 + sy;
                for &sx in offsets {
                    let px = x as f64 + 0.5 + sx;
                    if let Some((u, v)) = invert_pixel(px, py) {
                        sum += sample_card(u, v, x, y);
                    } else {
                        sum += background_lum(req.background, x, y, w, h, req.invert);
                    }
                }
            }
            raw[row_off + x] = (sum * inv_samples) as f32;
        }
    }

    if !req.extra_symbols.is_empty() {
        let min_side = (w.min(h)) as f64;
        let focal = req.focal_scale * min_side;
        let distance = 2.4;
        for extra in &req.extra_symbols {
            let en = extra.matrix_n;
            if en == 0 {
                continue;
            }
            let eqz = extra.quiet_zone_modules / (en as f64);
            let ecx = extra.center_u * (w as f64);
            let ecy = extra.center_v * (h as f64);
            let erot = euler_rotation(extra.pitch_deg, extra.yaw_deg, extra.roll_deg);
            let e_half = ((extra.fill_ratio * min_side) / (2.0 * focal)) * distance;
            let proj_extra = |u: f64, v: f64| -> Point {
                let lx = (u - 0.5) * 2.0 * e_half;
                let ly = (v - 0.5) * 2.0 * e_half;
                let rx = erot[0] * lx + erot[1] * ly;
                let ry = erot[3] * lx + erot[4] * ly;
                let rz = (erot[6] * lx + erot[7] * ly + distance).max(0.05);
                Point {
                    x: ecx + (focal * rx) / rz,
                    y: ecy + (focal * ry) / rz,
                }
            };
            let ep1 = proj_extra(0.0, 0.0);
            let ep2 = proj_extra(1.0, 0.0);
            let ep3 = proj_extra(0.0, 1.0);
            let ep4 = proj_extra(1.0, 1.0);
            let Some(e_img_to_unit) = unit_quad_img_to_unit(ep1, ep2, ep3, ep4) else {
                continue;
            };
            let q_corners = [
                proj_extra(-eqz, -eqz),
                proj_extra(1.0 + eqz, -eqz),
                proj_extra(-eqz, 1.0 + eqz),
                proj_extra(1.0 + eqz, 1.0 + eqz),
            ];
            let min_x = q_corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
            let max_x = q_corners
                .iter()
                .map(|p| p.x)
                .fold(f64::NEG_INFINITY, f64::max);
            let min_y = q_corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
            let max_y = q_corners
                .iter()
                .map(|p| p.y)
                .fold(f64::NEG_INFINITY, f64::max);
            let x0 = (min_x.floor() as isize - 2).clamp(0, (w - 1) as isize) as usize;
            let x1 = (max_x.ceil() as isize + 2).clamp(0, (w - 1) as isize) as usize;
            let y0 = (min_y.floor() as isize - 2).clamp(0, (h - 1) as isize) as usize;
            let y1 = (max_y.ceil() as isize + 2).clamp(0, (h - 1) as isize) as usize;
            let e_white = if extra.invert { 18.0 } else { 246.0 };
            let e_black = if extra.invert { 242.0 } else { 16.0 };

            for y in y0..=y1 {
                for x in x0..=x1 {
                    let prev = f64::from(raw[y * w + x]);
                    let mut sum = 0.0;
                    let mut hits = 0usize;
                    for &sy in offsets {
                        for &sx in offsets {
                            let (u, v) = apply_homography(
                                &e_img_to_unit,
                                x as f64 + 0.5 + sx,
                                y as f64 + 0.5 + sy,
                            );
                            if u >= -eqz && u < 1.0 + eqz && v >= -eqz && v < 1.0 + eqz {
                                hits += 1;
                                if (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v) {
                                    let col = ((u * en as f64) as usize).min(en - 1);
                                    let row = ((v * en as f64) as usize).min(en - 1);
                                    sum += if extra.matrix[row * en + col] == 1 {
                                        e_black
                                    } else {
                                        e_white
                                    };
                                } else {
                                    sum += e_white;
                                }
                            } else {
                                sum += prev;
                            }
                        }
                    }
                    if hits > 0 {
                        raw[y * w + x] = (sum * inv_samples) as f32;
                    }
                }
            }
        }
    }

    let (sh_sin, sh_cos) = req.shadow_angle_deg.to_radians().sin_cos();
    let inv_wm1 = 1.0 / (w.saturating_sub(1).max(1) as f64);
    let inv_hm1 = 1.0 / (h.saturating_sub(1).max(1) as f64);
    if (req.has_gradient && req.grad_strength != 0.0) || req.has_cast_shadow {
        for y in 0..h {
            let ny = y as f64 * inv_hm1;
            let row_off = y * w;
            for x in 0..w {
                let nx = x as f64 * inv_wm1;
                let mut val = f64::from(raw[row_off + x]);
                if req.has_gradient && req.grad_strength != 0.0 {
                    let proj = (nx - 0.5) * req.grad_dir[0] + (ny - 0.5) * req.grad_dir[1];
                    val *= (1.0 + proj * req.grad_strength).max(0.12);
                }
                if req.has_cast_shadow {
                    let proj = (nx - 0.5) * sh_cos + (ny - 0.5) * sh_sin + 0.5;
                    if proj < req.shadow_split {
                        val *= req.shadow_dark_factor;
                    }
                }
                raw[row_off + x] = val as f32;
            }
        }
    }

    let mut blurred = gaussian_blur_2d(&raw, w, h, req.blur_sigma);
    if req.has_shallow_dof && req.dof_near_sigma.max(req.dof_far_sigma) > 0.05 {
        let s0 = req.dof_near_sigma.max(0.0);
        let s1 = req.dof_far_sigma.max(0.0);
        let bands = [
            gaussian_blur_2d(&raw, w, h, s0),
            gaussian_blur_2d(&raw, w, h, s0 + (s1 - s0) * 0.25),
            gaussian_blur_2d(&raw, w, h, s0 + (s1 - s0) * 0.50),
            gaussian_blur_2d(&raw, w, h, s0 + (s1 - s0) * 0.75),
            gaussian_blur_2d(&raw, w, h, s1),
        ];
        let (d_sin, d_cos) = req.dof_angle_deg.to_radians().sin_cos();
        let mut blended = vec![0.0f32; w * h];
        for y in 0..h {
            let ny = (y as f64) * inv_hm1 - 0.5;
            let r_off = y * w;
            for x in 0..w {
                let nx = (x as f64) * inv_wm1 - 0.5;
                let alpha = (nx * d_cos + ny * d_sin + 0.5).clamp(0.0, 1.0);
                let pos = alpha * 4.0;
                let b_idx = (pos.floor() as usize).min(3);
                let frac = (pos - b_idx as f64) as f32;
                blended[r_off + x] =
                    bands[b_idx][r_off + x] * (1.0 - frac) + bands[b_idx + 1][r_off + x] * frac;
            }
        }
        blurred = blended;
    }
    if req.has_motion_blur && req.motion_length_px > 0.5 {
        let taps = ((req.motion_length_px * 2.0).ceil() as usize).max(5) | 1;
        let denom_t = (taps - 1) as f64;
        let (uy, ux) = req.motion_angle_deg.to_radians().sin_cos();
        let curve_scale = (req.motion_curve_deg / 90.0) * 0.25 * req.motion_length_px;
        let inv_taps = 1.0 / (taps as f32);
        let mut smeared = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0f32;
                for t in 0..taps {
                    let s = (t as f64) / denom_t - 0.5;
                    let along = s * req.motion_length_px;
                    let sag = curve_scale * (4.0 * s * s - 1.0);
                    let fx = x as f64 + along * ux - sag * uy;
                    let fy = y as f64 + along * uy + sag * ux;
                    acc += sample_bilinear_f32(&blurred, w, h, fx, fy);
                }
                smeared[y * w + x] = acc * inv_taps;
            }
        }
        blurred = smeared;
    }

    let mut gray = vec![0u8; w * h];
    let glare_inv_s2 = if req.has_glare {
        1.0 / (req.glare_sigma * req.glare_sigma)
    } else {
        0.0
    };

    for y in 0..h {
        let ny = y as f64 * inv_hm1;
        let row_off = y * w;
        for x in 0..w {
            let nx = x as f64 * inv_wm1;
            let mut val = f64::from(blurred[row_off + x]);
            val = (val - 128.0) * req.contrast + 128.0;
            val *= req.brightness;

            if req.has_glare && req.glare_strength > 0.0 {
                let d2 = (nx - req.glare_u).powi(2) + (ny - req.glare_v).powi(2);
                val += req.glare_strength * (-d2 * glare_inv_s2).exp();
            }
            if req.has_moire && req.moire_period_px > 0.5 {
                let c = req.moire_chirp;
                let chirp_x = 1.0 + c * (nx - 0.5 + 0.35 * (ny - 0.5));
                let chirp_y = 1.0 + c * (ny - 0.5 - 0.25 * (nx - 0.5));
                let phi_x = (std::f64::consts::TAU * x as f64 / req.moire_period_px) * chirp_x;
                let phi_y =
                    (std::f64::consts::TAU * y as f64 / (req.moire_period_px * 1.07)) * chirp_y;
                let harmonic = if c != 0.0 {
                    0.25 * (2.0 * phi_x + 0.6).sin()
                } else {
                    0.0
                };
                val += req.moire_amplitude * (phi_x.sin() * phi_y.cos() + harmonic);
            }
            if req.shot_noise_gain > 0.0 {
                let std = (val.max(1.0) * req.shot_noise_gain).sqrt();
                val += rng.sample_gaussian() * std;
            }
            if req.noise_sigma > 0.0 {
                val += rng.sample_gaussian() * req.noise_sigma;
            }
            gray[row_off + x] = val.round().clamp(0.0, 255.0) as u8;
        }
    }

    let corners = if req.mirror {
        [p2, p1, p4, p3]
    } else {
        [p1, p2, p3, p4]
    };
    SceneResp {
        has_corners: !req.is_negative_target,
        corners: if req.is_negative_target {
            [Point::default(); 4]
        } else {
            corners
        },
        min_projected_pitch_px: if req.is_negative_target {
            0.0
        } else {
            min_projected_pitch_px
        },
        gray,
    }
}

/// Canonical Axis 22 requests and labels for both the optical corpus and geometric oracle.
pub fn axis22_multifold_cases() -> Vec<(SceneReq, String)> {
    // Axis 22: Multi-Crease Origami (2..3 intersecting / oblique C^0 folds + Lambertian shading)
    let orig_qr = encode_str(
        "https://qristal.dev/ablation/axis22-multi-crease-origami",
        EncodeOptions {
            ec_level: EcLevel::M,
            version: Version::new(4),
            mask: Some(2),
            emit_utf8_eci: false,
        },
    )
    .expect("valid V4-M QR");
    let axis22_folds: &[(f64, f64, usize)] = &[
        (22.0, -18.0, 2),
        (28.0, -24.0, 2),
        (34.0, -28.0, 2),
        (38.0, -32.0, 2),
        (30.0, -26.0, 3),
        (36.0, -30.0, 3),
        (42.0, -34.0, 3),
    ];
    let mut cases = Vec::with_capacity(axis22_folds.len());
    for (idx, &(f1, f2, n_folds)) in axis22_folds.iter().enumerate() {
        let mut creases = vec![
            CreaseFold {
                angle_deg: 24.0,
                hinge: 0.42,
                fold_deg: f1,
            },
            CreaseFold {
                angle_deg: 108.0,
                hinge: 0.56,
                fold_deg: f2,
            },
        ];
        if n_folds == 3 {
            creases.push(CreaseFold {
                angle_deg: 62.0,
                hinge: 0.68,
                fold_deg: f1 * 0.65,
            });
        }
        let req = SceneReq {
            width: 640,
            height: 640,
            matrix_n: orig_qr.size,
            matrix: orig_qr.modules.clone(),
            fill_ratio: 0.66,
            pitch_deg: 14.0,
            yaw_deg: -11.0,
            roll_deg: 7.0,
            extra_creases: creases,
            lambertian_strength: 0.55,
            background: 5,
            seed: 2200 + idx as u32,
            ..SceneReq::default()
        };
        cases.push((
            req,
            format!("{n_folds}-crease origami ({f1:.0}° / {f2:.0}°) + Lambertian"),
        ));
    }
    cases
}

/// Builds the 28-scene deterministic Theoretical Ablation Suite (`Axes 22..25`, 7 levels each).
pub fn build_theoretical_ablation_suite() -> Vec<AblationScene> {
    let mut scenes = Vec::with_capacity(28);

    for (idx, (req, description)) in axis22_multifold_cases().into_iter().enumerate() {
        let resp = render_scene(&req);
        scenes.push(AblationScene {
            id: format!("ablation-axis22-L{}", idx + 1),
            axis: "axis22_multi_crease_origami",
            level: idx + 1,
            description,
            expected_payload: "https://qristal.dev/ablation/axis22-multi-crease-origami".to_owned(),
            width: req.width,
            height: req.height,
            corners: resp.corners,
            rgba: gray_to_rgba8(&resp.gray),
        });
    }

    // Axis 23: Scattered Multi-Byte Single-Bit Specular Saturation Glints on V2-M (`t = 8` bytes, 16 EC bytes = 128 parity bits)
    // Classical byte-level Berlekamp-Massey fails at > 8 bytes; byte-level GMD erasure fails at > 16 bytes!
    let glint_qr = encode_str(
        "AXIS23-BINARY-NULLSPACE",
        EncodeOptions {
            ec_level: EcLevel::M,
            version: Version::new(2),
            mask: Some(0),
            emit_utf8_eci: false,
        },
    )
    .expect("valid V2-M QR");
    let coords_v2 = zigzag_data_coords(glint_qr.version);
    let glint_counts = [10usize, 14, 18, 22, 26, 30, 34];
    for (idx, &k_bytes) in glint_counts.iter().enumerate() {
        let mut glints = Vec::with_capacity(k_bytes);
        // Pick 1 dark module (`bit = 1` washed to saturated white `253`) in `k_bytes` distinct RS bytes!
        let mut picked_bytes = 0usize;
        for byte_idx in 0..(coords_v2.len() / 8) {
            if picked_bytes >= k_bytes {
                break;
            }
            for bit_in_byte in 0..8 {
                let (r, c) = coords_v2[byte_idx * 8 + ((byte_idx + bit_in_byte) % 8)];
                let ru = usize::from(r);
                let cu = usize::from(c);
                if glint_qr.modules[ru * glint_qr.size + cu] == 1 {
                    glints.push((ru, cu));
                    picked_bytes += 1;
                    break;
                }
            }
        }
        let req = SceneReq {
            width: 520,
            height: 520,
            matrix_n: glint_qr.size,
            matrix: glint_qr.modules.clone(),
            fill_ratio: 0.68,
            pitch_deg: 8.0,
            yaw_deg: -6.0,
            glint_coords: glints,
            glint_saturate_white: true,
            blur_sigma: 0.25,
            noise_sigma: 1.5,
            seed: 2300 + idx as u32,
            ..SceneReq::default()
        };
        let resp = render_scene(&req);
        scenes.push(AblationScene {
            id: format!("ablation-axis23-L{}", idx + 1),
            axis: "axis23_scattered_bit_glints",
            level: idx + 1,
            description: format!(
                "{picked_bytes} distinct bytes with 1 saturated dark->white specular glint on V2-M (t=8)"
            ),
            expected_payload: "AXIS23-BINARY-NULLSPACE".to_owned(),
            width: req.width,
            height: req.height,
            corners: resp.corners,
            rgba: gray_to_rgba8(&resp.gray),
        });
    }

    // Axis 24: Disjoint-Basin Phase Cycle-Slip on 2-block interleaved V5-M (`48` EC bytes = `384` parity bits, `t = 12` bytes/block)
    let slip_qr = encode_str(
        "https://qristal.dev/axis24-coupled-basin",
        EncodeOptions {
            ec_level: EcLevel::M,
            version: Version::new(5),
            mask: Some(3),
            emit_utf8_eci: false,
        },
    )
    .expect("valid V5-M QR");
    let slip_specs: &[(f64, f64, f64, f64)] = &[
        (0.0, 0.74, 1.00, 0.0),
        (0.0, 0.66, 1.00, 0.0),
        (90.0, 0.66, 0.0, 1.00),
        (0.0, 0.58, 1.00, 0.0),
        (0.0, 0.52, 1.00, 0.0),
        (90.0, 0.52, 0.0, 1.00),
        (0.0, 0.48, -1.00, 0.0),
    ];
    for (idx, &(ang, hinge, du, dv)) in slip_specs.iter().enumerate() {
        let req = SceneReq {
            width: 620,
            height: 620,
            matrix_n: slip_qr.size,
            matrix: slip_qr.modules.clone(),
            fill_ratio: 0.68,
            pitch_deg: 9.0,
            yaw_deg: -7.0,
            disjoint_basin_slip: Some(DisjointBasinSlip {
                seam_angle_deg: ang,
                seam_hinge: hinge,
                seam_end_hinge: None,
                slip_du_modules: du,
                slip_dv_modules: dv,
            }),
            blur_sigma: 0.3,
            noise_sigma: 1.5,
            seed: 2400 + idx as u32,
            ..SceneReq::default()
        };
        let resp = render_scene(&req);
        scenes.push(AblationScene {
            id: format!("ablation-axis24-L{}", idx + 1),
            axis: "axis24_disjoint_basin_phase_slip",
            level: idx + 1,
            description: format!(
                "Disjoint basin slip ({du:+.2}, {dv:+.2}) mod across seam {ang:.0}° @ {hinge:.2} on V5-M"
            ),
            expected_payload: "https://qristal.dev/axis24-coupled-basin".to_owned(),
            width: req.width,
            height: req.height,
            corners: resp.corners,
            rgba: gray_to_rgba8(&resp.gray),
        });
    }

    // Axis 25: Non-Commutative Steep Perspective Tilt (58°..65°) + Camera Motion Blur (4..14px)
    let tilt_blur_qr = encode_str(
        "https://qristal.dev/axis25-tilt",
        EncodeOptions {
            ec_level: EcLevel::Q,
            version: Version::new(3),
            mask: Some(1),
            emit_utf8_eci: false,
        },
    )
    .expect("valid V3-Q QR");
    let tilt_blur_specs: &[(f64, f64, f64)] = &[
        (54.0, 4.5, 18.0),
        (56.0, 6.0, 24.0),
        (58.0, 7.5, -32.0),
        (60.0, 9.0, 15.0),
        (61.0, 10.5, 42.0),
        (62.5, 12.0, -20.0),
        (64.0, 13.5, 28.0),
    ];
    for (idx, &(pitch, mlen, mang)) in tilt_blur_specs.iter().enumerate() {
        let req = SceneReq {
            width: 760,
            height: 760,
            matrix_n: tilt_blur_qr.size,
            matrix: tilt_blur_qr.modules.clone(),
            fill_ratio: 0.72,
            pitch_deg: pitch,
            yaw_deg: 12.0,
            roll_deg: -8.0,
            has_motion_blur: true,
            motion_length_px: mlen,
            motion_angle_deg: mang,
            blur_sigma: 0.45,
            noise_sigma: 2.0,
            background: 2,
            seed: 2500 + idx as u32,
            ..SceneReq::default()
        };
        let resp = render_scene(&req);
        scenes.push(AblationScene {
            id: format!("ablation-axis25-L{}", idx + 1),
            axis: "axis25_steep_tilt_motion_blur",
            level: idx + 1,
            description: format!(
                "Steep tilt {pitch:.1}° + linear motion blur {mlen:.1}px @ {mang:.0}°"
            ),
            expected_payload: "https://qristal.dev/axis25-tilt".to_owned(),
            width: req.width,
            height: req.height,
            corners: resp.corners,
            rgba: gray_to_rgba8(&resp.gray),
        });
    }

    scenes
}

/// Builds the 14-scene 2nd-Generation GASI Theoretical Ablation Suite (`Axes 26..27`):
/// - `Axis 26`: High-Version Multi-Block (`V10-H`: 8 blocks, `V20-H`: 25 blocks) Localized Disjoint-Basin
///   Crease Slip where prefix-4 block truncation (`MAX_COUPLED_PARITY_ROWS`) fails to span the crease.
/// - `Axis 27`: Sub-Nyquist (`1.15..1.85 px/module`) Heavy 2D Isotropic Optical Blur + Scattered Glints
///   testing 4-Lane Sparse Walsh-Quotient 2D PSF disambiguation over RS nullspace candidates.
pub fn build_gasi_second_gen_ablation_suite() -> Vec<AblationScene> {
    let mut scenes = Vec::with_capacity(14);

    // Axis 26 (7 levels): High-Version Multi-Block (`V20-H`: 25 RS blocks) Interior Pinched Pleat `[0 | ±1 | 0]`
    // Cannot be solved by single half-plane splicing (`[0 | ±1]`), and prefix-4 block truncation (`1,024` rows)
    // misses blocks spanning the interior strip — directly testing `BlockSchurQuotientSolver` across all 25 blocks!
    let v20_payload =
        "HTTPS://QRISTAL.DEV/GASI/AXIS26/MULTIBLOCK-SCHUR-QUOTIENT-V20H-25BLOCKS-PROOF";
    let v20_qr = encode_str(
        v20_payload,
        EncodeOptions {
            ec_level: EcLevel::H,
            version: Version::new(20),
            mask: Some(2),
            emit_utf8_eci: false,
        },
    )
    .expect("valid V20-H QR");
    let axis26_specs: &[(f64, f64, f64, f64, f64)] = &[
        (0.0, 0.26, 0.50, 1.0, 0.0),
        (0.0, 0.50, 0.74, 1.0, 0.0),
        (0.0, 0.26, 0.74, -1.0, 0.0),
        (90.0, 0.26, 0.50, 0.0, 1.0),
        (90.0, 0.50, 0.74, 0.0, 1.0),
        (90.0, 0.26, 0.74, 0.0, -1.0),
        (0.0, 0.50, 0.74, -1.0, 0.0),
    ];
    for (idx, &(ang, h0, h1, du, dv)) in axis26_specs.iter().enumerate() {
        let req = SceneReq {
            width: 920,
            height: 920,
            matrix_n: v20_qr.size,
            matrix: v20_qr.modules.clone(),
            box_size: 0.76,
            pitch_deg: 4.0,
            yaw_deg: -3.0,
            blur_sigma: 0.35,
            noise_sigma: 1.2,
            background: 1,
            seed: 2600 + idx as u32,
            disjoint_basin_slip: Some(DisjointBasinSlip {
                seam_angle_deg: ang,
                seam_hinge: h0,
                seam_end_hinge: Some(h1),
                slip_du_modules: du,
                slip_dv_modules: dv,
            }),
            ..SceneReq::default()
        };
        let resp = render_scene(&req);
        scenes.push(AblationScene {
            id: format!("ablation-axis26-L{}", idx + 1),
            axis: "axis26_multiblock_schur_quotient",
            level: idx + 1,
            description: format!(
                "V20-H (25 RS blocks) interior pleat [{h0:.2}..{h1:.2}] @ {ang:.0}°, slip ({du:+.1}, {dv:+.1}) mod"
            ),
            expected_payload: v20_payload.to_owned(),
            width: req.width,
            height: req.height,
            corners: resp.corners,
            rgba: gray_to_rgba8(&resp.gray),
        });
    }

    // Axis 27 (7 levels): Sub-Nyquist / Low-PPM (`1.38..2.25 px/module`) + 2D PSF Blur + Scattered Glints
    let v2_payload = "https://qristal.dev/w27";
    let v2_qr = encode_str(
        v2_payload,
        EncodeOptions {
            ec_level: EcLevel::H,
            version: Version::new(3),
            mask: Some(3),
            emit_utf8_eci: false,
        },
    )
    .expect("valid V3-H QR");
    let coords = zigzag_data_coords(v2_qr.version);
    let step = (coords.len() / 32).max(1);
    let mut glint_splats = Vec::with_capacity(28);
    for g in 0..28 {
        let (mr, mc) = coords[(g * step + 5) % coords.len()];
        glint_splats.push(Splat {
            u: (f64::from(mc) + 0.5) / (v2_qr.size as f64),
            v: (f64::from(mr) + 0.5) / (v2_qr.size as f64),
            radius: 0.44 / (v2_qr.size as f64),
            luminance: 253.0,
            opacity: 0.97,
        });
    }
    let axis27_specs: &[(usize, f64, usize)] = &[
        (112, 0.85, 16),
        (98, 0.90, 18),
        (88, 0.95, 20),
        (80, 1.00, 22),
        (72, 1.05, 24),
        (66, 1.10, 26),
        (60, 1.15, 28),
    ];
    for (idx, &(dim, b_sig, n_glints)) in axis27_specs.iter().enumerate() {
        let req = SceneReq {
            width: dim,
            height: dim,
            matrix_n: v2_qr.size,
            matrix: v2_qr.modules.clone(),
            box_size: 0.70,
            blur_sigma: b_sig,
            noise_sigma: 2.2,
            background: 1,
            seed: 2700 + idx as u32,
            splats: glint_splats[..n_glints].to_vec(),
            ..SceneReq::default()
        };
        let resp = render_scene(&req);
        scenes.push(AblationScene {
            id: format!("ablation-axis27-L{}", idx + 1),
            axis: "axis27_low_ppm_2d_blur_glint",
            level: idx + 1,
            description: format!(
                "V2-H {dim}x{dim} low-ppm + 2D PSF sigma={b_sig:.2}px + {n_glints} glints"
            ),
            expected_payload: v2_payload.to_owned(),
            width: req.width,
            height: req.height,
            corners: resp.corners,
            rgba: gray_to_rgba8(&resp.gray),
        });
    }

    scenes
}

/// Fast deterministic SplitMix64 PRNG for reproducible adversarial negative generation.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministically synthesizes one strict non-QR / cross-symbology / 3-finder BCH-impostor
/// `Gray8` frame (`width x height`, `0 MB` disk footprint) across 4 adversarial families:
/// 0. `1d_barcode_dense`: EAN-13 / Code-128 multi-bar 1D symbologies with rotated perspective & digits.
/// 1. `aztec_datamatrix_impostor`: Aztec concentric bullseye rings & DataMatrix L-border grids.
/// 2. `qr_shell_noncodeword_impostor`: Authentic `V1..V8` 3-finder + alignment + timing + valid BCH(15,5)
///    format shell filled with non-RS random/periodic data modules + uncertain glint erasures (`|LLR| ~ 0`)
///    to directly attack the RS & nullspace decoders.
/// 3. `periodic_grating_typography`: 2D periodic architectural grids, checkerboards, and dense text blocks.
pub fn generate_adversarial_negative_gray8(idx: usize) -> (&'static str, usize, usize, Vec<u8>) {
    let mut rng = 0xD1B5_4A32_D192_ED03_u64 ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let family = idx & 3;
    let w = 384usize;
    let h = 384usize;
    let bg = 218u8.saturating_add((splitmix64(&mut rng) % 28) as u8);
    let ink = 16u8.saturating_add((splitmix64(&mut rng) % 26) as u8);
    let mut gray = vec![bg; w * h];

    let angle = (((splitmix64(&mut rng) % 360) as f64) - 180.0).to_radians() * 0.35;
    let ca = angle.cos();
    let sa = angle.sin();
    let cx = (w as f64) * 0.5;
    let cy = (h as f64) * 0.5;

    match family {
        0 => {
            // 1D high-density barcode bars + guard bars + fake caption ticks
            let n_bars = 64 + (splitmix64(&mut rng) % 48) as usize;
            let bar_w = (2.2 + ((splitmix64(&mut rng) % 25) as f64) * 0.08).max(1.8);
            let total_w = (n_bars as f64) * bar_w;
            let bar_h = 120.0 + (splitmix64(&mut rng) % 90) as f64;
            let mut pattern = vec![false; n_bars];
            for (bi, slot) in pattern.iter_mut().enumerate() {
                *slot =
                    if bi < 3 || bi + 3 >= n_bars || (bi >= n_bars / 2 - 1 && bi <= n_bars / 2 + 1)
                    {
                        bi % 2 == 0
                    } else {
                        (splitmix64(&mut rng) & 1) != 0
                    };
            }
            for y in 0..h {
                let dy = (y as f64) - cy;
                for x in 0..w {
                    let dx = (x as f64) - cx;
                    let rx = dx * ca + dy * sa;
                    let ry = -dx * sa + dy * ca;
                    if ry.abs() <= bar_h * 0.5 && rx.abs() <= total_w * 0.5 {
                        let bi = (((rx + total_w * 0.5) / bar_w).floor() as usize).min(n_bars - 1);
                        if pattern[bi] {
                            gray[y * w + x] = ink;
                        }
                    }
                }
            }
        }
        1 => {
            // Aztec concentric bullseye + DataMatrix L-border non-QR 2D matrix symbology
            let grid_n = 23 + ((splitmix64(&mut rng) % 10) as usize) * 2;
            let pitch = 7.0 + ((splitmix64(&mut rng) % 20) as f64) * 0.15;
            let half = (grid_n as f64) * pitch * 0.5;
            let is_aztec = (idx >> 2) & 1 == 0;
            let mut mat = vec![false; grid_n * grid_n];
            let mid = (grid_n / 2) as isize;
            for r in 0..grid_n {
                for c in 0..grid_n {
                    let cheb = (r as isize - mid).abs().max((c as isize - mid).abs());
                    mat[r * grid_n + c] = if is_aztec && cheb <= 5 {
                        // Aztec bullseye has 1:1:1:1:1 concentric square rings (NOT QR 3-corner 1:1:3:1:1!)
                        cheb % 2 == 0
                    } else if !is_aztec && (r == grid_n - 1 || c == 0) {
                        true
                    } else if !is_aztec && (r == 0 || c == grid_n - 1) {
                        (r + c) % 2 == 0
                    } else {
                        (splitmix64(&mut rng) & 1) != 0
                    };
                }
            }
            for y in 0..h {
                let dy = (y as f64) - cy;
                for x in 0..w {
                    let dx = (x as f64) - cx;
                    let rx = dx * ca + dy * sa + half;
                    let ry = -dx * sa + dy * ca + half;
                    if rx >= 0.0 && ry >= 0.0 && rx < half * 2.0 && ry < half * 2.0 {
                        let mc = ((rx / pitch).floor() as usize).min(grid_n - 1);
                        let mr = ((ry / pitch).floor() as usize).min(grid_n - 1);
                        if mat[mr * grid_n + mc] {
                            gray[y * w + x] = ink;
                        }
                    }
                }
            }
        }
        2 => {
            // Authentic 3-Finder + Timing + Alignment + Valid BCH(15,5) Format Shell + Non-Codeword Body!
            let ver_num = 1 + ((idx / 4) % 6) as u8;
            let ec = EcLevel::ALL[(idx / 24) % 4];
            let mask_id = ((idx / 96) % 8) as u8;
            let shell = encode_str(
                "SEED",
                EncodeOptions {
                    ec_level: ec,
                    version: Version::new(ver_num),
                    mask: Some(mask_id),
                    emit_utf8_eci: false,
                },
            )
            .expect("valid shell QR");
            let n = shell.size;
            let mut modules = shell.modules;
            let data_coords = zigzag_data_coords(shell.version);
            // Replace ALL data & EC modules with structured/random bits guaranteed far from the seed codeword
            // (`>= 45%` bit flips across every interleaved block) plus mid-gray (`128`) erasure patches!
            let mut mid_gray_mask = vec![false; n * n];
            let period = 2 + (splitmix64(&mut rng) % 7) as usize;
            for (bi, &(r_u8, c_u8)) in data_coords.iter().enumerate() {
                let cell = usize::from(r_u8) * n + usize::from(c_u8);
                let rnd_bit = if (idx / 4) & 1 == 0 {
                    ((splitmix64(&mut rng) >> 11) & 1) as u8
                } else {
                    u8::from((bi % period) < (period / 2)) ^ ((splitmix64(&mut rng) & 1) as u8)
                };
                modules[cell] ^= 1 ^ (rnd_bit & 1);
                if bi % 9 == 0 {
                    mid_gray_mask[cell] = true; // Force uncertain `LLR ~ 0` bits so nullspace solver triggers!
                }
            }
            let pitch = (250.0 / (n as f64)).clamp(4.0, 10.0);
            let half = (n as f64) * pitch * 0.5;
            for y in 0..h {
                let dy = (y as f64) - cy;
                for x in 0..w {
                    let dx = (x as f64) - cx;
                    let rx = dx * ca + dy * sa + half;
                    let ry = -dx * sa + dy * ca + half;
                    if rx >= 0.0 && ry >= 0.0 && rx < half * 2.0 && ry < half * 2.0 {
                        let mc = ((rx / pitch).floor() as usize).min(n - 1);
                        let mr = ((ry / pitch).floor() as usize).min(n - 1);
                        let cell = mr * n + mc;
                        if mid_gray_mask[cell] {
                            gray[y * w + x] = 126;
                        } else if modules[cell] != 0 {
                            gray[y * w + x] = ink;
                        }
                    }
                }
            }
        }
        _ => {
            // 2D periodic architectural / checkerboard / dense receipt typography grating
            let px_period = 5.0 + ((splitmix64(&mut rng) % 14) as f64);
            let py_period = 5.0 + ((splitmix64(&mut rng) % 14) as f64);
            let mode = (idx >> 2) % 3;
            for y in 0..h {
                let dy = (y as f64) - cy;
                for x in 0..w {
                    let dx = (x as f64) - cx;
                    let rx = dx * ca + dy * sa + 200.0;
                    let ry = -dx * sa + dy * ca + 200.0;
                    let gx = (rx / px_period).floor() as isize;
                    let gy = (ry / py_period).floor() as isize;
                    let dark = match mode {
                        0 => ((gx + gy) & 1) == 0 && (gx.abs() < 22 && gy.abs() < 22),
                        1 => (gx % 3 == 0 || gy % 4 == 0) && ((gx ^ gy) & 3 != 0),
                        _ => {
                            // Pseudo-text lines with glyph blocks
                            (gy & 1 == 0)
                                && (((gx as u64).wrapping_mul(0x517C_C1B7) ^ (gy as u64)) & 3 != 0)
                        }
                    };
                    if dark {
                        gray[y * w + x] = ink;
                    }
                }
            }
        }
    }

    // Add deterministic mild sensor shot noise (`±5` levels)
    for px in &mut gray {
        let jitter = ((splitmix64(&mut rng) % 11) as i16) - 5;
        *px = (*px as i16 + jitter).clamp(0, 255) as u8;
    }

    match family {
        0 => ("1d_barcode_dense", w, h, gray),
        1 => ("aztec_datamatrix_impostor", w, h, gray),
        2 => ("qr_shell_noncodeword_impostor", w, h, gray),
        _ => ("periodic_grating_typography", w, h, gray),
    }
}

/// Builds the four Axis 28 fold cases using the rigid `RigidSo3` hinge model.
///
/// Uses exact 3D `SO(3)` Rodrigues hinge rotations (isometric on every facet, ISO-standard finders)
/// so multi-fold vision robustness is measured cleanly without `LegacyPiecewiseAffine` stretching
/// or historical finder-stencil artifacts.
pub fn build_v04_rigid_so3_origami_suite() -> Vec<AblationScene> {
    let payload = "https://qristal.dev/v04/rigid-so3-origami-chart-atlas";
    let qr = encode_str(
        payload,
        EncodeOptions {
            ec_level: EcLevel::M,
            version: Version::new(5),
            mask: Some(2),
            emit_utf8_eci: false,
        },
    )
    .expect("valid V5-M QR");

    let specs: &[(&str, Vec<CreaseFold>)] = &[
        (
            "2-fold parallel accordion (34° / -30°)",
            vec![
                CreaseFold {
                    angle_deg: 0.0,
                    hinge: 0.36,
                    fold_deg: 34.0,
                },
                CreaseFold {
                    angle_deg: 0.0,
                    hinge: 0.66,
                    fold_deg: -30.0,
                },
            ],
        ),
        (
            "2-fold oblique accordion (38° / -34° @ 18°)",
            vec![
                CreaseFold {
                    angle_deg: 18.0,
                    hinge: 0.34,
                    fold_deg: 38.0,
                },
                CreaseFold {
                    angle_deg: 18.0,
                    hinge: 0.64,
                    fold_deg: -34.0,
                },
            ],
        ),
        (
            "3-fold parallel zig-zag (32° / -46° / 36°)",
            vec![
                CreaseFold {
                    angle_deg: 0.0,
                    hinge: 0.28,
                    fold_deg: 32.0,
                },
                CreaseFold {
                    angle_deg: 0.0,
                    hinge: 0.52,
                    fold_deg: -46.0,
                },
                CreaseFold {
                    angle_deg: 0.0,
                    hinge: 0.74,
                    fold_deg: 36.0,
                },
            ],
        ),
        (
            "3-fold oblique zig-zag (36° / -50° / 38° @ -14°)",
            vec![
                CreaseFold {
                    angle_deg: -14.0,
                    hinge: 0.27,
                    fold_deg: 36.0,
                },
                CreaseFold {
                    angle_deg: -14.0,
                    hinge: 0.51,
                    fold_deg: -50.0,
                },
                CreaseFold {
                    angle_deg: -14.0,
                    hinge: 0.73,
                    fold_deg: 38.0,
                },
            ],
        ),
    ];

    let mut scenes = Vec::with_capacity(specs.len());
    for (idx, (desc, creases)) in specs.iter().enumerate() {
        let req = SceneReq {
            width: 720,
            height: 720,
            matrix_n: qr.size,
            matrix: qr.modules.clone(),
            fill_ratio: 0.72,
            pitch_deg: 10.0,
            yaw_deg: -12.0,
            roll_deg: 5.0,
            extra_creases: creases.clone(),
            origami_kinematics: OrigamiKinematics::RigidSo3,
            lambertian_strength: 0.35,
            blur_sigma: 0.35,
            noise_sigma: 1.8,
            background: 2,
            seed: 2800 + idx as u32,
            ..SceneReq::default()
        };
        let resp = render_scene(&req);
        scenes.push(AblationScene {
            id: format!("ablation-axis28-L{}", idx + 1),
            axis: "axis28_rigid_so3_origami",
            level: idx + 1,
            description: format!("Rigid SO(3) {desc}"),
            expected_payload: payload.to_owned(),
            width: req.width,
            height: req.height,
            corners: resp.corners,
            rgba: gray_to_rgba8(&resp.gray),
        });
    }
    scenes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rigid_so3_multi_crease_is_exact_isometry_and_c0_continuous() {
        let qr_half = 0.5_f64;
        let creases = vec![
            CreaseFold {
                angle_deg: 15.0,
                hinge: 0.32,
                fold_deg: 42.0,
            },
            CreaseFold {
                angle_deg: 15.0,
                hinge: 0.65,
                fold_deg: -55.0,
            },
            CreaseFold {
                angle_deg: 15.0,
                hinge: 0.82,
                fold_deg: 38.0,
            },
        ];

        // 1. Verify exact 3D Euclidean isometry (`J^T J = I_2`) in the interior of all 4 facets
        let eps = 1e-6;
        let test_pts = [(-0.42, -0.10), (-0.02, 0.12), (0.22, -0.15), (0.42, 0.08)];
        for &(x, y) in &test_pts {
            let px1 = apply_rigid_so3_creases(x + eps, y, 0.0, qr_half, &creases);
            let px0 = apply_rigid_so3_creases(x - eps, y, 0.0, qr_half, &creases);
            let py1 = apply_rigid_so3_creases(x, y + eps, 0.0, qr_half, &creases);
            let py0 = apply_rigid_so3_creases(x, y - eps, 0.0, qr_half, &creases);
            let jx = [
                (px1[0] - px0[0]) / (2.0 * eps),
                (px1[1] - px0[1]) / (2.0 * eps),
                (px1[2] - px0[2]) / (2.0 * eps),
            ];
            let jy = [
                (py1[0] - py0[0]) / (2.0 * eps),
                (py1[1] - py0[1]) / (2.0 * eps),
                (py1[2] - py0[2]) / (2.0 * eps),
            ];
            let nx2 = jx[0] * jx[0] + jx[1] * jx[1] + jx[2] * jx[2];
            let ny2 = jy[0] * jy[0] + jy[1] * jy[1] + jy[2] * jy[2];
            let dot = jx[0] * jy[0] + jx[1] * jy[1] + jx[2] * jy[2];
            assert!((nx2 - 1.0).abs() < 1e-9, "||J_x||^2 = {nx2} at ({x},{y})");
            assert!((ny2 - 1.0).abs() < 1e-9, "||J_y||^2 = {ny2} at ({x},{y})");
            assert!(dot.abs() < 1e-9, "J_x . J_y = {dot} at ({x},{y})");
        }

        // 2. Verify C^0 continuity across every crease line (no seam jump!)
        let delta = 1e-7;
        for fold in &creases {
            let (ny, nx) = fold.angle_deg.to_radians().sin_cos();
            let h = (fold.hinge - 0.5) * 2.0 * qr_half;
            for &t in &[-0.25_f64, 0.0, 0.25] {
                let bx = h * nx + t * (-ny);
                let by = h * ny + t * nx;
                let p_minus = apply_rigid_so3_creases(
                    bx - delta * nx,
                    by - delta * ny,
                    0.0,
                    qr_half,
                    &creases,
                );
                let p_plus = apply_rigid_so3_creases(
                    bx + delta * nx,
                    by + delta * ny,
                    0.0,
                    qr_half,
                    &creases,
                );
                let dist = ((p_plus[0] - p_minus[0]).powi(2)
                    + (p_plus[1] - p_minus[1]).powi(2)
                    + (p_plus[2] - p_minus[2]).powi(2))
                .sqrt();
                assert!(
                    dist < 1e-5,
                    "crease discontinuity {dist} across hinge {}",
                    fold.hinge
                );
            }
        }
    }
}
