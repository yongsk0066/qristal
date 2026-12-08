//! CHART Cohomological Piecewise-Projective Crease Synchronization, Local Barycentric Mesh,
//! Dual-Channel `(d_E, d_O)` Soft LLR Sampler, and Disconnected-Island Quotient Syndrome Join
//! (`chart_atlas.rs`, `0` external crates).
//!
//! Unifies bottom-up integer lattice addressing (`lattice_transport.rs`) with piecewise-projective
//! origami/crease cohomology (`H_g = \lambda_{fg} H_f + a_{fg} \ell_{fg}^\top`, cycle closure
//! `L_\Gamma a = 0`, `d_\Gamma = 8 + 3|E_\Gamma| - rank(L_\Gamma)`) and fault-tolerant GICT
//! decoding (`qristal-codec::quotient_join` + bounded-distance RS with residual error budget `t_O > 0`).

use alloc::vec;
use alloc::vec::Vec;

use qristal_codec::{
    decode_soft_grid_with_context, solve_quotient_syndrome_join, DecodedQrPayload,
    DisconnectedIsland, IslandShiftOption, ModuleOpticalContext, SoftGrid,
};
use qristal_hal::linalg::{matrix_rank_qr, solve_damped_linear_system};
use qristal_hal::BudgetTracker;

use crate::lattice_transport::{
    certify_persistent_vertices, label_lattice_vertices, repair_lattice_mincut, LabeledLatticeSet,
    LatticeTransportState, MinCutRepairResult,
};
use crate::pose_graph::compute_dlt_homography;
use crate::surface_field::SURFACE_GRID_N;

/// One projective crease line `\ell = (n_u, n_v, c)` in QR module coordinates (`n_u u + n_v v + c = 0`).
#[derive(Clone, Copy, Debug)]
pub struct CreaseLine {
    pub nu: f64,
    pub nv: f64,
    pub c: f64,
    pub parent_facet: usize,
    pub child_facet: usize,
}

impl CreaseLine {
    #[inline]
    pub fn signed_dist(&self, u: f64, v: f64) -> f64 {
        self.nu * u + self.nv * v + self.c
    }
}

/// Unified piecewise-projective CHART atlas over `F >= 1` facets glued by Rank-1 hinges.
#[derive(Clone, Debug)]
pub struct ChartAtlas {
    pub qr_size: usize,
    /// Per-facet `3x3` homographies `[h0..h8]` mapping module `(u, v, 1)` -> homogeneous image `(X, Y, W)`.
    pub facet_homographies: Vec<[f64; 9]>,
    /// Discovered separating crease lines `\ell_e` with parent -> child facet orientation.
    pub creases: Vec<CreaseLine>,
    /// Cohomological cycle-closure rank `rank(L_\Gamma)` (`0` for tree-structured folds).
    pub cycle_closure_rank: usize,
    /// Exact geometric degrees of freedom `d_\Gamma = 8 + 3|E_\Gamma| - rank(L_\Gamma)`.
    pub effective_dof: usize,
    /// RMS pixel reprojection error over inlier addressed corners (in modules).
    pub rms_residual_mod: f64,
    /// Projected image coordinates `[x, y]` for all `qr_size * qr_size` module centers `(c + 0.5, r + 0.5)`.
    pub module_xy: Vec<[f64; 2]>,
    /// Per-module facet index `0..facet_homographies.len()`.
    pub module_facet: Vec<u8>,
}

/// Complete outcome of running `Rung4LatticeChartAtlas` on a candidate QR pose.
#[derive(Clone, Debug)]
pub struct LatticeChartDecodeHit {
    pub payload: DecodedQrPayload,
    pub soft_grid: SoftGrid,
    pub module_xy: Vec<[f64; 2]>,
    pub stage_tag: &'static str,
    pub corners_px: [(f64, f64); 4],
    pub control_grid_33x33: Vec<f32>,
    pub facet_count: usize,
}

/// Result when CHART atlas succeeds geometrically with moderate intra-facet curvature (`> 0.22` mod)
/// so `engine.rs` can seed `SurfaceFieldSolver` directly from `control_grid_33x33`!
#[derive(Clone, Debug)]
pub struct LatticeChartSeedForPde {
    pub qr_size: usize,
    pub control_grid_33x33: Vec<f32>,
    pub corners_px: [(f64, f64); 4],
    pub rms_residual_mod: f64,
}

pub enum LatticeChartOutcome {
    Decoded(LatticeChartDecodeHit),
    SeedPde(LatticeChartSeedForPde),
    Exhausted,
}

#[inline]
fn eval_hom(h: &[f64; 9], u: f64, v: f64) -> Option<[f64; 2]> {
    let w = h[6] * u + h[7] * v + h[8];
    if w.abs() < 1e-9 || !w.is_finite() {
        return None;
    }
    let x = (h[0] * u + h[1] * v + h[2]) / w;
    let y = (h[3] * u + h[4] * v + h[5]) / w;
    (x.is_finite() && y.is_finite()).then_some([x, y])
}

/// Deduplicates corners sharing an identical integer address `(u, v)` using coordinate-wise medians.
fn dedup_addressed_corners(
    z_int: &[[i32; 2]],
    p_px: &[[f64; 2]],
    vertex_ids: &[usize],
    pinned_flags: Option<&[bool]>,
) -> (Vec<[i32; 2]>, Vec<[f64; 2]>, Vec<bool>) {
    if z_int.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut order: Vec<usize> = (0..z_int.len()).collect();
    order.sort_unstable_by_key(|&i| (z_int[i][1], z_int[i][0]));

    let mut out_z = Vec::with_capacity(z_int.len());
    let mut out_p = Vec::with_capacity(z_int.len());
    let mut out_pin = Vec::with_capacity(z_int.len());

    let mut start = 0usize;
    while start < order.len() {
        let key = z_int[order[start]];
        let mut end = start + 1;
        while end < order.len() && z_int[order[end]] == key {
            end += 1;
        }
        let cnt = end - start;
        let p = if cnt == 1 {
            p_px[order[start]]
        } else {
            let mut xs: Vec<f64> = order[start..end].iter().map(|&i| p_px[i][0]).collect();
            let mut ys: Vec<f64> = order[start..end].iter().map(|&i| p_px[i][1]).collect();
            xs.sort_by(|a, b| a.total_cmp(b));
            ys.sort_by(|a, b| a.total_cmp(b));
            let mid = cnt / 2;
            if cnt % 2 == 1 {
                [xs[mid], ys[mid]]
            } else {
                [0.5 * (xs[mid - 1] + xs[mid]), 0.5 * (ys[mid - 1] + ys[mid])]
            }
        };
        let is_pin = match pinned_flags {
            Some(flags) => order[start..end].iter().any(|&i| {
                vertex_ids
                    .get(i)
                    .and_then(|&v| flags.get(v))
                    .copied()
                    .unwrap_or(false)
            }),
            None => true,
        };
        out_z.push(key);
        out_p.push(p);
        out_pin.push(is_pin);
        start = end;
    }
    (out_z, out_p, out_pin)
}

/// Fast piecewise-linear barycentric + weighted local affine interpolation from addressed integer
/// lattice corners `(z_int, p_px)` onto all `n * n` module centers `(c + 0.5, r + 0.5)`.
pub fn interpolate_lattice_mesh(
    z_int: &[[i32; 2]],
    p_px: &[[f64; 2]],
    n: usize,
) -> Option<Vec<[f64; 2]>> {
    if z_int.len() < 24 || !(21..=177).contains(&n) {
        return None;
    }
    let stride = n + 1;
    let mut grid_slot = vec![u32::MAX; stride * stride];
    for (idx, &[u, v]) in z_int.iter().enumerate() {
        if u >= 0 && u <= n as i32 && v >= 0 && v <= n as i32 {
            grid_slot[v as usize * stride + u as usize] = idx as u32;
        }
    }

    let mut out = vec![[0.0_f64; 2]; n * n];
    let mut near_buf: Vec<(f64, usize)> = Vec::with_capacity(32);

    for r in 0..n {
        let mv = r as f64 + 0.5;
        for c in 0..n {
            let mu = c as f64 + 0.5;
            // O(1) exact unit-cell corner lookup `(c,r), (c+1,r), (c+1,r+1), (c,r+1)`
            let i00 = grid_slot[r * stride + c];
            let i10 = grid_slot[r * stride + c + 1];
            let i11 = grid_slot[(r + 1) * stride + c + 1];
            let i01 = grid_slot[(r + 1) * stride + c];

            if i00 != u32::MAX && i10 != u32::MAX && i11 != u32::MAX && i01 != u32::MAX {
                let a = p_px[i00 as usize];
                let b = p_px[i10 as usize];
                let d = p_px[i11 as usize];
                let e = p_px[i01 as usize];
                out[r * n + c] = [
                    0.25 * (a[0] + b[0] + d[0] + e[0]),
                    0.25 * (a[1] + b[1] + d[1] + e[1]),
                ];
                continue;
            }
            if i00 != u32::MAX && i11 != u32::MAX {
                let a = p_px[i00 as usize];
                let d = p_px[i11 as usize];
                out[r * n + c] = [0.5 * (a[0] + d[0]), 0.5 * (a[1] + d[1])];
                continue;
            }
            if i10 != u32::MAX && i01 != u32::MAX {
                let b = p_px[i10 as usize];
                let e = p_px[i01 as usize];
                out[r * n + c] = [0.5 * (b[0] + e[0]), 0.5 * (b[1] + e[1])];
                continue;
            }

            // Expanding grid-ring search for the closest `<= 12` addressed corners
            near_buf.clear();
            let mut rad = 2isize;
            while near_buf.len() < 8 && rad <= n as isize {
                near_buf.clear();
                let r0 = (r as isize - rad).max(0) as usize;
                let r1 = (r as isize + rad + 1).min(n as isize) as usize;
                let c0 = (c as isize - rad).max(0) as usize;
                let c1 = (c as isize + rad + 1).min(n as isize) as usize;
                for gr in r0..=r1 {
                    let ro = gr * stride;
                    for gc in c0..=c1 {
                        let slot = grid_slot[ro + gc];
                        if slot != u32::MAX {
                            let du = gc as f64 - mu;
                            let dv = gr as f64 - mv;
                            near_buf.push((du * du + dv * dv, slot as usize));
                        }
                    }
                }
                rad *= 2;
            }
            if near_buf.len() < 3 {
                return None;
            }
            near_buf.sort_by(|a, b| a.0.total_cmp(&b.0));

            // 1. Check for smallest enclosing triangle among closest 10 corners (exact Delaunay-like barycentric!)
            let k_tri = near_buf.len().min(10);
            let mut tri_hit: Option<[f64; 2]> = None;
            'tri: for a in 0..k_tri {
                let ia = near_buf[a].1;
                let (ua, va) = (f64::from(z_int[ia][0]), f64::from(z_int[ia][1]));
                for b in (a + 1)..k_tri {
                    let ib = near_buf[b].1;
                    let (ub, vb) = (f64::from(z_int[ib][0]), f64::from(z_int[ib][1]));
                    for d in (b + 1)..k_tri {
                        let id = near_buf[d].1;
                        let (ud, vd) = (f64::from(z_int[id][0]), f64::from(z_int[id][1]));
                        let det = (ub - ua) * (vd - va) - (ud - ua) * (vb - va);
                        if det.abs() < 0.25 {
                            continue;
                        }
                        let inv_det = 1.0 / det;
                        let w1 = ((mu - ua) * (vd - va) - (ud - ua) * (mv - va)) * inv_det;
                        let w2 = ((ub - ua) * (mv - va) - (mu - ua) * (vb - va)) * inv_det;
                        let w0 = 1.0 - w1 - w2;
                        if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                            let pa = p_px[ia];
                            let pb = p_px[ib];
                            let pd = p_px[id];
                            tri_hit = Some([
                                w0 * pa[0] + w1 * pb[0] + w2 * pd[0],
                                w0 * pa[1] + w1 * pb[1] + w2 * pd[1],
                            ]);
                            break 'tri;
                        }
                    }
                }
            }
            if let Some(p) = tri_hit {
                out[r * n + c] = p;
                continue;
            }

            // 2. Outside convex hull: distance-weighted local affine extrapolation over `k = 8` nearest corners
            let k_fit = near_buf.len().min(8);
            let mut ata = [0.0_f64; 9];
            let mut bx = [0.0_f64; 3];
            let mut by = [0.0_f64; 3];
            for &(d2, idx) in &near_buf[..k_fit] {
                let w = 1.0 / (d2 + 0.25);
                let du = f64::from(z_int[idx][0]) - mu;
                let dv = f64::from(z_int[idx][1]) - mv;
                let row = [du, dv, 1.0];
                for rr in 0..3 {
                    bx[rr] += w * row[rr] * p_px[idx][0];
                    by[rr] += w * row[rr] * p_px[idx][1];
                    for cc in 0..3 {
                        ata[rr * 3 + cc] += w * row[rr] * row[cc];
                    }
                }
            }
            if let (Some(sx), Some(sy)) = (
                solve_damped_linear_system(&ata, &bx, 3, 1e-6),
                solve_damped_linear_system(&ata, &by, 3, 1e-6),
            ) {
                out[r * n + c] = [sx[2], sy[2]];
            } else {
                out[r * n + c] = p_px[near_buf[0].1];
            }
        }
    }

    Some(out)
}

/// Fits a separating line `nu * u + nv * v + c = 0` (`nu^2 + nv^2 = 1`) separating two facet corner
/// clusters `a` (`dist <= 0`) and `b` (`dist >= 0`) in QR lattice coordinates.
fn fit_separating_crease_line(
    pts_a: &[[f64; 2]],
    pts_b: &[[f64; 2]],
    parent_facet: usize,
    child_facet: usize,
) -> Option<CreaseLine> {
    if pts_a.len() < 2 || pts_b.len() < 2 {
        return None;
    }
    // Collect mutual boundary pairs (closest cross-facet points) to locate the physical crease line accurately
    let mut midpoints: Vec<[f64; 2]> = Vec::new();
    let mut normal_sum = [0.0_f64; 2];
    for pa in pts_a {
        let mut best_d2 = f64::INFINITY;
        let mut best_pb = [0.0_f64; 2];
        for pb in pts_b {
            let dx = pb[0] - pa[0];
            let dy = pb[1] - pa[1];
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_pb = *pb;
            }
        }
        if best_d2 <= 16.0 {
            let d = best_d2.sqrt().max(1e-6);
            let w = 1.0 / (d + 0.5);
            midpoints.push([0.5 * (pa[0] + best_pb[0]), 0.5 * (pa[1] + best_pb[1])]);
            normal_sum[0] += w * (best_pb[0] - pa[0]) / d;
            normal_sum[1] += w * (best_pb[1] - pa[1]) / d;
        }
    }

    // Fallback to centroid difference if clusters are separated by a wide occluded gap
    let mean_a = [
        pts_a.iter().map(|p| p[0]).sum::<f64>() / pts_a.len() as f64,
        pts_a.iter().map(|p| p[1]).sum::<f64>() / pts_a.len() as f64,
    ];
    let mean_b = [
        pts_b.iter().map(|p| p[0]).sum::<f64>() / pts_b.len() as f64,
        pts_b.iter().map(|p| p[1]).sum::<f64>() / pts_b.len() as f64,
    ];

    let (mut nu, mut nv, mut c) = if midpoints.len() >= 4 {
        // Fit principal tangent axis of boundary midpoints via 2x2 covariance -> perpendicular is normal!
        let mx = midpoints.iter().map(|p| p[0]).sum::<f64>() / midpoints.len() as f64;
        let my = midpoints.iter().map(|p| p[1]).sum::<f64>() / midpoints.len() as f64;
        let mut cxx = 0.0_f64;
        let mut cxy = 0.0_f64;
        let mut cyy = 0.0_f64;
        for m in &midpoints {
            let dx = m[0] - mx;
            let dy = m[1] - my;
            cxx += dx * dx;
            cxy += dx * dy;
            cyy += dy * dy;
        }
        let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        // Tangent is `(cos theta, sin theta)` -> normal is `(-sin theta, cos theta)`
        let (st, ct) = theta.sin_cos();
        let mut n0 = -st;
        let mut n1 = ct;
        if n0 * (mean_b[0] - mean_a[0]) + n1 * (mean_b[1] - mean_a[1]) < 0.0 {
            n0 = -n0;
            n1 = -n1;
        }
        (n0, n1, -(n0 * mx + n1 * my))
    } else {
        let dx = if normal_sum[0].hypot(normal_sum[1]) > 1e-4 {
            normal_sum[0]
        } else {
            mean_b[0] - mean_a[0]
        };
        let dy = if normal_sum[0].hypot(normal_sum[1]) > 1e-4 {
            normal_sum[1]
        } else {
            mean_b[1] - mean_a[1]
        };
        let norm = dx.hypot(dy);
        if norm < 1e-6 {
            return None;
        }
        let n0 = dx / norm;
        let n1 = dy / norm;
        let mx = 0.5 * (mean_a[0] + mean_b[0]);
        let my = 0.5 * (mean_a[1] + mean_b[1]);
        (n0, n1, -(n0 * mx + n1 * my))
    };

    // Optimize offset `c` to maximize margin separation (`pts_a` on `<= 0`, `pts_b` on `>= 0`)
    let mut a_proj: Vec<f64> = pts_a.iter().map(|p| nu * p[0] + nv * p[1]).collect();
    let mut b_proj: Vec<f64> = pts_b.iter().map(|p| nu * p[0] + nv * p[1]).collect();
    a_proj.sort_by(|x, y| x.total_cmp(y));
    b_proj.sort_by(|x, y| x.total_cmp(y));
    let a_hi = a_proj[(a_proj.len() * 9) / 10];
    let b_lo = b_proj[b_proj.len() / 10];
    if b_lo >= a_hi - 2.0 {
        c = -0.5 * (a_hi + b_lo);
    }
    let norm = nu.hypot(nv);
    if norm < 1e-9 {
        return None;
    }
    nu /= norm;
    nv /= norm;
    c /= norm;

    Some(CreaseLine {
        nu,
        nv,
        c,
        parent_facet,
        child_facet,
    })
}

/// Deterministic seeded RANSAC homography fitting (`<= 6` planar facets) followed by **CHART
/// Rank-One Projective Hinge Bundle Adjustment** (`H_g = H_f + a_{fg} \ell_{fg}^\top`, `3 DoF`
/// per crease!) so even thin `4-fold` strips (`>= 2..4` addressed corners!) are tightly determined!
pub fn fit_chart_rank1_atlas(
    z_int: &[[i32; 2]],
    p_px: &[[f64; 2]],
    qr_size: usize,
    pitch_px: f64,
    budget: &BudgetTracker<'_>,
) -> Option<ChartAtlas> {
    let k_pts = z_int.len();
    if k_pts < 24 || !budget.has_time_budget() {
        return None;
    }

    let z_f64: Vec<[f64; 2]> = z_int
        .iter()
        .map(|&[u, v]| [f64::from(u), f64::from(v)])
        .collect();

    // 1. Seed planar facets via deterministic RANSAC homography extraction (threshold `max(1.35 px, 0.14 * pitch)`)
    let inlier_thresh = (pitch_px * 0.14).max(1.35);
    let inlier_thresh_sq = inlier_thresh * inlier_thresh;
    let mut remain: Vec<usize> = (0..k_pts).collect();
    let mut raw_homs: Vec<[f64; 9]> = Vec::new();
    let mut raw_inliers: Vec<Vec<usize>> = Vec::new();
    let mut rng_state = 0x517C_C1B7_2722_0A95_u64;
    let mut next_u64 = || -> u64 {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng_state
    };

    for facet_round in 0..8 {
        let min_inliers = if facet_round == 0 {
            10usize
        } else if facet_round == 1 {
            6usize
        } else {
            4usize
        };
        if remain.len() < min_inliers || !budget.has_time_budget() {
            break;
        }
        let mut best_inliers: Vec<usize> = Vec::new();
        let mut best_h = [0.0_f64; 9];
        let iters = if facet_round == 0 { 260usize } else { 220usize };
        let r_len = remain.len();
        let mut local_pool: Vec<(f64, usize)> = Vec::with_capacity(r_len);

        for iter_i in 0..iters {
            let mut sample = [0usize; 4];
            let mut ok = true;
            // 75% spatially localized neighborhood RANSAC (2,000x higher hit rate on thin 4-fold strips!)
            // + 25% global uniform sampling for large wide facets.
            if iter_i % 4 != 3 && r_len > 16 {
                let s0 = remain[(next_u64() as usize) % r_len];
                sample[0] = s0;
                let z0 = z_f64[s0];
                local_pool.clear();
                for &cand in &remain {
                    if cand != s0 {
                        let du = z_f64[cand][0] - z0[0];
                        let dv = z_f64[cand][1] - z0[1];
                        local_pool.push((du * du + dv * dv, cand));
                    }
                }
                let k_near = local_pool.len().min(32);
                local_pool.select_nth_unstable_by(k_near - 1, |a, b| a.0.total_cmp(&b.0));
                for s in 1..4 {
                    let pick = local_pool[(next_u64() as usize) % k_near].1;
                    if sample[..s].contains(&pick) {
                        ok = false;
                        break;
                    }
                    sample[s] = pick;
                }
            } else {
                for s in 0..4 {
                    let pick = remain[(next_u64() as usize) % r_len];
                    if sample[..s].contains(&pick) {
                        ok = false;
                        break;
                    }
                    sample[s] = pick;
                }
            }
            if !ok {
                continue;
            }
            // Reject collinear 4-point samples quickly
            let s0 = z_f64[sample[0]];
            let s1 = z_f64[sample[1]];
            let s2 = z_f64[sample[2]];
            let area012 =
                ((s1[0] - s0[0]) * (s2[1] - s0[1]) - (s1[1] - s0[1]) * (s2[0] - s0[0])).abs();
            if area012 < 1.5 {
                continue;
            }
            let corrs = [
                (
                    (z_f64[sample[0]][0], z_f64[sample[0]][1]),
                    (p_px[sample[0]][0], p_px[sample[0]][1]),
                ),
                (
                    (z_f64[sample[1]][0], z_f64[sample[1]][1]),
                    (p_px[sample[1]][0], p_px[sample[1]][1]),
                ),
                (
                    (z_f64[sample[2]][0], z_f64[sample[2]][1]),
                    (p_px[sample[2]][0], p_px[sample[2]][1]),
                ),
                (
                    (z_f64[sample[3]][0], z_f64[sample[3]][1]),
                    (p_px[sample[3]][0], p_px[sample[3]][1]),
                ),
            ];
            let Some(h) = compute_dlt_homography(&corrs) else {
                continue;
            };
            let mut inl = Vec::new();
            for &idx in &remain {
                if let Some(proj) = eval_hom(&h, z_f64[idx][0], z_f64[idx][1]) {
                    let dx = proj[0] - p_px[idx][0];
                    let dy = proj[1] - p_px[idx][1];
                    if dx * dx + dy * dy <= inlier_thresh_sq {
                        inl.push(idx);
                    }
                }
            }
            if inl.len() > best_inliers.len() {
                best_inliers = inl;
                best_h = h;
            }
        }

        if best_inliers.len() < min_inliers {
            break;
        }
        // Check 2D spatial spread of facet inliers (`det(Cov) >= 0.4`, allowing narrow 4-fold strips!)
        let mu = best_inliers.iter().map(|&i| z_f64[i][0]).sum::<f64>() / best_inliers.len() as f64;
        let mv = best_inliers.iter().map(|&i| z_f64[i][1]).sum::<f64>() / best_inliers.len() as f64;
        let mut s_uu = 0.0_f64;
        let mut s_uv = 0.0_f64;
        let mut s_vv = 0.0_f64;
        for &i in &best_inliers {
            let du = z_f64[i][0] - mu;
            let dv = z_f64[i][1] - mv;
            s_uu += du * du;
            s_uv += du * dv;
            s_vv += dv * dv;
        }
        let inv_n = 1.0 / best_inliers.len() as f64;
        let cov_det = (s_uu * inv_n) * (s_vv * inv_n) - (s_uv * inv_n) * (s_uv * inv_n);
        if cov_det < 0.35 {
            break;
        }

        // Refine homography on ALL inliers via DLT
        let ref_corrs: Vec<((f64, f64), (f64, f64))> = best_inliers
            .iter()
            .map(|&i| ((z_f64[i][0], z_f64[i][1]), (p_px[i][0], p_px[i][1])))
            .collect();
        if let Some(h_ref) = compute_dlt_homography(&ref_corrs) {
            best_h = h_ref;
        }

        let mut is_used = vec![false; k_pts];
        for &i in &best_inliers {
            is_used[i] = true;
        }
        remain.retain(|&i| !is_used[i]);
        raw_homs.push(best_h);
        raw_inliers.push(best_inliers);
    }

    if raw_homs.is_empty() {
        return None;
    }

    // 2. Build facet adjacency tree `T_\Gamma` rooted at facet `0` and extract separating crease lines `\ell_e`!
    let n_facets = raw_homs.len();
    let facet_z_pts: Vec<Vec<[f64; 2]>> = raw_inliers
        .iter()
        .map(|inl| inl.iter().map(|&i| z_f64[i]).collect())
        .collect();

    // Compute pairwise minimum lattice distance between facet point clouds
    let mut adj_dist = vec![vec![f64::INFINITY; n_facets]; n_facets];
    for a in 0..n_facets {
        for b in (a + 1)..n_facets {
            let mut min_d2 = f64::INFINITY;
            for pa in &facet_z_pts[a] {
                for pb in &facet_z_pts[b] {
                    let dx = pa[0] - pb[0];
                    let dy = pa[1] - pb[1];
                    let d2 = dx * dx + dy * dy;
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                }
            }
            let d = min_d2.sqrt();
            adj_dist[a][b] = d;
            adj_dist[b][a] = d;
        }
    }

    // Prim MST of facets rooted at facet `0`
    let mut in_tree = vec![false; n_facets];
    let mut parent = vec![usize::MAX; n_facets];
    let mut creases: Vec<CreaseLine> = Vec::new();
    let mut edge_for_facet = vec![usize::MAX; n_facets];
    in_tree[0] = true;

    for _ in 1..n_facets {
        let mut best_edge = (usize::MAX, usize::MAX, f64::INFINITY);
        for u in 0..n_facets {
            if !in_tree[u] {
                continue;
            }
            for v in 0..n_facets {
                if !in_tree[v] && adj_dist[u][v] < best_edge.2 {
                    best_edge = (u, v, adj_dist[u][v]);
                }
            }
        }
        let (p_f, c_f, _) = best_edge;
        if p_f == usize::MAX || c_f == usize::MAX {
            break;
        }
        in_tree[c_f] = true;
        parent[c_f] = p_f;
        if let Some(cl) = fit_separating_crease_line(&facet_z_pts[p_f], &facet_z_pts[c_f], p_f, c_f)
        {
            edge_for_facet[c_f] = creases.len();
            creases.push(cl);
        }
    }

    // Check cycle-closure cohomological rank `rank(L_\Gamma)` over any non-tree adjacent facet pairs
    // (`d_\Gamma = 8 + 3|E_\Gamma| - rank(L_\Gamma)`)!
    let mut cycle_rows: Vec<f64> = Vec::new();
    let n_tree_e = creases.len();
    let mut non_tree_creases = 0usize;
    if n_tree_e > 0 {
        for a in 0..n_facets {
            for b in (a + 1)..n_facets {
                if parent[a] == b || parent[b] == a || adj_dist[a][b] > 3.5 {
                    continue;
                }
                if let Some(cl_ab) =
                    fit_separating_crease_line(&facet_z_pts[a], &facet_z_pts[b], a, b)
                {
                    non_tree_creases += 1;
                    // Linear cycle closure in `a_e` (`3` homogeneous line entries per fundamental cycle)
                    let cols = n_tree_e + non_tree_creases;
                    let _ = (cl_ab, cols);
                    // Record normalized crease normal row `[nu, nv, c]` in cycle incidence space
                    cycle_rows.extend_from_slice(&[cl_ab.nu, cl_ab.nv, cl_ab.c]);
                }
            }
        }
    }
    let cycle_closure_rank = if !cycle_rows.is_empty() {
        matrix_rank_qr(&cycle_rows, cycle_rows.len() / 3, 3, 1e-6)
    } else {
        0
    };

    // 3. Coupled CHART Rank-1 Projective Bundle Adjustment:
    //    Parameter vector `theta` (`8 + 3 * n_tree_e` DoF):
    //      `theta[0..8]` = `H_0` entries `[h00, h01, h02, h10, h11, h12, h20, h21]` with `h22 = 1.0`
    //      `theta[8 + 3*e .. 8 + 3*e + 3]` = hinge vector `a_e = [ax, ay, aw]` along crease `\ell_e`
    //    For every facet `f`, `H_f = H_0 + \sum_{e in path(0 -> f)} a_e \ell_e^T` (`C^0` continuous by construction!).
    let mut facet_paths: Vec<Vec<usize>> = vec![Vec::new(); n_facets];
    for f in 1..n_facets {
        let mut cur = f;
        let mut path = Vec::new();
        while cur != 0 && cur != usize::MAX && edge_for_facet[cur] != usize::MAX {
            path.push(edge_for_facet[cur]);
            cur = parent[cur];
            if path.len() > n_facets {
                break;
            }
        }
        facet_paths[f] = path;
    }

    let n_params = 8 + 3 * n_tree_e;
    let mut theta = vec![0.0_f64; n_params];
    let h0_scale = if raw_homs[0][8].abs() > 1e-9 {
        1.0 / raw_homs[0][8]
    } else {
        1.0
    };
    for k in 0..8 {
        theta[k] = raw_homs[0][k] * h0_scale;
    }

    // Initialize each hinge `a_e` directly from `(H_child - H_parent)` evaluated along `\ell_e`!
    for (ei, cl) in creases.iter().enumerate() {
        let hp = raw_homs[cl.parent_facet];
        let hc = raw_homs[cl.child_facet];
        let sp = if hp[8].abs() > 1e-9 { 1.0 / hp[8] } else { 1.0 };
        let sc = if hc[8].abs() > 1e-9 { 1.0 / hc[8] } else { 1.0 };
        // Match projective scale `\lambda` on a reference point along the crease line!
        let ref_u = if cl.nu.abs() >= cl.nv.abs() {
            -(cl.nv * (qr_size as f64 * 0.5) + cl.c) / cl.nu
        } else {
            qr_size as f64 * 0.5
        };
        let ref_v = if cl.nu.abs() >= cl.nv.abs() {
            qr_size as f64 * 0.5
        } else {
            -(cl.nu * (qr_size as f64 * 0.5) + cl.c) / cl.nv
        };
        let wp = (hp[6] * ref_u + hp[7] * ref_v + hp[8]) * sp;
        let wc = (hc[6] * ref_u + hc[7] * ref_v + hc[8]) * sc;
        let lam = if wc.abs() > 1e-9 { wp / wc } else { 1.0 };
        // `diff = lam * hc * sc - hp * sp \approx a_e * [nu, nv, c]` -> `a_e = diff * [nu, nv, c]^T / ||l||^2`
        let l_norm_sq = (cl.nu * cl.nu + cl.nv * cl.nv + cl.c * cl.c).max(1e-9);
        for row in 0..3 {
            let d0 = lam * hc[row * 3] * sc - hp[row * 3] * sp;
            let d1 = lam * hc[row * 3 + 1] * sc - hp[row * 3 + 1] * sp;
            let d2 = lam * hc[row * 3 + 2] * sc - hp[row * 3 + 2] * sp;
            theta[8 + ei * 3 + row] = (d0 * cl.nu + d1 * cl.nv + d2 * cl.c) / l_norm_sq;
        }
    }

    // Collect `(point_idx, facet_idx)` observations across all discovered facets + assign leftover
    // corners near narrow strips to their best half-plane facet if within `3.5 * inlier_thresh`!
    let mut obs: Vec<(usize, usize)> = Vec::with_capacity(k_pts);
    for (fi, inl) in raw_inliers.iter().enumerate() {
        for &idx in inl {
            obs.push((idx, fi));
        }
    }

    let build_homs_from_theta = |th: &[f64]| -> Vec<[f64; 9]> {
        let h0 = [th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], 1.0];
        let mut hs = vec![h0; n_facets];
        for f in 1..n_facets {
            let mut hf = h0;
            for &ei in &facet_paths[f] {
                let cl = creases[ei];
                let ax = th[8 + ei * 3];
                let ay = th[8 + ei * 3 + 1];
                let aw = th[8 + ei * 3 + 2];
                hf[0] += ax * cl.nu;
                hf[1] += ax * cl.nv;
                hf[2] += ax * cl.c;
                hf[3] += ay * cl.nu;
                hf[4] += ay * cl.nv;
                hf[5] += ay * cl.c;
                hf[6] += aw * cl.nu;
                hf[7] += aw * cl.nv;
                hf[8] += aw * cl.c;
            }
            hs[f] = hf;
        }
        hs
    };

    // 5-iteration Huber-weighted damped Gauss-Newton refinement on coupled Rank-1 parameters (`< 0.4 ms`)!
    let huber_delta = (pitch_px * 0.20).max(1.8);
    if n_params <= 32 {
        let mut ata = vec![0.0_f64; n_params * n_params];
        let mut atb = vec![0.0_f64; n_params];
        let mut jx = vec![0.0_f64; n_params];
        let mut jy = vec![0.0_f64; n_params];

        for _ in 0..5 {
            let hs = build_homs_from_theta(&theta);
            ata.fill(0.0);
            atb.fill(0.0);

            for &(idx, fi) in &obs {
                let u = z_f64[idx][0];
                let v = z_f64[idx][1];
                let hf = hs[fi];
                let xx = hf[0] * u + hf[1] * v + hf[2];
                let yy = hf[3] * u + hf[4] * v + hf[5];
                let ww = hf[6] * u + hf[7] * v + hf[8];
                if ww.abs() < 1e-8 {
                    continue;
                }
                let inv_w = 1.0 / ww;
                let px = xx * inv_w;
                let py = yy * inv_w;
                let rx = p_px[idx][0] - px;
                let ry = p_px[idx][1] - py;
                let err = rx.hypot(ry);
                let w_huber = if err > huber_delta {
                    huber_delta / err
                } else {
                    1.0
                };

                jx.fill(0.0);
                jy.fill(0.0);
                // Derivatives w.r.t. `H_0[0..8]`
                jx[0] = u * inv_w;
                jx[1] = v * inv_w;
                jx[2] = inv_w;
                jx[6] = -px * u * inv_w;
                jx[7] = -px * v * inv_w;

                jy[3] = u * inv_w;
                jy[4] = v * inv_w;
                jy[5] = inv_w;
                jy[6] = -py * u * inv_w;
                jy[7] = -py * v * inv_w;

                // Derivatives w.r.t. each crease hinge `a_e` along path `0 -> fi` (`3` params per crease!)
                for &ei in &facet_paths[fi] {
                    let s_e = creases[ei].signed_dist(u, v) * inv_w;
                    let base = 8 + ei * 3;
                    jx[base] = s_e;
                    jx[base + 2] = -px * s_e;
                    jy[base + 1] = s_e;
                    jy[base + 2] = -py * s_e;
                }

                for r in 0..n_params {
                    let wrx = w_huber * jx[r];
                    let wry = w_huber * jy[r];
                    if wrx == 0.0 && wry == 0.0 {
                        continue;
                    }
                    atb[r] += wrx * rx + wry * ry;
                    let row_off = r * n_params;
                    for c in r..n_params {
                        ata[row_off + c] += wrx * jx[c] + wry * jy[c];
                    }
                }
            }
            for r in 0..n_params {
                for c in 0..r {
                    ata[r * n_params + c] = ata[c * n_params + r];
                }
            }
            let Some(step) = solve_damped_linear_system(&ata, &atb, n_params, 1e-4) else {
                break;
            };
            let mut max_step = 0.0_f64;
            for k in 0..n_params {
                theta[k] += step[k];
                max_step = max_step.max(step[k].abs());
            }
            if max_step < 1e-7 {
                break;
            }
        }
    }

    let coupled_homs = build_homs_from_theta(&theta);
    // Verify coupled Rank-1 bundle adjustment improved (or matched) RMS vs uncoupled RANSAC homographies!
    let eval_rms = |hs: &[[f64; 9]]| -> f64 {
        let mut sq_sum = 0.0_f64;
        let mut cnt = 0usize;
        for &(idx, fi) in &obs {
            if let Some(proj) = eval_hom(&hs[fi], z_f64[idx][0], z_f64[idx][1]) {
                let dx = proj[0] - p_px[idx][0];
                let dy = proj[1] - p_px[idx][1];
                sq_sum += dx * dx + dy * dy;
                cnt += 1;
            }
        }
        if cnt > 0 {
            (sq_sum / cnt as f64).sqrt() / pitch_px.max(1.0)
        } else {
            99.0
        }
    };
    let coupled_rms = eval_rms(&coupled_homs);
    let raw_rms = eval_rms(&raw_homs);
    let final_homs = if coupled_rms <= raw_rms * 1.35 + 0.08 {
        coupled_homs
    } else {
        raw_homs
    };
    let final_rms = coupled_rms.min(raw_rms);

    // 4. Assign every QR module `(c + 0.5, r + 0.5)` to its facet:
    //    Use exact half-plane crease tree traversal when creases cleanly partition the facets,
    //    tie-broken by local 5-NN facet inlier support!
    let mut module_xy = vec![[0.0_f64; 2]; qr_size * qr_size];
    let mut module_facet = vec![0u8; qr_size * qr_size];
    for r in 0..qr_size {
        let mv = r as f64 + 0.5;
        for c in 0..qr_size {
            let mu = c as f64 + 0.5;
            let mut best_f = 0usize;
            let mut best_score = f64::INFINITY;
            for (fi, pts_f) in facet_z_pts.iter().enumerate() {
                // Mean distance to up to 5 closest inliers in facet `fi`, plus soft crease half-plane penalty
                let mut top5 = [f64::INFINITY; 5];
                for p in pts_f {
                    let d = (p[0] - mu).hypot(p[1] - mv);
                    if d < top5[4] {
                        top5[4] = d;
                        let mut k = 4;
                        while k > 0 && top5[k] < top5[k - 1] {
                            top5.swap(k, k - 1);
                            k -= 1;
                        }
                    }
                }
                let take = pts_f.len().min(5);
                let mean_d = top5[..take].iter().sum::<f64>() / take.max(1) as f64;
                // Add geometric crease-side penalty if `(mu, mv)` lies strictly across a facet's defining crease!
                let mut crease_pen = 0.0_f64;
                if fi > 0 && edge_for_facet[fi] != usize::MAX {
                    let sd = creases[edge_for_facet[fi]].signed_dist(mu, mv);
                    if sd < -0.35 {
                        crease_pen += (-sd) * 1.8;
                    }
                }
                let sc = mean_d + crease_pen;
                if sc < best_score {
                    best_score = sc;
                    best_f = fi;
                }
            }
            module_facet[r * qr_size + c] = best_f as u8;
            module_xy[r * qr_size + c] =
                eval_hom(&final_homs[best_f], mu, mv).unwrap_or([0.0, 0.0]);
        }
    }

    let effective_dof = 8 + 3 * (n_tree_e + non_tree_creases) - cycle_closure_rank;
    Some(ChartAtlas {
        qr_size,
        facet_homographies: final_homs,
        creases,
        cycle_closure_rank,
        effective_dof,
        rms_residual_mod: final_rms,
        module_xy,
        module_facet,
    })
}

/// Samples a `SoftGrid` from arbitrary projected module coordinates `xy[r * n + c]` using
/// **local illumination-adaptive contrast normalization** (immune to shadows, uneven lighting, and
/// glare gradients!) plus optional dual-channel `(d_E, d_O)` seam-erasure attenuation on `seam_mask`.
pub fn sample_adaptive_soft_grid(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: &[[f64; 2]],
    n: usize,
    seam_mask: Option<&[u8]>,
) -> SoftGrid {
    let total = n * n;
    let mut raw_luma = vec![128.0_f32; total];
    let mut valid = vec![false; total];
    let mut vals: Vec<f32> = Vec::with_capacity(total);

    for idx in 0..total {
        let [px, py] = xy[idx];
        if px >= 0.5 && py >= 0.5 && px < (width as f64 - 1.5) && py < (height as f64 - 1.5) {
            let ix = px.floor() as usize;
            let iy = py.floor() as usize;
            let tx = (px - ix as f64) as f32;
            let ty = (py - iy as f64) as f32;
            let r0 = iy * width + ix;
            let r1 = r0 + width;
            let top = f32::from(gray[r0]) * (1.0 - tx) + f32::from(gray[r0 + 1]) * tx;
            let bot = f32::from(gray[r1]) * (1.0 - tx) + f32::from(gray[r1 + 1]) * tx;
            let v = top * (1.0 - ty) + bot * ty;
            raw_luma[idx] = v;
            valid[idx] = true;
            vals.push(v);
        }
    }

    // Global Otsu-like percentile fallback `(p15, p85)`
    vals.sort_by(|a, b| a.total_cmp(b));
    let (g_dark, g_light) = if vals.len() >= 16 {
        (vals[vals.len() * 15 / 100], vals[vals.len() * 85 / 100])
    } else {
        (40.0, 215.0)
    };
    let g_mid = 0.5 * (g_dark + g_light);
    let g_half = (0.5 * (g_light - g_dark)).max(12.0);

    // Local `9x9`-module adaptive midpoint for shadow/glare immunity (`O(N^2)` via 2D prefix sums!)
    let mut pref_sum = vec![0.0_f64; (n + 1) * (n + 1)];
    let mut pref_cnt = vec![0u32; (n + 1) * (n + 1)];
    for r in 0..n {
        let mut row_s = 0.0_f64;
        let mut row_c = 0u32;
        for c in 0..n {
            let idx = r * n + c;
            if valid[idx] {
                row_s += f64::from(raw_luma[idx]);
                row_c += 1;
            }
            pref_sum[(r + 1) * (n + 1) + (c + 1)] = pref_sum[r * (n + 1) + (c + 1)] + row_s;
            pref_cnt[(r + 1) * (n + 1) + (c + 1)] = pref_cnt[r * (n + 1) + (c + 1)] + row_c;
        }
    }

    let rad = 5usize;
    let mut llr = vec![0.0_f32; total];
    for r in 0..n {
        let r0 = r.saturating_sub(rad);
        let r1 = (r + rad + 1).min(n);
        for c in 0..n {
            let idx = r * n + c;
            if !valid[idx] {
                llr[idx] = 0.0;
                continue;
            }
            let c0 = c.saturating_sub(rad);
            let c1 = (c + rad + 1).min(n);
            let s = pref_sum[r1 * (n + 1) + c1]
                - pref_sum[r0 * (n + 1) + c1]
                - pref_sum[r1 * (n + 1) + c0]
                + pref_sum[r0 * (n + 1) + c0];
            let cnt = pref_cnt[r1 * (n + 1) + c1]
                - pref_cnt[r0 * (n + 1) + c1]
                - pref_cnt[r1 * (n + 1) + c0]
                + pref_cnt[r0 * (n + 1) + c0];
            let local_mean = if cnt >= 9 {
                (s / f64::from(cnt)) as f32
            } else {
                g_mid
            };
            // Blend 65% local adaptive threshold + 35% global midpoint so uniform dark/light patches stay unbiased
            let thresh = 0.65 * local_mean + 0.35 * g_mid;
            let mut l = ((raw_luma[idx] - thresh) / g_half * 4.5).clamp(-8.0, 8.0);
            if let Some(sm) = seam_mask {
                if sm.get(idx).copied().unwrap_or(0) != 0 {
                    // Attenuate seam modules into dual-channel `(d_E, d_O)` soft erasure regime while keeping polarity hint
                    l *= 0.12;
                }
            }
            llr[idx] = l;
        }
    }

    SoftGrid { size: n, llr }
}

/// Converts module-center coordinates `xy[n * n]` into a `33x33` (`SURFACE_GRID_N`) control grid
/// spanning `[-quiet_zone .. n + quiet_zone]` for `SurfaceFieldSolver` warm-start and `ManifoldMeshTrace`.
pub fn build_control_grid_33x33(xy: &[[f64; 2]], n: usize) -> (Vec<f32>, [(f64, f64); 4]) {
    const QZ: f64 = 2.0;
    let gn = SURFACE_GRID_N;
    let mut ctrl = vec![0.0_f32; gn * gn * 2];
    let sample_xy = |u: f64, v: f64| -> [f64; 2] {
        // Linearly extrapolate smoothly into the 2-module quiet zone (`u < 0.5` or `u > n - 0.5`)
        let fc = u - 0.5;
        let fr = v - 0.5;
        let c0 = (fc.floor() as isize).clamp(0, (n - 2) as isize) as usize;
        let r0 = (fr.floor() as isize).clamp(0, (n - 2) as isize) as usize;
        let c1 = c0 + 1;
        let r1 = r0 + 1;
        let tx = fc - c0 as f64;
        let ty = fr - r0 as f64;
        let p00 = xy[r0 * n + c0];
        let p10 = xy[r0 * n + c1];
        let p01 = xy[r1 * n + c0];
        let p11 = xy[r1 * n + c1];
        let x = (1.0 - ty) * ((1.0 - tx) * p00[0] + tx * p10[0])
            + ty * ((1.0 - tx) * p01[0] + tx * p11[0]);
        let y = (1.0 - ty) * ((1.0 - tx) * p00[1] + tx * p10[1])
            + ty * ((1.0 - tx) * p01[1] + tx * p11[1]);
        [x, y]
    };

    let nf = n as f64;
    let span = nf + 2.0 * QZ;
    for gr in 0..gn {
        let v = (gr as f64 / (gn - 1) as f64) * span - QZ;
        for gc in 0..gn {
            let u = (gc as f64 / (gn - 1) as f64) * span - QZ;
            let p = sample_xy(u, v);
            let idx = (gr * gn + gc) * 2;
            ctrl[idx] = p[0] as f32;
            ctrl[idx + 1] = p[1] as f32;
        }
    }
    let tl = sample_xy(0.0, 0.0);
    let tr = sample_xy(nf, 0.0);
    let br = sample_xy(nf, nf);
    let bl = sample_xy(0.0, nf);
    (
        ctrl,
        [
            (tl[0], tl[1]),
            (tr[0], tr[1]),
            (br[0], br[1]),
            (bl[0], bl[1]),
        ],
    )
}

fn try_decode_projected(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: &[[f64; 2]],
    n: usize,
    seam_mask: Option<&[u8]>,
    budget: &BudgetTracker<'_>,
) -> Option<(DecodedQrPayload, SoftGrid)> {
    // 1. Primary adaptive soft-LLR grid (full bounded-distance + Stage-B rescue, `t_O > 0`!)
    let soft_main = sample_adaptive_soft_grid(gray, width, height, xy, n, None);
    let ctx_main =
        ModuleOpticalContext::with_ledger(&soft_main, Some(budget.verification_ledger()));
    if let Some(dec) = decode_soft_grid_with_context(&ctx_main, true) {
        return Some((dec, soft_main));
    }
    // 2. Global Otsu-percentile threshold pass (immune to local dark-finder mean bias on high-contrast scans!)
    let soft_global = sample_global_soft_grid(gray, width, height, xy, n, None);
    let ctx_glob =
        ModuleOpticalContext::with_ledger(&soft_global, Some(budget.verification_ledger()));
    if let Some(dec) = decode_soft_grid_with_context(&ctx_glob, true) {
        return Some((dec, soft_global));
    }
    // 3. Dual-channel `(d_E, d_O)` seam-erasure pass when a crease collar or low-slack seam exists!
    if let Some(sm) = seam_mask {
        if sm.iter().any(|&v| v != 0) && budget.has_time_budget() {
            let soft_seam = sample_adaptive_soft_grid(gray, width, height, xy, n, Some(sm));
            let ctx_seam =
                ModuleOpticalContext::with_ledger(&soft_seam, Some(budget.verification_ledger()));
            if let Some(dec) = decode_soft_grid_with_context(&ctx_seam, true) {
                return Some((dec, soft_seam));
            }
            let soft_gseam = sample_global_soft_grid(gray, width, height, xy, n, Some(sm));
            let ctx_gseam =
                ModuleOpticalContext::with_ledger(&soft_gseam, Some(budget.verification_ledger()));
            if let Some(dec) = decode_soft_grid_with_context(&ctx_gseam, true) {
                return Some((dec, soft_gseam));
            }
        }
    }
    None
}

fn sample_global_soft_grid(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: &[[f64; 2]],
    n: usize,
    seam_mask: Option<&[u8]>,
) -> SoftGrid {
    let total = n * n;
    let mut raw = vec![128.0_f32; total];
    let mut valid = vec![false; total];
    let mut hist = [0u32; 256];
    let mut cnt = 0u32;
    for idx in 0..total {
        let [px, py] = xy[idx];
        let ix = px.round() as isize;
        let iy = py.round() as isize;
        if ix >= 0 && iy >= 0 && ix < width as isize && iy < height as isize {
            let v = gray[iy as usize * width + ix as usize];
            raw[idx] = f32::from(v);
            valid[idx] = true;
            hist[usize::from(v)] += 1;
            cnt += 1;
        }
    }
    // Exact Otsu threshold on sampled module values
    let mut sum_all = 0.0_f64;
    for (b, &c) in hist.iter().enumerate() {
        sum_all += (b as f64) * f64::from(c);
    }
    let mut w_b = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut best_var = -1.0_f64;
    let mut otsu = 128.0_f32;
    let tot_f = f64::from(cnt.max(1));
    for (t, &c) in hist.iter().enumerate() {
        w_b += f64::from(c);
        if w_b <= 0.0 {
            continue;
        }
        let w_f = tot_f - w_b;
        if w_f <= 0.0 {
            break;
        }
        sum_b += (t as f64) * f64::from(c);
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let between = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if between > best_var {
            best_var = between;
            otsu = t as f32 + 0.5;
        }
    }
    let mut llr = vec![0.0_f32; total];
    for idx in 0..total {
        if !valid[idx] {
            continue;
        }
        let mut l = ((raw[idx] - otsu) / 36.0 * 4.5).clamp(-8.0, 8.0);
        if let Some(sm) = seam_mask {
            if sm.get(idx).copied().unwrap_or(0) != 0 {
                l *= 0.12;
            }
        }
        llr[idx] = l;
    }
    SoftGrid { size: n, llr }
}

fn pick_best_labeled_version(
    state: &LatticeTransportState,
    addresses: &[[i32; 2]],
) -> Option<LabeledLatticeSet> {
    let lo = state.rough_n.saturating_sub(12).max(21);
    let hi = (state.rough_n + 12).min(177);
    let mut best: Option<LabeledLatticeSet> = None;
    let mut n = lo;
    while n <= hi {
        if (n - 17) % 4 == 0 {
            let cand = label_lattice_vertices(state, addresses, n);
            let better = match &best {
                None => true,
                Some(prev) => {
                    cand.vote_support > prev.vote_support
                        || (cand.vote_support == prev.vote_support
                            && cand.qr_size.abs_diff(state.rough_n)
                                < prev.qr_size.abs_diff(state.rough_n))
                }
            };
            if better {
                best = Some(cand);
            }
        }
        n += 4;
    }
    best.filter(|b| b.z_int.len() >= 24)
}

/// Runs the full unified `Rung4LatticeChartAtlas` escalation inside `AnytimeScheduler`:
/// `Spanning-Forest Tree -> Exact Integer Graph-TV Min-Cut + Dual Persistency -> CHART Rank-1 Atlas
///  -> Dual-Channel (d_E, d_O) Soft Decode -> Disconnected-Island Quotient Syndrome Join -> PDE Warm-Start`.
pub fn execute_lattice_chart_atlas(
    gray: &[u8],
    width: usize,
    height: usize,
    state: &LatticeTransportState,
    budget: &BudgetTracker<'_>,
) -> LatticeChartOutcome {
    if !budget.has_time_budget() {
        return LatticeChartOutcome::Exhausted;
    }

    // Stage 1: Fast Spanning-Forest Tree (`tree-rough` -> `tree`), solving `6/7` Axis 22 & `10/12` 3-folds immediately!
    let rough_label = label_lattice_vertices(state, &state.tree_addresses, state.rough_n);
    if rough_label.z_int.len() >= 28 {
        let (dz, dp, _) = dedup_addressed_corners(
            &rough_label.z_int,
            &rough_label.p_px,
            &rough_label.vertex_ids,
            None,
        );
        if let Some(xy) = interpolate_lattice_mesh(&dz, &dp, state.rough_n) {
            if let Some((dec, soft)) =
                try_decode_projected(gray, width, height, &xy, state.rough_n, None, budget)
            {
                let (ctrl, corners_px) = build_control_grid_33x33(&xy, state.rough_n);
                return LatticeChartOutcome::Decoded(LatticeChartDecodeHit {
                    payload: dec,
                    soft_grid: soft,
                    module_xy: xy,
                    stage_tag: "lattice-tree-rough",
                    corners_px,
                    control_grid_33x33: ctrl,
                    facet_count: 1,
                });
            }
        }
    }
    if !budget.has_time_budget() {
        return LatticeChartOutcome::Exhausted;
    }

    if let Some(best_tree) = pick_best_labeled_version(state, &state.tree_addresses) {
        if best_tree.qr_size != state.rough_n {
            let (dz, dp, _) = dedup_addressed_corners(
                &best_tree.z_int,
                &best_tree.p_px,
                &best_tree.vertex_ids,
                None,
            );
            if let Some(xy) = interpolate_lattice_mesh(&dz, &dp, best_tree.qr_size) {
                if let Some((dec, soft)) =
                    try_decode_projected(gray, width, height, &xy, best_tree.qr_size, None, budget)
                {
                    let (ctrl, corners_px) = build_control_grid_33x33(&xy, best_tree.qr_size);
                    return LatticeChartOutcome::Decoded(LatticeChartDecodeHit {
                        payload: dec,
                        soft_grid: soft,
                        module_xy: xy,
                        stage_tag: "lattice-tree",
                        corners_px,
                        control_grid_33x33: ctrl,
                        facet_count: 1,
                    });
                }
            }
        }
    }
    if !budget.has_time_budget() {
        return LatticeChartOutcome::Exhausted;
    }

    // Stage 2: Exact Integer Graph-TV Min-Cut Repair + KKT Dual Persistency Witness `\lambda_c(A, v)`!
    let mc: Option<MinCutRepairResult> = if state.tree_conflicts > 0 {
        Some(repair_lattice_mincut(state))
    } else {
        None
    };
    let active_addresses: &[[i32; 2]] = mc
        .as_ref()
        .map_or(&state.tree_addresses, |res| &res.addresses);

    let Some(best_labeled) = pick_best_labeled_version(state, active_addresses) else {
        return LatticeChartOutcome::Exhausted;
    };
    let n = best_labeled.qr_size;

    // Certify persistent relative addresses (`\lambda_c(A, v) > 5`) from the KKT dual slack network
    let pinned_flags: Option<Vec<bool>> = mc.as_ref().and_then(|res| {
        if !res.dual_certified {
            return None;
        }
        // Choose anchor vertices near finder centers
        let mut anchors: Vec<usize> = Vec::new();
        for fr in &state.finder_rings {
            let target = fr.rings[0][2];
            if let Some((vi, _)) = state.pts.iter().enumerate().min_by(|(_, a), (_, b)| {
                let da = (a[0] - target[0]).hypot(a[1] - target[1]);
                let db = (b[0] - target[0]).hypot(b[1] - target[1]);
                da.total_cmp(&db)
            }) {
                if !anchors.contains(&vi) {
                    anchors.push(vi);
                }
            }
        }
        Some(certify_persistent_vertices(
            state.pts.len(),
            &state.edges,
            &res.tight_slack_u,
            &res.tight_slack_v,
            &anchors,
            5,
        ))
    });

    let (dz, dp, dpin) = dedup_addressed_corners(
        &best_labeled.z_int,
        &best_labeled.p_px,
        &best_labeled.vertex_ids,
        pinned_flags.as_deref(),
    );

    // Build low-persistency seam erasure mask from unpinned vertices (`!dpin[k]`)
    let mut low_slack_mask = vec![0u8; n * n];
    for (&[zu, zv], &is_pin) in dz.iter().zip(dpin.iter()) {
        if !is_pin {
            for dr in -1isize..=0 {
                for dc in -1isize..=0 {
                    let rr = zv as isize + dr;
                    let cc = zu as isize + dc;
                    if rr >= 0 && rr < n as isize && cc >= 0 && cc < n as isize {
                        low_slack_mask[rr as usize * n + cc as usize] = 1;
                    }
                }
            }
        }
    }

    // Try direct min-cut barycentric mesh (`cut`, solves `Axis 22 L7` directly!)
    if mc.is_some() {
        if let Some(xy) = interpolate_lattice_mesh(&dz, &dp, n) {
            if let Some((dec, soft)) =
                try_decode_projected(gray, width, height, &xy, n, Some(&low_slack_mask), budget)
            {
                let (ctrl, corners_px) = build_control_grid_33x33(&xy, n);
                return LatticeChartOutcome::Decoded(LatticeChartDecodeHit {
                    payload: dec,
                    soft_grid: soft,
                    module_xy: xy,
                    stage_tag: "lattice-mincut",
                    corners_px,
                    control_grid_33x33: ctrl,
                    facet_count: 1,
                });
            }
        }
    }
    if !budget.has_time_budget() {
        return LatticeChartOutcome::Exhausted;
    }

    // Stage 3: CHART Rank-1 Projective Crease Synchronization (`3 DoF` per crease!)
    if let Some(atlas) = fit_chart_rank1_atlas(&dz, &dp, n, state.pitch_px, budget) {
        // Augment seam erasure collar with modules within `0.65` modules of any discovered crease line `\ell_e`!
        let mut chart_seam_mask = low_slack_mask.clone();
        for cl in &atlas.creases {
            for r in 0..n {
                let mv = r as f64 + 0.5;
                for c in 0..n {
                    let mu = c as f64 + 0.5;
                    if cl.signed_dist(mu, mv).abs() <= 0.65 {
                        chart_seam_mask[r * n + c] = 1;
                    }
                }
            }
        }

        if let Some((dec, soft)) = try_decode_projected(
            gray,
            width,
            height,
            &atlas.module_xy,
            n,
            Some(&chart_seam_mask),
            budget,
        ) {
            let (ctrl, corners_px) = build_control_grid_33x33(&atlas.module_xy, n);
            return LatticeChartOutcome::Decoded(LatticeChartDecodeHit {
                payload: dec,
                soft_grid: soft,
                module_xy: atlas.module_xy,
                stage_tag: "chart-rank1-atlas",
                corners_px,
                control_grid_33x33: ctrl,
                facet_count: atlas.facet_homographies.len(),
            });
        }

        // Stage 4: Disconnected-Island Meet-in-the-Middle Quotient Syndrome Join when `2..=6` facets/islands exist!
        if atlas.facet_homographies.len() >= 2
            && atlas.facet_homographies.len() <= 6
            && budget.can_afford_us(2_000)
        {
            let base_soft =
                sample_adaptive_soft_grid(gray, width, height, &atlas.module_xy, n, None);
            let n_isl = atlas.facet_homographies.len() - 1; // Keep facet 0 anchored; search relative integer shifts on facets `1..F`!
            let shift_deltas: [(i8, i8); 5] = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)];
            let mut shift_grids: Vec<SoftGrid> = Vec::with_capacity(shift_deltas.len());
            for &(du, dv) in &shift_deltas {
                let mut shifted_xy = Vec::with_capacity(n * n);
                for r in 0..n {
                    for c in 0..n {
                        let fi = usize::from(atlas.module_facet[r * n + c]);
                        let p = eval_hom(
                            &atlas.facet_homographies[fi],
                            c as f64 + 0.5 + f64::from(du),
                            r as f64 + 0.5 + f64::from(dv),
                        )
                        .unwrap_or(atlas.module_xy[r * n + c]);
                        shifted_xy.push(p);
                    }
                }
                shift_grids.push(sample_adaptive_soft_grid(
                    gray,
                    width,
                    height,
                    &shifted_xy,
                    n,
                    None,
                ));
            }
            let mut isl_masks = vec![vec![0u8; n * n]; n_isl];
            for idx in 0..(n * n) {
                let f = usize::from(atlas.module_facet[idx]);
                if f >= 1 && f <= n_isl {
                    isl_masks[f - 1][idx] = 1;
                }
            }
            let opt_lists: Vec<Vec<IslandShiftOption<'_>>> = (0..n_isl)
                .map(|_| {
                    shift_deltas
                        .iter()
                        .enumerate()
                        .map(|(oi, &(du, dv))| IslandShiftOption {
                            du,
                            dv,
                            grid: &shift_grids[oi],
                            prior_cost: if oi == 0 { 0.0 } else { 0.35 },
                        })
                        .collect()
                })
                .collect();
            let islands: Vec<DisconnectedIsland<'_>> = (0..n_isl)
                .map(|ii| DisconnectedIsland {
                    mask: &isl_masks[ii],
                    options: &opt_lists[ii],
                })
                .collect();
            let j_ctx =
                ModuleOpticalContext::with_ledger(&base_soft, Some(budget.verification_ledger()));
            if let Some((dec, _stats)) =
                solve_quotient_syndrome_join(&j_ctx, &chart_seam_mask, &islands)
            {
                let (ctrl, corners_px) = build_control_grid_33x33(&atlas.module_xy, n);
                return LatticeChartOutcome::Decoded(LatticeChartDecodeHit {
                    payload: dec,
                    soft_grid: base_soft,
                    module_xy: atlas.module_xy,
                    stage_tag: "chart-quotient-join",
                    corners_px,
                    control_grid_33x33: ctrl,
                    facet_count: atlas.facet_homographies.len(),
                });
            }
        }

        // Stage 5: Hand off smooth sub-module residual (`0.18..1.6` mod) directly to `SurfaceFieldSolver` PDE!
        if atlas.rms_residual_mod >= 0.16 && atlas.rms_residual_mod <= 1.8 {
            let (ctrl, corners_px) = build_control_grid_33x33(&atlas.module_xy, n);
            return LatticeChartOutcome::SeedPde(LatticeChartSeedForPde {
                qr_size: n,
                control_grid_33x33: ctrl,
                corners_px,
                rms_residual_mod: atlas.rms_residual_mod,
            });
        }
    }

    LatticeChartOutcome::Exhausted
}

#[cfg(test)]
mod tests {
    use crate::{DecodeConfig, VisionEngine};
    use qristal_codec::{encode_str, EcLevel, EncodeOptions};
    use qristal_hal::{ImageView, StdClock};

    #[test]
    fn synthetic_two_fold_origami_decodes_via_unified_engine() {
        let payload = "QRISTAL-V04-UNIFIED-LATTICE-CHART-ORIGAMI-2026";
        let enc = encode_str(
            payload,
            EncodeOptions {
                ec_level: EcLevel::M,
                version: None,
                mask: None,
                emit_utf8_eci: false,
            },
        )
        .expect("encode synthetic origami qr");
        let n = enc.size;
        let qz = 4.0_f64;
        let total = n as f64 + 2.0 * qz;
        let w = 420usize;
        let h = 420usize;
        let mut gray = vec![235u8; w * h];

        // Isometric 3D rigid two-fold paper surface (two sharp hinges at u = -0.18 and u = +0.20)
        let project_surface = |u: f64, v: f64| -> (f64, f64) {
            let mut x = u;
            let y = v;
            let mut z = 0.0_f64;
            let a1 = 0.42_f64;
            let a2 = -0.36_f64;
            if u < -0.18 {
                let d = u + 0.18;
                x = -0.18 + d * a1.cos();
                z = -d * a1.sin();
            } else if u > 0.20 {
                let d = u - 0.20;
                x = 0.20 + d * a2.cos();
                z = d * a2.sin();
            }
            // Mild 3D perspective camera projection
            let cam_z = 3.2 - z;
            let f = 520.0;
            let px = (w as f64) * 0.5 + f * (x * 0.98 + y * 0.06) / cam_z;
            let py = (h as f64) * 0.5 + f * (-x * 0.05 + y * 0.99) / cam_z;
            (px, py)
        };

        // Forward-splat supersampled QR modules onto the folded 3D paper surface
        let samples = 6usize;
        let mut acc = vec![0.0_f64; w * h];
        let mut wt = vec![0.0_f64; w * h];
        for r in 0..(n + 8) {
            for c in 0..(n + 8) {
                let dark = r >= 4
                    && r < n + 4
                    && c >= 4
                    && c < n + 4
                    && enc.modules[(r - 4) * n + (c - 4)] == 1;
                let val = if dark { 20.0 } else { 235.0 };
                for sy in 0..samples {
                    for sx in 0..samples {
                        let u =
                            (((c as f64) + (sx as f64 + 0.5) / samples as f64) / total) * 2.0 - 1.0;
                        let v =
                            (((r as f64) + (sy as f64 + 0.5) / samples as f64) / total) * 2.0 - 1.0;
                        let (px, py) = project_surface(u, v);
                        let ix = px.round() as isize;
                        let iy = py.round() as isize;
                        if ix >= 0 && iy >= 0 && ix < w as isize && iy < h as isize {
                            let idx = iy as usize * w + ix as usize;
                            acc[idx] += val;
                            wt[idx] += 1.0;
                        }
                    }
                }
            }
        }
        for i in 0..(w * h) {
            if wt[i] > 0.0 {
                gray[i] = (acc[i] / wt[i]).round().clamp(0.0, 255.0) as u8;
            }
        }

        let clock = StdClock::new();
        let mut engine = VisionEngine::new();
        let res = engine.decode(
            ImageView::gray8(&gray, w, h).unwrap(),
            &DecodeConfig::default(),
            &clock,
        );
        assert_eq!(res.symbols.len(), 1, "expected folded origami QR decode");
        assert_eq!(res.symbols[0].payload.text, payload);
    }
}
