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
    decode_soft_grid_with_budget, search_quotient_join, DecodedQrPayload, DisconnectedIsland,
    IslandShiftOption, JoinLimits, JoinReport, ModuleOpticalContext, SoftGrid,
};
use qristal_hal::linalg::householder_qr_rank_and_solve;
use qristal_hal::BudgetTracker;

use crate::lattice_transport::{
    label_lattice_vertices, label_nearby_sizes, observation::View, optimal_face::CutSolution,
    AddressField, GraphTvProgress, LabeledLatticeSet, LatticeTransportState,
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
    fn outside_penalty(&self, fi: usize, u: f64, v: f64) -> f64 {
        let signed = self.signed_dist(u, v);
        let inside = if fi == self.child_facet {
            signed
        } else if fi == self.parent_facet {
            -signed
        } else {
            return 0.0;
        };
        if inside < -0.35 {
            -inside * 1.8
        } else {
            0.0
        }
    }

    #[inline]
    pub fn signed_dist(&self, u: f64, v: f64) -> f64 {
        self.nu * u + self.nv * v + self.c
    }
}

/// Each scalar jump weight multiplies a three-component crease covector. Each
/// non-tree edge closes the path root -> parent -> child -> root.
fn hinge_modes(tree: &[CreaseLine], extra: &[CreaseLine], paths: &[Vec<usize>]) -> Vec<Vec<f64>> {
    let edges: Vec<_> = tree.iter().chain(extra).collect();
    let n = edges.len();
    let mut rows = Vec::with_capacity(3 * extra.len());
    for (k, edge) in extra.iter().enumerate() {
        let mut signs = vec![0.0; n];
        for &e in &paths[edge.parent_facet] {
            signs[e] += 1.0;
        }
        signs[tree.len() + k] = 1.0;
        for &e in &paths[edge.child_facet] {
            signs[e] -= 1.0;
        }
        // Center the homogeneous row in EACH cycle. Subtracting a
        // linear combination of the two normal rows preserves its kernel.
        // This makes the numerical test insensitive to the QR's coordinate
        // origin. In particular a 1e-6 offset at u=10 must not be silently
        // accepted just because the constant entries dominate the pivot.
        let row = |k: usize| {
            edges
                .iter()
                .zip(&signs)
                .map(|(l, s)| s * [l.nu, l.nv, l.c][k])
                .collect::<Vec<f64>>()
        };
        let mut span: Vec<Vec<f64>> = Vec::new();
        for k in 0..3 {
            let mut r = row(k);
            for v in &span {
                let a = r.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
                for (x, y) in r.iter_mut().zip(v) {
                    *x -= a * y;
                }
            }
            let norm = r.iter().map(|x| x * x).sum::<f64>().sqrt();
            if k < 2 && norm > 1e-8 {
                span.push(r.iter().map(|x| x / norm).collect());
            }
            // Do not normalize roundoff or unobservably small offsets
            // to unit length. Only bound the large row scales.
            for x in &mut r {
                *x /= norm.max(1.);
            }
            rows.push(r);
        }
    }
    // Complete-pivot elimination. The free columns parameterize ker(L) for one output coordinate.
    let mut order: Vec<_> = (0..n).collect();
    let tol = 1e-8 * rows.iter().flatten().map(|x| x.abs()).fold(1.0, f64::max);
    let mut rank = 0;
    while rank < n && rank < rows.len() {
        let mut best = (rank, rank, 0.0);
        for (i, row) in rows.iter().enumerate().skip(rank) {
            for (j, x) in row.iter().enumerate().skip(rank) {
                if x.abs() > best.2 {
                    best = (i, j, x.abs());
                }
            }
        }
        if best.2 <= tol {
            break;
        }
        rows.swap(best.0, rank);
        order.swap(best.1, rank);
        for row in &mut rows {
            row.swap(best.1, rank);
        }
        let scale = rows[rank][rank];
        for v in &mut rows[rank][rank..] {
            *v /= scale;
        }
        let pivot = rows[rank].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i == rank {
                continue;
            }
            let factor = row[rank];
            for j in rank..n {
                row[j] -= factor * pivot[j];
            }
        }
        rank += 1;
    }
    (rank..n)
        .map(|free| {
            let mut mode = vec![0.0; n];
            mode[order[free]] = 1.0;
            for i in 0..rank {
                mode[order[i]] = -rows[i][free];
            }
            mode
        })
        .collect()
}

/// Two cross-product equations per measured correspondence, with H0[8] fixed at one.
fn fit_observed_hinges(
    modes: &[Vec<f64>],
    tree: &[CreaseLine],
    paths: &[Vec<usize>],
    obs: &[(usize, usize)],
    sites: &[[f64; 2]],
    image: &[[f64; 2]],
) -> (usize, Vec<f64>) {
    let d = 8 + 3 * modes.len();
    let mut design = vec![0.0; 2 * obs.len() * d];
    let mut rhs = Vec::with_capacity(2 * obs.len());
    for (pair, &(i, facet)) in design.chunks_exact_mut(2 * d).zip(obs) {
        let [u, v] = sites[i];
        let [x, y] = image[i];
        let (rx, ry) = pair.split_at_mut(d);
        rx[..8].copy_from_slice(&[u, v, 1., 0., 0., 0., -x * u, -x * v]);
        ry[..8].copy_from_slice(&[0., 0., 0., u, v, 1., -y * u, -y * v]);
        for (k, mode) in modes.iter().enumerate() {
            let jump: f64 = paths[facet]
                .iter()
                .map(|&e| mode[e] * tree[e].signed_dist(u, v))
                .sum();
            let b = 8 + 3 * k;
            rx[b] = jump;
            rx[b + 2] = -x * jump;
            ry[b + 1] = jump;
            ry[b + 2] = -y * jump;
        }
        rhs.extend([x, y]);
    }
    let mut scales = vec![0.0_f64; d];
    for row in design.chunks_exact(d) {
        for (s, v) in scales.iter_mut().zip(row) {
            *s += v * v;
        }
    }
    for s in &mut scales {
        *s = s.sqrt().max(1.0);
    }
    for row in design.chunks_exact_mut(d) {
        for (v, s) in row.iter_mut().zip(&scales) {
            *v /= s;
        }
    }
    let (rank, mut solution) = householder_qr_rank_and_solve(&design, rhs.len(), d, &rhs, 1e-8);
    for (v, s) in solution.iter_mut().zip(scales) {
        *v /= s;
    }
    (rank, solution)
}

/// Unified piecewise-projective CHART atlas over `F >= 1` facets glued by Rank-1 hinges.
#[derive(Clone, Debug)]
pub struct ChartAtlas {
    pub surface: qristal_trace::SurfaceFitEvidence,
    /// Nonlocal preimage found without a depth ordering.
    pub occluded: Vec<u8>,
    residual: joint::Residual,
    tangent: Option<joint::Tangent>,
    pub qr_size: usize,
    /// Per-facet `3x3` homographies `[h0..h8]` mapping module `(u, v, 1)` -> homogeneous image `(X, Y, W)`.
    pub facet_homographies: Vec<[f64; 9]>,
    /// Discovered separating crease lines `\ell_e` with parent -> child facet orientation.
    pub creases: Vec<CreaseLine>,
    /// Cohomological cycle-closure rank `rank(L_\Gamma)` (`0` for tree-structured folds).
    pub cycle_closure_rank: usize,
    /// For independent fits, 8 per facet. For coupled fits, geometric degrees of freedom `d_\Gamma = 8 + 3|E_\Gamma| - rank(L_\Gamma)`.
    pub effective_dof: usize,
    /// Numerical rank of the selected model on fitted correspondences.
    pub observation_rank: usize,
    /// True when the selected maps use the coupled hinge model.
    pub coupled_fit: bool,
    /// RMS pixel reprojection error over inlier addressed corners (in modules).
    pub rms_residual_mod: f64,
    /// Projected image coordinates `[x, y]` for all `qr_size * qr_size` module centers `(c + 0.5, r + 0.5)`.
    pub module_xy: Vec<[f64; 2]>,
    /// Per-module facet index `0..facet_homographies.len()`.
    pub module_facet: Vec<u8>,
}

impl ChartAtlas {
    pub(crate) fn contact_branch(
        &self,
        budget: &BudgetTracker<'_>,
    ) -> Option<(Vec<[f64; 2]>, Vec<[i32; 2]>)> {
        if self.coupled_fit {
            return None;
        }
        let shifts = jump::estimates(
            &self.facet_homographies,
            &self.module_facet,
            self.qr_size,
            budget,
        )?;
        let xy = jump::transport(self, &shifts, budget)?;
        Some((xy, shifts))
    }
}

/// Complete outcome of running `Rung4LatticeChartAtlas` on a candidate QR pose.
#[derive(Clone, Debug)]
pub struct LatticeChartDecodeHit {
    pub addresses: Option<alloc::boxed::Box<qristal_trace::AddressEvidence>>,
    pub sampling: qristal_trace::SamplingSource,
    pub payload: DecodedQrPayload,
    pub soft_grid: SoftGrid,
    pub module_xy: Vec<[f64; 2]>,
    pub stage_tag: &'static str,
    pub corners_px: [(f64, f64); 4],
    pub control_grid_33x33: Vec<f32>,
    pub facet_count: usize,
    pub chart: Option<qristal_trace::ChartEvidence>,
}

/// Result when CHART atlas succeeds geometrically with moderate intra-facet curvature (`> 0.22` mod)
/// so `engine.rs` can seed `SurfaceFieldSolver` directly from `control_grid_33x33`!
#[derive(Clone, Debug)]
pub struct LatticeChartSeedForPde {
    pub chart: qristal_trace::ChartEvidence,
    pub(crate) coupling: Option<joint::Coupling>,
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
    interpolate_lattice_mesh_with_budget(z_int, p_px, n, None)
}

fn interpolate_lattice_mesh_with_budget(
    z_int: &[[i32; 2]],
    p_px: &[[f64; 2]],
    n: usize,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<Vec<[f64; 2]>> {
    interpolate_with_dependencies(z_int, p_px, n, budget, None)
}

mod neighbors;

fn interpolate_with_dependencies(
    z_int: &[[i32; 2]],
    p_px: &[[f64; 2]],
    n: usize,
    budget: Option<&BudgetTracker<'_>>,
    mut dependencies: Option<&mut Vec<qristal_trace::InterpolationStencil>>,
) -> Option<Vec<[f64; 2]>> {
    if z_int.len() != p_px.len() || z_int.len() < 24 || !(21..=177).contains(&n) {
        return None;
    }
    let stride = n + 1;
    let mut grid_slot = vec![u32::MAX; stride * stride];
    for (idx, &[u, v]) in z_int.iter().enumerate() {
        if u >= 0 && u <= n as i32 && v >= 0 && v <= n as i32 {
            grid_slot[v as usize * stride + u as usize] = idx as u32;
        }
    }

    if let Some(stencils) = dependencies.as_deref_mut() {
        stencils.clear();
        stencils.reserve(n * n);
    }
    let mut record = |indices: &[usize]| {
        if let Some(stencils) = dependencies.as_deref_mut() {
            let mut stencil = qristal_trace::InterpolationStencil {
                count: indices.len() as u8,
                ..Default::default()
            };
            for (slot, &idx) in stencil.vertices.iter_mut().zip(indices) {
                let [u, v] = z_int[idx];
                *slot = (v as usize * stride + u as usize) as u16;
            }
            stencils.push(stencil);
        }
    };
    let mut out = vec![[0.0_f64; 2]; n * n];
    let taps = neighbors::Windows::new(&grid_slot, n);
    let mut near_buf: Vec<(f64, usize)> = Vec::with_capacity(32);

    for r in 0..n {
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }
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
                record(&[i00 as usize, i10 as usize, i11 as usize, i01 as usize]);
                out[r * n + c] = [
                    0.25 * (a[0] + b[0] + d[0] + e[0]),
                    0.25 * (a[1] + b[1] + d[1] + e[1]),
                ];
                continue;
            }
            if i00 != u32::MAX && i11 != u32::MAX {
                let a = p_px[i00 as usize];
                let d = p_px[i11 as usize];
                record(&[i00 as usize, i11 as usize]);
                out[r * n + c] = [0.5 * (a[0] + d[0]), 0.5 * (a[1] + d[1])];
                continue;
            }
            if i10 != u32::MAX && i01 != u32::MAX {
                let b = p_px[i10 as usize];
                let e = p_px[i01 as usize];
                record(&[i10 as usize, i01 as usize]);
                out[r * n + c] = [0.5 * (b[0] + e[0]), 0.5 * (b[1] + e[1])];
                continue;
            }

            taps.nearest(&grid_slot, z_int, c, r, &mut near_buf);
            if near_buf.len() < 3 {
                return None;
            }
            // First enclosing triangle in the stable distance order.
            // This is neither a minimum-area nor a Delaunay triangulation.
            let k_tri = if neighbors::separated(z_int, &near_buf, c, r) {
                0
            } else {
                near_buf.len()
            };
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
                            record(&[ia, ib, id]);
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
            let mut ids = [0; 8];
            for (slot, entry) in ids.iter_mut().zip(&near_buf) {
                *slot = entry.1;
            }
            record(&ids[..k_fit]);
            out[r * n + c] = neighbors::extrapolate(z_int, p_px, &near_buf[..k_fit], [mu, mv]);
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
    if k_pts < 24
        || p_px.len() != k_pts
        || !(21..=177).contains(&qr_size)
        || !pitch_px.is_finite()
        || pitch_px <= 0.
        || p_px.iter().flatten().any(|v| !v.is_finite())
        || !budget.has_time_budget()
    {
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
        let mut inl = Vec::with_capacity(r_len);
        let mut local_pool: Vec<(f64, usize)> = Vec::with_capacity(r_len);

        for iter_i in 0..iters {
            if iter_i % 8 == 0 && !budget.has_time_budget() {
                return None;
            }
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
            let Some(h) = incidence::four(&corrs).or_else(|| compute_dlt_homography(&corrs)) else {
                continue;
            };
            // The inlier inequality can be evaluated in homogeneous
            // coordinates without two divisions and without allocating a
            // new list at each sample. Keep the same random proposals.
            inl.clear();
            for (pos, &idx) in remain.iter().enumerate() {
                if pos % 32 == 0 && inl.len() + r_len - pos <= best_inliers.len() {
                    break;
                }
                let [u, v] = z_f64[idx];
                let [px, py] = p_px[idx];
                let w = h[6] * u + h[7] * v + h[8];
                let dx = h[0] * u + h[1] * v + h[2] - px * w;
                let dy = h[3] * u + h[4] * v + h[5] - py * w;
                if w.abs() >= 1e-9 && dx * dx + dy * dy <= inlier_thresh_sq * w * w {
                    inl.push(idx);
                }
            }
            if inl.len() > best_inliers.len() {
                core::mem::swap(&mut inl, &mut best_inliers);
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
        if !budget.has_time_budget() {
            return None;
        }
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
            return None;
        }
        in_tree[c_f] = true;
        parent[c_f] = p_f;
        let cl = fit_separating_crease_line(&facet_z_pts[p_f], &facet_z_pts[c_f], p_f, c_f)?;
        edge_for_facet[c_f] = creases.len();
        creases.push(cl);
    }
    let n_tree_e = creases.len();
    let mut extra = Vec::new();
    let mut unsupported = 0;
    for a in 0..n_facets {
        for b in a + 1..n_facets {
            if parent[a] == b || parent[b] == a || adj_dist[a][b] > 3.5 {
                continue;
            }
            if let Some(edge) = fit_separating_crease_line(&facet_z_pts[a], &facet_z_pts[b], a, b) {
                if incidence::supported(&edge, &facet_z_pts, &raw_homs, pitch_px) {
                    extra.push(edge);
                } else {
                    unsupported += 1;
                }
            }
        }
    }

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

    let stars = incidence::synchronize(
        &mut creases,
        &mut extra,
        &facet_paths,
        &facet_z_pts,
        qr_size,
    );
    let lines = creases.iter().chain(&extra).copied().collect::<Vec<_>>();
    let mut info = qristal_trace::SurfaceFitEvidence::default();
    let mut obs = Vec::with_capacity(k_pts);
    for (f, indices) in raw_inliers.iter().enumerate() {
        obs.extend(indices.iter().map(|&i| (i, f)));
    }
    let modes = hinge_modes(&creases, &extra, &facet_paths);
    let cycle_closure_rank = 3 * (lines.len() - modes.len());
    let effective_dof = 8 + 3 * modes.len();
    let (observation_rank, fit) =
        fit_observed_hinges(&modes, &creases, &facet_paths, &obs, &z_f64, p_px);
    if !budget.has_time_budget() {
        return None;
    }
    let system = joint::Corners {
        n: qr_size,
        pitch: pitch_px,
        obs: &obs,
        domain: &z_f64,
        pixels: p_px,
    };
    let mut tangent = joint::Tangent::from_fit(&modes, &creases, &facet_paths, &fit);
    let empty = joint::Residual::default();
    let raw_rms = system.rms(&raw_homs, &empty);
    if let Some((scale, err)) = incidence::scales(&raw_homs, &lines, qr_size) {
        info.log_scale_defect = Some(err);
        // A second start is allowed on trees, where each crease has an
        // independent jump. Keep every non-tree constraint in the fit.
        if extra.is_empty() {
            let mut x = vec![0.; 8 + 3 * n_tree_e];
            for (v, a) in x[..8].iter_mut().zip(raw_homs[0]) {
                *v = a * scale[0];
            }
            for (i, e) in creases.iter().enumerate() {
                let (a, b) = (e.parent_facet, e.child_facet);
                let l = [e.nu, e.nv, e.c];
                let den = l.iter().map(|u| u * u).sum::<f64>().max(1e-12);
                for r in 0..3 {
                    x[8 + 3 * i + r] = (0..3)
                        .map(|k| {
                            let idx = 3 * r + k;
                            (scale[b] * raw_homs[b][idx] - scale[a] * raw_homs[a][idx]) * l[k] / den
                        })
                        .sum::<f64>();
                }
            }
            let alt = joint::Tangent::from_fit(&modes, &creases, &facet_paths, &x);
            if system.rms(&alt.maps, &empty) < system.rms(&tangent.maps, &empty) {
                tangent = alt;
            }
        }
    }
    let mut residual = empty;
    info.initial_rms = system.rms(&tangent.maps, &residual);
    if observation_rank == effective_dof && info.initial_rms.is_finite() && info.initial_rms < 2.0 {
        residual = system.fit(&mut tangent, &mut info, budget);
    }
    let coupled_rms = system.rms(&tangent.maps, &residual);
    let closure = incidence::closure(&tangent.maps, &lines);
    let coupled_fit = observation_rank == effective_dof
        && closure <= 1e-7
        && coupled_rms.is_finite()
        && coupled_rms <= raw_rms * 1.35 + 0.08;
    let (final_homs, final_rms, tangent) = if coupled_fit {
        info.closure_defect = Some(closure);
        info.max_incidence_change = stars.iter().map(|v| v.residual).fold(0., f64::max);
        info.incidence = stars.iter().map(|v| v.point).collect();
        info.incidence_edges = stars.into_iter().map(|v| v.edges).collect();
        (tangent.maps.clone(), coupled_rms, Some(tangent))
    } else {
        info = qristal_trace::SurfaceFitEvidence {
            initial_rms: raw_rms,
            ..Default::default()
        };
        residual = joint::Residual::default();
        (raw_homs, raw_rms, None)
    };
    if !final_rms.is_finite() {
        return None;
    }
    info.fitted_rms = final_rms;
    info.untested_contacts = unsupported;
    info.supported_contacts = extra.len();

    // Report the model actually sampled. Independent maps have independent
    // gauges, no hinge closure and a block-diagonal observation design.
    let (cycle_closure_rank, effective_dof, observation_rank) = if coupled_fit {
        (cycle_closure_rank, effective_dof, observation_rank)
    } else {
        let rank = raw_inliers
            .iter()
            .map(|indices| {
                let local: Vec<_> = indices.iter().map(|&i| (i, 0usize)).collect();
                fit_observed_hinges(&[], &[], &[Vec::new()], &local, &z_f64, p_px).0
            })
            .sum();
        (0, 8 * n_facets, rank)
    };
    // A root is a coordinate gauge. A rejected hinge must not decide
    // membership; accepted hinges contribute symmetrically at either endpoint.
    let mut module_xy = vec![[0.0_f64; 2]; qr_size * qr_size];
    let mut module_facet = vec![0u8; qr_size * qr_size];
    let mut invalid = 0;
    let mut rows = facet_z_pts.clone();
    for r in 0..qr_size {
        if !budget.has_time_budget() {
            return None;
        }
        let mv = r as f64 + 0.5;
        for (row, points) in rows.iter_mut().zip(&facet_z_pts) {
            for (p, q) in row.iter_mut().zip(points) {
                *p = [q[0], (q[1] - mv).powi(2)];
            }
            row.sort_unstable_by(|a, b| a[1].total_cmp(&b[1]));
        }
        for c in 0..qr_size {
            let mu = c as f64 + 0.5;
            let mut best_f = 0usize;
            let mut best_score = f64::INFINITY;
            for (fi, pts_f) in rows.iter().enumerate() {
                // Mean distance to up to 5 closest inliers in facet `fi`, plus soft crease half-plane penalty
                let mut top5 = [f64::INFINITY; 5];
                for p in pts_f {
                    if p[1] >= top5[4] {
                        break;
                    }
                    let d = (p[0] - mu).powi(2) + p[1];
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
                let mean_d =
                    top5[..take].iter().map(|x| x.sqrt()).sum::<f64>() / take.max(1) as f64;
                let crease_pen = if coupled_fit {
                    creases
                        .iter()
                        .chain(&extra)
                        .map(|line| line.outside_penalty(fi, mu, mv))
                        .fold(0.0_f64, f64::max)
                } else {
                    0.0
                };
                let sc = mean_d + crease_pen;
                if sc < best_score && joint::cell_valid(&final_homs[fi], c, r, pitch_px) {
                    best_score = sc;
                    best_f = fi;
                }
            }
            module_facet[r * qr_size + c] = best_f as u8;
            let h = &final_homs[best_f];
            if !best_score.is_finite() {
                invalid += 1;
                module_xy[r * qr_size + c] = [-1., -1.];
            } else {
                module_xy[r * qr_size + c] = residual.project(h, [mu, mv], qr_size)?;
            }
        }
    }

    info.invalid_cells = invalid;
    if invalid > qr_size * qr_size / 4 {
        return None;
    }
    let occluded = joint::visibility(
        &final_homs,
        &module_xy,
        &module_facet,
        qr_size,
        &residual,
        budget,
    )?;
    info.invisible = occluded.iter().map(|&v| usize::from(v != 0)).sum();
    creases.extend(extra);
    Some(ChartAtlas {
        occluded,
        tangent,
        residual,
        surface: info,
        qr_size,
        facet_homographies: final_homs,
        creases,
        cycle_closure_rank,
        effective_dof,
        observation_rank,
        coupled_fit,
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
    sample_adaptive_with_raw(gray, width, height, xy, n, seam_mask).0
}

// Keep pre-calibration values paired with their grid. A diagnostic caller can
// retain the operands with no second sampling or estimated inverse mapping.
fn sample_adaptive_with_raw(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: &[[f64; 2]],
    n: usize,
    seam_mask: Option<&[u8]>,
) -> (SoftGrid, Vec<f32>) {
    let raw = xy
        .iter()
        .map(|&point| sample_luma(gray, width, height, point))
        .collect::<Vec<_>>();
    (adaptive_from_samples(&raw, n, seam_mask, None).0, raw)
}

const INVALID_LUMA: f32 = -1.;
const LOCAL_RADIUS: usize = 5;
pub(crate) fn sample_luma(gray: &[u8], width: usize, height: usize, [px, py]: [f64; 2]) -> f32 {
    if px >= 0.5 && py >= 0.5 && px < (width as f64 - 1.5) && py < (height as f64 - 1.5) {
        // Both coordinates are nonnegative at this point.
        let ix = px as usize;
        let iy = py as usize;
        let tx = (px - ix as f64) as f32;
        let ty = (py - iy as f64) as f32;
        let r0 = iy * width + ix;
        let r1 = r0 + width;
        let top = f32::from(gray[r0]) * (1.0 - tx) + f32::from(gray[r0 + 1]) * tx;
        let bot = f32::from(gray[r1]) * (1.0 - tx) + f32::from(gray[r1 + 1]) * tx;
        top * (1. - ty) + bot * ty
    } else {
        INVALID_LUMA
    }
}

/// Only two order statistics enter the global threshold. Selecting the
/// larger first leaves the smaller in the strict prefix, including ties.
/// Keep the total ordering used by the original full sort.
fn optical_range(values: &mut [f32]) -> (f32, f32) {
    let len = values.len();
    if len < 16 {
        return (40., 215.);
    }
    let (left, hi, _) = values.select_nth_unstable_by(len * 85 / 100, f32::total_cmp);
    let (_, lo, _) = left.select_nth_unstable_by(len * 15 / 100, f32::total_cmp);
    (*lo, *hi)
}

/// An integral-image difference may round differently after a distant
/// change. Each nonzero f32 with magnitude in [2^-6, 256] is an integer
/// multiple of 2^-29. At most 177^2 values sum to < 2^23. Even a signed
/// intermediate difference fits exactly into the 53-bit f64 significand.
/// Finer subpixel intensities require replay of the threshold computation.
fn exact_prefix(raw: &[f32]) -> bool {
    raw.len() <= 177 * 177
        && raw
            .iter()
            .all(|&v| v == INVALID_LUMA || v == 0. || (0.015625..=256.).contains(&v))
}

struct LocalUpdate<'a> {
    prior: &'a SoftGrid,
    levels: (f32, f32),
    dirty: &'a [bool],
}

fn adaptive_from_samples(
    raw_luma: &[f32],
    n: usize,
    seam_mask: Option<&[u8]>,
    update: Option<LocalUpdate<'_>>,
) -> (SoftGrid, (f32, f32)) {
    adaptive_until(raw_luma, n, seam_mask, update, None)
        .expect("a calibration without a clock cannot expire")
}

/// The same photometric calibration for a direct homography, whose
/// intensities can be streamed without allocating a full coordinate map.
pub(crate) fn calibrate_projected(
    raw: &[f32],
    n: usize,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<SoftGrid> {
    adaptive_until(raw, n, None, None, budget).map(|(grid, _)| grid)
}

fn adaptive_until(
    raw_luma: &[f32],
    n: usize,
    seam_mask: Option<&[u8]>,
    update: Option<LocalUpdate<'_>>,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<(SoftGrid, (f32, f32))> {
    if budget.is_some_and(|b| !b.has_time_budget()) {
        return None;
    }
    let total = n * n;
    let mut vals: Vec<_> = raw_luma
        .iter()
        .copied()
        .filter(|&v| v != INVALID_LUMA)
        .collect();
    let (g_dark, g_light) = optical_range(&mut vals);
    if budget.is_some_and(|b| !b.has_time_budget()) {
        return None;
    }

    let g_mid = 0.5 * (g_dark + g_light);
    let g_half = (0.5 * (g_light - g_dark)).max(12.0);

    // Local `11x11`-module adaptive midpoint for shadow/glare immunity (`O(N^2)` via 2D prefix sums!)
    let mut pref_sum = vec![0.0_f64; (n + 1) * (n + 1)];
    let mut pref_cnt = vec![0u32; (n + 1) * (n + 1)];
    for r in 0..n {
        if r % 16 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }

        let mut row_s = 0.0_f64;
        let mut row_c = 0u32;
        for c in 0..n {
            let idx = r * n + c;
            if raw_luma[idx] != INVALID_LUMA {
                row_s += f64::from(raw_luma[idx]);
                row_c += 1;
            }
            pref_sum[(r + 1) * (n + 1) + (c + 1)] = pref_sum[r * (n + 1) + (c + 1)] + row_s;
            pref_cnt[(r + 1) * (n + 1) + (c + 1)] = pref_cnt[r * (n + 1) + (c + 1)] + row_c;
        }
    }

    // A changed percentile can affect every LLR even outside the halo.
    let levels = (g_mid, g_half);
    let reuse = update.filter(|u| u.levels == levels);
    let rad = LOCAL_RADIUS;
    let mut llr = vec![0.0_f32; total];
    for r in 0..n {
        if r % 16 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
            return None;
        }

        let r0 = r.saturating_sub(rad);
        let r1 = (r + rad + 1).min(n);
        for c in 0..n {
            let idx = r * n + c;
            if let Some(prev) = &reuse {
                if !prev.dirty[idx] {
                    llr[idx] = prev.prior.llr[idx];
                    continue;
                }
            }
            if raw_luma[idx] == INVALID_LUMA {
                llr[idx] = 0.0;
                continue;
            }
            let c0 = c.saturating_sub(rad);
            let c1 = (c + rad + 1).min(n);
            let s = pref_sum[r1 * (n + 1) + c1]
                - pref_sum[r0 * (n + 1) + c1]
                - pref_sum[r1 * (n + 1) + c0]
                + pref_sum[r0 * (n + 1) + c0];
            let full_strip = pref_cnt[r1 * (n + 1) + c1] - pref_cnt[r0 * (n + 1) + c1];
            let left_strip = pref_cnt[r1 * (n + 1) + c0] - pref_cnt[r0 * (n + 1) + c0];
            let cnt = full_strip - left_strip;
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

    Some((SoftGrid { size: n, llr }, levels))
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

use qristal_trace::SamplingSource;

fn try_decode_projected(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: &[[f64; 2]],
    n: usize,
    seam_mask: Option<&[u8]>,
    budget: &BudgetTracker<'_>,
) -> Option<(DecodedQrPayload, SoftGrid, SamplingSource)> {
    // 1. Primary adaptive soft-LLR grid (full bounded-distance + Stage-B rescue, `t_O > 0`!)
    if !budget.can_afford_us(250) {
        return None;
    }
    let soft_main = sample_adaptive_soft_grid(gray, width, height, xy, n, None);
    let ctx_main =
        ModuleOpticalContext::with_ledger(&soft_main, Some(budget.verification_ledger()));
    if let Some(dec) = decode_soft_grid_with_budget(&ctx_main, true, Some(budget)) {
        return Some((dec, soft_main, SamplingSource::Adaptive));
    }
    // 2. Global Otsu-percentile threshold pass (immune to local dark-finder mean bias on high-contrast scans!)
    if !budget.can_afford_us(250) {
        return None;
    }
    let soft_global = sample_global_soft_grid(gray, width, height, xy, n, None);
    let ctx_glob =
        ModuleOpticalContext::with_ledger(&soft_global, Some(budget.verification_ledger()));
    if let Some(dec) = decode_soft_grid_with_budget(&ctx_glob, true, Some(budget)) {
        return Some((dec, soft_global, SamplingSource::Global));
    }
    seam_mask.and_then(|sm| try_decode_seam(gray, width, height, xy, n, sm, budget))
}

fn try_decode_seam(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: &[[f64; 2]],
    n: usize,
    sm: &[u8],
    budget: &BudgetTracker<'_>,
) -> Option<(DecodedQrPayload, SoftGrid, SamplingSource)> {
    if sm.iter().any(|&v| v != 0) && budget.has_time_budget() {
        let soft_seam = sample_adaptive_soft_grid(gray, width, height, xy, n, Some(sm));
        let ctx_seam =
            ModuleOpticalContext::with_ledger(&soft_seam, Some(budget.verification_ledger()));
        if let Some(dec) = decode_soft_grid_with_budget(&ctx_seam, true, Some(budget)) {
            return Some((dec, soft_seam, SamplingSource::AdaptiveSeam));
        }
        let soft_gseam = sample_global_soft_grid(gray, width, height, xy, n, Some(sm));
        let ctx_gseam =
            ModuleOpticalContext::with_ledger(&soft_gseam, Some(budget.verification_ledger()));
        if let Some(dec) = decode_soft_grid_with_budget(&ctx_gseam, true, Some(budget)) {
            return Some((dec, soft_gseam, SamplingSource::GlobalSeam));
        }
    }
    None
}

/// Downweight photometrically confident samples whose local mesh Jacobian
/// disagrees with adjacent cells. An affine chart has zero disagreement, and
/// translation, rotation, or uniform rescaling of the image preserves the weight.
fn weight_by_mesh_geometry(
    xy: &[[f64; 2]],
    grid: &mut SoftGrid,
    budget: &BudgetTracker<'_>,
) -> bool {
    let n = grid.size;
    if n < 3 || xy.len() != n * n || grid.llr.len() != xy.len() {
        return false;
    }
    let mut jacobians = Vec::with_capacity(xy.len());
    let mut areas = Vec::with_capacity(xy.len());
    for row in 0..n {
        if !budget.has_time_budget() {
            return false;
        }
        let top = row.saturating_sub(1);
        let bottom = (row + 1).min(n - 1);
        for col in 0..n {
            let left = col.saturating_sub(1);
            let right = (col + 1).min(n - 1);
            let du = [0, 1]
                .map(|i| (xy[row * n + right][i] - xy[row * n + left][i]) / (right - left) as f64);
            let dv = [0, 1]
                .map(|i| (xy[bottom * n + col][i] - xy[top * n + col][i]) / (bottom - top) as f64);
            areas.push(du[0] * dv[1] - du[1] * dv[0]);
            jacobians.push([du[0], du[1], dv[0], dv[1]]);
        }
    }
    let middle = areas.len() / 2;
    let pitch = areas
        .select_nth_unstable_by(middle, f64::total_cmp)
        .1
        .abs()
        .sqrt();
    if !pitch.is_finite() || pitch < 1e-6 {
        return false;
    }
    // A 0.3-module change in local derivative is a soft reliability scale.
    // The unmodified optical grid is always tried before this alternative.
    let limit = 0.3 * pitch;
    let mut changed = false;
    for row in 0..n {
        if !budget.has_time_budget() {
            return false;
        }
        for col in 0..n {
            let idx = row * n + col;
            let mut mean = [0.0; 4];
            for r in [row.saturating_sub(1), row, (row + 1).min(n - 1)] {
                for c in [col.saturating_sub(1), col, (col + 1).min(n - 1)] {
                    for (total, value) in mean.iter_mut().zip(jacobians[r * n + c]) {
                        *total += value;
                    }
                }
            }
            let delta = [0, 1, 2, 3].map(|i| jacobians[idx][i] - mean[i] / 9.0);
            let error = delta[0].hypot(delta[1]) + delta[2].hypot(delta[3]);
            if error > limit {
                grid.llr[idx] *= (limit / error).powi(2) as f32;
                changed = true;
            }
        }
    }
    changed
}

/// Spend the first verification pass on distinct bounded-distance reads.
/// Only the optically strongest alternatives may use the expensive rescue.
fn verify_exposures(
    candidates: &[crate::motion::Exposure],
    budget: &BudgetTracker<'_>,
) -> Option<(usize, DecodedQrPayload)> {
    for rescue in [false, true] {
        let limit = if rescue { 2 } else { candidates.len() };
        for (i, c) in candidates.iter().take(limit).enumerate() {
            if !budget.can_afford_us(if rescue { 1000 } else { 250 }) {
                return None;
            }
            let ctx =
                ModuleOpticalContext::with_ledger(&c.grid, Some(budget.verification_ledger()));
            let ctx = if rescue { ctx } else { ctx.bounded_only() };
            if let Some(payload) = decode_soft_grid_with_budget(&ctx, true, Some(budget)) {
                return Some((i, payload));
            }
        }
    }
    None
}

pub(crate) fn read_moving_lattice(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: Vec<[f64; 2]>,
    n: usize,
    delta: [isize; 2],
    budget: &BudgetTracker<'_>,
) -> Option<LatticeChartDecodeHit> {
    let (payload, soft_grid, module_xy, stage_tag, sampling) = if let Some((payload, grid, mode)) =
        try_decode_projected(gray, width, height, &xy, n, None, budget)
    {
        (payload, grid, xy, "lattice-motion", mode)
    } else {
        let mut candidates =
            crate::motion::resolve_exposure(gray, (width, height), &xy, n, delta, budget)?;
        let (index, dec) = verify_exposures(&candidates, budget)?;
        let choice = candidates.swap_remove(index);
        let centers = xy
            .into_iter()
            .map(|[x, y]| [x + choice.shift[0], y + choice.shift[1]])
            .collect();
        (
            dec,
            choice.grid,
            centers,
            "lattice-exposure",
            SamplingSource::Exposure,
        )
    };
    let (control_grid_33x33, corners_px) = build_control_grid_33x33(&module_xy, n);
    Some(LatticeChartDecodeHit {
        addresses: None,
        sampling,
        payload,
        soft_grid,
        module_xy,
        stage_tag,
        corners_px,
        control_grid_33x33,
        facet_count: 1,
        chart: None,
    })
}

pub(crate) fn read_measured_lattice(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: Vec<[f64; 2]>,
    n: usize,
    budget: &BudgetTracker<'_>,
) -> Option<LatticeChartDecodeHit> {
    if xy.len() != n * n {
        return None;
    }
    let (payload, soft_grid, sampling) =
        try_decode_projected(gray, width, height, &xy, n, None, budget)?;
    let (control_grid_33x33, corners_px) = build_control_grid_33x33(&xy, n);
    Some(LatticeChartDecodeHit {
        addresses: None,
        sampling,
        payload,
        soft_grid,
        module_xy: xy,
        stage_tag: "lattice-remeasured",
        corners_px,
        control_grid_33x33,
        facet_count: 1,
        chart: None,
    })
}

/// A failed tree or relaxed proposal can be remeasured on this frame only.
/// Keep the two physical sampling rules separate even at the same address.
struct LatticeRead {
    affected: usize,
    raw: Vec<f32>,
    nearest: Vec<i16>,
    levels: (f32, f32),
    adaptive: SoftGrid,
}

impl LatticeRead {
    fn sample(gray: &[u8], width: usize, height: usize, xy: &[[f64; 2]], n: usize) -> Self {
        let raw = xy
            .iter()
            .map(|&p| sample_luma(gray, width, height, p))
            .collect::<Vec<_>>();
        let nearest = xy
            .iter()
            .map(|&p| nearest_luma(gray, width, height, p))
            .collect();
        let (adaptive, levels) = adaptive_from_samples(&raw, n, None, None);
        Self {
            affected: n * n,
            raw,
            nearest,
            levels,
            adaptive,
        }
    }
    /// Recompute image samples only at changed coordinates. The adaptive
    /// statistic depends on all cells within Chebyshev radius five. Otsu
    /// always uses the whole updated histogram. No parity bits are inserted.
    fn patch(
        &self,
        gray: &[u8],
        width: usize,
        height: usize,
        old: &[[f64; 2]],
        new: &[[f64; 2]],
    ) -> Option<Self> {
        let n = self.adaptive.size;
        if old.len() != n * n || new.len() != n * n {
            return None;
        }
        let mut raw = self.raw.clone();
        let mut nearest = self.nearest.clone();
        let mut dirty = vec![false; n * n];
        let mut moved = false;
        for (idx, (&before, &after)) in old.iter().zip(new).enumerate() {
            if before == after {
                continue;
            }
            moved = true;
            raw[idx] = sample_luma(gray, width, height, after);
            nearest[idx] = nearest_luma(gray, width, height, after);
            if raw[idx].to_bits() == self.raw[idx].to_bits() {
                continue;
            }
            let (y, x) = (idx / n, idx % n);
            let r = LOCAL_RADIUS;
            for j in y.saturating_sub(r)..=(y + r).min(n - 1) {
                dirty[j * n + x.saturating_sub(r)..j * n + (x + r + 1).min(n)].fill(true);
            }
        }
        if !moved {
            return None;
        }
        if !exact_prefix(&self.raw) || !exact_prefix(&raw) {
            dirty.fill(true);
        }
        let update = LocalUpdate {
            prior: &self.adaptive,
            levels: self.levels,
            dirty: &dirty,
        };
        let (adaptive, levels) = adaptive_from_samples(&raw, n, None, Some(update));
        Some(Self {
            affected: if levels == self.levels {
                dirty.iter().filter(|&&b| b).count()
            } else {
                n * n
            },
            raw,
            nearest,
            levels,
            adaptive,
        })
    }
    fn decode(
        &self,
        budget: &BudgetTracker<'_>,
    ) -> Option<(DecodedQrPayload, SoftGrid, SamplingSource)> {
        self.verify(budget, true)
    }
    fn verify(
        &self,
        budget: &BudgetTracker<'_>,
        rescue: bool,
    ) -> Option<(DecodedQrPayload, SoftGrid, SamplingSource)> {
        let try_grid = |grid: &SoftGrid| {
            let ctx = ModuleOpticalContext::with_ledger(grid, Some(budget.verification_ledger()));
            if rescue && budget.can_afford_us(2400) {
                decode_soft_grid_with_budget(&ctx, true, Some(budget))
            } else {
                decode_soft_grid_with_budget(&ctx.bounded_only(), false, Some(budget))
            }
        };
        if !budget.can_afford_us(250) {
            return None;
        }
        if let Some(payload) = try_grid(&self.adaptive) {
            return Some((payload, self.adaptive.clone(), SamplingSource::Adaptive));
        }
        if !budget.can_afford_us(250) {
            return None;
        }
        let global = global_from_samples(&self.nearest, self.adaptive.size, None);
        try_grid(&global).map(|payload| (payload, global, SamplingSource::Global))
    }
}

#[cfg(test)]
fn reobserve_addresses(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: &[[f64; 2]],
    corners: &[[i32; 2]],
    n: usize,
    budget: &BudgetTracker<'_>,
) -> Option<LatticeChartDecodeHit> {
    let read = LatticeRead::sample(gray, width, height, xy, n);
    remeasure::Reread {
        #[cfg(feature = "observation-study")]
        binding: None,
        gray,
        width,
        height,
        xy,
        corners,
        stencils: &[],
        read: &read,
    }
    .attempt(budget)
    .map(|r| r.hit)
}

/// Execute the selected alignment against the actual image. Selection
/// cannot supply the displacement, scale, samples, or verification result.
fn alignment_proposal(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: &[[f64; 2]],
    support: &[u8],
    mut gains: Vec<remeasure::Target>,
    n: usize,
    module: usize,
    budget: &BudgetTracker<'_>,
) -> Option<remeasure::Correction> {
    let version = qristal_codec::Version::from_matrix_size(n)?;
    let (col, row) = (module % n, module / n);
    let radius = (n / 3).clamp(6, 12);
    // The detector requests the center and its two local basis endpoints.
    // Drop the other anchors so the search and optical budget match the rank query.
    let seed = xy[row * n + col];
    let ring_search = |axes: [[f64; 2]; 2]| {
        let lookup = |u: f64, v: f64| {
            let (c, r) = (u.floor() as usize, v.floor() as usize);
            let point = if (c, r) == (col, row) {
                seed
            } else if (c, r) == (col + 1, row) {
                [seed[0] + axes[0][0], seed[1] + axes[0][1]]
            } else if (c, r) == (col, row + 1) {
                [seed[0] + axes[1][0], seed[1] + axes[1][1]]
            } else {
                return None;
            };
            Some((point[0], point[1]))
        };
        crate::landmark_mesh::detect_camera_space_alignments_with_budget(
            version,
            lookup,
            gray,
            width,
            height,
            8.0,
            Some(budget),
        )
        .into_iter()
        .next()
    };
    let local =
        [xy[row * n + col + 1], xy[(row + 1) * n + col]].map(|p| [p[0] - seed[0], p[1] - seed[1]]);
    let anchor = ring_search(local).or_else(|| {
        // Next to an unsupported facet the last single-cell difference can be
        // sheared. Estimate the two axes from adjacent, optically supported
        // patches. Telescoping endpoint differences average 20 steps per axis.
        let mut patches = Vec::new();
        for (dr, dc) in [(0, -4), (0, 4), (-4, 0), (4, 0)] {
            let r = row.checked_add_signed(dr)?;
            let c = col.checked_add_signed(dc)?;
            if r < 2 || c < 2 || r + 2 >= n || c + 2 >= n {
                continue;
            }
            let mut axes = [[0.; 2]; 2];
            let mut observed = 0usize;
            for v in r - 2..=r + 2 {
                for u in c - 2..=c + 2 {
                    observed += usize::from(support[v * n + u] != 0);
                }
                for k in 0..2 {
                    axes[0][k] += (xy[v * n + c + 2][k] - xy[v * n + c - 2][k]) / 20.;
                }
            }
            for u in c - 2..=c + 2 {
                for k in 0..2 {
                    axes[1][k] += (xy[(r + 2) * n + u][k] - xy[(r - 2) * n + u][k]) / 20.;
                }
            }
            if observed > 0 {
                patches.push((observed, axes));
            }
        }
        patches.sort_by_key(|(count, _)| core::cmp::Reverse(*count));
        for (_, axes) in patches {
            if !budget.can_afford_us(500) {
                break;
            }
            if let Some(hit) = ring_search(axes) {
                return Some(hit);
            }
        }
        None
    })?;
    let (_, (x, y), response) = anchor;
    let delta = [x - seed[0], y - seed[1]];
    let pitch = (xy[row * n + col + 1][0] - seed[0]).hypot(xy[row * n + col + 1][1] - seed[1]);
    if delta[0].hypot(delta[1]) < 0.3 * pitch || !budget.can_afford_us(450) {
        return None;
    }
    // Freeze the independently measured alignment, then choose how far its
    // displacement extends by re-reading data cells at new sensor addresses.
    // A cell interior should be locally constant regardless of its encoded bit.
    let distance = |r: usize, c: usize| r.abs_diff(row).max(c.abs_diff(col));
    gains.retain(|g| {
        let (r, c) = (usize::from(g.row), usize::from(g.col));
        (3..=radius + 2).contains(&distance(r, c)) && r + 1 < n && c + 1 < n
    });
    gains.sort_by_key(|g| {
        (
            core::cmp::Reverse(g.weight),
            distance(usize::from(g.row), usize::from(g.col)),
        )
    });
    gains.truncate(32);
    let translate = |r: usize, c: usize, span: usize| {
        let p = xy[r * n + c];
        let weight = (1.0 - distance(r, c).saturating_sub(2) as f64 / span as f64).max(0.);
        [p[0] + weight * delta[0], p[1] + weight * delta[1]]
    };
    let luma = |[x, y]: [f64; 2]| -> Option<i32> {
        if !(x >= 0.0 && y >= 0.0 && x < (width as f64 - 0.5) && y < (height as f64 - 0.5)) {
            return None;
        }
        Some(i32::from(
            gray[y.round() as usize * width + x.round() as usize],
        ))
    };
    let mut best_span = radius;
    let mut least_loss = u32::MAX;
    for span in [radius, radius.div_ceil(2), radius + radius / 2] {
        let mut loss = 0;
        for g in &gains {
            let (r, c) = (usize::from(g.row), usize::from(g.col));
            let p = translate(r, c, span);
            let mut variation = 0;
            for neighbor in [translate(r, c + 1, span), translate(r + 1, c, span)] {
                let d = [0, 1].map(|k| 0.28 * (neighbor[k] - p[k]));
                let a = luma([p[0] - d[0], p[1] - d[1]]);
                let b = luma([p[0] + d[0], p[1] + d[1]]);
                variation += a.zip(b).map_or(255, |(a, b)| a.abs_diff(b));
            }
            loss += variation * u32::from(g.weight);
        }
        if loss < least_loss {
            best_span = span;
            least_loss = loss;
        }
    }
    let corrected = (0..xy.len())
        .map(|i| translate(i / n, i % n, best_span))
        .collect();
    Some(remeasure::Correction {
        xy: corrected,
        alignment: Some(qristal_trace::AlignmentProbe {
            module: (row * n + col) as u16,
            xy: [x, y],
            response,
            span: best_span as u16,
        }),
    })
}

fn sample_global_soft_grid(
    gray: &[u8],
    width: usize,
    height: usize,
    xy: &[[f64; 2]],
    n: usize,
    seam_mask: Option<&[u8]>,
) -> SoftGrid {
    let raw: Vec<_> = xy
        .iter()
        .map(|&point| nearest_luma(gray, width, height, point))
        .collect();
    global_from_samples(&raw, n, seam_mask)
}

fn nearest_luma(gray: &[u8], width: usize, height: usize, [px, py]: [f64; 2]) -> i16 {
    let ix = px.round() as isize;
    let iy = py.round() as isize;
    if ix >= 0 && iy >= 0 && ix < width as isize && iy < height as isize {
        i16::from(gray[iy as usize * width + ix as usize])
    } else {
        -1
    }
}

fn global_from_samples(raw: &[i16], n: usize, seam_mask: Option<&[u8]>) -> SoftGrid {
    let total = n * n;
    let mut hist = [0u32; 256];
    let mut cnt = 0u32;
    for &v in raw {
        if v >= 0 {
            hist[v as usize] += 1;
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
        if raw[idx] < 0 {
            continue;
        }
        let mut l = ((f32::from(raw[idx]) - otsu) / 36.0 * 4.5).clamp(-8.0, 8.0);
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
    let best = label_nearby_sizes(state, addresses);
    (best.z_int.len() >= 24).then_some(best)
}

// A cursor is valid only for the transport graph that owns it. It schedules
// the next proposal, never certifies failure on a future observation.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Debug)]
enum Proposal {
    #[default]
    Rough,
    Calibrated,
    Geometric,
    #[cfg(feature = "learned-lattice")]
    Projected,
    Relaxed,
    Marginal,
    Reobserve,
    Tree,
    Cut,
    CutRead,
    Weighted,
    Seam,
    Atlas,
    Contact,
    Occlusion,
    Join,
    Done,
}

impl Proposal {
    // A weak functional-pattern measurement can only skip an optional
    // second prior. In particular, an empty measurement must never rewind
    // a completed canonical read when a graph is resumed.
    fn after_measurement(self, likelihood: f32, mass: f32) -> Self {
        match self {
            Self::Geometric if !(mass > 0. && likelihood >= 0.75 * mass) => Self::Relaxed,
            other => other,
        }
    }
}
#[test]
fn absent_evidence_cannot_rewind_chart_progress() {
    for (signal, mass) in [(0., 0.), (f32::NAN, 1.), (0.3, 1.)] {
        for stage in [
            Proposal::Calibrated,
            Proposal::Relaxed,
            Proposal::Reobserve,
            Proposal::Done,
        ] {
            assert_eq!(stage.after_measurement(signal, mass), stage);
        }
        assert_eq!(
            Proposal::Geometric.after_measurement(signal, mass),
            Proposal::Relaxed
        );
    }
    assert_eq!(
        Proposal::Geometric.after_measurement(0.8, 1.),
        Proposal::Geometric
    );
}
struct SampleGeometry {
    // This only holds coordinates. No exposure, sign or likelihood crosses frames.
    labels: LabeledLatticeSet,
    anchored: bool,
    sparse: bool,
    /// No pixel data or measured scores are retained across scheduler calls.
    stencils: Vec<qristal_trace::InterpolationStencil>,
    n: usize,
    xy: Vec<[f64; 2]>,
    corners: Vec<[i32; 2]>,
}

#[derive(Default)]
pub(crate) struct ChartProgress {
    // Display only. This never supplies new-frame evidence to the solver.
    pub(crate) metric: Option<alloc::boxed::Box<qristal_trace::MetricGeometry>>,
    pub(crate) record: qristal_trace::DecisionRecord,
    pub(crate) capture_failed: bool,
    #[cfg(feature = "observation-policy")]
    pub(crate) rail: crate::RailOrder,
    #[cfg(feature = "learned-lattice")]
    pub(crate) pattern_refinement: bool,
    #[cfg(feature = "learned-lattice")]
    pub(crate) project: bool,
    /// Scoped to a single call to probe_view. Never authorizes a
    /// reservation on a resumed graph or a different exposure.
    #[cfg(feature = "learned-lattice")]
    pub(crate) peer: Option<crate::lattice_transport::observation::Peer>,
    #[cfg(feature = "learned-lattice")]
    projection: Option<alloc::boxed::Box<pursuit::Cursor>>,
    pub(crate) plan: Option<crate::lattice_transport::observation::Plan>,
    pub(crate) agreement: Option<f32>,
    origin_queue: alloc::collections::VecDeque<origin_choice::PendingOrigin>,
    view: Option<View>,
    policy: Option<crate::LatticePolicy>,
    /// Shares ownership and invalidation with this one transport graph.
    potential: Option<alloc::boxed::Box<crate::lattice_transport::potential::Progress>>,
    probing: bool,
    calibrated: Option<AddressField>,
    geometric: Option<AddressField>,
    next: Proposal,
    relaxed: Option<AddressField>,
    geometry: Option<SampleGeometry>,
    tv: Option<GraphTvProgress>,
    solution: Option<CutSolution>,
    seam: Option<Vec<u8>>,
    atlas: Option<ChartAtlas>,
    calls: u8,
    pub(crate) ordinal: u8,
    pub(crate) predecessor: u8,
    pub(crate) scale_eighths: u8,
    pub(crate) exposure: u8,
}
impl ChartProgress {
    pub(crate) fn take_receipt(
        &mut self,
        g: &LatticeTransportState,
        start: u64,
        remaining: u64,
        resumed: bool,
    ) -> qristal_trace::DecisionRecord {
        let mut r = core::mem::take(&mut self.record);
        r.start_us = start;
        r.remaining_us = remaining;
        r.resumed = resumed;
        r.phase = if resumed { "resume" } else { "advance" };
        r.exited = Some(self.cursor());
        r.view = self.view.map_or("default", View::name);
        r.selected = self.plan.map_or("", |plan| plan.name);
        r.graph_size = g.pts.len() as u32;
        r.edges = g.edges.len() as u32;
        r.disagreements = g.tree_conflicts as u32;
        r.pitch = g.pitch_px as f32;
        r.components = g
            .component
            .iter()
            .enumerate()
            .filter(|(i, root)| *i == **root)
            .count() as u32;
        r
    }
    pub(crate) fn cursor(&self) -> qristal_trace::ChartCursor {
        let mut cursor = qristal_trace::ChartCursor {
            proposal: match self.next {
                Proposal::Rough => "Rough",
                Proposal::Calibrated => "Calibrated",
                Proposal::Geometric => "Geometric",
                #[cfg(feature = "learned-lattice")]
                Proposal::Projected => "Projected",
                Proposal::Relaxed => "Relaxed",
                Proposal::Marginal => "Marginal",
                Proposal::Reobserve => "Reobserve",
                Proposal::Tree => "Tree",
                Proposal::Cut => "Cut",
                Proposal::CutRead => "CutRead",
                Proposal::Weighted => "Weighted",
                Proposal::Seam => "Seam",
                Proposal::Atlas => "Atlas",
                Proposal::Contact => "Contact",
                Proposal::Occlusion => "Occlusion",
                Proposal::Join => "Join",
                Proposal::Done => "Done",
            },
            calls: self.calls,
            queue: self.origin_queue.len() as u32,
            ..Default::default()
        };
        if let Some(tv) = &self.tv {
            tv.capture_cursor(&mut cursor);
        }
        if let Some(s) = &self.solution {
            cursor.cut_axis = 3;
            cursor.cut_steps = [s.repair.steps_u as u32, s.repair.steps_v as u32];
        }
        cursor
    }

    pub(crate) fn with_policy(policy: crate::LatticePolicy) -> Self {
        Self {
            policy: policy.calibrated().then_some(policy),
            ..Self::default()
        }
    }
    #[cfg(feature = "learned-lattice")]
    pub(crate) fn alignable(&self) -> bool {
        self.geometry
            .as_ref()
            .is_some_and(|g| pursuit::alignable(g.n))
    }
    pub(crate) fn pending_probe(&self) -> bool {
        #[cfg(feature = "learned-lattice")]
        if self.projection_pending() {
            return true;
        }
        self.probing && self.probe_incomplete()
    }
    pub(crate) fn probe_incomplete(&self) -> bool {
        self.next < Proposal::Relaxed
    }
    #[cfg(feature = "learned-lattice")]
    pub(crate) fn projection_pending(&self) -> bool {
        self.next == Proposal::Projected
            || ((self.project || self.projection.is_some()) && self.probe_incomplete())
    }
    pub(crate) fn finished(&self) -> bool {
        self.next == Proposal::Done
    }
    pub(crate) fn note_exposure(&mut self) {
        self.calls = self.calls.saturating_add(1);
    }
    pub(crate) fn resumable(&self) -> bool {
        // Bound the lifetime even if every invocation stalls inside one operation.
        !self.finished() && self.calls < 8
    }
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
    advance_chart(
        gray,
        width,
        height,
        state,
        budget,
        &mut ChartProgress::default(),
    )
}

pub(crate) mod edge_fit;
mod incidence;
pub(crate) mod joint;
mod jump;
mod origin_choice;
mod proposals;
mod registration;
mod remeasure;

/// Evaluate the fast proposals of one graph. Leave the expensive repair
/// cursor intact so the chosen graph can resume without rebuilding a tree.
pub(crate) fn probe_view(
    gray: &[u8],
    width: usize,
    height: usize,
    state: &LatticeTransportState,
    budget: &BudgetTracker<'_>,
    progress: &mut ChartProgress,
    view: View,
) -> Option<LatticeChartDecodeHit> {
    prepare_probe(state, progress, view);
    let outcome = proposals::evaluate(gray, width, height, state, budget, progress, true);
    progress.probing = matches!(outcome, proposals::Outcome::Exhausted);
    match outcome {
        proposals::Outcome::Decoded(mut hit) => {
            if let Some(a) = hit.addresses.as_mut() {
                a.metric = progress.metric.take();
            }
            Some(hit)
        }
        _ => None,
    }
}

/// Register a probe before admission. Its geometry and first instruction
/// are now owned, even if no optical read fits in this exposure.
pub(crate) fn prepare_probe(
    state: &LatticeTransportState,
    progress: &mut ChartProgress,
    view: View,
) {
    progress.probing = true;
    progress.view = Some(view);
    #[cfg(feature = "learned-lattice")]
    {
        progress.project = progress.pattern_refinement
            && progress
                .record
                .metric
                .as_ref()
                .is_some_and(|m| m.used && m.outcome == "reciprocal")
            && pursuit::improved(state, &progress.record);
    }
    debug_assert_eq!(progress.next, Proposal::Rough);
    if let Some(plan) = progress.plan {
        progress.record.selected = plan.name;
        progress.policy = Some(plan.first);
        if !plan.tree && (state.tree_conflicts > 0 || plan.first.adaptive()) {
            progress.next = Proposal::Calibrated;
        }
    } else if progress.policy.is_some() && proposals::has_many_conflicts(state) {
        progress.next = Proposal::Calibrated;
    }
}

/// Finish only an older probe when other observations still own
/// uncompleted work. Heavy repair is a separate selection after the vote.
pub(crate) fn finish_probe(
    gray: &[u8],
    width: usize,
    height: usize,
    state: &LatticeTransportState,
    budget: &BudgetTracker<'_>,
    progress: &mut ChartProgress,
) -> LatticeChartOutcome {
    debug_assert!(progress.pending_probe());
    let outcome = proposals::evaluate(gray, width, height, state, budget, progress, true);
    progress.probing = matches!(outcome, proposals::Outcome::Exhausted);
    if let proposals::Outcome::Decoded(mut hit) = outcome {
        if let Some(a) = hit.addresses.as_mut() {
            a.metric = progress.metric.take();
        }
        return LatticeChartOutcome::Decoded(hit);
    }
    LatticeChartOutcome::Exhausted
}

pub(crate) fn advance_chart(
    gray: &[u8],
    width: usize,
    height: usize,
    state: &LatticeTransportState,
    budget: &BudgetTracker<'_>,
    progress: &mut ChartProgress,
) -> LatticeChartOutcome {
    progress.note_exposure();
    advance_scheduled_chart(
        #[cfg(feature = "observation-study")]
        None,
        gray,
        width,
        height,
        state,
        budget,
        progress,
    )
}

pub(crate) fn advance_scheduled_chart(
    #[cfg(feature = "observation-study")] study: Option<&crate::study::Study>,
    gray: &[u8],
    width: usize,
    height: usize,
    state: &LatticeTransportState,
    budget: &BudgetTracker<'_>,
    progress: &mut ChartProgress,
) -> LatticeChartOutcome {
    let mut outcome = advance_graph(
        #[cfg(feature = "observation-study")]
        study,
        gray,
        width,
        height,
        state,
        budget,
        progress,
    );
    if let LatticeChartOutcome::Decoded(hit) = &mut outcome {
        if let Some(a) = hit.addresses.as_mut() {
            a.metric = progress.metric.take();
        }
    }
    outcome
}
fn advance_graph(
    #[cfg(feature = "observation-study")] study: Option<&crate::study::Study>,
    gray: &[u8],
    width: usize,
    height: usize,
    state: &LatticeTransportState,
    budget: &BudgetTracker<'_>,
    progress: &mut ChartProgress,
) -> LatticeChartOutcome {
    use LatticeChartOutcome::{Decoded, Exhausted};

    if progress.pending_probe() {
        match proposals::evaluate(gray, width, height, state, budget, progress, true) {
            proposals::Outcome::Decoded(hit) => return Decoded(hit),
            proposals::Outcome::Exhausted => return Exhausted,
            proposals::Outcome::Continue(_) => progress.probing = false,
        }
    }
    let current_read =
        match proposals::evaluate(gray, width, height, state, budget, progress, false) {
            proposals::Outcome::Decoded(hit) => return Decoded(hit),
            proposals::Outcome::Exhausted => return Exhausted,
            proposals::Outcome::Continue(read) => read,
        };
    progress.calibrated = None;
    progress.geometric = None;

    if progress.next == Proposal::Reobserve {
        if let Some(geometry) = &progress.geometry {
            if !budget.can_afford_us(2200) {
                #[cfg(feature = "observation-study")]
                if let Some(s) = study {
                    s.record(budget, || crate::study::Evidence::Reread {
                        graph: progress.ordinal,
                        phase: "entry-held",
                    });
                }
                return Exhausted;
            }
            let resumed = current_read.is_none();
            let start = budget.elapsed_us();
            let read = current_read.unwrap_or_else(|| {
                LatticeRead::sample(gray, width, height, &geometry.xy, geometry.n)
            });
            let read_us = budget.elapsed_us().saturating_sub(start);
            let mut log = remeasure::TrialLog {
                capture: progress.capture_failed,
                ..Default::default()
            };
            let trial = (remeasure::Reread {
                #[cfg(feature = "observation-study")]
                binding: study.map(|s| (progress.ordinal, s)),
                gray,
                width,
                height,
                xy: &geometry.xy,
                corners: &geometry.corners,
                stencils: &geometry.stencils,
                read: &read,
            })
            .attempt_logged(
                budget,
                &mut log,
                #[cfg(feature = "observation-policy")]
                progress.rail,
            );
            progress.record.no_hit_reads = log.no_hit;
            if let Some((revision, verify_us, limited_on_return)) = log.first {
                let mut input = proposals::receipt(
                    state,
                    geometry.labels.clone(),
                    geometry.anchored,
                    geometry.sparse,
                    resumed,
                    origin_choice::Comparison::default(),
                    read_us,
                    verify_us,
                    geometry.stencils.clone(),
                );
                input.metric = progress.metric.clone();
                input.revision = Some(revision);
                progress.record.failed_read = Some(Box::new(qristal_trace::FailedRead {
                    size: geometry.n,
                    limited_on_return,
                    input,
                }));
            }
            if let Some(mut repaired) = trial {
                let mut receipt = proposals::receipt(
                    state,
                    geometry.labels.clone(),
                    geometry.anchored,
                    geometry.sparse,
                    resumed,
                    origin_choice::Comparison::default(),
                    read_us,
                    repaired.verify_us,
                    geometry.stencils.clone(),
                );
                receipt.revision = repaired.revision;
                repaired.hit.addresses = Some(receipt);
                return Decoded(repaired.hit);
            }
        }
        progress.geometry = None;
        progress.next = Proposal::Tree;
    }
    if progress.next == Proposal::Tree {
        if !budget.can_afford_us(650) {
            return Exhausted;
        }
        if let Some(best_tree) = pick_best_labeled_version(state, &state.tree_addresses) {
            if best_tree.qr_size != state.rough_n {
                let (dz, dp, _) = dedup_addressed_corners(
                    &best_tree.z_int,
                    &best_tree.p_px,
                    &best_tree.vertex_ids,
                    None,
                );
                if let Some(xy) =
                    interpolate_lattice_mesh_with_budget(&dz, &dp, best_tree.qr_size, Some(budget))
                {
                    if let Some((dec, soft, sampling)) = try_decode_projected(
                        gray,
                        width,
                        height,
                        &xy,
                        best_tree.qr_size,
                        None,
                        budget,
                    ) {
                        let (ctrl, corners_px) = build_control_grid_33x33(&xy, best_tree.qr_size);
                        return LatticeChartOutcome::Decoded(LatticeChartDecodeHit {
                            addresses: None,
                            sampling,
                            payload: dec,
                            soft_grid: soft,
                            module_xy: xy,
                            stage_tag: "lattice-tree",
                            corners_px,
                            control_grid_33x33: ctrl,
                            facet_count: 1,
                            chart: None,
                        });
                    }
                }
            }
        }
        progress.next = Proposal::Cut;
    }
    if progress.next == Proposal::Cut {
        if !budget.can_afford_us(900) {
            return Exhausted;
        }
        if state.tree_conflicts > 0 {
            let job = progress.tv.get_or_insert_with(|| {
                GraphTvProgress::new(
                    state,
                    progress
                        .relaxed
                        .as_ref()
                        .map(|field| field.addresses.as_slice()),
                )
            });
            let Some(solution) = job.advance_canonical(state, budget) else {
                return Exhausted;
            };
            progress.solution = Some(solution);
            progress.tv = None;
        }
        progress.relaxed = None;
        progress.next = Proposal::CutRead;
    }
    if !budget.can_afford_us(750) {
        return Exhausted;
    }
    let mc = &progress.solution;
    let active_addresses: &[[i32; 2]] = mc
        .as_ref()
        .map_or(&state.tree_addresses, |res| &res.repair.addresses);

    let Some(best_labeled) = pick_best_labeled_version(state, active_addresses) else {
        progress.next = Proposal::Done;
        return Exhausted;
    };
    let n = best_labeled.qr_size;

    let (dz, dp, _) = dedup_addressed_corners(
        &best_labeled.z_int,
        &best_labeled.p_px,
        &best_labeled.vertex_ids,
        None,
    );
    let cut_xy = if mc.is_some() && progress.next <= Proposal::Seam {
        interpolate_lattice_mesh_with_budget(&dz, &dp, n, Some(budget))
    } else {
        None
    };
    let make_cut_hit = |xy: Vec<[f64; 2]>, payload, soft_grid, stage_tag, sampling| {
        let (control_grid_33x33, corners_px) = build_control_grid_33x33(&xy, n);
        LatticeChartOutcome::Decoded(LatticeChartDecodeHit {
            addresses: None,
            sampling,
            payload,
            soft_grid,
            module_xy: xy,
            stage_tag,
            corners_px,
            control_grid_33x33,
            facet_count: 1,
            chart: None,
        })
    };
    // The ordinary optical likelihoods do not depend on graph-cut persistency.
    // Evaluate them before computing the per-vertex seam certificate.
    if progress.next == Proposal::CutRead {
        if !budget.can_afford_us(600) {
            return Exhausted;
        }
        if let Some(ref xy) = cut_xy {
            if let Some((dec, soft, sampling)) =
                try_decode_projected(gray, width, height, xy, n, None, budget)
            {
                return make_cut_hit(cut_xy.unwrap(), dec, soft, "lattice-mincut", sampling);
            }
        }
        progress.next = Proposal::Weighted;
    }
    if progress.next == Proposal::Weighted {
        if !budget.can_afford_us(600) {
            return Exhausted;
        }
        if let Some(ref xy) = cut_xy {
            let mut soft = sample_adaptive_soft_grid(gray, width, height, xy, n, None);
            if weight_by_mesh_geometry(xy, &mut soft, budget) && budget.can_afford_us(250) {
                let ctx =
                    ModuleOpticalContext::with_ledger(&soft, Some(budget.verification_ledger()));
                if let Some(dec) = decode_soft_grid_with_budget(&ctx, true, Some(budget)) {
                    return make_cut_hit(
                        cut_xy.unwrap(),
                        dec,
                        soft,
                        "lattice-mincut-weighted",
                        SamplingSource::Weighted,
                    );
                }
            }
        }
        progress.next = Proposal::Seam;
    }
    if !budget.can_afford_us(750) {
        return Exhausted;
    }
    let low_slack_mask = progress.seam.get_or_insert_with(|| {
        // Certify persistent relative addresses (`\lambda_c(A, v) > 5`) from the KKT dual slack network
        let pinned_flags: Option<Vec<bool>> = mc.as_ref().and_then(|res| {
            if !res.repair.dual_certified {
                return None;
            }
            // One gauge, relative to the first finder. Other finders may
            // move under the allowed cost and must pass the same cut test.
            let target = state.finder_rings.first()?.rings[0][2];
            let (root, _) = state.pts.iter().enumerate().min_by(|(_, a), (_, b)| {
                let distance = |p: &[f64; 2]| (p[0] - target[0]).hypot(p[1] - target[1]);
                distance(a).total_cmp(&distance(b))
            })?;
            res.pinned(state, root, 5, budget)
        });

        // Build low-persistency seam erasure mask from unpinned vertices (`!dpin[k]`)
        let mut low_slack_mask = vec![0u8; n * n];
        // Without a checked dual this heuristic has no evidence. Omit
        // the erasure proposal, do not mark all addresses as persistent.
        if pinned_flags.is_none() {
            return low_slack_mask;
        }
        let mut pin_at = vec![false; (n + 1) * (n + 1)];
        if let Some(flags) = pinned_flags.as_deref() {
            for (&[u, v], &id) in best_labeled.z_int.iter().zip(&best_labeled.vertex_ids) {
                if (0..=n as i32).contains(&u)
                    && (0..=n as i32).contains(&v)
                    && flags.get(id) == Some(&true)
                {
                    pin_at[v as usize * (n + 1) + u as usize] = true;
                }
            }
        }
        for &[zu, zv] in &dz {
            let is_pin = (0..=n as i32).contains(&zu)
                && (0..=n as i32).contains(&zv)
                && pin_at[zv as usize * (n + 1) + zu as usize];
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

        low_slack_mask
    });
    if progress.next == Proposal::Seam {
        if !budget.can_afford_us(750) {
            return Exhausted;
        }
        if let Some(xy) = cut_xy {
            if let Some((dec, soft, sampling)) =
                try_decode_seam(gray, width, height, &xy, n, low_slack_mask, budget)
            {
                return make_cut_hit(xy, dec, soft, "lattice-mincut", sampling);
            }
        }
        progress.next = Proposal::Atlas;
    }
    if progress.next == Proposal::Atlas && progress.atlas.is_none() {
        if !budget.can_afford_us(1200) {
            return Exhausted;
        }
        progress.atlas = fit_chart_rank1_atlas(&dz, &dp, n, state.pitch_px, budget);
        if progress.atlas.is_none() && !budget.has_time_budget() {
            return Exhausted;
        }
    }
    if let Some(atlas) = progress.atlas.as_ref() {
        // Augment seam erasure collar with modules within `0.65` modules of any discovered crease line `\ell_e`!
        let mut chart_seam_mask = low_slack_mask.clone();
        // Independent homographies extrapolate beyond their measured
        // footprint. A second preimage may therefore be a bad address,
        // an unsupported extrapolation, or true occlusion. Consider both
        // nominal visibility and missing-data branches. Do not force a
        // depth ordering or reuse the nominal likelihood for an erasure.
        let visible = |xy: &[[f64; 2]]| {
            xy.iter()
                .zip(&atlas.occluded)
                .map(|(&p, &m)| if m != 0 { [-1., -1.] } else { p })
                .collect::<Vec<_>>()
        };
        let input;
        let optical = if atlas.surface.invisible == 0 {
            atlas.module_xy.as_slice()
        } else {
            input = visible(&atlas.module_xy);
            input.as_slice()
        };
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

        let chart_evidence = || qristal_trace::ChartEvidence {
            facets: Some(Box::new(qristal_trace::FacetEvidence {
                ids: atlas.module_facet.clone(),
                seam: chart_seam_mask.clone(),
                transforms: atlas.facet_homographies.clone(),
                occluded: atlas.occluded.clone(),
            })),
            surface: Some(atlas.surface.clone()),
            cycle_rank: atlas.cycle_closure_rank,
            geometry_dof: atlas.effective_dof,
            observation_rank: atlas.observation_rank,
            coupled_fit: atlas.coupled_fit,
            shifts: Vec::new(),
            key_bits: 0,
            retained_joins: 0,
            verified_joins: 0,
        };
        while matches!(
            progress.next,
            Proposal::Atlas | Proposal::Contact | Proposal::Occlusion
        ) {
            if progress.next == Proposal::Contact {
                if !budget.can_afford_us(850) {
                    return Exhausted;
                }
                if let Some((xy, shifts)) = atlas.contact_branch(budget) {
                    if let Some((payload, soft_grid, sampling)) =
                        try_decode_projected(gray, width, height, &xy, n, None, budget)
                    {
                        let (ctrl, corners_px) = build_control_grid_33x33(&xy, n);
                        let mut c = chart_evidence();
                        c.shifts = shifts.into_iter().map(|s| s.map(|x| x as i8)).collect();
                        return LatticeChartOutcome::Decoded(LatticeChartDecodeHit {
                            addresses: None,
                            sampling,
                            payload,
                            soft_grid,
                            module_xy: xy,
                            stage_tag: "chart-facet-transport",
                            corners_px,
                            control_grid_33x33: ctrl,
                            facet_count: atlas.facet_homographies.len(),
                            chart: Some(c),
                        });
                    }
                }
                progress.next = if atlas.surface.invisible != 0 {
                    Proposal::Occlusion
                } else {
                    Proposal::Join
                };
                continue;
            }
            let erase = progress.next == Proposal::Occlusion;
            if !budget.can_afford_us(550) {
                return Exhausted;
            }
            if let Some((dec, soft, sampling)) = try_decode_projected(
                gray,
                width,
                height,
                if erase { optical } else { &atlas.module_xy },
                n,
                Some(&chart_seam_mask),
                budget,
            ) {
                let (ctrl, corners_px) = build_control_grid_33x33(&atlas.module_xy, n);
                return LatticeChartOutcome::Decoded(LatticeChartDecodeHit {
                    addresses: None,
                    sampling,
                    payload: dec,
                    soft_grid: soft,
                    module_xy: atlas.module_xy.clone(),
                    stage_tag: if erase {
                        "chart-visibility-erasure"
                    } else if atlas.coupled_fit {
                        "chart-rank1-atlas"
                    } else {
                        "chart-independent-atlas"
                    },
                    corners_px,
                    control_grid_33x33: ctrl,
                    facet_count: atlas.facet_homographies.len(),
                    chart: Some({
                        let mut c = chart_evidence();
                        if let Some(info) = &mut c.surface {
                            info.overlap_erased = erase;
                        }
                        c
                    }),
                });
            }

            progress.next = if erase {
                Proposal::Join
            } else {
                Proposal::Contact
            };
        }
        if !budget.can_afford_us(2000) {
            return Exhausted;
        }
        // Stage 4: Disconnected-Island Meet-in-the-Middle Quotient Syndrome Join when `2..=6` facets/islands exist!
        if atlas.facet_homographies.len() >= 2
            && atlas.facet_homographies.len() <= 6
            && budget.can_afford_us(2_000)
        {
            let base_soft = sample_adaptive_soft_grid(gray, width, height, optical, n, None);
            let n_isl = atlas.facet_homographies.len() - 1; // Keep facet 0 anchored; search relative integer shifts on facets `1..F`!
            let shift_deltas: [(i8, i8); 5] = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)];
            let mut shift_coords = Vec::with_capacity(shift_deltas.len());
            let mut shift_grids: Vec<SoftGrid> = Vec::with_capacity(shift_deltas.len());
            for &(du, dv) in &shift_deltas {
                if !budget.has_time_budget() {
                    return LatticeChartOutcome::Exhausted;
                }
                let mut shifted_xy = Vec::with_capacity(n * n);
                for r in 0..n {
                    for c in 0..n {
                        let fi = usize::from(atlas.module_facet[r * n + c]);
                        let p = atlas
                            .residual
                            .project(
                                &atlas.facet_homographies[fi],
                                [
                                    c as f64 + 0.5 + f64::from(du),
                                    r as f64 + 0.5 + f64::from(dv),
                                ],
                                n,
                            )
                            .unwrap_or([-1., -1.]);
                        shifted_xy.push(p);
                    }
                }
                shift_grids.push(sample_adaptive_soft_grid(
                    gray,
                    width,
                    height,
                    &visible(&shifted_xy),
                    n,
                    None,
                ));
                shift_coords.push(shifted_xy);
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
            let start = budget.elapsed_us();
            let mut j = JoinReport::default();
            let joined = search_quotient_join(
                &j_ctx,
                &chart_seam_mask,
                &islands,
                JoinLimits::default(),
                Some(budget),
                &mut j,
            );
            use qristal_codec::JoinStatus;
            progress.record.join = Some(Box::new(qristal_trace::JoinEvidence {
                elapsed_us: budget.elapsed_us().saturating_sub(start),
                outcome: match j.status {
                    JoinStatus::Incomplete => "incomplete",
                    JoinStatus::Feasible => "feasible",
                    JoinStatus::Inconsistent => "inconsistent",
                },
                verified_payload: joined.is_some(),
                complete: j.search_complete,
                clipped: j.clipped,
                budget_stop: j.budget_stop,
                ledger_stop: j.ledger_stop,
                formats: j.formats,
                combinations: j.combinations,
                key_bits: j.max_key_bits,
                strict: j.strict_matches,
                collisions: j.strict_collisions,
                syntax_checked: j.syntax_checked,
                syntax_rejected: j.syntax_rejected,
                legacy_unretained: j.legacy_unretained,
                legacy_unverified: j.legacy_unverified,
                supports_tested: j.supports_tested,
                supports_pruned: j.supports_pruned,
                probes: j.probes,
                exact: j.exact_matches,
                single: j.one_error_matches,
                higher: j.higher_matches,
                checked: j.checked,
                dropped: j.dropped,
                unverified: j.unverified,
                verified: j.verified,
                work: j.work,
            }));
            if let Some(hit) = joined {
                let mut xy = atlas.module_xy.clone();
                let version = hit.payload.version;
                for (i, point) in xy.iter_mut().enumerate() {
                    let f = usize::from(atlas.module_facet[i]);
                    if f != 0 && !qristal_codec::tables::is_function_module(version, i / n, i % n) {
                        *point = shift_coords[hit.choices[f - 1]][i];
                    }
                }
                let (ctrl, corners_px) = build_control_grid_33x33(&xy, n);
                return LatticeChartOutcome::Decoded(LatticeChartDecodeHit {
                    addresses: None,
                    sampling: SamplingSource::Joined,
                    payload: hit.payload,
                    soft_grid: hit.soft_grid,
                    module_xy: xy,
                    stage_tag: "chart-quotient-join",
                    corners_px,
                    control_grid_33x33: ctrl,
                    facet_count: atlas.facet_homographies.len(),
                    chart: Some(qristal_trace::ChartEvidence {
                        shifts: hit
                            .choices
                            .iter()
                            .map(|&i| {
                                let (u, v) = shift_deltas[i];
                                [u, v]
                            })
                            .collect(),
                        key_bits: hit.stats.quotient_key_bits,
                        retained_joins: hit.stats.matched_joins,
                        verified_joins: hit.stats.verified_joins,
                        ..{
                            let mut c = chart_evidence();
                            if let Some(info) = &mut c.surface {
                                info.overlap_erased = atlas.surface.invisible != 0;
                            }
                            c
                        }
                    }),
                });
            }
        }

        progress.next = Proposal::Done;
        // Stage 5: Hand off smooth sub-module residual (`0.18..1.6` mod) directly to `SurfaceFieldSolver` PDE!
        if atlas.surface.invalid_cells == 0
            && (atlas.surface.invisible == 0 || !atlas.coupled_fit)
            && atlas.rms_residual_mod >= 0.16
            && atlas.rms_residual_mod <= 1.8
        {
            let (ctrl, corners_px) = build_control_grid_33x33(&atlas.module_xy, n);
            return LatticeChartOutcome::SeedPde(LatticeChartSeedForPde {
                chart: chart_evidence(),
                coupling: atlas.tangent.clone().map(|tangent| joint::Coupling {
                    n,
                    faces: atlas.module_facet.clone(),
                    tangent,
                }),
                qr_size: n,
                control_grid_33x33: ctrl,
                corners_px,
                rms_residual_mod: atlas.rms_residual_mod,
            });
        }
    }

    progress.next = Proposal::Done;
    LatticeChartOutcome::Exhausted
}

#[cfg(test)]
mod tests {
    use crate::{DecodeConfig, VisionEngine};
    use qristal_codec::{encode_str, EcLevel, EncodeOptions};
    use qristal_hal::ImageView;

    fn render_address_fixture(
        text: &str,
        version: u8,
        mask: u8,
    ) -> (usize, usize, Vec<u8>, Vec<[f64; 2]>) {
        let qr = encode_str(
            text,
            EncodeOptions {
                version: qristal_codec::Version::new(version),
                ec_level: EcLevel::M,
                mask: Some(mask),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = qr.size;
        let side = (n + 8) * 6;
        let mut image = vec![245; side * side];
        let mut xy = Vec::new();
        for r in 0..n {
            for c in 0..n {
                xy.push([((c + 4) * 6 + 3) as f64, ((r + 4) * 6 + 3) as f64]);
                if qr.modules[r * n + c] != 0 {
                    for y in (r + 4) * 6..(r + 5) * 6 {
                        image[y * side + (c + 4) * 6..y * side + (c + 5) * 6].fill(10);
                    }
                }
            }
        }
        (n, side, image, xy)
    }

    #[test]
    fn verified_registration_resamples_the_original_in_both_orders() {
        use super::{
            edge_fit::{self, Input},
            sample_adaptive_soft_grid,
        };
        use qristal_codec::{decode_soft_grid_with_context, ModuleOpticalContext};
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};
        use qristal_trace::SamplingSource;
        for transpose in [false, true] {
            let (n, w, mut image, truth) = render_address_fixture("optical evidence", 4, 3);
            if transpose {
                for y in 0..w {
                    for x in 0..y {
                        image.swap(x * w + y, y * w + x);
                    }
                }
            }
            // A spatially bad but correctable read of a data corner.
            let mut xy = truth.clone();
            for r in n - 6..n {
                for c in n - 6..n {
                    xy[r * n + c] = [4., 4.];
                }
            }
            let grid = sample_adaptive_soft_grid(&image, w, w, &xy, n, None);
            let payload = decode_soft_grid_with_context(
                &ModuleOpticalContext::with_ledger(&grid, None),
                false,
            )
            .expect("pilot must verify without the registration template");
            assert_eq!(payload.transposed, transpose);
            let input = || Input {
                projective: false,
                payload: &payload,
                soft_grid: &grid,
                module_xy: &xy,
                sampling: SamplingSource::Adaptive,
            };
            let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
            let mut review = edge_fit::Review::default();
            let fit = edge_fit::register(&image, w, w, input(), &budget, &mut review).unwrap();
            assert_eq!(review, edge_fit::Review::Assessed);
            assert_eq!(
                edge_fit::register(&image, w, w, input(), &budget, &mut review).err(),
                Some(edge_fit::FitStop::AlreadyAssessed)
            );
            assert!(fit.before > fit.after);
            assert_eq!(budget.evaluations(), 1);
            assert_eq!(fit.payload.data_codewords, payload.data_codewords);
            assert_eq!(fit.payload.transposed, transpose);
            for (center, reference) in fit.centers.iter().zip(&truth) {
                for k in 0..2 {
                    assert!((center[k] - (reference[k] - 0.5)).abs() < 0.15);
                }
            }
            let actual = sample_adaptive_soft_grid(&image, w, w, &fit.centers, n, None);
            assert_eq!(actual.llr, fit.read.llr);
            // A complete optical measurement with no usable gradients
            // must differ from either kind of pre-measurement refusal.
            let flat = vec![120; w * w];
            let mut rejected = edge_fit::Review::default();
            assert_eq!(
                edge_fit::register(&flat, w, w, input(), &budget, &mut rejected).err(),
                Some(edge_fit::FitStop::SparseEdges)
            );
            assert_eq!(rejected, edge_fit::Review::Assessed);
            let low = BudgetPolicy {
                max_hypothesis_evaluations: 1,
                ..BudgetPolicy::realtime_42ms()
            };
            let limited = BudgetTracker::new(&FixedClock(0), low);
            let mut pending = edge_fit::Review::default();
            assert_eq!(
                edge_fit::register(&image, w, w, input(), &limited, &mut pending).err(),
                Some(edge_fit::FitStop::EvaluationLimit)
            );
            assert_eq!(pending, edge_fit::Review::Pending);
            assert_eq!(limited.evaluations(), 0);
            let expired = budget.reserving(budget.remaining_us());
            assert_eq!(
                edge_fit::register(&image, w, w, input(), &expired, &mut pending).err(),
                Some(edge_fit::FitStop::AdmissionTime)
            );
            assert_eq!(pending, edge_fit::Review::Pending);
            assert_eq!(budget.evaluations(), 1);
        }
    }

    #[test]
    fn moving_grid_uses_current_structure_and_resolves_two_exposures_on_either_axis() {
        use crate::motion::{register_finders, resolve_exposure};
        use qristal_codec::{decode_soft_grid_with_context, ModuleOpticalContext};
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};
        let (n, w, original, xy) = render_address_fixture("new symbol", 4, 3);
        let flat = vec![230; w * w];
        for (dx, dy) in [(18, 0), (0, -18)] {
            let clock = FixedClock(0);
            let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
            let predicted: Vec<_> = xy
                .iter()
                .map(|&[x, y]| [x - dx as f64, y - dy as f64])
                .collect();
            assert!(register_finders(&flat, (w, w), &predicted, n, 6., &budget).is_none());
            let [u, v] = register_finders(&original, (w, w), &predicted, n, 6., &budget).unwrap();
            // Uniform six-pixel squares give a plateau of equal translations.
            // Require an interior sample on both axes and use it below.
            assert!(
                (u - dx).abs() < 3 && (v - dy).abs() < 3,
                "delta {u},{v} vs {dx},{dy}"
            );
            let observed: Vec<_> = predicted
                .iter()
                .map(|p| [p[0] + u as f64, p[1] + v as f64])
                .collect();
            let stride = if dx == 0 { w } else { 1 };
            let mut image = flat.clone();
            for (i, dst) in image
                .iter_mut()
                .enumerate()
                .skip(3 * stride)
                .take(w * w - 6 * stride)
            {
                let light = |j: usize| usize::from(original[j] > 128);
                *dst = [8, 175, 230][light(i - 3 * stride) + light(i + 3 * stride)];
            }
            let mut candidates =
                resolve_exposure(&image, (w, w), &observed, n, [u, v], &budget).unwrap();
            assert!((1..=4).contains(&candidates.len()));
            let (winner, verified) = super::verify_exposures(&candidates, &budget).unwrap();
            assert_eq!(verified.raw_bytes, b"new symbol");
            let grid = candidates.swap_remove(winner).grid;
            let ctx = ModuleOpticalContext::with_ledger(&grid, Some(budget.verification_ledger()));
            let got = decode_soft_grid_with_context(&ctx, true).unwrap();
            assert_eq!(got.raw_bytes, b"new symbol");
            assert!(resolve_exposure(&flat, (w, w), &xy, n, [dx, dy], &budget).is_none());
            let cancel = core::sync::atomic::AtomicBool::new(true);
            let abort =
                BudgetTracker::with_abort(&clock, BudgetPolicy::realtime_42ms(), Some(&cancel));
            assert!(resolve_exposure(&image, (w, w), &xy, n, [dx, dy], &abort).is_none());
        }
    }

    #[test]
    fn exhausted_rough_read_advances_to_relaxed_and_samples_the_next_frame() {
        use super::{advance_chart, ChartProgress, LatticeChartOutcome, Proposal};
        use crate::lattice_transport::{FinderAnchorRings, LatticeTransportState};
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};
        let (n, w, image, _) = render_address_fixture("fresh frame", 1, 2);
        let address: Vec<_> = (0..=(n as i32))
            .flat_map(|y| (0..=(n as i32)).map(move |x| [x, y]))
            .collect();
        let to_px = |p: [i32; 2]| p.map(|x| f64::from(x + 4) * 6.);
        let mut edges = vec![(0, 2, 1, 0, 1)];
        for j in 1..address.len() {
            if j % (n + 1) > 0 {
                edges.push((j - 1, j, 1, 0, 20));
            }
            if j > n {
                edges.push((j - n - 1, j, 0, 1, 20));
            }
        }
        let state = LatticeTransportState {
            rough_n: n,
            pitch_px: 6.,
            tl_center: [45., 45.],
            basis: [6., 0., 0., 6.],
            finder_rings: vec![FinderAnchorRings {
                role: 0,
                rings: core::array::from_fn(|i| {
                    let a = i as i32;
                    let b = 7 - a;
                    [[a, a], [b, a], [b, b], [a, b]].map(to_px)
                }),
            }],
            pts: address.iter().copied().map(to_px).collect(),
            z_norm: address.iter().map(|p| p.map(f64::from)).collect(),
            local_frames: vec![[1., 0., 0., 1.]; address.len()],
            component: vec![0; address.len()],
            tree_addresses: address,
            edges,
            tree_conflicts: 1,
        };
        let mut job = ChartProgress::default();
        let mut short = BudgetPolicy::realtime_42ms();
        short.deadline_us = 1000;
        let budget = BudgetTracker::new(&FixedClock(0), short);
        let blank = vec![128; w * w];
        assert!(matches!(
            advance_chart(&blank, w, w, &state, &budget, &mut job),
            LatticeChartOutcome::Exhausted
        ));
        assert_eq!(job.next, Proposal::Relaxed);
        assert!(job.resumable() && job.geometry.is_some());
        let full = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let LatticeChartOutcome::Decoded(hit) =
            advance_chart(&image, w, w, &state, &full, &mut job)
        else {
            panic!("resumed proposal did not decode");
        };
        assert_eq!(hit.stage_tag, "lattice-relaxed");
        assert_eq!(hit.payload.raw_bytes, b"fresh frame");
        let verify_fresh = |policy, expected_stage: &str| {
            let mut calibrated = ChartProgress::with_policy(policy);
            let first = BudgetTracker::new(&FixedClock(0), short);
            assert!(matches!(
                advance_chart(&blank, w, w, &state, &first, &mut calibrated),
                LatticeChartOutcome::Exhausted
            ));
            assert_eq!(calibrated.next, Proposal::Calibrated);
            let b = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
            let LatticeChartOutcome::Decoded(result) =
                advance_chart(&image, w, w, &state, &b, &mut calibrated)
            else {
                panic!("calibration did not read fresh samples")
            };
            assert_eq!(result.payload.raw_bytes, b"fresh frame");
            assert_eq!(result.stage_tag, expected_stage);
            assert!(calibrated.relaxed.is_none() && calibrated.tv.is_none());
        };
        verify_fresh(crate::LatticePolicy::Analytic, "lattice-analytic");
        #[cfg(feature = "learned-lattice")]
        verify_fresh(crate::LatticePolicy::Learned, "lattice-learned");
        let mut stalled = ChartProgress::default();
        let mut expired = short;
        expired.deadline_us = 0;
        for _ in 0..8 {
            let b = BudgetTracker::new(&FixedClock(0), expired);
            let _ = advance_chart(&blank, w, w, &state, &b, &mut stalled);
        }
        assert!(!stalled.resumable());
    }

    #[test]
    fn two_selected_intensities_match_the_complete_sort() {
        use super::{exact_prefix, optical_range, INVALID_LUMA};
        let mut state = 23u32;
        for count in (0..34).chain((1..=40).map(|v: usize| (17 + 4 * v).pow(2))) {
            for range in [1, 2, 256, 65536] {
                let mut data: Vec<f32> = (0..count)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((state >> 8) % range) as f32 / 256.
                    })
                    .collect();
                let pair = optical_range(&mut data);
                data.sort_unstable_by(f32::total_cmp);
                let reference = if count < 16 {
                    (40., 215.)
                } else {
                    (data[count * 15 / 100], data[count * 85 / 100])
                };
                assert_eq!(pair, reference);
            }
        }
        assert!(exact_prefix(&[INVALID_LUMA, 0., 1. / 64., 255.125]));
        assert!(!exact_prefix(&[0.0001]));
        assert!(!exact_prefix(&[f32::NAN]));
    }

    #[test]
    fn faint_interpolants_force_safe_integral_image_replay() {
        use super::LatticeRead;
        let (n, w, mut image, mut xy) = render_address_fixture("faint", 4, 3);
        image[w + 1] = 0;
        image[w + 2] = 1;
        xy[0] = [1.001, 1.];
        let mut next = xy.clone();
        next[n * n - 1] = [1., 1.];
        let read = LatticeRead::sample(&image, w, w, &xy, n);
        let patched = read.patch(&image, w, w, &xy, &next).unwrap();
        let direct = LatticeRead::sample(&image, w, w, &next, n);
        assert_eq!(patched.adaptive.llr, direct.adaptive.llr);
        assert_eq!(patched.affected, n * n);
    }

    #[test]
    fn selective_read_is_identical_to_full_read_including_threshold_changes() {
        use super::{global_from_samples, LatticeRead};
        let (n, w, image, xy) = render_address_fixture("local halo", 4, 3);
        for broad in [false, true] {
            let mut next = xy.clone();
            if broad {
                // Alter a global percentile, including cells outside every halo.
                for p in &mut next[..n * 24] {
                    *p = [1., 1.];
                }
            } else {
                next[n * 10 + 12] = [-7.0, 0.0];
                next[n * 10 + 13] = [31.45, 42.07];
            }
            let read = LatticeRead::sample(&image, w, w, &xy, n);
            assert!(read.patch(&image, w, w, &xy, &xy).is_none());
            let full = LatticeRead::sample(&image, w, w, &next, n);
            assert_eq!(full.levels != read.levels, broad);
            // Poison an unchanged far corner. The patch must use its stored
            // observation, even if global thresholds require refreshing LLRs.
            let mut poisoned = image.clone();
            let [x, y] = xy[n * n - 1];
            poisoned[y as usize * w + x as usize] ^= 255;
            let local = read.patch(&poisoned, w, w, &xy, &next).unwrap();
            assert_eq!(local.raw, full.raw);
            assert_eq!(local.nearest, full.nearest);
            assert_eq!(local.adaptive.llr, full.adaptive.llr);
            assert_eq!(
                global_from_samples(&local.nearest, n, None).llr,
                global_from_samples(&full.nearest, n, None).llr
            );
        }
    }
    #[test]
    fn tracked_seed_rechecks_a_translated_symbol_and_replacement() {
        use qristal_hal::FixedClock;
        let (_, w, original, _) = render_address_fixture("original", 4, 3);
        let (_, _, replacement, _) = render_address_fixture("replaced", 4, 3);
        let mut shifted = vec![245; w * w];
        for (source, target) in original.chunks_exact(w).zip(shifted.chunks_exact_mut(w)) {
            target[9..].copy_from_slice(&source[..w - 9]);
        }
        let mut engine = VisionEngine::new();
        let config = DecodeConfig::realtime_42ms();
        let mut read = |image: &[u8]| {
            engine
                .decode(
                    ImageView::gray8(image, w, w).unwrap(),
                    &config,
                    &FixedClock(0),
                )
                .symbols
        };
        assert_eq!(read(&original)[0].payload.raw_bytes, b"original");
        let tracked = read(&shifted);
        assert_eq!(tracked[0].channel, "lattice-remeasured");
        assert_eq!(tracked[0].payload.raw_bytes, b"original");
        assert_eq!(read(&replacement)[0].payload.raw_bytes, b"replaced");
        assert!(read(&vec![245; w * w]).is_empty());
    }

    #[test]
    fn measured_addresses_never_replay_an_old_payload() {
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};
        let (n, side, first, xy) = render_address_fixture("previous", 4, 3);
        let (_, _, mut second, _) = render_address_fixture("replaced", 4, 3);
        for (image, text) in [(&first, "previous"), (&second, "replaced")] {
            let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
            let hit =
                super::read_measured_lattice(image, side, side, xy.clone(), n, &budget).unwrap();
            assert_eq!(hit.payload.raw_bytes, text.as_bytes());
        }
        second.fill(245);
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        assert!(super::read_measured_lattice(&second, side, side, xy, n, &budget).is_none());
    }

    #[test]
    fn measured_interpolation_support_contains_every_effective_corner() {
        let n = 21;
        let mut z = Vec::new();
        let mut p = Vec::new();
        for r in 2..n - 2 {
            for c in 1..n - 3 {
                if (c + 2 * r) % 7 > 2 && (c + r) % 11 != 0 {
                    continue;
                }
                z.push([c as i32, r as i32]);
                p.push([4.25 * c as f64 - 2.5 * r as f64, 3.3 * r as f64]);
            }
        }
        let mut dependencies = Vec::new();
        let mesh =
            super::interpolate_with_dependencies(&z, &p, n, None, Some(&mut dependencies)).unwrap();
        assert_eq!(mesh, super::interpolate_lattice_mesh(&z, &p, n).unwrap());
        assert_eq!(dependencies.len(), n * n);
        for i in (0..z.len()).step_by(4) {
            p[i][0] += 2.;
            let changed = super::interpolate_lattice_mesh(&z, &p, n).unwrap();
            p[i][0] -= 2.;
            let [x, y] = z[i];
            let addr = (x as usize + y as usize * (n + 1)) as u16;
            for (k, d) in dependencies.iter().enumerate() {
                assert!((1..=8).contains(&d.count));
                if (mesh[k][0] - changed[k][0]).abs() > 1e-9 {
                    assert!(d.vertices[..usize::from(d.count)].contains(&addr));
                }
            }
        }
    }

    #[test]
    fn high_confidence_address_slip_is_reread_across_masks() {
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};
        // Both the original signs and the slipped signs have high contrast.
        // The QR itself stays fixed. Only the module addresses move.
        for (v, dx, width) in [(3, 1., 6), (5, -1., 8)] {
            for mask in 0..8 {
                let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
                let text = format!("address displacement {v} {mask}");
                let (n, side, image, mut xy) = render_address_fixture(&text, v, mask);
                let mut corners = Vec::new();
                for r in 0..n {
                    for c in 0..n {
                        corners.push([c as i32, r as i32]);
                        if r >= 10 && c >= n - width {
                            xy[r * n + c][0] += 6. * dx;
                        }
                    }
                }
                assert!(
                    super::try_decode_projected(&image, side, side, &xy, n, None, &budget)
                        .is_none()
                );
                let original = super::LatticeRead::sample(&image, side, side, &xy, n);
                let result = super::remeasure::Reread {
                    #[cfg(feature = "observation-study")]
                    binding: None,
                    gray: &image,
                    width: side,
                    height: side,
                    xy: &xy,
                    corners: &corners,
                    stencils: &[],
                    read: &original,
                }
                .attempt(&budget)
                .unwrap();
                let rev = result.revision.expect("address correction");
                let hit = result.hit;
                let actual = super::LatticeRead::sample(&image, side, side, &hit.module_xy, n);
                assert!(rev.moved > 0 && rev.moved < rev.total);
                assert_eq!(rev.moved, rev.sites.iter().filter(|s| s.moved).count());
                assert!(rev.before_conflicts > 0);
                for row in &rev.rows {
                    let l = qristal_codec::syndrome::Syndrome::from_bytes(&row.lambda).unwrap();
                    assert!(l.dot(
                        qristal_codec::syndrome::Syndrome::from_bytes(&row.syndrome).unwrap()
                    ));
                    for &(_, _, _, m) in &row.support {
                        let i = usize::from(m);
                        let site = rev.sites.iter().find(|s| s.module == m).unwrap();
                        assert_eq!(site.before_xy, xy[i]);
                        assert_eq!(site.before_llr, original.adaptive.llr[i]);
                        assert_eq!(site.after_llr, actual.adaptive.llr[i]);
                        if let Some(t) = site.before_support {
                            let [x, y] = xy[i];
                            assert_eq!(
                                t,
                                [[x.floor(), y.floor()], [x.floor() + 1., y.floor() + 1.]]
                            );
                        }
                    }
                }
                eprintln!(
                    "Revision {v} {mask} {} {} {} {} {} {} {} {} {} {}",
                    rev.total,
                    rev.moved,
                    rev.affected_llr,
                    rev.updated_blocks,
                    rev.rebuilt_bases,
                    rev.before_conflicts,
                    rev.after_conflicts,
                    rev.changed_symbols,
                    rev.levels_changed,
                    rev.same_as_winner
                );
                assert_eq!(hit.stage_tag, "lattice-syndrome-address");
                assert_eq!(hit.payload.raw_bytes, text.as_bytes());
                assert_ne!(hit.module_xy, xy);
                let reread = super::try_decode_projected(
                    &image,
                    side,
                    side,
                    &hit.module_xy,
                    n,
                    None,
                    &budget,
                )
                .unwrap();
                assert_eq!(hit.soft_grid.llr, reread.1.llr);
            }
        }
    }

    #[test]
    fn ranked_alignment_rereads_a_displaced_data_patch() {
        use super::{reobserve_addresses, sample_adaptive_soft_grid};
        use qristal_codec::{decode_soft_grid, Version};
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};
        let qr = encode_str(
            "observed patch",
            EncodeOptions {
                version: Version::new(4),
                ec_level: EcLevel::M,
                mask: Some(6),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = qr.size;
        let side = 6 * (n + 8);
        let mut image = vec![245; side * side];
        let mut points = Vec::new();
        let mut corners = Vec::new();
        let a = usize::from(*qr.version.alignment_centers().last().unwrap());
        for r in 0..n {
            for c in 0..n {
                if qr.modules[r * n + c] != 0 {
                    for y in (r + 4) * 6..(r + 5) * 6 {
                        image[y * side + (c + 4) * 6..y * side + (c + 5) * 6].fill(10);
                    }
                }
                let d = r.abs_diff(a).max(c.abs_diff(a));
                let w = (1. - d.saturating_sub(2) as f64 / 11.).max(0.);
                points.push([((c + 4) * 6 + 3) as f64 + 12. * w, ((r + 4) * 6 + 3) as f64]);
                if d > 12 {
                    corners.push([c as i32, r as i32]);
                }
            }
        }
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        let errors = |g: &qristal_codec::SoftGrid| {
            g.llr
                .iter()
                .zip(&qr.modules)
                .filter(|(l, b)| u8::from(**l < 0.) != **b)
                .count()
        };
        let initial = sample_adaptive_soft_grid(&image, side, side, &points, n, None);
        let corrected = reobserve_addresses(&image, side, side, &points, &corners, n, &budget)
            .unwrap()
            .module_xy;
        assert!((corrected[a * n + a][0] - ((a + 4) * 6 + 3) as f64).abs() < 3.5);
        assert_eq!(corrected[3 * n + 3], points[3 * n + 3]);
        let grid = sample_adaptive_soft_grid(&image, side, side, &corrected, n, None);
        assert!(errors(&grid) < errors(&initial));
        assert_eq!(
            decode_soft_grid(&grid, true).unwrap().raw_bytes,
            b"observed patch"
        );
        // An unsupported one-cell derivative can collapse even when a nearby
        // observed facet still has a usable optical basis.
        points[a * n + a + 1] = points[a * n + a];
        for r in a - 2..=a + 2 {
            for c in a - 6..=a - 2 {
                corners.push([c as i32, r as i32]);
            }
        }
        let recovered = reobserve_addresses(&image, side, side, &points, &corners, n, &budget)
            .unwrap()
            .module_xy;
        let center = ((a + 4) * 6 + 3) as f64;
        assert!((recovered[a * n + a][0] - center).hypot(recovered[a * n + a][1] - center) < 3.5);
        assert_eq!(
            decode_soft_grid(
                &sample_adaptive_soft_grid(&image, side, side, &recovered, n, None),
                true
            )
            .unwrap()
            .raw_bytes,
            b"observed patch"
        );
    }

    #[cfg(feature = "observation-study")]
    #[test]
    fn observed_patch_preserves_parent_taps_and_reproduces_a_full_read() {
        use crate::study::{Account, AlignmentOrder as Order, Evidence, Settings, Study};
        use core::sync::atomic::AtomicBool;
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};

        let (n, side, image, mut xy) = render_address_fixture("observed patch", 4, 6);
        let a = n - 7;
        let mut corners = Vec::new();
        for (i, p) in xy.iter_mut().enumerate() {
            let d = (i / n).abs_diff(a).max((i % n).abs_diff(a));
            p[0] += 12.0 * (1.0 - d.saturating_sub(2) as f64 / 11.0).max(0.);
            if d > 12 {
                corners.push([(i % n) as i32, (i / n) as i32]);
            }
        }
        let original = super::LatticeRead::sample(&image, side, side, &xy, n);
        let mut baseline = None;
        for policy in [
            Order::Current,
            Order::Price,
            Order::Coverage,
            Order::Rank,
            Order::Binary,
            Order::Symbol,
            Order::Mixed,
            Order::Optical,
            Order::Translation,
            Order::Area,
            Order::Skip,
        ] {
            let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
            let mut logger = Study::new(Settings {
                record: true,
                alignment: policy,
                ..Default::default()
            });
            logger.begin(10);
            let trial = super::remeasure::Reread {
                gray: &image,
                width: side,
                height: side,
                xy: &xy,
                corners: &corners,
                stencils: &[],
                read: &original,
                binding: Some((3, &logger)),
            };
            let result = trial.attempt(&budget);
            let aborted = AtomicBool::new(true);
            let cancelled = BudgetTracker::with_abort(
                &FixedClock(0),
                BudgetPolicy::exhaustive_offline(),
                Some(&aborted),
            );
            assert!(trial.attempt(&cancelled).is_none());
            assert_eq!(cancelled.verification_ledger().trials(), 0);
            let frame = logger.take();
            assert_eq!(frame.omitted, 0);
            let mut choices = 0;
            let mut patches = 0;
            let mut source = 0;
            for ev in frame.events {
                match ev.evidence {
                    Evidence::Parent { graph, sample, .. } => {
                        source += 1;
                        assert_eq!(graph, 3);
                        assert_eq!(sample.centers.len(), n * n);
                        let taps = sample.taps.unwrap();
                        assert_eq!(
                            taps.raw,
                            original.raw.iter().map(|l| l.to_bits()).collect::<Vec<_>>()
                        );
                        assert_eq!(taps.nearest, original.nearest);
                    }
                    Evidence::Choice(c) => {
                        choices += 1;
                        assert_eq!(c.policy, policy);
                        assert_eq!(c.original, Some(a * n + a));
                        assert_eq!(c.selected, (policy != Order::Skip).then_some(a * n + a));
                    }
                    Evidence::Patch(p) => {
                        patches += 1;
                        let coords = p
                            .sample
                            .centers
                            .iter()
                            .map(|pair| pair.map(f64::from_bits))
                            .collect::<Vec<_>>();
                        let full = super::LatticeRead::sample(&image, side, side, &coords, n);
                        let taps = p.sample.taps.unwrap();
                        assert_eq!(p.cells.len(), n * n);
                        for (i, c) in p.cells.iter().enumerate() {
                            let (old, new) = (original.adaptive.llr[i], full.adaptive.llr[i]);
                            assert_eq!(taps.raw[i], full.raw[i].to_bits());
                            assert_eq!(taps.nearest[i], full.nearest[i]);
                            assert_eq!(p.sample.llr[i], new.to_bits());
                            assert_eq!(c.moved, xy[i] != coords[i]);
                            assert_eq!(c.raw, original.raw[i].to_bits() != full.raw[i].to_bits());
                            assert_eq!(c.nearest, original.nearest[i] != full.nearest[i]);
                            assert_eq!(c.llr, old.to_bits() != new.to_bits());
                            assert_eq!(c.sign, (old < 0.) != (new < 0.));
                            assert_eq!(c.weak, (old.abs() < 1.) != (new.abs() < 1.));
                        }
                        assert_eq!(p.levels, [original.levels, full.levels]);
                        for b in p.revisions.unwrap() {
                            assert_eq!(
                                b.parent.shape.unknown_bits + b.newly_unknown,
                                b.observed.shape.unknown_bits + b.released
                            );
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!((source, choices), (1, 1));
            if policy == Order::Skip {
                assert!(result.is_none());
                assert_eq!(patches, 0);
            } else {
                let hit = result.unwrap().hit;
                assert_eq!(hit.payload.raw_bytes, b"observed patch");
                assert_eq!(patches, 1);
                let receipt = (hit.module_xy, hit.soft_grid.llr, Account::read(&budget));
                assert_eq!(baseline.get_or_insert_with(|| receipt.clone()), &receipt);
            }
        }
    }

    #[cfg(feature = "observation-study")]
    #[test]
    fn clipping_preserves_sensor_signs_and_charges_the_existing_order_once() {
        use crate::llr_sampler::conditional::illumination::rail_order;
        use crate::study::{Evidence, RailOrder, Settings, Study};
        use core::sync::atomic::AtomicBool;
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};

        for mask in [0, 3, 7] {
            let (n, side, mut image, xy) = render_address_fixture("read-boundary", 2, mask);
            let mut noisy = Vec::new();
            for byte in
                qristal_codec::tables::zigzag_data_coords(qristal_codec::Version::new(2).unwrap())
                    .chunks_exact(8)
            {
                if let Some(i) = byte
                    .iter()
                    .map(|&(r, c)| r as usize * n + c as usize)
                    .find(|&i| image[xy[i][1] as usize * side + xy[i][0] as usize] == 10)
                {
                    image[xy[i][1] as usize * side + xy[i][0] as usize] = 255;
                    noisy.push(i as u16);
                    if noisy.len() == 14 {
                        break;
                    }
                }
            }
            assert_eq!(noisy.len(), 14);
            let mut read = super::LatticeRead::sample(&image, side, side, &xy, n);
            let idx = noisy[0] as usize;
            // Reproduce a bilinear result just outside the physical endpoint.
            read.raw[idx] = f32::from_bits(255f32.to_bits() + 2);
            let (dark, costs) = rail_order(&read.raw, &read.adaptive).unwrap();
            assert!(!dark);
            assert!(noisy
                .iter()
                .all(|&i| costs[i as usize] == 1 && read.adaptive.llr[i as usize] > 0.));
            for invalid in [-1., 255.5, f32::NAN, f32::INFINITY] {
                let mut bad = read.raw.clone();
                bad[idx] = invalid;
                assert!(rail_order(&bad, &read.adaptive).is_none());
            }
            let mut mirrored = read.adaptive.clone();
            mirrored.llr.iter_mut().for_each(|l| *l = -*l);
            let inv: Vec<_> = read.raw.iter().map(|&y| (255. - y).max(0.)).collect();
            assert_eq!(rail_order(&inv, &mirrored), Some((true, costs.clone())));
            assert!(rail_order(&vec![245.; n * n], &read.adaptive).is_none());

            let mut s = Study::new(Settings {
                record: true,
                rail: RailOrder::BeforeMotion,
                ..Default::default()
            });
            s.begin(1);
            let req = super::remeasure::Reread {
                gray: &image,
                width: side,
                height: side,
                xy: &xy,
                corners: &[],
                stencils: &[],
                read: &read,
                binding: Some((0, &s)),
            };
            let stop = AtomicBool::new(true);
            let abort = BudgetTracker::with_abort(
                &FixedClock(0),
                BudgetPolicy::realtime_42ms(),
                Some(&stop),
            );
            assert!(req.attempt(&abort).is_none());
            assert_eq!(abort.verification_ledger().trials(), 0);
            assert_eq!(abort.evaluations(), 0);
            let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
            budget.verification_ledger().try_admit_trial(0, 40).unwrap();
            let spent = budget.verification_ledger().spent_alpha_q48();
            let result = req.attempt(&budget).unwrap();
            assert_eq!(result.hit.payload.text, "read-boundary");
            assert!(result.revision.is_none());
            assert_eq!(result.hit.module_xy, xy);
            assert_eq!(result.hit.soft_grid.llr, read.adaptive.llr);
            assert_eq!(budget.verification_ledger().trials(), 2);
            assert_eq!(budget.evaluations(), 1);
            assert!(budget.verification_ledger().spent_alpha_q48() > spent);
            let mut count = 0;
            for e in s.take().events {
                if let Evidence::Ordered(o) = e.evidence {
                    count += 1;
                    assert_eq!(o.costs, costs);
                    assert_eq!(o.outcome, "verified");
                    assert_eq!(o.changed.len(), noisy.len());
                    assert!(noisy
                        .iter()
                        .all(|i| o.admitted.contains(i) && o.changed.contains(i)));
                }
            }
            assert_eq!(count, 1);
        }
    }

    #[test]
    fn crossed_crease_rank_and_crease_only_observations() {
        use super::{fit_observed_hinges, hinge_modes, CreaseLine};
        let edge = |p, c, nu, nv| CreaseLine {
            parent_facet: p,
            child_facet: c,
            nu,
            nv,
            c: 0.0,
        };
        let tree = [edge(0, 1, 1., 0.), edge(1, 2, 0., 1.), edge(0, 3, 0., 1.)];
        let extra = [edge(3, 2, 1., 0.)];
        let paths = [vec![], vec![0], vec![0, 1], vec![2]];
        let modes = hinge_modes(&tree, &extra, &paths);
        assert_eq!(3 * (4 - modes.len()), 6);
        assert_eq!(8 + 3 * modes.len(), 14);
        for mode in modes {
            assert!((mode[0] - mode[3]).abs() < 1e-9 && (mode[1] - mode[2]).abs() < 1e-9);
        }
        let sites = [
            [-2., -1.],
            [-1., -2.],
            [-2., -2.],
            [-1., -1.],
            [0., 1.],
            [0., 2.],
            [1., 1.],
            [2., 1.],
        ];
        let paths = [vec![], vec![0]];
        let modes = hinge_modes(&tree[..1], &[], &paths);
        let obs: Vec<_> = (0..8).map(|i| (i, usize::from(i >= 4))).collect();
        let rank = |n| fit_observed_hinges(&modes, &tree[..1], &paths, &obs[..n], &sites, &sites).0;
        assert_eq!((rank(6), rank(7), rank(8)), (8, 10, 11));
    }

    #[test]
    fn mesh_reliability_preserves_affine_charts_and_bits_under_image_similarities() {
        use super::{weight_by_mesh_geometry, SoftGrid};
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        let n = 21;
        let mut points: Vec<_> = (0..n * n)
            .map(|i| {
                let u = (i % n) as f64;
                let v = (i / n) as f64;
                [3.0 * u + 0.25 * v + 23.0, 2.0 * v - u + 70.0]
            })
            .collect();
        let mut grid = SoftGrid {
            size: n,
            llr: (0..n * n)
                .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect(),
        };
        let optical = grid.llr.clone();
        assert!(!weight_by_mesh_geometry(&points, &mut grid, &budget));
        assert_eq!(grid.llr, optical);
        points[10 * n + 9][0] += 13.0;
        let transformed = points
            .iter()
            .map(|p| [300.0 - 2.0 * p[1], 2.0 * p[0] + 9.0])
            .collect::<Vec<_>>();
        let mut second = grid.clone();
        assert!(weight_by_mesh_geometry(&points, &mut grid, &budget));
        assert!(weight_by_mesh_geometry(&transformed, &mut second, &budget));
        assert!(grid.llr.iter().any(|x| x.abs() < 0.5));
        for ((a, b), original) in grid.llr.iter().zip(second.llr).zip(optical) {
            assert!((a - b).abs() < 1e-6 && a.signum() == original && a.abs() <= original.abs());
        }
    }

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

        let clock = crate::reconstruction_clock();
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

#[cfg(test)]
mod ownership_tests {
    use super::*;
    #[test]
    fn reversing_an_edge_does_not_change_facet_penalties() {
        let a = CreaseLine {
            nu: 1.,
            nv: 0.,
            c: -7.,
            parent_facet: 0,
            child_facet: 1,
        };
        let b = CreaseLine {
            nu: -1.,
            nv: 0.,
            c: 7.,
            parent_facet: 1,
            child_facet: 0,
        };
        for fi in 0..3 {
            for u in 0..21 {
                assert_eq!(
                    a.outside_penalty(fi, u as f64, 4.),
                    b.outside_penalty(fi, u as f64, 4.)
                );
            }
        }
        assert_eq!(a.outside_penalty(2, 19., 4.), 0.);
        assert!(a.outside_penalty(0, 19., 4.) > 0.);
        assert_eq!(a.outside_penalty(1, 19., 4.), 0.);
    }
}

#[cfg(feature = "learned-lattice")]
mod pursuit;
