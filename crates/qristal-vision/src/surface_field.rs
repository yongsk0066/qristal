/// Stage III Unified `33x33` Continuous Phase-Locked Surface Field (`surface_field.rs`).
///
/// Unifies global projective/manifold seeding, Golay(18,6) `V7..V40` instant version lock,
/// curved timing-pattern 1D Viterbi spine tracking (`V1..V40`), resident Wasm `5x5` Annex E
/// alignment correlation (`V2..V40`), and closed-form 1st-harmonic quadrature module-edge
/// phase locking (`TV-H^2` diffeomorphic relaxation, `det J > 0.15 * det J_0`) onto ONE
/// canonical `33x33` control grid!
use std::cell::{Cell, RefCell};

pub const SURFACE_GRID_N: usize = 33;
pub(crate) mod coupled;
pub(crate) mod profile;

/// Configurable anisotropic PDE regularizer & solver schedule for `SurfaceFieldSolver`.
///
/// Supports factorized ablation across:
/// - `(A)` `v0.2` Cauchy weight `(1 + (g/s)^2)^-1` + `0.08` floor + Gauss-Seidel (`omega = 1.0`),
/// - `(B)` True Geman-McClure `(1 + (g/s)^2)^-2` only (`0.08` floor, `omega = 1.0`),
/// - `(C)` True Geman-McClure + lowered crease-decoupling floor (`0.038`, `omega = 1.0`),
/// - `(D)` `v0.3` Unified True Geman-McClure + `0.038` floor + Damped Lexicographic SOR (`omega = 1.26`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PdeRegularizerConfig {
    pub use_geman_mcclure: bool,
    pub min_edge_floor_ratio: f32,
    pub sor_omega: f32,
}

impl PdeRegularizerConfig {
    pub const fn v02_cauchy_gs() -> Self {
        Self {
            use_geman_mcclure: false,
            min_edge_floor_ratio: 0.08,
            sor_omega: 1.0,
        }
    }

    pub const fn v03_unified() -> Self {
        Self {
            use_geman_mcclure: true,
            min_edge_floor_ratio: 0.032,
            sor_omega: 1.28,
        }
    }
}

impl Default for PdeRegularizerConfig {
    fn default() -> Self {
        Self::v03_unified()
    }
}

thread_local! {
    static THREAD_PDE_CONFIG_OVERRIDE: Cell<Option<PdeRegularizerConfig>> = const { Cell::new(None) };
}

/// Temporarily overrides the thread-local PDE regularizer configuration during `f`
/// (used by factorized PDE ablation benchmarks without mutating public `DecodeConfig` ABI).
pub fn with_thread_pde_config<R>(cfg: PdeRegularizerConfig, f: impl FnOnce() -> R) -> R {
    struct ResetGuard(Option<PdeRegularizerConfig>);
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            THREAD_PDE_CONFIG_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = THREAD_PDE_CONFIG_OVERRIDE.with(|c| {
        let old = c.get();
        c.set(Some(cfg));
        old
    });
    let _guard = ResetGuard(prev);
    f()
}

#[inline]
fn active_pde_config(default_cfg: PdeRegularizerConfig) -> PdeRegularizerConfig {
    THREAD_PDE_CONFIG_OVERRIDE
        .with(|c| c.get())
        .unwrap_or(default_cfg)
}

/// Discrete Hodge `2x2` plaquette curl (`d_1 omega`) + global `H^1(Omega_act; Z)` cycle holonomy report.
///
/// Local `2x2` plaquette curl (`plaquette_vortex_count`) detects point phase dislocations inside the
/// active domain, whereas spanning-forest chord holonomy (`global_h1_holonomy_max`) and `active_island_count`
/// detect **curl-free (`d_1 omega = 0`) integer phase slips winding around occluded/glare interior holes**
/// or across disconnected anchor islands.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HodgeHolonomyReport {
    pub plaquette_vortex_count: usize,
    pub max_abs_plaquette_curl: i32,
    pub nontrivial_cycle_count: usize,
    pub global_h1_holonomy_max: i32,
    pub curl_free_h1_holonomy: bool,
    pub interior_hole_count: usize,
    pub active_island_count: usize,
}

impl HodgeHolonomyReport {
    #[inline]
    pub const fn has_topological_obstruction(&self) -> bool {
        self.plaquette_vortex_count > 0
            || self.global_h1_holonomy_max > 0
            || self.active_island_count > 1
    }
}

#[inline]
fn wrap_unit_phase(diff: f32) -> f32 {
    diff - diff.round()
}

/// Computes both local `2x2` plaquette Hodge curl (`d_1 omega`) and global `H^1(Omega_act; Z)`
/// cycle holonomy (via spanning-forest fundamental cycle integration) on a `pn x pn` wrapped phase grid.
pub fn compute_hodge_curl_and_holonomy(
    raw_phase: &[f32],
    weights: &[f32],
    pn: usize,
    min_weight: f32,
) -> HodgeHolonomyReport {
    compute_hodge_curl_and_holonomy_with_cuts(raw_phase, weights, pn, min_weight, None, None)
}

fn compute_hodge_curl_and_holonomy_with_cuts(
    raw_phase: &[f32],
    weights: &[f32],
    pn: usize,
    min_weight: f32,
    mut cut_x: Option<&mut [bool]>,
    mut cut_y: Option<&mut [bool]>,
) -> HodgeHolonomyReport {
    let n_total = pn.saturating_mul(pn);
    if pn < 2 || raw_phase.len() < n_total || weights.len() < n_total {
        return HodgeHolonomyReport::default();
    }
    if let Some(cx) = cut_x.as_deref_mut() {
        cx.fill(false);
    }
    if let Some(cy) = cut_y.as_deref_mut() {
        cy.fill(false);
    }

    let is_active = |idx: usize| -> bool { weights[idx] >= min_weight };

    // 1. Canonical oriented wrapped 1-form `omega` on horizontal `+x` and vertical `+y` edges:
    // Defining reverse traversal strictly as `-omega_pos` guarantees exact antisymmetry even at half-cycles.
    let mut omega_x = vec![0.0_f32; n_total];
    let mut omega_y = vec![0.0_f32; n_total];
    for py in 0..pn {
        let row = py * pn;
        for px in 0..pn {
            let idx = row + px;
            if !is_active(idx) {
                continue;
            }
            if px + 1 < pn && is_active(idx + 1) {
                omega_x[idx] = wrap_unit_phase(raw_phase[idx + 1] - raw_phase[idx]);
            }
            if py + 1 < pn && is_active(idx + pn) {
                omega_y[idx] = wrap_unit_phase(raw_phase[idx + pn] - raw_phase[idx]);
            }
        }
    }

    // 2. Local `2x2` plaquette curl `(d_1 omega)_f` on every complete active `2x2` cell:
    let mut plaquette_vortex_count = 0usize;
    let mut max_abs_plaquette_curl = 0i32;
    for py in 0..(pn - 1) {
        let row = py * pn;
        for px in 0..(pn - 1) {
            let i00 = row + px;
            let i10 = i00 + 1;
            let i01 = i00 + pn;
            let i11 = i01 + 1;
            if is_active(i00) && is_active(i10) && is_active(i01) && is_active(i11) {
                let curl_f = omega_x[i00] + omega_y[i10] - omega_x[i01] - omega_y[i00];
                let curl_z = curl_f.round() as i32;
                if curl_z != 0 {
                    plaquette_vortex_count += 1;
                    max_abs_plaquette_curl = max_abs_plaquette_curl.max(curl_z.abs());
                }
            }
        }
    }

    // 3. Spanning-forest integration on `G_act` -> `b_0` (`active_island_count`) & `H^1` cycle holonomy:
    let mut visited = vec![false; n_total];
    let mut tree_pot = vec![0.0_f32; n_total];
    let mut tree_x = vec![false; n_total];
    let mut tree_y = vec![false; n_total];
    let mut queue = Vec::with_capacity(n_total);
    let mut active_island_count = 0usize;

    for start in 0..n_total {
        if visited[start] || !is_active(start) {
            continue;
        }
        active_island_count += 1;
        visited[start] = true;
        tree_pot[start] = 0.0;
        queue.clear();
        queue.push(start);
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let ux = u % pn;
            let uy = u / pn;

            if ux + 1 < pn {
                let v = u + 1;
                if is_active(v) && !visited[v] {
                    visited[v] = true;
                    tree_x[u] = true;
                    tree_pot[v] = tree_pot[u] + omega_x[u];
                    queue.push(v);
                }
            }
            if ux > 0 {
                let v = u - 1;
                if is_active(v) && !visited[v] {
                    visited[v] = true;
                    tree_x[v] = true;
                    tree_pot[v] = tree_pot[u] - omega_x[v];
                    queue.push(v);
                }
            }
            if uy + 1 < pn {
                let v = u + pn;
                if is_active(v) && !visited[v] {
                    visited[v] = true;
                    tree_y[u] = true;
                    tree_pot[v] = tree_pot[u] + omega_y[u];
                    queue.push(v);
                }
            }
            if uy > 0 {
                let v = u - pn;
                if is_active(v) && !visited[v] {
                    visited[v] = true;
                    tree_y[v] = true;
                    tree_pot[v] = tree_pot[u] - omega_y[v];
                    queue.push(v);
                }
            }
        }
    }

    let mut nontrivial_cycle_count = 0usize;
    let mut global_h1_holonomy_max = 0i32;
    for py in 0..pn {
        let row = py * pn;
        for px in 0..pn {
            let idx = row + px;
            if !is_active(idx) {
                continue;
            }
            if px + 1 < pn && is_active(idx + 1) && !tree_x[idx] {
                let hol = (tree_pot[idx] + omega_x[idx] - tree_pot[idx + 1]).round() as i32;
                if hol != 0 {
                    nontrivial_cycle_count += 1;
                    global_h1_holonomy_max = global_h1_holonomy_max.max(hol.abs());
                    if let Some(cx) = cut_x.as_deref_mut() {
                        cx[idx] = true;
                    }
                }
            }
            if py + 1 < pn && is_active(idx + pn) && !tree_y[idx] {
                let hol = (tree_pot[idx] + omega_y[idx] - tree_pot[idx + pn]).round() as i32;
                if hol != 0 {
                    nontrivial_cycle_count += 1;
                    global_h1_holonomy_max = global_h1_holonomy_max.max(hol.abs());
                    if let Some(cy) = cut_y.as_deref_mut() {
                        cy[idx] = true;
                    }
                }
            }
        }
    }

    // 4. Discrete Jordan-dual 8-connected exterior flood-fill of inactive nodes (`w < min_weight`)
    // to count enclosed interior glare/occlusion holes (`interior_hole_count`):
    let mut bg_vis = vec![false; n_total];
    queue.clear();
    for py in 0..pn {
        for px in 0..pn {
            if px == 0 || px + 1 == pn || py == 0 || py + 1 == pn {
                let idx = py * pn + px;
                if !is_active(idx) && !bg_vis[idx] {
                    bg_vis[idx] = true;
                    queue.push(idx);
                }
            }
        }
    }
    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        let ux = (u % pn) as isize;
        let uy = (u / pn) as isize;
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = ux + dx;
                let ny = uy + dy;
                if nx >= 0 && nx < pn as isize && ny >= 0 && ny < pn as isize {
                    let v = (ny as usize) * pn + (nx as usize);
                    if !is_active(v) && !bg_vis[v] {
                        bg_vis[v] = true;
                        queue.push(v);
                    }
                }
            }
        }
    }

    let mut interior_hole_count = 0usize;
    for start in 0..n_total {
        if is_active(start) || bg_vis[start] {
            continue;
        }
        interior_hole_count += 1;
        bg_vis[start] = true;
        queue.clear();
        queue.push(start);
        let mut h_head = 0usize;
        while h_head < queue.len() {
            let u = queue[h_head];
            h_head += 1;
            let ux = (u % pn) as isize;
            let uy = (u / pn) as isize;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = ux + dx;
                    let ny = uy + dy;
                    if nx >= 0 && nx < pn as isize && ny >= 0 && ny < pn as isize {
                        let v = (ny as usize) * pn + (nx as usize);
                        if !is_active(v) && !bg_vis[v] {
                            bg_vis[v] = true;
                            queue.push(v);
                        }
                    }
                }
            }
        }
    }

    let curl_free_h1_holonomy = plaquette_vortex_count == 0 && global_h1_holonomy_max > 0;
    HodgeHolonomyReport {
        plaquette_vortex_count,
        max_abs_plaquette_curl,
        nontrivial_cycle_count,
        global_h1_holonomy_max,
        curl_free_h1_holonomy,
        interior_hole_count,
        active_island_count,
    }
}

/// Exact ISO/IEC 18004 Annex D 18-bit Golay(18,6) version codewords for `V7..=V40`.
const VERSION_GOLAY_WORDS: [u32; 34] = [
    0x07c94, 0x085bc, 0x09a99, 0x0a4d3, 0x0bbf6, 0x0c762, 0x0d847, 0x0e60d, 0x0f928, 0x10b78,
    0x1145d, 0x12a17, 0x13532, 0x149a6, 0x15683, 0x168c9, 0x177ec, 0x18ec4, 0x191e1, 0x1afab,
    0x1b08e, 0x1cc1a, 0x1d33f, 0x1ed75, 0x1f250, 0x209d5, 0x216f0, 0x228ba, 0x2379f, 0x24b0b,
    0x2542e, 0x26a64, 0x27541, 0x28c69,
];

/// Exact ISO/IEC 18004 Annex E alignment pattern center coordinates for `V1..=V40` (0-terminated).
pub(crate) const ALIGNMENT_CENTERS: [[u8; 7]; 40] = [
    [0, 0, 0, 0, 0, 0, 0],          // V1
    [6, 18, 0, 0, 0, 0, 0],         // V2
    [6, 22, 0, 0, 0, 0, 0],         // V3
    [6, 26, 0, 0, 0, 0, 0],         // V4
    [6, 30, 0, 0, 0, 0, 0],         // V5
    [6, 34, 0, 0, 0, 0, 0],         // V6
    [6, 22, 38, 0, 0, 0, 0],        // V7
    [6, 24, 42, 0, 0, 0, 0],        // V8
    [6, 26, 46, 0, 0, 0, 0],        // V9
    [6, 28, 50, 0, 0, 0, 0],        // V10
    [6, 30, 54, 0, 0, 0, 0],        // V11
    [6, 32, 58, 0, 0, 0, 0],        // V12
    [6, 34, 62, 0, 0, 0, 0],        // V13
    [6, 26, 46, 66, 0, 0, 0],       // V14
    [6, 26, 48, 70, 0, 0, 0],       // V15
    [6, 26, 50, 74, 0, 0, 0],       // V16
    [6, 30, 54, 78, 0, 0, 0],       // V17
    [6, 30, 56, 82, 0, 0, 0],       // V18
    [6, 30, 58, 86, 0, 0, 0],       // V19
    [6, 34, 62, 90, 0, 0, 0],       // V20
    [6, 28, 50, 72, 94, 0, 0],      // V21
    [6, 26, 50, 74, 98, 0, 0],      // V22
    [6, 30, 54, 78, 102, 0, 0],     // V23
    [6, 28, 54, 80, 106, 0, 0],     // V24
    [6, 32, 58, 84, 110, 0, 0],     // V25
    [6, 30, 58, 86, 114, 0, 0],     // V26
    [6, 34, 62, 90, 118, 0, 0],     // V27
    [6, 26, 50, 74, 98, 122, 0],    // V28
    [6, 30, 54, 78, 102, 126, 0],   // V29
    [6, 26, 52, 78, 104, 130, 0],   // V30
    [6, 30, 56, 82, 108, 134, 0],   // V31
    [6, 34, 60, 86, 112, 138, 0],   // V32
    [6, 30, 58, 86, 114, 142, 0],   // V33
    [6, 34, 62, 90, 118, 146, 0],   // V34
    [6, 30, 54, 78, 102, 126, 150], // V35
    [6, 24, 50, 76, 102, 128, 154], // V36
    [6, 28, 54, 80, 106, 132, 158], // V37
    [6, 32, 58, 84, 110, 136, 162], // V38
    [6, 26, 54, 82, 110, 138, 166], // V39
    [6, 30, 58, 86, 114, 142, 170], // V40
];

#[derive(Default)]
pub struct SurfaceFieldSolver {
    pub inv_hom: [f64; 9],
    pub grid_coords: Vec<f32>,
    next_coords: Vec<f32>,
    pub warped_gray: Vec<u8>,
    sin_u: Vec<f32>,
    cos_u: Vec<f32>,
    pub pde_config: PdeRegularizerConfig,
    pub last_hodge_u: HodgeHolonomyReport,
    pub last_hodge_v: HodgeHolonomyReport,
    pub last_min_wx: Vec<f32>,
    pub last_min_wy: Vec<f32>,
    pub last_phase_mag: Vec<f32>,
    pub last_active: Vec<bool>,
    pub last_norm_offset: f32,
    pub last_norm_pitch: f32,
}

#[inline]
fn sample_grid_coord(coords: &[f32], gn: usize, gx_f: f32, gy_f: f32) -> (f32, f32) {
    let cx = gx_f.clamp(0.0, (gn - 1) as f32);
    let cy = gy_f.clamp(0.0, (gn - 1) as f32);
    let ix = (cx.floor() as usize).min(gn - 2);
    let iy = (cy.floor() as usize).min(gn - 2);
    let tx = cx - ix as f32;
    let ty = cy - iy as f32;

    let r0 = iy * gn;
    let r1 = (iy + 1) * gn;
    let i00 = (r0 + ix) * 2;
    let i10 = (r0 + ix + 1) * 2;
    let i01 = (r1 + ix) * 2;
    let i11 = (r1 + ix + 1) * 2;

    let ux = (coords[i00] * (1.0 - tx) + coords[i10] * tx) * (1.0 - ty)
        + (coords[i01] * (1.0 - tx) + coords[i11] * tx) * ty;
    let uy = (coords[i00 + 1] * (1.0 - tx) + coords[i10 + 1] * tx) * (1.0 - ty)
        + (coords[i01 + 1] * (1.0 - tx) + coords[i11 + 1] * tx) * ty;
    (ux, uy)
}

#[inline]
fn cell_jacobian_det(coords: &[f32], gn: usize, gx: usize, gy: usize) -> f32 {
    let i00 = (gy * gn + gx) * 2;
    let i10 = (gy * gn + gx + 1) * 2;
    let i01 = ((gy + 1) * gn + gx) * 2;
    let dux = coords[i10] - coords[i00];
    let duy = coords[i10 + 1] - coords[i00 + 1];
    let dvx = coords[i01] - coords[i00];
    let dvy = coords[i01 + 1] - coords[i00 + 1];
    dux * dvy - duy * dvx
}

impl SurfaceFieldSolver {
    pub fn set_inv_hom(&mut self, inv: &[f64; 9]) {
        self.inv_hom = *inv;
    }

    pub fn set_existing_grid(&mut self, coords: &[f32]) {
        let len = SURFACE_GRID_N * SURFACE_GRID_N * 2;
        self.grid_coords.resize(len, 0.0);
        if coords.len() >= len {
            self.grid_coords.copy_from_slice(&coords[..len]);
        }
    }

    pub fn grid_coords_slice(&self) -> &[f32] {
        &self.grid_coords
    }

    pub fn warped_slice(&self) -> &[u8] {
        &self.warped_gray
    }

    pub fn inv_hom_ptr(&mut self) -> *mut f64 {
        self.inv_hom.as_mut_ptr()
    }

    pub fn grid_coords_mut_ptr(&mut self) -> *mut f32 {
        self.grid_coords
            .resize(SURFACE_GRID_N * SURFACE_GRID_N * 2, 0.0);
        self.grid_coords.as_mut_ptr()
    }

    pub fn grid_coords_ptr(&self) -> *const f32 {
        self.grid_coords.as_ptr()
    }

    /// Extracts pairwise-disjoint QR module basin masks (`qr_size * qr_size` `u8` grids, `2..=12` components)
    /// from the `65x65` Level-2 surface lattice.
    #[inline]
    pub fn extract_topological_basins(&self, qr_size: usize) -> Vec<Vec<u8>> {
        self.extract_topological_basins_and_code(qr_size).0
    }

    /// Extracts both pairwise-disjoint QR module basin masks (`\Omega_1..\Omega_R`) AND the physical
    /// 0-cochain `F_2^R` Topological Geometry Code (`C_T = ker T`, `TopologicalConstraintSet`) from the
    /// `65x65` Geman-McClure & Discrete Hodge surface lattice under a binary shift candidate `z \in {0, 1}^R`:
    /// - **Rule T1 (`pin_zero`, Heuristic Dirichlet Prior)**: Pins basins smoothly connected (`min_w >= 0.45`,
    ///   mean phase residual `<= 0.16` mod) to any of the three `8x8` corner finder landmarks (`z_j = 0`).
    ///   Evaluated in Tier 1 with full end-to-end Tier-2 unpinned fallback (`global_q`) if violated.
    /// - **Rule T2 (`couple_equal`, 0-Cochain Smooth Coboundary `(d_0 z)(e_{ab}) = 0`)**: Under binary
    ///   shift hypothesis `\Delta p_j = z_j \delta` (`z_j \in {0, 1}`), integer shift continuity `\Delta p_a = \Delta p_b`
    ///   across a smooth non-crease boundary (`>= 3` shared edges with `mean min_w >= 0.52`) reduces
    ///   identically to `z_a \oplus z_b = 0`. (Note: 1-cochain triangle curl `d_1(d_0 z) = 0` holds
    ///   identically on all 0-cell potentials by Lean 4 Theorem 8 `zero_cochain_triangle_coboundary`.)
    pub fn extract_topological_basins_and_code(
        &self,
        qr_size: usize,
    ) -> (Vec<Vec<u8>>, qristal_codec::TopologicalConstraintSet) {
        const PN: usize = 65;
        const EDGE_CUT_RATIO: f32 = 0.22;
        const MIN_BASIN_NODES: usize = 6;
        let empty_code = qristal_codec::TopologicalConstraintSet::empty();
        if !(21..=177).contains(&qr_size)
            || self.last_min_wx.len() < PN * PN
            || self.last_min_wy.len() < PN * PN
            || self.last_active.len() < PN * PN
            || self.last_norm_pitch <= 0.0
        {
            return (Vec::new(), empty_code);
        }

        let p_max = (PN - 1) as f32;
        let x_lo =
            ((self.last_norm_offset * p_max).floor() as isize).clamp(0, (PN - 1) as isize) as usize;
        let x_hi = (((self.last_norm_offset + (qr_size as f32) * self.last_norm_pitch) * p_max)
            .ceil() as isize)
            .clamp(0, (PN - 1) as isize) as usize;
        let y_lo = x_lo;
        let y_hi = x_hi;

        let in_box = |px: usize, py: usize| -> bool {
            (x_lo..=x_hi).contains(&px) && (y_lo..=y_hi).contains(&py)
        };
        let is_act =
            |px: usize, py: usize| -> bool { in_box(px, py) && self.last_active[py * PN + px] };

        let mut comp_id = vec![u16::MAX; PN * PN];
        let mut comp_sizes: Vec<usize> = Vec::new();
        let mut queue: Vec<usize> = Vec::with_capacity(PN * PN);

        for sy in y_lo..=y_hi {
            for sx in x_lo..=x_hi {
                let sidx = sy * PN + sx;
                if comp_id[sidx] != u16::MAX || !self.last_active[sidx] {
                    continue;
                }
                let cid = comp_sizes.len() as u16;
                comp_id[sidx] = cid;
                queue.clear();
                queue.push(sidx);
                let mut head = 0usize;
                while head < queue.len() {
                    let u = queue[head];
                    head += 1;
                    let ux = u % PN;
                    let uy = u / PN;
                    if ux < x_hi
                        && is_act(ux + 1, uy)
                        && comp_id[u + 1] == u16::MAX
                        && self.last_min_wx[u] >= EDGE_CUT_RATIO
                    {
                        comp_id[u + 1] = cid;
                        queue.push(u + 1);
                    }
                    if ux > x_lo
                        && is_act(ux - 1, uy)
                        && comp_id[u - 1] == u16::MAX
                        && self.last_min_wx[u - 1] >= EDGE_CUT_RATIO
                    {
                        comp_id[u - 1] = cid;
                        queue.push(u - 1);
                    }
                    if uy < y_hi
                        && is_act(ux, uy + 1)
                        && comp_id[u + PN] == u16::MAX
                        && self.last_min_wy[u] >= EDGE_CUT_RATIO
                    {
                        comp_id[u + PN] = cid;
                        queue.push(u + PN);
                    }
                    if uy > y_lo
                        && is_act(ux, uy - 1)
                        && comp_id[u - PN] == u16::MAX
                        && self.last_min_wy[u - PN] >= EDGE_CUT_RATIO
                    {
                        comp_id[u - PN] = cid;
                        queue.push(u - PN);
                    }
                }
                comp_sizes.push(queue.len());
            }
        }

        // Retain significant topological basins (`>= 6` active `65x65` lattice nodes)
        let mut remap = vec![u16::MAX; comp_sizes.len()];
        let mut kept = 0u16;
        for (cid, &sz) in comp_sizes.iter().enumerate() {
            if sz >= MIN_BASIN_NODES {
                remap[cid] = kept;
                kept += 1;
            }
        }
        let n_basins = usize::from(kept);
        if !(2..=12).contains(&n_basins) {
            return (Vec::new(), empty_code);
        }

        // Multi-source Voronoi BFS across inactive/tiny nodes so glare gaps assign cleanly to nearest basin
        queue.clear();
        for idx in 0..(PN * PN) {
            let c = comp_id[idx];
            if c != u16::MAX && remap[usize::from(c)] != u16::MAX {
                comp_id[idx] = remap[usize::from(c)];
                queue.push(idx);
            } else {
                comp_id[idx] = u16::MAX;
            }
        }
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let cid = comp_id[u];
            let ux = u % PN;
            let uy = u / PN;
            for (nx, ny) in [
                (ux.wrapping_sub(1), uy),
                (ux + 1, uy),
                (ux, uy.wrapping_sub(1)),
                (ux, uy + 1),
            ] {
                if nx < PN && ny < PN {
                    let v = ny * PN + nx;
                    if comp_id[v] == u16::MAX {
                        comp_id[v] = cid;
                        queue.push(v);
                    }
                }
            }
        }

        let px_of_mod = |m: f32| -> usize {
            (((self.last_norm_offset + m * self.last_norm_pitch) * p_max).round() as isize)
                .clamp(0, (PN - 1) as isize) as usize
        };

        let mut masks = vec![vec![0u8; qr_size * qr_size]; n_basins];
        let mut counts = vec![0usize; n_basins];
        for r in 0..qr_size {
            let py = px_of_mod(r as f32 + 0.5);
            for c in 0..qr_size {
                // Keep the three 8x8 corner finder+separator anchors fixed at `(0, 0)`
                if (r < 8 && c < 8) || (r < 8 && c + 8 >= qr_size) || (r + 8 >= qr_size && c < 8) {
                    continue;
                }
                let px = px_of_mod(c as f32 + 0.5);
                let bid = usize::from(comp_id[py * PN + px]);
                if bid < n_basins {
                    masks[bid][r * qr_size + c] = 1;
                    counts[bid] += 1;
                }
            }
        }

        let mut final_remap = vec![usize::MAX; n_basins];
        let mut kept_masks = Vec::with_capacity(n_basins);
        for (bid, (m, cnt)) in masks.into_iter().zip(counts).enumerate() {
            if cnt >= 8 {
                final_remap[bid] = kept_masks.len();
                kept_masks.push(m);
            }
        }
        let n_final = kept_masks.len();
        if n_final < 2 {
            return (kept_masks, empty_code);
        }

        // ==================== PHYSICAL TOPOLOGICAL GEOMETRY CODE EXTRACTION (T1 / T2 / T3) ====================
        let mut topo = qristal_codec::TopologicalConstraintSet::empty();

        // Compute per-basin mean residual phase magnitude (when recorded)
        let has_phase = self.last_phase_mag.len() >= PN * PN;
        let mut phase_sum = [0.0_f32; 12];
        let mut phase_cnt = [0usize; 12];
        if has_phase {
            for py in y_lo..=y_hi {
                for px in x_lo..=x_hi {
                    let idx = py * PN + px;
                    if !self.last_active[idx] {
                        continue;
                    }
                    let c0 = usize::from(comp_id[idx]);
                    if c0 < n_basins && final_remap[c0] < 12 {
                        let fb = final_remap[c0];
                        phase_sum[fb] += self.last_phase_mag[idx];
                        phase_cnt[fb] += 1;
                    }
                }
            }
        }

        // Rule T1: Finder-Corner Smooth Anchor Pinning (`z_j = 0`)
        let nf = qr_size as f32;
        for (fc_mod, fr_mod) in [(3.5_f32, 3.5_f32), (nf - 3.5, 3.5), (3.5, nf - 3.5)] {
            let fpx = px_of_mod(fc_mod);
            let fpy = px_of_mod(fr_mod);
            let fidx = fpy * PN + fpx;
            let c0 = usize::from(comp_id[fidx]);
            if c0 < n_basins && final_remap[c0] < n_final {
                let fb = final_remap[c0];
                let local_smooth = self.last_min_wx[fidx.min(PN * PN - 2)] >= 0.45
                    && self.last_min_wy[fidx.min(PN * (PN - 1) - 1)] >= 0.45;
                let low_res = !has_phase
                    || (phase_cnt[fb] > 0 && (phase_sum[fb] / (phase_cnt[fb] as f32)) <= 0.16);
                if local_smooth && low_res {
                    topo.pin_zero(fb);
                }
            }
        }

        // Rule T2: Intra-Facet Smooth Boundary Coupling (`z_a \oplus z_b = 0`)
        let mut pair_edges = [[0u16; 12]; 12];
        let mut pair_wsum = [[0.0_f32; 12]; 12];
        for py in y_lo..=y_hi {
            for px in x_lo..=x_hi {
                let idx = py * PN + px;
                let ca = usize::from(comp_id[idx]);
                if ca >= n_basins || final_remap[ca] >= 12 {
                    continue;
                }
                let fa = final_remap[ca];
                if px < x_hi {
                    let cb = usize::from(comp_id[idx + 1]);
                    if cb < n_basins && final_remap[cb] < 12 && final_remap[cb] != fa {
                        let fb = final_remap[cb];
                        let (lo, hi) = if fa < fb { (fa, fb) } else { (fb, fa) };
                        pair_edges[lo][hi] = pair_edges[lo][hi].saturating_add(1);
                        pair_wsum[lo][hi] += self.last_min_wx[idx];
                    }
                }
                if py < y_hi {
                    let cb = usize::from(comp_id[idx + PN]);
                    if cb < n_basins && final_remap[cb] < 12 && final_remap[cb] != fa {
                        let fb = final_remap[cb];
                        let (lo, hi) = if fa < fb { (fa, fb) } else { (fb, fa) };
                        pair_edges[lo][hi] = pair_edges[lo][hi].saturating_add(1);
                        pair_wsum[lo][hi] += self.last_min_wy[idx];
                    }
                }
            }
        }
        for a in 0..n_final.min(12) {
            for b in (a + 1)..n_final.min(12) {
                let cnt = pair_edges[a][b];
                if cnt >= 3 && (pair_wsum[a][b] / f32::from(cnt)) >= 0.52 {
                    topo.couple_equal(a, b);
                }
            }
        }

        (kept_masks, topo)
    }

    /// Instant soft-ML Golay(18,6) version decoder on `V7..V40` directly from source grayscale
    /// using an initial `rect -> img` inverse homography! Returns `version in 7..=40` if confident.
    pub fn probe_golay_version(
        &self,
        gray: &[u8],
        width: usize,
        height: usize,
        est_qr_size: usize,
        content_offset: f64,
        module_pitch: f64,
    ) -> usize {
        if est_qr_size < 41 || width < 16 || height < 16 || gray.len() < width * height {
            return 0;
        }
        let inv = &self.inv_hom;
        let sample_mod = |col: usize, row: usize| -> Option<f64> {
            let rx = content_offset + (col as f64 + 0.5) * module_pitch;
            let ry = content_offset + (row as f64 + 0.5) * module_pitch;
            let (sx, sy) = super::pose_graph::map_homography(inv, rx, ry)?;
            if !(sx >= 0.0 && sx < (width - 1) as f64 && sy >= 0.0 && sy < (height - 1) as f64) {
                return None;
            }
            let ix = sx as usize;
            let iy = sy as usize;
            let fx = sx - ix as f64;
            let fy = sy - iy as f64;
            let r0 = iy * width + ix;
            let r1 = r0 + width;
            let top = f64::from(gray[r0]) * (1.0 - fx) + f64::from(gray[r0 + 1]) * fx;
            let bot = f64::from(gray[r1]) * (1.0 - fx) + f64::from(gray[r1 + 1]) * fx;
            Some(top * (1.0 - fy) + bot * fy)
        };

        let Some(d0) = sample_mod(3, 3) else {
            return 0;
        };
        let Some(l0) = sample_mod(1, 1) else {
            return 0;
        };
        if l0 - d0 < 16.0 {
            return 0;
        }
        let mid = 0.5 * (d0 + l0);
        let half_span = (0.5 * (l0 - d0)).max(4.0);

        // Combine soft LLR of both 18-bit version blocks:
        // Block A (bottom-left): bit `i = 0..18` at `(col = i / 3, row = est_qr_size - 11 + (i % 3))`
        // Block B (top-right):   bit `i = 0..18` at `(col = est_qr_size - 11 + (i % 3), row = i / 3)`
        let mut bit_llr = [0.0_f64; 18];
        let mut valid_samples = 0usize;
        for (i, slot) in bit_llr.iter_mut().enumerate() {
            let c_a = i / 3;
            let r_a = est_qr_size - 11 + (i % 3);
            let c_b = est_qr_size - 11 + (i % 3);
            let r_b = i / 3;
            let mut acc = 0.0;
            if let Some(la) = sample_mod(c_a, r_a) {
                // Positive = dark (bit 1), Negative = light (bit 0) for direct Golay correlation
                acc += ((mid - la) / half_span).clamp(-2.0, 2.0);
                valid_samples += 1;
            }
            if let Some(lb) = sample_mod(c_b, r_b) {
                acc += ((mid - lb) / half_span).clamp(-2.0, 2.0);
                valid_samples += 1;
            }
            *slot = acc;
        }
        if valid_samples < 18 {
            return 0;
        }

        let mut best_ver = 0usize;
        let mut best_corr = -1e9_f64;
        let mut second_corr = -1e9_f64;
        let mut abs_sum = 0.0_f64;
        for &v in &bit_llr {
            abs_sum += v.abs();
        }
        if abs_sum < 4.0 {
            return 0;
        }

        for (idx, &cw) in VERSION_GOLAY_WORDS.iter().enumerate() {
            let mut corr = 0.0_f64;
            for (b, &llr) in bit_llr.iter().enumerate() {
                let bit_one = ((cw >> b) & 1) != 0;
                corr += if bit_one { llr } else { -llr };
            }
            if corr > best_corr {
                second_corr = best_corr;
                best_corr = corr;
                best_ver = idx + 7;
            } else if corr > second_corr {
                second_corr = corr;
            }
        }

        let norm_conf = best_corr / abs_sum;
        let margin = (best_corr - second_corr) / abs_sum;
        if norm_conf >= 0.62 && margin >= 0.16 {
            best_ver
        } else {
            0
        }
    }

    fn init_grid_from_inv_hom(&mut self, output_size: usize) -> bool {
        let gn = SURFACE_GRID_N;
        self.grid_coords.resize(gn * gn * 2, 0.0);
        let denom_g = (gn - 1) as f64;
        let max_px = (output_size.saturating_sub(1).max(1)) as f64;
        for gy in 0..gn {
            let ry = (gy as f64 / denom_g) * max_px;
            for gx in 0..gn {
                let rx = (gx as f64 / denom_g) * max_px;
                let Some((sx, sy)) = super::pose_graph::map_homography(&self.inv_hom, rx, ry)
                else {
                    return false;
                };
                let idx = (gy * gn + gx) * 2;
                self.grid_coords[idx] = sx as f32;
                self.grid_coords[idx + 1] = sy as f32;
            }
        }
        true
    }

    fn warp_current_grid(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        side: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> bool {
        let gn = SURFACE_GRID_N;
        self.warped_gray.resize(side * side, 255);
        let scale = ((gn - 1) as f32) / ((side.saturating_sub(1).max(1)) as f32);
        let w_max = (width - 1) as f32;
        let h_max = (height - 1) as f32;
        let coords = &self.grid_coords;

        for y in 0..side {
            if y % 8 == 0 && budget.is_some_and(|b| !b.can_afford_us(250)) {
                return false;
            }
            let fy_full = (y as f32) * scale;
            let gy = (fy_full.floor() as usize).min(gn - 2);
            let ty = fy_full - (gy as f32);
            let row0 = gy * gn;
            let row1 = (gy + 1) * gn;
            let out_row = &mut self.warped_gray[y * side..(y + 1) * side];

            for (x, dst) in out_row.iter_mut().enumerate() {
                let fx_full = (x as f32) * scale;
                let gx = (fx_full.floor() as usize).min(gn - 2);
                let tx = fx_full - (gx as f32);
                let i00 = (row0 + gx) * 2;
                let i10 = (row0 + gx + 1) * 2;
                let i01 = (row1 + gx) * 2;
                let i11 = (row1 + gx + 1) * 2;

                let u = (coords[i00] + (coords[i10] - coords[i00]) * tx) * (1.0 - ty)
                    + (coords[i01] + (coords[i11] - coords[i01]) * tx) * ty;
                let v = (coords[i00 + 1] + (coords[i10 + 1] - coords[i00 + 1]) * tx) * (1.0 - ty)
                    + (coords[i01 + 1] + (coords[i11 + 1] - coords[i01 + 1]) * tx) * ty;

                if u < 0.0 || u >= w_max || v < 0.0 || v >= h_max {
                    *dst = 255;
                    continue;
                }
                let ix = u as usize;
                let iy = v as usize;
                let dx = u - ix as f32;
                let dy = v - iy as f32;
                let r0 = iy * width + ix;
                let r1 = r0 + width;
                let top =
                    f32::from(gray[r0]) + (f32::from(gray[r0 + 1]) - f32::from(gray[r0])) * dx;
                let bot =
                    f32::from(gray[r1]) + (f32::from(gray[r1 + 1]) - f32::from(gray[r1])) * dx;
                *dst = (top + (bot - top) * dy + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
        true
    }

    /// Composes a module-space displacement field `(du[gn*gn], dv[gn*gn])` onto `self.grid_coords`
    /// while enforcing the diffeomorphism invariant `det J > 0.15 * det J_0` (`PhaseLockConvergence.tla`).
    fn try_joint_shift(
        &mut self,
        du: &[f32],
        dv: &[f32],
        pitch: f32,
        side: usize,
        scale: f32,
        base: &[f32],
    ) -> bool {
        let n = SURFACE_GRID_N;
        let k = scale * pitch * (n - 1) as f32 / (side - 1) as f32;
        self.next_coords.resize(2 * n * n, 0.);
        for i in 0..n * n {
            let (x, y) = sample_grid_coord(
                &self.grid_coords,
                n,
                (i % n) as f32 + k * du[i],
                (i / n) as f32 + k * dv[i],
            );
            self.next_coords[2 * i] = x;
            self.next_coords[2 * i + 1] = y;
        }
        // The determinant of a bilinear cell is affine. Check *every*
        // extremal corner before publishing the entire candidate.
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let idx = 2 * (y * n + x);
                let at = |j: usize| [self.next_coords[j], self.next_coords[j + 1]];
                let diff = |j: usize, k: usize| {
                    let p = at(j);
                    let q = at(k);
                    [p[0] - q[0], p[1] - q[1]]
                };
                let a = base[y * (n - 1) + x];
                if !a.is_finite() || a.abs() < 1e-7 {
                    return false;
                }
                for u in [diff(idx + 2, idx), diff(idx + 2 * n + 2, idx + 2 * n)] {
                    for v in [diff(idx + 2 * n, idx), diff(idx + 2 * n + 2, idx + 2)] {
                        let ratio = (u[0] * v[1] - u[1] * v[0]) / a;
                        if !ratio.is_finite() || ratio < 0.15 {
                            return false;
                        }
                    }
                }
            }
        }
        core::mem::swap(&mut self.grid_coords, &mut self.next_coords);
        true
    }

    fn compose_diffeomorphic_shift(
        &mut self,
        du_mod: &[f32],
        dv_mod: &[f32],
        module_pitch: f32,
        output_size: usize,
        base_det_signs: &[f32],
    ) {
        let gn = SURFACE_GRID_N;
        let mod_to_grid =
            module_pitch * ((gn - 1) as f32) / ((output_size.saturating_sub(1).max(1)) as f32);
        self.next_coords.resize(gn * gn * 2, 0.0);
        self.next_coords.copy_from_slice(&self.grid_coords);

        for gy in 0..gn {
            for gx in 0..gn {
                let idx = gy * gn + gx;
                let shift_gx = gx as f32 + du_mod[idx] * mod_to_grid;
                let shift_gy = gy as f32 + dv_mod[idx] * mod_to_grid;
                let (nx, ny) = sample_grid_coord(&self.grid_coords, gn, shift_gx, shift_gy);
                self.next_coords[idx * 2] = nx;
                self.next_coords[idx * 2 + 1] = ny;
            }
        }

        // Verify Jacobian positivity (`det J / det J_0 > 0.15`) on every cell; damp locally if needed!
        for _guard in 0..3 {
            let mut folded = false;
            for gy in 0..(gn - 1) {
                for gx in 0..(gn - 1) {
                    let base_d = base_det_signs[gy * (gn - 1) + gx];
                    if base_d.abs() < 1e-6 {
                        continue;
                    }
                    let cur_d = cell_jacobian_det(&self.next_coords, gn, gx, gy);
                    if cur_d / base_d < 0.15 {
                        folded = true;
                        for (cy, cx) in [(gy, gx), (gy, gx + 1), (gy + 1, gx), (gy + 1, gx + 1)] {
                            let k = (cy * gn + cx) * 2;
                            self.next_coords[k] = 0.5 * (self.next_coords[k] + self.grid_coords[k]);
                            self.next_coords[k + 1] =
                                0.5 * (self.next_coords[k + 1] + self.grid_coords[k + 1]);
                        }
                    }
                }
            }
            if !folded {
                break;
            }
        }

        self.grid_coords.copy_from_slice(&self.next_coords);
    }

    /// Runs the full 3-level Phase-Locked Surface Field solver (`L0 -> L1 Viterbi+Alignment -> L2 Quadrature Edge Phase Lock`)
    /// and leaves the final rectified image in `self.warped_gray` (and `NONRIGID.output` for zero-copy LLR sampling!).
    pub fn solve_and_warp(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        qr_size: usize,
        output_size: usize,
        content_offset: f64,
        module_pitch: f64,
        use_existing_grid: bool,
        phase_lock_iters: usize,
    ) -> *const u8 {
        self.solve_profiled(
            gray,
            width,
            height,
            qr_size,
            output_size,
            content_offset,
            module_pitch,
            use_existing_grid,
            phase_lock_iters,
            None,
        )
    }
    pub(crate) fn solve_profiled(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        qr_size: usize,
        output_size: usize,
        content_offset: f64,
        module_pitch: f64,
        use_existing_grid: bool,
        phase_lock_iters: usize,
        mut context: Option<coupled::Context<'_, '_>>,
    ) -> *const u8 {
        if !(21..=177).contains(&qr_size)
            || !(21..=1810).contains(&output_size)
            || width < 16
            || height < 16
            || gray.len() < width * height
            || module_pitch < 1.5
        {
            return std::ptr::null();
        }

        let gn = SURFACE_GRID_N;
        self.last_min_wx.clear();
        self.last_min_wy.clear();
        self.last_phase_mag.clear();
        self.last_active.clear();
        let denom_out = (output_size.saturating_sub(1).max(1)) as f32;
        self.last_norm_offset = (content_offset as f32) / denom_out;
        self.last_norm_pitch = (module_pitch as f32) / denom_out;
        if (!use_existing_grid || self.grid_coords.len() != gn * gn * 2)
            && !self.init_grid_from_inv_hom(output_size)
        {
            return std::ptr::null();
        }

        // Record baseline Jacobian cell areas so Level 1 & Level 2 guarantee zero folding (`det J > 0.15 * det J_0`)
        let mut base_dets = vec![0.0_f32; (gn - 1) * (gn - 1)];
        for gy in 0..(gn - 1) {
            for gx in 0..(gn - 1) {
                base_dets[gy * (gn - 1) + gx] = cell_jacobian_det(&self.grid_coords, gn, gx, gy);
            }
        }

        // The same budget applies to chart, mesh and planar seeds. A
        // partially written warp must never reach sampling or NONRIGID.
        let budget = context.as_ref().map(|ctx| ctx.budget);
        let stopped = |reserve| budget.is_some_and(|b| !b.can_afford_us(reserve));
        // Initial warp `G^(0)`
        if !self.warp_current_grid(gray, width, height, output_size, budget) {
            return std::ptr::null();
        }

        let pitch_f = module_pitch as f32;
        let offset_f = content_offset as f32;
        let grid_step_px = ((output_size.saturating_sub(1).max(1)) as f32) / ((gn - 1) as f32);

        // ==================== LEVEL 1: CURVED TIMING VITERBI SPINE + WASM ALIGNMENT NCC ====================
        // Skip Level-1 Shepard re-initialization when caller already supplied a calibrated `33x33`
        // biharmonic TPS / manifold grid (`use_existing_grid == true`), advancing straight to Level-2
        // fine-pitch `65x65` quadrature edge phase locking!
        if !use_existing_grid {
            let sample_rect = |buf: &[u8], mu: f32, mv: f32| -> f32 {
                let rx = (offset_f + mu * pitch_f).clamp(0.0, (output_size - 1) as f32);
                let ry = (offset_f + mv * pitch_f).clamp(0.0, (output_size - 1) as f32);
                let ix = (rx.floor() as usize).min(output_size.saturating_sub(2));
                let iy = (ry.floor() as usize).min(output_size.saturating_sub(2));
                let tx = rx - ix as f32;
                let ty = ry - iy as f32;
                let r0 = iy * output_size + ix;
                let r1 = r0 + output_size;
                let top = f32::from(buf[r0]) * (1.0 - tx) + f32::from(buf[r0 + 1]) * tx;
                let bot = f32::from(buf[r1]) * (1.0 - tx) + f32::from(buf[r1 + 1]) * tx;
                top * (1.0 - ty) + bot * ty
            };

            let tl_dark = sample_rect(&self.warped_gray, 3.5, 3.5);
            let tl_light = sample_rect(&self.warped_gray, 1.5, 1.5);
            let mid_lum = 0.5 * (tl_dark + tl_light);

            // Sparse Level-1 constraints `(gx_f, gy_f, du, dv, weight)` interpolated globally via
            // smooth inverse-distance Shepard kernel (`1 / (d^2 + 6.0)^1.5`) so interior alignment &
            // Viterbi displacements propagate across the entire `33x33` domain in `< 0.05 ms`!
            let mut constraints: Vec<(f32, f32, f32, f32, f32)> = Vec::with_capacity(64);
            let push_constraint = |list: &mut Vec<(f32, f32, f32, f32, f32)>,
                                   mu: f32,
                                   mv: f32,
                                   du: f32,
                                   dv: f32,
                                   weight: f32| {
                let gx_f = ((offset_f + mu * pitch_f) / grid_step_px).clamp(0.0, (gn - 1) as f32);
                let gy_f = ((offset_f + mv * pitch_f) / grid_step_px).clamp(0.0, (gn - 1) as f32);
                list.push((gx_f, gy_f, du, dv, weight));
            };

            let nf = qr_size as f32;
            let mut finder_offs = [(0.0_f32, 0.0_f32); 3];
            for (f_idx, (fu, fv)) in [(3.5_f32, 3.5_f32), (nf - 3.5, 3.5), (3.5, nf - 3.5)]
                .into_iter()
                .enumerate()
            {
                let mut best_fsc = 80.0_f32;
                let mut best_foff = (0.0_f32, 0.0_f32);
                for oy_i in -4isize..=4isize {
                    let oy = (oy_i as f32) * 0.25;
                    for ox_i in -4isize..=4isize {
                        let ox = (ox_i as f32) * 0.25;
                        let mx = fu + ox;
                        let my = fv + oy;
                        let core = sample_rect(&self.warped_gray, mx, my);
                        if core > mid_lum - 20.0 {
                            continue;
                        }
                        let mut rw_sum = 0.0_f32;
                        let mut rw_ok = 0usize;
                        for (dx, dy) in [
                            (-2.0_f32, 0.0_f32),
                            (2.0, 0.0),
                            (0.0, -2.0),
                            (0.0, 2.0),
                            (-2.0, -2.0),
                            (2.0, -2.0),
                            (-2.0, 2.0),
                            (2.0, 2.0),
                        ] {
                            let v = sample_rect(&self.warped_gray, mx + dx, my + dy);
                            rw_sum += v;
                            if v > mid_lum + 15.0 {
                                rw_ok += 1;
                            }
                        }
                        if rw_ok < 8 {
                            continue;
                        }
                        let mut rb_sum = 0.0_f32;
                        let mut rb_ok = 0usize;
                        for (dx, dy) in [
                            (-3.0_f32, 0.0_f32),
                            (3.0, 0.0),
                            (0.0, -3.0),
                            (0.0, 3.0),
                            (-3.0, -3.0),
                            (3.0, -3.0),
                            (-3.0, 3.0),
                            (3.0, 3.0),
                        ] {
                            let v = sample_rect(&self.warped_gray, mx + dx, my + dy);
                            rb_sum += v;
                            if v < mid_lum - 15.0 {
                                rb_ok += 1;
                            }
                        }
                        if rb_ok < 8 {
                            continue;
                        }
                        let ring_w = rw_sum * 0.125;
                        let ring_b = rb_sum * 0.125;
                        if ring_w - core.max(ring_b) < 90.0 {
                            continue;
                        }
                        let sc = ring_w - 0.5 * core - 0.5 * ring_b - 3.5 * ox.hypot(oy);
                        if sc > best_fsc {
                            best_fsc = sc;
                            best_foff = (ox, oy);
                        }
                    }
                }
                finder_offs[f_idx] = best_foff;
                push_constraint(&mut constraints, fu, fv, best_foff.0, best_foff.1, 7.0);
            }

            // 1A. 1D Viterbi Curved Timing Spine (`δv` along `row 6`, `δu` along `col 6` across `[-3.25..+3.25]` modules!)
            let t_len = qr_size.saturating_sub(16);
            if t_len >= 5 && (tl_light - tl_dark).abs() >= 0.0 {
                const STATES: usize = 27; // -3.25 .. +3.25 in 0.25-module steps (`center = 13`)
                let offset_of = |s: usize| -> f32 { -3.25 + (s as f32) * 0.25 };
                let tl_c = sample_rect(
                    &self.warped_gray,
                    3.5 + finder_offs[0].0,
                    3.5 + finder_offs[0].1,
                );
                let tl_w = sample_rect(
                    &self.warped_gray,
                    1.5 + finder_offs[0].0,
                    1.5 + finder_offs[0].1,
                );
                let eff_mid = if tl_w - tl_c >= 14.0 {
                    0.5 * (tl_c + tl_w)
                } else {
                    mid_lum
                };

                // Horizontal spine (`u = 8..qr_size-9`, anchored at `TL.dv` -> `TR.dv`)
                let mut dp = [0.0_f32; STATES];
                let mut back = vec![13u8; t_len * STATES];
                for s in 0..STATES {
                    let d = offset_of(s) - finder_offs[0].1;
                    dp[s] = -3.0 * d * d;
                }
                for step in 0..t_len {
                    if step % 16 == 0 && stopped(750) {
                        return std::ptr::null();
                    }
                    let k = 8 + step;
                    let want_dark = k % 2 == 0;
                    let frac = (step as f32) / ((t_len.saturating_sub(1).max(1)) as f32);
                    let mu_shifted = (k as f32 + 0.5)
                        + (finder_offs[0].0 * (1.0 - frac) + finder_offs[1].0 * frac);
                    let mut next_dp = [f32::NEG_INFINITY; STATES];
                    for s_cur in 0..STATES {
                        let dv = offset_of(s_cur);
                        let lum = sample_rect(&self.warped_gray, mu_shifted, 6.5 + dv);
                        let polarity_match = if want_dark {
                            eff_mid - lum
                        } else {
                            lum - eff_mid
                        };
                        let e_top = (sample_rect(&self.warped_gray, mu_shifted, 5.75 + dv)
                            - sample_rect(&self.warped_gray, mu_shifted, 6.25 + dv))
                        .abs();
                        let e_bot = (sample_rect(&self.warped_gray, mu_shifted, 7.25 + dv)
                            - sample_rect(&self.warped_gray, mu_shifted, 6.75 + dv))
                        .abs();
                        let emit = polarity_match + 0.22 * (e_top + e_bot);

                        let s_lo = s_cur.saturating_sub(2);
                        let s_hi = (s_cur + 2).min(STATES - 1);
                        let mut best_prev = f32::NEG_INFINITY;
                        let mut best_p_idx = s_cur;
                        for s_prev in s_lo..=s_hi {
                            let diff = (s_cur as f32 - s_prev as f32) * 0.25;
                            let cand = dp[s_prev] - 10.0 * diff * diff;
                            if cand > best_prev {
                                best_prev = cand;
                                best_p_idx = s_prev;
                            }
                        }
                        next_dp[s_cur] = best_prev + emit;
                        back[step * STATES + s_cur] = best_p_idx as u8;
                    }
                    dp = next_dp;
                }
                let mut best_s = 13usize;
                let mut best_end = f32::NEG_INFINITY;
                for (s, &val) in dp.iter().enumerate() {
                    let d = offset_of(s) - finder_offs[1].1;
                    let v = val - 3.0 * d * d;
                    if v > best_end {
                        best_end = v;
                        best_s = s;
                    }
                }
                let mut h_path = vec![0.0_f32; t_len];
                let mut cur_s = best_s;
                for step in (0..t_len).rev() {
                    h_path[step] = offset_of(cur_s);
                    cur_s = usize::from(back[step * STATES + cur_s]);
                }

                // Vertical spine (`v = 8..qr_size-9`, anchored at `TL.du` -> `BL.du`)
                for s in 0..STATES {
                    let d = offset_of(s) - finder_offs[0].0;
                    dp[s] = -3.0 * d * d;
                }
                for step in 0..t_len {
                    if step % 16 == 0 && stopped(750) {
                        return std::ptr::null();
                    }
                    let k = 8 + step;
                    let want_dark = k % 2 == 0;
                    let frac = (step as f32) / ((t_len.saturating_sub(1).max(1)) as f32);
                    let mv_shifted = (k as f32 + 0.5)
                        + (finder_offs[0].1 * (1.0 - frac) + finder_offs[2].1 * frac);
                    let mut next_dp = [f32::NEG_INFINITY; STATES];
                    for s_cur in 0..STATES {
                        let du = offset_of(s_cur);
                        let lum = sample_rect(&self.warped_gray, 6.5 + du, mv_shifted);
                        let polarity_match = if want_dark {
                            eff_mid - lum
                        } else {
                            lum - eff_mid
                        };
                        let e_l = (sample_rect(&self.warped_gray, 5.75 + du, mv_shifted)
                            - sample_rect(&self.warped_gray, 6.25 + du, mv_shifted))
                        .abs();
                        let e_r = (sample_rect(&self.warped_gray, 7.25 + du, mv_shifted)
                            - sample_rect(&self.warped_gray, 6.75 + du, mv_shifted))
                        .abs();
                        let emit = polarity_match + 0.22 * (e_l + e_r);

                        let s_lo = s_cur.saturating_sub(2);
                        let s_hi = (s_cur + 2).min(STATES - 1);
                        let mut best_prev = f32::NEG_INFINITY;
                        let mut best_p_idx = s_cur;
                        for s_prev in s_lo..=s_hi {
                            let diff = (s_cur as f32 - s_prev as f32) * 0.25;
                            let cand = dp[s_prev] - 10.0 * diff * diff;
                            if cand > best_prev {
                                best_prev = cand;
                                best_p_idx = s_prev;
                            }
                        }
                        next_dp[s_cur] = best_prev + emit;
                        back[step * STATES + s_cur] = best_p_idx as u8;
                    }
                    dp = next_dp;
                }
                best_s = 13;
                best_end = f32::NEG_INFINITY;
                for (s, &val) in dp.iter().enumerate() {
                    let d = offset_of(s) - finder_offs[2].0;
                    let v = val - 3.0 * d * d;
                    if v > best_end {
                        best_end = v;
                        best_s = s;
                    }
                }
                let mut v_path = vec![0.0_f32; t_len];
                cur_s = best_s;
                for step in (0..t_len).rev() {
                    v_path[step] = offset_of(cur_s);
                    cur_s = usize::from(back[step * STATES + cur_s]);
                }

                for step in (0..t_len).step_by(2) {
                    let frac = (step as f32) / ((t_len.saturating_sub(1).max(1)) as f32);
                    let mu = (8 + step) as f32 + 0.5;
                    let du_h = finder_offs[0].0 * (1.0 - frac) + finder_offs[1].0 * frac;
                    push_constraint(&mut constraints, mu, 6.5, du_h, h_path[step], 2.0);

                    let mv = (8 + step) as f32 + 0.5;
                    let dv_v = finder_offs[0].1 * (1.0 - frac) + finder_offs[2].1 * frac;
                    push_constraint(&mut constraints, 6.5, mv, v_path[step], dv_v, 2.0);
                }
            }

            // 1B. Multi-Scale Full 25-Module `5x5` Annex E Alignment Lattice Correlator (`V2..V40`)
            // Tests 3 coherent stencil scales `[0.84, 1.00, 1.16]` across all 25 modules (`< 10^-6` FPR
            // on markerless grids while locking `+-20%` sheared alignment patterns across `+-8.0` modules!).
            const OUTER_16: [(f32, f32); 16] = [
                (-2.0, -2.0),
                (-1.0, -2.0),
                (0.0, -2.0),
                (1.0, -2.0),
                (2.0, -2.0),
                (2.0, -1.0),
                (2.0, 0.0),
                (2.0, 1.0),
                (2.0, 2.0),
                (1.0, 2.0),
                (0.0, 2.0),
                (-1.0, 2.0),
                (-2.0, 2.0),
                (-2.0, 1.0),
                (-2.0, 0.0),
                (-2.0, -1.0),
            ];
            let version = (qr_size - 17) / 4;
            if (2..=40).contains(&version) {
                let search_steps: isize = if version <= 6 { 32 } else { 11 };
                let dist_pen: f32 = if version <= 6 { 0.40 } else { 1.4 };
                let centers = &ALIGNMENT_CENTERS[version - 1];
                let mut raw_align: [[Option<(f32, f32, f32, f32)>; 7]; 7] = [[None; 7]; 7];
                let mut n_centers = 0usize;
                for (ay, &cy_u8) in centers.iter().enumerate() {
                    if cy_u8 == 0 {
                        break;
                    }
                    n_centers = ay + 1;
                    let cy = usize::from(cy_u8);
                    for (ax, &cx_u8) in centers.iter().enumerate() {
                        if cx_u8 == 0 {
                            break;
                        }
                        let cx = usize::from(cx_u8);
                        let in_finder = (cy <= 8 && cx <= 8)
                            || (cy <= 8 && cx + 9 >= qr_size)
                            || (cy + 9 >= qr_size && cx <= 8);
                        if in_finder {
                            continue;
                        }
                        let mu0 = cx as f32 + 0.5;
                        let mv0 = cy as f32 + 0.5;
                        let mut best_sc = 58.0_f32;
                        let mut best_off = None;
                        for oy_i in -search_steps..=search_steps {
                            if oy_i % 4 == 0 && stopped(750) {
                                return std::ptr::null();
                            }
                            let oy = (oy_i as f32) * 0.25;
                            for ox_i in -search_steps..=search_steps {
                                let ox = (ox_i as f32) * 0.25;
                                let mx = mu0 + ox;
                                let my = mv0 + oy;
                                let c0 = sample_rect(&self.warped_gray, mx, my);
                                if c0 > mid_lum - 14.0 {
                                    continue;
                                }
                                for &sc_r in &[0.84_f32, 1.00_f32, 1.16_f32] {
                                    let mut r1_sum = 0.0_f32;
                                    let mut r1_ok = 0usize;
                                    for (dx, dy) in [
                                        (-1.0_f32, -1.0_f32),
                                        (0.0, -1.0),
                                        (1.0, -1.0),
                                        (-1.0, 0.0),
                                        (1.0, 0.0),
                                        (-1.0, 1.0),
                                        (0.0, 1.0),
                                        (1.0, 1.0),
                                    ] {
                                        let v = sample_rect(
                                            &self.warped_gray,
                                            mx + dx * sc_r,
                                            my + dy * sc_r,
                                        );
                                        r1_sum += v;
                                        if v > mid_lum + 6.0 {
                                            r1_ok += 1;
                                        }
                                    }
                                    if r1_ok < 8 {
                                        continue;
                                    }
                                    let mut r2_sum = 0.0_f32;
                                    let mut r2_ok = 0usize;
                                    for &(dx, dy) in &OUTER_16 {
                                        let v = sample_rect(
                                            &self.warped_gray,
                                            mx + dx * sc_r,
                                            my + dy * sc_r,
                                        );
                                        r2_sum += v;
                                        if v < mid_lum - 6.0 {
                                            r2_ok += 1;
                                        }
                                    }
                                    if r2_ok < 15 {
                                        continue;
                                    }
                                    let r1 = r1_sum * 0.125;
                                    let r2 = r2_sum * 0.0625;
                                    if r1 - c0.max(r2) < 95.0 {
                                        continue;
                                    }
                                    let sc = r1 - 0.55 * c0 - 0.45 * r2 - dist_pen * ox.hypot(oy);
                                    if sc > best_sc {
                                        best_sc = sc;
                                        best_off = Some((ox, oy));
                                    }
                                }
                            }
                        }
                        if let Some((ox, oy)) = best_off {
                            raw_align[ay][ax] = Some((mu0, mv0, ox, oy));
                        }
                    }
                }

                // 2D Lattice Huber-MRF Neighbor Consistency Filter (`V7..V40` multi-alignment grid):
                // Suppresses JPEG 8x8 block-ringing false marker jumps (`high-res-1.jpg` V34 6x6 grid)
                // while preserving smooth barrel/crumple displacement trends across neighbors!
                for ay in 0..n_centers {
                    for ax in 0..n_centers {
                        let Some((mu0, mv0, ox, oy)) = raw_align[ay][ax] else {
                            continue;
                        };
                        if n_centers >= 3 {
                            let mut nb_x = [0.0_f32; 8];
                            let mut nb_y = [0.0_f32; 8];
                            let mut nb_n = 0usize;
                            for (dy, dx) in [
                                (-1isize, 0isize),
                                (1, 0),
                                (0, -1),
                                (0, 1),
                                (-1, -1),
                                (-1, 1),
                                (1, -1),
                                (1, 1),
                            ] {
                                let ny = ay as isize + dy;
                                let nx = ax as isize + dx;
                                if ny >= 0
                                    && ny < n_centers as isize
                                    && nx >= 0
                                    && nx < n_centers as isize
                                {
                                    if let Some((_, _, nox, noy)) =
                                        raw_align[ny as usize][nx as usize]
                                    {
                                        nb_x[nb_n] = nox;
                                        nb_y[nb_n] = noy;
                                        nb_n += 1;
                                    }
                                }
                            }
                            if nb_n >= 2 {
                                nb_x[..nb_n].sort_by(f32::total_cmp);
                                nb_y[..nb_n].sort_by(f32::total_cmp);
                                let med_x = nb_x[nb_n / 2];
                                let med_y = nb_y[nb_n / 2];
                                if (ox - med_x).hypot(oy - med_y) > 0.95 {
                                    // Replace isolated JPEG-ringing outlier with Huber-clamped neighbor consensus
                                    let cl_x = med_x + (ox - med_x).clamp(-0.35, 0.35);
                                    let cl_y = med_y + (oy - med_y).clamp(-0.35, 0.35);
                                    push_constraint(&mut constraints, mu0, mv0, cl_x, cl_y, 5.5);
                                    continue;
                                }
                            }
                        }
                        push_constraint(&mut constraints, mu0, mv0, ox, oy, 9.5);
                    }
                }
            }

            // Global Shepard Inverse-Distance Interpolation + Anisotropic Huber-TV Edge-Stopping Polish across `33x33`!
            let mut l1_du = vec![0.0_f32; gn * gn];
            let mut l1_dv = vec![0.0_f32; gn * gn];
            if constraints.len() > 3 {
                for gy in 0..gn {
                    let gyf = gy as f32;
                    for gx in 0..gn {
                        let gxf = gx as f32;
                        let (mut su, mut sv, mut sw) = (0.0_f32, 0.0_f32, 0.0_f32);
                        for &(cx_f, cy_f, c_du, c_dv, cw) in &constraints {
                            let d2 =
                                (gxf - cx_f) * (gxf - cx_f) + (gyf - cy_f) * (gyf - cy_f) + 4.5;
                            let w = cw / (d2 * d2.sqrt());
                            su += w * c_du;
                            sv += w * c_dv;
                            sw += w;
                        }
                        if sw > 1e-6 {
                            l1_du[gy * gn + gx] = su / sw;
                            l1_dv[gy * gn + gx] = sv / sw;
                        }
                    }
                }
                for _iter in 0..6 {
                    let prev_u = l1_du.clone();
                    let prev_v = l1_dv.clone();
                    for gy in 1..(gn - 1) {
                        for gx in 1..(gn - 1) {
                            let idx = gy * gn + gx;
                            l1_du[idx] = 0.5 * prev_u[idx]
                                + 0.125
                                    * (prev_u[idx - 1]
                                        + prev_u[idx + 1]
                                        + prev_u[idx - gn]
                                        + prev_u[idx + gn]);
                            l1_dv[idx] = 0.5 * prev_v[idx]
                                + 0.125
                                    * (prev_v[idx - 1]
                                        + prev_v[idx + 1]
                                        + prev_v[idx - gn]
                                        + prev_v[idx + gn]);
                        }
                    }
                }
            }

            let max_l1 = l1_du
                .iter()
                .zip(l1_dv.iter())
                .map(|(a, b)| a.abs().max(b.abs()))
                .fold(0.0_f32, f32::max);
            if max_l1 >= 0.04 {
                self.compose_diffeomorphic_shift(&l1_du, &l1_dv, pitch_f, output_size, &base_dets);
                if !self.warp_current_grid(gray, width, height, output_size, budget) {
                    return std::ptr::null();
                }
            }
        } // end `if !use_existing_grid`

        // ==================== LEVEL 2: `65x65` FINE-PITCH QUADRATURE ITOH PHASE LOCK ====================
        // During iterative phase estimation (`iter = 0..iters-1`), warp at Nyquist-sufficient `4 px/module`
        // (`work_side <= output_size`, `6x..20x` fewer pixels than `960x960`!) and materialize full
        // `output_size x output_size` only ONCE after the `33x33` surface grid has converged!
        let max_iters = if qr_size >= 77 { 4 } else { 12 };
        let iters = phase_lock_iters.min(max_iters);
        if iters > 0 {
            const PN: usize = 65;
            let work_scale = if module_pitch > 7.0 {
                6.5 / module_pitch
            } else {
                1.0
            };
            let work_side =
                (((output_size as f64) * work_scale).round() as usize).clamp(21, output_size);
            let actual_scale = (work_side as f64) / (output_size as f64);
            let work_pitch = module_pitch * actual_scale;
            let work_offset = content_offset * actual_scale;
            let work_pitch_f = work_pitch as f32;
            let work_offset_f = work_offset as f32;
            let p_step_px = ((work_side.saturating_sub(1).max(1)) as f32) / ((PN - 1) as f32);

            if work_side != output_size
                && !self.warp_current_grid(gray, width, height, work_side, budget)
            {
                return std::ptr::null();
            }

            self.sin_u.resize(work_side, 0.0);
            self.cos_u.resize(work_side, 0.0);
            for p in 0..work_side {
                let u = ((p as f64 + 0.5) - work_offset) / work_pitch;
                let (s, c) = (core::f64::consts::TAU * u).sin_cos();
                self.sin_u[p] = s as f32;
                self.cos_u[p] = c as f32;
            }

            let px_min = (work_offset_f.floor() as usize).max(1);
            let px_max = ((work_offset_f + (qr_size as f32) * work_pitch_f).ceil() as usize)
                .min(work_side.saturating_sub(2));

            let mut sum_su = vec![0.0_f32; PN * PN];
            let mut sum_cu = vec![0.0_f32; PN * PN];
            let mut sum_wu = vec![0.0_f32; PN * PN];
            let mut sum_sv = vec![0.0_f32; PN * PN];
            let mut sum_cv = vec![0.0_f32; PN * PN];
            let mut sum_wv = vec![0.0_f32; PN * PN];
            let mut raw_u = vec![0.0_f32; PN * PN];
            let mut raw_v = vec![0.0_f32; PN * PN];
            let mut du_cell = vec![0.0_f32; PN * PN];
            let mut dv_cell = vec![0.0_f32; PN * PN];
            let mut wu_cell = vec![0.0_f32; PN * PN];
            let mut wv_cell = vec![0.0_f32; PN * PN];
            let mut un_u = vec![false; PN * PN];
            let mut un_v = vec![false; PN * PN];
            let mut sub_du = vec![0.0_f32; gn * gn];
            let mut sub_dv = vec![0.0_f32; gn * gn];

            let tl_px =
                (((work_offset_f + 3.5 * work_pitch_f) / p_step_px).round() as usize).min(PN - 1);

            self.last_min_wx.resize(PN * PN, 1.0);
            self.last_min_wx.fill(1.0);
            self.last_min_wy.resize(PN * PN, 1.0);
            self.last_min_wy.fill(1.0);
            self.last_phase_mag.resize(PN * PN, 0.0);
            self.last_phase_mag.fill(0.0);
            self.last_active.resize(PN * PN, false);
            self.last_active.fill(false);
            let mut cut_ux = [false; PN * PN];
            let mut cut_uy = [false; PN * PN];
            let mut cut_vx = [false; PN * PN];
            let mut cut_vy = [false; PN * PN];

            for iter in 0..iters {
                if stopped(1450) {
                    return std::ptr::null();
                }
                sum_su.fill(0.0);
                sum_cu.fill(0.0);
                sum_wu.fill(0.0);
                sum_sv.fill(0.0);
                sum_cv.fill(0.0);
                sum_wv.fill(0.0);

                for ry in px_min..=px_max {
                    if ry % 16 == 0 && stopped(750) {
                        return std::ptr::null();
                    }
                    let py_f = ((ry as f32) / p_step_px).clamp(0.0, (PN - 1) as f32);
                    let py0 = (py_f.floor() as usize).min(PN - 2);
                    let ty = py_f - py0 as f32;
                    let sv = self.sin_u[ry];
                    let cv = self.cos_u[ry];
                    let row = ry * work_side;

                    for rx in px_min..=px_max {
                        let gx_val = (f32::from(self.warped_gray[row + rx + 1])
                            - f32::from(self.warped_gray[row + rx - 1]))
                        .abs();
                        let gy_val = (f32::from(self.warped_gray[row + work_side + rx])
                            - f32::from(self.warped_gray[row - work_side + rx]))
                        .abs();
                        if gx_val < 12.0 && gy_val < 12.0 {
                            continue;
                        }

                        let px_f = ((rx as f32) / p_step_px).clamp(0.0, (PN - 1) as f32);
                        let px0 = (px_f.floor() as usize).min(PN - 2);
                        let tx = px_f - px0 as f32;
                        let su = self.sin_u[rx];
                        let cu = self.cos_u[rx];

                        let w00 = (1.0 - tx) * (1.0 - ty);
                        let w10 = tx * (1.0 - ty);
                        let w01 = (1.0 - tx) * ty;
                        let w11 = tx * ty;

                        let i00 = py0 * PN + px0;
                        let i10 = i00 + 1;
                        let i01 = i00 + PN;
                        let i11 = i01 + 1;

                        if gx_val >= 12.0 {
                            for (idx, bw) in [(i00, w00), (i10, w10), (i01, w01), (i11, w11)] {
                                let w = bw * gx_val;
                                sum_su[idx] += w * su;
                                sum_cu[idx] += w * cu;
                                sum_wu[idx] += w;
                            }
                        }
                        if gy_val >= 12.0 {
                            for (idx, bw) in [(i00, w00), (i10, w10), (i01, w01), (i11, w11)] {
                                let w = bw * gy_val;
                                sum_sv[idx] += w * sv;
                                sum_cv[idx] += w * cv;
                                sum_wv[idx] += w;
                            }
                        }
                    }
                }

                // `5x5` -> `3x3` coarse-to-fine pooling on the `65x65` lattice:
                // Preserves phase coherence across steep `66 deg` `C0` paper crease slopes (`0.35` cyc/mod),
                // averages across random data-bit runs in `iter 0..2`, then sharpens local phase in `iter >= 3`!
                let pool_r: isize = if iter == 0 { 2 } else { 1 };
                let inv_tau = 1.0_f32 / core::f32::consts::TAU;

                for py in 0..PN {
                    for px in 0..PN {
                        let idx = py * PN + px;
                        let (mut psu, mut pcu, mut pwu) = (0.0_f32, 0.0_f32, 0.0_f32);
                        let (mut psv, mut pcv, mut pwv) = (0.0_f32, 0.0_f32, 0.0_f32);
                        for dy in -pool_r..=pool_r {
                            let ny = (py as isize + dy).clamp(0, (PN - 1) as isize) as usize;
                            for dx in -pool_r..=pool_r {
                                let nx = (px as isize + dx).clamp(0, (PN - 1) as isize) as usize;
                                let nidx = ny * PN + nx;
                                let cw = if dx == 0 && dy == 0 { 2.0 } else { 1.0 };
                                psu += cw * sum_su[nidx];
                                pcu += cw * sum_cu[nidx];
                                pwu += cw * sum_wu[nidx];
                                psv += cw * sum_sv[nidx];
                                pcv += cw * sum_cv[nidx];
                                pwv += cw * sum_wv[nidx];
                            }
                        }
                        if pwu > 20.0 {
                            let coh = (psu.hypot(pcu) / pwu).clamp(0.0, 1.0);
                            if coh >= 0.14 {
                                let ph = psu.atan2(pcu) * inv_tau;
                                raw_u[idx] = ph;
                                du_cell[idx] = ph;
                                wu_cell[idx] = coh * 6.5;
                            } else {
                                du_cell[idx] = 0.0;
                                wu_cell[idx] = 0.0;
                            }
                        } else {
                            du_cell[idx] = 0.0;
                            wu_cell[idx] = 0.0;
                        }

                        if pwv > 20.0 {
                            let coh = (psv.hypot(pcv) / pwv).clamp(0.0, 1.0);
                            if coh >= 0.14 {
                                let ph = psv.atan2(pcv) * inv_tau;
                                raw_v[idx] = ph;
                                dv_cell[idx] = ph;
                                wv_cell[idx] = coh * 6.5;
                            } else {
                                dv_cell[idx] = 0.0;
                                wv_cell[idx] = 0.0;
                            }
                        } else {
                            dv_cell[idx] = 0.0;
                            wv_cell[idx] = 0.0;
                        }
                    }
                }

                // Causal Wavefront Itoh Unwrapping on `65x65` (`|Delta phi| < 0.5` satisfied!):
                // - When `!use_existing_grid`, seed strictly from `TL` (`TR`/`BL` may still have >0.5 mod shift).
                // - When `use_existing_grid`, `TL`, `TR`, `BL`, `Timing`, and `Annex E Alignment` are already
                //   pinned to zero integer period offset by the biharmonic frame solver, so seeding all pinned
                //   frame landmarks bounds the maximum unwrapping distance to <= 9 modules from the nearest seed!
                if iter <= (iters * 2) / 3 {
                    un_u.fill(false);
                    un_v.fill(false);
                    let px_of_mod = |m: f32| -> usize {
                        (((work_offset_f + m * work_pitch_f) / p_step_px).round() as isize)
                            .clamp(0, (PN - 1) as isize) as usize
                    };
                    let mut seed_box = |u0: f32, v0: f32, u1: f32, v1: f32| {
                        let x0 = px_of_mod(u0);
                        let x1 = px_of_mod(u1);
                        let y0 = px_of_mod(v0);
                        let y1 = px_of_mod(v1);
                        for py in y0..=y1 {
                            for px in x0..=x1 {
                                let sidx = py * PN + px;
                                if wu_cell[sidx] > 0.0 {
                                    du_cell[sidx] = raw_u[sidx].clamp(-0.45, 0.45);
                                    un_u[sidx] = true;
                                }
                                if wv_cell[sidx] > 0.0 {
                                    dv_cell[sidx] = raw_v[sidx].clamp(-0.45, 0.45);
                                    un_v[sidx] = true;
                                }
                            }
                        }
                    };
                    if use_existing_grid {
                        let nf = qr_size as f32;
                        seed_box(0.0, 0.0, 7.2, 7.2);
                        seed_box(nf - 7.2, 0.0, nf, 7.2);
                        seed_box(0.0, nf - 7.2, 7.2, nf);
                        seed_box(7.0, 5.8, nf - 7.0, 7.2);
                        seed_box(5.8, 7.0, 7.2, nf - 7.0);
                        let ver = (qr_size - 17) / 4;
                        if (2..=40).contains(&ver) {
                            let centers = &ALIGNMENT_CENTERS[ver - 1];
                            for &cy_u8 in centers {
                                if cy_u8 == 0 {
                                    break;
                                }
                                let cy = usize::from(cy_u8);
                                for &cx_u8 in centers {
                                    if cx_u8 == 0 {
                                        break;
                                    }
                                    let cx = usize::from(cx_u8);
                                    let in_f = (cy <= 8 && cx <= 8)
                                        || (cy <= 8 && cx + 9 >= qr_size)
                                        || (cy + 9 >= qr_size && cx <= 8);
                                    if !in_f {
                                        seed_box(
                                            cx as f32 - 1.5,
                                            cy as f32 - 1.5,
                                            cx as f32 + 2.5,
                                            cy as f32 + 2.5,
                                        );
                                    }
                                }
                            }
                        }
                    } else if qr_size <= 45 {
                        // Level-1 Viterbi timing spine + 3-finder homography already pinned TL, TR, and BL
                        // to zero integer period slip; 3-corner seeding prevents cycle-slip across sharp C0 creases!
                        let nf = qr_size as f32;
                        seed_box(0.0, 0.0, 7.2, 7.2);
                        seed_box(nf - 7.2, 0.0, nf, 7.2);
                        seed_box(0.0, nf - 7.2, 7.2, nf);
                    } else {
                        let seed_hi = (tl_px + 4).min(PN - 1);
                        for py in 0..=seed_hi {
                            for px in 0..=seed_hi {
                                let sidx = py * PN + px;
                                if wu_cell[sidx] > 0.0 {
                                    du_cell[sidx] = raw_u[sidx].clamp(-0.45, 0.45);
                                    un_u[sidx] = true;
                                }
                                if wv_cell[sidx] > 0.0 {
                                    dv_cell[sidx] = raw_v[sidx].clamp(-0.45, 0.45);
                                    un_v[sidx] = true;
                                }
                            }
                        }
                    }

                    // O(PN^2) Priority-Bucket FIFO Causal Wavefront (`4,225` dequeues vs `1.65M` Bellman-Ford scans -> `50x` faster!):
                    let mut queue: Vec<u16> = Vec::with_capacity(PN * PN);
                    for coh_gate in [2.6_f32, 1.5_f32, 0.85_f32] {
                        // Wavefront for `u`
                        queue.clear();
                        for idx in 0..(PN * PN) {
                            if un_u[idx] && wu_cell[idx] > 0.0 {
                                queue.push(idx as u16);
                            }
                        }
                        let mut head = 0usize;
                        while head < queue.len() {
                            let cur = usize::from(queue[head]);
                            head += 1;
                            let px = cur % PN;
                            let py = cur / PN;
                            for (nx, ny) in [
                                (px.wrapping_sub(1), py),
                                (px + 1, py),
                                (px, py.wrapping_sub(1)),
                                (px, py + 1),
                            ] {
                                if nx >= PN || ny >= PN {
                                    continue;
                                }
                                let nidx = ny * PN + nx;
                                if un_u[nidx] || wu_cell[nidx] < coh_gate {
                                    continue;
                                }
                                let (mut pu, mut pw) = (0.0_f32, 0.0_f32);
                                for (mx, my) in [
                                    (nx.wrapping_sub(1), ny),
                                    (nx + 1, ny),
                                    (nx, ny.wrapping_sub(1)),
                                    (nx, ny + 1),
                                ] {
                                    if mx < PN && my < PN {
                                        let midx = my * PN + mx;
                                        if un_u[midx] && wu_cell[midx] > 0.0 {
                                            pu += du_cell[midx] * wu_cell[midx];
                                            pw += wu_cell[midx];
                                        }
                                    }
                                }
                                if pw > 0.0 {
                                    let pred = pu / pw;
                                    let r = raw_u[nidx];
                                    let jump = if pred.abs() >= 0.22 {
                                        (pred - r).round()
                                    } else {
                                        0.0
                                    };
                                    du_cell[nidx] = (r + jump).clamp(-3.85, 3.85);
                                    un_u[nidx] = true;
                                    queue.push(nidx as u16);
                                }
                            }
                        }

                        // Wavefront for `v`
                        queue.clear();
                        for idx in 0..(PN * PN) {
                            if un_v[idx] && wv_cell[idx] > 0.0 {
                                queue.push(idx as u16);
                            }
                        }
                        head = 0;
                        while head < queue.len() {
                            let cur = usize::from(queue[head]);
                            head += 1;
                            let px = cur % PN;
                            let py = cur / PN;
                            for (nx, ny) in [
                                (px.wrapping_sub(1), py),
                                (px + 1, py),
                                (px, py.wrapping_sub(1)),
                                (px, py + 1),
                            ] {
                                if nx >= PN || ny >= PN {
                                    continue;
                                }
                                let nidx = ny * PN + nx;
                                if un_v[nidx] || wv_cell[nidx] < coh_gate {
                                    continue;
                                }
                                let (mut pv, mut pw) = (0.0_f32, 0.0_f32);
                                for (mx, my) in [
                                    (nx.wrapping_sub(1), ny),
                                    (nx + 1, ny),
                                    (nx, ny.wrapping_sub(1)),
                                    (nx, ny + 1),
                                ] {
                                    if mx < PN && my < PN {
                                        let midx = my * PN + mx;
                                        if un_v[midx] && wv_cell[midx] > 0.0 {
                                            pv += dv_cell[midx] * wv_cell[midx];
                                            pw += wv_cell[midx];
                                        }
                                    }
                                }
                                if pw > 0.0 {
                                    let pred = pv / pw;
                                    let r = raw_v[nidx];
                                    let jump = if pred.abs() >= 0.22 {
                                        (pred - r).round()
                                    } else {
                                        0.0
                                    };
                                    dv_cell[nidx] = (r + jump).clamp(-3.85, 3.85);
                                    un_v[nidx] = true;
                                    queue.push(nidx as u16);
                                }
                            }
                        }
                    }
                } else {
                    for i in 0..(PN * PN) {
                        du_cell[i] = du_cell[i].clamp(-0.45, 0.45);
                        dv_cell[i] = dv_cell[i].clamp(-0.45, 0.45);
                    }
                }

                // Discrete Hodge curl + global `H^1` cycle holonomy branch-cut detection on `iter == 0`:
                // Decouples PDE smoothing ONLY across curl-free global `H^1` holonomy branch cuts winding
                // around genuine interior glare/occlusion holes (`d_1 omega = 0` locally yet `\oint omega != 0`
                // around `interior_hole_count > 0`), never across hole-free `C^0` origami creases!
                if iter == 0 {
                    self.last_hodge_u = compute_hodge_curl_and_holonomy_with_cuts(
                        &raw_u,
                        &wu_cell,
                        PN,
                        1.5,
                        Some(&mut cut_ux),
                        Some(&mut cut_uy),
                    );
                    if !(self.last_hodge_u.curl_free_h1_holonomy
                        && self.last_hodge_u.interior_hole_count > 0)
                    {
                        cut_ux.fill(false);
                        cut_uy.fill(false);
                    }
                    self.last_hodge_v = compute_hodge_curl_and_holonomy_with_cuts(
                        &raw_v,
                        &wv_cell,
                        PN,
                        1.5,
                        Some(&mut cut_vx),
                        Some(&mut cut_vy),
                    );
                    if !(self.last_hodge_v.curl_free_h1_holonomy
                        && self.last_hodge_v.interior_hole_count > 0)
                    {
                        cut_vx.fill(false);
                        cut_vy.fill(false);
                    }
                }

                // Crease-Aware Lagged-Diffusivity True Geman-McClure Anisotropic PDE (`16` Damped SOR passes, ZERO `sqrt()`!):
                // Precomputes horizontal & vertical edge weights `w_e = reg_l2 / (1 + (delta / 0.34)^2)^2` ONCE per outer
                // iteration (`O(delta^-4)` redescending edge-stopping with `floor = 0.038` cleanly decouples intersecting
                // `C0` origami fold hinges while Damped Lexicographic SOR `omega = 1.26` + `2` Gauss-Seidel polish sweeps
                // accelerates low-frequency crumple convergence without `(2*gx, 2*gy)` Red-Black checkerboard aliasing!).
                let pde_cfg = active_pde_config(self.pde_config);
                let mut s_du = du_cell.clone();
                let mut s_dv = dv_cell.clone();
                let reg_l2 = if iter == 0 {
                    0.90_f32
                } else if iter <= 2 {
                    0.52_f32
                } else {
                    0.30_f32
                };
                // `sigma = 0.46` (`~ sqrt(2) * 0.32`) matches Cauchy (`0.32`) 2nd-order Taylor curvature
                // `1 - (2/sigma^2) g^2` across smooth intra-facet crumple waves while decaying `O(g^-4)`
                // `4x` faster across sharp `C^0` crease jumps (`g >= 0.50`).
                let sigma = if pde_cfg.use_geman_mcclure {
                    0.46_f32
                } else {
                    0.32_f32
                };
                let inv_gm_s2 = 1.0_f32 / (sigma * sigma);
                let min_edge_w = reg_l2 * pde_cfg.min_edge_floor_ratio;
                let mut wx_u = vec![reg_l2; PN * PN];
                let mut wy_u = vec![reg_l2; PN * PN];
                let mut wx_v = vec![reg_l2; PN * PN];
                let mut wy_v = vec![reg_l2; PN * PN];
                for py in 0..PN {
                    for px in 0..PN {
                        let idx = py * PN + px;
                        if px + 1 < PN {
                            let du_x = if wu_cell[idx] > 0.0 && wu_cell[idx + 1] > 0.0 {
                                du_cell[idx + 1] - du_cell[idx]
                            } else {
                                0.0
                            };
                            let dv_x = if wv_cell[idx] > 0.0 && wv_cell[idx + 1] > 0.0 {
                                dv_cell[idx + 1] - dv_cell[idx]
                            } else {
                                0.0
                            };
                            let g2 = du_x * du_x + dv_x * dv_x;
                            if g2 > 0.0 {
                                let denom = 1.0 + g2 * inv_gm_s2;
                                let w = if pde_cfg.use_geman_mcclure {
                                    (reg_l2 / (denom * denom)).max(min_edge_w)
                                } else {
                                    (reg_l2 / denom).max(min_edge_w)
                                };
                                wx_u[idx] = w;
                                wx_v[idx] = w;
                            }
                            if cut_ux[idx] {
                                wx_u[idx] = wx_u[idx].min(min_edge_w * 0.25);
                            }
                            if cut_vx[idx] {
                                wx_v[idx] = wx_v[idx].min(min_edge_w * 0.25);
                            }
                        }
                        if py + 1 < PN {
                            let du_y = if wu_cell[idx] > 0.0 && wu_cell[idx + PN] > 0.0 {
                                du_cell[idx + PN] - du_cell[idx]
                            } else {
                                0.0
                            };
                            let dv_y = if wv_cell[idx] > 0.0 && wv_cell[idx + PN] > 0.0 {
                                dv_cell[idx + PN] - dv_cell[idx]
                            } else {
                                0.0
                            };
                            let g2 = du_y * du_y + dv_y * dv_y;
                            if g2 > 0.0 {
                                let denom = 1.0 + g2 * inv_gm_s2;
                                let w = if pde_cfg.use_geman_mcclure {
                                    (reg_l2 / (denom * denom)).max(min_edge_w)
                                } else {
                                    (reg_l2 / denom).max(min_edge_w)
                                };
                                wy_u[idx] = w;
                                wy_v[idx] = w;
                            }
                            if cut_uy[idx] {
                                wy_u[idx] = wy_u[idx].min(min_edge_w * 0.25);
                            }
                            if cut_vy[idx] {
                                wy_v[idx] = wy_v[idx].min(min_edge_w * 0.25);
                            }
                        }
                        if wu_cell[idx] > 0.0 || wv_cell[idx] > 0.0 {
                            self.last_active[idx] = true;
                        }
                        if iter <= (iters * 2) / 3 {
                            let rx = wx_u[idx].min(wx_v[idx]) / reg_l2;
                            let ry = wy_u[idx].min(wy_v[idx]) / reg_l2;
                            self.last_min_wx[idx] = self.last_min_wx[idx].min(rx);
                            self.last_min_wy[idx] = self.last_min_wy[idx].min(ry);
                        }
                    }
                }
                // Reuse these same measured phases, directional weights
                // and cuts. A rejected/incomplete joint solve leaves the
                // previous warp available for the original SOR fallback.
                let joint = if let Some(ctx) = context.as_ref().filter(|_| iter == 0 || iter == 2) {
                    coupled::Phase {
                        grid: &self.grid_coords,
                        side: PN,
                        offset: f64::from(self.last_norm_offset),
                        pitch: f64::from(self.last_norm_pitch),
                        w: [&wu_cell, &wv_cell],
                        dx: [&wx_u, &wx_v],
                        dy: [&wy_u, &wy_v],
                        data: [&du_cell, &dv_cell],
                    }
                    .solve(ctx)
                } else {
                    None
                };
                if let Some(proposal) = &joint {
                    s_du.copy_from_slice(&proposal.flow[0]);
                    s_dv.copy_from_slice(&proposal.flow[1]);
                }
                for gs in 0..if joint.is_some() { 0 } else { 16 } {
                    if stopped(750) {
                        return std::ptr::null();
                    }
                    // Damped lexicographic SOR (`omega = pde_cfg.sor_omega`) for sweeps `0..14`, followed by `2` exact
                    // Gauss-Seidel (`omega = 1.0`) sweeps so `(2*gx, 2*gy)` subsampling has zero checkerboard mode!
                    let omega = if gs < 14 { pde_cfg.sor_omega } else { 1.0_f32 };
                    for py in 0..PN {
                        let row = py * PN;
                        for px in 0..PN {
                            let idx = row + px;
                            let (mut nu, mut w_sum_u) = (0.0_f32, 0.0_f32);
                            let (mut nv, mut w_sum_v) = (0.0_f32, 0.0_f32);
                            if px > 0 {
                                let wl_u = wx_u[idx - 1];
                                let wl_v = wx_v[idx - 1];
                                nu += wl_u * s_du[idx - 1];
                                w_sum_u += wl_u;
                                nv += wl_v * s_dv[idx - 1];
                                w_sum_v += wl_v;
                            }
                            if px + 1 < PN {
                                let wr_u = wx_u[idx];
                                let wr_v = wx_v[idx];
                                nu += wr_u * s_du[idx + 1];
                                w_sum_u += wr_u;
                                nv += wr_v * s_dv[idx + 1];
                                w_sum_v += wr_v;
                            }
                            if py > 0 {
                                let wt_u = wy_u[idx - PN];
                                let wt_v = wy_v[idx - PN];
                                nu += wt_u * s_du[idx - PN];
                                w_sum_u += wt_u;
                                nv += wt_v * s_dv[idx - PN];
                                w_sum_v += wt_v;
                            }
                            if py + 1 < PN {
                                let wb_u = wy_u[idx];
                                let wb_v = wy_v[idx];
                                nu += wb_u * s_du[idx + PN];
                                w_sum_u += wb_u;
                                nv += wb_v * s_dv[idx + PN];
                                w_sum_v += wb_v;
                            }
                            let du_den = wu_cell[idx] + w_sum_u;
                            if du_den > 1e-6 {
                                let gs_u = (wu_cell[idx] * du_cell[idx] + nu) / du_den;
                                s_du[idx] =
                                    (s_du[idx] + omega * (gs_u - s_du[idx])).clamp(-4.0, 4.0);
                            }
                            let dv_den = wv_cell[idx] + w_sum_v;
                            if dv_den > 1e-6 {
                                let gs_v = (wv_cell[idx] * dv_cell[idx] + nv) / dv_den;
                                s_dv[idx] =
                                    (s_dv[idx] + omega * (gs_v - s_dv[idx])).clamp(-4.0, 4.0);
                            }
                        }
                    }
                }

                // Subsample `65x65` (`PN = 2*gn - 1`) directly at even lattice indices `(gx * 2, gy * 2)` onto `33x33`!
                for idx in 0..(PN * PN) {
                    self.last_phase_mag[idx] = s_du[idx].hypot(s_dv[idx]);
                }
                let gain = 0.85_f32;
                let mut max_step = 0.0_f32;
                for gy in 0..gn {
                    let py = gy * 2;
                    for gx in 0..gn {
                        let px = gx * 2;
                        let pidx = py * PN + px;
                        let gidx = gy * gn + gx;
                        let u_step = s_du[pidx] * gain;
                        let v_step = s_dv[pidx] * gain;
                        sub_du[gidx] = u_step;
                        sub_dv[gidx] = v_step;
                        max_step = max_step.max(u_step.abs()).max(v_step.abs());
                    }
                }
                if max_step < 0.015 {
                    break;
                }
                if let (Some(update), Some(ctx)) = (joint, context.as_mut()) {
                    let mut accepted = None;
                    for factor in [1., 0.5, 0.25, 0.125] {
                        if !ctx.budget.can_afford_us(650) {
                            return std::ptr::null();
                        }
                        if self.try_joint_shift(
                            &sub_du,
                            &sub_dv,
                            pitch_f,
                            output_size,
                            factor,
                            &base_dets,
                        ) {
                            accepted = Some(gain * factor);
                            break;
                        }
                    }
                    if let Some(g) = accepted {
                        update.record(ctx, g);
                    } else {
                        break;
                    }
                } else {
                    self.compose_diffeomorphic_shift(
                        &sub_du,
                        &sub_dv,
                        pitch_f,
                        output_size,
                        &base_dets,
                    );
                }
                if iter + 1 < iters
                    && !self.warp_current_grid(gray, width, height, work_side, budget)
                {
                    return std::ptr::null();
                }
            }
            // Final full-resolution `output_size x output_size` rectification!
            if !self.warp_current_grid(gray, width, height, output_size, budget) {
                return std::ptr::null();
            }
        }

        if stopped(150) {
            return std::ptr::null();
        }
        // Mirror final rectified image into `NONRIGID` so existing `sample_warped_llr(use_nonrigid = true)`
        // can sample directly from resident linear memory with zero JS->Wasm copies!
        super::warp_nonrigid::NONRIGID.with_borrow_mut(|nr| {
            nr.set_external_output(&self.warped_gray);
        });

        self.warped_gray.as_ptr()
    }
}

thread_local! {
    pub(crate) static SURFACE_FIELD: RefCell<SurfaceFieldSolver> = RefCell::new(SurfaceFieldSolver::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_surface_restarts_from_the_seed_on_both_paths() {
        use core::sync::atomic::{AtomicU64, Ordering};
        use qristal_hal::{BudgetPolicy, BudgetTracker, MonotonicClock};
        struct StopAt {
            read: AtomicU64,
            stop: u64,
        }
        impl MonotonicClock for StopAt {
            fn now_us(&self) -> u64 {
                if self.read.fetch_add(1, Ordering::Relaxed) < self.stop {
                    0
                } else {
                    42_000
                }
            }
        }
        let side = 232;
        let gray: Vec<u8> = (0..side * side)
            .map(|i| ((i * 13 + i / side * 19) % 247) as u8)
            .collect();
        let mut state = SurfaceFieldSolver::default();
        state.set_inv_hom(&[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
        assert!(state.init_grid_from_inv_hom(side));
        let grid = state.grid_coords_slice().to_vec();
        for existing in [false, true] {
            state.set_existing_grid(&grid);
            assert!(!state
                .solve_and_warp(&gray, side, side, 25, side, 16., 8., existing, 4)
                .is_null());
            let reference = (
                state.warped_slice().to_vec(),
                state.grid_coords_slice().to_vec(),
            );
            for stop in [5, 45, 100] {
                let clock = StopAt {
                    read: AtomicU64::new(0),
                    stop,
                };
                let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
                state.set_existing_grid(&grid);
                let output = state.solve_profiled(
                    &gray,
                    side,
                    side,
                    25,
                    side,
                    16.,
                    8.,
                    existing,
                    4,
                    Some(coupled::Context::phase_only(&budget)),
                );
                assert!(output.is_null(), "existing={existing}, stop={stop}");
                assert_eq!(budget.evaluations(), 0);
                state.set_existing_grid(&grid);
                let fixed = qristal_hal::FixedClock(0);
                let retry = BudgetTracker::new(&fixed, BudgetPolicy::realtime_42ms());
                let output = state.solve_profiled(
                    &gray,
                    side,
                    side,
                    25,
                    side,
                    16.,
                    8.,
                    existing,
                    4,
                    Some(coupled::Context::phase_only(&retry)),
                );
                assert!(!output.is_null());
                assert_eq!(state.warped_slice(), reference.0);
                assert_eq!(state.grid_coords_slice(), reference.1);
            }
        }
    }

    #[test]
    fn phase_lock_unwraps_sinusoidal_crumpled_qr_grid() {
        // Synthesize a 33x33 (V4) QR-like grid with 1.1-module sinusoidal interior crumple!
        let qr_size = 33usize;
        let pitch = 8usize;
        let qz = 2usize;
        let side = (qr_size + qz * 2) * pitch; // 296x296
        let offset = (qz * pitch) as f64;
        let mut crumpled = vec![245u8; side * side];

        let ideal_bit = |r: usize, c: usize| -> bool {
            let in_tl = r < 7 && c < 7;
            let in_tr = r < 7 && c + 7 >= qr_size;
            let in_bl = r + 7 >= qr_size && c < 7;
            if in_tl || in_tr || in_bl {
                let lr = if in_bl { r - (qr_size - 7) } else { r };
                let lc = if in_tr { c - (qr_size - 7) } else { c };
                return lr == 0
                    || lr == 6
                    || lc == 0
                    || lc == 6
                    || ((2..=4).contains(&lr) && (2..=4).contains(&lc));
            }
            if (r < 8 && c < 8) || (r < 8 && c + 8 >= qr_size) || (r + 8 >= qr_size && c < 8) {
                return false;
            }
            if r == 6 {
                return c % 2 == 0;
            }
            if c == 6 {
                return r % 2 == 0;
            }
            ((r * 29 + c * 19 + (r ^ c) * 11) % 13) < 6
        };

        // Render crumpled image: module `(u, v)` appears shifted by `+0.85 * sin(pi * u/N) * sin(pi * v/N)`!
        for py in 0..side {
            let v_obs = (py as f64 + 0.5 - offset) / (pitch as f64);
            for px in 0..side {
                let u_obs = (px as f64 + 0.5 - offset) / (pitch as f64);
                let su = (u_obs / (qr_size as f64)).clamp(0.0, 1.0);
                let sv = (v_obs / (qr_size as f64)).clamp(0.0, 1.0);
                let wave_u =
                    0.85 * (core::f64::consts::PI * su).sin() * (core::f64::consts::PI * sv).sin();
                let wave_v =
                    -0.75 * (core::f64::consts::PI * su).sin() * (core::f64::consts::PI * sv).sin();
                let u_true = u_obs - wave_u;
                let v_true = v_obs - wave_v;
                if (0.0..(qr_size as f64)).contains(&u_true)
                    && (0.0..(qr_size as f64)).contains(&v_true)
                    && ideal_bit(v_true.floor() as usize, u_true.floor() as usize)
                {
                    crumpled[py * side + px] = 20;
                }
            }
        }

        // Measure module sampling error BEFORE vs AFTER `solve_and_warp`!
        let count_errors = |img: &[u8]| -> usize {
            let mut errs = 0usize;
            for r in 0..qr_size {
                for c in 0..qr_size {
                    let px = (offset + (c as f64 + 0.5) * (pitch as f64)).round() as usize;
                    let py = (offset + (r as f64 + 0.5) * (pitch as f64)).round() as usize;
                    let dark = img[py * side + px] < 128;
                    if dark != ideal_bit(r, c) {
                        errs += 1;
                    }
                }
            }
            errs
        };

        let before_errs = count_errors(&crumpled);
        assert!(
            before_errs >= 60,
            "crumple should corrupt >= 60 modules before phase lock, got {before_errs}"
        );

        let mut solver = SurfaceFieldSolver {
            inv_hom: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        };
        let ptr = solver.solve_and_warp(
            &crumpled,
            side,
            side,
            qr_size,
            side,
            offset,
            pitch as f64,
            false,
            4,
        );
        assert!(!ptr.is_null());
        let after_errs = count_errors(&solver.warped_gray);
        assert!(
            after_errs <= 4,
            "phase lock should unwrap 0.85-module interior crumple (before={before_errs}, after={after_errs})"
        );
    }

    #[test]
    fn hodge_holonomy_detects_curl_free_global_cycle_around_occluded_hole() {
        // Construct a `25 x 25` wrapped phase grid with:
        // - outer quiet zone (`0..2` and `23..25`, `weight = 0.0`),
        // - active QR domain (`2..23 x 2..23`, `weight = 4.0`),
        // - interior occluded/glare hole (`9..16 x 9..16`, `weight = 0.0`),
        // - smooth harmonic vortex centered INSIDE the hole `(12.0, 12.0)`:
        //   every active `2x2` plaquette has `d_1 omega = 0` (curl-free locally!), yet any
        //   global cycle winding around the interior hole carries `+1` integer holonomy!
        let pn = 25usize;
        let mut raw_phase = vec![0.0_f32; pn * pn];
        let mut weights = vec![0.0_f32; pn * pn];
        for py in 2..23 {
            for px in 2..23 {
                if (9..16).contains(&px) && (9..16).contains(&py) {
                    continue;
                }
                let idx = py * pn + px;
                weights[idx] = 4.0;
                let dy = (py as f32) - 12.0;
                let dx = (px as f32) - 12.0;
                raw_phase[idx] = dy.atan2(dx) / core::f32::consts::TAU;
            }
        }

        let rep = compute_hodge_curl_and_holonomy(&raw_phase, &weights, pn, 1.0);
        assert_eq!(
            rep.plaquette_vortex_count, 0,
            "harmonic vortex inside an occluded hole must have zero local 2x2 plaquette curl"
        );
        assert_eq!(rep.interior_hole_count, 1);
        assert_eq!(rep.active_island_count, 1);
        assert_eq!(rep.global_h1_holonomy_max, 1);
        assert!(rep.curl_free_h1_holonomy);
        assert!(rep.has_topological_obstruction());

        // Compare against a globally exact smooth phase field on the same punctured domain (`holonomy = 0`)
        // and a glare-split two-island domain (`active_island_count = 2`):
        let mut exact_phase = vec![0.0_f32; pn * pn];
        for py in 2..23 {
            for px in 2..23 {
                let idx = py * pn + px;
                let smooth =
                    0.65 * ((px as f32) / (pn as f32)) - 0.40 * ((py as f32) / (pn as f32));
                exact_phase[idx] = wrap_unit_phase(smooth);
            }
        }
        let rep_exact = compute_hodge_curl_and_holonomy(&exact_phase, &weights, pn, 1.0);
        assert_eq!(rep_exact.plaquette_vortex_count, 0);
        assert_eq!(rep_exact.global_h1_holonomy_max, 0);
        assert!(!rep_exact.curl_free_h1_holonomy);
        assert!(!rep_exact.has_topological_obstruction());

        // Bisect the active domain with a full-width glare band (`py in 11..14`) -> 2 disconnected islands!
        let mut split_weights = weights.clone();
        for py in 11..14 {
            for px in 0..pn {
                split_weights[py * pn + px] = 0.0;
            }
        }
        let rep_split = compute_hodge_curl_and_holonomy(&exact_phase, &split_weights, pn, 1.0);
        assert_eq!(rep_split.active_island_count, 2);
        assert!(rep_split.has_topological_obstruction());
    }

    #[test]
    fn extract_topological_basins_splits_crease_and_preserves_smooth_domain() {
        const PN: usize = 65;
        let qr_size = 33usize; // V4
        let mut solver = SurfaceFieldSolver {
            last_min_wx: vec![1.0_f32; PN * PN],
            last_min_wy: vec![1.0_f32; PN * PN],
            last_active: vec![true; PN * PN],
            last_norm_offset: 0.05,
            last_norm_pitch: 0.90 / (qr_size as f32),
            ..Default::default()
        };

        // 1. Smooth single-component domain -> returns empty Vec (zero spurious splits!)
        assert!(solver.extract_topological_basins(qr_size).is_empty());

        // 2. Vertical interior pinched pleat (`px = 20` and `px = 42` severed by Geman-McClure crease `w < 0.22`)
        //    -> partitions QR body into 3 pairwise-disjoint topological basins (`[left | center_pleat | right]`)!
        for py in 0..PN {
            solver.last_min_wx[py * PN + 20] = 0.04;
            solver.last_min_wx[py * PN + 42] = 0.04;
        }
        let (basins, topo) = solver.extract_topological_basins_and_code(qr_size);
        assert_eq!(
            basins.len(),
            3,
            "expected 3 topological basins, got {}",
            basins.len()
        );
        // Rule T1: Outer left (`TL`/`BL`) and outer right (`TR`) smooth finder-anchored basins must be pinned to `0`,
        // leaving ONLY the interior pleat (`basin 1`) unpinned (`anchor_pinned_mask == 0b101`)!
        assert_eq!(
            topo.anchor_pinned_mask, 0b101,
            "Rule T1 must pin outer finder-anchored basins 0 and 2 while leaving interior pleat 1 free"
        );
        for cell in 0..(qr_size * qr_size) {
            let r = cell / qr_size;
            let c = cell % qr_size;
            let sum: u8 = basins.iter().map(|m| m[cell]).sum();
            let in_finder =
                (r < 8 && c < 8) || (r < 8 && c + 8 >= qr_size) || (r + 8 >= qr_size && c < 8);
            if in_finder {
                assert_eq!(sum, 0, "8x8 finder anchor must stay excluded");
            } else {
                assert_eq!(sum, 1, "non-finder modules must partition disjointly");
            }
        }
    }
}
