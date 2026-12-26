//! Bottom-Up Integer Lattice Transport, Pure-Rust Exact Graph-TV Min-Cut Repair, and KKT Dual
//! Persistency Witness (`lattice_transport.rs`, `0` external crates).
//!
//! Operates directly on `VisionEngine`'s existing ROI `SensorPyramid` luma plane (`RawL0` / `RetinexL0`
//! / `HdrL0` / `InvertedL0`) and `k in {3, 2}` already-detected finder seeds:
//! 1. Extracts subpixel interior checkerboard/module corners (`Shi-Tomasi` + iterative Förstner `cornerSubPix`).
//! 2. Disambiguates local `2x2` lattice frames `M_i` from `GL(2, Z)` shears using local 36-bin edge-tangent
//!    histograms over row-indexed edges. The corner neighborhood search uses `CellGrid2D`.
//! 3. Quantizes Itoh-bounded short neighbor displacements (`||M_e^{-1} delta - y_e|| < 0.44`) into integer
//!    jumps `y_e in Z^2` and integrates a minimum-cost spanning forest (`< 0.5 ms`, solves `6/7` multi-folds!).
//! 4. On cross-crease cycle conflicts (`conflicts > 0`), runs exact integer weighted Graph-TV `s-t` min-cut
//!    descent via pure-Rust Dinic max-flow, yielding the exact optimal integer addresses `x*`, KKT edge dual
//!    witness `p*` (`|p_e*| <= w_e`, `div(p*) == 0`, `F(x*) == -y^T p*`), and capped-flow dual slack
//!    persistency `\lambda_c(A, v)` certifying which relative addresses remain invariant under optical
//!    perturbations of excess cost `\Delta`.

mod bands;
mod forest;
mod local_frame;
pub(crate) mod observation;
mod octave;
pub mod optimal_face;
mod reciprocal;
mod reliability;
#[cfg(feature = "observation-study")]
pub(crate) mod reuse;
pub(crate) use bands::Features as LatticeSensor;
pub(crate) use reciprocal::MetricBranch;
#[cfg(feature = "learned-lattice")]
pub(crate) use reciprocal::PhaseObservation;
#[cfg(feature = "learned-lattice")]
mod jumps;
#[cfg(feature = "learned-lattice")]
mod trained;
#[cfg(feature = "learned-lattice")]
mod trained_jumps;
pub use reliability::LatticePolicy;

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use qristal_hal::BudgetTracker;

use crate::geometry::FinderObs;
use crate::pose_graph::compute_dlt_homography;
use crate::scheduler::TwoFinderRole;

/// Compressed cell rows. Neighbourhood visits retain input order within each cell.
struct CellGrid2D {
    origin_x: f64,
    origin_y: f64,
    inv_cell: f64,
    cols: usize,
    rows: usize,
    offsets: Vec<usize>,
    items: Vec<usize>,
}

impl CellGrid2D {
    fn build(pts: &[[f64; 2]], cell_size: f64) -> Self {
        Self::from_positions(pts.iter().copied(), cell_size)
    }

    fn from_positions(
        pts: impl ExactSizeIterator<Item = [f64; 2]> + Clone,
        cell_size: f64,
    ) -> Self {
        if pts.len() == 0 {
            return Self {
                origin_x: 0.0,
                origin_y: 0.0,
                inv_cell: 1.0,
                cols: 1,
                rows: 1,
                offsets: vec![0, 0],
                items: Vec::new(),
            };
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for p in pts.clone() {
            min_x = min_x.min(p[0]);
            min_y = min_y.min(p[1]);
            max_x = max_x.max(p[0]);
            max_y = max_y.max(p[1]);
        }
        let cs = cell_size.max(1e-3);
        let inv_cell = 1.0 / cs;
        let cols = (((max_x - min_x) * inv_cell).floor() as usize + 1).clamp(1, 512);
        let rows = (((max_y - min_y) * inv_cell).floor() as usize + 1).clamp(1, 512);
        let total = cols * rows;
        // Assign each site just once. First accumulate end offsets, then
        // scatter backwards to restore stable order and turn ends into starts.
        let mut offsets = vec![0usize; total + 1];
        let mut cells = Vec::with_capacity(pts.len());
        for p in pts {
            let cx = (((p[0] - min_x) * inv_cell).floor() as usize).min(cols - 1);
            let cy = (((p[1] - min_y) * inv_cell).floor() as usize).min(rows - 1);
            let cell = cy * cols + cx;
            offsets[cell] += 1;
            // Both grid dimensions are capped at 512.
            cells.push(cell as u32);
        }
        for i in 1..=total {
            offsets[i] += offsets[i - 1];
        }
        let mut items = vec![0usize; cells.len()];
        for (idx, &cell) in cells.iter().enumerate().rev() {
            let end = &mut offsets[cell as usize];
            *end -= 1;
            items[*end] = idx;
        }
        Self {
            origin_x: min_x,
            origin_y: min_y,
            inv_cell,
            cols,
            rows,
            offsets,
            items,
        }
    }

    #[inline]
    fn cell_bounds(&self, x: f64, y: f64, radius: f64) -> (usize, usize, usize, usize) {
        let x0 = (((x - radius - self.origin_x) * self.inv_cell).floor() as isize)
            .clamp(0, self.cols as isize - 1) as usize;
        let x1 = (((x + radius - self.origin_x) * self.inv_cell).floor() as isize)
            .clamp(0, self.cols as isize - 1) as usize;
        let y0 = (((y - radius - self.origin_y) * self.inv_cell).floor() as isize)
            .clamp(0, self.rows as isize - 1) as usize;
        let y1 = (((y + radius - self.origin_y) * self.inv_cell).floor() as isize)
            .clamp(0, self.rows as isize - 1) as usize;
        (x0, x1, y0, y1)
    }

    fn for_each_in_radius(&self, x: f64, y: f64, radius: f64, mut f: impl FnMut(usize)) {
        let (x0, x1, y0, y1) = self.cell_bounds(x, y, radius);
        for cy in y0..=y1 {
            let row_off = cy * self.cols;
            // All columns in a row are consecutive in CSR order. One
            // slice also skips empty cells without changing visit order.
            for &idx in &self.items[self.offsets[row_off + x0]..self.offsets[row_off + x1 + 1]] {
                f(idx);
            }
        }
    }
}

/// Finder anchor group `(role_id, outer_7x7_quad, inner_5x5_quad, core_3x3_quad)` in canonical
/// `(TL, TR, BR, BL)` corner order.
#[derive(Clone, Debug)]
pub struct FinderAnchorRings {
    /// `0` = TL `(0, 0)`, `1` = TR `(N-7, 0)`, `2` = BL `(0, N-7)`.
    pub role: u8,
    pub rings: [[[f64; 2]; 4]; 3],
}

/// Complete bottom-up integer lattice transport state for a candidate QR ROI.
#[derive(Clone, Debug)]
pub struct LatticeTransportState {
    pub rough_n: usize,
    pub pitch_px: f64,
    pub tl_center: [f64; 2],
    /// Global finder-frame `2x2` basis `[b00, b01, b10, b11]` mapping `(du, dv)` modules -> pixels.
    pub basis: [f64; 4],
    pub finder_rings: Vec<FinderAnchorRings>,
    /// Extracted subpixel corner coordinates in image pixels.
    pub pts: Vec<[f64; 2]>,
    /// Finder-normalized continuous coordinates `(u, v)`.
    pub z_norm: Vec<[f64; 2]>,
    /// Per-corner local `2x2` lattice frames `[m00, m01, m10, m11]` in finder-normalized space.
    pub local_frames: Vec<[f64; 4]>,
    /// Selected Itoh-bounded observation graph edges `(i, j, du, dv, weight_i64)`.
    pub edges: Vec<(usize, usize, i32, i32, i64)>,
    /// Spanning-forest integer relative addresses per vertex.
    pub tree_addresses: Vec<[i32; 2]>,
    /// Connected component root id per vertex.
    pub component: Vec<usize>,
    /// Number of selected edges disagreeing with spanning-forest addresses.
    pub tree_conflicts: usize,
}

/// Result of exact integer Graph-TV min-cut repair on `LatticeTransportState`.
#[derive(Clone, Debug)]
pub struct MinCutRepairResult {
    pub addresses: Vec<[i32; 2]>,
    pub conflicts: usize,
    pub steps_u: usize,
    pub steps_v: usize,
    /// Per-edge residual tight slack capacity `c_e = 1[res == 0] * (w_e - |p_e*|) >= 0` for `(u, v)`.
    pub tight_slack_u: Vec<i64>,
    pub tight_slack_v: Vec<i64>,
    /// Exact KKT primal-dual certificate verified (`F(x*) == -y^T p*` on both axes).
    pub dual_certified: bool,
}

/// Addressed corner correspondence set `(z_int, p_px, vertex_idx)` after voting component origins
/// against the `1..=3` finder anchor rings for a specific QR matrix size `n`.
#[derive(Clone, Debug)]
pub struct LabeledLatticeSet {
    pub qr_size: usize,
    pub vote_support: usize,
    pub z_int: Vec<[i32; 2]>,
    pub p_px: Vec<[f64; 2]>,
    pub vertex_ids: Vec<usize>,
    /// Per-component majority translation `(du, dv)` for components with `>= 2` anchor votes.
    pub component_shifts: Vec<(usize, [i32; 2], usize)>,
}

// ==================== PURE-RUST DINIC MAX-FLOW & GRAPH-TV MIN-CUT ====================

#[derive(Clone, Copy)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: i64,
}

struct Dinic {
    resume_level: bool,
    adj: Vec<Vec<FlowEdge>>,
    level: Vec<i32>,
    iter: Vec<usize>,
}

impl Dinic {
    fn new(n: usize) -> Self {
        Self {
            resume_level: false,
            adj: vec![Vec::new(); n],
            level: vec![-1; n],
            iter: vec![0; n],
        }
    }

    #[inline]
    fn add_directed(&mut self, from: usize, to: usize, cap: i64) -> (usize, usize) {
        let rev_to = self.adj[to].len();
        let rev_from = self.adj[from].len();
        self.adj[from].push(FlowEdge {
            to,
            rev: rev_to,
            cap,
        });
        self.adj[to].push(FlowEdge {
            to: from,
            rev: rev_from,
            cap: 0,
        });
        (from, rev_from)
    }

    /// Adds a symmetric undirected capacity edge (`cap` in BOTH `u -> v` and `v -> u`), so net flow
    /// `f(u -> v) = cap - adj[u][idx].cap` lies strictly in `[-cap, +cap]`.
    #[inline]
    fn add_undirected(&mut self, u: usize, v: usize, cap: i64) -> (usize, usize) {
        let rev_v = self.adj[v].len();
        let rev_u = self.adj[u].len();
        self.adj[u].push(FlowEdge {
            to: v,
            rev: rev_v,
            cap,
        });
        self.adj[v].push(FlowEdge {
            to: u,
            rev: rev_u,
            cap,
        });
        (u, rev_u)
    }

    fn bfs(&mut self, s: usize, t: usize) -> bool {
        self.level.fill(-1);
        let mut q = VecDeque::new();
        self.level[s] = 0;
        q.push_back(s);
        while let Some(v) = q.pop_front() {
            let next_lvl = self.level[v] + 1;
            for e in &self.adj[v] {
                if e.cap > 0 && self.level[e.to] < 0 {
                    self.level[e.to] = next_lvl;
                    if e.to == t {
                        return true;
                    }
                    q.push_back(e.to);
                }
            }
        }
        self.level[t] >= 0
    }

    fn dfs(&mut self, v: usize, t: usize, pushed: i64) -> i64 {
        if v == t || pushed == 0 {
            return pushed;
        }
        while self.iter[v] < self.adj[v].len() {
            let idx = self.iter[v];
            let (to, rev, cap) = {
                let e = self.adj[v][idx];
                (e.to, e.rev, e.cap)
            };
            if cap > 0 && self.level[to] == self.level[v] + 1 {
                let tr = self.dfs(to, t, pushed.min(cap));
                if tr > 0 {
                    self.adj[v][idx].cap -= tr;
                    self.adj[to][rev].cap += tr;
                    return tr;
                }
            }
            self.iter[v] += 1;
        }
        0
    }

    // Yield only with a feasible flow. The residual capacities and cumulative
    // flow survive the deadline. No half-applied path can escape the recursion.
    fn advance_flow(
        &mut self,
        s: usize,
        t: usize,
        cap_limit: i64,
        sent: &mut i64,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<()> {
        while *sent < cap_limit {
            if budget.is_some_and(|b| !b.can_afford_us(400)) {
                return None;
            }
            if self.resume_level {
                self.resume_level = false;
            } else {
                if !self.bfs(s, t) {
                    break;
                }
                self.iter.fill(0);
            }
            let mut paths = 0;
            while *sent < cap_limit {
                let pushed = self.dfs(s, t, cap_limit - *sent);
                if pushed == 0 {
                    break;
                }
                *sent += pushed;
                paths += 1;
                if paths % 32 == 0 && budget.is_some_and(|b| !b.can_afford_us(400)) {
                    // Keep the level graph and DFS cursors so interruption
                    // does not change the ordered choice of tied paths.
                    self.resume_level = true;
                    return None;
                }
            }
        }
        Some(())
    }

    fn residual_reachable(&self, s: usize) -> Vec<bool> {
        let mut vis = vec![false; self.adj.len()];
        let mut q = VecDeque::new();
        vis[s] = true;
        q.push_back(s);
        while let Some(v) = q.pop_front() {
            for e in &self.adj[v] {
                if e.cap > 0 && !vis[e.to] {
                    vis[e.to] = true;
                    q.push_back(e.to);
                }
            }
        }
        vis
    }
}

/// Evaluates weighted integer graph total variation `F(x) = \sum_{e=(i,j)} w_e |x_j - x_i - y_e|`.
#[inline]
pub fn graph_tv_cost(x: &[i32], edges: &[(usize, usize, i32, i64)]) -> i64 {
    edges
        .iter()
        .map(|&(i, j, y, w)| w * i64::from((x[j] - x[i] - y).abs()))
        .sum()
}

/// Exact steepest-descent integer Graph-TV `s-t` min-cut repair on a single coordinate axis.
///
/// Returns `(x_opt, steps, primal_cost, kkt_dual, tight_slack_cap, dual_certified)`.
pub fn repair_axis_graph_tv(
    initial: &[i32],
    edges: &[(usize, usize, i32, i64)],
    max_steps: usize,
) -> (Vec<i32>, usize, i64, Vec<i64>, Vec<i64>, bool) {
    AxisProgress::new(initial.to_vec())
        .advance(edges, max_steps, None)
        .unwrap()
}

type AxisSolution = (Vec<i32>, usize, i64, Vec<i64>, Vec<i64>, bool);
type AxisEdge = (usize, usize, i32, i64);

struct PendingCut {
    dinic: Dinic,
    demand: i64,
    sent: i64,
    fixed: Vec<i64>,
    zero_handles: Vec<(usize, usize, usize, i64)>,
}

impl PendingCut {
    fn new(val: &[i32], edges: &[AxisEdge]) -> Self {
        let (n, m) = (val.len(), edges.len());
        let (src, sink) = (n, n + 1);
        let mut b = vec![0i64; n];
        let mut fixed = vec![0i64; m];
        let mut dinic = Dinic::new(n + 2);
        let mut zero_handles: Vec<(usize, usize, usize, i64)> = Vec::new();

        for (ei, &(i, j, y, w)) in edges.iter().enumerate() {
            let res = val[j] - val[i] - y;
            if res > 0 {
                fixed[ei] = w;
                b[i] -= w;
                b[j] += w;
            } else if res < 0 {
                fixed[ei] = -w;
                b[i] += w;
                b[j] -= w;
            } else {
                let (u_node, e_idx) = dinic.add_undirected(i, j, w);
                zero_handles.push((ei, u_node, e_idx, w));
            }
        }

        let mut demand = 0i64;
        for (v, &bv) in b.iter().enumerate() {
            if bv < 0 {
                dinic.add_directed(src, v, -bv);
            } else if bv > 0 {
                dinic.add_directed(v, sink, bv);
                demand += bv;
            }
        }

        Self {
            dinic,
            demand,
            sent: 0,
            fixed,
            zero_handles,
        }
    }
}

struct AxisProgress {
    val: Vec<i32>,
    steps: usize,
    cut: Option<PendingCut>,
}

impl AxisProgress {
    fn new(val: Vec<i32>) -> Self {
        Self {
            val,
            steps: 0,
            cut: None,
        }
    }
    fn advance(
        &mut self,
        edges: &[AxisEdge],
        max_steps: usize,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<AxisSolution> {
        let val = &mut self.val;
        let (n, m) = (val.len(), edges.len());
        let (src, sink) = (n, n + 1);
        while self.steps < max_steps {
            if budget.is_some_and(|b| !b.can_afford_us(600)) {
                return None;
            }
            let cut = self.cut.get_or_insert_with(|| PendingCut::new(val, edges));
            cut.dinic
                .advance_flow(src, sink, cut.demand, &mut cut.sent, budget)?;
            let PendingCut {
                dinic,
                demand,
                sent,
                fixed,
                zero_handles,
            } = self.cut.take()?;
            let gap = demand - sent;
            if gap <= 0 {
                let mut dual = fixed;
                for &(ei, u_node, e_idx, w) in &zero_handles {
                    // `net_flow(i -> j) = w - remaining_cap(i -> j)`; KKT dual is `-net_flow`.
                    let net_flow = w - dinic.adj[u_node][e_idx].cap;
                    dual[ei] = -net_flow;
                }
                let primal = graph_tv_cost(val, edges);
                let dual_obj: i64 = edges
                    .iter()
                    .zip(dual.iter())
                    .map(|(&(_, _, y, _), &d)| -i64::from(y) * d)
                    .sum();
                let mut div = vec![0i64; n];
                let mut dual_ok = primal == dual_obj;
                for (&(i, j, _, w), &d) in edges.iter().zip(dual.iter()) {
                    if d.abs() > w {
                        dual_ok = false;
                    }
                    div[i] -= d;
                    div[j] += d;
                }
                if div.iter().any(|&v| v != 0) {
                    dual_ok = false;
                }
                let slack: Vec<i64> = edges
                    .iter()
                    .zip(dual.iter())
                    .map(|(&(i, j, y, w), &d)| {
                        if val[j] - val[i] == y {
                            (w - d.abs()).max(0)
                        } else {
                            0
                        }
                    })
                    .collect();
                return Some((
                    core::mem::take(val),
                    self.steps,
                    primal,
                    dual,
                    slack,
                    dual_ok,
                ));
            }

            let reach = dinic.residual_reachable(src);
            for v in 0..n {
                if reach[v] {
                    val[v] += 1;
                }
            }
            self.steps += 1;
        }

        let primal = graph_tv_cost(val, edges);
        Some((
            core::mem::take(val),
            self.steps,
            primal,
            vec![0i64; m],
            vec![0i64; m],
            false,
        ))
    }
}

/// Sufficient two-axis persistency relative to *every* requested reference,
/// conditional on a valid primal/dual certificate. Never contract distinct
/// anchors: first prove each relative to one root. False includes unknown.
pub fn certify_persistent_vertices(
    n_verts: usize,
    edges: &[(usize, usize, i32, i32, i64)],
    tight_slack_u: &[i64],
    tight_slack_v: &[i64],
    anchors: &[usize],
    excess_delta: i64,
) -> Vec<bool> {
    certify_persistent_with_budget(
        n_verts,
        edges,
        tight_slack_u,
        tight_slack_v,
        anchors,
        excess_delta,
        None,
    )
}

pub(crate) fn certify_persistent_with_budget(
    n_verts: usize,
    edges: &[(usize, usize, i32, i32, i64)],
    tight_slack_u: &[i64],
    tight_slack_v: &[i64],
    anchors: &[usize],
    excess_delta: i64,
    budget: Option<&BudgetTracker<'_>>,
) -> Vec<bool> {
    let Some(&root) = anchors.first() else {
        return vec![false; n_verts];
    };
    if !(0..i64::MAX).contains(&excess_delta)
        || anchors.iter().any(|&a| a >= n_verts)
        || edges.len() != tight_slack_u.len()
        || edges.len() != tight_slack_v.len()
        || edges.iter().enumerate().any(|(k, &(i, j, _, _, w))| {
            i >= n_verts
                || j >= n_verts
                || !(0..=w).contains(&tight_slack_u[k])
                || !(0..=w).contains(&tight_slack_v[k])
        })
    {
        return vec![false; n_verts];
    }

    let check_axis = |slack: &[i64]| -> Vec<bool> {
        let mut adj_nz: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n_verts];
        let mut deg_cap = vec![0i64; n_verts];
        for (&(i, j, _, _, _), &c) in edges.iter().zip(slack.iter()) {
            if c > 0 {
                adj_nz[i].push((j, c));
                adj_nz[j].push((i, c));
                deg_cap[i] = deg_cap[i].saturating_add(c);
                deg_cap[j] = deg_cap[j].saturating_add(c);
            }
        }
        // Quick BFS reachability on positive-capacity slack edges
        let mut reach = vec![false; n_verts];
        let mut q = VecDeque::new();
        reach[root] = true;
        q.push_back(root);
        while let Some(v) = q.pop_front() {
            for &(nb, _) in &adj_nz[v] {
                if !reach[nb] {
                    reach[nb] = true;
                    q.push_back(nb);
                }
            }
        }

        let target = excess_delta.saturating_add(1);
        let mut pinned = vec![false; n_verts];
        // Every path to an anchor with all capacities >= target crosses
        // every separating cut on an edge of capacity >= target.
        let mut strong = vec![false; n_verts];
        strong[root] = true;
        let mut frontier = VecDeque::from([root]);
        while let Some(v) = frontier.pop_front() {
            for &(next, capacity) in &adj_nz[v] {
                if capacity >= target && !strong[next] {
                    strong[next] = true;
                    frontier.push_back(next);
                }
            }
        }
        let mut exact_checks = 0usize;
        for v in 0..n_verts {
            if v == root {
                pinned[v] = true;
                continue;
            }
            if !reach[v] || deg_cap[v] < target {
                continue;
            }
            if excess_delta == 0 {
                pinned[v] = true;
                continue;
            }
            if strong[v] {
                pinned[v] = true;
                continue;
            }
            // Degree is only an upper bound on cut capacity. An unchecked
            // vertex remains unpinned, including after the exact-check quota.
            if exact_checks >= 64 {
                continue;
            }
            if budget.is_some_and(|b| !b.can_afford_us(450)) {
                break;
            }
            exact_checks += 1;
            let mut dinic = Dinic::new(n_verts);
            for (&(i, j, _, _, _), &c) in edges.iter().zip(slack.iter()) {
                if c > 0 {
                    dinic.add_undirected(i, j, c);
                }
            }
            let mut flow = 0;
            if dinic
                .advance_flow(root, v, target, &mut flow, budget)
                .is_none()
            {
                break;
            }
            pinned[v] = flow >= target;
        }
        pinned
    };

    let pin_u = check_axis(tight_slack_u);
    let pin_v = check_axis(tight_slack_v);
    if anchors.iter().any(|&a| !pin_u[a] || !pin_v[a]) {
        return vec![false; n_verts];
    }
    pin_u.into_iter().zip(pin_v).map(|(u, v)| u && v).collect()
}

// ==================== PURE-RUST SUBPIXEL CORNERS & LOCAL 2x2 LATTICE FRAMES ====================

const MAX_SITES: usize = 2500;

/// Greedy suppression uses the integer peak, before subpixel refinement.
/// One head per cell and one link per accepted peak keep cleanup bounded by
/// two flat buffers even when the crop has many unoccupied cells.
struct PeakSpacing {
    size: usize,
    cols: usize,
    rows: usize,
    radius2: f64,
    heads: Vec<u16>,
    sites: Vec<(usize, usize, u16)>,
}

impl PeakSpacing {
    fn new(width: usize, height: usize, radius: f64, candidates: usize) -> Self {
        const { assert!(MAX_SITES < u16::MAX as usize) };
        let size = radius.ceil() as usize;
        let cols = width.div_ceil(size);
        let rows = height.div_ceil(size);
        Self {
            size,
            cols,
            rows,
            radius2: radius * radius,
            heads: vec![u16::MAX; cols * rows],
            sites: Vec::with_capacity(candidates.min(MAX_SITES)),
        }
    }

    fn accept(&mut self, x: usize, y: usize) -> bool {
        let (cx, cy) = (x / self.size, y / self.size);
        for ny in cy.saturating_sub(1)..=(cy + 1).min(self.rows - 1) {
            for nx in cx.saturating_sub(1)..=(cx + 1).min(self.cols - 1) {
                let mut i = self.heads[ny * self.cols + nx];
                while i != u16::MAX {
                    let (ox, oy, next) = self.sites[i as usize];
                    let dx = x as f64 - ox as f64;
                    let dy = y as f64 - oy as f64;
                    if dx * dx + dy * dy < self.radius2 {
                        return false;
                    }
                    i = next;
                }
            }
        }
        debug_assert!(self.sites.len() < MAX_SITES);
        let head = &mut self.heads[cy * self.cols + cx];
        self.sites.push((x, y, *head));
        *head = (self.sites.len() - 1) as u16;
        true
    }
}

#[inline]
fn invert_2x2(m: [f64; 4]) -> Option<[f64; 4]> {
    let det = m[0] * m[3] - m[1] * m[2];
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    Some([m[3] * inv, -m[1] * inv, -m[2] * inv, m[0] * inv])
}

#[inline]
fn apply_2x2(m: [f64; 4], v: [f64; 2]) -> [f64; 2] {
    [m[0] * v[0] + m[1] * v[1], m[2] * v[0] + m[3] * v[1]]
}

/// Builds 3 concentric finder anchor quads (`7x7`, `5x5`, `3x3`) from a `FinderObs` in canonical
/// `(TL, TR, BR, BL)` order oriented by `(tl -> tr, tl -> bl)`.
fn build_finder_rings_from_obs(
    obs: &FinderObs,
    role: u8,
    to_basis: [f64; 4],
) -> Option<FinderAnchorRings> {
    let c = [obs.cx, obs.cy];
    let outer = if let Some(q) = obs.corners {
        let mut pts = [
            [q[0].0, q[0].1],
            [q[1].0, q[1].1],
            [q[2].0, q[2].1],
            [q[3].0, q[3].1],
        ];
        let zz: [[f64; 2]; 4] =
            core::array::from_fn(|k| apply_2x2(to_basis, [pts[k][0] - c[0], pts[k][1] - c[1]]));
        let i_tl =
            (0..4).min_by(|&a, &b| (zz[a][0] + zz[a][1]).total_cmp(&(zz[b][0] + zz[b][1])))?;
        let i_tr =
            (0..4).max_by(|&a, &b| (zz[a][0] - zz[a][1]).total_cmp(&(zz[b][0] - zz[b][1])))?;
        let i_br =
            (0..4).max_by(|&a, &b| (zz[a][0] + zz[a][1]).total_cmp(&(zz[b][0] + zz[b][1])))?;
        let i_bl =
            (0..4).max_by(|&a, &b| (zz[a][1] - zz[a][0]).total_cmp(&(zz[b][1] - zz[b][0])))?;
        if i_tl == i_tr
            || i_tl == i_br
            || i_tl == i_bl
            || i_tr == i_br
            || i_tr == i_bl
            || i_br == i_bl
        {
            return None;
        }
        pts = [pts[i_tl], pts[i_tr], pts[i_br], pts[i_bl]];
        pts
    } else {
        // Synthesize local `7x7` quad from finder scale & basis directions when contour corners are absent
        let half = obs.size * 0.5;
        let inv_b = invert_2x2(to_basis)?;
        let n0 = (inv_b[0] * inv_b[0] + inv_b[2] * inv_b[2]).sqrt().max(1e-6);
        let n1 = (inv_b[1] * inv_b[1] + inv_b[3] * inv_b[3]).sqrt().max(1e-6);
        let ux = [inv_b[0] / n0 * half, inv_b[2] / n0 * half];
        let uy = [inv_b[1] / n1 * half, inv_b[3] / n1 * half];
        [
            [c[0] - ux[0] - uy[0], c[1] - ux[1] - uy[1]],
            [c[0] + ux[0] - uy[0], c[1] + ux[1] - uy[1]],
            [c[0] + ux[0] + uy[0], c[1] + ux[1] + uy[1]],
            [c[0] - ux[0] + uy[0], c[1] - ux[1] + uy[1]],
        ]
    };

    // Derive exact projective inner `5x5` and `3x3` rings via finder-local homography!
    let src7 = [
        ((0.0, 0.0), (outer[0][0], outer[0][1])),
        ((7.0, 0.0), (outer[1][0], outer[1][1])),
        ((7.0, 7.0), (outer[2][0], outer[2][1])),
        ((0.0, 7.0), (outer[3][0], outer[3][1])),
    ];
    let h = compute_dlt_homography(&src7)?;
    let map_h = |u: f64, v: f64| -> [f64; 2] {
        let w = h[6] * u + h[7] * v + h[8];
        let iw = if w.abs() > 1e-12 { 1.0 / w } else { 1.0 };
        [
            (h[0] * u + h[1] * v + h[2]) * iw,
            (h[3] * u + h[4] * v + h[5]) * iw,
        ]
    };
    let ring5 = [
        map_h(1.0, 1.0),
        map_h(6.0, 1.0),
        map_h(6.0, 6.0),
        map_h(1.0, 6.0),
    ];
    let ring3 = [
        map_h(2.0, 2.0),
        map_h(5.0, 2.0),
        map_h(5.0, 5.0),
        map_h(2.0, 5.0),
    ];
    Some(FinderAnchorRings {
        role,
        rings: [outer, ring5, ring3],
    })
}

// A detector view has one ordered set of corners and gradient rows.
// Positions here are still on the detector plane. Only finish_points
// maps them to sensor coordinates, never the integer solver.
pub(crate) struct DetectedSites<'a> {
    source: &'a PreparedRoi,
    pixels: Vec<[f64; 2]>,
    normalized: Vec<[f64; 2]>,
    pub(crate) sensor: LatticeSensor,
    // Bound to one immutable detector output. A different sample pitch,
    // crop, resumed ROI or frame constructs a fresh DetectedSites.
    spectral: std::sync::OnceLock<Box<reciprocal::SpectralSupport>>,
}
impl DetectedSites<'_> {
    pub(crate) fn len(&self) -> usize {
        self.pixels.len()
    }
}

// The filtered ROI is an immutable geometric observation. It may survive one
// deadline on a verified stationary scene; decoding always samples fresh luma.
struct PreparedRoi {
    rw: usize,
    rh: usize,
    x0: usize,
    y0: usize,
    tl: [f64; 2],
    inv_basis: [f64; 4],
    pitch_px: f64,
    contrast: f32,
    // Low 12 bits are luma in exact sixteenths, bit 12 marks active sites.
    blur: Vec<i16>,
}
const DETAIL_PIXEL_LIMIT: usize = 600_000;
pub(crate) const DETAIL_MAX_PITCH: f64 = 15.0;

/// Keep existing detector phases where the ROI fits. For larger footprints,
/// allow a reduction only when the filtered grid still resolves the modules.
/// This bound is on corner detection. The reader samples the original plane.
fn detail_scale(width: usize, height: usize, pitch: f64) -> Option<f64> {
    let area = width.checked_mul(height)?;
    if area == 0 || !pitch.is_finite() || pitch <= 0. {
        return None;
    }
    let cap = (DETAIL_PIXEL_LIMIT as f64 / area as f64).sqrt();
    if cap < 1. {
        // A four-tap footprint supports at most 2:1 reduction. Requiring
        // eight pixels across a module keeps two samples per quarter cell.
        let maximum = (8. * cap.min(DETAIL_MAX_PITCH / pitch)).floor() / 8.;
        return (maximum >= 0.5 && pitch * maximum >= 8.).then_some(maximum);
    }
    Some((8.0 * cap.min(DETAIL_MAX_PITCH / pitch).clamp(1., 2.)).floor() / 8.)
}

// Exact integer round-to-nearest-even for twice a clamped Gray8 value.
fn half_even(twice: u16) -> u8 {
    ((twice >> 1) + u16::from(twice & 3 == 3)) as u8
}

/// One plan serves both the scheduler and the actual detector. In a
/// forecast only a copy of the claim set is changed. The origin and
/// physical scale are defined on the same unrefined finder configuration.
struct DetailGrid {
    origin: [usize; 2],
    size: [usize; 2],
    scale: f64,
}
fn detail_grid(
    width: usize,
    height: usize,
    tl: [f64; 2],
    basis: [f64; 4],
    n: usize,
    pitch: f64,
    target: f64,
    tried: &mut observation::ObservedScales,
) -> Option<DetailGrid> {
    if width < 8 || height < 8 {
        return None;
    }
    let mut low = [width as f64, height as f64];
    let mut high = [0.0_f64; 2];
    let (before, after) = tried.window.padding();
    let span = [-3.5 - before, n as f64 + (after - 3.5)];
    for u in span {
        for v in span {
            let d = apply_2x2(basis, [u, v]);
            for k in 0..2 {
                low[k] = low[k].min(tl[k] + d[k]);
                high[k] = high[k].max(tl[k] + d[k]);
            }
        }
    }
    // Keep a convolution halo, including the four-tap interpolator's footprint.
    let x0 = (low[0].floor() as isize - 4).clamp(1, width as isize - 3) as usize;
    let y0 = (low[1].floor() as isize - 4).clamp(1, height as isize - 3) as usize;
    let x1 = (high[0].ceil() as isize + 4).clamp(1, width as isize - 2) as usize;
    let y1 = (high[1].ceil() as isize + 4).clamp(1, height as isize - 2) as usize;
    let sw = x1.checked_sub(x0)?;
    let sh = y1.checked_sub(y0)?;
    let scale = tried.claim(detail_scale(sw, sh, pitch)?, pitch, target)?;
    let w = (sw as f64 * scale).floor() as usize;
    let h = (sh as f64 * scale).floor() as usize;
    if w < 24 || h < 24 || w.checked_mul(h)? > DETAIL_PIXEL_LIMIT {
        return None;
    }
    Some(DetailGrid {
        origin: [x0, y0],
        size: [w, h],
        scale,
    })
}

/// Sample a second feature octave at the selected detector pitch. Only
/// corner localization uses this image. Integer addressing, optical likelihoods,
/// the returned mesh and the verification ledger all stay in the sensor frame.
fn prepare_detail_octave(
    gray: &[u8],
    width: usize,
    height: usize,
    tl: [f64; 2],
    basis: [f64; 4],
    n: usize,
    pitch: f64,
    target: f64,
    tried: &mut observation::ObservedScales,
    budget: &BudgetTracker<'_>,
) -> Option<(PreparedRoi, ([f64; 2], f64))> {
    let DetailGrid {
        origin: [x0, y0],
        size: [w, h],
        scale,
    } = detail_grid(width, height, tl, basis, n, pitch, target, tried)?;
    let chip = octave::detail(gray, width, [x0, y0], [w, h], scale, budget)?;
    let origin = [x0 as f64, y0 as f64];
    let local_tl = [scale * (tl[0] - origin[0]), scale * (tl[1] - origin[1])];
    let roi = prepare_roi(
        &chip,
        w,
        h,
        local_tl,
        basis.map(|v| v * scale),
        n,
        pitch * scale,
        tried.window,
        budget,
    )?;
    Some((roi, (origin, 1. / scale)))
}

/// Extracts subpixel interior corners and local 36-bin edge-tangent histograms strictly inside the
/// padded ROI of the candidate QR symbol (`0` full-image OpenCV calls).
fn prepare_roi(
    gray: &[u8],
    width: usize,
    height: usize,
    tl: [f64; 2],
    basis: [f64; 4],
    rough_n: usize,
    pitch_px: f64,
    window: observation::Window,
    budget: &BudgetTracker<'_>,
) -> Option<PreparedRoi> {
    let inv_basis = invert_2x2(basis)?;
    let rf = rough_n as f64;
    let (before, after) = window.padding();
    let (lo, hi) = (-before, rf + after);
    let quad_mod = [[lo, lo], [hi, lo], [hi, hi], [lo, hi]];
    let mut roi_x0 = width as f64;
    let mut roi_y0 = height as f64;
    let mut roi_x1 = 0.0_f64;
    let mut roi_y1 = 0.0_f64;
    for q in quad_mod {
        let p = apply_2x2(basis, [q[0] - 3.5, q[1] - 3.5]);
        let px = p[0] + tl[0];
        let py = p[1] + tl[1];
        roi_x0 = roi_x0.min(px);
        roi_y0 = roi_y0.min(py);
        roi_x1 = roi_x1.max(px);
        roi_y1 = roi_y1.max(py);
    }

    let x0 = (roi_x0.floor() as isize).clamp(2, (width as isize).saturating_sub(3)) as usize;
    let y0 = (roi_y0.floor() as isize).clamp(2, (height as isize).saturating_sub(3)) as usize;
    let x1 = (roi_x1.ceil() as isize).clamp((x0 + 1) as isize, (width as isize).saturating_sub(2))
        as usize;
    let y1 = (roi_y1.ceil() as isize).clamp((y0 + 1) as isize, (height as isize).saturating_sub(2))
        as usize;
    let rw = x1.saturating_sub(x0);
    let rh = y1.saturating_sub(y0);
    if rw < 24 || rh < 24 || rw * rh > 2_600_000 {
        return None;
    }

    let octave::Contrast {
        blur,
        range,
        contrast: roi_contrast,
    } = octave::contrast(gray, width, [x0, y0], [rw, rh], budget)?;
    let morph_grad_thresh = ((0.35 * roi_contrast).clamp(32., 90.) * 16.).ceil() as u16;
    // A filtered value uses 12 bits. Tag the detector domain with a
    // separate bit in the same word. Neighbours outside the domain
    // still contribute unmodified blur values to the derivative.
    let mut blur = blur;
    for ry in 3..rh - 3 {
        if ry % 16 == 0 && !budget.has_time_budget() {
            return None;
        }
        let off = ry * rw;
        let line = &range[off..off + rw];
        let inside = &mut blur[off..off + rw];
        let fy = (y0 + ry) as f64 - tl[1];
        for rx in 3..rw - 3 {
            let fx = (x0 + rx) as f64 - tl[0];
            let z = apply_2x2(inv_basis, [fx, fy]);
            let zu = z[0] + 3.5;
            let zv = z[1] + 3.5;
            // Independent tests let a whole row be masked at once.
            let active =
                (line[rx] >= morph_grad_thresh) & (zu >= lo) & (zu <= hi) & (zv >= lo) & (zv <= hi);
            inside[rx] |= i16::from(active) * bands::ACTIVE;
        }
    }

    Some(PreparedRoi {
        rw,
        rh,
        x0,
        y0,
        tl,
        inv_basis,
        pitch_px,
        contrast: roi_contrast,
        blur,
    })
}

/// Undirected five-degree tangent bins. Ordered slope comparisons avoid an
/// atan2 per edge. Preserve the original convention at bin boundaries.
fn tangent_bin([x, y]: [f64; 2], slopes: &[f64; 17]) -> u8 {
    // The direction in one quadrant is monotone in p = |y|/(|x|+|y|).
    // Its derivative in theta is 1/(|cos|+|sin|)^2 >= 1/2. Adjacent
    // bin boundaries are >= pi/72 apart in p. Every cell of width
    // 1/32 therefore needs at most ONE slope test. At a projected
    // boundary (45 degrees) both neighboring cells use the same test.
    const TEST: [usize; 32] = [
        0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 6, 7, 8, 8, 9, 10, 11, 11, 12, 13, 13, 14, 14, 15,
        15, 16, 16, 16, 16,
    ];
    let (ax, ay) = (x.abs(), y.abs());
    let slot = ((32. * ay / (ax + ay)) as usize).min(31);
    let probe = TEST[slot];
    let edge = slopes[probe] * ax;
    let k = probe + usize::from(ay >= edge);
    let eps = 1e-12 * ax.max(ay);
    if ax.min(ay) <= eps || (ay - edge).abs() <= eps {
        let mut ang = y.atan2(x);
        if ang < 0. {
            ang += core::f64::consts::PI;
        }
        if ang >= core::f64::consts::PI {
            ang -= core::f64::consts::PI;
        }
        return ((ang / core::f64::consts::PI * 36.).floor() as u8).min(35);
    }
    if (x < 0.) == (y < 0.) {
        k as u8
    } else {
        35 - k as u8
    }
}

/// No optical support is a measured negative. An interrupted
/// computation has no such implication, even if it left some time unused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AcquisitionStop {
    Unsupported,
    Interrupted,
}

impl PreparedRoi {
    fn observe(
        &self,
        budget: &BudgetTracker<'_>,
        pool: &impl qristal_hal::ParallelPool,
        first: bands::First,
    ) -> Result<DetectedSites<'_>, AcquisitionStop> {
        let Self {
            rw,
            rh,
            x0,
            y0,
            pitch_px,
            ..
        } = *self;
        let (features, mut cands) = self.features(budget, pool, first)?;
        if !budget.can_afford_us(100 + cands.len() as u64 / 20) {
            return Err(AcquisitionStop::Interrupted);
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0));

        let kernel: [f64; 7] = core::array::from_fn(|i| {
            let d = i as isize - 3;
            (-0.125 * (d * d) as f64).exp()
        });
        let min_dist = (pitch_px * 0.38).max(2.0);
        let mut occupied = PeakSpacing::new(rw, rh, min_dist, cands.len());
        let mut pts = Vec::with_capacity(cands.len().min(MAX_SITES));

        for (idx, &(_, rx, ry)) in cands.iter().enumerate() {
            if idx % 32 == 0 && !budget.has_time_budget() {
                return Err(AcquisitionStop::Interrupted);
            }
            if !occupied.accept(rx, ry) {
                continue;
            }
            let px = rx as f64;
            let py = ry as f64;
            // 4. Iterative subpixel Förstner / `cornerSubPix` refinement in `7x7` window
            let mut sx = px;
            let mut sy = py;
            // The integer window uniquely determines the optimum.
            // A repeated center would solve precisely the same system.
            let mut previous = None;
            for _ in 0..10 {
                let mut a00 = 0.0_f64;
                let mut a01 = 0.0_f64;
                let mut a11 = 0.0_f64;
                let mut b0 = 0.0_f64;
                let mut b1 = 0.0_f64;
                let icx = sx.round() as isize;
                let icy = sy.round() as isize;
                if previous == Some((icx, icy)) {
                    break;
                }
                previous = Some((icx, icy));
                if icx < 3 || icy < 3 || icx + 3 >= rw as isize || icy + 3 >= rh as isize {
                    break;
                }
                for dy in -3isize..=3 {
                    let qy = (icy + dy) as usize;
                    let (gx, gy) = features.gradient_row(qy);
                    let wy = kernel[(dy + 3) as usize];
                    for dx in -3isize..=3 {
                        let qx = (icx + dx) as usize;
                        let w = wy * kernel[(dx + 3) as usize];
                        let ix = f64::from(gx[qx]) * (1. / 64.);
                        let iy = f64::from(gy[qx]) * (1. / 64.);
                        let gxx = w * ix * ix;
                        let gxy = w * ix * iy;
                        let gyy = w * iy * iy;
                        let qxf = qx as f64;
                        let qyf = qy as f64;
                        a00 += gxx;
                        a01 += gxy;
                        a11 += gyy;
                        b0 += gxx * qxf + gxy * qyf;
                        b1 += gxy * qxf + gyy * qyf;
                    }
                }
                let det = a00 * a11 - a01 * a01;
                if det.abs() < 1e-6 {
                    break;
                }
                let nx = (a11 * b0 - a01 * b1) / det;
                let ny = (-a01 * b0 + a00 * b1) / det;
                let step_sq = (nx - sx) * (nx - sx) + (ny - sy) * (ny - sy);
                if (nx - px).abs() > 3.0 || (ny - py).abs() > 3.0 || !step_sq.is_finite() {
                    break;
                }
                sx = nx;
                sy = ny;
                if step_sq < 1e-4 {
                    break;
                }
            }
            pts.push([x0 as f64 + sx, y0 as f64 + sy]);
            if pts.len() >= MAX_SITES {
                break;
            }
        }
        if pts.len() < 30 {
            return Err(AcquisitionStop::Unsupported);
        }

        Ok(self.attach(pts, features))
    }

    /// Bind absolute corner coordinates to this role interpretation. Rebuild
    /// normalized sites and spectral state even on an exact detector match.
    fn attach(&self, pts: Vec<[f64; 2]>, features: LatticeSensor) -> DetectedSites<'_> {
        let Self { inv_basis, tl, .. } = *self;
        let z_norm: Vec<[f64; 2]> = pts
            .iter()
            .map(|p| {
                let z = apply_2x2(inv_basis, [p[0] - tl[0], p[1] - tl[1]]);
                [z[0] + 3.5, z[1] + 3.5]
            })
            .collect();

        DetectedSites {
            source: self,
            pixels: pts,
            normalized: z_norm,
            sensor: features,
            spectral: Default::default(),
        }
    }

    fn orientation_histograms(
        &self,
        detected: &DetectedSites<'_>,
        budget: &BudgetTracker<'_>,
        pool: &impl qristal_hal::ParallelPool,
    ) -> Result<Vec<[f64; 36]>, AcquisitionStop> {
        let Self {
            rh,
            x0,
            y0,
            pitch_px,
            ..
        } = *self;
        let pts = &detected.pixels;
        let rows = detected.sensor.angular_rows(self, budget, pool)?;
        let edge_radius = (pitch_px * 3.2).max(10.0);

        let er2 = edge_radius * edge_radius;
        // Edge observations are at integer pixels. The Gaussian weight factors
        // along x/y; tabulate each line once per subpixel corner.
        let extent = edge_radius.ceil() as isize;
        let starts: Vec<_> = (0..pts.len()).step_by(32).collect();
        let chunks = pool.map_scoped_tiles(
            "tangents",
            pts.len(),
            &starts,
            budget,
            |_, &start, budget| -> Option<Vec<[f64; 36]>> {
                let end = (start + 32).min(pts.len());
                let mut output = Vec::with_capacity(end - start);
                let mut wx = vec![0.0; (2 * extent + 1) as usize];
                let mut wy = wx.clone();
                for (pi, p) in pts[start..end].iter().enumerate() {
                    let mut hist = [0.; 36];
                    if pi % 8 == 0 && !budget.has_time_budget() {
                        return None;
                    }
                    let x_min = p[0].floor() as isize - extent;
                    let y_min = p[1].floor() as isize - extent;
                    for (k, (x, y)) in wx.iter_mut().zip(&mut wy).enumerate() {
                        let dx = (x_min + k as isize) as f64 - p[0];
                        let dy = (y_min + k as isize) as f64 - p[1];
                        *x = (-dx * dx / (0.5 * er2)).exp();
                        *y = (-dy * dy / (0.5 * er2)).exp();
                    }
                    let mut sum = 0.0_f64;
                    // Edge x positions are already sorted within each sensor row.
                    // Visit only the interval intersecting the disk instead of
                    // materializing and traversing a second floating point grid.
                    for (dy, &weight_y) in wy.iter().enumerate() {
                        let ey = y_min + dy as isize;
                        let row = (ey - y0 as isize) as usize;
                        if row >= rh {
                            continue;
                        }
                        let y_dist = ey as f64 - p[1];
                        let span = er2 - y_dist * y_dist;
                        if span < 0. {
                            continue;
                        }
                        let (line, bins) = rows[row];
                        let start = line.partition_point(|&x| (x as isize) < x_min - x0 as isize);
                        for (&dx, &bin) in line[start..].iter().zip(&bins[start..]) {
                            let x = x0 + dx as usize;
                            let ix = (x as isize - x_min) as usize;
                            if ix >= wx.len() {
                                break;
                            }
                            let dx = x as f64 - p[0];
                            if dx * dx <= span {
                                let w = wx[ix] * weight_y;
                                hist[usize::from(bin)] += w;
                                sum += w;
                            }
                        }
                    }
                    if sum > 1e-9 {
                        let inv = 1.0 / sum;
                        for slot in &mut hist {
                            *slot *= inv;
                        }
                    }
                    output.push(hist);
                }
                Some(output)
            },
        );
        let mut hists = Vec::with_capacity(pts.len());
        for chunk in chunks {
            hists.extend(chunk.ok_or(AcquisitionStop::Interrupted)?);
        }
        Ok(hists)
    }
}

/// Builds the complete `LatticeTransportState` (corners, local frames, Itoh observation graph,
/// and minimum-cost spanning forest) from `k in {3, 2}` finder seeds on the shared `gray` plane.
pub fn build_lattice_transport(
    gray: &[u8],
    width: usize,
    height: usize,
    finders: &[(u8, FinderObs)],
    budget: &BudgetTracker<'_>,
) -> Option<LatticeTransportState> {
    let mut sites = prepare_lattice_sites(
        gray,
        width,
        height,
        finders,
        budget,
        None,
        &mut Default::default(),
    )?
    .observe(budget, &qristal_hal::SequentialPool)
    .ok()?;
    sites
        .fit_transport(budget, &qristal_hal::SequentialPool)
        .ok()
}

pub(crate) struct LatticeSites {
    rough_n: usize,
    pitch_px: f64,
    tl_center: [f64; 2],
    basis: [f64; 4],
    finder_rings: Vec<FinderAnchorRings>,
    pts: Vec<[f64; 2]>,
    z_norm: Vec<[f64; 2]>,
    hists: Vec<[f64; 36]>,
}

pub(crate) struct PreparedLatticeSites {
    rough_n: usize,
    pitch_px: f64,
    tl_center: [f64; 2],
    basis: [f64; 4],
    finder_rings: Vec<FinderAnchorRings>,
    roi: PreparedRoi,
    detail_transform: Option<([f64; 2], f64)>,
}

impl PreparedLatticeSites {
    pub(crate) fn scale_eighths(&self) -> u8 {
        self.detail_transform
            .map_or(8, |(_, k)| (8. / k).round() as u8)
    }

    pub(crate) fn observe(
        &self,
        budget: &BudgetTracker<'_>,
        pool: &impl qristal_hal::ParallelPool,
    ) -> Result<LatticeSites, AcquisitionStop> {
        self.observe_sensor(budget, pool).map(|(sites, _)| sites)
    }
    pub(crate) fn observe_sensor(
        &self,
        budget: &BudgetTracker<'_>,
        pool: &impl qristal_hal::ParallelPool,
    ) -> Result<(LatticeSites, LatticeSensor), AcquisitionStop> {
        let detected = self.detect(budget, pool, false)?;
        let sites = self.complete(&detected, budget, pool)?;
        Ok((sites, detected.sensor))
    }

    pub(crate) fn detect(
        &self,
        budget: &BudgetTracker<'_>,
        pool: &impl qristal_hal::ParallelPool,
        phase: bool,
    ) -> Result<DetectedSites<'_>, AcquisitionStop> {
        self.roi.observe(
            budget,
            pool,
            if phase {
                bands::First::Phase
            } else {
                bands::First::Angles
            },
        )
    }

    pub(crate) fn complete(
        &self,
        detected: &DetectedSites<'_>,
        budget: &BudgetTracker<'_>,
        pool: &impl qristal_hal::ParallelPool,
    ) -> Result<LatticeSites, AcquisitionStop> {
        detected.bound_to(&self.roi)?;
        let hists = self.roi.orientation_histograms(detected, budget, pool)?;
        let mut pts = detected.pixels.clone();
        self.finish_points(&mut pts);
        Ok(LatticeSites {
            rough_n: self.rough_n,
            pitch_px: self.pitch_px,
            tl_center: self.tl_center,
            basis: self.basis,
            finder_rings: self.finder_rings.clone(),
            pts,
            z_norm: detected.normalized.clone(),
            hists,
        })
    }

    fn finish_points(&self, pts: &mut [[f64; 2]]) {
        if let Some((origin, inv)) = self.detail_transform {
            for p in pts {
                for k in 0..2 {
                    p[k] = p[k] * inv + origin[k];
                }
            }
        }
    }
}

fn three_finder_basis(
    tl: FinderObs,
    tr: FinderObs,
    bl: FinderObs,
) -> ([f64; 2], [f64; 4], usize, f64) {
    let d = [tr.cx - tl.cx, bl.cx - tl.cx, tr.cy - tl.cy, bl.cy - tl.cy];
    let avg_f = (tl.size + tr.size + bl.size) / 3.0;
    let mod_px = (avg_f / 7.0).max(1.5);
    let span_u = (d[0] * d[0] + d[2] * d[2]).sqrt();
    let span_v = (d[1] * d[1] + d[3] * d[3]).sqrt();
    let est = 7.0 + 0.5 * (span_u + span_v) / mod_px;
    let rough = (17 + 4 * (((est - 17.0) / 4.0).round() as isize)).clamp(21, 177) as usize;
    let b = [
        d[0] / (rough - 7) as f64,
        d[1] / (rough - 7) as f64,
        d[2] / (rough - 7) as f64,
        d[3] / (rough - 7) as f64,
    ];
    let p = (b[0] * b[3] - b[1] * b[2]).abs().sqrt();
    ([tl.cx, tl.cy], b, rough, p)
}

#[cfg(feature = "learned-lattice")]
pub(crate) fn preview_detail_scale(
    size: (usize, usize),
    anchors: &[(u8, FinderObs)],
    view: observation::View,
    mut claimed: observation::ObservedScales,
) -> Result<u8, &'static str> {
    let target = view.target().ok_or("not-detail")?;
    let (origin, basis, n, pitch) = finder_basis(anchors).ok_or("invalid-grid")?;
    if !pitch.is_finite() || pitch < 2.6 || invert_2x2(basis).is_none() {
        return Err("invalid-grid");
    }
    claimed.begin();
    match detail_grid(
        size.0,
        size.1,
        origin,
        basis,
        n,
        pitch,
        target,
        &mut claimed,
    ) {
        Some(d) => Ok((8. * d.scale) as u8),
        None if claimed.duplicate() => Err("scale-alias"),
        None => Err("invalid-grid"),
    }
}

/// The third position implied by a pair is a coordinate frame only. It
/// supplies neither a finder contour nor an observation to a rank test.
pub(crate) fn finder_basis(
    finders: &[(u8, FinderObs)],
) -> Option<([f64; 2], [f64; 4], usize, f64)> {
    if !(2..=3).contains(&finders.len())
        || finders.iter().enumerate().any(|(i, (r, f))| {
            *r > 2
                || finders[..i].iter().any(|(k, _)| k == r)
                || !(f.size.is_finite() && f.size > 0. && f.cx.is_finite() && f.cy.is_finite())
        })
    {
        return None;
    }
    // Determine TL origin, `(u, v)` basis directions, and rough QR size from `3` or `2` finders
    let f_tl = finders.iter().find(|&&(r, _)| r == 0).map(|&(_, f)| f);
    let f_tr = finders.iter().find(|&&(r, _)| r == 1).map(|&(_, f)| f);
    let f_bl = finders.iter().find(|&&(r, _)| r == 2).map(|&(_, f)| f);

    let (tl_center, dirs, rough_n, pitch_px) = match (f_tl, f_tr, f_bl) {
        (Some(tl), Some(tr), Some(bl)) => three_finder_basis(tl, tr, bl),
        (Some(tl), Some(tr), None) => {
            let ux = tr.cx - tl.cx;
            let uy = tr.cy - tl.cy;
            let span = (ux * ux + uy * uy).sqrt().max(1.0);
            let mod_px = (0.5 * (tl.size + tr.size) / 7.0).max(1.5);
            let est = 7.0 + span / mod_px;
            let rough = (17 + 4 * (((est - 17.0) / 4.0).round() as isize)).clamp(21, 177) as usize;
            let s = (rough - 7) as f64;
            let b = [ux / s, -uy / s, uy / s, ux / s];
            ([tl.cx, tl.cy], b, rough, span / s)
        }
        (Some(tl), None, Some(bl)) => {
            let vx = bl.cx - tl.cx;
            let vy = bl.cy - tl.cy;
            let span = (vx * vx + vy * vy).sqrt().max(1.0);
            let mod_px = (0.5 * (tl.size + bl.size) / 7.0).max(1.5);
            let est = 7.0 + span / mod_px;
            let rough = (17 + 4 * (((est - 17.0) / 4.0).round() as isize)).clamp(21, 177) as usize;
            let s = (rough - 7) as f64;
            let b = [vy / s, vx / s, -vx / s, vy / s];
            ([tl.cx, tl.cy], b, rough, span / s)
        }
        (None, Some(tr), Some(bl)) => {
            // Diagonal `(TR, BL)`: `BL - TR = (-span, +span)` in module space
            let dx = bl.cx - tr.cx;
            let dy = bl.cy - tr.cy;
            let diag = (dx * dx + dy * dy).sqrt().max(1.0);
            let side = diag / core::f64::consts::SQRT_2;
            let mod_px = (0.5 * (tr.size + bl.size) / 7.0).max(1.5);
            let est = 7.0 + side / mod_px;
            let rough = (17 + 4 * (((est - 17.0) / 4.0).round() as isize)).clamp(21, 177) as usize;
            let s = (rough - 7) as f64;
            // Rotate `BL - TR` by `-45°` for `v` axis and `-135°` for `u` axis
            let ux = (-dx + dy) * 0.5;
            let uy = (-dx - dy) * 0.5;
            let vx = (dx + dy) * 0.5;
            let vy = (-dx + dy) * 0.5;
            let tl = [tr.cx - ux, tr.cy - uy];
            let b = [ux / s, vx / s, uy / s, vy / s];
            (tl, b, rough, side / s)
        }
        _ => return None,
    };

    Some((tl_center, dirs, rough_n, pitch_px))
}

pub(crate) fn prepare_lattice_sites(
    gray: &[u8],
    width: usize,
    height: usize,
    finders: &[(u8, FinderObs)],
    budget: &BudgetTracker<'_>,
    detail_pitch: Option<f64>,
    tried: &mut observation::ObservedScales,
) -> Option<PreparedLatticeSites> {
    if finders.len() < 2 || !budget.has_time_budget() {
        return None;
    }

    let (tl_center, dirs, rough_n, pitch_px) = finder_basis(finders)?;
    if pitch_px < 2.6 || !pitch_px.is_finite() {
        return None;
    }

    let to_basis = invert_2x2(dirs)?;
    let mut finder_rings = Vec::with_capacity(finders.len());
    for &(role, obs) in finders {
        if let Some(fr) = build_finder_rings_from_obs(&obs, role, to_basis) {
            finder_rings.push(fr);
        }
    }
    if finder_rings.is_empty() {
        return None;
    }

    let (roi, detail_transform) = if let Some(target) = detail_pitch {
        let (roi, origin) = prepare_detail_octave(
            gray, width, height, tl_center, dirs, rough_n, pitch_px, target, tried, budget,
        )?;
        (roi, Some(origin))
    } else {
        (
            prepare_roi(
                gray,
                width,
                height,
                tl_center,
                dirs,
                rough_n,
                pitch_px,
                tried.window,
                budget,
            )?,
            None,
        )
    };
    Some(PreparedLatticeSites {
        rough_n,
        pitch_px,
        tl_center,
        basis: dirs,
        finder_rings,
        roi,
        detail_transform,
    })
}

impl LatticeSites {
    pub(crate) fn fit_transport<P: qristal_hal::ParallelPool>(
        &mut self,
        budget: &BudgetTracker<'_>,
        pool: &P,
    ) -> Result<LatticeTransportState, AcquisitionStop> {
        if !budget.has_time_budget() {
            return Err(AcquisitionStop::Interrupted);
        }
        let z_grid = CellGrid2D::build(&self.z_norm, 2.65);
        let local_frames = self.fit_frames(&z_grid, budget, pool)?;
        self.complete_frames(local_frames, &z_grid, budget)
    }

    fn fit_frames<P: qristal_hal::ParallelPool>(
        &self,
        z_grid: &CellGrid2D,
        budget: &BudgetTracker<'_>,
        pool: &P,
    ) -> Result<Vec<[f64; 4]>, AcquisitionStop> {
        if !budget.has_time_budget() {
            return Err(AcquisitionStop::Interrupted);
        }
        let z_norm = &self.z_norm;
        let hists = &self.hists;
        // Fit local 2x2 lattice frames `M_i` using `O(1)` spatial hash lookup for `k = 16` neighbors
        let n_pts = z_norm.len();
        // Independent local fits share read-only neighborhoods. A single-worker
        // host executes the same ordered blocks as the Android worker pool.
        let starts: Vec<_> = (0..n_pts).step_by(32).collect();
        let chunks = pool.map_scoped_tiles(
            "frames",
            n_pts,
            &starts,
            budget,
            |_, &start, budget| -> Option<Vec<[f64; 4]>> {
                let end = (start + 32).min(n_pts);
                let mut local_frames = Vec::with_capacity(end - start);
                let mut cand_nb: Vec<(f64, usize)> = Vec::with_capacity(64);
                let mut rel_buf: Vec<[f64; 2]> = Vec::with_capacity(16);
                let mut scratch = local_frame::Scratch::new();

                for i in start..end {
                    if (i & 1) == 0 && !budget.has_time_budget() {
                        return None;
                    }
                    let zi = z_norm[i];
                    cand_nb.clear();
                    let mut rad = 3.2_f64;
                    while cand_nb.len() < 16 && rad <= 12.0 {
                        cand_nb.clear();
                        let r2 = rad * rad;
                        z_grid.for_each_in_radius(zi[0], zi[1], rad, |j| {
                            let dx = z_norm[j][0] - zi[0];
                            let dy = z_norm[j][1] - zi[1];
                            let d2 = dx * dx + dy * dy;
                            if d2 <= r2 {
                                cand_nb.push((d2, j));
                            }
                        });
                        rad *= 1.8;
                    }
                    cand_nb.sort_by(|a, b| a.0.total_cmp(&b.0));
                    rel_buf.clear();
                    for &(_, j) in cand_nb.iter().take(16) {
                        rel_buf.push([z_norm[j][0] - zi[0], z_norm[j][1] - zi[1]]);
                    }
                    local_frames.push(local_frame::fit(&rel_buf, &hists[i], &mut scratch));
                }

                Some(local_frames)
            },
        );
        let mut local_frames = Vec::with_capacity(n_pts);
        for chunk in chunks {
            local_frames.extend(chunk.ok_or(AcquisitionStop::Interrupted)?);
        }

        Ok(local_frames)
    }
    fn complete_frames(
        &mut self,
        local_frames: Vec<[f64; 4]>,
        z_grid: &CellGrid2D,
        budget: &BudgetTracker<'_>,
    ) -> Result<LatticeTransportState, AcquisitionStop> {
        let z_norm = &self.z_norm;
        let n_pts = z_norm.len();
        // Build Itoh-bounded observation graph `||z_j - z_i|| < 2.65` and quantize integer jumps `y_e`
        if n_pts > MAX_SITES {
            return Err(AcquisitionStop::Unsupported);
        }
        let mut raw_edges = Vec::with_capacity(n_pts * 6);
        let max_r = 2.65_f64;
        let max_r2 = max_r * max_r;
        for i in 0..n_pts {
            // Reserve the final edge sort as the list grows. An interrupted
            // graph must not publish a partial forest or flow certificate.
            if i % 32 == 0 && !budget.can_afford_us(100 + raw_edges.len() as u64 / 12) {
                return Err(AcquisitionStop::Interrupted);
            }
            let zi = z_norm[i];
            let fi = local_frames[i];
            z_grid.for_each_in_radius(zi[0], zi[1], max_r, |j| {
                if j <= i {
                    return;
                }
                let dz = [z_norm[j][0] - zi[0], z_norm[j][1] - zi[1]];
                if dz[0] * dz[0] + dz[1] * dz[1] > max_r2 {
                    return;
                }
                let fj = local_frames[j];
                let avg = [
                    0.5 * (fi[0] + fj[0]),
                    0.5 * (fi[1] + fj[1]),
                    0.5 * (fi[2] + fj[2]),
                    0.5 * (fi[3] + fj[3]),
                ];
                let Some(inv_a) = invert_2x2(avg) else {
                    return;
                };
                let st = apply_2x2(inv_a, dz);
                let ju = st[0].round() as i32;
                let jv = st[1].round() as i32;
                // cost < 0.44 implies 0.024*||jump|| < 0.44. Check this
                // before squaring an integer from a nearly singular frame.
                if (ju == 0 && jv == 0) || ju.unsigned_abs().max(jv.unsigned_abs()) > 18 {
                    return;
                }
                let du_err = st[0] - f64::from(ju);
                let dv_err = st[1] - f64::from(jv);
                let jump_norm = (f64::from(ju * ju + jv * jv)).sqrt();
                let cost = (du_err * du_err + dv_err * dv_err).sqrt() + 0.024 * jump_norm;
                if cost < 0.44 {
                    let w_f = 100.0 * (1.0 - cost / 0.55).powi(2)
                        / (1.0 + 0.15 * f64::from(ju * ju + jv * jv));
                    let w_i = (w_f.round() as i64).max(1);
                    raw_edges.push(forest::Candidate::new(cost, i, j, ju, jv, w_i));
                }
            });
        }
        if raw_edges.len() < 20 {
            return Err(AcquisitionStop::Unsupported);
        }
        if !budget.can_afford_us(100 + raw_edges.len() as u64 / 12) {
            return Err(AcquisitionStop::Interrupted);
        }
        let forest::Integrated {
            edges,
            tree_addresses,
            component,
            tree_conflicts,
        } = forest::integrate(n_pts, raw_edges, || budget.has_time_budget())
            .ok_or(AcquisitionStop::Interrupted)?;

        Ok(LatticeTransportState {
            rough_n: self.rough_n,
            pitch_px: self.pitch_px,
            tl_center: self.tl_center,
            basis: self.basis,
            finder_rings: core::mem::take(&mut self.finder_rings),
            pts: core::mem::take(&mut self.pts),
            z_norm: core::mem::take(&mut self.z_norm),
            local_frames,
            edges,
            tree_addresses,
            component,
            tree_conflicts,
        })
    }
}

/// Estimate a low-resolution displacement of the *addresses*, not the bits.
/// A syndrome vote is useful only if one translation explains several cells
/// without breaking other observations. Interpolate the shared motion, then
/// resample the original luma in CHART. Never feed predicted bits to the reader.
pub(crate) fn repair_address_field(
    xy: &[[f64; 2]],
    llr: &[f32],
    evidence: &[i8],
    n: usize,
    budget: &BudgetTracker<'_>,
) -> Option<Vec<[f64; 2]>> {
    const STEP: usize = 4;
    let side = (n - 1).div_ceil(STEP) + 1;
    let mut motion = vec![[0.0; 2]; side * side];
    // Transpose the support relation. Only controls whose window contains
    // at least three suspect cells can win. Do not even materialize the
    // agreement windows of unrelated regions.
    debug_assert_eq!((n - 1) % STEP, 0);
    let mut support = vec![0u8; side * side];
    let controls =
        |x: usize| x.saturating_sub(STEP).div_ceil(STEP)..=((x + STEP) / STEP).min(side - 1);
    for (i, &vote) in evidence.iter().enumerate() {
        if vote <= 0 {
            continue;
        }
        for r in controls(i / n) {
            for c in controls(i % n) {
                support[r * side + c] += 1;
            }
        }
    }
    let mut moved = vec![false; n * n];
    let mut changed = false;
    let mut observations = Vec::with_capacity((2 * STEP + 1).pow(2));
    for vr in 0..side {
        if !budget.can_afford_us(450) {
            return None;
        }
        for vc in 0..side {
            if support[vr * side + vc] < 3 {
                continue;
            }
            let (y, x) = ((vr * STEP).min(n - 1), (vc * STEP).min(n - 1));
            let rows = y.saturating_sub(STEP)..=(y + STEP).min(n - 1);
            let cols = x.saturating_sub(STEP)..=(x + STEP).min(n - 1);
            observations.clear();
            for r in rows {
                for c in cols.clone() {
                    let i = r * n + c;
                    if evidence[i] == 0 {
                        continue;
                    }
                    let bad = evidence[i] > 0;

                    let weight = (STEP + 1 - y.abs_diff(r)) * (STEP + 1 - x.abs_diff(c));
                    observations.push((r, c, bad, (llr[i] < 0.0) ^ bad, weight as i32));
                }
            }

            let mut best = 0;
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let mut score = -8 * (dx.abs() + dy.abs());
                    let mut explained = 0;
                    for &(r, c, bad, expected, w) in &observations {
                        let row = (r as i32 + dy) as usize;
                        let col = (c as i32 + dx) as usize;
                        if row >= n || col >= n {
                            score -= w;
                            continue;
                        }
                        let value = llr[row * n + col];
                        if value.abs() < 0.5 {
                            continue;
                        }
                        let matches = (value < 0.0) == expected;
                        if bad && matches {
                            score += w;
                            explained += 1;
                        }
                        if !bad && !matches {
                            score -= w;
                        }
                    }
                    if explained >= 3 && score > best {
                        motion[vr * side + vc] = [f64::from(dx), f64::from(dy)];
                        best = score;
                    }
                }
            }
            if best > 0 {
                changed = true;
                // Bilinear basis functions vanish exactly at the next control.
                let span = |k: usize| k.saturating_sub(STEP - 1)..(k + STEP).min(n);
                for r in span(y) {
                    moved[r * n + span(x).start..r * n + span(x).end].fill(true);
                }
            }
        }
    }
    if !changed {
        return None;
    }
    let sample = |a: &[[f64; 2]], len: usize, x: f64, y: f64| {
        let c = (x.floor() as usize).min(len - 2);
        let r = (y.floor() as usize).min(len - 2);
        let (u, v) = (x - c as f64, y - r as f64);
        let i = r * len + c;
        [0, 1].map(|k| {
            (1. - v) * ((1. - u) * a[i][k] + u * a[i + 1][k])
                + v * ((1. - u) * a[i + len][k] + u * a[i + len + 1][k])
        })
    };
    let mut out = xy.to_vec();
    for (i, active) in moved.into_iter().enumerate() {
        if !active {
            continue;
        }
        let (x, y) = ((i % n) as f64, (i / n) as f64);
        let [dx, dy] = sample(&motion, side, x / STEP as f64, y / STEP as f64);
        let (u, v) = (x + dx, y + dy);
        if u >= 0. && v >= 0. && u <= (n - 1) as f64 && v <= (n - 1) as f64 {
            out[i] = sample(xy, n, u, v);
        }
    }
    Some(out)
}

#[cfg(feature = "learned-lattice")]
pub(crate) mod chords;

trait Displacement {
    fn ends(&self) -> (usize, usize);
    fn jump(&self) -> [i32; 2];
}

impl Displacement for (usize, usize, i32, i32, i64) {
    #[inline]
    fn ends(&self) -> (usize, usize) {
        (self.0, self.1)
    }
    #[inline]
    fn jump(&self) -> [i32; 2] {
        [self.2, self.3]
    }
}

pub(crate) mod potential;
#[cfg(feature = "learned-lattice")]
use potential::integrate;

/// Project inconsistent integer jumps onto graph gradients, then reweight their
/// joint (u,v) residuals once. This is a proposal for optical verification:
/// it carries no integer-TV optimality or min-cut persistency certificate.
#[cfg(test)]
pub(crate) fn relaxed_lattice_addresses(
    state: &LatticeTransportState,
    policy: LatticePolicy,
    budget: &BudgetTracker<'_>,
) -> Option<Vec<[i32; 2]>> {
    propose_addresses(state, policy, budget, None).map(|field| field.addresses)
}

/// The mask can only withhold corners from a second interpolation. It has
/// no effect on the observation graph, the component gauge or the TV dual.
pub(crate) struct AddressField {
    #[cfg(feature = "learned-lattice")]
    marginal: Option<jumps::Marginal>,
    // Gauge used to fit absolute constraints. Preserve it even if the
    // subsequent re-election prefers a different integer translation.
    anchor_frame: Option<origins::Origins>,
    pub(crate) addresses: Vec<[i32; 2]>,
    pub(crate) reliable: Vec<bool>,
}

impl AddressField {
    /// The certificate and slack of another objective are never returned.
    pub(crate) fn marginal(
        &mut self,
        state: &LatticeTransportState,
        budget: &BudgetTracker<'_>,
    ) -> Option<&[[i32; 2]]> {
        #[cfg(feature = "learned-lattice")]
        if let Some(job) = &mut self.marginal {
            return job.advance(state, &self.addresses, budget);
        }
        let _ = (state, budget);
        Some(&[])
    }

    pub(crate) fn anchored(&self, state: &LatticeTransportState) -> Option<LabeledLatticeSet> {
        Some(origins::materialize(
            state,
            &self.addresses,
            self.anchor_frame.clone()?,
        ))
    }
}

#[cfg(test)]
pub(crate) fn propose_addresses(
    state: &LatticeTransportState,
    policy: LatticePolicy,
    budget: &BudgetTracker<'_>,
    prior: Option<observation::AnchorPrior>,
) -> Option<AddressField> {
    match potential::solve(
        state,
        policy,
        budget,
        prior,
        &mut None,
        "fixture",
        &mut Default::default(),
    ) {
        potential::Outcome::Ready(field) => Some(field),
        _ => None,
    }
}

/// Runs exact integer Graph-TV `s-t` min-cut repair on BOTH axes `(u, v)` of `state`, re-centering
/// each connected component root to `(0, 0)`.
pub fn repair_lattice_mincut(state: &LatticeTransportState) -> MinCutRepairResult {
    repair_lattice_with_budget(state, None, None).unwrap()
}

pub(crate) fn repair_lattice_with_budget(
    state: &LatticeTransportState,
    relaxed: Option<&[[i32; 2]]>,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<MinCutRepairResult> {
    GraphTvProgress::new(state, relaxed).advance(state, budget)
}

/// A job always travels with its immutable transport graph. Only geometry,
/// residual capacities and dual witnesses are carried across frame boundaries.
pub(crate) struct GraphTvProgress {
    u: AxisProgress,
    v: AxisProgress,
    edges_u: Vec<AxisEdge>,
    edges_v: Vec<AxisEdge>,
    solved_u: Option<AxisSolution>,
}

impl GraphTvProgress {
    pub(crate) fn capture_cursor(&self, cursor: &mut qristal_trace::ChartCursor) {
        cursor.cut_steps = [self.u.steps as u32, self.v.steps as u32];
        let active = if self.solved_u.is_some() {
            cursor.cut_axis = 2;
            &self.v
        } else {
            cursor.cut_axis = 1;
            &self.u
        };
        if let Some(c) = &active.cut {
            cursor.sent = c.sent;
            cursor.demand = c.demand;
        }
    }

    pub(crate) fn new(state: &LatticeTransportState, relaxed: Option<&[[i32; 2]]>) -> Self {
        let edges_u: Vec<(usize, usize, i32, i64)> = state
            .edges
            .iter()
            .map(|&(i, j, ju, _, w)| (i, j, ju, w))
            .collect();
        let edges_v: Vec<(usize, usize, i32, i64)> = state
            .edges
            .iter()
            .map(|&(i, j, _, jv, w)| (i, j, jv, w))
            .collect();

        Self::with_edges(state, relaxed, edges_u, edges_v)
    }

    fn with_edges(
        state: &LatticeTransportState,
        relaxed: Option<&[[i32; 2]]>,
        edges_u: Vec<AxisEdge>,
        edges_v: Vec<AxisEdge>,
    ) -> Self {
        // The axes separate for L1 graph TV. A rounded Laplacian proposal
        // may be cheaper on one axis only. Retain the tree on ties and always
        // run the integer solver, including its dual feasibility check.
        let seed = |axis: usize, edges: &[_]| {
            let project = |a: &[[i32; 2]]| a.iter().map(|p| p[axis]).collect::<Vec<_>>();
            let tree = project(&state.tree_addresses);
            if let Some(proposal) = relaxed.filter(|a| a.len() == tree.len()) {
                let candidate = project(proposal);
                if graph_tv_cost(&candidate, edges) < graph_tv_cost(&tree, edges) {
                    return candidate;
                }
            }
            tree
        };
        let init_u = seed(0, &edges_u);
        let init_v = seed(1, &edges_v);
        Self {
            u: AxisProgress::new(init_u),
            v: AxisProgress::new(init_v),
            edges_u,
            edges_v,
            solved_u: None,
        }
    }

    pub(crate) fn advance(
        &mut self,
        state: &LatticeTransportState,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<MinCutRepairResult> {
        self.advance_with_flow(state, budget)
            .map(|(solution, _)| solution)
    }

    pub(crate) fn advance_canonical(
        &mut self,
        state: &LatticeTransportState,
        budget: &BudgetTracker<'_>,
    ) -> Option<optimal_face::CutSolution> {
        let (result, flows) = self.advance_with_flow(state, Some(budget))?;
        Some(optimal_face::CutSolution::canonical(result, flows))
    }

    fn advance_with_flow(
        &mut self,
        state: &LatticeTransportState,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<(MinCutRepairResult, [Vec<i64>; 2])> {
        if self.solved_u.is_none() {
            self.solved_u = Some(self.u.advance(&self.edges_u, 64, budget)?);
        }
        let (sol_v, steps_v, _, fv, slack_v, cert_v) = self.v.advance(&self.edges_v, 64, budget)?;
        let (sol_u, steps_u, _, fu, slack_u, cert_u) = self.solved_u.take()?;
        let mut addresses = Vec::with_capacity(state.pts.len());
        for (idx, &comp) in state.component.iter().enumerate() {
            addresses.push([sol_u[idx] - sol_u[comp], sol_v[idx] - sol_v[comp]]);
        }
        let conflicts = state
            .edges
            .iter()
            .filter(|&&(i, j, ju, jv, _)| {
                addresses[j][0] - addresses[i][0] != ju || addresses[j][1] - addresses[i][1] != jv
            })
            .count();

        Some((
            MinCutRepairResult {
                addresses,
                conflicts,
                steps_u,
                steps_v,
                tight_slack_u: slack_u,
                tight_slack_v: slack_v,
                dual_certified: cert_u && cert_v,
            },
            [fu, fv],
        ))
    }
}

mod address;
pub use address::ComponentFrame;
mod origins;
pub use origins::label_lattice_vertices;
pub(crate) use origins::label_nearby_sizes;

/// Helper converting `TwoFinderRole` into canonical `(role_id, FinderObs)` pairs for `build_lattice_transport`.
#[inline]
pub fn two_finder_pairs(
    first: FinderObs,
    second: FinderObs,
    role: TwoFinderRole,
) -> [(u8, FinderObs); 2] {
    match role {
        TwoFinderRole::TlTr => [(0, first), (1, second)],
        TwoFinderRole::TlBl => [(0, first), (2, second)],
        TwoFinderRole::TrBl => [(1, first), (2, second)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_spacing_matches_all_pairs_at_cell_and_distance_boundaries() {
        for radius in [2., 2.01, 3.5, 5., 32.01] {
            let mut grid = PeakSpacing::new(101, 88, radius, 2048);
            let mut accepted: Vec<(usize, usize)> = vec![];
            for (x, y) in [(0usize, 0usize), (2, 0), (3, 4), (100, 87), (99, 86)]
                .into_iter()
                .chain((0..2000).map(|i| ((i * 313) % 101, (i * 137) % 88)))
            {
                let keep = accepted.iter().all(|&(a, b)| {
                    let dx = x.abs_diff(a);
                    let dy = y.abs_diff(b);
                    (dx * dx + dy * dy) as f64 >= radius * radius
                });
                assert_eq!(grid.accept(x, y), keep);
                if keep {
                    accepted.push((x, y));
                }
            }
        }
    }

    #[test]
    fn compressed_cells_preserve_ties_empty_spans_and_clamped_points() {
        let sites = [
            [2.5, 0.],
            [-1., 2.],
            [-1., 0.],
            [1.5, 0.],
            [-1., 0.],
            [2048., 0.],
            [600., 0.],
        ];
        let grid = CellGrid2D::build(&sites, 1.);
        let mut seen = vec![];
        grid.for_each_in_radius(0., 0., 4096., |i| seen.push(i));
        assert_eq!(seen, [2, 4, 3, 0, 5, 6, 1]);
        seen.clear();
        grid.for_each_in_radius(-1., 0., 0., |i| seen.push(i));
        assert_eq!(seen, [2, 4]);
    }

    #[test]
    fn exact_ties_for_all_half_luma_values() {
        for v in 0u16..=510 {
            assert_eq!(half_even(v), (f32::from(v) * 0.5).round_ties_even() as u8);
        }
    }

    #[test]
    fn compressed_slope_index_agrees_with_every_partition() {
        let slopes = core::array::from_fn(|i| ((i + 1) as f64 * core::f64::consts::PI / 36.).tan());
        // Both slope thresholds and lookup cells can cause a change.
        // Include both sides even at the shared boundary at pi/4.
        for x in 0..=32 {
            for d in [-1e-9, 0., 1e-9] {
                let f = ((f64::from(x) / 32.) + d).clamp(0., 1.);
                if !(0.0 < f && f < 1.) || f == 0.5 {
                    continue;
                }
                let k = slopes.partition_point(|&m| f >= m * (1. - f));
                for z in [0.0001, 1., 225.5] {
                    assert_eq!(tangent_bin([(1. - f) * z, f * z], &slopes), k as u8);
                    assert_eq!(tangent_bin([-(1. - f) * z, f * z], &slopes), 35 - k as u8);
                }
            }
        }
    }

    #[test]
    fn undirected_tangent_bins_match_angular_reference_at_boundaries() {
        use core::f64::consts::PI;
        let slopes = core::array::from_fn(|i| ((i + 1) as f64 * PI / 36.).tan());
        for i in -720..=720 {
            let angle = f64::from(i) * PI / 360.;
            for offset in [-1e-13, 0., 1e-13] {
                let (y, x) = (angle + offset).sin_cos();
                let mut a = y.atan2(x);
                if a < 0. {
                    a += PI;
                }
                if a >= PI {
                    a -= PI;
                }
                assert_eq!(
                    tangent_bin([x, y], &slopes),
                    ((a / PI * 36.).floor() as u8).min(35)
                );
            }
        }
    }
    #[test]
    fn detail_sampling_respects_pixel_and_pitch_limits() {
        assert_eq!(detail_scale(320, 320, 7.), Some(2.));
        assert_eq!(detail_scale(400, 385, 8.3), Some(1.75));
        assert_eq!(detail_scale(801, 800, 8.), None);
        assert_eq!(detail_scale(801, 800, 12.), Some(0.875));
        assert_eq!(detail_scale(1200, 1200, 16.), Some(0.625));
        assert_eq!(detail_scale(1500, 1600, 16.), Some(0.5));
        assert_eq!(detail_scale(1501, 1600, 16.), None);
        assert_eq!(detail_scale(1200, 1200, 31.), None);
        assert_eq!(detail_scale(1200, 1200, f64::NAN), None);
        assert_eq!(detail_scale(1200, 0, 16.), None);
        assert_eq!(detail_scale(usize::MAX, 2, 7.), None);
        for side in 24..775 {
            if let Some(scale) = detail_scale(side, side, 8.1) {
                assert!((scale * side as f64).powi(2) <= DETAIL_PIXEL_LIMIT as f64);
                assert!(scale * 8.1 <= DETAIL_MAX_PITCH);
            }
        }
    }

    #[test]
    fn address_field_needs_joint_support_and_preserves_unrelated_cells() {
        use qristal_hal::{BudgetPolicy, FixedClock};
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        let n = 21;
        let xy: Vec<_> = (0..n * n)
            .map(|i| [(i % n) as f64, (i / n) as f64])
            .collect();
        let mut votes = vec![0; n * n];
        let mut llr = vec![5.; n * n];
        for r in 6..=10 {
            llr[r * n + 9] = -5.;
            if r <= 7 {
                votes[r * n + 8] = 1;
            }
        }
        assert!(repair_address_field(&xy, &llr, &votes, n, &budget).is_none());
        for r in 8..=10 {
            votes[r * n + 8] = 1;
        }
        let new = repair_address_field(&xy, &llr, &votes, n, &budget).unwrap();
        assert_eq!(new[8 * n + 8], xy[8 * n + 9]);
        assert_eq!(new[18 * n + 18], xy[18 * n + 18]);
        assert_eq!(xy[8 * n + 8], [8., 8.]);
    }

    struct PollClock(core::sync::atomic::AtomicUsize);
    impl qristal_hal::MonotonicClock for PollClock {
        fn now_us(&self) -> u64 {
            if self.0.fetch_add(1, core::sync::atomic::Ordering::Relaxed) < 2 {
                0
            } else {
                100_000
            }
        }
    }

    #[test]
    fn blocking_flow_resumes_on_the_same_path_order() {
        let mut graph = Dinic::new(98);
        for i in 1..=96 {
            graph.add_directed(0, i, 1);
            graph.add_directed(i, 97, 1);
        }
        let mut sent = 0;
        for expected in [32, 64] {
            let clock = PollClock(Default::default());
            let budget = BudgetTracker::new(&clock, qristal_hal::BudgetPolicy::realtime_42ms());
            assert_eq!(
                graph.advance_flow(0, 97, 96, &mut sent, Some(&budget)),
                None
            );
            assert!(graph.resume_level);
            assert_eq!(sent, expected);
            assert!(graph.adj[0][..expected as usize].iter().all(|a| a.cap == 0));
        }
        assert_eq!(graph.advance_flow(0, 97, 96, &mut sent, None), Some(()));
        assert_eq!(sent, 96);
        assert!(!graph.residual_reachable(0)[97]);
    }

    #[test]
    fn completed_axis_survives_a_deadline_and_preserves_the_dual_witness() {
        let state = LatticeTransportState {
            rough_n: 21,
            pitch_px: 5.,
            tl_center: [0.; 2],
            basis: [1., 0., 0., 1.],
            finder_rings: Vec::new(),
            pts: vec![[0.; 2]; 3],
            z_norm: vec![[0.; 2]; 3],
            local_frames: Vec::new(),
            edges: vec![(0, 1, 1, 1, 10), (1, 2, 1, 1, 10), (0, 2, 2, 1, 1)],
            tree_addresses: vec![[0, 0], [1, 1], [2, 1]],
            component: vec![0; 3],
            tree_conflicts: 1,
        };
        let reference = repair_lattice_mincut(&state);
        let mut job = GraphTvProgress::new(&state, None);
        let clock = PollClock(Default::default());
        let budget = BudgetTracker::new(&clock, qristal_hal::BudgetPolicy::realtime_42ms());
        assert!(job.advance(&state, Some(&budget)).is_none());
        assert!(job.solved_u.is_some());
        let v = job.advance(&state, None).unwrap();
        assert!(v.dual_certified && reference.dual_certified);
        assert_eq!(
            (v.steps_u, v.steps_v, v.conflicts),
            (reference.steps_u, reference.steps_v, reference.conflicts)
        );
        assert_eq!(v.addresses, reference.addresses);
        assert_eq!(v.tight_slack_u, reference.tight_slack_u);
        assert_eq!(v.tight_slack_v, reference.tight_slack_v);
    }

    #[test]
    fn integer_tv_seeds_each_axis_separately_and_keeps_dual_check() {
        let state = LatticeTransportState {
            rough_n: 21,
            pitch_px: 5.,
            tl_center: [0.; 2],
            basis: [1., 0., 0., 1.],
            finder_rings: Vec::new(),
            pts: vec![[0.; 2]; 3],
            z_norm: vec![[0.; 2]; 3],
            local_frames: Vec::new(),
            edges: vec![(0, 1, 1, 0, 10), (1, 2, 1, 0, 10), (0, 2, 1, 0, 1)],
            tree_addresses: vec![[0, 0], [1, 0], [1, 0]],
            component: vec![0; 3],
            tree_conflicts: 1,
        };
        let tree = repair_lattice_mincut(&state);
        // Better u, worse v, and a different origin.
        let proposal = [[4, 2], [5, 3], [6, 4]];
        let warm = repair_lattice_with_budget(&state, Some(&proposal), None).unwrap();
        assert!(tree.dual_certified && warm.dual_certified);
        assert_eq!(warm.addresses, tree.addresses);
        assert_eq!(warm.addresses, vec![[0, 0], [1, 0], [2, 0]]);
        assert!(tree.steps_u > 0);
        assert_eq!((warm.steps_u, warm.steps_v), (0, 0));
    }

    #[test]
    fn a_cut_to_an_anchor_set_does_not_pin_relative_addresses() {
        let edges = [(0, 1, 1, 1, 3), (1, 2, 1, 1, 3)];
        let pin = |anchors: &[usize], delta| {
            certify_persistent_vertices(3, &edges, &[3, 3], &[3, 3], anchors, delta)
        };
        // x=(0,1,2), h=(0,1,1) costs 3. Contracting 0 and 2 would report 6.
        assert_eq!(pin(&[0, 2], 5), vec![false; 3]);
        assert_eq!(pin(&[2, 0], 5), vec![false; 3]);
        assert_eq!(pin(&[0], 5), vec![true, false, false]);
        assert_eq!(pin(&[0, 2], 2), vec![true; 3]);
        assert_eq!(pin(&[0, 3], 0), vec![false; 3]);
        assert_eq!(pin(&[0], i64::MAX), vec![false; 3]);
    }

    #[test]
    fn weak_bridge_does_not_pin_a_high_degree_clique() {
        let mut edges = vec![(0, 1, 0, 0, 1)];
        for i in 1..8 {
            for j in i + 1..8 {
                edges.push((i, j, 0, 0, 25));
            }
        }
        let slack: Vec<_> = edges.iter().map(|e| e.4).collect();
        let pinned = certify_persistent_vertices(8, &edges, &slack, &slack, &[0], 5);
        assert_eq!(
            pinned,
            vec![true, false, false, false, false, false, false, false]
        );
    }

    #[test]
    fn mincut_graph_tv_certifies_kkt_duality_and_persistency_on_32_random_graphs() {
        let edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)];
        let mut seed = 0x2770_1234_u64;
        let mut next_rng = || -> u64 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seed >> 33
        };

        for _ in 0..32 {
            let mut e_u = Vec::with_capacity(edges.len());
            let mut e_full = Vec::with_capacity(edges.len());
            for &(i, j) in &edges {
                let w = 1 + (next_rng() % 5) as i64;
                let y = (next_rng() % 5) as i32 - 2;
                e_u.push((i, j, y, w));
                e_full.push((i, j, y, y, w));
            }
            let (x_opt, _, cost, _dual, slack, ok) = repair_axis_graph_tv(&[0, 0, 0, 0], &e_u, 32);
            assert!(ok, "KKT primal-dual strong duality certificate must hold");

            // Check exact dual persistency inequality against all 125 integer perturbations `h in [-2..=2]^3`
            for delta in [0i64, 1, 3, 5] {
                let pinned = certify_persistent_vertices(4, &e_full, &slack, &slack, &[0], delta);
                for h1 in -2..=2 {
                    for h2 in -2..=2 {
                        for h3 in -2..=2 {
                            let h = [0, h1, h2, h3];
                            let x_pert = [
                                x_opt[0] + h[0],
                                x_opt[1] + h[1],
                                x_opt[2] + h[2],
                                x_opt[3] + h[3],
                            ];
                            let gap = graph_tv_cost(&x_pert, &e_u) - cost;
                            assert!(gap >= 0, "x_opt must be global integer optimum");
                            if gap <= delta {
                                for v in 1..4 {
                                    if pinned[v] {
                                        assert_eq!(
                                            h[v], 0,
                                            "persistency theorem violated at v={v}, delta={delta}, gap={gap}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
