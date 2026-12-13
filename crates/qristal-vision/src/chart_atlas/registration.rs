//! Resolve the frame of a relative lattice using only observed function modules.
//!
//! A loop-consistent graph can have the wrong origin, a wrong version, or
//! a rotated set of finder roles. For an old integer corner z and a trial
//! window (a, m), use x = R(z-a) + b_m. Module indices use b_(m-1).
//! Mixing these two translations shifts an entire row or column.
//!
//! The three square-ring correlations can be queried in constant time
//! from two summed-area tables. All rotations share the same four rings.
//! The shortlist is heuristic. A score cannot certify a read.

use super::{BudgetTracker, LabeledLatticeSet, SoftGrid};
use crate::lattice_transport::ComponentFrame;
use alloc::{vec, vec::Vec};
use qristal_codec::{tables::fixed_function_bit, Version};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Window {
    pub n: usize,
    /// Upper-left of this square in the old, unrotated lattice.
    pub start: [i32; 2],
    pub turns: u8,
}

impl Window {
    pub fn frame(self) -> Option<ComponentFrame> {
        let n = i32::try_from(self.n).ok()?;
        let (swap, negative, origin) = match self.turns {
            0 => (false, [false, false], [0, 0]),
            1 => (true, [true, false], [n, 0]),
            2 => (false, [true, true], [n, n]),
            3 => (true, [false, true], [0, n]),
            _ => return None,
        };
        ComponentFrame {
            swap,
            negative,
            origin,
        }
        .rebase(self.start)
    }

    fn source(self, x: i32, y: i32) -> [i32; 2] {
        let end = self.n as i32 - 1;
        let (u, v) = match self.turns {
            0 => (x, y),
            1 => (y, end - x),
            2 => (end - x, end - y),
            _ => (end - y, x),
        };
        [u + self.start[0], v + self.start[1]]
    }

    pub fn labels(self, base: &LabeledLatticeSet) -> Option<LabeledLatticeSet> {
        let transform = self.frame()?;
        let mut out = base.clone();
        let mut keep = 0;
        for (i, &z) in base.z_int.iter().enumerate() {
            let x = transform.physical(z)?;
            if x.iter().all(|&v| (0..=self.n as i32).contains(&v)) {
                out.z_int[keep] = x;
                out.p_px[keep] = base.p_px[i];
                out.vertex_ids[keep] = base.vertex_ids[i];
                keep += 1;
            }
        }
        if keep < 24 {
            return None;
        }
        out.qr_size = self.n;
        out.z_int.truncate(keep);
        out.p_px.truncate(keep);
        out.vertex_ids.truncate(keep);
        for (_, o, _) in &mut out.component_shifts {
            *o = transform.physical(*o)?;
        }
        Some(out)
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct Mass {
    signal: f32,
    mass: f32,
    area: u32,
}

impl Mass {
    fn add(self, b: Self) -> Self {
        Self {
            signal: self.signal + b.signal,
            mass: self.mass + b.mass,
            area: self.area + b.area,
        }
    }
    fn score(self, total: u32) -> Option<f32> {
        if self.mass < 1. || self.area * 2 < total {
            return None;
        }
        Some(self.signal / self.mass * (self.area as f32 / total as f32).sqrt())
    }
}

struct Integral {
    n: usize,
    data: Vec<[f32; 2]>,
}

impl Integral {
    fn new(g: &SoftGrid) -> Self {
        let n = g.size;
        let s = n + 1;
        let mut data = vec![[0., 0.]; s * s];
        for (r, row) in g.llr.chunks_exact(n).enumerate() {
            let mut a = [0., 0.];
            for (c, &v) in row.iter().enumerate() {
                let k = (r + 1) * s + c + 1;
                a[0] += v;
                a[1] += v.abs();
                data[k] = [a[0] + data[k - s][0], a[1] + data[k - s][1]];
            }
        }
        Self { n, data }
    }
    fn square(&self, x: i32, y: i32, width: i32) -> Mass {
        let at = |p: i32| p.clamp(0, self.n as i32) as usize;
        let (l, t, r, b) = (at(x), at(y), at(x + width), at(y + width));
        let s = self.n + 1;
        let sum = |i: usize| {
            (self.data[b * s + r][i] - self.data[t * s + r][i])
                - (self.data[b * s + l][i] - self.data[t * s + l][i])
        };
        Mass {
            signal: sum(0),
            mass: sum(1),
            area: ((r - l) * (b - t)) as u32,
        }
    }
    fn ring(&self, x: i32, y: i32, dx: i32, dy: i32) -> Mass {
        let mut q = self.square(x, y, 8);
        let black = |j: i32| self.square(x + dx + j, y + dy + j, 7 - 2 * j).signal;
        q.signal -= 2. * (black(0) - black(1) + black(2));
        q
    }
    /// Top-left, top-right, bottom-right and bottom-left. The missing
    /// finder rotates backward as a canonical point rotates forward.
    fn four(&self, x: i32, y: i32, n: i32) -> [Mass; 4] {
        let (r, b) = (x + n - 8, y + n - 8);
        [
            self.ring(x, y, 0, 0),
            self.ring(r, y, 1, 0),
            self.ring(r, b, 1, 1),
            self.ring(x, b, 0, 1),
        ]
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Fit {
    pub window: Window,
    pub score: f32,
    pub visible: f32,
    rings: Mass,
}

fn shortlist(set: &mut Vec<Fit>, a: Fit) {
    const KEEP: usize = 12;
    if set.len() == KEEP && set[KEEP - 1].score >= a.score {
        return;
    }
    let idx = set.partition_point(|p| p.score >= a.score);
    if set.len() == KEEP {
        set.pop();
    }
    set.insert(idx, a);
}

/// The orientation search uses direct observations. No parsing, payload
/// features or filled-in cells participate in this score.
pub(super) fn proposals(g: &SoftGrid, budget: &BudgetTracker<'_>) -> Vec<Fit> {
    let n = g.size as i32;
    if Version::from_matrix_size(g.size).is_none() || g.llr.len() != g.size * g.size {
        return Vec::new();
    }
    let integral = Integral::new(g);
    let mut list = Vec::with_capacity(12);
    for d in [0, 4, -4, 8, -8] {
        let m = n + d;
        if !(21..=177).contains(&m) {
            continue;
        }
        if !budget.can_afford_us(450) {
            return Vec::new();
        }
        let mut steps = [0, -1, 1, -2, 2, -d, -d / 2, -d + 1, -d - 1];
        steps.sort_unstable();
        let choices = || {
            steps
                .iter()
                .enumerate()
                .filter_map(|(i, &x)| (i == 0 || steps[i - 1] != x).then_some(x))
        };
        for x in choices() {
            for y in choices() {
                let rings = integral.four(x, y, m);
                for turns in 0..4 {
                    let skip = (6 - turns) % 4;
                    let mut mass = Mass::default();
                    for (j, &ring) in rings.iter().enumerate() {
                        if j != skip {
                            mass = mass.add(ring);
                        }
                    }
                    let Some(score) = mass.score(192) else {
                        continue;
                    };
                    let window = Window {
                        n: m as usize,
                        start: [x, y],
                        turns: turns as u8,
                    };
                    shortlist(
                        &mut list,
                        Fit {
                            window,
                            score,
                            visible: 0.,
                            rings: mass,
                        },
                    );
                }
            }
        }
    }
    // Charge the non-finder tests once per distinct shortlisted size.
    let mut done = [false; 41];
    let mut extra = Vec::new();
    for i in 0..list.len() {
        if !budget.can_afford_us(400) {
            return Vec::new();
        }
        let m = list[i].window.n;
        let Some(version) = Version::from_matrix_size(m) else {
            continue;
        };
        if core::mem::replace(&mut done[usize::from(version.0)], true) {
            continue;
        }
        extra.clear();
        for y in 0..m {
            for x in 0..m {
                if (y < 8 && (x < 8 || x + 8 >= m)) || (x < 8 && y + 8 >= m) {
                    continue;
                }
                if let Some(bit) = fixed_function_bit(version, y, x) {
                    extra.push((x as i32, y as i32, if bit == 0 { 1f32 } else { -1f32 }));
                }
            }
        }
        let total = 192 + extra.len() as u32;
        for fit in list.iter_mut().filter(|f| f.window.n == m) {
            let mut mass = fit.rings;
            for &(x, y, pol) in &extra {
                let [u, v] = fit.window.source(x, y);
                if u < 0 || v < 0 || u >= n || v >= n {
                    continue;
                }
                let l = g.llr[(v * n + u) as usize];
                mass.signal += pol * l;
                mass.mass += l.abs();
                mass.area += 1;
            }
            fit.visible = mass.area as f32 / total as f32;
            fit.score = mass.score(total).unwrap_or(-2.);
        }
    }
    list.sort_by(|a, b| b.score.total_cmp(&a.score));
    list
}

use super::{
    build_control_grid_33x33, dedup_addressed_corners, interpolate_with_dependencies,
    origin_choice::{Comparison, Support},
    proposals::{function_evidence, receipt},
    LatticeChartDecodeHit, LatticeRead, LatticeTransportState, SampleGeometry,
};
use qristal_trace::{DecisionRecord, FrameRegistration, InterpolationStencil};

pub(super) struct Trial<'a, 'b> {
    pub gray: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub state: &'a LatticeTransportState,
    pub base: &'a SampleGeometry,
    pub read: &'a LatticeRead,
    pub plans: &'a [(SampleGeometry, Support)],
    pub budget: &'a BudgetTracker<'b>,
}

struct Observation {
    xy: Vec<[f64; 2]>,
    stencils: Vec<InterpolationStencil>,
    read: LatticeRead,
}

/// Pure rotation permutes the *actual samples* of this exposure, including
/// the interpolation stencil of each module. This is not a new observation.
fn permutation(window: Window, base: &SampleGeometry, read: &LatticeRead) -> Option<Observation> {
    let n = window.n;
    if n != base.n || window.start != [0, 0] || base.stencils.len() != n * n {
        return None;
    }
    let frame = window.frame()?;
    let mut xy = Vec::with_capacity(n * n);
    let mut stencils = Vec::with_capacity(n * n);
    let mut llr = Vec::with_capacity(n * n);
    let mut raw = Vec::with_capacity(n * n);
    let mut nearest = Vec::with_capacity(n * n);
    let step = (n + 1) as i32;
    for r in 0..n as i32 {
        for c in 0..n as i32 {
            let [u, v] = window.source(c, r);
            let i = v as usize * n + u as usize;
            xy.push(base.xy[i]);
            llr.push(read.adaptive.llr[i]);
            raw.push(read.raw[i]);
            nearest.push(read.nearest[i]);
            let mut stencil = base.stencils[i];
            for vertex in &mut stencil.vertices[..usize::from(stencil.count)] {
                let id = i32::from(*vertex);
                let [x, y] = frame.physical([id % step, id / step])?;
                *vertex = u16::try_from(y * step + x).ok()?;
            }
            stencils.push(stencil);
        }
    }
    let adaptive = SoftGrid { size: n, llr };
    Some(Observation {
        xy,
        stencils,
        read: LatticeRead {
            raw,
            nearest,
            levels: read.levels,
            adaptive,
            affected: 0,
        },
    })
}

enum Registration {
    Frame(Window),
    #[cfg(feature = "learned-lattice")]
    Patterns,
}

impl Registration {
    fn patterns(&self) -> bool {
        match self {
            Self::Frame(_) => false,
            #[cfg(feature = "learned-lattice")]
            Self::Patterns => true,
        }
    }
    fn remapping(&self, n: usize) -> Option<Window> {
        match self {
            Self::Frame(w) if w.n == n && w.start == [0, 0] => Some(*w),
            _ => None,
        }
    }
}

impl Trial<'_, '_> {
    fn remap(&self, job: &Registration, l: &LabeledLatticeSet) -> Option<Observation> {
        if let Some(w) = job.remapping(self.base.n) {
            return permutation(w, self.base, self.read);
        }
        let (z, p, _) = dedup_addressed_corners(&l.z_int, &l.p_px, &l.vertex_ids, None);
        let mut stencils = Vec::new();
        let n = l.qr_size;
        let xy = interpolate_with_dependencies(&z, &p, n, Some(self.budget), Some(&mut stencils))?;
        if !self.budget.can_afford_us(600) {
            return None;
        }
        let read = LatticeRead::sample(self.gray, self.width, self.height, &xy, n);
        Some(Observation { xy, stencils, read })
    }

    #[cfg(feature = "learned-lattice")]
    pub fn can_refine(&self, score: f32) -> bool {
        // No alignment patterns exist on version 1. A very inconsistent
        // incidence graph needs a new measurement before local refinement.
        self.base.n >= 25
            && score > 0.2
            && self.state.tree_conflicts * 4 <= self.state.edges.len()
            && self
                .budget
                .can_afford_us(1350 + 2 * self.state.pts.len() as u64)
    }

    #[cfg(feature = "learned-lattice")]
    pub fn landmarks(
        &self,
        prior: f32,
        record: &mut DecisionRecord,
    ) -> Option<LatticeChartDecodeHit> {
        use crate::lattice_transport::chords;
        let mut step = qristal_trace::ChordTrial {
            size: self.base.n,
            before: prior,
            ..Default::default()
        };
        record.attempted |= 128;
        let start = self.budget.elapsed_us();
        let labels = chords::fit(
            self.state,
            &self.base.labels,
            |p| super::sample_luma(self.gray, self.width, self.height, p),
            self.budget,
            &mut step,
        );
        let sampled = self.budget.elapsed_us();
        let cost = sampled.saturating_sub(start);
        record.solve_us += cost;
        let d = &mut step.durations_us;
        match step.outcome {
            "observe" | "no-alignment" | "thin" => d[0] = cost,
            "graph" | "no-edge" => d[1] = cost.saturating_sub(d[0]),
            _ => d[2] = cost.saturating_sub(d[0] + d[1]),
        }
        record.chords = Some(alloc::boxed::Box::new(step));
        self.attempt(Registration::Patterns, labels?, sampled, record)
    }

    pub fn check(&self, prior: f32, record: &mut DecisionRecord) -> Option<LatticeChartDecodeHit> {
        let start = self.budget.elapsed_us();
        let set = proposals(&self.read.adaptive, self.budget);
        let sampled = self.budget.elapsed_us();
        record.registration_us = sampled.saturating_sub(start);
        record.solve_us += record.registration_us;
        let fit = set.first()?;
        let w = fit.window;
        if (w.n == self.base.n && w.turns == 0 && w.start == [0, 0])
            || fit.score < 0.5
            || fit.score - prior < 0.125
            || !self.budget.can_afford_us(1900)
        {
            return None;
        }
        record.registration = Some(FrameRegistration {
            from_size: self.base.n as u16,
            size: w.n as u16,
            start: w.start,
            turns: w.turns,
            from_score: prior,
            predicted: fit.score,
            coverage: fit.visible,
            measured: None,
            reused: w.n == self.base.n && w.start == [0, 0],
        });
        self.attempt(
            Registration::Frame(w),
            w.labels(&self.base.labels)?,
            sampled,
            record,
        )
    }

    /// A corrected frame and corrected individual addresses use the same
    /// read, alias checks and codec. A rejected frame must not overwrite
    /// a preceding pattern trial or attach it to the winning geometry.
    fn attempt(
        &self,
        job: Registration,
        labels: LabeledLatticeSet,
        sampled: u64,
        record: &mut DecisionRecord,
    ) -> Option<LatticeChartDecodeHit> {
        let patterns = job.patterns();
        let n = labels.qr_size;
        let mut step = record.chords.as_deref_mut().filter(|_| patterns);
        if (patterns && self.base.labels.same_assignment(&labels))
            || self
                .plans
                .iter()
                .any(|(g, _)| g.labels.same_assignment(&labels))
        {
            record.aliases = record.aliases.saturating_add(1);
            if let Some(s) = step {
                s.outcome = "alias";
            }
            return None;
        }
        if !patterns {
            record.attempted |= 64;
        }
        let sample = self.remap(&job, &labels);
        let measured = self.budget.elapsed_us().saturating_sub(sampled);
        record.read_us += measured;
        if let Some(s) = step.as_mut() {
            s.durations_us[3] = measured;
            s.outcome = "sample";
        }
        let Observation { xy, read, stencils } = sample?;
        if (patterns && self.base.xy == xy)
            || self.plans.iter().any(|(g, _)| g.n == n && g.xy == xy)
        {
            record.aliases = record.aliases.saturating_add(1);
            if let Some(s) = step {
                s.outcome = "alias";
            }
            return None;
        }
        let (signal, mass) = function_evidence(&read.adaptive);
        let score = Support::measured(signal, mass).score()?;
        if let Some(s) = step.as_mut() {
            s.after = Some(score);
            s.outcome = "sampled";
        } else if let Some(w) = &mut record.registration {
            w.measured = Some(score);
        }
        record.reads = record.reads.saturating_add(1);
        if !self.budget.can_afford_us(350) {
            return None;
        }
        // Keep a second acquisition available after a first graph that
        // has already consumed a deep check. Costs are admission estimates.
        let reserve = if patterns && record.previous_graphs == 0 && record.deep > 0 {
            6000
        } else {
            0
        };
        let deep = score >= if patterns { 0.85 } else { 0.70 }
            && self.budget.can_afford_us(2400 + reserve);
        record.deep = record.deep.saturating_add(u16::from(deep));
        let checking = self.budget.elapsed_us();
        let result = read.verify(self.budget, deep);
        let verify_us = self.budget.elapsed_us().saturating_sub(checking);
        record.verify_us += verify_us;
        if let Some(s) = step {
            s.deep = deep;
            s.durations_us[4] = verify_us;
            s.outcome = if result.is_some() {
                "accepted"
            } else {
                "no-hit"
            };
        }
        let (payload, soft_grid, sampling) = result?;
        let mut detail = receipt(
            self.state,
            labels,
            patterns || self.base.anchored,
            !patterns && self.base.sparse,
            false,
            Comparison::default(),
            measured,
            verify_us,
            stencils,
        );
        if !patterns {
            detail.registration = record.registration;
        }
        let (control_grid_33x33, corners_px) = build_control_grid_33x33(&xy, n);
        Some(LatticeChartDecodeHit {
            addresses: Some(detail),
            sampling,
            payload,
            soft_grid,
            module_xy: xy,
            stage_tag: if patterns {
                "lattice-anchored-chords"
            } else {
                "lattice-registered"
            },
            control_grid_33x33,
            corners_px,
            facet_count: 1,
            chart: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_codec::{encode_bytes, EcLevel, EncodeOptions};
    use qristal_hal::{BudgetPolicy, FixedClock};

    fn grid(version: u8) -> SoftGrid {
        let symbol = encode_bytes(
            b"lattice",
            EncodeOptions {
                version: Version::new(version),
                ec_level: EcLevel::M,
                mask: Some(3),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        SoftGrid {
            size: symbol.size,
            llr: symbol
                .modules
                .iter()
                .map(|&b| if b != 0 { -4. } else { 4. })
                .collect(),
        }
    }

    #[test]
    fn ring_integrals_match_all_visible_cells() {
        let g = grid(4);
        let p = Integral::new(&g);
        for dx in -6..=5 {
            for dy in -6..=5 {
                let target = Window {
                    n: 33,
                    start: [dx, dy],
                    turns: 0,
                };
                let rings = p.four(dx, dy, 33);
                for turns in 0..4 {
                    let w = Window { turns, ..target };
                    let mut direct = Mass::default();
                    let mut fast = Mass::default();
                    for (i, &v) in rings.iter().enumerate() {
                        if i != (6 - usize::from(turns)) % 4 {
                            fast = fast.add(v);
                        }
                    }
                    for c in 0..33 {
                        for r in 0..33 {
                            if !((r < 8 && !(8..25).contains(&c)) || (c < 8 && r >= 25)) {
                                continue;
                            }
                            let [x, y] = w.source(c, r);
                            if !(0..33).contains(&x) || !(0..33).contains(&y) {
                                continue;
                            }
                            let bit =
                                fixed_function_bit(Version(4), r as usize, c as usize).unwrap();
                            let v = g.llr[(y * 33 + x) as usize];
                            direct.signal += if bit == 1 { -v } else { v };
                            direct.mass += v.abs();
                            direct.area += 1;
                        }
                    }
                    assert_eq!(
                        (direct.signal, direct.mass, direct.area),
                        (fast.signal, fast.mass, fast.area)
                    );
                }
            }
        }
    }

    #[test]
    fn square_crop_translation_and_rotation_use_sensor_only() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        for v in [1, 4, 7, 12, 39, 40] {
            let g = grid(v);
            for turns in 0..4 {
                let w = Window {
                    turns,
                    start: if v == 40 { [0, 0] } else { [1, 2] },
                    n: g.size,
                };
                let f = w.frame().unwrap();
                let n = (g.size + 4).min(177);
                let mut src = SoftGrid {
                    size: n,
                    llr: vec![0.; n * n],
                };
                for r in 0..g.size {
                    for c in 0..g.size {
                        let [x, y] = w.source(c as i32, r as i32);
                        src.llr[y as usize * n + x as usize] = g.llr[r * g.size + c];
                        let q = f.physical([x, y]).unwrap();
                        let s = f.physical([x + 1, y + 1]).unwrap();
                        assert_eq!([q[0].min(s[0]), q[1].min(s[1])], [c as i32, r as i32]);
                    }
                }
                let fit = proposals(&src, &budget);
                assert_eq!(fit[0].window, w);
                assert!((fit[0].score - 1.).abs() < 1e-6);
            }
        }
        let zero = SoftGrid {
            size: 21,
            llr: vec![0.; 441],
        };
        assert!(proposals(&zero, &budget).is_empty());
    }

    #[test]
    fn rotation_preserves_luma_llr_and_each_source_vertex() {
        let g = grid(2);
        let n = g.size;
        let step = n + 1;
        let stencils = (0..n * n)
            .map(|i| {
                let k = (i / n * step + i % n) as u16;
                let s = step as u16;
                InterpolationStencil {
                    count: 2,
                    vertices: [k, k + s + 1, 0, 0, 0, 0, 0, 0],
                }
            })
            .collect();
        let xy: Vec<_> = (0..n * n).map(|i| [2. * i as f64, 5.]).collect();
        let labels = LabeledLatticeSet {
            qr_size: n,
            vote_support: 1,
            z_int: vec![],
            p_px: vec![],
            vertex_ids: vec![],
            component_shifts: vec![],
        };
        let base = SampleGeometry {
            xy,
            labels,
            anchored: true,
            sparse: false,
            n,
            corners: Vec::new(),
            stencils,
        };
        let read = LatticeRead {
            raw: (0..n * n).map(|i| i as f32).collect(),
            nearest: (0..n * n).map(|i| i as i16).collect(),
            levels: (120., 70.),
            adaptive: g,
            affected: n * n,
        };
        for turns in 1..=3 {
            let w = Window {
                turns,
                start: [0, 0],
                n,
            };
            let obs = permutation(w, &base, &read).unwrap();
            for i in 0..n * n {
                let j = obs.read.raw[i] as usize;
                assert_eq!(obs.xy[i], base.xy[j]);
                assert_eq!(obs.read.nearest[i] as usize, j);
                assert_eq!(obs.read.adaptive.llr[i], read.adaptive.llr[j]);
                let s = obs.stencils[i].vertices;
                let pair = [s[0] as usize, s[1] as usize];
                assert_eq!(pair.map(|z| z % step).into_iter().min().unwrap(), i % n);
                assert_eq!(pair.map(|z| z / step).into_iter().min().unwrap(), i / n);
            }
        }
    }
}
