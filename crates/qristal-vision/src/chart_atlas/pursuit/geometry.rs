//! Recover the planar arrangement for one jointly fitted chart. Require
//! orientation and visibility before using the all-visible read. A shape
//! that fails this numerical check can still reach the occlusion solver.
use super::{Box, Branch, Map, Point, Vec};
use alloc::vec;
use qristal_trace::{ChartEvidence, FacetEvidence, SurfaceFitEvidence};

struct Part {
    bits: usize,
    pixels: Vec<Point>,
    h: [f64; 9],
}
pub(super) struct Shape {
    parts: Vec<Part>,
    crossings: Vec<Point>,
    incidence_edges: Vec<Vec<usize>>,
    pub(super) edges: Vec<[usize; 3]>,
}

fn cross(a: Point, b: Point, c: Point) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn clip(input: &[Point], [x, y, t]: [f64; 3], positive: bool) -> Vec<Point> {
    let sign = if positive { 1. } else { -1. };
    let level = |p: Point| sign * (x * p[0] + y * p[1] + t);
    let mut out = Vec::new();
    if let Some(&end) = input.last() {
        let mut a = end;
        let mut lo = level(a);
        for &b in input {
            let hi = level(b);
            if lo * hi < 0. {
                let v = lo / (lo - hi);
                out.push([a[0] + (b[0] - a[0]) * v, a[1] + (b[1] - a[1]) * v]);
            }
            if hi >= 0. {
                out.push(b);
            }
            lo = hi;
            a = b;
        }
    }
    out
}
fn separated(a: &[Point], b: &[Point]) -> bool {
    let mut from = a[a.len() - 1];
    for &to in a {
        let len2 = (to[0] - from[0]).powi(2) + (to[1] - from[1]).powi(2);
        if len2 > 1e-14 && b.iter().all(|&v| cross(from, to, v) <= 1e-7) {
            return true;
        }
        from = to;
    }
    false
}

impl Shape {
    pub(super) fn count(&self) -> usize {
        self.parts.len()
    }
    pub(super) fn new(m: &Map) -> Option<Self> {
        let mut parts: Vec<Part> = Vec::new();
        let mut crossings = Vec::new();
        let mut pairs = Vec::new();
        for (j, &[a, b, c]) in m.lines[..m.count].iter().enumerate() {
            for (other, &[x, y, t]) in m.lines[..j].iter().enumerate() {
                let det = a * y - b * x;
                if det.abs() < 1e-10 {
                    continue;
                }
                let p = [(b * t - c * y) / det, (c * x - a * t) / det];
                if p.iter().all(|v| v.abs() < 0.5) {
                    pairs.push((other, j, p));
                    crossings.push(p.map(|v| (v + 0.5) * m.n as f64));
                }
            }
        }
        for bits in 0..1 << m.count {
            let mut poly = vec![[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
            for i in 0..m.count {
                poly = clip(&poly, m.lines[i], bits & (1 << i) != 0);
            }
            if poly.len() < 3 {
                continue;
            }
            let area: f64 = poly[1..]
                .windows(2)
                .map(|w| cross(poly[0], w[0], w[1]))
                .sum();
            if area <= 1e-13 {
                continue;
            }
            let h = m.transform(bits);
            let [a, b, c, d, e, f, g, k, l] = h;
            let det = a * (e * l - f * k) - b * (d * l - f * g) + c * (d * k - e * g);
            if !det.is_finite() || det <= 1e-8 {
                return None;
            }
            let mut pixels = Vec::new();
            for p in poly {
                let (q, _) = m.eval(&m.basis(p))?;
                pixels.push(m.sensor(q));
            }
            for p in &parts {
                if !separated(&p.pixels, &pixels) && !separated(&pixels, &p.pixels) {
                    return None;
                }
            }
            parts.push(Part { bits, pixels, h });
        }
        // This basis has one jump per complete line. A triple-crossing
        // pencil may require independent half-lines, so leave it to the
        // general atlas instead of claiming the arrangement dimension.
        if parts.len() != 1 + m.count + crossings.len() {
            return None;
        }
        let mut edges = Vec::new();
        // Two nonempty sign cells that differ in exactly one bit share
        // a segment of that supporting line, by convexity.
        for (i, a) in parts.iter().enumerate() {
            for (j, b) in parts.iter().enumerate().skip(i + 1) {
                let change = a.bits ^ b.bits;
                if change.is_power_of_two() {
                    edges.push([i, j, change.trailing_zeros() as usize]);
                }
            }
        }
        if edges.len() != m.count + 2 * crossings.len() {
            return None;
        }
        let mut incidence_edges = Vec::new();
        for (a, b, p) in pairs {
            let mask = (1 << a) | (1 << b);
            let mut signs = 0;
            for (i, &[x, y, t]) in m.lines[..m.count].iter().enumerate() {
                if x * p[0] + y * p[1] + t > 0. {
                    signs |= 1 << i;
                }
            }
            let star: Vec<_> = edges
                .iter()
                .enumerate()
                .filter_map(|(i, &[f, _, k])| {
                    (mask & (1 << k) != 0 && (parts[f].bits ^ signs) & !mask == 0).then_some(i)
                })
                .collect();
            if star.len() != 4 {
                return None;
            }
            incidence_edges.push(star);
        }
        Some(Self {
            parts,
            crossings,
            incidence_edges,
            edges,
        })
    }

    pub(super) fn evidence(
        &self,
        m: &Map,
        source: &Branch<'_>,
        steps: usize,
    ) -> Option<ChartEvidence> {
        let n = m.n;
        let mut ids = Vec::with_capacity(n * n);
        for r in 0..n {
            for c in 0..n {
                let p = [c as f64 + 0.5, r as f64 + 0.5];
                let mask = m.face(p);
                let j = self.parts.iter().position(|part| part.bits == mask)?;
                ids.push(j as u8);
            }
        }
        let d = 8 + 3 * m.count;
        let mut design = Vec::with_capacity(2 * d * source.labels.z_int.len());
        let mut initial = 0.;
        let mut end = 0.;
        for (&z, &target) in source.labels.z_int.iter().zip(&source.labels.p_px) {
            let q = z.map(f64::from);
            let p = m.local(q);
            let phi = m.basis(p);
            let (u, w) = m.eval(&phi)?;
            let measure = |x: Point| (target[0] - x[0]).powi(2) + (target[1] - x[1]).powi(2);
            end += measure(m.sensor(u));
            initial += measure(source.initial.point(q)?.0);
            for a in m.derivative(p, &phi, u, w, false) {
                design.extend_from_slice(&a[..d]);
            }
        }
        let rows = design.len() / d;
        let mut norm = vec![0.; d];
        for row in design.chunks_exact(d) {
            for (s, v) in norm.iter_mut().zip(row) {
                *s += v * v;
            }
        }
        for s in &mut norm {
            *s = s.sqrt().max(1.);
        }
        for row in design.chunks_exact_mut(d) {
            for (v, s) in row.iter_mut().zip(&norm) {
                *v /= s;
            }
        }
        let rank = qristal_hal::linalg::matrix_rank_qr_in_place(&mut design, rows, d, 1e-8);
        let rms = |err: f64| (2. * err / rows.max(1) as f64).sqrt() * n as f64 / m.scale;
        Some(ChartEvidence {
            facets: Some(Box::new(FacetEvidence {
                ids,
                seam: vec![0; n * n],
                occluded: vec![0; n * n],
                transforms: self.parts.iter().map(|p| p.h).collect(),
            })),
            surface: Some(SurfaceFitEvidence {
                incidence: self.crossings.clone(),
                incidence_edges: self.incidence_edges.clone(),
                initial_rms: rms(initial),
                fitted_rms: rms(end),
                corner_steps: source.corner_steps,
                phase_steps: steps,
                ..Default::default()
            }),
            cycle_rank: 6 * self.crossings.len(),
            geometry_dof: d,
            observation_rank: rank,
            coupled_fit: true,
            shifts: Vec::new(),
            key_bits: 0,
            retained_joins: 0,
            verified_joins: 0,
        })
    }
}
