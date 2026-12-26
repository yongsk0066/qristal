//! Active observation of a part of the code with no reliable transport.
//! Choose the last hinge by its incidence on the two far sides and the
//! image and homogeneous scale of the opposite corner. Support from the
//! registration mark, quiet zone, and lattice phase only ranks proposals.
use super::{Map, Point, Raster, Tracker};
use alloc::vec::Vec;

type Jump = [f64; 3];

#[derive(Clone, Copy)]
pub(super) struct Trial {
    slopes: Point,
    jump: Jump,
    pub rank: f32,
    pub target: f32,
    samples: [f32; 25],
}

impl Trial {
    pub fn map(&self, seed: &Map) -> Map {
        let [x, y] = self.slopes;
        let norm = x.hypot(y);
        seed.append(
            [x / norm, y / norm, (1. - (x + y) * 0.5) / norm],
            self.jump.map(|v| v * norm),
        )
    }
}

#[derive(Clone, Copy)]
struct Ray {
    base: Point,
    away: Point,
    inv: f64,
}

impl Ray {
    fn new(seed: &Map, p: Point) -> Option<Self> {
        let local = seed.local(p);
        let (base, w) = seed.eval(&seed.basis(local))?;
        Some(Self {
            base: seed.sensor(base),
            away: local.map(|v| 0.5 - v),
            inv: 1. / w,
        })
    }
    #[inline]
    fn weight(&self, slopes: Point) -> f64 {
        (1. - super::fit::dot(self.away, slopes)).max(0.) * self.inv
    }
}

#[derive(Clone, Copy)]
struct Probe {
    base: Point,
    rate: f64,
}
impl Probe {
    fn new(r: &Ray, slopes: Point) -> Self {
        Self {
            base: r.base,
            rate: r.weight(slopes),
        }
    }
    #[inline]
    fn position(self, [x, y, w]: Jump) -> Point {
        let inv = 1. / (1. + self.rate * w);
        [
            (self.base[0] + self.rate * x) * inv,
            (self.base[1] + self.rate * y) * inv,
        ]
    }
    #[inline]
    fn dark(self, img: Raster<'_>, h: Jump) -> Option<f32> {
        let v = img.value(self.position(h));
        (v >= 0.).then_some(255. - v)
    }
}

fn pixels(seed: &Map, j: Jump) -> Jump {
    let [x, y, w] = j;
    [
        x * seed.scale + seed.center[0] * w,
        y * seed.scale + seed.center[1] * w,
        w,
    ]
}

fn targets(seed: &Map) -> Option<Vec<(Point, Jump, Jump)>> {
    let (corner, w) = seed.eval(&seed.basis([0.5; 2]))?;
    let mut choices = Vec::with_capacity(8 * 8 * 3);
    for a in 1..=8 {
        for b in 1..=8 {
            let d = [a as f64 * 0.04, b as f64 * 0.04];
            let p = d.map(|v| 0.5 - v);
            let Some((v, _)) = seed.eval(&seed.basis(p)) else {
                continue;
            };
            for g in [0., 0.25, 0.5] {
                let j = [
                    (w + g) * v[0] - w * corner[0],
                    (w + g) * v[1] - w * corner[1],
                    g,
                ];
                choices.push((d, j, pixels(seed, j)));
            }
        }
    }
    Some(choices)
}

fn pattern(seed: &Map) -> Option<Vec<(Ray, f32)>> {
    let n = seed.n as f64;
    let mut rays = Vec::with_capacity(25);
    for x in -2i32..=2 {
        for y in -2i32..=2 {
            let center = [n - 6.5 + f64::from(x), n - 6.5 + f64::from(y)];
            rays.push((
                Ray::new(seed, center)?,
                if x.abs().max(y.abs()) == 1 { -1. } else { 1. },
            ));
        }
    }
    Some(rays)
}

fn border(seed: &Map) -> Option<Vec<[Ray; 3]>> {
    let n = seed.n as f64;
    let mut rays = Vec::new();
    for a in 0..2 {
        for x in (6..seed.n).step_by(seed.n.div_ceil(60)) {
            let t = x as f64 + 0.5;
            let sample = |v| Ray::new(seed, if a == 0 { [t, n + v] } else { [n + v, t] });
            rays.push([sample(-0.45)?, sample(0.45)?, sample(1.4)?]);
        }
    }
    Some(rays)
}

// All slopes in the search are positive. For rays whose componentwise
// minimum distance from the far corner projects to >= 1, the new hinge
// has exactly zero support. Each such triplet needs one optical read per
// exposure, regardless of how many candidate jumps share its support.
// Keep the raster sum order, including omissions at the image boundary.
struct PhaseTriplet {
    rays: [Ray; 3],
    lower: Point,
    base: Option<f32>,
}

impl PhaseTriplet {
    #[inline]
    fn score(samples: [Option<f32>; 3]) -> Option<f32> {
        let [Some(a), Some(b), Some(d)] = samples else {
            return None;
        };
        Some((d - b).abs() - (b - a).abs())
    }

    fn new(rays: [Ray; 3], img: Raster<'_>) -> Self {
        let lower = [0, 1].map(|i| rays[0].away[i].min(rays[1].away[i]).min(rays[2].away[i]));
        let base = Self::score(rays.map(|r| {
            let v = img.value(r.base);
            (v >= 0.).then_some(255. - v)
        }));
        Self { rays, lower, base }
    }

    #[inline]
    fn evaluate(&self, img: Raster<'_>, slopes: Point, h: Jump) -> Option<f32> {
        debug_assert!(slopes[0] > 0. && slopes[1] > 0.);
        if super::fit::dot(self.lower, slopes) >= 1. {
            self.base
        } else {
            Self::score(self.rays.map(|r| Probe::new(&r, slopes).dark(img, h)))
        }
    }
}

/// Sum of inter-cell variations minus intra-cell variations. A gradient
/// parallel to the readout cancels to first order. Positions are shared by
/// all shortlisted maps through their homogeneous base coordinates.
fn edges(seed: &Map, img: Raster<'_>, budget: &Tracker<'_>) -> Option<Vec<PhaseTriplet>> {
    let mut rays = Vec::new();
    let n = seed.n as f64;
    let stride = (seed.n * seed.n).div_ceil(1350);
    let mut tick = 0;
    rays.reserve((2 * seed.n * seed.n).div_ceil(stride));
    for i in 0..seed.n {
        if i % 8 == 0 && !budget.has_time_budget() {
            return None;
        }
        for j in 0..seed.n {
            let x = i as f64 + 0.5;
            let y = j as f64 + 0.5;
            if x + y <= n * 0.92 || x.min(y) <= n * 0.15 {
                continue;
            }
            for a in 0..2 {
                tick += 1;
                if tick % stride != 0 {
                    continue;
                }
                let sample = |d| Ray::new(seed, if a == 0 { [x + d, y] } else { [x, y + d] });
                rays.push(PhaseTriplet::new(
                    [sample(-0.25)?, sample(0.25)?, sample(0.75)?],
                    img,
                ));
            }
        }
    }
    Some(rays)
}

fn retain(rows: &mut Vec<Trial>, cap: usize) {
    if rows.len() > cap {
        rows.select_nth_unstable_by(cap, |a, b| b.rank.total_cmp(&a.rank));
        rows.truncate(cap);
    }
}

pub(super) struct Beam {
    pub rows: Vec<Trial>,
    pub trials: usize,
    markers: Vec<(Ray, f32)>,
}
impl Beam {
    /// The lumas are the stored first-round samples. Only the sample
    /// addresses are unpacked from their original ray and jump, without
    /// reading the image or evaluating the later refined map again.
    pub fn taps(&self, seed: &Map, winner: &Trial) -> Vec<qristal_trace::CreaseTap> {
        let h = pixels(seed, winner.jump);
        (0..25)
            .map(|i| {
                // The search scans columns, receipts use row-major order.
                let j = i % 5 * 5 + i / 5;
                let sensor = Probe::new(&self.markers[j].0, winner.slopes).position(h);
                qristal_trace::CreaseTap {
                    sensor,
                    luma: winner.samples[j],
                }
            })
            .collect()
    }
}

pub(super) fn propose(seed: &Map, img: Raster<'_>, budget: &Tracker<'_>) -> Option<Beam> {
    if seed.n < 25 || seed.count != 2 {
        return None;
    }
    let markers = pattern(seed)?;
    let border = border(seed)?;
    let targets = targets(seed)?;
    let mut rows = Vec::with_capacity(704);
    let mut trials = 0;
    let mut taps = Vec::with_capacity(25);
    const INTERCEPT: [f64; 6] = [0.38, 0.50, 0.65, 0.82, 1.04, 1.34];
    for u in INTERCEPT {
        for v in INTERCEPT {
            if !budget.can_afford_us(400) {
                return None;
            }
            let slopes = [1. / u, 1. / v];
            taps.clear();
            taps.extend(
                markers
                    .iter()
                    .map(|(r, sign)| (Probe::new(r, slopes), *sign)),
            );
            'candidate: for &(pos, jump, h) in &targets {
                let distance = super::fit::dot(pos, slopes);
                if distance <= 0.15 || distance > 0.955 {
                    continue;
                }
                let mut target = 0.;
                let mut samples = [0.; 25];
                trials += 1;
                for (t, &(r, sign)) in samples.iter_mut().zip(&taps) {
                    let value = img.value(r.position(h));
                    // Missing data cannot masquerade as white modules.
                    if value < 0. {
                        continue 'candidate;
                    }
                    *t = value;
                    target += sign * (255. - value);
                }
                rows.push(Trial {
                    jump,
                    slopes,
                    rank: target,
                    target,
                    samples,
                });
            }
            if rows.len() > 500 {
                retain(&mut rows, 160);
            }
        }
    }
    retain(&mut rows, 160);
    let bw = 2. * (seed.n as f32 - 6.) / (border.len() as f32);
    for (i, c) in rows.iter_mut().enumerate() {
        if i % 32 == 0 && !budget.can_afford_us(400) {
            return None;
        }
        let h = pixels(seed, c.jump);
        let mut bc = 0.;
        for group in &border {
            let [Some(a), Some(b), Some(d)] = group.map(|r| Probe::new(&r, c.slopes).dark(img, h))
            else {
                continue;
            };
            bc += a - 1.4 * b - 0.55 * d;
        }
        c.rank = c.target + 0.35 * bw * bc;
    }
    retain(&mut rows, 32);
    let field = edges(seed, img, budget)?;
    let stride = (seed.n * seed.n).div_ceil(1350) as f32;
    for c in &mut rows {
        let h = pixels(seed, c.jump);
        let mut sc = 0.;
        for chunk in field.chunks(512) {
            if !budget.can_afford_us(400) {
                return None;
            }
            for group in chunk {
                if let Some(delta) = group.evaluate(img, c.slopes, h) {
                    sc += delta;
                }
            }
        }
        let bc = (c.rank - c.target) / 0.35;
        c.rank = 2.5 * c.target + 1.3 * bc + sc * stride;
    }
    rows.sort_unstable_by(|a, b| b.rank.total_cmp(&a.rank));
    Some(Beam {
        rows,
        markers,
        trials,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn support_cache_preserves_every_score_including_mixed_and_missing_rays() {
        let pixels: Vec<_> = (0..37 * 43).map(|i| (i * 37 + i / 27) as u8).collect();
        let img = Raster {
            gray: &pixels,
            w: 37,
            h: 43,
        };
        let mut counts = [0; 3];
        for i in 0..37 {
            for j in 0..43 {
                let rays = [-0.25, 0.25, 0.75].map(|t| {
                    let x = i as f64 + t;
                    let y = j as f64;
                    Ray {
                        base: [x, y],
                        away: [1. - x / 37., 1. - y / 43.],
                        inv: 0.9,
                    }
                });
                let group = PhaseTriplet::new(rays, img);
                for slopes in [[1., 1.], [0.75, 2.5], [2.25, 0.83]] {
                    let h = [-4., 3., 0.14];
                    let expected =
                        PhaseTriplet::score(rays.map(|r| Probe::new(&r, slopes).dark(img, h)));
                    assert_eq!(
                        group.evaluate(img, slopes, h).map(f32::to_bits),
                        expected.map(f32::to_bits)
                    );
                    let active = rays.iter().filter(|r| r.weight(slopes) > 0.).count();
                    counts[if active == 3 { 2 } else { active.min(1) }] += 1;
                }
            }
        }
        assert!(counts.iter().all(|&x| x > 0));
    }
}
