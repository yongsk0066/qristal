use qristal_hal::BudgetTracker;
use std::cell::RefCell;

#[derive(Default)]
struct Projection {
    mip1_width: usize,
    mip1_height: usize,
    mip1: Vec<u8>,
    mip2_width: usize,
    mip2_height: usize,
    mip2: Vec<u8>,
    levels: usize,
    source: (u64, usize, usize, usize),
    transform: [f64; 9],
    prev_row: Vec<f64>,
    rows: Vec<f64>,
    columns: Vec<f64>,
    // Values that depend only on the horizontal grid coordinate and transform.
    horizontal: Vec<[f64; 3]>,
}

fn build_half(
    src: &[u8],
    width: usize,
    height: usize,
    dst: &mut Vec<u8>,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<(usize, usize)> {
    // Match the projection sampler exactly even on ragged borders.
    // Bound each step by the number of input pixels, not the row count.
    let rows = (65536 / (width * 2)).max(1);
    let proceed = || budget.is_none_or(|b| b.has_time_budget());
    let mw = width.div_ceil(2);
    let mh = height.div_ceil(2);
    dst.resize(mw * mh, 0);
    // Here (unlike the optical octaves) an odd edge is replicated.
    // In the even case the two definitions coincide exactly.
    if (width | height) & 1 == 0 {
        for y in (0..mh).step_by(rows) {
            if !proceed() {
                return None;
            }
            let end = (y + rows).min(mh);
            qristal_hal::downsample_2x2_box(
                &src[y * 2 * width..end * 2 * width],
                &mut dst[y * mw..end * mw],
                width,
                (end - y) * 2,
            );
        }
        return Some((mw, mh));
    }
    for y in 0..mh {
        if y % rows == 0 && !proceed() {
            return None;
        }
        let y0 = y * 2;
        let y1 = (y0 + 1).min(height - 1);
        let r0 = y0 * width;
        let r1 = y1 * width;
        let out_row = y * mw;
        for x in 0..mw {
            let x0 = x * 2;
            let x1 = (x0 + 1).min(width - 1);
            let sum = u32::from(src[r0 + x0])
                + u32::from(src[r0 + x1])
                + u32::from(src[r1 + x0])
                + u32::from(src[r1 + x1]);
            dst[out_row + x] = ((sum + 2) >> 2) as u8;
        }
    }
    Some((mw, mh))
}

#[inline]
fn bilinear(gray: &[u8], width: usize, height: usize, x: f64, y: f64) -> f64 {
    // Select one complete interpolation footprint per axis. Exterior
    // samples collapse to the border, including one-pixel planes.
    #[inline]
    fn axis(t: f64, n: usize) -> (usize, usize, f64) {
        if t < 0.0 {
            (0, 0, 0.)
        } else if t >= (n - 1) as f64 {
            (n - 1, n - 1, 0.)
        } else if t.is_nan() {
            (0, 0, t)
        } else {
            let i = t as usize;
            (i, i + 1, t - i as f64)
        }
    }
    let (x0, x1, dx) = axis(x, width);
    let (y0, y1, dy) = axis(y, height);
    let top = f64::from(gray[y0 * width + x0]) * (1.0 - dx) + f64::from(gray[y0 * width + x1]) * dx;
    let bottom =
        f64::from(gray[y1 * width + x0]) * (1.0 - dx) + f64::from(gray[y1 * width + x1]) * dx;
    top * (1.0 - dy) + bottom * dy
}

fn deviation(values: &[f64]) -> f64 {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    (values.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / count).sqrt()
}

impl Projection {
    fn ensure_pyramid_for(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        samples: usize,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<()> {
        if self.levels == 0 {
            (self.mip1_width, self.mip1_height) =
                build_half(gray, width, height, &mut self.mip1, budget)?;
            self.levels = 1;
        }
        if samples == 3 && self.levels == 1 {
            (self.mip2_width, self.mip2_height) = build_half(
                &self.mip1,
                self.mip1_width,
                self.mip1_height,
                &mut self.mip2,
                budget,
            )?;
            self.levels = 2;
        }
        Some(())
    }

    fn evaluate_on(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        size: usize,
        samples: usize,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<[f64; 2]> {
        if samples > 1 {
            self.ensure_pyramid_for(gray, width, height, samples, budget)?;
        }
        let (src, sw, sh, inv_scale): (&[u8], usize, usize, f64) = match samples {
            3 if self.mip2_width >= 2 && self.mip2_height >= 2 => {
                (&self.mip2, self.mip2_width, self.mip2_height, 0.25)
            }
            2 | 3 if self.mip1_width >= 2 && self.mip1_height >= 2 => {
                (&self.mip1, self.mip1_width, self.mip1_height, 0.5)
            }
            _ => (gray, width, height, 1.0),
        };

        let step = 1.0 / (size - 1) as f64;
        let t = self.transform;
        self.horizontal.clear();
        for x in 0..size {
            let u = x as f64 * step;
            self.horizontal.push([t[0] * u, t[3] * u, t[6] * u]);
        }
        self.prev_row.resize(size, 0.0);
        self.rows.resize(size, 0.0);
        self.columns.resize(size, 0.0);
        self.rows.fill(0.0);
        self.columns.fill(0.0);

        for (y, row) in self.rows.iter_mut().enumerate() {
            if y % 32 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
                return None;
            }
            let v = y as f64 * step;
            let ry0 = t[1] * v + t[2];
            let ry1 = t[4] * v + t[5];
            let ry2 = t[7] * v + t[8];
            let mut prev_x = 0.0;
            for (x, ((col, prev_y), column)) in self
                .horizontal
                .iter()
                .zip(&mut self.prev_row)
                .zip(&mut self.columns)
                .enumerate()
            {
                let d = col[2] + ry2;
                let value = if d.abs() < 1e-9 {
                    0.0
                } else {
                    let sx = (col[0] + ry0) / d;
                    let sy = (col[1] + ry1) / d;
                    let (mx, my) = if inv_scale < 1.0 {
                        ((sx + 0.5) * inv_scale - 0.5, (sy + 0.5) * inv_scale - 0.5)
                    } else {
                        (sx, sy)
                    };
                    bilinear(src, sw, sh, mx, my)
                };
                if x > 0 {
                    *column += (value - prev_x).abs();
                }
                if y > 0 {
                    *row += (value - *prev_y).abs();
                }
                prev_x = value;
                *prev_y = value;
            }
        }
        Some([deviation(&self.rows[1..]), deviation(&self.columns[1..])])
    }
}

pub(crate) fn score_projection_on_slice(
    gray: &[u8],
    (width, height): (usize, usize),
    generation: u64,
    transform: &[f64; 9],
    size: usize,
    samples: usize,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<[f64; 2]> {
    if width == 0
        || height == 0
        || !(2..=256).contains(&size)
        || !(1..=3).contains(&samples)
        || width.checked_mul(height) != Some(gray.len())
    {
        return None;
    }
    PROJECTOR.with_borrow_mut(|p| {
        // Key on the source dimensions. The mip uses ceil(n/2), while
        // raw detector octaves use floor(n/2). Neither identifies the source.
        // A plane address distinguishes resident planes within one frame.
        // Never dereference it. A base-level probe cannot evict a mip.
        let key = (generation, gray.as_ptr() as usize, width, height);
        if samples > 1 && (generation == 0 || p.source != key) {
            p.levels = 0;
            p.source = key;
        }
        p.transform = *transform;
        p.evaluate_on(gray, width, height, size, samples, budget)
    })
}

thread_local! { static PROJECTOR: RefCell<Projection> = RefCell::new(Projection::default()); }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lazy_mips_preserve_border_rounding_and_source_identity() {
        let matrix = [22., 0., 0., 0., 18., 0., 0., 0., 1.];
        for (gen, w, h) in [(5, 48, 39), (5, 49, 39), (5, 49, 40), (6, 48, 40)] {
            let gray: Vec<_> = (0..w * h).map(|x| ((x * 71 + gen) % 256) as u8).collect();
            let half = |image: &[u8], w: usize, h: usize| -> Vec<u8> {
                let mut out = Vec::new();
                for y in (0..h).step_by(2) {
                    for x in (0..w).step_by(2) {
                        let get =
                            |x: usize, y: usize| u32::from(image[y.min(h - 1) * w + x.min(w - 1)]);
                        out.push(
                            ((get(x, y) + get(x + 1, y) + get(x, y + 1) + get(x + 1, y + 1) + 2)
                                / 4) as u8,
                        );
                    }
                }
                out
            };
            let a = half(&gray, w, h);
            let b = half(&a, w.div_ceil(2), h.div_ceil(2));
            let prior_levels = PROJECTOR.with_borrow(|p| p.levels);
            for (samples, levels) in [(1, prior_levels), (2, 1), (2, 1), (3, 2), (2, 2)] {
                score_projection_on_slice(&gray, (w, h), gen as u64, &matrix, 24, samples, None)
                    .unwrap();
                PROJECTOR.with_borrow(|p| {
                    assert_eq!(p.levels, levels);
                    if samples == 1 {
                        return;
                    }
                    if levels >= 1 {
                        assert_eq!(p.mip1, a);
                    }
                    if levels == 2 {
                        assert_eq!(p.mip2, b);
                    }
                });
            }
        }
    }

    #[test]
    fn partial_planes_never_become_readable() {
        use core::sync::atomic::{AtomicU64, Ordering};
        struct Stop(AtomicU64);
        impl qristal_hal::MonotonicClock for Stop {
            fn now_us(&self) -> u64 {
                self.0.fetch_add(18000, Ordering::Relaxed)
            }
        }
        let matrix = [280., 1., 20., 2., 300., 10., -0.1, 0., 1.];
        for side in [512usize, 513] {
            let mut raw = vec![19; side * side];
            let alt = vec![41; side * side];
            let run = |src: &[u8], id, m, budget| {
                score_projection_on_slice(src, (side, side), id, &matrix, 32, m, budget)
            };
            let stop = Stop(AtomicU64::new(0));
            let budget = BudgetTracker::new(&stop, qristal_hal::BudgetPolicy::realtime_42ms());
            assert!(run(&raw, 912, 3, Some(&budget)).is_none());
            PROJECTOR.with_borrow(|p| assert_eq!(p.levels, 0));
            assert_eq!(run(&raw, 912, 3, None), Some([0.; 2]));
            run(&alt, 9, 1, None).unwrap();
            PROJECTOR.with_borrow(|p| {
                assert_eq!(p.levels, 2);
                assert!(p.mip1.iter().all(|&v| v == 19));
            });
            run(&alt, 912, 2, None).unwrap();
            PROJECTOR.with_borrow(|p| assert!(p.mip1.iter().all(|&v| v == 41)));
            run(&raw, 912, 3, None).unwrap();
            raw.fill(77);
            run(&raw, 913, 2, None).unwrap();
            PROJECTOR.with_borrow(|p| assert!(p.mip1.iter().all(|&v| v == 77)));
            raw.fill(55);
            run(&raw, 0, 2, None).unwrap();
            raw.fill(31);
            run(&raw, 0, 2, None).unwrap();
            PROJECTOR.with_borrow(|p| assert!(p.mip1.iter().all(|&v| v == 31)));
        }
    }
    #[test]
    fn interpolation_agrees_with_clamped_scalar_definition() {
        for (w, h) in [(1, 1), (1, 7), (8, 1), (11, 10), (7, 17)] {
            let values: Vec<u8> = (0..w * h).map(|i| ((i * 3371 + 137) % 256) as u8).collect();
            let points = |n: usize| {
                [
                    -1e20,
                    -0.1,
                    -0.,
                    0.,
                    1e-20,
                    0.07,
                    1.23,
                    n as f64 - 1.2,
                    n as f64 - 1.,
                    n as f64 - 0.1,
                    1e19,
                ]
            };
            for x in points(w) {
                for y in points(h) {
                    let score = bilinear(&values, w, h, x, y);
                    let x = x.clamp(0., (w - 1) as f64);
                    let y = y.clamp(0., (h - 1) as f64);
                    let (i, j) = (x as usize, y as usize);
                    let (u, v) = (x - i as f64, y - j as f64);
                    let tap =
                        |a: usize, b: usize| f64::from(values[b.min(h - 1) * w + a.min(w - 1)]);
                    let horizontal = |z| tap(i, z) * (1. - u) + tap(i + 1, z) * u;
                    let exact = horizontal(j) * (1. - v) + horizontal(j + 1) * v;
                    assert_eq!(score.to_bits(), exact.to_bits());
                }
            }
            assert!(bilinear(&values, w, h, f64::NAN, 0.).is_nan());
        }
    }
    #[test]
    fn uniform_field_and_borders() {
        let gray = vec![90u8; 35];
        let mut p = Projection {
            transform: [9.0, 0.0, -1.0, 0.0, 8.0, -2.0, 0.0, 0.0, 1.0],
            ..Projection::default()
        };
        for factor in 1..=3 {
            assert_eq!(p.evaluate_on(&gray, 7, 5, 13, factor, None), Some([0.; 2]));
            assert!(p.prev_row.iter().all(|&x| x == 90.0));
        }
    }

    #[test]
    fn horizon_singularity_does_not_poison_with_nan() {
        let gray = vec![120u8; 64];
        let mut p = Projection {
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ..Projection::default()
        };
        let scores = p.evaluate_on(&gray, 8, 8, 8, 1, None).unwrap();
        assert!(scores[0].is_finite() && scores[1].is_finite());
    }
}
