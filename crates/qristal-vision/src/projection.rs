use std::cell::RefCell;

#[derive(Default)]
struct Projection {
    mip1_width: usize,
    mip1_height: usize,
    mip1: Vec<u8>,
    mip2_width: usize,
    mip2_height: usize,
    mip2: Vec<u8>,
    pyramid_ready: bool,
    frame_generation: u64,
    transform: [f64; 9],
    scores: [f64; 2],
    prev_row: Vec<f64>,
    rows: Vec<f64>,
    columns: Vec<f64>,
    // Values that depend only on the horizontal grid coordinate and transform.
    horizontal: Vec<[f64; 3]>,
}

fn build_half(src: &[u8], width: usize, height: usize, dst: &mut Vec<u8>) -> (usize, usize) {
    let mw = width.div_ceil(2);
    let mh = height.div_ceil(2);
    dst.resize(mw * mh, 0);
    for y in 0..mh {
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
    (mw, mh)
}

#[inline]
fn bilinear(gray: &[u8], width: usize, height: usize, x: f64, y: f64) -> f64 {
    let x = x.clamp(0.0, (width - 1) as f64);
    let y = y.clamp(0.0, (height - 1) as f64);
    let (x0, y0) = (x as usize, y as usize);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let (dx, dy) = (x - x0 as f64, y - y0 as f64);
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
    fn ensure_pyramid_for(&mut self, gray: &[u8], width: usize, height: usize) {
        if self.pyramid_ready {
            return;
        }
        let (w1, h1) = build_half(gray, width, height, &mut self.mip1);
        self.mip1_width = w1;
        self.mip1_height = h1;
        let (w2, h2) = build_half(&self.mip1, w1, h1, &mut self.mip2);
        self.mip2_width = w2;
        self.mip2_height = h2;
        self.pyramid_ready = true;
    }

    fn evaluate_on(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        size: usize,
        samples: usize,
    ) {
        if samples > 1 {
            self.ensure_pyramid_for(gray, width, height);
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

        for y in 0..size {
            let v = y as f64 * step;
            let ry0 = t[1] * v + t[2];
            let ry1 = t[4] * v + t[5];
            let ry2 = t[7] * v + t[8];
            let mut prev_x = 0.0;
            for (x, col) in self.horizontal.iter().enumerate() {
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
                    self.columns[x] += (value - prev_x).abs();
                }
                if y > 0 {
                    self.rows[y] += (value - self.prev_row[x]).abs();
                }
                prev_x = value;
                self.prev_row[x] = value;
            }
        }
        self.scores = [deviation(&self.rows[1..]), deviation(&self.columns[1..])];
    }
}

pub(crate) fn score_projection_on_slice(
    gray: &[u8],
    width: usize,
    height: usize,
    generation: u64,
    transform: &[f64; 9],
    size: usize,
    samples: usize,
) -> [f64; 2] {
    if !(2..=256).contains(&size) || !(1..=3).contains(&samples) || gray.len() != width * height {
        return [0.0, 0.0];
    }
    PROJECTOR.with_borrow_mut(|p| {
        if p.frame_generation != generation
            || p.mip1_width != (width >> 1)
            || p.mip1_height != (height >> 1)
        {
            p.pyramid_ready = false;
            p.frame_generation = generation;
        }
        p.transform = *transform;
        p.evaluate_on(gray, width, height, size, samples);
        p.scores
    })
}

thread_local! { static PROJECTOR: RefCell<Projection> = RefCell::new(Projection::default()); }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uniform_field_and_borders() {
        let gray = vec![90u8; 35];
        let mut p = Projection {
            transform: [9.0, 0.0, -1.0, 0.0, 8.0, -2.0, 0.0, 0.0, 1.0],
            ..Projection::default()
        };
        for factor in 1..=3 {
            p.evaluate_on(&gray, 7, 5, 13, factor);
            assert_eq!(p.scores, [0.0; 2]);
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
        p.evaluate_on(&gray, 8, 8, 8, 1);
        assert!(p.scores[0].is_finite() && p.scores[1].is_finite());
    }
}
