use std::cell::RefCell;

const MAX_FRAME_DIM: usize = 4096;
const MAX_SIDE: usize = (177 + 4) * 10;

#[cfg(test)]
impl Warp {
    fn prepare(&mut self, width: usize, height: usize, side: usize) -> bool {
        if !(1..=MAX_FRAME_DIM).contains(&width)
            || !(1..=MAX_FRAME_DIM).contains(&height)
            || !(1..=MAX_SIDE).contains(&side)
        {
            return false;
        }
        self.width = width;
        self.height = height;
        self.side = side;
        self.gray.resize(width * height, 0);
        self.output.resize(side * side, 255);
        true
    }
    fn render(&mut self) {
        let gray = std::mem::take(&mut self.gray);
        let _ = self.render_slice(&gray, self.width, self.height, self.side, None);
        self.gray = gray;
    }
}

#[allow(dead_code)]
#[derive(Default)]
struct Warp {
    width: usize,
    height: usize,
    side: usize,
    gray: Vec<u8>,
    output: Vec<u8>,
    inverse: [f64; 9],
}

impl Warp {
    fn render_slice(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        side: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> bool {
        if !(1..=MAX_FRAME_DIM).contains(&width)
            || !(1..=MAX_FRAME_DIM).contains(&height)
            || !(1..=MAX_SIDE).contains(&side)
            || gray.len() != width * height
        {
            return false;
        }
        self.side = side;
        self.output.resize(side * side, 255);
        let m = self.inverse;
        let (w, h) = (width as isize, height as isize);
        let pixel = |x: isize, y: isize| {
            if x >= 0 && x < w && y >= 0 && y < h {
                f64::from(gray[y as usize * width + x as usize])
            } else {
                255.0
            }
        };
        let mut batch = crate::scan::ScanBatch::linear(side);
        for (y, row) in self.output.chunks_exact_mut(side).enumerate() {
            if batch.starts_stripe() && budget.is_some_and(|b| !b.can_afford_us(200)) {
                return false;
            }
            let y = y as f64;
            let (ax, ay, aw) = (m[1] * y + m[2], m[4] * y + m[5], m[7] * y + m[8]);
            for (x, out) in row.iter_mut().enumerate() {
                let x = x as f64;
                let den = m[6] * x + aw;
                let (u, v) = ((m[0] * x + ax) / den, (m[3] * x + ay) / den);
                if !(u > -1.0 && u < w as f64 && v > -1.0 && v < h as f64) {
                    *out = 255;
                    continue;
                }
                if u >= 0. && v >= 0. && u < (w - 1) as f64 && v < (h - 1) as f64 {
                    let (ix, iy) = (u as usize, v as usize);
                    let (dx, dy) = (u - ix as f64, v - iy as f64);
                    let xy = iy * width + ix;
                    let top = &gray[xy..xy + 2];
                    let bottom = &gray[xy + width..xy + width + 2];
                    let a = f64::from(top[0]) * (1. - dx) + f64::from(top[1]) * dx;
                    let b = f64::from(bottom[0]) * (1. - dx) + f64::from(bottom[1]) * dx;
                    *out = (a * (1. - dy) + b * dy).round() as u8;
                    continue;
                }
                let (ix, iy) = (u.floor() as isize, v.floor() as isize);
                let (dx, dy) = (u - ix as f64, v - iy as f64);
                let a = pixel(ix, iy) * (1.0 - dx) + pixel(ix + 1, iy) * dx;
                let b = pixel(ix, iy + 1) * (1.0 - dx) + pixel(ix + 1, iy + 1) * dx;
                *out = (a * (1.0 - dy) + b * dy).round() as u8;
            }
        }
        true
    }
}

pub(crate) fn warp_perspective_into(
    gray: &[u8],
    width: usize,
    height: usize,
    inv: &[f64; 9],
    side: usize,
    out: &mut Vec<u8>,
    budget: &qristal_hal::BudgetTracker<'_>,
) -> bool {
    WARP.with_borrow_mut(|w| {
        w.inverse = *inv;
        if w.render_slice(gray, width, height, side, Some(budget)) {
            // Publish only complete rasters. Reuse the old allocation as the next scratch.
            std::mem::swap(out, &mut w.output);
            true
        } else {
            false
        }
    })
}

thread_local! { static WARP: RefCell<Warp> = RefCell::new(Warp::default()); }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interior_and_border_match_one_scalar_sampling_rule() {
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let mut out = vec![];
        for (w, h, side) in [(1, 1, 3), (2, 7, 9), (83, 54, 92), (97, 108, 127)] {
            let g: Vec<u8> = (0..w * h).map(|i| (i * 31 + i / 29) as u8).collect();
            for m in [
                [1., 0., -0.5, 0., 1., 0.25, 0., 0., 1.],
                [0.89, 0.05, -0.1, -0.31, 1.2, 1., 0.001, -0.003, 1.],
                [0.7, -0.04, 1.3, 0.2, 0.92, 0., 0.001, 0., 0.],
            ] {
                assert!(warp_perspective_into(&g, w, h, &m, side, &mut out, &budget));
                assert_eq!(out.len(), side * side);
                let at = |i: isize, j: isize| {
                    if (i as usize) < w && (j as usize) < h {
                        f64::from(g[j as usize * w + i as usize])
                    } else {
                        255.
                    }
                };
                for (i, &v) in out.iter().enumerate() {
                    let x = (i % side) as f64;
                    let y = (i / side) as f64;
                    let den = m[6] * x + (m[7] * y + m[8]);
                    let u = (m[0] * x + (m[1] * y + m[2])) / den;
                    let t = (m[3] * x + (m[4] * y + m[5])) / den;
                    if !(u > -1. && t > -1. && u < w as f64 && t < h as f64) {
                        assert_eq!(v, 255);
                        continue;
                    }
                    let (a, b) = (u.floor() as isize, t.floor() as isize);
                    let (dx, dy) = (u - a as f64, t - b as f64);
                    let row = |j| at(a, j) * (1. - dx) + at(a + 1, j) * dx;
                    assert_eq!(v, (row(b) * (1. - dy) + row(b + 1) * dy).round() as u8);
                }
            }
        }
    }

    #[test]
    fn out_of_frame_weights_are_white() {
        let mut warp = Warp::default();
        assert!(warp.prepare(2, 2, 2));
        warp.gray.copy_from_slice(&[0, 100, 150, 200]);
        warp.inverse = [1., 0., -0.5, 0., 1., 0., 0., 0., 1.];
        warp.render();
        assert_eq!(warp.output, [128, 50, 203, 175]);
        assert!(!warp.prepare(1, 1, MAX_SIDE + 1));
        assert!(warp.prepare(4032, 3024, 320));
    }

    #[test]
    fn cancelled_render_does_not_publish_partial_raster() {
        use core::sync::atomic::AtomicBool;
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};
        let matrix = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        let stop = AtomicBool::new(true);
        let budget =
            BudgetTracker::with_abort(&FixedClock(0), BudgetPolicy::realtime_42ms(), Some(&stop));
        let mut out = vec![9; 3];
        let image = vec![71; 48 * 48];
        assert!(!warp_perspective_into(
            &image, 48, 48, &matrix, 48, &mut out, &budget
        ));
        assert_eq!(&out, &[9; 3]);
        stop.store(false, core::sync::atomic::Ordering::Relaxed);
        assert!(warp_perspective_into(
            &image, 48, 48, &matrix, 48, &mut out, &budget
        ));
        assert_eq!(out, image);
    }
}
