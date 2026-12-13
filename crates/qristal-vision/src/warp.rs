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
        for (y, row) in self.output.chunks_exact_mut(side).enumerate() {
            if y % 16 == 0 && budget.is_some_and(|b| !b.can_afford_us(200)) {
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
            out.resize(side * side, 255);
            out.copy_from_slice(&w.output[..side * side]);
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
