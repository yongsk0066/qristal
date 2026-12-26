//! Poll for cancellation by work actually visited. Source coordinates
//! may jump at a non-unit stride. Keep the old line cap on small frames
//! and bound the amount of work between polls on wide ones.

pub(crate) struct ScanBatch {
    lines: usize,
    left: usize,
}

impl ScanBatch {
    /// One stripe of cheap samples. Even a wider line remains atomic.
    pub(crate) fn linear(width: usize) -> Self {
        Self::new(width, 8192, 16)
    }

    /// Diagonal cross checks and high-order interpolation touch several
    /// source pixels per output. Keep their stripes shorter.
    pub(crate) fn filtered(width: usize) -> Self {
        Self::new(width, 2048, 8)
    }

    fn new(width: usize, samples: usize, rows: usize) -> Self {
        Self {
            lines: (samples / width.max(1)).clamp(1, rows),
            left: 0,
        }
    }

    #[inline]
    pub(crate) fn starts_stripe(&mut self) -> bool {
        if self.left == 0 {
            self.left = self.lines - 1;
            true
        } else {
            self.left -= 1;
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_poll_gap_counts_work_even_when_the_image_stride_changes() {
        for width in [7, 128, 512, 777, 1024, 1810, 2048, 4096] {
            for (mut scan, samples, cap) in [
                (ScanBatch::linear(width), 8192, 16),
                (ScanBatch::filtered(width), 2048, 8),
            ] {
                let mut visited = 0;
                for index in (0..1200).step_by(5) {
                    let starts = scan.starts_stripe();
                    assert_eq!(starts, (index / 5) % (samples / width).clamp(1, cap) == 0);
                    if starts {
                        visited = 0;
                    }
                    visited += 1;
                    assert!(visited <= cap && visited * width <= samples.max(width));
                }
            }
        }
    }
}
