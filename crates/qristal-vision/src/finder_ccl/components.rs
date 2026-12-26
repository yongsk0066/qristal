//! One raster-order partition for both the concentric dark finder and the
//! digital Jordan tree. Contract each horizontal run into one vertex. Dark
//! intervals may touch diagonally. Light intervals must overlap vertically.
use super::{find_root, union_roots};
use qristal_hal::BudgetTracker;

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Component {
    pub area: u32,
    pub first_pixel: usize,
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
    pub sum_x: f64,
    pub sum_y: f64,
    pub sum_xx: f64,
    pub sum_yy: f64,
    pub sum_xy: f64,
    pub dark: bool,
    pub border: bool,
}

impl Component {
    /// Accumulate the exact integer moments of the half-open run [x, end).
    /// For supported image sizes the sums fit in the mantissa of f64.
    fn add(&mut self, x: usize, end: usize, row: usize, width: usize, height: usize, dark: bool) {
        let y = row as f64;
        if self.area == 0 {
            self.dark = dark;
            self.first_pixel = row * width + x;
            self.min_x = x as u32;
            self.min_y = row as u32;
        }
        self.min_x = self.min_x.min(x as u32);
        self.max_x = self.max_x.max((end - 1) as u32);
        self.max_y = row as u32;
        self.border |= row == 0 || row + 1 == height || x == 0 || end == width;
        let len = (end - x) as f64;
        let lo = x as f64;
        let dx = (len - 1.) * len;
        let sum = len * lo + dx * 0.5;
        self.area += (end - x) as u32;
        self.sum_x += sum;
        self.sum_y += len * y;
        self.sum_xy += sum * y;
        self.sum_xx += lo * (len * lo + dx) + dx * (2. * len - 1.) / 6.;
        self.sum_yy += len * y * y;
    }
}

#[derive(Clone, Copy)]
struct Run {
    lo: usize,
    end: usize,
    id: u32,
    dark: bool,
}

#[derive(Default)]
pub(crate) struct Partition {
    pub labels: Vec<u32>,
    pub regions: Vec<Component>,
    parent: Vec<u32>,
    prev: Vec<Run>,
    row: Vec<Run>,
}

impl Partition {
    pub(crate) fn build(
        &mut self,
        binary: &[u8],
        width: usize,
        height: usize,
        dual: bool,
        budget: Option<&BudgetTracker<'_>>,
    ) -> bool {
        self.regions.clear();
        let pixels = width.saturating_mul(height);
        if width < 7 || height < 7 || binary.len() < pixels || pixels >= u32::MAX as usize {
            return false;
        }
        self.labels.resize(pixels, 0);
        self.parent.clear();
        self.parent.push(0);
        self.prev.clear();
        let mut rows = crate::scan::ScanBatch::linear(width);
        for y in 0..height {
            if rows.starts_stripe() && budget.is_some_and(|b| !b.can_afford_us(200)) {
                return false;
            }
            self.row.clear();
            let mut left = 0;
            let row = &binary[y * width..(y + 1) * width];
            let dst = &mut self.labels[y * width..(y + 1) * width];
            let mut lo = 0;
            while lo < width {
                let dark = row[lo] == 0;
                // Compare eight samples at once. All bits of a matching
                // lane vanish. Little-endian order makes the first differing
                // byte the least significant one, even on a big-endian CPU.
                let target = if dark { 0 } else { u64::MAX };
                let mut end = lo + 1;
                while width - end >= 8 {
                    let bits = u64::from_le_bytes(row[end..end + 8].try_into().unwrap()) ^ target;
                    if bits != 0 {
                        end += (bits.trailing_zeros() / 8) as usize;
                        break;
                    }
                    end += 8;
                }
                // Tails, and the public binary API where any nonzero means light.
                while end < width && (row[end] == 0) == dark {
                    end += 1;
                }
                let mut id = 0;
                if dark || dual {
                    // The left cursor advances monotonically. At most one
                    // diagonal neighbor on either side of any intersection.
                    while left < self.prev.len() && self.prev[left].end < lo {
                        left += 1;
                    }
                    for upper in &self.prev[left..] {
                        if upper.lo > end {
                            break;
                        }
                        if upper.dark != dark || (!dark && (upper.end == lo || upper.lo == end)) {
                            continue;
                        }
                        if id == 0 {
                            id = upper.id;
                        } else if id != upper.id {
                            id = union_roots(&mut self.parent, id, upper.id);
                        }
                    }
                    if id == 0 {
                        id = self.parent.len() as u32;
                        self.parent.push(id);
                    }
                    self.row.push(Run { lo, end, id, dark });
                }
                // Use the destination itself as a run directory. For runs of
                // length >= 2 the second slot is free until label expansion.
                // A singleton needs only its provisional ID (zero if ignored).
                dst[lo] = id;
                if end > lo + 1 {
                    dst[lo + 1] = end as u32;
                }
                lo = end;
            }
            core::mem::swap(&mut self.prev, &mut self.row);
        }
        // Union always attaches the greater root to the smaller. Resolve
        // all provisional IDs first, then reuse parent as a compact remap.
        for i in 1..self.parent.len() {
            if i % 8192 == 0 && budget.is_some_and(|b| !b.can_afford_us(200)) {
                return false;
            }
            self.parent[i] = find_root(&mut self.parent, i as u32);
        }
        let mut count = 0usize;
        for i in 1..self.parent.len() {
            if i % 8192 == 0 && budget.is_some_and(|b| !b.can_afford_us(200)) {
                return false;
            }
            let root = self.parent[i] as usize;
            self.parent[i] = if root == i {
                count += 1;
                count as u32
            } else {
                self.parent[root]
            };
        }
        self.regions.resize(count + 1, Component::default());
        let mut rows = crate::scan::ScanBatch::linear(width);
        for (y, row) in self.labels.chunks_exact_mut(width).enumerate() {
            if rows.starts_stripe() && budget.is_some_and(|b| !b.can_afford_us(200)) {
                self.regions.clear();
                return false;
            }
            let mut x = 0;
            while x < width {
                let start = y * width + x;
                let dark = binary[start] == 0;
                let end = if x + 1 < width && (binary[start + 1] == 0) == dark {
                    row[x + 1] as usize
                } else {
                    x + 1
                };
                let label = self.parent[row[x] as usize];
                // Expand zero too, overwriting every slot even after reuse.
                row[x..end].fill(label);
                if label != 0 {
                    self.regions[label as usize].add(x, end, y, width, height, dark);
                }
                x = end;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;
    use qristal_hal::{BudgetPolicy, FixedClock};

    // Independent pixel flood fill. Compare every compact label and moment,
    // including the first pixel used to orient the Jordan inclusion tree.
    fn flood_fill(image: &[u8], w: usize, h: usize, dual: bool) -> (Vec<u32>, Vec<Component>) {
        let mut regions = vec![Component::default()];
        let mut labels = vec![0; w * h];
        for first in 0..image.len() {
            let dark = image[first] == 0;
            if (!dual && !dark) || labels[first] != 0 {
                continue;
            }
            let mut c = Component {
                first_pixel: first,
                dark,
                min_x: w as u32,
                min_y: h as u32,
                ..Component::default()
            };
            let id = regions.len() as u32;
            let mut stack = vec![first];
            labels[first] = id;
            while let Some(i) = stack.pop() {
                let (x, y) = (i % w, i / w);
                c.min_x = c.min_x.min(x as u32);
                c.max_x = c.max_x.max(x as u32);
                c.min_y = c.min_y.min(y as u32);
                c.max_y = c.max_y.max(y as u32);
                c.border |= x == 0 || y == 0 || x + 1 == w || y + 1 == h;
                c.area += 1;
                c.sum_x += x as f64;
                c.sum_y += y as f64;
                c.sum_xx += (x * x) as f64;
                c.sum_yy += (y * y) as f64;
                c.sum_xy += (x * y) as f64;
                for r in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        if !dark && col != x && r != y {
                            continue;
                        }
                        let j = r * w + col;
                        if labels[j] == 0 && (image[j] == 0) == dark {
                            labels[j] = id;
                            stack.push(j);
                        }
                    }
                }
            }
            regions.push(c);
        }
        (labels, regions)
    }

    #[test]
    fn run_contraction_matches_pixel_topology_and_moments() {
        let mut rng = 0xc872f33bu32;
        let mut part = Partition::default();
        for (w, h) in [
            (7usize, 7usize),
            (13, 15),
            (28, 33),
            (123, 8),
            (9, 107),
            (168, 19),
            (511, 21),
        ] {
            for pattern in 0..27 {
                let image: Vec<u8> = (0..w * h)
                    .map(|i| {
                        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                        match pattern {
                            0 => 0,
                            1 => 255,
                            2 => ((i % w + i / w) % 2) as u8,
                            3 => {
                                if i % w == w / 2 {
                                    0
                                } else {
                                    255
                                }
                            }
                            4 => {
                                if (i % w / 9) & 1 == 0 {
                                    0
                                } else {
                                    255
                                }
                            }
                            5 => {
                                if i % w < 8 || i % w + 8 >= w {
                                    255
                                } else {
                                    0
                                }
                            }
                            _ if ((rng >> 24) as usize) < pattern * 9 => 0,
                            _ => (rng as u8).max(1),
                        }
                    })
                    .collect();
                for dual in [true, false] {
                    let (labels, regions) = flood_fill(&image, w, h, dual);
                    assert!(part.build(&image, w, h, dual, None));
                    assert_eq!(part.labels, labels);
                    assert_eq!(part.regions, regions);
                }
            }
        }
    }
    #[test]
    fn aborted_or_invalid_partition_cannot_reuse_old_regions() {
        let mut part = Partition::default();
        let stop = AtomicBool::new(true);
        let budget =
            BudgetTracker::with_abort(&FixedClock(0), BudgetPolicy::realtime_42ms(), Some(&stop));
        assert!(part.build(&[0; 100], 10, 10, true, None));
        assert!(!part.build(&[255; 100], 10, 10, true, Some(&budget)));
        assert!(part.regions.is_empty());
        assert!(!part.build(&[0; 99], 10, 10, true, None));
        assert!(part.regions.is_empty());
        assert!(part.build(&[255; 100], 10, 10, true, None));
        assert_eq!(part.regions.len(), 2);
        assert!(!part.regions[1].dark);
    }
}
