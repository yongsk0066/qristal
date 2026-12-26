//! Evaluate a finite-stencil observation exactly, with ordered band reduction.
//! One halo row for the local maximum, one for the gradient product.
//! The input blur already spans both sides of every internal boundary.
use super::{apply_2x2, tangent_bin, AcquisitionStop, BudgetTracker, PreparedRoi};
use alloc::{vec, vec::Vec};

pub(super) type Peak = (f32, usize, usize);
/// 12-bit nonnegative blur numerator plus independent detector membership.
/// Mask the flag even for neighbours that are not themselves candidates.
pub(super) const ACTIVE: i16 = 1 << 12;
const LUMA: i16 = ACTIVE - 1;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum First {
    Angles,
    Phase,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Ridge {
    pub x: u32,
    pub y: u32,
    pub offset: [f32; 2],
}

type OrientedRow<'a> = (&'a [u32], &'a [u8]);

struct Band {
    first: usize,
    offset: usize,
    gx: Vec<i16>,
    gy: Vec<i16>,
    maximum: f32,
    peaks: Vec<Peak>,
    starts: Vec<usize>,
    edges: Vec<u32>,
    angles: OnceLock<Vec<u8>>,
    ridges: OnceLock<Vec<Ridge>>,
}
impl Band {
    fn row(&self, y: usize, width: usize) -> (&[i16], &[i16]) {
        let i = (y - self.offset) * width;
        (&self.gx[i..i + width], &self.gy[i..i + width])
    }
    // Only the angular prior uses tangents. A phase-only branch never
    // needs to classify every edge into a five-degree bin.
    fn angles(
        &self,
        roi: &PreparedRoi,
        slopes: &[f64; 17],
        budget: &BudgetTracker<'_>,
    ) -> Option<&[u8]> {
        if self.angles.get().is_none() {
            let mut out = Vec::with_capacity(self.edges.len());
            for (line, w) in self.starts.windows(2).enumerate() {
                if line % 8 == 0 && !budget.has_time_budget() {
                    return None;
                }
                let (dx, dy) = self.row(self.first + line, roi.rw);
                for &x in &self.edges[w[0]..w[1]] {
                    let k = x as usize;
                    let tang = apply_2x2(
                        roi.inv_basis,
                        [
                            -f64::from(dy[k]) * (1. / 64.),
                            f64::from(dx[k]) * (1. / 64.),
                        ],
                    );
                    out.push(tangent_bin(tang, slopes));
                }
            }
            // Cancellation must not publish a prefix as a complete band.
            let _ = self.angles.set(out);
        }
        self.angles.get().map(Vec::as_slice)
    }

    // Each band owns the center pixel. Its two halo rows are
    // read-only. Decimation happens later, across band boundaries.
    fn ridges(&self, roi: &PreparedRoi, budget: &BudgetTracker<'_>) -> Option<&[Ridge]> {
        if self.ridges.get().is_none() {
            let mut out = Vec::with_capacity(self.edges.len() / 4);
            for (line, w) in self.starts.windows(2).enumerate() {
                if line % 8 == 0 && !budget.has_time_budget() {
                    return None;
                }
                let y = self.first + line;
                if y == 0 || y + 1 >= roi.rh {
                    continue;
                }
                let strip = [y - 1, y, y + 1].map(|y| self.row(y, roi.rw));
                for &x in &self.edges[w[0]..w[1]] {
                    if let Some((delta, _, _)) = super::reciprocal::subpixel(strip, x as usize) {
                        // Both displacement components are f32 values
                        // widened by the estimator. Store them losslessly.
                        out.push(Ridge {
                            x,
                            y: y as u32,
                            offset: delta.map(|d| d as f32),
                        });
                    }
                }
            }
            let _ = self.ridges.set(out);
        }
        self.ridges.get().map(Vec::as_slice)
    }
}

pub(crate) struct Features {
    bands: Vec<Band>,
    height: usize,
    width: usize,
}

impl Features {
    // Only image-space arrays are reusable. In particular the tangent
    // classifier consumes inv_basis even when the entire luma buffer matches.
    #[cfg(feature = "observation-study")]
    pub(super) fn physical_copy(&self) -> Self {
        Self {
            height: self.height,
            width: self.width,
            bands: self
                .bands
                .iter()
                .map(|b| Band {
                    first: b.first,
                    offset: b.offset,
                    gx: b.gx.clone(),
                    gy: b.gy.clone(),
                    maximum: b.maximum,
                    peaks: Vec::new(),
                    starts: b.starts.clone(),
                    edges: b.edges.clone(),
                    angles: OnceLock::new(),
                    ridges: b.ridges.clone(),
                })
                .collect(),
        }
    }

    #[cfg(feature = "observation-study")]
    pub(super) fn physical_bytes(&self) -> usize {
        use core::mem::{size_of, size_of_val};
        self.bands
            .iter()
            .map(|b| {
                size_of::<Band>()
                    + size_of_val(&b.gx[..])
                    + size_of_val(&b.gy[..])
                    + size_of_val(&b.starts[..])
                    + size_of_val(&b.edges[..])
                    + b.ridges.get().map_or(0, |x| size_of_val(&x[..]))
            })
            .sum()
    }

    pub(super) fn gradient_row(&self, y: usize) -> (&[i16], &[i16]) {
        self.bands[y / self.height].row(y, self.width)
    }

    pub(super) fn angular_rows(
        &self,
        roi: &PreparedRoi,
        budget: &BudgetTracker<'_>,
        pool: &impl qristal_hal::ParallelPool,
    ) -> Result<Vec<OrientedRow<'_>>, AcquisitionStop> {
        let slopes = slopes();
        if self.bands.iter().any(|b| b.angles.get().is_none()) {
            // A refit may need the complementary measurement. It shares
            // the same gradients and ordered edges as the pilot.
            let tiles = pool.map_scoped_tiles(
                "angles",
                roi.rw * roi.rh,
                &self.bands,
                budget,
                |_, b, budget| b.angles(roi, &slopes, budget).map(|_| ()),
            );
            if tiles.iter().any(Option::is_none) {
                return Err(AcquisitionStop::Interrupted);
            }
        }
        let mut rows = Vec::with_capacity(roi.rh);
        for band in &self.bands {
            let bins = band.angles.get().ok_or(AcquisitionStop::Interrupted)?;
            rows.extend(
                band.starts
                    .windows(2)
                    .map(|w| (&band.edges[w[0]..w[1]], &bins[w[0]..w[1]])),
            );
        }
        Ok(rows)
    }

    pub(super) fn ridge_bands<'a>(
        &'a self,
        roi: &'a PreparedRoi,
        budget: &'a BudgetTracker<'_>,
    ) -> impl Iterator<Item = Option<&'a [Ridge]>> + 'a {
        self.bands.iter().map(move |b| b.ridges(roi, budget))
    }
}

fn slopes() -> [f64; 17] {
    core::array::from_fn(|i| ((i + 1) as f64 * core::f64::consts::PI / 36.).tan())
}

// The input gradients have a common denominator 64. Form the products
// with their numerators and scale the result once by 2^-12. Each scaling
// is exact in f32 (even the squared terms in the discriminant is < 2^65).
// Keep row-major order and the original association of 4 * xy * xy.
#[inline]
fn corner_row(xrows: [&[i16]; 3], yrows: [&[i16]; 3], active: &[i16], row: &mut [f32]) {
    let n = row.len();
    debug_assert!(n >= 7);
    for x in 3..n - 3 {
        let (mut xx, mut yy, mut xy) = (0.0f32, 0.0f32, 0.0f32);
        for (ix, iy) in xrows.into_iter().zip(yrows) {
            for k in x - 1..=x + 1 {
                let (a, b) = (f32::from(ix[k]), f32::from(iy[k]));
                xx += a * a;
                yy += b * b;
                xy += a * b;
            }
        }
        let diff = xx - yy;
        let disc = (diff * diff + 4. * xy * xy).sqrt();
        row[x] = if active[x] >= ACTIVE {
            (0.5 / 4096.) * ((xx + yy) - disc)
        } else {
            0.
        };
    }
}

impl PreparedRoi {
    pub(super) fn features(
        &self,
        budget: &BudgetTracker<'_>,
        pool: &impl qristal_hal::ParallelPool,
        first: First,
    ) -> Result<(Features, Vec<Peak>), AcquisitionStop> {
        let slopes = slopes();
        let parts = if pool.thread_count() == 1 || self.rw * self.rh < 90000 {
            1
        } else {
            (self.rh / 40).clamp(1, 2 * pool.thread_count().min(8))
        };
        let height = self.rh.div_ceil(parts);
        let starts: Vec<_> = (0..self.rh).step_by(height).collect();
        let stage = match first {
            First::Angles => "bands-angle",
            First::Phase => "bands-phase",
        };
        let runs = pool.map_scoped_tiles(
            stage,
            self.rw * self.rh,
            &starts,
            budget,
            |_, &start, budget| {
                let band = self.observe_band(start, (start + height).min(self.rh), budget)?;
                match first {
                    First::Angles => {
                        band.angles(self, &slopes, budget)?;
                    }
                    First::Phase => {
                        band.ridges(self, budget)?;
                    }
                }
                Some(band)
            },
        );
        let mut bands = runs
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(AcquisitionStop::Interrupted)?;
        if bands.iter().map(|b| b.edges.len()).sum::<usize>() < 40 {
            return Err(AcquisitionStop::Unsupported);
        }
        let strongest = bands.iter().map(|b| b.maximum).fold(0.0, f32::max);
        if strongest <= 1e-3 {
            return Err(AcquisitionStop::Unsupported);
        }
        // Each band only used a LOWER bound on the final acceptance
        // threshold. Restore it after the reduction. Band and scan order
        // also resolve score ties exactly as in a single raster.
        let threshold = 0.018_f32 * strongest;
        let mut peaks = Vec::with_capacity(bands.iter().map(|b| b.peaks.len()).sum());
        for band in &mut bands {
            peaks.extend(band.peaks.drain(..).filter(|p| p.0 >= threshold));
        }
        Ok((
            Features {
                bands,
                height,
                width: self.rw,
            },
            peaks,
        ))
    }

    fn observe_band(&self, lo: usize, hi: usize, budget: &BudgetTracker<'_>) -> Option<Band> {
        let Self {
            rw,
            rh,
            ref blur,
            contrast,
            ..
        } = *self;
        if !budget.has_time_budget() {
            return None;
        }
        let offset = lo.saturating_sub(2);
        let end = (hi + 2).min(rh);
        let len = (end - offset) * rw;
        let mut gx = vec![0i16; len];
        let mut gy = vec![0i16; len];
        let mut edges = Vec::<u32>::with_capacity((hi - lo) * rw / 10);
        let mut starts = Vec::with_capacity(hi - lo + 1);
        let edge_mag_thresh = (64. * (0.38 * contrast).clamp(28.0, 95.0)).ceil() as i16;
        for ry in offset..end {
            if ry != offset && (ry - offset) % 16 == 0 && !budget.has_time_budget() {
                return None;
            }
            if (lo..hi).contains(&ry) {
                starts.push(edges.len());
            }
            if ry == 0 || ry + 1 == rh {
                continue;
            }
            let r1 = ry * rw;
            let a = &blur[r1 - rw..r1];
            let b = &blur[r1..r1 + rw];
            let c = &blur[r1 + rw..r1 + 2 * rw];
            let base = (ry - offset) * rw;
            let dx = &mut gx[base..base + rw];
            let dy = &mut gy[base..base + rw];
            // A 3x3 binomial blur of Gray8 has numerator in [0,4080]
            // over 16. Each signed Sobel numerator is in [-16320,16320]
            // over 64, and even |gx|+|gy| <= 32640 fits signed i16.
            // Restore exact units before the original floating operations.
            for x in 1..rw - 1 {
                let left = (c[x - 1] & LUMA) - (a[x - 1] & LUMA);
                let right = (c[x + 1] & LUMA) - (a[x + 1] & LUMA);
                dx[x] = ((a[x + 1] & LUMA) - (a[x - 1] & LUMA))
                    + 2 * ((b[x + 1] & LUMA) - (b[x - 1] & LUMA))
                    + ((c[x + 1] & LUMA) - (c[x - 1] & LUMA));
                dy[x] = left + 2 * ((c[x] & LUMA) - (a[x] & LUMA)) + right;
            }

            if !(lo..hi).contains(&ry) {
                continue;
            }
            let active = b;
            for rx in 1..rw - 1 {
                if active[rx] >= ACTIVE && dx[rx].abs() + dy[rx].abs() >= edge_mag_thresh {
                    edges.push(rx as u32);
                }
            }
        }
        starts.push(edges.len());
        // A single pass of non-maximum suppression needs just three
        // score rows. Keep both halo rows until their centre is scored.
        // The running threshold can only rise. A later band-wide or
        // global maximum still filters every candidate in scan order.
        let mut lam = vec![0.0_f32; 3 * rw];
        let mut positive_max = 0i32;
        let mut cands = Vec::new();
        let first = lo.max(3);
        for y in first - 1..=hi.min(rh - 3) {
            if y % 8 == 0 && !budget.has_time_budget() {
                return None;
            }
            let slot = (y % 3) * rw;
            let row = &mut lam[slot..slot + rw];
            if y < 3 || y >= rh - 3 {
                row.fill(0.);
            } else {
                let off = (y - offset) * rw;
                let active = &blur[y * rw..(y + 1) * rw];
                // Keep the nine products and accumulations in row-major
                // order. Separate the max reduction from the vectorizable
                // stencil. Only masked pixels can be local maxima.
                let x0 = &gx[off - rw..off];
                let x1 = &gx[off..off + rw];
                let x2 = &gx[off + rw..off + 2 * rw];
                let y0 = &gy[off - rw..off];
                let y1 = &gy[off..off + rw];
                let y2 = &gy[off + rw..off + 2 * rw];
                corner_row([x0, x1, x2], [y0, y1, y2], active, row);
                // For nonnegative finite floats the sign-preserving bit
                // order is numerical. Negative roundoff loses to zero.
                let local = row.iter().map(|x| x.to_bits() as i32).max().unwrap_or(0);
                positive_max = positive_max.max(local);
            }
            if y <= first {
                continue;
            }
            let ry = y - 1;
            let lam_thresh = 0.018 * f32::from_bits(positive_max as u32).max(1e-3);
            let [a, b, c] = [ry - 1, ry, ry + 1].map(|r| &lam[(r % 3) * rw..][..rw]);
            for x in 3..rw - 3 {
                let v = b[x];
                if v < lam_thresh {
                    continue;
                }
                if (v >= a[x - 1])
                    & (v >= a[x])
                    & (v >= a[x + 1])
                    & (v >= b[x - 1])
                    & (v >= b[x + 1])
                    & (v >= c[x - 1])
                    & (v >= c[x])
                    & (v >= c[x + 1])
                {
                    cands.push((v, x, ry));
                }
            }
        }

        let maximum = f32::from_bits(positive_max as u32);
        Some(Band {
            first: lo,
            angles: OnceLock::new(),
            ridges: OnceLock::new(),
            offset,
            gx,
            gy,
            maximum,
            peaks: cands,
            edges,
            starts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;
    use qristal_hal::{BudgetPolicy, FixedClock, ParallelPool, SequentialPool};

    struct Partitions(usize);

    impl ParallelPool for Partitions {
        fn thread_count(&self) -> usize {
            self.0
        }
        fn map_indexed<T: Sync, R: Send, F: Fn(usize, &T) -> R + Sync>(
            &self,
            items: &[T],
            f: F,
        ) -> Vec<R> {
            SequentialPool.map_indexed(items, f)
        }
    }

    fn image(rw: usize, rh: usize) -> PreparedRoi {
        let mut seed = 0xa31c53b2_u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 20
        };
        // Quantized blur, masked holes, a low-contrast band, and repeated ties.
        let mut blur: Vec<_> = (0..rw * rh)
            .map(|i| match i / rw {
                40..=115 => (sample() & 63) as i16,
                120..=199 => ((i / rw / 5 + i % rw / 5) % 2) as i16 * 2240,
                _ => sample().min(4080) as i16,
            })
            .collect();
        for item in &mut blur {
            *item |= i16::from(sample() >= 94) * ACTIVE;
        }
        PreparedRoi {
            rw,
            rh,
            blur,
            x0: 0,
            y0: 0,
            tl: [0.; 2],
            inv_basis: [0.09, -0.01, 0.02, 0.08],
            pitch_px: 11.,
            contrast: 160.,
        }
    }

    #[test]
    fn band_boundaries_preserve_exact_gradients_orientations_and_ordered_nms() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        for roi in [image(337, 323), image(209, 513)] {
            let (reference, ordered) = roi
                .features(&budget, &SequentialPool, First::Angles)
                .unwrap();
            assert!(!ordered.is_empty());
            let angles = reference
                .angular_rows(&roi, &budget, &SequentialPool)
                .unwrap();
            assert_eq!(angles.len(), roi.rh);
            let ridges = reference
                .ridge_bands(&roi, &budget)
                .flat_map(Option::unwrap)
                .copied()
                .collect::<Vec<_>>();
            for workers in [2, 3, 6, 8] {
                let (candidate, peaks) = roi
                    .features(&budget, &Partitions(workers), First::Phase)
                    .unwrap();
                assert!(candidate.bands.len() > 1);
                assert_eq!(peaks, ordered);
                assert!(candidate.bands.iter().all(|b| b.angles.get().is_none()));
                assert_eq!(
                    candidate
                        .angular_rows(&roi, &budget, &Partitions(workers))
                        .unwrap(),
                    angles
                );
                assert_eq!(
                    candidate
                        .ridge_bands(&roi, &budget)
                        .flat_map(Option::unwrap)
                        .copied()
                        .collect::<Vec<_>>(),
                    ridges
                );
                for y in 0..roi.rh {
                    assert_eq!(candidate.gradient_row(y), reference.gradient_row(y));
                }
            }
        }
    }

    #[test]
    fn cancelled_measurements_can_be_retried_without_publishing_partial_bands() {
        use core::sync::atomic::{AtomicU64, Ordering};
        struct Expiring(AtomicU64);
        impl qristal_hal::MonotonicClock for Expiring {
            fn now_us(&self) -> u64 {
                self.0.fetch_add(10_000, Ordering::Relaxed)
            }
        }
        let roi = image(337, 323);
        let ok = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        let band = roi.observe_band(0, roi.rh, &ok).unwrap();
        let reference = roi.observe_band(0, roi.rh, &ok).unwrap();
        let clock = Expiring(AtomicU64::new(0));
        let short = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        assert!(band.angles(&roi, &slopes(), &short).is_none());
        assert!(band.angles.get().is_none());
        let short = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        assert!(band.ridges(&roi, &short).is_none());
        assert!(band.ridges.get().is_none());
        assert_eq!(
            band.angles(&roi, &slopes(), &ok).unwrap(),
            reference.angles(&roi, &slopes(), &ok).unwrap()
        );
        assert_eq!(
            band.ridges(&roi, &ok).unwrap(),
            reference.ridges(&roi, &ok).unwrap()
        );
    }

    #[test]
    fn interruption_is_unobserved_and_flat_is_unsupported() {
        let stop = AtomicBool::new(true);
        let budget =
            BudgetTracker::with_abort(&FixedClock(0), BudgetPolicy::realtime_42ms(), Some(&stop));
        let mut roi = image(321, 302);
        roi.blur.fill(122 * 16);
        assert!(matches!(
            roi.features(&budget, &Partitions(5), First::Angles),
            Err(AcquisitionStop::Interrupted)
        ));
        stop.store(false, core::sync::atomic::Ordering::Release);
        assert!(matches!(
            roi.features(&budget, &Partitions(5), First::Angles),
            Err(AcquisitionStop::Unsupported)
        ));
    }

    // Independent floating reference with full score raster. Include inactive
    // high-contrast neighbours, the 3-pixel border and narrow final strips.
    #[test]
    fn scaled_stencil_matches_full_float_raster_before_and_after_thresholding() {
        let b = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        for (w, h) in [(24, 25), (137, 87), (333, 323)] {
            let roi = image(w, h);
            let active = |i: usize| roi.blur[i] >= ACTIVE;
            let luma = |i: usize| f32::from(roi.blur[i] & LUMA) / 16.;
            let (features, actual) = roi.features(&b, &Partitions(7), First::Phase).unwrap();
            let mut field = vec![[0f32; 2]; w * h];
            for y in 1..h - 1 {
                let (gx, gy) = features.gradient_row(y);
                for x in 1..w - 1 {
                    let i = y * w + x;
                    for (axis, (du, dv)) in [(1, w), (w, 1)].into_iter().enumerate() {
                        let mut v = 0.;
                        for (j, weight) in [(i - dv, 1.), (i, 2.), (i + dv, 1.)] {
                            v += weight * (luma(j + du) - luma(j - du));
                        }
                        field[i][axis] = v / 4.;
                    }
                    assert_eq!([gx[x], gy[x]].map(|a| f32::from(a) / 64.), field[i]);
                }
            }
            let mut score = vec![0f32; w * h];
            for y in 3..h - 3 {
                for x in 3..w - 3 {
                    let i = y * w + x;
                    if !active(i) {
                        continue;
                    }
                    let (mut a, mut b, mut c) = (0., 0., 0.);
                    for j in y - 1..=y + 1 {
                        for k in x - 1..=x + 1 {
                            let [u, v] = field[j * w + k];
                            a += u * u;
                            b += v * v;
                            c += u * v;
                        }
                    }
                    score[i] = 0.5 * ((a + b) - ((a - b) * (a - b) + 4. * c * c).sqrt());
                }
            }
            let cutoff = 0.018 * score.iter().copied().fold(0., f32::max);
            let mut expected = Vec::new();
            for y in 3..h - 3 {
                for x in 3..w - 3 {
                    let v = score[y * w + x];
                    if v >= cutoff
                        && (y - 1..=y + 1).all(|j| (x - 1..=x + 1).all(|k| score[j * w + k] <= v))
                    {
                        expected.push((v, x, y));
                    }
                }
            }
            assert_eq!(actual, expected);
        }
    }
}
