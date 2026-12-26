//! Bounded, same-exposure transfer of physical detector work between roles.
//! A hit consumes the saved copy. Normalization, angle bins, graph, origin,
//! symbol interpretation, sampler and verifier belong to the new proposal.
use super::*;
use crate::study::{Evidence, Study};
use core::mem::{size_of, size_of_val};

const LIMIT: usize = 4 * 1024 * 1024;
const SLOTS: usize = 3;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Key {
    extent: [usize; 4],
    rough_n: usize,
    pitch: [u64; 2],
    contrast: u32,
    detail: Option<[u64; 3]>,
    phase: bool,
    workers: usize,
}
impl Key {
    fn new(site: &PreparedLatticeSites, phase: bool, workers: usize) -> Self {
        let r = &site.roi;
        Self {
            extent: [r.x0, r.y0, r.rw, r.rh],
            rough_n: site.rough_n,
            pitch: [site.pitch_px.to_bits(), r.pitch_px.to_bits()],
            contrast: r.contrast.to_bits(),
            detail: site
                .detail_transform
                .map(|([x, y], z)| [x.to_bits(), y.to_bits(), z.to_bits()]),
            phase,
            workers,
        }
    }
}

struct Saved {
    key: Key,
    blur: Vec<i16>,
    pixels: Vec<[f64; 2]>,
    features: LatticeSensor,
    owner: u32,
    bytes: usize,
}

#[derive(Default)]
pub(crate) struct DetectorCache {
    entries: Vec<Saved>,
    bytes: usize,
    next: u32,
}
impl DetectorCache {
    fn take(&mut self, key: Key, r: &PreparedRoi) -> Option<Saved> {
        let index = self
            .entries
            .iter()
            .position(|s| s.key == key && s.blur == r.blur)?;
        let entry = self.entries.remove(index);
        self.bytes -= entry.bytes;
        Some(entry)
    }
    fn remember(&mut self, owner: u32, key: Key, detected: &DetectedSites<'_>) -> bool {
        let bytes = size_of::<Saved>()
            + detected.sensor.physical_bytes()
            + size_of_val(&detected.pixels[..])
            + size_of_val(&detected.source.blur[..]);
        if self.entries.len() >= SLOTS || bytes > LIMIT - self.bytes {
            return false;
        }
        self.entries.push(Saved {
            key,
            owner,
            bytes,
            blur: detected.source.blur.clone(),
            pixels: detected.pixels.clone(),
            features: detected.sensor.physical_copy(),
        });
        self.bytes += bytes;
        true
    }
}

impl PreparedLatticeSites {
    /// Only called on a dedicated RawL0 pair. The owning reader empties
    /// this store at every frame boundary, including abort and invalid input.
    pub(crate) fn detect_pair(
        &self,
        study: &Study,
        budget: &BudgetTracker<'_>,
        pool: &impl qristal_hal::ParallelPool,
        phase: bool,
    ) -> Result<DetectedSites<'_>, AcquisitionStop> {
        if !budget.has_time_budget() {
            return Err(AcquisitionStop::Interrupted);
        }
        let key = Key::new(self, phase, pool.thread_count());
        let (id, saved) = {
            let mut cache = study.detectors.lock().unwrap();
            let id = cache.next;
            cache.next += 1;
            (
                id,
                if study.settings.share {
                    cache.take(key, &self.roi)
                } else {
                    None
                },
            )
        };
        let source = saved.as_ref().map(|s| s.owner);
        let result = match saved {
            None => self.detect(budget, pool, phase),
            Some(s) => Ok(self.roi.attach(s.pixels, s.features)),
        };
        let (kept, bytes) = if study.settings.share {
            let mut cache = study.detectors.lock().unwrap();
            let keep = source.is_none()
                && result
                    .as_ref()
                    .is_ok_and(|v| budget.has_time_budget() && cache.remember(id, key, v));
            (keep, cache.bytes)
        } else {
            (false, 0)
        };
        study.record(budget, || Evidence::Detector {
            id,
            source,
            kept,
            bytes,
            extent: key.extent,
            scale: self.scale_eighths(),
            sites: result.as_ref().map_or(0, |v| v.len()),
        });
        if !budget.has_time_budget() {
            return Err(AcquisitionStop::Interrupted);
        }
        result
    }
}

#[cfg(test)]
impl LatticeSites {
    pub(crate) fn assert_same_observation(&self, other: &Self) {
        for (a, b) in [(&self.pts, &other.pts), (&self.z_norm, &other.z_norm)] {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.map(f64::to_bits), y.map(f64::to_bits));
            }
        }
        assert_eq!(self.hists.len(), other.hists.len());
        for (a, b) in self.hists.iter().zip(&other.hists) {
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
        }
    }
}
