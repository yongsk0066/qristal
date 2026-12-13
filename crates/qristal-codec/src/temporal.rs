//! A sliding intersection of unions of *observed* QR signs.
//!
//! The generic packed-row projection is in [affine]. In the fast path a
//! missing bit has one independent frame-local slack variable. Its column
//! is a unit vector, so Q_t simply drops this row. All surviving rows are
//! coordinate observations in the SAME canonical, unmasked, deinterleaved
//! block layout. Thus GF(2) row insertion is equality on overlapping bits,
//! followed by elimination of the remaining parity columns (BlockEvidence).
//! A shared camera bias or a shared phase is not a local slack variable.
//! No payload or corrected symbol is ever stored as a measurement.
pub mod affine;
mod payload;
pub use payload::PayloadAgreement;

use crate::{
    block_evidence::{BlockEvidence, LayoutKey},
    BlockLayout, DecodedFormat, DecodedQrPayload, SoftGrid,
};
use alloc::{sync::Arc, vec, vec::Vec};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Source {
    pub frame: u64,
    pub geometry: u16,
}

/// Decoder orientation. A zero LLR opts out of the equation. One frame
/// can have several mutually exclusive layouts / geometric samplings.
#[derive(Clone, Debug)]
pub struct Observation {
    pub geometry: u16,
    pub grid: SoftGrid,
    pub format: DecodedFormat,
}

#[derive(Clone, Debug)]
pub struct Frame {
    pub track: u64,
    pub id: u64,
    pub alternatives: Vec<Observation>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Intersection {
    Consistent,
    /// Relative to these exact sign equations and these branches only.
    Conflict,
    /// Deadline, shape, order or path limit: never a refutation.
    Incomplete,
    Duplicate,
}

#[derive(Clone)]
pub struct Path {
    pub choices: Vec<Source>,
    grid: SoftGrid,
    /// One measured source per observed data module. The latest frame is
    /// preferred at common coordinates without adding likelihoods.
    source: Vec<Option<Source>>,
    blocks: BlockEvidence,
    pub nullity: usize,
    /// Conditional on this parent. Alternative paths have separate gains.
    pub gain: usize,
    pub overlap: usize,
}

impl Path {
    pub fn key(&self) -> LayoutKey {
        self.blocks.key()
    }
    pub fn grid(&self) -> &SoftGrid {
        &self.grid
    }
    pub fn sources(&self) -> &[Option<Source>] {
        &self.source
    }
    pub fn data_modules(&self) -> impl Iterator<Item = usize> + '_ {
        self.blocks.sites().iter().map(|p| p.module)
    }
    /// Bind a validated codeword to *every* measured bit. Parsing the same
    /// bytes with a different segmentation is not codeword equality.
    pub fn contains(&self, decoded: &DecodedQrPayload) -> bool {
        let key = self.key();
        if decoded.transposed
            || decoded.version != key.version
            || decoded.mask != key.mask
            || decoded.ec_level != key.ec_level
        {
            return false;
        }
        crate::block_evidence::support::visit_blocks(decoded, |b, data, ec| {
            let Some((observed, unknown, _)) = self.blocks.block(b) else {
                return false;
            };
            observed.len() == data.len() + ec.len()
                && unknown.len() == observed.len()
                && data
                    .iter()
                    .chain(ec)
                    .zip(observed)
                    .zip(unknown)
                    .all(|((&c, &x), &u)| (c ^ x) & !u == 0)
        })
    }
}

/// A bounded window. New frames extend the active factorization. Removing
/// an old frame replays retained original rows, never a stale derived pivot.
pub struct TrackConstraints {
    frames: Vec<Arc<Frame>>,
    paths: Vec<Path>,
    max_paths: usize,
    window: u64,
}
impl TrackConstraints {
    pub fn new(window: u64, max_paths: usize) -> Self {
        Self {
            frames: vec![],
            paths: vec![],
            window,
            max_paths,
        }
    }
    pub fn paths(&self) -> &[Path] {
        &self.paths
    }
    pub fn frames(&self) -> impl Iterator<Item = &Frame> {
        self.frames.iter().map(AsRef::as_ref)
    }
    pub fn reset(&mut self) {
        self.frames.clear();
        self.paths.clear();
    }
    pub fn append(&mut self, frame: Frame, mut more: impl FnMut() -> bool) -> Intersection {
        if !more() || frame.alternatives.is_empty() || self.window == 0 || self.max_paths == 0 {
            return Intersection::Incomplete;
        }
        for (i, h) in frame.alternatives.iter().enumerate() {
            if LayoutKey::for_grid(&h.grid, h.format).is_none()
                || h.grid.llr.iter().any(|v| !v.is_finite())
                || frame.alternatives[..i]
                    .iter()
                    .any(|other| other.geometry == h.geometry)
            {
                return Intersection::Incomplete;
            }
        }
        let mut keep = Vec::new();
        if self.frames.last().is_some_and(|f| f.track == frame.track) {
            if let Some(old) = self.frames.iter().find(|f| f.id == frame.id) {
                return if old.alternatives.len() == frame.alternatives.len()
                    && old
                        .alternatives
                        .iter()
                        .zip(&frame.alternatives)
                        .all(|(a, b)| {
                            a.geometry == b.geometry
                                && a.format == b.format
                                && a.grid.size == b.grid.size
                                && a.grid.llr == b.grid.llr
                        })
                {
                    Intersection::Duplicate
                } else {
                    Intersection::Incomplete
                };
            }
            if self.frames.last().is_some_and(|f| f.id >= frame.id) {
                return Intersection::Incomplete;
            }
            keep.extend(
                self.frames
                    .iter()
                    .filter(|f| frame.id - f.id < self.window)
                    .cloned(),
            );
        }
        let frame = Arc::new(frame);
        let result = if keep.len() == self.frames.len() {
            self.extend(&self.paths, !keep.is_empty(), &frame, &mut more)
        } else {
            let Some(prior) = self.replay(&keep, &mut more) else {
                return Intersection::Incomplete;
            };
            self.extend(&prior, !keep.is_empty(), &frame, &mut more)
        };
        let Some(paths) = result else {
            return Intersection::Incomplete;
        };
        if !more() {
            return Intersection::Incomplete;
        }
        keep.push(frame);
        self.commit(keep, paths)
    }
    fn commit(&mut self, frames: Vec<Arc<Frame>>, paths: Vec<Path>) -> Intersection {
        self.frames = frames;
        self.paths = paths;
        if self.paths.is_empty() && !self.frames.is_empty() {
            Intersection::Conflict
        } else {
            Intersection::Consistent
        }
    }
    pub fn remove(&mut self, id: u64, mut more: impl FnMut() -> bool) -> Intersection {
        if !more() {
            return Intersection::Incomplete;
        }
        let keep: Vec<_> = self.frames.iter().filter(|f| f.id != id).cloned().collect();
        let Some(paths) = self.replay(&keep, &mut more) else {
            return Intersection::Incomplete;
        };
        self.commit(keep, paths)
    }
    fn replay(&self, frames: &[Arc<Frame>], more: &mut impl FnMut() -> bool) -> Option<Vec<Path>> {
        let mut paths = Vec::new();
        for (i, f) in frames.iter().enumerate() {
            paths = self.extend(&paths, i != 0, f, more)?;
        }
        Some(paths)
    }
    fn extend(
        &self,
        parents: &[Path],
        bound: bool,
        f: &Frame,
        more: &mut impl FnMut() -> bool,
    ) -> Option<Vec<Path>> {
        if !more() {
            return None;
        }
        let mut out = Vec::new();
        for h in &f.alternatives {
            let key = LayoutKey::for_grid(&h.grid, h.format)?;
            let here = Source {
                frame: f.id,
                geometry: h.geometry,
            };
            let zero = vec![0; h.grid.llr.len()];
            if !bound {
                let blocks = BlockEvidence::measure(&h.grid, h.format, &zero, &mut *more)?;
                let Some(nullity) = blocks.code_nullity() else {
                    continue;
                };
                let layout = BlockLayout::for_version(key.version, key.ec_level);
                let free = (layout.total_codewords - layout.ec_per_block * layout.total_blocks) * 8;
                let mut source = vec![None; zero.len()];
                for p in blocks.sites() {
                    if h.grid.llr[p.module] != 0. {
                        source[p.module] = Some(here);
                    }
                }
                out.push(Path {
                    choices: vec![here],
                    grid: h.grid.clone(),
                    source,
                    blocks,
                    nullity,
                    gain: free.checked_sub(nullity)?,
                    overlap: 0,
                });
                if out.len() > self.max_paths {
                    return None;
                }
                continue;
            }
            'branch: for old in parents.iter().filter(|p| p.key() == key) {
                if !more() {
                    return None;
                }
                let mut grid = h.grid.clone();
                let mut source = old.source.clone();
                let mut overlap = 0;
                for p in old.blocks.sites() {
                    let j = p.module;
                    let obs = grid.llr[j];
                    let last = old.grid.llr[j];
                    if obs == 0. {
                        grid.llr[j] = last;
                        continue;
                    }
                    if last != 0. {
                        if (obs < 0.) != (last < 0.) {
                            continue 'branch;
                        }
                        overlap += 1;
                    }
                    source[j] = Some(here);
                }
                let (blocks, _) = old
                    .blocks
                    .update(&grid, h.format, &zero, false, &mut *more)?;
                let Some(nullity) = blocks.code_nullity() else {
                    continue;
                };
                if out.len() >= self.max_paths {
                    return None;
                }
                let mut choices = old.choices.clone();
                choices.push(here);
                out.push(Path {
                    choices,
                    grid,
                    source,
                    blocks,
                    nullity,
                    gain: old.nullity.checked_sub(nullity)?,
                    overlap,
                });
            }
        }
        Some(out)
    }
    /// Every surviving path must be a singleton and contain the exact
    /// re-encoded word. No statement about unobserved geometric paths.
    pub fn unique_in_paths(&self, decoded: &DecodedQrPayload) -> bool {
        !self.paths.is_empty()
            && self
                .paths
                .iter()
                .all(|p| p.nullity == 0 && p.contains(decoded))
    }
}

#[cfg(all(feature = "encode", test))]
mod tests;
