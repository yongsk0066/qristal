//! Single-symbol payload agreement over retained temporal branches.
//! A row refers to one fixed path. Never sum their nullities or multiply
//! their probabilities across a union.

use super::{Path, TrackConstraints};
use crate::syndrome::{prefix::PrefixProjection, Feasibility};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PayloadAgreement {
    /// At least two retained branches have distinct forced byte strings.
    Different,
    /// Every represented path forces the same byte string under its own
    /// sign equations. No statement about unrepresented paths or images.
    Same,
    /// No retained paths or a conditional parse still depends on unknowns.
    Unresolved,
    /// Interrupted projection or inconsistent cached dimensions.
    Incomplete,
}

impl Path {
    pub fn prefix_projection(&self, more: impl FnMut() -> bool) -> Feasibility<PrefixProjection> {
        self.blocks.prefix_projection(more)
    }
}

impl TrackConstraints {
    /// This tests payload identifiability alone. It cannot issue a read.
    pub fn payload_agreement(&self, mut more: impl FnMut() -> bool) -> PayloadAgreement {
        use PayloadAgreement::*;
        let mut first = None;
        let mut unresolved = self.paths.is_empty();
        for path in &self.paths {
            let Feasibility::Feasible(p) = path.prefix_projection(&mut more) else {
                return Incomplete;
            };
            if p.code_dimension() != path.nullity {
                return Incomplete;
            }
            let Some(bytes) = p.fixed else {
                unresolved = true;
                continue;
            };
            if let Some(prev) = &first {
                if prev != &bytes {
                    return Different;
                }
            } else {
                first = Some(bytes);
            }
        }
        if unresolved {
            Unresolved
        } else {
            Same
        }
    }
}
