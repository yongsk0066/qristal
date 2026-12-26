//! A cursor over measurement choices for a *registered* lattice. These are
//! scheduling facts only. A different octave always starts its own graph,
//! integer addresses, radiometry and decoding ledger on the current pixels.
use super::{ObservedScales, View};

#[derive(Clone, Copy, Default)]
pub(crate) struct Coverage {
    pub(crate) scales: ObservedScales,
    pub(crate) views: u8,
    deferred: bool,
    /// A scheduled sighting that stopped before it had a transport graph.
    /// It owns a view, not an old detector image or likelihoods.
    reopening: Option<(View, u8)>,
}

impl Coverage {
    pub(crate) fn includes(self, view: View) -> bool {
        self.views & (1 << view.index()) != 0
    }

    pub(crate) fn begin(&mut self, view: View) {
        self.views |= 1 << view.index();
        self.scales.begin();
        self.deferred = false;
        self.reopening = None;
    }

    pub(crate) fn reopening(self) -> Option<View> {
        self.reopening.map(|r| r.0)
    }

    pub(crate) fn interrupted(self, view: View) -> Option<Self> {
        let age = self
            .reopening
            .filter(|(v, _)| *v == view)
            .map_or(0, |(_, n)| n);
        (age < 2 && !self.includes(view)).then_some(Self {
            reopening: Some((view, age + 1)),
            ..self
        })
    }

    // Only complete graphs may cross the boundary to a new observation.
    // No open-ended series of failed reservations, even under starvation.
    pub(crate) fn can_continue(self) -> bool {
        self.reopening.is_some() || (self.views != 0 && self.views.count_ones() < 3)
    }
    pub(crate) fn defer(self) -> Option<Self> {
        (self.can_continue() && !self.deferred).then_some(Self {
            deferred: true,
            ..self
        })
    }

    // With a fresh budget sample the finest remaining phase first.
    // claim() still suppresses detail targets with the same physical scale.
    pub(crate) fn complement(self, affordable: impl Fn(View) -> bool) -> Option<View> {
        [View::Detail, View::Medium, View::Compact]
            .into_iter()
            .find(|&v| !self.includes(v) && affordable(v))
    }
}

/// A promise concerns a single *physical* acquisition. It does not
/// authorize a trial, claim the scale, or reserve any false-positive mass.
#[cfg(feature = "learned-lattice")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Peer {
    pub view: View,
    pub eighths: u8,
}

#[cfg(feature = "learned-lattice")]
impl Coverage {
    pub(crate) fn independent_detail(
        self,
        attempts: u8,
        size: (usize, usize),
        anchors: &[(u8, crate::geometry::FinderObs)],
        view: View,
    ) -> Result<Peer, &'static str> {
        if self.includes(view) {
            return Err("already-seen");
        }
        if attempts >= 3 {
            return Err("no-slot");
        }
        let eighths = super::super::preview_detail_scale(size, anchors, view, self.scales)?;
        Ok(Peer { view, eighths })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn registration_preserves_available_phases_and_bounds_deferral() {
        let mut c = Coverage::default();
        assert!(!c.can_continue());
        c.begin(View::Compact);
        assert_eq!(c.scales.claim(2., 10., 11.), Some(1.125));
        assert!(c.can_continue());
        let mut c = c.defer().unwrap();
        assert!(c.defer().is_none());
        assert_eq!(c.complement(|_| true), Some(View::Detail));
        assert_eq!(c.complement(|v| v.admission_us() <= 7000), None);
        c.begin(View::Detail);
        assert_eq!(c.scales.claim(2., 10., 15.), Some(1.5));
        assert!(c.defer().is_some());
        assert_eq!(c.complement(|_| true), Some(View::Medium));
        c.begin(View::Medium);
        assert!(!c.can_continue());
        assert!(c.defer().is_none());
        assert_eq!(c.complement(|_| true), None);
    }

    #[test]
    fn different_names_at_the_same_physical_scale_do_not_rebuy_a_graph() {
        let mut c = Coverage::default();
        c.begin(View::Compact);
        assert_eq!(c.scales.claim(2., 4., 11.), Some(2.));
        c.begin(View::Detail);
        assert_eq!(c.scales.claim(2., 4., 15.), None);
        assert!(c.scales.duplicate());
        c.begin(View::Medium);
        assert!(!c.scales.duplicate());
        assert_eq!(c.scales.claim(2., 4., 13.), None);
    }

    #[cfg(feature = "learned-lattice")]
    #[test]
    fn preview_never_spends_a_scale_and_rejects_aliased_octaves() {
        use crate::geometry::FinderObs;
        let anchors = |pitch: f64| {
            let at = |x: f64, y: f64| FinderObs {
                cx: 75. + x * pitch,
                cy: 75. + y * pitch,
                size: 7. * pitch,
                score: 1.,
                polarity: 0,
                corners: None,
                run_confirmed: true,
            };
            [at(0., 0.), at(18., 0.), at(0., 18.)]
        };
        let peer = |c: Coverage, attempts, pitch| {
            let [a, b, d] = anchors(pitch);
            c.independent_detail(
                attempts,
                (640, 640),
                &[(0, a), (1, b), (2, d)],
                View::Compact,
            )
        };
        let mut c = Coverage::default();
        c.begin(View::Medium);
        assert_eq!(c.scales.claim(1.5, 10., 13.), Some(1.25));
        let a = peer(c, 1, 10.).unwrap();
        assert_eq!(a.eighths, 9);
        assert_eq!(a, peer(c, 1, 10.).unwrap());
        assert_eq!(peer(c, 3, 10.), Err("no-slot"));
        assert_eq!(c.scales.claim(1.5, 10., 11.), Some(1.125));
        assert_eq!(peer(c, 1, 10.), Err("scale-alias"));
        c.begin(View::Compact);
        assert_eq!(peer(c, 2, 10.), Err("already-seen"));
        let mut c = Coverage::default();
        c.begin(View::Medium);
        assert_eq!(c.scales.claim(2., 4., 13.), Some(2.));
        assert_eq!(peer(c, 1, 4.), Err("scale-alias"));
        assert_eq!(peer(c, 1, 2.), Err("invalid-grid"));
    }
}

#[test]
fn unstarted_acquisitions_hold_an_unclaimed_scale_only_for_bounded_retries() {
    let mut c = Coverage::default();
    for _ in 0..2 {
        c = c.interrupted(View::Medium).unwrap();
        assert_eq!(c.reopening(), Some(View::Medium));
        assert!(!c.includes(View::Medium));
        assert!(c.can_continue());
    }
    assert!(c.interrupted(View::Medium).is_none());
    c.begin(View::Medium);
    assert_eq!(c.reopening(), None);
    assert!(c.includes(View::Medium));
    assert!(c.interrupted(View::Medium).is_none());
    assert!(c.interrupted(View::Detail).is_some());
}
