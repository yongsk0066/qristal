//! The source and interpolation rule belong to an observation, not to
//! its consumer. A fast read can ask for a subset of the same *rounded
//! rectified pixels* that a dense refinement or trace would consume.

use super::*;
use crate::llr_sampler::{read_projected_chart, RectifiedOutcome};
use crate::warp_nonrigid::project;

pub(super) struct Rectification<'a> {
    gray: &'a [u8],
    width: usize,
    height: usize,
    inv: [f64; 9],
    geom: RectifiedGeom,
    bicubic: bool,
}

impl<'a> Rectification<'a> {
    pub(super) fn direct(
        gray: &'a [u8],
        width: usize,
        height: usize,
        hom: &PlanarHomography,
    ) -> Self {
        Self {
            gray,
            width,
            height,
            inv: hom.rect_to_img,
            geom: hom.geom,
            bicubic: true,
        }
    }

    /// Select the sensor once, before doing any sampling. All levels
    /// keep the existing projection admission charge on the frame ledger.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select(
        hom: &PlanarHomography,
        plane: SamplePlane,
        gray: &'a [u8],
        sensor: ImageView<'_>,
        scale: SensorScale,
        width: usize,
        height: usize,
        pitch: f64,
        high_order: bool,
        roi: &'a mut Vec<u8>,
        budget: &BudgetTracker<'_>,
    ) -> Option<Self> {
        let bicubic = high_order || pitch < 3.2;
        budget.completed("optics", "projection", hom.geom.qr_size as u64);
        if !budget.can_afford_us(crate::scheduler::rectification_cost_us(hom.geom, bicubic)) {
            return None;
        }
        if plane == SamplePlane::RawL0 && scale.has_higher_res_sensor() && pitch < 4.6 {
            if let Some((x, y, w, h)) =
                extract_native_sensor_quad_roi(sensor, scale, &hom.source_quad, 12, roi)
            {
                let inv = translate_and_scale_rect_to_roi(
                    &hom.rect_to_img,
                    scale.l0_to_sensor_x,
                    scale.l0_to_sensor_y,
                    x as f64,
                    y as f64,
                );
                return Some(Self {
                    gray: roi,
                    width: w,
                    height: h,
                    inv,
                    geom: hom.geom,
                    bicubic: true,
                });
            }
        }
        Some(Self {
            bicubic,
            ..Self::direct(gray, width, height, hom)
        })
    }

    pub(super) fn render(&self, out: &mut Vec<u8>, budget: &BudgetTracker<'_>) -> bool {
        if self.bicubic {
            warp_bicubic_into_budgeted(
                self.gray,
                self.width,
                self.height,
                &self.inv,
                self.geom.output_size,
                out,
                Some(budget),
            )
        } else {
            warp_perspective_into(
                self.gray,
                self.width,
                self.height,
                &self.inv,
                self.geom.output_size,
                out,
                budget,
            )
        }
    }

    pub(super) fn probe(
        &self,
        missing: bool,
        raster: bool,
        out: &mut Vec<u8>,
        budget: &BudgetTracker<'_>,
    ) -> Option<RectifiedOutcome> {
        self.observe(Query::Read { missing }, raster, out, budget)?
            .read
    }

    pub(super) fn observe(
        &self,
        query: Query,
        raster: bool,
        out: &mut Vec<u8>,
        budget: &BudgetTracker<'_>,
    ) -> Option<Observation> {
        let geom = self.geom;
        // Bilinear row terms and bicubic taps keep their own rounding.
        // Read-only surveys (R1) and module probes (R0) differ only in
        // the requested samples. R2 can still request a complete plane.
        if !self.bicubic {
            if !self.render(out, budget) {
                return None;
            }
            let at = |x, y| out[y * geom.output_size + x];
            return Some(query.run(at, geom, budget, |missing| {
                evaluate_rectified_samplers(out, geom, true, false, missing, budget)
            }));
        }
        // No previous trial's raster can ever be attached to this read.
        out.clear();
        project(
            self.gray,
            self.width,
            self.height,
            &self.inv,
            geom.output_size,
            |view| {
                let obs = query.run(
                    |x, y| view.at(x, y),
                    geom,
                    budget,
                    |missing| read_projected_chart(&view, geom, missing, budget),
                );
                if raster && obs.verified() {
                    *out = view.complete(budget);
                }
                Some(obs)
            },
        )
    }
}

pub(super) enum Query {
    Read { missing: bool },
    Survey { version: Version, measure: bool },
}

pub(super) struct Observation {
    pub(super) version: Option<Version>,
    pub(super) read: Option<RectifiedOutcome>,
    pub(super) alignment: Option<((f64, f64), (f64, f64))>,
}

impl Observation {
    fn verified(&self) -> bool {
        self.read.as_ref().is_some_and(|r| r.payload.is_some())
    }
}

impl Query {
    fn run(
        self,
        pixel: impl Fn(usize, usize) -> u8,
        geom: RectifiedGeom,
        budget: &BudgetTracker<'_>,
        read: impl FnOnce(bool) -> Option<RectifiedOutcome>,
    ) -> Observation {
        let mut obs = Observation {
            version: None,
            read: None,
            alignment: None,
        };
        match self {
            Self::Read { missing } => obs.read = read(missing),
            Self::Survey { version, measure } => {
                if measure {
                    obs.version = crate::geometry::measure_version_on(&pixel, geom);
                }
                obs.read = read(false);
                if !obs.verified() && version.0 >= 2 && budget.has_time_budget() {
                    obs.alignment =
                        crate::geometry::alignment_on(pixel, geom, version, Some(budget));
                }
            }
        }
        obs
    }
}

/// The sampling domain is independent of the optional dense trace.
/// A deadline during rendering leaves the measured read intact.
pub(super) fn hit(
    payload: DecodedQrPayload,
    hom: &PlanarHomography,
    soft: ReadSamples,
    raster: Vec<u8>,
    alignment: Option<((f64, f64), (f64, f64))>,
    scale: SensorScale,
    channel: &'static str,
) -> HitDetails {
    let mut hit = build_mesh_hit_details(
        payload,
        hom,
        soft,
        raster,
        Vec::new(),
        0.,
        0.,
        alignment,
        scale,
        channel,
    );
    hit.manifold.sampling = qristal_trace::SamplingSource::Rectified;
    hit
}
