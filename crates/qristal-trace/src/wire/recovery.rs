//! Opt-in little-endian QRT2 extension. Section sizes exclude tag and size.
//! Row indices on the extension are in the sampler's pre-transpose frame.
//! QSM1 centers and QRS1 LLRs are in the decoder's logical frame.
use super::{serialize_decode_wire_with_status, WireSymbolView, WireWriter};
use crate::*;
use alloc::vec::Vec;

/// Keep the normal ABI and all existing modes on revision 1. A reader
/// requesting revision 2 also receives the trace of an unsuccessful call.
pub fn serialize_recovery_wire(
    out: &mut Vec<u8>,
    symbols: &[WireSymbolView<'_>],
    evaluations: usize,
    timings: &TimingsUs,
    snap: Option<&DecodeTraceSnapshot>,
    status: SearchStatus,
) {
    serialize_decode_wire_with_status(out, symbols, evaluations, timings, snap, status);
    let Some(s) = snap else { return };
    out[70] = 2;
    let mut w = WireWriter { buf: out };
    w.buf.extend_from_slice(b"QRT2");
    w.block(|w| {
        w.count(s.qr_size);
        w.section(1, |w| {
            w.u32(s.omitted_intervals);
            w.list(&s.intervals, |w, x| {
                w.str(x.work);
                w.str(x.channel);
                w.u64(x.start_us);
                w.u64(x.duration_us);
            });
            w.u32(s.omitted_handoffs);
            w.list(&s.handoffs, |w, h| {
                w.u64(h.start_us);
                w.u64(h.duration_us);
                for key in [h.before, h.identity, h.after, h.result] {
                    w.str(key);
                }
            });
            w.u32(s.omitted_decisions);
            w.list(&s.decisions, |w, r| w.decision(r));
        });
        if s.decisions.iter().any(|d| d.step.is_some()) {
            w.section(29, |w| {
                w.list(&s.decisions, |w, d| {
                    w.opt(d.step.as_deref(), |w, r| {
                        for n in [r.frame, r.seq, r.root_frame, r.root_seq] {
                            w.u64(n);
                        }
                        for n in [r.graph, r.predecessor, r.scale_eighths, r.waiting] {
                            w.u8(n);
                        }
                        w.str(r.source);
                        for n in [r.admission_us, r.admission_evals, r.limit_us] {
                            w.u64(n);
                        }
                        for pair in [r.evaluations, r.trials, r.spent_q48] {
                            for n in pair {
                                w.u64(n);
                            }
                        }
                    });
                })
            });
        }
        if s.decisions.iter().any(|d| d.route.is_some()) {
            w.section(28, |w| {
                w.list(&s.decisions, |w, d| {
                    w.opt(d.route.as_deref(), |w, r| {
                        for text in [r.offer, r.projection, r.transfer, r.continuation, r.refit] {
                            w.str(text);
                        }
                        w.u8(r.scale_eighths);
                        for n in [
                            r.reserve_us,
                            r.handoff_remaining_us,
                            r.handoff_evaluations,
                            r.handoff_trials,
                            r.handoff_spent_q48,
                        ] {
                            w.u64(n);
                        }
                        w.u32(r.restored_steps);
                        w.u32(r.computed_steps);
                        w.u8(r.suspended_pass);
                        w.u8(r.suspended_step);
                    });
                })
            });
        }
        if !s.admissions.is_empty() || s.omitted_admissions > 0 {
            w.section(27, |w| {
                w.u32(s.omitted_admissions);
                w.list(&s.admissions, |w, a| {
                    w.u64(a.seq);
                    for text in [a.work, a.channel, a.reason] {
                        w.str(text);
                    }
                    for x in [
                        a.start_us,
                        a.gate_us,
                        a.remaining_us,
                        a.frame_remaining_us,
                        a.evaluations,
                        a.eval_limit,
                        a.trials,
                        a.spent_q48,
                    ] {
                        w.u64(x);
                    }
                });
            });
        }
        if s.decisions.iter().any(|d| d.projection.is_some()) {
            w.section(26, |w| {
                w.list(&s.decisions, |w, d| {
                    w.opt(d.projection.as_deref(), |w, p| {
                        w.boolean(p.interior);
                        for n in [p.reused, p.fitted, p.shortlist, p.selected, p.tried] {
                            w.u8(n);
                        }
                        for key in [p.stage, p.outcome, p.reason] {
                            w.str(key);
                        }
                        for t in [
                            p.reserve_us,
                            p.start_us,
                            p.limit_us,
                            p.elapsed_us,
                            p.spill_us,
                        ] {
                            w.u64(t);
                        }
                        for pair in [p.evaluations, p.trials, p.spent_q48] {
                            for n in pair {
                                w.u64(n);
                            }
                        }
                    });
                })
            });
        }
        if s.decisions.iter().any(|d| d.join.is_some()) {
            // Parallel to decisions. Older archives omit these counters.
            w.section(15, |w| {
                w.list(&s.decisions, |w, d| {
                    w.opt(d.join.as_deref(), |w, j| {
                        for n in [
                            j.syntax_checked,
                            j.syntax_rejected,
                            j.legacy_unretained,
                            j.legacy_unverified,
                            j.supports_tested,
                            j.supports_pruned,
                            j.probes,
                        ] {
                            w.count(n);
                        }
                    });
                })
            });
        }
        // Keep the original schedule readable without nested variable
        // section lengths. Branch k is aligned to schedule decision k.
        if s.decisions.iter().any(|d| {
            d.metric.is_some()
                || d.failed_read
                    .as_ref()
                    .is_some_and(|f| f.input.metric.is_some())
        }) {
            w.section(11, |w| {
                w.list(&s.decisions, |w, d| {
                    w.opt(d.metric, WireWriter::metric_choice);
                    w.opt(
                        d.failed_read
                            .as_ref()
                            .and_then(|f| f.input.metric.as_deref()),
                        WireWriter::metric,
                    );
                })
            });
            if s.decisions.iter().any(|d| {
                d.failed_read
                    .as_ref()
                    .is_some_and(|f| f.input.metric.is_some())
            }) {
                w.section(14, |w| {
                    w.list(&s.decisions, |w, d| {
                        w.opt(
                            d.failed_read
                                .as_ref()
                                .and_then(|f| f.input.metric.as_deref()),
                            WireWriter::frames,
                        );
                    })
                });
            }
        }
        if s.decisions.iter().any(|d| d.chords.is_some()) {
            w.section(17, |w| {
                w.list(&s.decisions, |w, d| {
                    w.opt(d.chords.as_deref(), |w, r| {
                        w.count(r.size);
                        w.str(r.outcome);
                        w.u8(r.deep as u8);
                        w.f32(r.before);
                        w.opt(r.after, |w, x| w.f32(x));
                        for x in [
                            r.constrained,
                            r.chords,
                            r.groups,
                            r.reduced,
                            r.moved,
                            r.retained,
                        ] {
                            w.count(x);
                        }
                        for x in r.durations_us {
                            w.u64(x);
                        }
                        w.list(&r.patterns, |w, a| {
                            w.u8(a.width);
                            w.xy(a.address);
                            w.xy(a.center);
                            for x in a.basis {
                                w.f64(x);
                            }
                            w.f64(a.score);
                            w.count(usize::from(a.votes));
                        });
                    });
                })
            });
        }
        if let Some(e) = &s.cells {
            w.section(18, |w| {
                w.count(e.width);
                w.count(e.height);
                w.f64(e.r_px);
                for t in e.durations_us {
                    w.u64(t);
                }
                w.list(&e.coherence, |w, &x| w.f32(x));
                w.list(&e.sources, |w, a| {
                    w.xy(a.origin);
                    w.xy(a.u);
                    w.xy(a.v);
                    w.opt(a.finder_errors.as_ref(), |w, values| {
                        for &v in values {
                            w.u8(v);
                        }
                    });
                    w.opt(a.correlation.as_ref(), |w, &x| w.f32(x));
                    w.opt(a.stream_support.as_ref(), |w, &x| w.f32(x));
                    w.list(&a.parity_support, |w, &x| w.f32(x));
                    w.list(&a.input, |w, &x| w.f32(x));
                });
            });
        }
        if let Some(e) = &s.exposure {
            w.section(16, |w| {
                w.u8(e.accepted as u8);
                for x in [e.width, e.height, e.origin[0], e.origin[1], e.window] {
                    w.count(x);
                }
                w.xy(e.motion);
                w.f32(e.peak);
                w.f64(e.correlation);
                w.f64(e.violations);
                w.count(e.margin[0]);
                w.count(e.margin[1]);
                w.u32(e.divisor as u32);
                w.u32(e.center as u32);
                w.list(&e.taps, |w, &(x, y, c)| {
                    w.u32(x as u32);
                    w.u32(y as u32);
                    w.u32(c as u32);
                });
                w.count(e.coarse_rings);
                w.opt(e.native_rings.as_ref(), |w, &n| w.count(n));
                for value in e.durations_us {
                    w.u64(value);
                }
                w.bytes(&e.reduced);
                w.bytes(&e.plane);
            });
        }
        let Some(m) = s.manifold.as_ref() else { return };
        w.section(2, |w| {
            w.list(&m.pose_finders, |w, seed| {
                w.u8(seed.role);
                let f = &seed.observation;
                w.f64(f.center.x);
                w.f64(f.center.y);
                w.f64(f.size);
                w.f64(f.score);
                w.u8(f.polarity);
                w.list(&f.corners, |w, p| {
                    w.f64(p.x);
                    w.f64(p.y);
                });
            });
            w.list(&m.rings, |w, (role, rings)| {
                w.u8(*role);
                for &p in rings.iter().flatten() {
                    w.xy(p);
                }
            });
        });
        if let Some(fit) = &m.edge_fit {
            w.section(30, |w| {
                w.str(fit.channel);
                w.u8(fit.sampling as u8);
                for n in [fit.support, fit.edges, fit.steps, fit.before, fit.after] {
                    w.count(n);
                }
                w.f32_slice(&fit.initial_centers);
                w.f32_slice(&fit.initial_llr);
            });
        }
        if let Some(a) = &m.addresses {
            w.section(3, |w| w.addresses(a));
            if let Some(g) = &a.metric {
                w.section(12, |w| w.metric(g));
                w.section(13, |w| w.frames(g));
            }
            if let Some(r) = &a.revision {
                w.section(4, |w| w.revision(r));
            }
        }
        if let Some(chart) = &m.chart {
            if let Some(fit) = &chart.surface {
                w.section(5, |w| w.surface(fit));
                if let Some(c) = &fit.crease {
                    w.section(25, |w| w.crease(c, chart));
                }
            }
            if let Some(f) = &chart.facets {
                w.section(6, |w| {
                    w.bytes(&f.ids);
                    w.bytes(&f.seam);
                    w.bytes(&f.occluded);
                    w.list(&f.transforms, |w, h| {
                        for &v in h {
                            w.f64(v);
                        }
                    });
                });
            }
        }
        if let Some(window) = m.window {
            w.section(19, |w| {
                for n in window.plane.into_iter().chain(window.rect) {
                    w.count(n);
                }
                w.u8(window.stride);
                w.u8(u8::from(window.closed));
                w.u8(u8::from(window.inverted));
                w.opt(m.carrier.as_deref(), |w, e| {
                    for n in e.bins {
                        w.u32(n as u32);
                    }
                    w.f64(e.concentration);
                    w.count(e.patches);
                    w.count(e.passes);
                    for x in e.demodulation {
                        w.f64(x);
                    }
                    for n in e.address {
                        w.u32(n as u32);
                    }
                    for t in e.durations_us {
                        w.u64(t);
                    }
                    w.count(e.attempts);
                });
            });
        }
        if let Some(e) = &m.boundary {
            w.section(21, |w| {
                for n in e.plane.into_iter().chain(e.initial).chain(e.search) {
                    w.count(n);
                }
                w.f32(e.participation);
                for c in e.corners {
                    w.xy(c);
                }
                w.f64(e.angle);
                w.f64(e.strength);
                w.count(e.rotation);
                w.count(e.quiet);
                w.count(e.trials);
                w.f64(e.address_score);
                w.list(&e.controls, |w, v| {
                    for &x in v {
                        w.f64(x);
                    }
                });
                w.u8(u8::from(e.edge_refined));
                for x in e.module_to_plane {
                    w.f64(x);
                }
                for t in e.durations_us {
                    w.u64(t);
                }
            });
        }
        if let Some(a) = &m.aperture {
            if let Some(e) = &a.visibility {
                w.section(24, |w| {
                    w.list(&e.taps, |w, row| {
                        for &v in row {
                            w.f32(v);
                        }
                    });
                    w.bytes(&e.support);
                    w.f32_slice(&e.discrepancy);
                    w.u16(e.anchor);
                    for mask in e.erased {
                        w.u16(mask);
                    }
                    w.list(&e.exceptions, |w, x| {
                        w.count(x.block);
                        w.u16(x.module);
                        w.u8(x.wide);
                        w.u16(x.alternatives);
                        w.u8(x.reserve_bits);
                    });
                    w.opt(e.exchange.as_ref(), |w, x| {
                        w.f64(x.radius);
                        w.u64(x.sampling_us);
                        w.list(&x.conflicts, |w, c| {
                            w.count(c.block);
                            w.u8(c.prefix);
                            w.bytes(&c.syndrome);
                            w.bytes(&c.witness);
                            w.list(&c.candidates, |w, &i| w.u16(i));
                            w.list(&c.outside, |w, &i| w.u16(i));
                        });
                        w.list(&x.samples, |w, s| {
                            w.u16(s.module);
                            w.f32(s.previous);
                            w.u8(s.cost);
                            for v in s.taps {
                                w.f32(v);
                            }
                            w.opt(s.replacement.as_ref(), |w, &llr| w.f32(llr));
                        });
                        for n in [
                            x.changed_symbols,
                            x.changed_signs,
                            x.dirty_blocks,
                            x.rebuilt_bases,
                        ] {
                            w.count(n);
                        }
                    });
                });
            }

            if let Some(e) = &a.rail {
                w.section(23, |w| {
                    w.list(&e.taps, |w, t| {
                        for &x in t {
                            w.f32(x);
                        }
                    });
                    w.f32(e.scale);
                    w.f32(e.variance);
                    w.f32_slice(&e.energy);
                    w.f32_slice(&e.threshold);
                    w.u16(e.anchor);
                    for x in e.erased {
                        w.u16(x);
                    }
                });
            }
            if let Some(e) = &a.transfer {
                w.section(22, |w| {
                    w.list(&e.taps, |w, t| {
                        for &x in t {
                            w.f32(x);
                        }
                    });
                    w.list(&e.weights, |w, t| {
                        for &x in t {
                            w.f32(x);
                        }
                    });
                    w.f32(e.pedestal);
                    w.opt(e.sigma.as_ref(), |w, &s| w.f64(s));
                    w.list(&e.pilots, |w, &x| w.u16(x));
                    w.f64(e.fit_rms);
                    w.f32(e.damping);
                    w.count(e.iterations);
                    w.f64(e.residual);
                    w.f32_slice(&e.restored);
                });
            }
            // Do not send a synthetic zero phase to older readers. Section
            // 20 is self-contained. Older strict readers reject unknown tags.
            let samples = |w: &mut WireWriter<'_>| {
                w.f64(a.radius);
                w.list(&a.centers, |w, &xy| w.xy(xy));
                w.f32_slice(&a.luma);
                w.bytes(&a.costs);
                w.bytes(&a.thresholds);
                w.list(&a.admitted, |w, &cell| w.u16(cell));
                w.list(&a.changed, |w, &cell| w.u16(cell));
                for t in [
                    a.phase_us,
                    a.sampling_us,
                    a.regression_us,
                    a.verification_us,
                ] {
                    w.u64(t);
                }
            };
            let source = |w: &mut WireWriter<'_>, plane: &OpticalPlane| {
                w.count(plane.width);
                w.count(plane.height);
                for v in plane.chart_to_plane {
                    w.f64(v);
                }
            };
            let fills = |w: &mut WireWriter<'_>| {
                w.list(&a.filled, |w, &(cell, dark)| {
                    w.u16(cell);
                    w.u8(u8::from(dark));
                })
            };
            if let Some(profile) = &a.response {
                w.section(20, |w| {
                    w.str(profile.model);
                    for x in profile.levels {
                        w.f32(x);
                    }
                    w.list(&profile.tails, |w, &[a, b]| {
                        w.f32(a);
                        w.f32(b);
                    });
                    w.f32_slice(&profile.residual);
                    w.opt(profile.format.as_ref(), |w, &([x, y], r)| {
                        w.u8(x);
                        w.u8(y);
                        w.u8(r);
                    });
                    w.opt(a.source.as_ref(), source);
                    fills(w);
                    samples(w);
                });
            } else {
                if let Some(plane) = &a.source {
                    w.section(9, |w| source(w, plane));
                }
                if !a.filled.is_empty() {
                    w.section(10, fills);
                }
                w.section(8, |w| {
                    w.count(a.boundaries);
                    w.f64(a.condition);
                    for v in a.phase_rms {
                        w.f64(v);
                    }
                    for v in a.tangent {
                        w.f64(v);
                    }
                    samples(w);
                });
                if let Some(f) = a.ordered_format {
                    w.section(31, |w| {
                        w.u8(f.distances[0]);
                        w.u8(f.distances[1]);
                        w.u8(f.reserve_bits);
                        w.u16(f.anchor);
                        w.u16(f.erased[0]);
                        w.u16(f.erased[1]);
                    });
                }
            }
        }
        if let Some(t) = &m.temporal {
            w.section(7, |w| {
                for n in [t.conditional_gain, t.remaining, t.overlap, t.paths] {
                    w.count(n);
                }
                w.u64(t.elapsed_us);
                w.bytes(&t.source);
                w.list(&t.frames, |w, f| {
                    w.u64(f.id);
                    w.u16(f.geometry);
                    w.f32_slice(&f.centers);
                });
            });
        }
    });
}
impl WireWriter<'_> {
    fn block(&mut self, write: impl FnOnce(&mut Self)) {
        let mark = self.buf.len();
        self.u32(0);
        write(self);
        let n = (self.buf.len() - mark - 4) as u32;
        self.buf[mark..mark + 4].copy_from_slice(&n.to_le_bytes());
    }
    fn section(&mut self, tag: u8, write: impl FnOnce(&mut Self)) {
        self.u8(tag);
        self.block(write);
    }
    fn boolean(&mut self, v: bool) {
        self.u8(v.into());
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn count(&mut self, v: usize) {
        self.u32(v.min(u32::MAX as usize) as u32);
    }
    fn list<T>(&mut self, xs: &[T], write: impl Fn(&mut Self, &T)) {
        self.count(xs.len());
        for x in xs {
            write(self, x);
        }
    }
    fn opt<T>(&mut self, x: Option<T>, write: impl FnOnce(&mut Self, T)) {
        self.boolean(x.is_some());
        if let Some(v) = x {
            write(self, v);
        }
    }
    fn xy(&mut self, [x, y]: [f64; 2]) {
        self.f64(x);
        self.f64(y);
    }
    fn address(&mut self, [u, v]: [i32; 2]) {
        self.u32(u as u32);
        self.u32(v as u32);
    }
    fn registration(&mut self, r: FrameRegistration) {
        self.u16(r.from_size);
        self.u16(r.size);
        self.u8(r.turns);
        self.address(r.start);
        for v in [r.from_score, r.predicted, r.coverage] {
            self.f32(v);
        }
        self.opt(r.measured, Self::f32);
        self.boolean(r.reused);
    }
    fn cursor(&mut self, c: ChartCursor) {
        self.str(c.proposal);
        self.u8(c.calls);
        self.u32(c.queue);
        for i in c.cut_steps {
            self.u32(i);
        }
        self.u8(c.cut_axis);
        self.u64(c.demand as u64);
        self.u64(c.sent as u64);
    }
    fn metric(&mut self, g: &MetricGeometry) {
        self.boolean(g.inherited);
        self.list(&g.sites, |w, p| {
            w.xy(p.before);
            w.xy(p.after);
            for v in p.phase {
                w.f32(v);
            }
            for v in p.concentration_sq {
                w.f32(v);
            }
            for v in p.measured {
                w.boolean(v);
            }
        });
    }
    fn frames(&mut self, g: &MetricGeometry) {
        self.str(g.method);
        for a in g.basis {
            self.f64(a);
        }
        self.list(&g.sites, |w, p| {
            for m in [p.pilot, p.prior, p.fitted] {
                for x in m {
                    w.f64(x);
                }
            }
        });
    }
    fn metric_choice(&mut self, m: MetricDecision) {
        self.str(m.outcome);
        for v in [
            m.prior_edges,
            m.prior_conflicts,
            m.measured_edges,
            m.measured_conflicts,
            m.peaks,
        ] {
            self.u32(v);
        }
        self.u64(m.cost_us);
        self.boolean(m.used);
        self.boolean(m.alternative);
        self.estimate(m.forecast);
    }
    fn estimate(&mut self, e: Option<DecisionEstimate>) {
        self.opt(e, |w, a| {
            for v in [
                a.correct_by_deadline_bp,
                a.complete_by_deadline_bp,
                a.time_fraction_bp,
                a.parents,
            ] {
                w.u16(v);
            }
        });
    }
    fn decision(&mut self, d: &DecisionRecord) {
        for v in [
            d.phase,
            d.view,
            d.requested,
            d.conditioned,
            d.peer,
            d.selected,
        ] {
            self.str(v);
        }
        self.u8(d.status as u8);
        self.boolean(d.resumed);
        for x in [
            d.start_us,
            d.remaining_us,
            d.prepare_us,
            d.sites_us,
            d.graph_us,
            d.solve_us,
            d.read_us,
            d.verify_us,
            d.elapsed_us,
            d.registration_us,
            d.revisit_remaining_us,
        ] {
            self.u64(x);
        }
        for e in [d.acquisition, d.addresses, d.revisit] {
            self.estimate(e);
        }
        for n in [d.previous_views, d.previous_probes, d.previous_graphs] {
            self.u8(n);
        }
        for v in [
            d.previous_support,
            d.previous_conflict,
            d.previous_origin_gap,
            d.support,
            d.origin_gap,
        ] {
            self.opt(v, Self::f32);
        }
        for v in [d.graph_size, d.edges, d.disagreements, d.components] {
            self.u32(v);
        }
        self.f32(d.pitch);
        self.f32(d.observed_fraction);
        for n in [d.attempted, d.reads, d.deep, d.aliases] {
            self.u16(n);
        }
        self.opt(d.registration, Self::registration);
        self.opt(d.entered, Self::cursor);
        self.opt(d.exited, Self::cursor);
        self.u16(d.no_hit_reads);
        self.opt(d.failed_read.as_deref(), |w, trial| {
            w.count(trial.size);
            w.boolean(trial.limited_on_return);
            w.addresses(&trial.input);
            w.opt(trial.input.revision.as_deref(), Self::revision);
        });
        self.opt(d.join.as_deref(), |w, j| {
            w.u64(j.elapsed_us);
            w.str(j.outcome);
            for v in [
                j.verified_payload,
                j.complete,
                j.clipped,
                j.budget_stop,
                j.ledger_stop,
            ] {
                w.boolean(v);
            }
            for v in [
                j.formats,
                j.combinations,
                j.key_bits,
                j.strict,
                j.collisions,
                j.exact,
                j.single,
                j.higher,
                j.checked,
                j.dropped,
                j.unverified,
                j.verified,
                j.work,
            ] {
                w.count(v);
            }
        });
    }
    fn addresses(&mut self, a: &AddressEvidence) {
        for b in [a.anchor_frame, a.sparse, a.resumed, a.interrupted] {
            self.boolean(b);
        }
        for x in a.comparison {
            self.opt(x, Self::f32);
        }
        self.u32(a.common_tests);
        for v in [a.comparison_us, a.read_us, a.verify_us] {
            self.u64(v);
        }
        self.opt(a.registration, Self::registration);
        self.list(&a.shifts, |w, &(component, offset, support)| {
            w.count(component);
            w.address(offset);
            w.count(support);
        });
        self.list(&a.corners, |w, c| {
            w.count(c.vertex);
            w.count(c.component);
            w.address(c.physical);
            w.xy(c.source);
        });
        self.list(&a.stencils, |w, s| {
            w.u8(s.count);
            for &v in s.vertices.iter().take(usize::from(s.count)) {
                w.u16(v);
            }
        });
    }
    fn revision(&mut self, r: &RevisionEvidence) {
        self.u8(r.mask);
        self.u8(r.ec_level);
        for v in [r.same_as_winner, r.layout_rebuilt, r.levels_changed] {
            self.boolean(v);
        }
        for v in [
            r.before_conflicts,
            r.after_conflicts,
            r.changed_signs,
            r.changed_symbols,
            r.changed_erasures,
            r.updated_blocks,
            r.rebuilt_bases,
            r.moved,
            r.affected_llr,
            r.total,
        ] {
            self.count(v);
        }
        for n in [
            r.parser_end,
            r.parser_dimension,
            r.before_nullity,
            r.after_nullity,
        ] {
            self.opt(n, Self::count);
        }
        self.u64(r.elapsed_us);
        self.list(&r.independent_probes, |w, &v| w.u16(v));
        self.opt(r.alignment.as_ref(), |w, a| {
            w.u16(a.module);
            w.xy(a.xy);
            w.f64(a.response);
            w.u16(a.span);
        });
        self.list(&r.rows, |w, row| {
            w.u16(row.block);
            w.bytes(&row.syndrome);
            w.bytes(&row.lambda);
            w.list(&row.support, |w, &(symbol, mask, bit, module)| {
                w.u16(symbol);
                w.u8(mask);
                w.u16(bit);
                w.u16(module);
            });
        });
        self.list(&r.sites, |w, s| {
            w.u16(s.module);
            w.boolean(s.moved);
            w.xy(s.before_xy);
            w.xy(s.after_xy);
            for taps in [s.before_support, s.after_support] {
                w.opt(taps, |w, [a, b]| {
                    w.xy(a);
                    w.xy(b);
                });
            }
            for val in [s.before_luma, s.after_luma] {
                w.opt(val, Self::f32);
            }
            w.f32(s.before_llr);
            w.f32(s.after_llr);
            w.u8(s.suspected as u8);
        });
    }
    fn crease_map(&mut self, map: &CreaseMap) {
        for list in [&map.lines, &map.terms] {
            self.list(list, |w, v| {
                for &x in v {
                    w.f64(x);
                }
            });
        }
    }
    fn crease(&mut self, c: &CreaseFit, chart: &ChartEvidence) {
        self.boolean(c.transferred);
        self.boolean(c.interior);
        for n in [chart.cycle_rank, chart.geometry_dof, chart.observation_rank] {
            self.count(n);
        }
        self.crease_map(&c.initial);
        self.opt(c.pins.as_ref(), |w, p| {
            for center in p.centers {
                w.xy(center);
            }
            w.crease_map(&p.proposed);
            w.f64(p.original_score);
            w.f64(p.proposed_score);
            w.count(p.compared_steps);
            w.boolean(p.selected);
        });
        for map in [&c.seed, &c.proposal, &c.fitted] {
            self.crease_map(map);
        }
        self.list(&c.edges, |w, t| {
            for &n in t {
                w.count(n);
            }
        });
        self.list(&c.taps, |w, a| {
            w.xy(a.sensor);
            w.f32(a.luma);
        });
        self.f64(c.seed_score);
        self.opt(c.sibling_score, Self::f64);
        self.f32(c.target_score);
        self.f32(c.rank_score);
        for n in [
            c.trials,
            c.shortlist,
            c.selected_index,
            c.interior_steps,
            c.final_steps,
        ] {
            self.count(n);
        }
        for cost in [c.fit_us, c.search_us, c.refine_us] {
            self.u64(cost);
        }
    }
    fn surface(&mut self, f: &SurfaceFitEvidence) {
        self.list(&f.incidence, |w, &p| w.xy(p));
        self.list(&f.incidence_edges, |w, e| w.list(e, |w, &i| w.count(i)));
        self.f64(f.max_incidence_change);
        for v in [
            f.log_scale_defect,
            f.closure_defect,
            f.max_condition,
            f.max_relative_defect,
        ] {
            self.opt(v, Self::f64);
        }
        for n in [
            f.inner_iterations,
            f.corner_steps,
            f.phase_steps,
            f.invisible,
            f.invalid_cells,
            f.supported_contacts,
            f.untested_contacts,
        ] {
            self.count(n);
        }
        self.boolean(f.overlap_erased);
        self.f64(f.initial_rms);
        self.f64(f.fitted_rms);
    }
}
