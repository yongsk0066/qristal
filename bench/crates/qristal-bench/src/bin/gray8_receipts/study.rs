//! Out-of-band study files. Serialization occurs after the timed call.
//! This deliberately does not extend the Android wire or send any samples.
use qristal_trace::DecodeTraceSnapshot;
use qristal_vision::study::{Account, Evidence, Frame, Sample, Settings};
use qristal_vision::{LatticePolicy, VisionEngine};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

pub struct Driver {
    settings: Settings,
    output: Option<BufWriter<File>>,
    samples: Option<PathBuf>,
}

impl Driver {
    pub fn new() -> Self {
        let dir = std::env::var_os("QRISTAL_STUDY_DIR").map(PathBuf::from);
        let output = dir.as_ref().map(|root| {
            fs::create_dir(root).expect("QRISTAL_STUDY_DIR must be new");
            BufWriter::new(File::create_new(root.join("observations.tsv")).unwrap())
        });
        use qristal_vision::study::Window;
        let window = std::env::var("QRISTAL_PAIR_WINDOW")
            .ok()
            .map(|w| match w.as_str() {
                "original" => Window::Original,
                "symmetric" => Window::Symmetric,
                "enclosing" => Window::Enclosing,
                _ => panic!("expected original, symmetric or enclosing"),
            });
        use qristal_vision::study::Pairs;
        let pairs = match std::env::var("QRISTAL_PAIR_ORDER").as_deref() {
            Err(_) if window.is_none() => Pairs::Disabled,
            Ok("after-native") | Err(_) => Pairs::AfterNative,
            Ok("compete") => Pairs::Compete,
            Ok("native-only") => Pairs::NativeOnly,
            Ok("marginal") => Pairs::Marginal,
            _ => panic!("expected after-native, native-only, marginal or compete"),
        };
        let audit_direct = match std::env::var("QRISTAL_REGISTRATION").as_deref() {
            Ok("shadow") => true,
            Err(_) | Ok("off") => false,
            _ => panic!("expected shadow or off"),
        };
        use qristal_vision::study::AlignmentOrder as Order;
        let alignment = match std::env::var("QRISTAL_ALIGNMENT").as_deref() {
            Err(_) | Ok("current") => Order::Current,
            Ok("skip") => Order::Skip,
            Ok("price") => Order::Price,
            Ok("coverage") => Order::Coverage,
            Ok("rank") => Order::Rank,
            Ok("binary") => Order::Binary,
            Ok("symbol") => Order::Symbol,
            Ok("mixed") => Order::Mixed,
            Ok("optical") => Order::Optical,
            Ok("translation") => Order::Translation,
            Ok("area") => Order::Area,
            Ok(value) if value.starts_with("site-") => {
                let index = &value["site-".len()..];
                assert!(
                    index.bytes().all(|c| c.is_ascii_digit()),
                    "invalid site index"
                );
                Order::Site(index.parse().expect("missing or overflowing site index"))
            }
            _ => panic!("invalid alignment order"),
        };
        use qristal_vision::study::RailOrder;
        let rail = match std::env::var("QRISTAL_RAIL").as_deref() {
            Err(_) if cfg!(feature = "rail-observation") => RailOrder::AfterMotion,
            Err(_) | Ok("off") => RailOrder::Off,
            Ok("before") => RailOrder::BeforeMotion,
            Ok("after") => RailOrder::AfterMotion,
            _ => panic!("expected off, before or after"),
        };
        let settings = Settings {
            rail,
            record: output.is_some(),
            audit_direct,
            pairs,
            alignment,
            share: std::env::var("QRISTAL_PAIR_SHARE").as_deref() == Ok("1"),
            pair_window: window.unwrap_or_default(),
        };
        let samples = dir.filter(|_| std::env::var_os("QRISTAL_STUDY_SAMPLES").is_some());
        Self {
            settings,
            output,
            samples,
        }
    }
    pub fn enabled(&self) -> bool {
        self.settings.record
    }
    pub fn reader(&self, policy: LatticePolicy) -> VisionEngine {
        let Settings { pairs, rail, .. } = self.settings;
        // Uninstrumented policy runs use the same reader as the AAR. No
        // recorder or diagnostic-only search is brought up implicitly.
        if self.settings
            == (Settings {
                pairs,
                rail,
                ..Default::default()
            })
        {
            VisionEngine::with_observation_plan(
                policy,
                qristal_vision::ObservationPlan { pairs, rail },
            )
        } else {
            VisionEngine::with_study(policy, self.settings)
        }
    }
    pub fn emit(
        &mut self,
        key: &str,
        index: usize,
        frame: Option<Frame>,
        trace: &DecodeTraceSnapshot,
        elapsed: u128,
    ) {
        let (Some(out), Some(frame)) = (&mut self.output, frame) else {
            return;
        };
        let n = frame.events.len();
        let a = frame.end.unwrap_or_default();
        let omitted = [
            trace.omitted_admissions,
            trace.omitted_intervals,
            trace.omitted_decisions,
            trace.omitted_handoffs,
        ];
        writeln!(
            out,
            "F\t{key}\t{index}\t{}\t{n}\t{}\t{}\t{}\t{}\t{}\t{elapsed}\t{}\t{}\t{}\t{}\t{}",
            frame.generation,
            frame.omitted,
            frame.first_omitted.map_or(-1, |i| i as i64),
            frame.dynamic_bytes,
            u8::from(frame.end.is_some()),
            stamp(a),
            omitted[0],
            omitted[1],
            omitted[2],
            omitted[3],
            trace.winning_channel
        )
        .unwrap();
        for (i, event) in frame.events.iter().enumerate() {
            let prefix = format!(
                "{key}\t{i}\t{}\t{}",
                event.seq.map_or_else(|| "-".to_string(), |v| v.to_string()),
                stamp(event.account)
            );
            let sample = |s: &Sample| describe(self.samples.as_ref(), index, i, s);
            match &event.evidence {
                Evidence::Started {
                    work,
                    channel,
                    rings,
                } => writeln!(
                    out,
                    "S\t{prefix}\t{work}\t{channel}\t{}\t{:?}",
                    rings.quads, rings.centers
                ),
                Evidence::Ended {
                    outcome,
                    continuation,
                } => writeln!(out, "E\t{prefix}\t{outcome}\t{continuation}"),
                Evidence::Bound { rings } => {
                    writeln!(out, "B\t{prefix}\t{}\t{:?}", rings.quads, rings.centers)
                }
                Evidence::Detector {
                    id,
                    source,
                    kept,
                    bytes,
                    extent,
                    scale,
                    sites,
                } => writeln!(
                    out,
                    "D\t{prefix}\t{id}\t{source:?}\t{kept}\t{bytes}\t{extent:?}\t{scale}\t{sites}"
                ),
                Evidence::Parent {
                    graph,
                    sample: s,
                    layout,
                    support,
                    corner_support,
                    influence,
                    blocks,
                } => {
                    if let Some(dir) = self.samples.as_ref() {
                        fs::write(
                            dir.join(format!("{index:06}.{i:04}.support")),
                            corner_support,
                        )
                        .unwrap();
                        fs::write(dir.join(format!("{index:06}.{i:04}.influence")), influence)
                            .unwrap();
                    }
                    writeln!(
                        out,
                        "U\t{prefix}\t{graph}\t{}\t{layout:?}\t{support:?}\t{blocks:?}",
                        sample(s)
                    )
                }
                Evidence::Reread { graph, phase } => writeln!(out, "W\t{prefix}\t{graph}\t{phase}"),
                Evidence::Ordered(o) => {
                    if let Some(dir) = self.samples.as_ref() {
                        fs::write(dir.join(format!("{index:06}.{i:04}.order")), &o.costs).unwrap();
                    }
                    writeln!(
                        out,
                        "O\t{prefix}\t{}\t{}\t{:?}\t{}\t{}\t{}\t{:?}\t{:?}\t{:?}\t{}",
                        o.graph,
                        sample(&o.sample),
                        o.placement,
                        u8::from(o.dark),
                        o.outcome,
                        super::crc_bytes(o.costs.iter().copied()),
                        o.thresholds,
                        o.admitted,
                        o.changed,
                        o.verify_us
                    )
                }
                Evidence::Choice(c) => writeln!(
                    out,
                    "Q\t{prefix}\t{}\t{:?}\t{:?}\t{:?}\t{}\t{}\t{:?}",
                    c.graph, c.policy, c.original, c.selected, c.outcome, c.pricing_us, c.offers
                ),
                Evidence::Proposed { graph, alignment } => {
                    writeln!(out, "P\t{prefix}\t{graph}\t{alignment:?}")
                }
                Evidence::Patch(p) => {
                    let mask: Vec<u8> = p
                        .cells
                        .iter()
                        .map(|c| {
                            u8::from(c.moved)
                                | u8::from(c.raw) << 1
                                | u8::from(c.nearest) << 2
                                | u8::from(c.llr) << 3
                                | u8::from(c.sign) << 4
                                | u8::from(c.weak) << 5
                        })
                        .collect();
                    if let Some(dir) = self.samples.as_ref() {
                        fs::write(dir.join(format!("{index:06}.{i:04}.effects")), &mask).unwrap();
                    }
                    if let (Some(dir), Some(llr)) = (self.samples.as_ref(), &p.global_llr) {
                        let bytes = llr.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
                        fs::write(dir.join(format!("{index:06}.{i:04}.global-llr")), bytes)
                            .unwrap();
                    }
                    let counts = [1, 2, 4, 8, 16, 32]
                        .map(|flag| mask.iter().filter(|&&v| v & flag != 0).count());
                    let remote = mask.iter().filter(|&&v| v & 9 == 8).count();
                    writeln!(
                        out,
                        "V\t{prefix}\t{}\t{}\t{:?}\t{:?}\t{}\t{counts:?}\t{remote}\t{:?}\t{:?}\t{}",
                        p.graph,
                        sample(&p.sample),
                        p.layout,
                        p.levels,
                        p.invalidated,
                        p.revisions,
                        p.verified,
                        p.verify_us
                    )
                }
                Evidence::Rebound {
                    outcome,
                    changed,
                    sample: s,
                } => writeln!(
                    out,
                    "A\t{prefix}\t{outcome}\t{changed}\t{}",
                    s.as_ref().map_or_else(String::new, sample)
                ),
                Evidence::RejectedFit { reason, sample: s } => {
                    writeln!(out, "J\t{prefix}\t{reason}\t{}", sample(s))
                }
                Evidence::Read { channel, sample: s } => {
                    writeln!(out, "M\t{prefix}\t{channel}\t{}", sample(s))
                }
                Evidence::FitInput {
                    inverted,
                    template,
                    residual,
                    support,
                } => {
                    if let Some(dir) = &self.samples {
                        fs::write(dir.join(format!("{index:06}.{i:04}.template")), template)
                            .unwrap();
                    }
                    writeln!(
                        out,
                        "L\t{prefix}\t{}\t{}\t{}\t{residual}\t{}",
                        u8::from(*inverted),
                        template.len(),
                        super::crc_bytes(template.iter().copied()),
                        support.map_or_else(|| "-".to_owned(), |count| count.to_string()),
                    )
                }
                Evidence::StoppedFit { stop, alternate } => writeln!(
                    out,
                    "Y\t{prefix}\t{stop:?}\t{}",
                    if *alternate { "try-alternate" } else { "stop" },
                ),
                Evidence::Registration { outcome, fit } => writeln!(
                    out,
                    "R\t{prefix}\t{outcome}\t{}",
                    fit.as_ref().map_or_else(String::new, sample)
                ),
            }
            .unwrap();
        }
        for (i, d) in trace.decisions.iter().enumerate() {
            writeln!(
                out,
                "G\t{key}\t{i}\t{:?}\t{:?}\t{:?}\t{:?}",
                d.step, d.entered, d.exited, d.status
            )
            .unwrap();
        }
    }
}

fn stamp(a: Account) -> String {
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}",
        a.elapsed_us,
        a.limit_us,
        a.evaluations,
        a.trials,
        a.spent_q48,
        u8::from(a.cancelled)
    )
}

fn describe(dir: Option<&PathBuf>, index: usize, event: usize, s: &Sample) -> String {
    let xy: Vec<_> = s
        .centers
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let llr: Vec<_> = s.llr.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut taps = String::from("-");
    if let Some(t) = &s.taps {
        let raw = t
            .raw
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let nearest = t
            .nearest
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        taps = super::crc_bytes(raw.iter().copied()).to_string();
        if !nearest.is_empty() {
            taps.push_str(&format!(":{}", super::crc_bytes(nearest.iter().copied())));
        }
        if let Some(root) = dir {
            for (name, v) in [("raw", &raw), ("nearest", &nearest)] {
                if !v.is_empty() {
                    fs::write(root.join(format!("{index:06}.{event:04}.{name}")), v).unwrap();
                }
            }
        }
    }
    if let Some(root) = dir {
        for (name, v) in [("xy64", &xy), ("llr", &llr)] {
            fs::write(root.join(format!("{index:06}.{event:04}.{name}")), v).unwrap();
        }
    }
    format!(
        "{:?}\t{}\t{}\t{:?}\t{}\t{}\t{taps}",
        s.source,
        s.size,
        s.centers.len(),
        s.layout,
        super::crc_bytes(xy),
        super::crc_bytes(llr)
    )
}
