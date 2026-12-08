//! CLI entry point for `qristal-bench`:
//! - `stream-rgba`: zero-temp-file binary `QRB2` `RGBA8` streaming evaluator over stdin -> NDJSON stdout
//! - `ablation`: runs the 28-scene pure-Rust Theoretical Ablation Suite (`Axes 22..25`) in-process
//! - `grade`: grades multi-engine observations against a scenario manifest with completeness & FPR ratchets

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::process;
use std::time::Instant;

use qristal_bench::json::{parse_json, write_escaped_str, JsonValue};
use qristal_bench::{
    check_ratchet, grade_engine, normalize_payload, GroundTruth, ItemObservation, ManifestItem,
    PredictedSymbol, Quad2f,
};
use qristal_hal::{BudgetPolicy, ImageView, NativeWorkStealingPool, SequentialPool, StdClock};
use qristal_sim::build_theoretical_ablation_suite;
use qristal_trace::NullTraceSink;
use qristal_vision::{with_thread_pde_config, DecodeConfig, PdeRegularizerConfig, VisionEngine};

fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn build_decode_config(deadline_ms: u64, max_symbols: usize) -> DecodeConfig {
    let ms = max_symbols.max(1);
    DecodeConfig {
        budget: BudgetPolicy::from_deadline_ms(deadline_ms, ms),
        max_symbols: ms,
        allow_landmark_fast_path: true,
    }
}

fn run_stream_rgba(args: &[String]) -> Result<(), String> {
    let mut deadline_ms = 0u64;
    let mut threads: Option<usize> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--deadline-ms" => {
                i += 1;
                deadline_ms = args
                    .get(i)
                    .ok_or("missing value for --deadline-ms")?
                    .parse::<u64>()
                    .map_err(|e| e.to_string())?;
            }
            "--threads" => {
                i += 1;
                threads = Some(
                    args.get(i)
                        .ok_or("missing value for --threads")?
                        .parse::<usize>()
                        .map_err(|e| e.to_string())?,
                );
            }
            other => return Err(format!("unknown stream-rgba flag: {other}")),
        }
        i += 1;
    }

    let pool = match threads {
        Some(n) if n > 0 => NativeWorkStealingPool { threads: n },
        _ => NativeWorkStealingPool::default(),
    };
    let seq_pool = SequentialPool;
    let clock = StdClock::new();
    let mut engine = VisionEngine::new();
    let mut iso_engine = VisionEngine::new();

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, stdin.lock());
    let mut writer = BufWriter::with_capacity(256 * 1024, stdout.lock());

    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .map_err(|e| format!("failed reading QRB2 header: {e}"))?;
    if &magic != b"QRB2" {
        return Err(format!("invalid stream magic: {magic:?} (expected QRB2)"));
    }

    let mut rgba_buf: Vec<u8> = Vec::new();
    let mut id_buf: Vec<u8> = Vec::new();

    loop {
        let tag = match read_u8(&mut reader) {
            Ok(t) => t,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("stream tag read error: {e}")),
        };
        if tag == 0 {
            break;
        }
        if tag != 1 {
            return Err(format!("unexpected frame tag: {tag}"));
        }

        let id_len = read_u32(&mut reader).map_err(|e| e.to_string())? as usize;
        id_buf.resize(id_len, 0);
        reader
            .read_exact(&mut id_buf)
            .map_err(|e| format!("id read error: {e}"))?;
        let id = std::str::from_utf8(&id_buf).map_err(|e| e.to_string())?;

        let width = read_u32(&mut reader).map_err(|e| e.to_string())? as usize;
        let height = read_u32(&mut reader).map_err(|e| e.to_string())? as usize;
        let max_symbols = read_u32(&mut reader).map_err(|e| e.to_string())? as usize;
        let measure_isolated = read_u8(&mut reader).map_err(|e| e.to_string())? != 0;
        let rgba_len = read_u32(&mut reader).map_err(|e| e.to_string())? as usize;
        if rgba_len != width * height * 4 {
            return Err(format!(
                "RGBA8 length mismatch for {id}: got {rgba_len}, expected {}",
                width * height * 4
            ));
        }
        rgba_buf.resize(rgba_len, 0);
        reader
            .read_exact(&mut rgba_buf)
            .map_err(|e| format!("rgba payload read error for {id}: {e}"))?;

        let view = ImageView::rgba8(&rgba_buf, width, height)
            .ok_or_else(|| format!("invalid ImageView::rgba8 for {id} ({width}x{height})"))?;
        let cfg = build_decode_config(deadline_ms, max_symbols);

        let t0 = Instant::now();
        let mut sink = NullTraceSink;
        let res = engine.decode_with_pool_and_trace(view, &cfg, &clock, &pool, &mut sink);
        let throughput_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let isolated_ms = if measure_isolated {
            let mut runs = [0.0f64; 3];
            for slot in &mut runs {
                let ts = Instant::now();
                let mut iso_sink = NullTraceSink;
                let _ = iso_engine.decode_with_pool_and_trace(
                    view,
                    &cfg,
                    &clock,
                    &seq_pool,
                    &mut iso_sink,
                );
                *slot = ts.elapsed().as_secs_f64() * 1000.0;
            }
            runs.sort_by(|a, b| a.total_cmp(b));
            Some(runs[1])
        } else {
            None
        };

        // Stream NDJSON result line immediately
        let mut line = String::with_capacity(256);
        line.push_str("{\"id\":");
        write_escaped_str(&mut line, id);
        line.push_str(&format!(
            ",\"ms\":{throughput_ms:.4},\"evaluations\":{},\"isolatedMs\":",
            res.hypothesis_evaluations
        ));
        if let Some(iso) = isolated_ms {
            line.push_str(&format!("{iso:.4}"));
        } else {
            line.push_str("null");
        }
        line.push_str(",\"symbols\":[");
        for (si, sym) in res.symbols.iter().enumerate() {
            if si > 0 {
                line.push(',');
            }
            line.push_str("{\"text\":");
            write_escaped_str(&mut line, &sym.payload.text);
            line.push_str(",\"channel\":");
            write_escaped_str(&mut line, sym.channel);
            line.push_str(&format!(
                ",\"corners\":[[{:.3},{:.3}],[{:.3},{:.3}],[{:.3},{:.3}],[{:.3},{:.3}]]}}",
                sym.corners[0].x,
                sym.corners[0].y,
                sym.corners[1].x,
                sym.corners[1].y,
                sym.corners[2].x,
                sym.corners[2].y,
                sym.corners[3].x,
                sym.corners[3].y,
            ));
        }
        line.push_str("]}\n");
        writer
            .write_all(line.as_bytes())
            .map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
    }

    Ok(())
}

fn run_ablation(args: &[String]) -> Result<(), String> {
    let mut out_path: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).ok_or("missing --out path")?.clone());
            }
            other => return Err(format!("unknown ablation flag: {other}")),
        }
        i += 1;
    }

    let scenes = build_theoretical_ablation_suite();
    let pool = NativeWorkStealingPool::default();
    let clock = StdClock::new();
    let mut engine = VisionEngine::new();

    let profiles: &[(&str, u64)] = &[("offline", 0), ("realtime_42ms", 42), ("realtime_16ms", 16)];
    let mut profile_reports = BTreeMap::new();

    for &(profile_name, deadline_ms) in profiles {
        let cfg = build_decode_config(deadline_ms, 1);
        let mut axis_counts: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        let mut total_hits = 0usize;
        let mut total_ms = 0.0f64;
        let mut scene_rows = Vec::with_capacity(scenes.len());

        for sc in &scenes {
            let view = ImageView::rgba8(&sc.rgba, sc.width, sc.height)
                .ok_or_else(|| format!("invalid ablation RGBA8 for {}", sc.id))?;
            let t0 = Instant::now();
            let mut sink = NullTraceSink;
            let res = engine.decode_with_pool_and_trace(view, &cfg, &clock, &pool, &mut sink);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            total_ms += ms;

            let hit = res.symbols.iter().any(|s| {
                normalize_payload(&s.payload.text) == normalize_payload(&sc.expected_payload)
            });
            let misdecode = !res.symbols.is_empty() && !hit;
            if misdecode {
                return Err(format!(
                    "CRITICAL: ablation misdecode on {} under {profile_name}",
                    sc.id
                ));
            }
            let entry = axis_counts.entry(sc.axis).or_insert((0, 0));
            entry.1 += 1;
            if hit {
                entry.0 += 1;
                total_hits += 1;
            }

            let mut row = BTreeMap::new();
            row.insert("id".to_owned(), JsonValue::Str(sc.id.clone()));
            row.insert("axis".to_owned(), JsonValue::Str(sc.axis.to_owned()));
            row.insert("level".to_owned(), JsonValue::Number(sc.level as f64));
            row.insert("decoded".to_owned(), JsonValue::Bool(hit));
            row.insert("ms".to_owned(), JsonValue::Number(ms));
            scene_rows.push(JsonValue::Object(row));
        }

        eprintln!(
            "[qristal-bench ablation] {:14} -> {:2} / {:2} ({:5.1}%), mean {:.2} ms",
            profile_name,
            total_hits,
            scenes.len(),
            (total_hits as f64 / scenes.len() as f64) * 100.0,
            total_ms / (scenes.len() as f64)
        );
        for (ax, (h, tot)) in &axis_counts {
            eprintln!("   - {:36}: {} / {}", ax, h, tot);
        }

        let mut axes_json = BTreeMap::new();
        for (ax, (h, tot)) in axis_counts {
            let mut m = BTreeMap::new();
            m.insert("decoded".to_owned(), JsonValue::Number(h as f64));
            m.insert("total".to_owned(), JsonValue::Number(tot as f64));
            axes_json.insert(ax.to_owned(), JsonValue::Object(m));
        }

        let mut prof_obj = BTreeMap::new();
        prof_obj.insert("decoded".to_owned(), JsonValue::Number(total_hits as f64));
        prof_obj.insert("total".to_owned(), JsonValue::Number(scenes.len() as f64));
        prof_obj.insert(
            "meanMs".to_owned(),
            JsonValue::Number(total_ms / (scenes.len() as f64)),
        );
        prof_obj.insert("axes".to_owned(), JsonValue::Object(axes_json));
        prof_obj.insert("scenes".to_owned(), JsonValue::Array(scene_rows));
        profile_reports.insert(profile_name.to_owned(), JsonValue::Object(prof_obj));
    }

    let mut root = BTreeMap::new();
    root.insert("schemaVersion".to_owned(), JsonValue::Number(1.0));
    root.insert(
        "sceneCount".to_owned(),
        JsonValue::Number(scenes.len() as f64),
    );

    // Factorized 4-Way PDE Regularizer Ablation on Axis 22 (`Multi-Crease Origami`)
    // Separately measures: (1) v0.2 Cauchy + floor 0.08 + GS 1.0, (2) Geman-McClure only,
    // (3) Geman-McClure + floor 0.038, and (4) Full Geman-McClure + floor 0.038 + Damped SOR 1.26!
    let axis22_scenes: Vec<_> = scenes
        .iter()
        .filter(|s| s.axis == "axis22_multi_crease_origami")
        .collect();
    let pde_variants: &[(&str, PdeRegularizerConfig)] = &[
        (
            "A_v02_cauchy_floor008_gs100",
            PdeRegularizerConfig::v02_cauchy_gs(),
        ),
        (
            "B_geman_mcclure_only_floor008_gs100",
            PdeRegularizerConfig {
                use_geman_mcclure: true,
                min_edge_floor_ratio: 0.08,
                sor_omega: 1.0,
            },
        ),
        (
            "C_geman_mcclure_floor0032_gs100",
            PdeRegularizerConfig {
                use_geman_mcclure: true,
                min_edge_floor_ratio: 0.032,
                sor_omega: 1.0,
            },
        ),
        (
            "D_v03_geman_mcclure_floor0032_sor128",
            PdeRegularizerConfig::v03_unified(),
        ),
    ];
    let mut pde_factor_json = BTreeMap::new();
    let seq = SequentialPool;
    let off_cfg = build_decode_config(0, 1);

    // Also measure direct isolated `SurfaceFieldSolver` residual module bit errors across a
    // compound `C^0` tent-crease + `C^2` sinusoidal crumple deformation (`qr_size = 33`, `iters = 3`)
    // to isolate PDE regularizer & SOR convergence independent of upstream 3-finder pose capture!
    let measure_direct_pde_errors = |pcfg: PdeRegularizerConfig| -> usize {
        let qr_size = 33usize;
        let pitch = 8usize;
        let qz = 2usize;
        let side = (qr_size + qz * 2) * pitch;
        let offset = (qz * pitch) as f64;
        let ideal_bit = |r: usize, c: usize| -> bool {
            let in_tl = r < 7 && c < 7;
            let in_tr = r < 7 && c + 7 >= qr_size;
            let in_bl = r + 7 >= qr_size && c < 7;
            if in_tl || in_tr || in_bl {
                let lr = if in_bl { r - (qr_size - 7) } else { r };
                let lc = if in_tr { c - (qr_size - 7) } else { c };
                return lr == 0
                    || lr == 6
                    || lc == 0
                    || lc == 6
                    || ((2..=4).contains(&lr) && (2..=4).contains(&lc));
            }
            if (r < 8 && c < 8) || (r < 8 && c + 8 >= qr_size) || (r + 8 >= qr_size && c < 8) {
                return false;
            }
            if r == 6 {
                return c % 2 == 0;
            }
            if c == 6 {
                return r % 2 == 0;
            }
            ((r * 29 + c * 19 + (r ^ c) * 11) % 13) < 6
        };
        let mut warped_in = vec![245u8; side * side];
        for py in 0..side {
            let v_obs = (py as f64 + 0.5 - offset) / (pitch as f64);
            for px in 0..side {
                let u_obs = (px as f64 + 0.5 - offset) / (pitch as f64);
                let su = (u_obs / (qr_size as f64)).clamp(0.0, 1.0);
                let sv = (v_obs / (qr_size as f64)).clamp(0.0, 1.0);
                // Continuous C^0 dihedral tent ridge at u = 0.42 + C^2 crumple dome (`iters = 2`)
                let tent_ridge = if su < 0.42 {
                    su / 0.42
                } else {
                    (1.0 - su) / 0.58
                };
                let du = 1.18 * tent_ridge * (std::f64::consts::PI * sv).sin()
                    + 0.25
                        * (2.0 * std::f64::consts::PI * su).sin()
                        * (std::f64::consts::PI * sv).sin();
                let dv = -0.78 * tent_ridge * (std::f64::consts::PI * sv).sin();
                let u_true = u_obs - du;
                let v_true = v_obs - dv;
                if (0.0..(qr_size as f64)).contains(&u_true)
                    && (0.0..(qr_size as f64)).contains(&v_true)
                    && ideal_bit(v_true.floor() as usize, u_true.floor() as usize)
                {
                    warped_in[py * side + px] = 20;
                }
            }
        }
        let mut solver = qristal_vision::surface_field::SurfaceFieldSolver::default();
        solver.set_inv_hom(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        solver.pde_config = pcfg;
        let _ = solver.solve_and_warp(
            &warped_in,
            side,
            side,
            qr_size,
            side,
            offset,
            pitch as f64,
            false,
            2,
        );
        let mut errs = 0usize;
        for r in 0..qr_size {
            for c in 0..qr_size {
                let px = (offset + (c as f64 + 0.5) * (pitch as f64)).round() as usize;
                let py = (offset + (r as f64 + 0.5) * (pitch as f64)).round() as usize;
                if (solver.warped_gray[py * side + px] < 128) != ideal_bit(r, c) {
                    errs += 1;
                }
            }
        }
        errs
    };

    for &(label, pcfg) in pde_variants {
        let mut hits = 0usize;
        let mut sum_ms = 0.0f64;
        for sc in &axis22_scenes {
            let view = ImageView::rgba8(&sc.rgba, sc.width, sc.height).unwrap();
            let t0 = Instant::now();
            let hit = with_thread_pde_config(pcfg, || {
                let mut sink = NullTraceSink;
                let r = engine.decode_with_pool_and_trace(view, &off_cfg, &clock, &seq, &mut sink);
                r.symbols.iter().any(|s| {
                    normalize_payload(&s.payload.text) == normalize_payload(&sc.expected_payload)
                })
            });
            sum_ms += t0.elapsed().as_secs_f64() * 1000.0;
            if hit {
                hits += 1;
            }
        }
        let direct_errs = measure_direct_pde_errors(pcfg);
        eprintln!(
            "[qristal-bench pde-factor] {:38} -> axis22 {} / {} (mean {:.2} ms) | direct_pde_bit_errors = {}",
            label,
            hits,
            axis22_scenes.len(),
            sum_ms / (axis22_scenes.len().max(1) as f64),
            direct_errs
        );
        let mut m = BTreeMap::new();
        m.insert("decoded".to_owned(), JsonValue::Number(hits as f64));
        m.insert(
            "total".to_owned(),
            JsonValue::Number(axis22_scenes.len() as f64),
        );
        m.insert(
            "meanMs".to_owned(),
            JsonValue::Number(sum_ms / (axis22_scenes.len().max(1) as f64)),
        );
        m.insert(
            "directSolverCreaseCrumpleBitErrors".to_owned(),
            JsonValue::Number(direct_errs as f64),
        );
        pde_factor_json.insert(label.to_owned(), JsonValue::Object(m));
    }

    root.insert(
        "factorizedPdeAblation".to_owned(),
        JsonValue::Object(pde_factor_json),
    );
    root.insert("profiles".to_owned(), JsonValue::Object(profile_reports));
    let json_doc = JsonValue::Object(root).to_json_pretty();

    if let Some(path) = out_path {
        if let Some(parent) = std::path::Path::new(&path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        fs::write(&path, json_doc).map_err(|e| e.to_string())?;
    } else {
        print!("{json_doc}");
    }

    Ok(())
}

fn parse_quad_json(v: &JsonValue) -> Option<Quad2f> {
    let pts = v.as_array()?;
    if pts.len() != 4 {
        return None;
    }
    let mut q = [[0.0f64; 2]; 4];
    for (i, pt) in pts.iter().enumerate() {
        if let Some(arr) = pt.as_array() {
            if arr.len() >= 2 {
                q[i] = [arr[0].as_f64()?, arr[1].as_f64()?];
                continue;
            }
        }
        q[i] = [pt.get("x")?.as_f64()?, pt.get("y")?.as_f64()?];
    }
    Some(q)
}

fn run_grade(args: &[String]) -> Result<(), String> {
    let mut manifest_path: Option<String> = None;
    let mut inputs_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut ratchet_qristal_min: Option<usize> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                i += 1;
                manifest_path = Some(args.get(i).ok_or("missing --manifest")?.clone());
            }
            "--inputs" => {
                i += 1;
                inputs_path = Some(args.get(i).ok_or("missing --inputs")?.clone());
            }
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).ok_or("missing --out")?.clone());
            }
            "--ratchet-qristal-min" => {
                i += 1;
                ratchet_qristal_min = Some(
                    args.get(i)
                        .ok_or("missing --ratchet-qristal-min")?
                        .parse::<usize>()
                        .map_err(|e| e.to_string())?,
                );
            }
            other => return Err(format!("unknown grade flag: {other}")),
        }
        i += 1;
    }

    let manifest_raw = fs::read_to_string(manifest_path.ok_or("--manifest is required")?)
        .map_err(|e| e.to_string())?;
    let inputs_raw = fs::read_to_string(inputs_path.ok_or("--inputs is required")?)
        .map_err(|e| e.to_string())?;

    let manifest_val = parse_json(&manifest_raw)?;
    let manifest_arr = manifest_val
        .as_array()
        .ok_or("manifest root must be a JSON array")?;
    let mut manifest = Vec::with_capacity(manifest_arr.len());

    for item in manifest_arr {
        let id = item
            .get("id")
            .and_then(JsonValue::as_str)
            .ok_or("manifest item missing id")?
            .to_owned();
        let suite = item
            .get("suite")
            .and_then(JsonValue::as_str)
            .unwrap_or("unknown")
            .to_owned();
        let category = item
            .get("category")
            .and_then(JsonValue::as_str)
            .unwrap_or("default")
            .to_owned();
        let kind = item
            .get("kind")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("manifest item {id} missing kind"))?;

        let ground_truth = match kind {
            "negative_strict" => GroundTruth::NegativeStrictNonQr,
            "negative_qr_adjacent" => GroundTruth::NegativeQrAdjacent,
            "exact_payloads" => {
                let arr = item
                    .get("expectedPayloads")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| format!("item {id} missing expectedPayloads"))?;
                let payloads = arr
                    .iter()
                    .filter_map(JsonValue::as_str)
                    .map(ToOwned::to_owned)
                    .collect();
                GroundTruth::ExactPayloads(payloads)
            }
            "polygon_detection" => {
                let expected_count = item
                    .get("expectedCount")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0);
                let mut polys = Vec::new();
                if let Some(p_arr) = item.get("expectedPolygons").and_then(JsonValue::as_array) {
                    for pv in p_arr {
                        if let Some(q) = parse_quad_json(pv) {
                            polys.push(q);
                        }
                    }
                }
                GroundTruth::PolygonDetection {
                    expected_count,
                    expected_polygons: polys,
                }
            }
            other => return Err(format!("unknown manifest ground-truth kind: {other}")),
        };

        manifest.push(ManifestItem {
            id,
            suite,
            category,
            ground_truth,
        });
    }

    let inputs_val = parse_json(&inputs_raw)?;
    let engines_obj = inputs_val
        .get("engines")
        .and_then(JsonValue::as_object)
        .ok_or("inputs JSON must have top-level 'engines' object")?;

    let mut graded_engines = BTreeMap::new();
    let mut all_violations = Vec::new();

    for (engine_id, obs_val) in engines_obj {
        let obs_arr = obs_val
            .as_array()
            .ok_or_else(|| format!("engine {engine_id} observations must be array"))?;
        let mut observations = Vec::with_capacity(obs_arr.len());
        for row in obs_arr {
            let id = row
                .get("id")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| format!("engine {engine_id} row missing id"))?
                .to_owned();
            let throughput_ms = row.get("ms").and_then(JsonValue::as_f64).unwrap_or(0.0);
            let isolated_ms = row.get("isolatedMs").and_then(JsonValue::as_f64);
            let mut symbols = Vec::new();
            if let Some(sym_arr) = row.get("symbols").and_then(JsonValue::as_array) {
                for sv in sym_arr {
                    let text = sv
                        .get("text")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let corners = sv.get("corners").and_then(parse_quad_json);
                    symbols.push(PredictedSymbol { text, corners });
                }
            } else if let Some(txt_arr) = row.get("texts").and_then(JsonValue::as_array) {
                for tv in txt_arr {
                    if let Some(t) = tv.as_str() {
                        symbols.push(PredictedSymbol {
                            text: t.to_owned(),
                            corners: None,
                        });
                    }
                }
            }
            observations.push(ItemObservation {
                id,
                symbols,
                throughput_ms,
                isolated_ms,
            });
        }

        let report = grade_engine(engine_id, &manifest, &observations);
        if engine_id.starts_with("qristal") {
            let min_req = if engine_id == "qristal-native-offline" {
                ratchet_qristal_min
            } else {
                None
            };
            let v = check_ratchet(&report, min_req);
            all_violations.extend(v);
        }
        graded_engines.insert(engine_id.clone(), report.to_json());
    }

    let mut root = BTreeMap::new();
    root.insert("schemaVersion".to_owned(), JsonValue::Number(1.0));
    root.insert(
        "manifestItemCount".to_owned(),
        JsonValue::Number(manifest.len() as f64),
    );
    root.insert(
        "ratchetPassed".to_owned(),
        JsonValue::Bool(all_violations.is_empty()),
    );
    root.insert("engines".to_owned(), JsonValue::Object(graded_engines));

    let doc = JsonValue::Object(root).to_json_pretty();
    if let Some(path) = out_path {
        if let Some(parent) = std::path::Path::new(&path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        fs::write(&path, doc).map_err(|e| e.to_string())?;
    } else {
        print!("{doc}");
    }

    if !all_violations.is_empty() {
        for v in &all_violations {
            eprintln!("[RATCHET VIOLATION] {}: {}", v.engine_id, v.reason);
        }
        return Err(format!("{} ratchet violation(s)", all_violations.len()));
    }

    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let res = match args.first().map(String::as_str) {
        Some("stream-rgba") => run_stream_rgba(&args[1..]),
        Some("ablation") => run_ablation(&args[1..]),
        Some("grade") => run_grade(&args[1..]),
        _ => Err("usage: qristal-bench <stream-rgba | ablation | grade> [options]".to_owned()),
    };
    if let Err(err) = res {
        eprintln!("qristal-bench error: {err}");
        process::exit(1);
    }
}
