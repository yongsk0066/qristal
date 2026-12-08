use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::process;

use qristal_codec::{encode_str, EcLevel, EncodeOptions, Version};
use qristal_hal::{
    BudgetPolicy, ImageView, NativeWorkStealingPool, ParallelPool, PixelFormat, StdClock,
};
use qristal_vision::{DecodeConfig, VisionDecodeResult, VisionEngine};

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn format_result_json(id: Option<&str>, res: &VisionDecodeResult) -> String {
    let mut s = String::from("{");
    if let Some(id_s) = id {
        s.push_str(&format!("\"id\":\"{}\",", json_escape(id_s)));
    }
    let ms = (res.timings.total_us as f64) / 1000.0;
    s.push_str(&format!(
        "\"elapsedMs\":{ms:.4},\"evaluations\":{},\"symbols\":[",
        res.hypothesis_evaluations
    ));
    for (idx, sym) in res.symbols.iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        let ec_ch = match sym.payload.ec_level {
            EcLevel::L => 'L',
            EcLevel::M => 'M',
            EcLevel::Q => 'Q',
            EcLevel::H => 'H',
        };
        s.push_str(&format!(
            "{{\"text\":\"{}\",\"version\":{},\"ecLevel\":\"{}\",\"mask\":{},\"channel\":\"{}\",\"corners\":[[{:.2},{:.2}],[{:.2},{:.2}],[{:.2},{:.2}],[{:.2},{:.2}]]}}",
            json_escape(&sym.payload.text),
            sym.payload.version.0,
            ec_ch,
            sym.payload.mask,
            sym.channel,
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
    s.push_str("]}");
    s
}

/// Zero-crate binary Netpbm (`P5` Gray8 / `P6` RGB8 -> RGBA8) parser.
fn parse_pnm(bytes: &[u8]) -> Option<(Vec<u8>, usize, usize, PixelFormat)> {
    if bytes.len() < 8 || bytes[0] != b'P' || (bytes[1] != b'5' && bytes[1] != b'6') {
        return None;
    }
    let is_rgb = bytes[1] == b'6';
    let mut pos = 2usize;

    let mut next_token = || -> Option<usize> {
        while pos < bytes.len() {
            if bytes[pos] == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else if bytes[pos].is_ascii_whitespace() {
                pos += 1;
            } else {
                break;
            }
        }
        if pos >= bytes.len() {
            return None;
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        std::str::from_utf8(&bytes[start..pos]).ok()?.parse().ok()
    };

    let width = next_token()?;
    let height = next_token()?;
    let max_val = next_token()?;
    if max_val == 0 || max_val > 255 || pos >= bytes.len() {
        return None;
    }
    // Skip single whitespace delimiter after max_val
    pos += 1;
    let body = &bytes[pos..];
    if is_rgb {
        let needed = width.checked_mul(height)?.checked_mul(3)?;
        if body.len() < needed {
            return None;
        }
        let mut rgba = Vec::with_capacity(width * height * 4);
        for rgb in body[..needed].chunks_exact(3) {
            rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
        Some((rgba, width, height, PixelFormat::Rgba8))
    } else {
        let needed = width.checked_mul(height)?;
        if body.len() < needed {
            return None;
        }
        Some((body[..needed].to_vec(), width, height, PixelFormat::Gray8))
    }
}

fn cmd_encode(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("Usage: qristal encode <text> [--ec L|M|Q|H] [--version 1..40] [--out file.pgm|file.svg]");
        return 2;
    }
    let text = &args[0];
    let mut ec = EcLevel::M;
    let mut ver: Option<Version> = None;
    let mut out_path: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ec" if i + 1 < args.len() => {
                ec = match args[i + 1].as_str() {
                    "L" | "l" => EcLevel::L,
                    "Q" | "q" => EcLevel::Q,
                    "H" | "h" => EcLevel::H,
                    _ => EcLevel::M,
                };
                i += 2;
            }
            "--version" if i + 1 < args.len() => {
                ver = args[i + 1].parse::<u8>().ok().and_then(Version::new);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }

    let enc = match encode_str(
        text,
        EncodeOptions {
            ec_level: ec,
            version: ver,
            mask: None,
            emit_utf8_eci: false,
        },
    ) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("encode failed: {err:?}");
            return 1;
        }
    };

    if let Some(path) = out_path {
        if path.ends_with(".svg") {
            let qz = 4usize;
            let dim = enc.size + qz * 2;
            let mut svg = format!(
                "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {dim} {dim}\" shape-rendering=\"crispEdges\"><rect width=\"{dim}\" height=\"{dim}\" fill=\"#fff\"/><path fill=\"#000\" d=\""
            );
            for r in 0..enc.size {
                for c in 0..enc.size {
                    if enc.modules[r * enc.size + c] == 1 {
                        let x = c + qz;
                        let y = r + qz;
                        svg.push_str(&format!("M{x},{y}h1v1h-1z"));
                    }
                }
            }
            svg.push_str("\"/></svg>\n");
            if let Err(e) = fs::write(&path, svg) {
                eprintln!("failed to write {path}: {e}");
                return 1;
            }
        } else {
            let pitch = 8usize;
            let qz = 4usize;
            let side = (enc.size + qz * 2) * pitch;
            let mut pgm = format!("P5\n{side} {side}\n255\n").into_bytes();
            let hdr_len = pgm.len();
            pgm.resize(hdr_len + side * side, 255);
            let body = &mut pgm[hdr_len..];
            for r in 0..enc.size {
                for c in 0..enc.size {
                    if enc.modules[r * enc.size + c] == 1 {
                        for dy in 0..pitch {
                            for dx in 0..pitch {
                                body[((qz + r) * pitch + dy) * side + ((qz + c) * pitch + dx)] = 0;
                            }
                        }
                    }
                }
            }
            if let Err(e) = fs::write(&path, pgm) {
                eprintln!("failed to write {path}: {e}");
                return 1;
            }
        }
        println!(
            "wrote {path} (V{}, {}x{})",
            enc.version.0, enc.size, enc.size
        );
    } else {
        // Unicode half-block terminal render
        let qz = 2isize;
        let n = enc.size as isize;
        let is_dark = |r: isize, c: isize| -> bool {
            r >= 0
                && r < n
                && c >= 0
                && c < n
                && enc.modules[(r as usize) * enc.size + (c as usize)] == 1
        };
        let mut r = -qz;
        while r < n + qz {
            let mut line = String::new();
            for c in -qz..(n + qz) {
                let top = is_dark(r, c);
                let bot = is_dark(r + 1, c);
                line.push(match (top, bot) {
                    (false, false) => '█',
                    (true, false) => '▄',
                    (false, true) => '▀',
                    (true, true) => ' ',
                });
            }
            println!("{line}");
            r += 2;
        }
    }
    0
}

fn cmd_scan(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("Usage: qristal scan <file.pgm|file.ppm|file.raw> [--width W --height H] [--rgba] [--deadline-ms N] [--max-symbols N] [--json]");
        return 2;
    }
    let path = &args[0];
    let mut raw_w = 0usize;
    let mut raw_h = 0usize;
    let mut raw_rgba = false;
    let mut deadline_ms = 0u64;
    let mut max_symbols = 1usize;
    let mut json_out = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--width" if i + 1 < args.len() => {
                raw_w = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--height" if i + 1 < args.len() => {
                raw_h = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--rgba" => {
                raw_rgba = true;
                i += 1;
            }
            "--deadline-ms" if i + 1 < args.len() => {
                deadline_ms = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--max-symbols" if i + 1 < args.len() => {
                max_symbols = args[i + 1].parse().unwrap_or(1).max(1);
                i += 2;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed to read {path}: {e}");
            return 1;
        }
    };

    let (pixels, w, h, fmt) = if raw_w > 0 && raw_h > 0 {
        (
            bytes,
            raw_w,
            raw_h,
            if raw_rgba {
                PixelFormat::Rgba8
            } else {
                PixelFormat::Gray8
            },
        )
    } else if let Some(pnm) = parse_pnm(&bytes) {
        pnm
    } else {
        eprintln!("expected P5/P6 Netpbm (.pgm/.ppm) or --width W --height H raw buffer");
        return 1;
    };

    let stride = w * fmt.bytes_per_pixel();
    let Some(view) = ImageView::with_stride(&pixels, w, h, stride, fmt) else {
        eprintln!(
            "invalid image dimensions {w}x{h} for {} bytes",
            pixels.len()
        );
        return 1;
    };

    let budget = if deadline_ms == 0 {
        BudgetPolicy::exhaustive_offline()
    } else if deadline_ms <= 45 && max_symbols == 1 {
        BudgetPolicy::realtime_42ms()
    } else {
        BudgetPolicy::with_deadline_ms(deadline_ms)
    };
    let cfg = DecodeConfig {
        budget,
        max_symbols,
        allow_landmark_fast_path: true,
    };

    let mut engine = VisionEngine::new();
    let clock = StdClock::new();
    let res = engine.decode(view, &cfg, &clock);

    if json_out {
        println!("{}", format_result_json(Some(path), &res));
    } else if res.symbols.is_empty() {
        eprintln!(
            "no QR symbols decoded ({:.2} ms, {} evals)",
            res.timings.total_us as f64 / 1000.0,
            res.hypothesis_evaluations
        );
        return 1;
    } else {
        for sym in &res.symbols {
            println!("{}", sym.payload.text);
        }
    }
    0
}

struct BatchFrameRef<'a> {
    id: &'a str,
    width: usize,
    height: usize,
    format: PixelFormat,
    max_symbols: usize,
    pixels: &'a [u8],
}

/// High-throughput zero-crate Native Multi-Core Batch Benchmark Runner:
/// Reads a packed binary file of pre-decoded `Gray8` / `Rgba8` frames (`QRB1` magic),
/// distributes them across `NativeWorkStealingPool` worker threads (each owning a thread-local
/// `VisionEngine`), and outputs one JSONL record per frame with exact microsecond `StdClock` timings!
fn cmd_bench_pack(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("Usage: qristal bench-pack <frames.qrb> [--deadline-ms N] [--threads N]");
        return 2;
    }
    let pack_path = &args[0];
    let mut deadline_ms = 0u64;
    let mut threads = NativeWorkStealingPool::default().threads;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--deadline-ms" if i + 1 < args.len() => {
                deadline_ms = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(threads).clamp(1, 64);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let data = match fs::read(pack_path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("failed to read {pack_path}: {e}");
            return 1;
        }
    };
    if data.len() < 8 || &data[..4] != b"QRB1" {
        eprintln!("invalid QRB1 batch header");
        return 1;
    }
    let frame_count = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let mut pos = 8usize;
    let mut frames: Vec<BatchFrameRef<'_>> = Vec::with_capacity(frame_count);

    for _ in 0..frame_count {
        if pos + 20 > data.len() {
            break;
        }
        let id_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + id_len + 16 > data.len() {
            break;
        }
        let id = std::str::from_utf8(&data[pos..pos + id_len]).unwrap_or("");
        pos += id_len;
        let width = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        let height = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let fmt_code = u32::from_le_bytes(data[pos + 8..pos + 12].try_into().unwrap());
        let max_symbols =
            (u32::from_le_bytes(data[pos + 12..pos + 16].try_into().unwrap()) as usize).max(1);
        pos += 16;
        let format = if fmt_code == 1 {
            PixelFormat::Rgba8
        } else {
            PixelFormat::Gray8
        };
        let px_bytes = width * height * format.bytes_per_pixel();
        if pos + px_bytes > data.len() {
            break;
        }
        let pixels = &data[pos..pos + px_bytes];
        pos += px_bytes;
        frames.push(BatchFrameRef {
            id,
            width,
            height,
            format,
            max_symbols,
            pixels,
        });
    }

    thread_local! {
        static WORKER_ENGINE: std::cell::RefCell<VisionEngine> =
            std::cell::RefCell::new(VisionEngine::new());
    }

    let pool = NativeWorkStealingPool { threads };
    let lines: Vec<String> = pool.map_indexed(&frames, |_idx, f| {
        let stride = f.width * f.format.bytes_per_pixel();
        let view = ImageView::with_stride(f.pixels, f.width, f.height, stride, f.format).unwrap();
        let budget = if deadline_ms == 0 {
            BudgetPolicy::exhaustive_offline()
        } else if deadline_ms <= 45 && f.max_symbols == 1 {
            BudgetPolicy::realtime_42ms()
        } else {
            BudgetPolicy::with_deadline_ms(deadline_ms)
        };
        let cfg = DecodeConfig {
            budget,
            max_symbols: f.max_symbols,
            allow_landmark_fast_path: true,
        };
        let clock = StdClock::new();
        // Use SequentialPool inside each frame when frames themselves are already sharded across all CPU cores!
        let seq = qristal_hal::SequentialPool;
        let mut null_trace = qristal_trace::NullTraceSink;
        let res = WORKER_ENGINE.with_borrow_mut(|eng| {
            eng.decode_with_pool_and_trace(view, &cfg, &clock, &seq, &mut null_trace)
        });
        format_result_json(Some(f.id), &res)
    });

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for line in lines {
        let _ = writeln!(out, "{line}");
    }
    let _ = out.flush();
    0
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        Some("encode") => cmd_encode(&args[1..]),
        Some("scan") => cmd_scan(&args[1..]),
        Some("bench-pack") => cmd_bench_pack(&args[1..]),
        _ => {
            eprintln!(
                "qristal v{} — Pure-Rust Multi-Platform QR Vision & Codec Engine\n\
                 Commands:\n  \
                   qristal encode <text> [--ec L|M|Q|H] [--version 1..40] [--out out.pgm|out.svg]\n  \
                   qristal scan <file.pgm|file.ppm> [--deadline-ms N] [--max-symbols N] [--json]\n  \
                   qristal bench-pack <frames.qrb> [--deadline-ms N] [--threads N]",
                env!("CARGO_PKG_VERSION")
            );
            2
        }
    };
    process::exit(code);
}
