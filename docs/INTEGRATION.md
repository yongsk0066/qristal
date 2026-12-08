# `qristal` Multi-Platform Integration Guide

`qristal` exposes four first-class integration surfaces backed by the same pure-Rust engine:

1. [**Rust Crates (`qristal-vision`, `qristal-codec`, `qristal-hal`)**](#1-rust-integration)
2. [**Web, Web Worker & Node.js (`@qristal/web`)**](#2-web--nodejs-qristalweb)
3. [**C99 / C++ / Python / Swift FFI (`qristal-ffi`)**](#3-c99-ffi--foreign-language-bindings)
4. [**Native CLI & Binary Batch Protocol (`qristal-cli`)**](#4-native-cli--qrb1-batch-protocol)

---

## 1. Rust Integration

Add workspace/git dependencies to your `Cargo.toml`:

```toml
[dependencies]
qristal-hal = { git = "https://github.com/yongsk0066/qristal" }
qristal-codec = { git = "https://github.com/yongsk0066/qristal" }
qristal-vision = { git = "https://github.com/yongsk0066/qristal" }
```

### Multi-Core Frame Decoding + Stage Telemetry

```rust
use qristal_hal::{
    BudgetPolicy, ImageView, NativeWorkStealingPool, PixelFormat, StdClock,
};
use qristal_trace::{NullTraceSink, RecordingTraceSink};
use qristal_vision::{DecodeConfig, VisionEngine};

pub fn scan_rgba_frame(rgba: &[u8], width: usize, height: usize, row_stride: usize) {
    let mut engine = VisionEngine::new();
    let view = ImageView::with_stride(rgba, width, height, row_stride, PixelFormat::Rgba8)
        .expect("valid strided RGBA8 frame");

    let cfg = DecodeConfig {
        // Use BudgetPolicy::with_deadline_ms(16) for 60 fps, realtime_42ms() for 24 fps,
        // or exhaustive_offline() for still photos.
        budget: BudgetPolicy::realtime_42ms(),
        max_symbols: 8,
        allow_landmark_fast_path: true,
    };

    let clock = StdClock::new();
    let pool = NativeWorkStealingPool::default();

    // Production path: NullTraceSink compiles away all diagnostic overhead (0 instructions)
    let mut sink = NullTraceSink;
    let res = engine.decode_with_pool_and_trace(view, &cfg, &clock, &pool, &mut sink);

    for sym in &res.symbols {
        println!(
            "Decoded V{}-{:?} (mask {}, channel {}): {}",
            sym.payload.version.0,
            sym.payload.ec_level,
            sym.payload.mask,
            sym.channel,
            sym.payload.text
        );
    }

    // Diagnostic path: pass RecordingTraceSink::new() to inspect pyramid & RS block traces
    let mut debug_trace = RecordingTraceSink::new();
    let _ = engine.decode_with_pool_and_trace(view, &cfg, &clock, &pool, &mut debug_trace);
    let _snapshot = debug_trace.into_snapshot();
}
```

### `#![no_std] + alloc` Codec & Custom Hardware Clock

`qristal-trace`, `qristal-hal` (`default-features = false`), and `qristal-codec` (`default-features = false, features = ["decode", "encode"]`) compile without `std`. Implement `qristal_hal::MonotonicClock` (or wrap a hardware timer register with `FnClock(|| timer_us())`) on embedded/firmware hosts.

---

## 2. Web & Node.js (`@qristal/web`)

### Real-Time `24/60 fps` Camera Web Worker Recipe

Run `QristalWebEngine` inside a dedicated Web Worker so camera UI rendering stays locked at `60/120 Hz`:

```ts
// qr.worker.ts
import { QristalWebEngine } from '@qristal/web';

let enginePromise: Promise<QristalWebEngine> | null = null;

self.onmessage = async (ev: MessageEvent<{ rgba: Uint8ClampedArray; width: number; height: number }>) => {
  enginePromise ??= QristalWebEngine.create();
  const engine = await enginePromise;

  const result = engine.decodeRgba(ev.data.rgba, ev.data.width, ev.data.height, {
    deadlineMs: 32,   // Deterministic per-frame budget
    maxSymbols: 4,
  });
  self.postMessage(result);
};
```

### Optional WebGPU Luma Pre-Pass

When processing `4K` (`3840x2160`) video frames in Chromium/WebKit browsers supporting WebGPU, `QristalWebGpuPreprocessor` offloads RGBA-to-Gray8 BT.709 conversion to a GPU WGSL compute shader before calling `engine.decodeGray(gray, width, height, opts)`:

```ts
import { QristalWebEngine, QristalWebGpuPreprocessor } from '@qristal/web';

const engine = await QristalWebEngine.create();
const gpu = await QristalWebGpuPreprocessor.tryCreate();

if (gpu) {
  const gray = await gpu.convertRgbaToGray8(rgbaBytes, width, height);
  if (gray) {
    const out = engine.decodeGray(gray, width, height, { deadlineMs: 16 });
  }
}
```

---

## 3. C99 FFI & Foreign Language Bindings

Build the shared (`libqristal_ffi.so` / `libqristal_ffi.dylib` / `qristal_ffi.dll`) and static (`libqristal_ffi.a`) libraries:

```bash
cargo build --release -p qristal-ffi
```

Header: [`crates/qristal-ffi/include/qristal.h`](../crates/qristal-ffi/include/qristal.h)

### Thread-Safety & Ownership Rules
- Each `QristalEngine*` instance owns reusable scratch state; use **one `QristalEngine*` per concurrent worker thread** (or guard a shared instance with a mutex).
- `qristal_encode_utf8` is stateless and safe to call concurrently from any thread.
- Always release returned structs via `qristal_decode_result_free` and `qristal_encode_result_free`.

### C Compile & Link Example

```bash
cc app.c -I crates/qristal-ffi/include -L target/release -lqristal_ffi -o app
```

### Python (`ctypes`) Binding Example

```python
import ctypes

lib = ctypes.CDLL("./target/release/libqristal_ffi.dylib")  # or .so / .dll

class QristalPoint2f(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

class QristalSymbol(ctypes.Structure):
    _fields_ = [
        ("text_utf8", ctypes.c_char_p),
        ("raw_bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("raw_bytes_len", ctypes.c_size_t),
        ("version", ctypes.c_uint8),
        ("ec_level", ctypes.c_uint8),
        ("mask", ctypes.c_uint8),
        ("format_errors", ctypes.c_uint8),
        ("rs_errors_corrected", ctypes.c_uint32),
        ("corners", QristalPoint2f * 4),
        ("channel", ctypes.c_char_p),
    ]

class QristalDecodeResult(ctypes.Structure):
    _fields_ = [
        ("symbols", ctypes.POINTER(QristalSymbol)),
        ("symbol_count", ctypes.c_size_t),
        ("total_us", ctypes.c_uint64),
        ("hypothesis_evaluations", ctypes.c_size_t),
    ]

lib.qristal_engine_create.restype = ctypes.c_void_p
lib.qristal_decode_image.restype = ctypes.POINTER(QristalDecodeResult)

eng = lib.qristal_engine_create()
# Call lib.qristal_decode_image(eng, buf, w, h, stride, 0 (GRAY8) or 1 (RGBA8), 42, 4)
```

---

## 4. Native CLI & `QRB1` Batch Protocol

```bash
# 1. Encode to terminal Unicode blocks, Netpbm PGM, or crisp vector SVG
qristal encode "https://github.com/yongsk0066/qristal" --ec M --out qr.svg

# 2. Scan a Netpbm P5 (.pgm Gray8) or P6 (.ppm RGB8) frame
qristal scan photo.ppm --deadline-ms 0 --max-symbols 16 --json

# 3. High-throughput multi-core batch benchmark over packed frames (`QRB1`)
qristal bench-pack dataset.qrb --deadline-ms 42 --threads 8
```

### `QRB1` Binary Batch Pack Layout (Little-Endian)
- Header (`8 B`): magic `"QRB1"` (`4 B`) + `frame_count: u32` (`4 B`).
- Per Frame:
  - `id_len: u32` (`4 B`) + `id_utf8` (`id_len B`)
  - `width: u32` (`4 B`), `height: u32` (`4 B`), `format: u32` (`0 = Gray8`, `1 = Rgba8`), `max_symbols: u32` (`4 B`)
  - `pixels` (`width * height * bpp` bytes)
- Output: One NDJSON line per frame in exact input order (`{"id": "...", "elapsedMs": ..., "evaluations": ..., "symbols": [...]}`).
