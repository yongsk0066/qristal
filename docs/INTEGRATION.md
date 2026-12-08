# `qristal` Multi-Platform Integration Guide

`qristal` (`v0.3.0`) exposes four first-class integration surfaces backed by the exact same pure-Rust kernel:

1. [**Rust Crates (`qristal-vision`, `qristal-codec`, `qristal-hal`)**](#1-rust-integration)
2. [**Web, Web Worker & Node.js (`@qristal/web` on npm & JSR)**](#2-web--nodejs-qristalweb)
3. [**C99 / CMake / `pkg-config` / Python / Swift FFI (`qristal-ffi`)**](#3-c99-ffi--foreign-language-bindings)
4. [**Native CLI, `cargo-binstall` & Binary Batch/Stream Protocols (`qristal-cli`, `qristal-bench`)**](#4-native-cli--binary-batch-protocols)

---

## 1. Rust Integration

Add workspace/git or `crates.io` dependencies to your `Cargo.toml`:

```toml
[dependencies]
qristal-hal = "0.3"
qristal-codec = "0.3"
qristal-vision = "0.3"
```

### Multi-Core Frame Decoding, Exact Monotonic Deadlines & Cooperative Abort

```rust
use std::sync::atomic::{AtomicBool, Ordering};
use qristal_hal::{
    BudgetPolicy, ImageView, NativeWorkStealingPool, PixelFormat, StdClock,
};
use qristal_trace::{NullTraceSink, RecordingTraceSink};
use qristal_vision::{DecodeConfig, VisionEngine};

pub fn scan_rgba_frame(
    rgba: &[u8],
    width: usize,
    height: usize,
    row_stride: usize,
    cancel_flag: &AtomicBool,
) {
    let mut engine = VisionEngine::new();
    let view = ImageView::with_stride(rgba, width, height, row_stride, PixelFormat::Rgba8)
        .expect("valid strided RGBA8 frame");

    let max_symbols = 8;
    let cfg = DecodeConfig {
        // Canonical constructor: 16 => exact 16,000 us (60 fps), 42 => 42,000 us (24 fps),
        // 0 => exhaustive offline. Never rounds 16 ms up to 42 ms.
        budget: BudgetPolicy::from_deadline_ms(16, max_symbols),
        max_symbols,
        allow_landmark_fast_path: true,
    };

    let clock = StdClock::new();
    let pool = NativeWorkStealingPool::default();

    // Production path: NullTraceSink compiles away all diagnostic overhead (0 instructions)
    let mut sink = NullTraceSink;
    let res = engine.decode_with_pool_trace_and_abort(
        view,
        &cfg,
        &clock,
        &pool,
        &mut sink,
        Some(cancel_flag),
    );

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
    cancel_flag.store(false, Ordering::Relaxed);
    let mut debug_trace = RecordingTraceSink::new();
    let _ = engine.decode_with_pool_and_trace(view, &cfg, &clock, &pool, &mut debug_trace);
    let _snapshot = debug_trace.into_snapshot();
}
```

### `#![no_std] + alloc` Bare-Metal Codec & Custom Hardware Clock

`qristal-trace`, `qristal-hal` (`default-features = false`), and `qristal-codec` (`default-features = false, features = ["decode", "encode"]`) compile without `std` on both host and bare-metal targets (`wasm32-unknown-unknown`, embedded ARM/RISC-V). Implement `qristal_hal::MonotonicClock` (or wrap a hardware cycle register with `FnClock(|| timer_us())`).

---

## 2. Web & Node.js (`@qristal/web`)

Install from npm or JSR:

```bash
npm install @qristal/web
# or: npx jsr add @qristal/web
```

### Real-Time `60 fps` (`16 ms`) / `24 fps` (`42 ms`) Camera Web Worker Recipe

Run `QristalWebEngine` inside a dedicated Web Worker so camera UI rendering stays locked at `60/120 Hz`:

```ts
// qr.worker.ts
import { QristalWebEngine } from '@qristal/web';

let enginePromise: Promise<QristalWebEngine> | null = null;

self.onmessage = async (
  ev: MessageEvent<
    | { type: 'abort' }
    | { type: 'frame'; rgba: Uint8ClampedArray; width: number; height: number }
  >
) => {
  enginePromise ??= QristalWebEngine.create();
  const engine = await enginePromise;

  if (ev.data.type === 'abort') {
    engine.requestAbort();
    return;
  }

  const result = engine.decodeRgba(ev.data.rgba, ev.data.width, ev.data.height, {
    deadlineMs: 16,   // Exact 16 ms monotonic budget (or 42 for 24 fps, 0 for offline)
    maxSymbols: 4,
  });
  self.postMessage(result);
};
```

### Optional WebGPU Luma Pre-Pass

When processing `4K` (`3840x2160`) or `12.2 MP` frames in WebGPU-capable browsers, `QristalWebGpuPreprocessor` (`@qristal/web/webgpu`) offloads `RGBA8 -> Gray8` Q16 BT.709 conversion to a WGSL compute shader before calling `engine.decodeGray(gray, width, height, opts)` (4x smaller JS-to-Wasm copy):

```ts
import { QristalWebEngine } from '@qristal/web';
import { QristalWebGpuPreprocessor } from '@qristal/web/webgpu';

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

Build from source or download a prebuilt release archive (`qristal-v0.3.0-<target>.{tar.gz,zip}`):

```bash
cargo build --release -p qristal-ffi
```

Header: [`crates/qristal-ffi/include/qristal.h`](../crates/qristal-ffi/include/qristal.h)

### Thread-Safety & Cooperative Cancellation Rules
- Each `QristalEngine*` instance owns reusable per-worker scratch arenas; use **one `QristalEngine*` per worker thread** for decode calls.
- **`qristal_engine_request_abort(QristalEngine* engine)`** is atomic and **safe to call from any thread** (e.g., a watchdog or UI cancel button) while `qristal_decode_image` is running on a worker thread; the flag resets automatically at the start of the next `qristal_decode_image` call.
- `qristal_encode_utf8` is stateless and thread-safe across all threads.
- Always release returned structs via `qristal_decode_result_free` and `qristal_encode_result_free`.

### CMake (`find_package`) & `pkg-config` Integration

Release archives ship relocatable [`qristalConfig.cmake`](../crates/qristal-ffi/packaging/qristalConfig.cmake) (`lib/cmake/qristal/`) and [`qristal.pc`](../crates/qristal-ffi/packaging/qristal.pc.in) (`lib/pkgconfig/`):

```cmake
# CMakeLists.txt
find_package(qristal REQUIRED)
target_link_libraries(my_scanner PRIVATE qristal::ffi)        # or qristal::ffi_static
```

```bash
# pkg-config
PKG_CONFIG_PATH=/path/to/qristal/lib/pkgconfig \
  cc app.c $(pkg-config --cflags --libs qristal) -o app
```

### Python (`ctypes`) Binding Example

```python
import ctypes

lib = ctypes.CDLL("./target/release/libqristal_ffi.dylib")  # or .so / .dll
lib.qristal_engine_create.restype = ctypes.c_void_p
lib.qristal_engine_request_abort.argtypes = [ctypes.c_void_p]
```

---

## 4. Native CLI & Binary Batch Protocols

Install prebuilt binaries via [`cargo-binstall`](https://github.com/cargo-bins/cargo-binstall) or `cargo install`:

```bash
cargo binstall qristal-cli
# or: cargo install qristal-cli
```

```bash
# 1. Encode to terminal Unicode blocks, Netpbm PGM, or vector SVG
qristal encode "https://github.com/yongsk0066/qristal" --ec M --out qr.svg

# 2. Scan a Netpbm P5 (.pgm Gray8) or P6 (.ppm RGB8) frame with exact 16ms / 42ms / 0ms budget
qristal scan photo.ppm --deadline-ms 16 --max-symbols 8 --json

# 3. Run the standalone 28-scene Theoretical Ablation Suite (Axes 22..25 + 4-way PDE ablation)
cargo run --manifest-path bench/Cargo.toml --release --bin qristal-bench -- ablation

# 4. Run the full 1,374-image cryptographically pinned RGBA8 arena
node bench/run-arena.mjs
```
