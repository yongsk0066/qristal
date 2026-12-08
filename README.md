# qristal

**Zero-weight, `#![no_std]` Pure-Rust ISO/IEC 18004 QR Vision & Soft-Decision Algebraic Codec Engine.**

`qristal` is a 100% standalone, zero-dependency Rust computer-vision and algebraic error-correction workspace (`0` external crates across all 7 workspace crates, `0 B` neural network weights) engineered to run identically across **Multi-Core Native (`aarch64-neon` / `x86_64-avx2`)**, **C99 FFI (`cdylib` / `staticlib`)**, and **WebAssembly (`wasm32-simd128` + `@qristal/web` ESM SDK)**.

It fuses a **4-Pillar Unified Anytime Architecture**—bottom-up dyadic sensor scale-space (`SensorPyramid`), best-first marginal-utility hypothesis scheduling (`AnytimeScheduler`, zero `fast_mode` branches), unified camera-space multi-alignment & $C^0$ planar hinge homology (`LandmarkCorrespondenceGraph`), and $65 \times 65$ quadrature phase-locked surface PDEs—with calibrated soft-decision $\text{GF}(2^8)$ Reed-Solomon decoding (`BM/GMD` + `GrayChaseII` + Binary-Image `OSD-2`) and a Minimum Description Length (MDL) character-set automaton.

---

## Highlights (`v0.2.0`)

- **Zero External Dependencies, Zero ML Weights**: `Cargo.toml` pulls **0 external crates**. Compiles cleanly to `#![no_std] + alloc` cores, standalone `1.2 MB` native binaries/libraries, and a single `wasm32-unknown-unknown` SIMD128 binary (`~348 KB` gzip).
- **92.3% Real-World Camera Accuracy (`649 / 703`) at `0.0%` FPR (`0 / 374`)**: On a 1,374-image evaluation corpus spanning 4 third-party camera datasets (`BoofCV V2` up to `4032x3024` `12.2 MP`, `ZXing-C++`, `OpenCV`, `rqrr`) and 21 synthetic optical-limit axes, `qristal v0.2` surpasses **Apple Vision CoreML/ANE (`90.3%`)**, **YOLOv8s-seg + ZXing (`81.8%`)**, **ZXing-C++ v3.2.1 Full (`81.7%`)**, **Tencent WeChat CNN+SR (`75.7%`)**, and **`rqrr` (`52.2%`)** while maintaining **`0 / 353 (0.0%)`** strict non-QR false positives (and `0 / 374` across all negatives).
- **Unified Anytime Deadline Contract**: A single unified codepath scales smoothly from `16 ms` (60 fps) and `42 ms` (24 fps realtime camera) to exhaustive offline recovery without `fast_mode` feature cutoffs, powered by a strict monotonic microsecond budgeter (`BudgetTracker::can_afford_us`).
- **Extreme Geometric & Photometric Recovery**:
  - **Partial / Missing Finders (`k ∈ {3, 2, 1, 0}`)**: Local single-finder Golay(18,6) version locking (`V7..V40`), off-diagonal shoulder DLT + camera-space alignment closure (`8/8` on destroyed-finder sweep), and Bragg spectral-lattice `k = 0` recovery (`3/4` when all 3 finders are destroyed).
  - **Non-Rigid Surfaces & Sharp Folds**: Closed-form 3-DoF $C^0$ Planar Perspective Homology for paper creases composed orthogonally with $33 \times 33$ hierarchical multigrid alignment meshes (`V1..V40`) and $65 \times 65$ anisotropic Geman-McClure phase-locked surface fields.
  - **Pose-Local Spectral Deblurring**: `<= 256x256` ROI `(Linear-Motion sinc × Circular-Defocus J1)` OTF Wiener restoration + screen-Moiré notch filtering (`< 0.9 ms` per candidate).
  - **Soft-Decision Algebraic RS**: MSE-gated 5-tap PSF dealiasing module LLRs feeding Berlekamp-Massey/Forney, Generalized Minimum Distance (GMD) erasures, Gray-code Chase-II, and Gaussian-elimination `OSD-2`.

---

## Architecture Overview

```text
  Host Frame: Zero-Copy Strided ImageView<'a> (Gray8 | Rgba8 | Bgra8 | Nv12Y, up to 12.2 MP)
                                      │
                                      ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │ Pillar I: SensorPyramid<'a> & Lazy Channel Bank (qristal-vision/arena_pyramid.rs)     │
  │  • Streaming SIMD 2x2 dyadic cascade: L_sensor (12.2MP) -> L0 -> L1 -> L2 -> L3       │
  │  • On-demand channels: Inverted | GL(2) Tilt | Dual-Tone HDR/Retinex | 5dB Ring | Dot │
  │  • Pose-local <=256x256 (Motion sinc x Defocus J1) OTF Wiener + Moire Notch (<0.9 ms) │
  └───────────────────────────────────┬───────────────────────────────────────────────────┘
                                      │ Coarse-first L3..L1 + L0 Pose Cliques (k in 3..0)
                                      ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │ Pillar II: AnytimeScheduler — Max-Utility Priority Queue (scheduler.rs / engine.rs)   │
  │  • Priority = P_hit(posterior) / E[cost_us(next_rung)]   (Zero `fast_mode` branches)  │
  │  • Strict monotonic wall-clock invariant: BudgetTracker::can_afford_us(est_us)        │
  └─────────┬───────────────────┬──────────────────────┬────────────────────────┬─────────┘
            ▼                   ▼                      ▼                        ▼
     ┌─────────────┐     ┌──────────────┐      ┌───────────────┐        ┌───────────────┐
     │   Rung 0    │     │    Rung 1    │      │    Rung 2     │        │    Rung 3     │
     │  (~0.2 ms)  │────▶│  (~2.2 ms)   │─────▶│  (~4.5 ms)    │───────▶│  (~9.0 ms)    │
     │ Seed DLT +  │     │ Camera-Space │      │ V1..V40 Multi │        │ 65x65 Itoh    │
     │ Local Golay │     │ Alignments + │      │ Alignment Mesh│        │ Phase-Locked  │
     │ + 5-Tap LLR │     │ Subpx Edge + │      │ + C0 Hinge +  │        │ Surface PDE + │
     │ + BM/GMD RS │     │ GrayChase-II │      │ Deblur + OSD2 │        │ SO(2) Cylinder│
     └──────┬──────┘     └──────┬───────┘      └───────┬───────┘        └───────┬───────┘
            └───────────────────┴──────────┬───────────┴────────────────────────┘
                                           ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │ Pillar III & IV + Algebraic Codec (qristal-codec)                                     │
  │  • Strict ISO/IEC 18004 §7.9.2 BCH(15,5) (d_min=7) & Golay(18,6) header verification  │
  │  • GF(2^8) Soft-Decision RS + Embedded JIS X 0208 Kanji + MDL Charset Automaton       │
  │  • Polygon-IoU Multi-Symbol Deduplication Registry (1..128+ concurrent QR symbols)    │
  └───────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Workspace Crates & Packages

| Crate / Package | Environment | Role |
| :--- | :---: | :--- |
| `crates/qristal-trace` | `#![no_std]` | Zero-cost generic `TraceSink` (`NullTraceSink` compiles away to `0` instructions; `RecordingTraceSink` captures full multi-stage visual telemetry). |
| `crates/qristal-hal` | `#![no_std]` + optional `std` | Zero-copy strided `ImageView`, multi-ISA SIMD kernels (`aarch64-neon`, `wasm32-simd128`, `x86_64-avx2`, scalar fallback), `NativeWorkStealingPool`, and `BudgetTracker`. |
| `crates/qristal-codec` | `#![no_std]` | Full ISO/IEC 18004 Model 2 encoder (`V1..V40`, 8-mask penalty optimizer), strict BCH/Golay decoders, `GF(2^8)` `BM/GMD/Chase-II/OSD-2` Reed-Solomon, JIS X 0208 table, and MDL charset decoder. |
| `crates/qristal-vision` | `#![no_std]` | `SensorPyramid`, `AnytimeScheduler`, `PoseGraphState` (`CCL` + 5-Run + Jordan `TOPO`), `LandmarkCorrespondenceGraph`, $C^0$ Hinge Homology, 257-phase Lanczos-3 non-rigid warper, and `SurfaceField` PDE. |
| `crates/qristal-wasm` | `wasm32-unknown-unknown` | Zero-dependency resident linear-memory arena & compact binary wire protocol for single-call Wasm execution. |
| `crates/qristal-ffi` | C99 `cdylib` / `staticlib` | Stable C ABI (`include/qristal.h`) for C/C++, Swift, Kotlin/JNI, Python, Go, and desktop/server applications. |
| `crates/qristal-cli` | Native `std` CLI | Standalone multi-core scanner (`scan`), QR generator (`encode` to PGM/SVG), and zero-overhead binary batch benchmark runner (`bench-pack`). |
| `packages/web` (`@qristal/web`) | TypeScript ESM | Zero-dependency Web/Node SDK wrapping `qristal_wasm.wasm` with single-call `decodeRgba` / `decodeGray`, `encodeText`, Web Worker helpers, and optional WebGPU pre-pass. |

---

## Build & Test

Requires **Rust 1.78+** (zero system libraries required).

```bash
# 1. Run the full workspace test suite (42 unit & integration tests across codec, hal, vision, ffi, wasm)
cargo test --release --workspace

# 2. Build native CLI (`target/release/qristal`) and C99 FFI libraries (`libqristal_ffi.{dylib,so,dll,a}`)
cargo build --release -p qristal-cli -p qristal-ffi

# 3. Build WebAssembly SIMD128 module (`~982 KB` raw / `~348 KB` gzip) for `@qristal/web`
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --profile wasm-release --target wasm32-unknown-unknown -p qristal-wasm
cp target/wasm32-unknown-unknown/wasm-release/qristal_wasm.wasm packages/web/wasm/qristal_wasm.wasm
```

---

## Quick Start

### 1. Rust (`qristal-vision` & `qristal-codec`)

```rust
use qristal_codec::{encode_str, EcLevel, EncodeOptions};
use qristal_hal::{BudgetPolicy, ImageView, PixelFormat, StdClock};
use qristal_vision::{DecodeConfig, VisionEngine};

// Encode a QR symbol (automatic minimal version & optimal ISO mask)
let qr = encode_str("https://github.com/yongsk0066/qristal", EncodeOptions::new(EcLevel::M)).unwrap();

// Decode from any zero-copy strided Gray8 / Rgba8 / Bgra8 frame
let mut engine = VisionEngine::new();
let view = ImageView::with_stride(&gray_pixels, width, height, width, PixelFormat::Gray8).unwrap();
let cfg = DecodeConfig {
    budget: BudgetPolicy::realtime_42ms(), // or BudgetPolicy::exhaustive_offline()
    max_symbols: 8,
    allow_landmark_fast_path: true,
};
let result = engine.decode(view, &cfg, &StdClock::new());
for sym in &result.symbols {
    println!("V{}-{:?}: {}", sym.payload.version.0, sym.payload.ec_level, sym.payload.text);
}
```

### 2. Web / Node.js (`@qristal/web`)

```ts
import { QristalWebEngine } from '@qristal/web';

const engine = await QristalWebEngine.create();

// Single Wasm boundary call — supports unresized 12.2 MP photos & 24/60 fps camera frames
const out = engine.decodeRgba(imageData.data, imageData.width, imageData.height, {
  deadlineMs: 42,   // 0 = exhaustive offline, 42 = 24 fps realtime budget
  maxSymbols: 1,    // up to 128 for dense multi-QR walls
});

for (const sym of out.symbols) {
  console.log(sym.text, sym.corners);
}
```

### 3. Native CLI (`qristal`)

```bash
# Generate an SVG or Netpbm PGM QR code
./target/release/qristal encode "Hello, qristal!" --ec Q --out qr.svg

# Scan a PGM/PPM frame (exhaustive offline or strict 42 ms realtime budget)
./target/release/qristal scan frame.ppm --deadline-ms 42 --max-symbols 16 --json
```

### 4. C99 FFI (`crates/qristal-ffi/include/qristal.h`)

```c
#include "qristal.h"

QristalEngine* eng = qristal_engine_create();
QristalDecodeResult* res = qristal_decode_image(
    eng, rgba_ptr, width, height, width * 4,
    QRISTAL_PIXEL_RGBA8, /*deadline_ms=*/42, /*max_symbols=*/4
);
for (size_t i = 0; i < res->symbol_count; ++i) {
    printf("Decoded [V%u]: %s\n", res->symbols[i].version, res->symbols[i].text_utf8);
}
qristal_decode_result_free(res);
qristal_engine_destroy(eng);
```

---

## Verified Benchmark (`1,374` Images: `860` Public Real-Camera + `514` Optical-Limit & Adversarial)

Evaluated sequentially on Apple Silicon macOS across:
- **Suite A (`399` images)**: `ZXing-C++`, `OpenCV`, `BoofCV decoding`, and `rqrr` ground-truth suites (`229` single-QR incl. `12` ZXing `!` hard cases, `13` multi-QR, `157` real-world & cross-symbology negatives).
- **Suite B (`461` photos / `1,153` QR instances)**: **BoofCV Real-World QR Benchmark V2** across 14 physical categories (`nominal`, `glare`, `curved`, `rotations`, `blurred`, `close`, `damaged`, `bright_spots`, `brightness`, `pathological`, `monitor`, `noncompliant`, `shadows`, `lots` up to unresized `4032x3024` `12.2 MP`).
- **Suite C (`514` images)**: 21-axis optical-physics simulator (`297` cliff positives across `80°` tilt, sub-Nyquist resolution, Poisson shot noise, barrel/cylinder warp, destroyed finders, $C^0$ paper creases, motion/defocus blur, and specular glints + `217` adversarial near-QR negatives).

| Engine (Paradigm & Weights) | All Real-World Photos (`N=703`) | Suite A Exact (`N=229`) | ZXing `!` Hard (`N=12`) | BoofCV V2 Photos (`N=461`) | BoofCV Multi-QR Instances (`1,153`) | Suite C Physics (`297` / `283` theory) | Non-QR FPR (`N=353`) | Overall `P50` / `P95` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qristal v0.2 Web` (`@qristal/web` Wasm SIMD128, `0 B`)** | **`649/703 (92.3%)`** | **`223/229 (97.4%)`** | **`12/12 (100%)`** | **`413/461 (89.6%)`** | **`900/1153 (78.1%)`** | **`244/297 (82.2%)` / `85.2%`** | **`0/353 (0.0%)`** | `40.0` / `854.8` |
| **`qristal v0.2 Native` (ARM64 NEON, `0 B`)** | **`642/703 (91.3%)`** | **`223/229 (97.4%)`** | `11/12 (91.7%)` | **`406/461 (88.1%)`** | **`882/1153 (76.5%)`** | **`241/297 (81.1%)` / `84.1%`** | **`0/353 (0.0%)`** | `46.4` / `878.9` |
| **`qristal v0.2 Native` (`42ms` Realtime on `12.2MP`)** | `525/703 (74.7%)` | `199/229 (86.9%)` | `4/12 (33.3%)` | `313/461 (67.9%)` | `456/1153 (39.5%)` | `174/297 (58.6%)` / `60.8%` | **`0/353 (0.0%)`** | **`36.5` / `65.2`** |
| **`qristal v0.2 Web` (`42ms` Realtime on `12.2MP`)** | `513/703 (73.0%)` | `197/229 (86.0%)` | `4/12 (33.3%)` | `303/461 (65.7%)` | `438/1153 (38.0%)` | `178/297 (59.9%)` / `62.2%` | **`0/353 (0.0%)`** | **`37.3` / `62.2`** |
| **Apple Vision** *(macOS CoreML / ANE ML)* | `635/703 (90.3%)` | `218/229 (95.2%)` | `9/12 (75.0%)` | `403/461 (87.4%)` | `642/1153 (55.7%)` | `180/297 (60.6%)` / `62.9%` | `0/353 (0.0%)` | `18.5` / `53.1` |
| **YOLOv8s-seg + ZXing** *(`24.0 MB` PyTorch ML)* | `575/703 (81.8%)` | `204/229 (89.1%)` | `3/12 (25.0%)` | `358/461 (77.7%)` | `770/1153 (66.8%)` | `208/297 (70.0%)` / `73.1%` | `0/353 (0.0%)`* | `87.9` / `130.2` |
| **ZXing-C++ v3.2.1 (`Full`)** *(Native C++20)* | `574/703 (81.7%)` | `211/229 (92.1%)` | `2/12 (16.7%)` | `350/461 (75.9%)` | `942/1153 (81.7%)` | `200/297 (67.3%)` / `70.3%` | `0/353 (0.0%)` | `1.1` / `35.0` |
| **Tencent WeChat QRCode** *(`1.04 MB` CNN+SR)* | `532/703 (75.7%)` | `184/229 (80.3%)` | `4/12 (33.3%)` | `337/461 (73.1%)` | `482/1153 (41.8%)` | `141/297 (47.5%)` / `49.5%` | `0/353 (0.0%)` | `17.1` / `173.2` |
| **rqrr v0.9.3** *(Native Rust)* | `367/703 (52.2%)` | `123/229 (53.7%)` | `2/12 (16.7%)` | `234/461 (50.8%)` | `350/1153 (30.4%)` | `158/297 (53.2%)` / `55.5%` | `0/353 (0.0%)` | `3.5` / `110.1` |
| **OpenCV v4.14 (`ArUco-QR`)** *(Native C++)* | `365/703 (51.9%)` | `115/229 (50.2%)` | `0/12 (0.0%)` | `235/461 (51.0%)` | `692/1153 (60.0%)` | `121/297 (40.7%)` / `42.4%` | `0/353 (0.0%)` | `8.3` / `386.5` |
| **jsQR v1.4.0** *(Pure JavaScript)* | `262/703 (37.3%)` | `167/229 (72.9%)` | `1/12 (8.3%)` | `92/461 (20.0%)` | `92/1153 (8.0%)` | `118/297 (39.7%)` / `41.3%` | `0/353 (0.0%)` | `33.1` / `1158.4` |

*\*Note: `YOLOv8s-seg` alone emitted false-positive bounding boxes on `69.5% (260/374)` of negative images before downstream Reed-Solomon rejection; `qristal v0.2` recorded `0 / 374 (0.0%)` false positives across all real-world, cross-symbology, and adversarial near-QR negatives.*

---

## License

Licensed under either of **Apache License, Version 2.0** or **MIT License** at your option.
