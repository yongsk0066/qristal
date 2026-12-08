# qristal

[![CI](https://github.com/yongsk0066/qristal/actions/workflows/ci.yml/badge.svg)](https://github.com/yongsk0066/qristal/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust: 1.82+](https://img.shields.io/badge/rust-1.82%2B-orange.svg)](Cargo.toml)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-0%20crates%20%7C%200%20ML%20weights-brightgreen.svg)](Cargo.toml)
[![Targets](https://img.shields.io/badge/targets-NEON%20%7C%20AVX2%20%7C%20Wasm%20SIMD128%20%7C%20C99%20FFI-6e5494.svg)](docs/INTEGRATION.md)

**Zero-dependency, zero-weight Pure-Rust ISO/IEC 18004 QR Vision & Soft-Decision Algebraic Codec Engine.**

[**Architecture**](docs/ARCHITECTURE.md) · [**Benchmarks (`1,374` Images)**](docs/BENCHMARKS.md) · [**Integration Guide**](docs/INTEGRATION.md) · [**Web SDK (`@qristal/web`)**](packages/web/README.md) · [**Changelog**](CHANGELOG.md) · [**Contributing**](CONTRIBUTING.md)

---

`qristal` is a standalone computer-vision and algebraic error-correction workspace written in **100% pure Rust (`0` third-party crates, `0 B` neural-network weights)**. It runs the exact same Unified Anytime kernel across **Multi-Core Native (`aarch64-neon` / `x86_64-avx2`)**, **C99 FFI (`cdylib` / `staticlib`)**, **`#![no_std] + alloc` codec/HAL cores**, and **WebAssembly (`wasm32-simd128` + `@qristal/web` ESM SDK)**.

## Why `qristal`?

Existing QR engines force a trade-off between **classical geometric speed** and **heavy neural-network robustness**:

- **Classical scanners** (`ZXing-C++`, `OpenCV`, `rqrr`, `jsQR`) decode clean planar codes in milliseconds, but break down when 1–3 finder patterns are destroyed by glare/tearing, when paper is sharply creased or crumpled on curved bottles, or when soft specular glints exceed hard-decision Reed-Solomon bounds (`t`).
- **Machine-learning scanners** (`Apple Vision CoreML/ANE`, `YOLOv8s-seg`, `WeChat CNN+SR`) ship `1–24 MB` of model weights (or lock into proprietary OS frameworks), incur high inference latency or raw detector false-positive boxes, and still delegate decoding to hard-decision planar samplers.

`qristal` unifies **projective/differential geometry, spectral OTF restoration, and soft-decision $\text{GF}(2^8)$ algebraic coding** behind a single **4-Rung Anytime Marginal-Utility Scheduler**:

- **92.3% Real-World Camera Accuracy (`649 / 703`) at `0.0%` FPR (`0 / 374`)**: Surpasses **Apple Vision CoreML/ANE (`90.3%`)**, **YOLOv8s-seg + ZXing (`81.8%`)**, **ZXing-C++ v3.2.1 Full (`81.7%`)**, **WeChat CNN+SR (`75.7%`)**, and **`rqrr` (`52.2%`)** on a 1,374-image corpus (unresized `12.2 MP` `4032x3024` camera photos + 21-axis optical-limit sweeps).
- **Continuous Anytime Scaling (`16 ms` · `42 ms` · Offline)**: Zero `fast_mode` branches. Easy frames exit at `Rung 0` in **`~3.5 ms`** (`Suite A P50 = 11.2 ms`); hard frames promote promising hypotheses up to $C^0$ hinge homology, pose-local Wiener deblurring, `65x65` phase-locked surface PDEs, and `OSD-2` soft Reed-Solomon strictly within `BudgetTracker::can_afford_us`.
- **Zero Supply-Chain & Deployment Friction**: `0` external Rust crates, `0` npm runtime dependencies, `~348 KB` gzipped single-file `.wasm`, and a single-header C99 ABI (`include/qristal.h`).

---

## Architecture at a Glance

```mermaid
flowchart TD
    IN["Host Frame: Zero-Copy Strided ImageView&lt;'a&gt; (Gray8 | Rgba8 | Bgra8 | Nv12Y, up to 12.2 MP)"]
    BUD["BudgetTracker (Monotonic Microsecond Gate: 16ms | 42ms | Exhaustive Offline)"]

    subgraph P1["Pillar I: SensorPyramid &amp; Lazy Channel Bank (arena_pyramid.rs)"]
        DYAD["Streaming SIMD 2x2 Dyadic Cascade: L_sensor (12.2MP) → L0 (≤2048px) → L1 → L2 → L3"]
        CHAN["On-Demand Channels: Inverted | GL(2) Tilt | Q8 Log-Retinex HDR | 5dB Ring | Dot-Matrix"]
        OTF["Pose-Local ≤256x256 (Motion sinc × Defocus J1) OTF Wiener + Moiré Notch (&lt;0.9 ms)"]
        DYAD --> CHAN
        DYAD --> OTF
    end

    subgraph P2["Pillar II: AnytimeScheduler (scheduler.rs / engine.rs)"]
        PQ["Max-Utility Priority Queue: Utility = P_hit(posterior) / E[cost_us(next_rung)]"]
    end

    subgraph P34["Pillars III &amp; IV: 4-Rung Geometric-Algebraic Cascade (landmark_mesh.rs / qristal-codec)"]
        R0["Rung 0 (~0.2 ms): Seed DLT + Single-Finder Local Golay(18,6) + 5-Tap LLR + BM/GMD RS"]
        R1["Rung 1 (~2.2 ms): Camera-Space Multi-Alignments + Subpixel Edge Projection + GrayChase-II"]
        R2["Rung 2 (~4.5 ms): V1..V40 Multigrid Mesh + C0 Planar Hinge Homology + Local OTF Deblur + OSD-2"]
        R3["Rung 3 (~9.0 ms): 65x65 Quadrature Itoh Phase-Locked Surface PDE + SO(2) Cylinder"]
        R0 --> R1 --> R2 --> R3
    end

    OUT["Strict BCH(15,5) / Golay(18,6) + GF(2^8) RS Verified Payload + MDL Charset + Polygon-IoU Registry"]

    IN --> DYAD
    BUD --> PQ
    DYAD -->|"Coarse-First L3..L1 + L0 Pose Cliques (k ∈ 3..0)"| PQ
    CHAN --> PQ
    PQ <--> R0 & R1 & R2 & R3
    R2 <--> OTF
    R2 <-->|"Direct Strided Sub-Nyquist ROI"| IN
    R0 & R1 & R2 & R3 --> OUT
```

> Deep mathematical derivations and algorithmic invariants are documented in [**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md).

---

## Workspace Crates & Packages

| Crate / Package | Environment | Responsibility |
| :--- | :---: | :--- |
| [`crates/qristal-trace`](crates/qristal-trace) | `#![no_std]` | Zero-cost generic `TraceSink` (`NullTraceSink` compiles away to `0` instructions; `RecordingTraceSink` captures full multi-stage visual telemetry). |
| [`crates/qristal-hal`](crates/qristal-hal) | `#![no_std]` + optional `std` | Zero-copy strided `ImageView`, multi-ISA SIMD kernels (`aarch64-neon`, `wasm32-simd128`, `x86_64-avx2`, scalar), `NativeWorkStealingPool`, and `BudgetTracker`. |
| [`crates/qristal-codec`](crates/qristal-codec) | `#![no_std]` | Full ISO/IEC 18004 Model 2 encoder (`V1..V40`, 8-mask penalty optimizer), strict BCH/Golay decoders, `GF(2^8)` `BM/GMD/Chase-II/OSD-2` Reed-Solomon, JIS X 0208 & ECI tables, and MDL charset automaton. |
| [`crates/qristal-vision`](crates/qristal-vision) | Pure-Rust `std` | `SensorPyramid`, `AnytimeScheduler`, `PoseGraphState` (`CCL` + 5-Run + Jordan `TOPO`), `LandmarkCorrespondenceGraph`, $C^0$ Hinge Homology, 257-phase Lanczos-3 warper, and `SurfaceField` PDE. |
| [`crates/qristal-wasm`](crates/qristal-wasm) | `wasm32-unknown-unknown` | Zero-dependency resident linear-memory arena and `QRS1` binary wire bridge for single-call Wasm execution. |
| [`crates/qristal-ffi`](crates/qristal-ffi) | C99 `cdylib` / `staticlib` | Stable C ABI ([`include/qristal.h`](crates/qristal-ffi/include/qristal.h)) for C/C++, Swift, Kotlin/JNI, Python, Go, and native apps. |
| [`crates/qristal-cli`](crates/qristal-cli) | Native `std` CLI | Multi-core scanner (`qristal scan`), QR generator (`qristal encode` to PGM/SVG/terminal), and binary batch runner (`qristal bench-pack`). |
| [`packages/web`](packages/web) (`@qristal/web`) | TypeScript ESM | Zero-dependency Web/Node.js SDK wrapping `qristal_wasm.wasm` with `decodeRgba` / `decodeGray`, `encode`, and optional WebGPU pre-pass. |

---

## Verified Benchmark Summary (`1,374` Images)

Evaluated across **860 independent public real-camera images** (`BoofCV V2` 14 physical categories up to unresized `12.2 MP` `4032x3024`, `ZXing-C++`, `OpenCV`, `rqrr`) and **514 synthetic optical-limit & adversarial negative images** (21 physical sweep axes). See [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) for the complete 14-category and 21-axis breakdown.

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

## Build & Verify

Requires **Rust 1.82+** (zero system libraries required).

```bash
# 1. Run all 42 unit & integration tests across codec, hal, vision, ffi, and wasm
cargo test --release --workspace

# 2. Verify #![no_std] core compilation
cargo check -p qristal-trace -p qristal-hal -p qristal-codec --no-default-features

# 3. Build native CLI (`target/release/qristal`) and C99 FFI libraries (`libqristal_ffi.{dylib,so,dll,a}`)
cargo build --release -p qristal-cli -p qristal-ffi

# 4. Build WebAssembly SIMD128 binary (`~982 KB` raw / `~348 KB` gzip) for `@qristal/web`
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

// Encode an ISO/IEC 18004 Model 2 QR symbol (auto minimal version & optimal 8-mask penalty)
let qr = encode_str("https://github.com/yongsk0066/qristal", EncodeOptions::new(EcLevel::M)).unwrap();

// Decode from any zero-copy strided Gray8 / Rgba8 / Bgra8 / Nv12Y frame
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

### 2. Web & Node.js (`@qristal/web`)

```ts
import { QristalWebEngine } from '@qristal/web';

const engine = await QristalWebEngine.create();

// Single Wasm boundary call — supports unresized 12.2 MP photos & 24/60 fps camera streams
const out = engine.decodeRgba(imageData.data, imageData.width, imageData.height, {
  deadlineMs: 42,   // 0 = exhaustive offline, 42 = 24 fps realtime camera budget
  maxSymbols: 1,    // up to 128 for dense multi-QR walls
});

for (const sym of out.symbols) {
  console.log(sym.text, sym.corners);
}
```

### 3. Native CLI (`qristal`)

```bash
# Render to terminal Unicode half-blocks, SVG, or Netpbm PGM
./target/release/qristal encode "Hello, qristal!" --ec Q --out qr.svg

# Scan a PGM/PPM frame with JSON output and optional realtime budget
./target/release/qristal scan frame.ppm --deadline-ms 42 --max-symbols 16 --json
```

### 4. C99 FFI (`include/qristal.h`)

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

> Complete Web Worker camera recipes, Python/Swift/C++ FFI bindings, and `#![no_std]` embedded clock hooks are provided in [**`docs/INTEGRATION.md`**](docs/INTEGRATION.md).

---

## Documentation

- [**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md) — Mathematical & systems specification of the 4-Pillar Unified Anytime Engine, $C^0$ Hinge Homology, $65 \times 65$ Phase-Locked Surface PDE, and Soft-Decision `OSD-2` Reed-Solomon codec.
- [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) — Full `1,374`-image evaluation protocol, BoofCV V2 14-category breakdown, and 21-axis optical-physics cliff results.
- [**`docs/INTEGRATION.md`**](docs/INTEGRATION.md) — Multi-platform integration guide for Rust, Browser/Web Worker/WebGPU, C99/C++/Python/Swift FFI, and CLI batch packs.
- [**`packages/web/README.md`**](packages/web/README.md) — `@qristal/web` TypeScript API reference and binary wire format.
- [**`CONTRIBUTING.md`**](CONTRIBUTING.md) · [**`SECURITY.md`**](SECURITY.md) · [**`CHANGELOG.md`**](CHANGELOG.md)

---

## License

Dual-licensed under either of:

- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.
