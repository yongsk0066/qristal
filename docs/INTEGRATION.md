# Integrating qristal 0.6.0

Use the [Rust API](#rust), [Android AAR](#android), [Web SDK](#web), [C99 ABI](#c99) or [CLI](#command-line) from the same checkout. You can also download the [0.6.0 release](https://github.com/yongsk0066/qristal/releases/tag/v0.6.0).

## Use the release files

Download the asset for your platform and `SHA256SUMS.txt`. Compare the matching entry against `shasum -a 256 <file>` on macOS or `sha256sum <file>` on Linux. For the Rust crates use the source tag. The commands below use a local checkout or a downloaded file and need no registry entry.

| File after the `qristal-v0.6.0-` prefix | Contents |
| --- | --- |
| Target triple with `.tar.gz` or `.zip` | CLI, C header, libraries, CMake and pkg-config metadata. The musl archive uses a static library. The universal macOS archive includes Intel and Apple Silicon. |
| `android-analytic.aar` or `android-adaptive.aar` | Choose one. Both bundle arm64-v8a, armeabi-v7a and x86_64. Use the Adaptive archive for the fitted policies and select the policy when opening the engine. |
| `web.tgz` | Install with `npm install ./qristal-v0.6.0-web.tgz`. This includes the Analytic Wasm module. |
| `web-analytic.wasm` or `web-adaptive.wasm` | Standalone Wasm modules for a custom loader. Keep the wrapper and binary at the same version. |

## Choose a budget and policy

Use one engine per stream. For independent still-image evaluations, create a fresh engine per image. Reusing a registered track can change the work needed for a frame.

| Request | Engine behavior |
| --- | --- |
| 16 ms | Short camera search, fewer hypothesis evaluations |
| 42 ms | Longer camera search with time reserved for return |
| 0 ms | Bounded offline search, up to 650 ms for one symbol or 1,500 ms for multiple symbols in the deadline constructor |

The engine checks elapsed time, cancellation and work estimates at cooperative boundaries. An operation already running can overrun the budget. Measure the complete call on the target device. Count empty returns, search status and deadline overruns separately. A search can end normally on its first accepted symbol.

The default is **Analytic**. The **Learned** and **Adaptive** policies add fitted proposals. Enabling support and choosing a policy are separate steps for Rust, C and Android. The Wasm module fixes its policy at build time. See the [recovery contract](RECOVERY_CONTRACT.md) for the exact scope of verification.

## Rust

Create a binary crate beside the `qristal` checkout and add the dependency below. Rust 1.82 or later is required.

```toml
[dependencies]
qristal-vision = { path = "../qristal/crates/qristal-vision", version = "0.6.0" }
```

The example encodes a QR, renders it into a packed Gray8 buffer and reads it with a trace. The quiet zone is four modules on each side.

```rust
use qristal_vision::{
    encode_str, DecodeConfig, EncodeOptions, ImageView, RecordingTraceSink, StdClock,
    VisionEngine,
};

fn main() {
    let qr = encode_str("qristal", EncodeOptions::default()).unwrap();
    let pitch = 8;
    let side = (qr.size + 8) * pitch;
    let mut pixels = vec![255u8; side * side];
    for (i, &cell) in qr.modules.iter().enumerate() {
        if cell == 0 {
            continue;
        }
        let x = (4 + i % qr.size) * pitch;
        let y = (4 + i / qr.size) * pitch;
        for row in y..y + pitch {
            let start = row * side + x;
            pixels[start..start + pitch].fill(0);
        }
    }
    let view = ImageView::gray8(&pixels, side, side).unwrap();
    let mut engine = VisionEngine::new();
    let mut trace = RecordingTraceSink::new();
    let config = DecodeConfig::realtime_42ms();
    let result = engine.decode_with_trace(view, &config, &StdClock::new(), &mut trace);
    let snapshot = trace.into_snapshot();
    println!("{:?}  {} samples", result.status, snapshot.soft_llr.len());
    for symbol in result.symbols {
        println!("{}  {}", symbol.channel, symbol.payload.text);
    }
}
```

Use `ImageView::with_stride` for padded buffers. Pass a `BudgetPolicy::from_deadline_ms(deadline_ms, max_symbols)` in `DecodeConfig` for custom budgets. Use `decode` when no diagnostic snapshot is needed. For explicit worker and cancellation control, pass a pool, trace sink and `Some(&AtomicBool)` to `decode_with_pool_trace_and_abort`. Collect the trace on the original invocation. A second call may use different observations.

If your adapter copies the image before core entry, `VisionEngine::decode_with_control` accepts a `FrameControl` with `preparation_us` and an optional `abort_flag`. Pass the original policy and the measured preparation time once. Reducing the requested deadline yourself as well would charge twice and can select a different evaluation limit. A direct view has no transfer to charge.

To opt in, add `features = ["learned-lattice"]` to the dependency and construct `VisionEngine::with_lattice_policy(qristal_vision::LatticePolicy::Adaptive)`. For embedded work, the trace, HAL and codec crates support `no_std` with `alloc` and default features disabled. Choose the codec's `decode` and `encode` features as needed.

## Android

Set up JDK 17 and the SDK and NDK versions listed in the [AAR guide](../packages/android/README.md). From the repository root, build an AAR with the optional policies.

```sh
rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
apps/field-android/gradlew -p packages/android -PqristalLearnedLattice=true assembleRelease
```

Use `QristalEngine(policy = ObservationPolicy.ADAPTIVE)` in Kotlin. `DecodeOptions(deadlineMs = 42, maxSymbols = 1, withRecovery = true)` requests the actual samples and a QRT2 receipt. For an overlay alone use `withGeometry = true`. The camera analyzer rotates symbol corners, while traces remain in unrotated crop coordinates. Keep the engine alive until camera callbacks have drained.

The [field app](../apps/field-android/README.md) records observations and optional sensor metadata. `QRISTAL_OBSERVATION=ADAPTIVE apps/field-android/build.sh` builds both components with matching options.

## Web

Use `npm --prefix packages/web run build` to build the ESM wrapper against the committed Analytic module. For a local test package run `npm pack` inside `packages/web`. The [Web SDK](../packages/web/README.md) includes a runnable round trip and the Adaptive rebuild commands.

Worker threads help keep camera UI responsive. Decode calls are synchronous. Keep at most one pending camera frame if the capture rate exceeds the read rate. Inspect `engine.observationPolicy`, `result.searchStatus` and `result.trace?.sampling`. The Web reader takes QRS1 revisions 0 and 1.

With the bundled binary, a positive Web deadline includes buffer preparation and transfer into Wasm. `timings.totalUs` starts inside the engine. To measure the full synchronous call, bracket `decodeRgba` or `decodeGray` with `performance.now()`. Neither clock measures how long the camera frame waited in your queue. The [Web SDK](../packages/web/README.md#reading-a-camera-frame) also describes the compatibility path.

## C99

The [public header](../crates/qristal-ffi/include/qristal.h) and [C99 example](../crates/qristal-ffi/examples/smoke_c99.c) define the ABI. Build and run the example on Linux or macOS from the repository root.

```sh
cargo build --release --locked -p qristal-ffi
cc -std=c99 -O2 -Wall -Wextra -Werror \
  crates/qristal-ffi/examples/smoke_c99.c -I crates/qristal-ffi/include \
  target/release/libqristal_ffi.a -lpthread -ldl -lm -o smoke_c99
./smoke_c99
```

Use `--features learned-lattice` for a library that accepts all four construction codes. Policy 0 resolves to Learned in that library and Analytic in the standard build. Select 2 or 4 explicitly for matched comparisons.

| Operation | Host obligation |
| --- | --- |
| `qristal_engine_create` or `qristal_engine_create_with_policy` | Check for null. Codes are 0 for default, 2 for Analytic, 3 for Learned and 4 for Adaptive. |
| `qristal_decode_image` | Serialize access. Supply a valid pixel allocation for all rows. Free the owned result with `qristal_decode_result_free`. |
| `qristal_engine_prepare_decode` | Optional. With the host admission lock held, clear a previous abort before admitting one decode. This preserves a cancellation arriving between admission and the native call. |
| `qristal_engine_request_abort` | Signal the current decode while keeping the handle alive. A subsequent unprepared decode resets a transient abort. |
| `qristal_engine_failed` | Retire a failed handle after an intercepted Rust panic. |
| `qristal_engine_shutdown` and `qristal_engine_destroy` | Stop admitting work, signal sticky shutdown, join all native users and then destroy the handle once. |
| `qristal_encode_utf8` | Free the matrix with `qristal_encode_result_free`. Use `qristal_encode_wire` for binary payloads. |

### Strided input and owned results

`qristal_decode_planar_wire` supports Gray8 with independent row and pixel strides. For positive dimensions and explicit strides the minimum readable span in bytes is `(height - 1) * row_stride + (width - 1) * pixel_stride + 1`. Check arithmetic and the last row against the actual buffer. Use a pixel stride of four for packed RGBA8 or BGRA8. Keep input and output allocations distinct. The caller owns their lifetimes.

The return value is the serialized length. Check zero for failure. If the destination was null or too small, retrieve the existing result from `qristal_engine_wire_ptr` and `qristal_engine_wire_len`. Copy it before the next operation or handle destruction. Retrying the decode would create a new observation.

| `with_trace` | QRS1 evidence |
| ---: | --- |
| 0 | Result only |
| 1 | Full diagnostic trace |
| 2 | First winning geometry |
| 3 | First winning samples |
| 4 | Samples plus QRT2, including recorded attempts on a miss |
| 5 | Full diagnostic trace plus QRT2 |

Modes 2 and 3 omit a trace on a miss. Use a revision 2 reader for QRT2. See the [writer](../crates/qristal-trace/src/wire/recovery.rs) and [Android parser](../packages/android/src/main/kotlin/dev/qristal/android/RecoveryTrace.kt). As in Rust, preserve raw payload bytes independently of text conversion.

## Command line

```sh
cargo build --locked --release -p qristal-cli
target/release/qristal encode "qristal" --ec Q --out sample.pgm
target/release/qristal scan sample.pgm --deadline-ms 42 --max-symbols 1 --json
```

The [CLI](../crates/qristal-cli/src/main.rs) also writes SVG and reads binary PGM, PPM or raw input with explicit dimensions. `bench-pack` consumes QRB1 batches. See the [benchmark guide](BENCHMARKS.md) for the separate benchmark workspace, graders, streaming protocols and corpus requirements.
