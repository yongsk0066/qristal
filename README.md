# qristal

[![CI](https://github.com/yongsk0066/qristal/actions/workflows/ci.yml/badge.svg)](https://github.com/yongsk0066/qristal/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust](https://img.shields.io/badge/rust-1.82%2B-orange.svg)](Cargo.toml)

**qristal 0.6.0** reads and generates QR codes. The Rust engine can read a camera frame, follow a symbol across frames and recover individual modules on a folded or curved surface. It can also return the coordinates, optical scores and verification steps behind a read.

[Download 0.6.0](https://github.com/yongsk0066/qristal/releases/tag/v0.6.0) · [Integration](docs/INTEGRATION.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Recovery contract](docs/RECOVERY_CONTRACT.md) · [Changes](CHANGELOG.md)

## Try a round trip

From this checkout, use Rust 1.82 or later. The two commands create and read a grayscale image.

```sh
cargo run --locked --release -p qristal-cli -- encode "qristal" --ec Q --out sample.pgm
cargo run --locked --release -p qristal-cli -- scan sample.pgm --deadline-ms 42 --max-symbols 1 --json
```

The scheduler checks the time between units of work. A 42 ms budget can end with an unfinished search. Work already running and the cost of returning a result can extend the elapsed time beyond the requested budget. Use `--deadline-ms 0` for a longer, bounded offline search.

## Choose an interface

| Use case | Entry point |
| --- | --- |
| Rust camera pipeline or image batch | [Vision engine](crates/qristal-vision/src/engine.rs) and [examples](docs/INTEGRATION.md) |
| QR encoding and Reed–Solomon recovery | [Codec](crates/qristal-codec/src/lib.rs) |
| Android CameraX or a Gray8 buffer | [Android AAR](packages/android/README.md) |
| Capture field examples and inspect a read | [Android field app](apps/field-android/README.md) |
| Browser or Node.js | [Web SDK and SIMD Wasm](packages/web/README.md) |
| C99 or another native language | [Header](crates/qristal-ffi/include/qristal.h) and [C example](crates/qristal-ffi/examples/smoke_c99.c) |
| Command-line and batch jobs | [CLI](crates/qristal-cli/src/main.rs) |

The seven Rust crates have no third-party crate dependencies. The Web SDK has no runtime npm dependencies. Android, the benchmark adapters and the training tools have separate build and runtime requirements.

## How a read works

1. Finder candidates produce competing poses. The engine checks inexpensive planar reads first.
2. An anytime scheduler allocates work across five stages, R0 through R4. It can inspect alignment marks, fit a mesh, correct phase or recover the integer addresses of a lattice. Some paths skip the rectified raster entirely.
3. The codec checks QR structure, parity and payload framing. Its constraints can direct the next optical measurement. A valid payload can still have inaccurate module positions.
4. With tracing enabled, inspect the samples used by the winning read. The [recovery contract](docs/RECOVERY_CONTRACT.md) explains coordinate order, missing stages, bounded searches and what may carry into a new exposure.

The default policy is **Analytic**. The optional **Learned** and **Adaptive** policies include fitted tables and trees compiled into the engine. They change proposals and the order of observations. The same verifier decides which reads pass. See the [policy guide](docs/OBSERVATION_POLICY.md) and [training tools](bench/training/README.md) for build flags, training data and comparisons.

## Measured results

In a paired M2 Max comparison, the readers processed the same 1,374 images twice using **Adaptive**. The table includes only matches returned by 42 ms. Each version had 3,492 targets and 2,748 calls. The Web row includes the synchronous wrapper around the Wasm calls.

| Endpoint | 0.5.0 | 0.6.0 | Mean time per call, ms |
| --- | ---: | ---: | ---: |
| Native | 2,363 | 2,566 | 19.53 → 18.32 |
| Wasm | 1,995 | 2,250 | 20.94 → 18.77 |
| Web | 1,987 | 2,250 | 21.42 → 19.23 |

Seven images containing 60 symbols each accounted for over half of the gains. The [benchmark report](docs/BENCHMARKS.md) gives the losses by profile, results with each image weighted equally and a separate four-run comparison. The first complete 0.6.0 standard run gave these **raw counts**, including late returns.

| Arena | 42 ms search | Offline |
| --- | ---: | ---: |
| Native | 1,328 / 1,746 | 1,579 / 1,746 |
| Wasm | 1,204 / 1,746 | 1,576 / 1,746 |

Grand standard matched 7,508 of 10,611 graded targets across 20,689 frames. The [Android study](docs/BENCHMARKS.md#android) observed more first reads of a moving code in the live app (14 → 24 of 24) and fewer on identical recorded inputs (21 → 19). The live app sampled more frequently. Measure the full call on the target device.

## Verification

The [formal runner](formal/verify-formal.mjs) checks 164 Lean statements, 192 finite replay vectors and five positive TLC models, with additional mutation and reachability controls. These checks cover the specified models. Floating-point image processing, the full scheduler and the mobile operating system require separate tests.

See [Contributing](CONTRIBUTING.md) for local checks and [Security](SECURITY.md) for reporting issues. Use either the [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE) license.
