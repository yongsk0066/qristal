# qristal Rust crates

qristal reads and generates QR symbols. Its vision engine can follow a camera stream and recover a module grid on folded or curved material. The default build uses analytic proposals. An optional fitted policy changes which observations the engine tries.

Start with the [Rust example](https://github.com/yongsk0066/qristal/blob/main/docs/INTEGRATION.md#rust) or the [command-line round trip](https://github.com/yongsk0066/qristal#try-a-round-trip). Choose a crate by the work your application needs.

| Crate | Responsibility |
| --- | --- |
| `qristal-vision` | Camera and image reads, geometry, optical sampling, scheduling and tracking |
| `qristal-codec` | Matrix encoding, bit layout, soft decoding and Reed–Solomon recovery |
| `qristal-hal` | Pixel views, numerical kernels, clocks, budgets and worker pools |
| `qristal-trace` | Stage records, sample provenance and wire serialization |
| `qristal-ffi` | Native C99 interface and engine lifetime |
| `qristal-cli` | File, batch and stream processing |
| `qristal-wasm` | Source for the SIMD128 module bundled with the Web SDK |

Use an engine per stream. Time limits are cooperative. Applications should check the returned symbols, search status and actual elapsed time separately. Traces can contain image and payload data. See the [recovery contract](https://github.com/yongsk0066/qristal/blob/main/docs/RECOVERY_CONTRACT.md) and [benchmark methods](https://github.com/yongsk0066/qristal/blob/main/docs/BENCHMARKS.md).

Licensed under MIT OR Apache-2.0.
