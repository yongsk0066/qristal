# qristal 0.5.0 measurements

The two public reports use **Adaptive** on an Apple M2 Max, macOS 27.3, Rust 1.100.0 and Node 26.15.0. The checked-in Web binary and the default Rust build use **Analytic**. Camera and saved-frame observations below cover one Samsung SM-S938N. These three experiments answer different questions.

| Question | Measurement | What counts |
| --- | --- | --- |
| How many instances are found in a scene? | [Arena JSON](../bench/baselines/v0.5.0-benchmark.json) | Matches to the scene's payload or spatial annotations |
| How often are the expected bytes recovered across conditions? | [Grand standard JSON](../bench/baselines/v0.5.0-grand-standard.json) | Graded positives, with exploratory items and negative stress reported separately |
| Can the caller use a read by the deadline? | [Device and host diagnostics](#deadline-diagnostics) | Exact return with no wrong output and wall time at most 42,000 µs |

Arena and Grand count results under the requested search setting. They do not discard late calls. A zero deadline requests a bounded offline search. See [time accounting](ARCHITECTURE.md#time-cancellation-and-successive-frames).

This is the historical 0.5.0 report. For current results see the [0.6.0 measurements](BENCHMARKS.md). Reproduce the older figures from the corresponding source revision.

## Arena

The [external corpus](../bench/datasets.lock.json) contributes 860 images, the [synthetic set](../bench/synthetic-514.lock.json) another 514. Together they contain 1,746 positive QR instances. Of the 374 negative images, 353 belong to the strict set. Each qristal profile had zero misdecodes, duplicate or extra emissions and false positives in this run.

| Engine | Setting | Matches / 1,746 | Recall | Throughput p50 / p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| Native | 42 ms | 1,228 | 70.33% | 11.47 / 39.04 |
| Native | Offline | 1,571 | 89.98% | 11.73 / 650.22 |
| Wasm SIMD128 | 42 ms | 1,003 | 57.45% | 16.00 / 39.05 |
| Wasm SIMD128 | Offline | 1,567 | 89.75% | 16.76 / 650.38 |

The [grader](../bench/crates/qristal-bench/src/lib.rs) distinguishes exact labels from polygon localization. For polygons, it removes duplicate predictions and uses Hungarian assignment to maximize the number of eligible one-to-one matches before spatial agreement. A localization match alone gives no evidence of exact text. The JSON separates throughput from isolated timing. Third-party rows come from cached results where available. Do not treat those timings as simultaneous measurements.

The reference and earlier candidate were private development snapshots with the same external data lock. They have no corresponding release tags. The reference runner (SHA-256 prefix `137b57056c4c`) used its source default, Analytic. The earlier candidate (`25b21ca465e4`) recorded Adaptive. The 0.5.0 measurement used `6cdc069b9d75`. These comparisons include policy changes. The historical 0.3.0 JSON at the end of this page describes a different experiment.

For the original regression investigation, Native offline scored 1,482 in the reference, 1,476 in the earlier candidate and 1,571 in this run. The improvement in total coexists with losses in individual categories. For example, the BoofCV curved subset went from 57 to 56. The [0.6 plan](ROADMAP.md) calls for retaining both directions of the difference.

A second run through the regression command used the same engine sources, input lock and Adaptive Wasm during concurrent local validation. Native matched 1,158 at 42 ms and 1,569 offline. Wasm matched 995 and 1,563. Both had zero wrong, extra and false returns. This run took 241.59 s versus 182.73 s for the reference report. Different host load and a separate Native build limit attribution. The JSON above preserves the original measurement.

## Grand standard

The [pinned shards](../bench/grand-datasets.lock.json) produced 20,689 evaluations across 5,089 distinct source hashes. The standard offline run matched **7,468 / 10,611** graded positives (70.38%) with zero misdecodes. The mean across 1,561 clusters was 71.25%, with a reported lower 95% bound of 70.24%. Repeated image scales and related captures are dependent.

A second Adaptive offline run during concurrent validation matched 7,431 / 10,611, with zero misdecodes and zero alerts on the 10,000 stress inputs. The 37 fewer matches came from the three smallest QR Scan Difficulty scales. Offline search still has a time limit. These totals describe individual runs.

| Track | Exact matches | Interpretation |
| --- | ---: | --- |
| Broken QR | 20 / 26 | Another 78 lack a checkable label. Sixteen had exploratory detections. |
| QR-DN1.0 | 1,324 / 2,250 | One, voted and quad views scored 283, 435 and 606 of 750 each. |
| QR Scan Difficulty, five scales | 4,818 / 7,000 | 1,389, 1,373, 1,249, 554 and 253 at 1,920, 1,280, 640, 320 and 224 px. |
| QR Scan Difficulty, factor ladders | 1,306 / 1,335 | Seventeen factors at 1,280 px. |

The [25 QR-DN reference labels](../bench/qrdn10-test-targets.json) were checked with ZXing-C++ and OpenCV. The runner verifies the manifest digest before using the test views. For Broken QR the public reports omit `text` and `rawBytesHex` from exploratory detections. Coordinates and counts remain available. This also applies to the older report in this checkout. Its historical scores are unchanged.

The separate adversarial stress test produced 0 alerts in 10,000 generated negatives. The one-sided 95% Clopper–Pearson upper bound is about 0.02995% under the binomial model. Neither this interval nor the verification ledger bounds errors on arbitrary camera input.

### Synthetic probes

| Fixed experiments | 16 ms | 42 ms | Offline |
| --- | ---: | ---: | ---: |
| Axes 22–25, multiple folds, glints, phase discontinuities, tilt and blur | 28 / 28 | 28 / 28 | 28 / 28 |
| Axes 26–27, multi-block damage and low-pitch optical blur | 3 / 14 | 8 / 14 | 12 / 14 |

Axis 22 uses sequential piecewise-affine updates. Axis 28 uses transported 3D hinge rotations in the [simulator](../bench/crates/qristal-sim/src/lib.rs). All four Axis 28 cases passed the separate offline regression test. These small fixed experiments are useful for reproducing a failure. They cannot estimate performance on unseen folds.

## Deadline diagnostics

These are development comparisons. They use different inputs from the public totals above. The saved bytes, camera frames and individual device logs are outside the repository.

### High-resolution images

Two passes over the same 92 full-resolution surface photographs (mostly 4,000 × 3,000 or 4,608 × 3,456) used a fresh engine per image and the same scoring rule. Build order was reversed on the second pass. This single-symbol harness explicitly selected Learned on the reference (`c58bcda5b2ba`), Adaptive on the earlier candidate (`b0aff2fab16a`) and each stated policy on the final executable (`3f2479260b50`). The prefixes identify local executable SHA-256 digests. The comparison changes the whole policy, including proposals and admission.

| Native host configuration | Pass 1 | Pass 2 | p95 in ms, pass 1 / 2 |
| --- | ---: | ---: | ---: |
| Reference | 82 | 82 | 39.07 / 39.08 |
| Earlier candidate | 63 | 62 | 39.03 / 39.03 |
| 0.5.0 Analytic | 89 | 88 | 28.09 / 29.34 |
| 0.5.0 Adaptive | 92 | 92 | 18.22 / 17.45 |

Both Adaptive passes recovered the 26 original losses with zero wrong or late calls. With the long edge reduced to 960 pixels both policies scored 91 / 92 twice. Large footprints can now use a filtered detector grid while the reader samples the source image.

In other 42 ms host checks, Adaptive scored 494 / 512 on fresh simulated folds and 1,332 / 2,276 on a mixed external set. One external miss took 48.704 ms. The external case stayed unread in 32 isolated retries without another overrun.

### Saved Gray8 and live camera

We compared two Adaptive field builds at 42 ms on the same SM-S938N. The prior candidate is the development APK before the final resolution, geometry and timing fixes (SHA-256 prefix `5c44b0812778`). The 0.5.0 test APK is `9cbdbfdfe488`. These identify local test installations. Replaying saved images controls the pixels. The rear camera saw repeated displays at 1× for the live test, so successive builds received different exposures.

| Saved inputs | Prior candidate, two runs | 0.5.0, two runs |
| --- | ---: | ---: |
| Cold, 530 positives per run | 529, 529 | 529, 516 |
| Continuous, same 530 in order | 530, 530 | 530, 529 |
| New field captures, 21 single-code references | 14, 14 | 21, 20 |

Each 530-image pass also included 22 negatives. No wrong, false or late returns occurred in these saved-input runs. Of 24 new captures, one multi-code image and two without expected bytes were excluded from single-code scoring. Thirteen of the 21 had an independent reader match. Eight use the stored reference only. This small selected sample has limited value for estimating accuracy in the wild.

| Live camera measure | Prior candidate, 2 runs | 0.5.0, 3 runs |
| --- | ---: | ---: |
| Exact and on time, positive frames | 1,018 / 1,059 | 1,526 / 1,593 |
| Negative alerts | 0 / 44 | 0 / 67 |
| Positive presentations acquired | 85 / 86 | 126 / 129 |
| Axis 22 L7 frames | 65 / 65 | 97 / 97 |
| All SDK calls over 42 ms, including transitions | 0 / 2,255 | 1 / 3,380 |
| All-call p95 / max, ms | 39.328 / 40.953 | 39.307 / 42.922 |

The run order was new, new, prior, prior, new. Frame and presentation scores exclude the first and last 250 ms of each display. Neither arm returned wrong bytes in these scored windows. One of 1,660 scored calls exceeded 42 ms in the new build. It is the same call counted in the 3,380-call total. The miss stopped during R4 graph preparation, before a new address solve. The engine took 42.645 ms and the caller measured another 0.277 ms. Two clean runs did not predict the third.

For time to first read, use the first on-time correct exposure at least 75 ms from either display boundary. Measure from display onset to SDK return. Eligible acquisitions were 85 / 86 and 128 / 129. Median / p95 time on those acquisitions was 229.83 / 631.97 ms and 235.79 / 481.75 ms, respectively. L7 median / p95 rose from 229.34 / 299.71 to 246.39 / 387.90 ms across just four and six presentations. Repeated frames in a presentation are correlated. A 42 ms call budget covers only part of this delay.

### Geometry on curved symbols

A successful decode can hide a bad extrapolation. The following values are maximum center errors in source pixels against simulator truth. The three cases were chosen for large historical errors among successful reads.

| Curl case | Prior candidate | 0.5.0 initial grid | 0.5.0 accepted grid |
| --- | ---: | ---: | ---: |
| 0351 | 56.404 | 56.480 | 1.512 |
| 0380 | 69.712 | 69.712 | 1.343 |
| 0453 | 598.040 | 57.008 | 1.746 |

Compare the last two columns to isolate the second optical measurement. For 0453 most of the change occurred before that step. Across 5,179 centers in the three cases, errors over 10 px fell from 484 to zero. Reference geometry was supplied to the evaluator only.

On a broader 768-image simulation set, 627 decoded. Of these, 123 accepted a second measurement. For their 173,123 centers the pooled RMS fell from 3.46 to 0.71 px and p95 from 6.56 to 1.31 px. Errors over 10 px fell from 3,880 to 45. Across **all** 627 successful reads the largest error was still 30.80 px. Two related sets had maxima above 52 px. These runs share a simulator family and were used in development. They leave physical accuracy on new surfaces open.

## Reproduce the public runs

Use a Rust toolchain with the Wasm target, Node with TypeScript support, `sharp` in `bench/` and `uv` for QR-DN parquet ingestion. Run from the project root. Save work under `target` to preserve the tracked Analytic Wasm and reference reports.

```sh
rustup target add wasm32-unknown-unknown
npm --prefix bench install --no-save --package-lock=false sharp
mkdir -p target/measure
RUSTFLAGS="-C target-feature=+simd128" cargo build --locked \
  -p qristal-wasm --target wasm32-unknown-unknown --profile wasm-release \
  --features adaptive-lattice
node bench/run-arena.mjs --workers 5 --adaptive-lattice \
  --wasm-file target/wasm32-unknown-unknown/wasm-release/qristal_wasm.wasm \
  --out target/measure/arena.json
node bench/run-grand.mjs --tier standard --workers 5 --adaptive-lattice \
  --out target/measure/grand.json
cargo test --locked --release --manifest-path bench/Cargo.toml \
  -p qristal-bench --features adaptive-lattice axis28_rigid_so3
```

* [Arena](../bench/run-arena.mjs) requires a prepopulated `QRISTAL_BENCH_CACHE`. Place the pinned checkouts and BoofCV data under `external-qr-datasets/` and the 514 rendered files in `competitor-arena/synthetic-514/`. The manifests alone do not include those images. The runner verifies the external Merkle root. Third-party observations under `competitor-arena/results/` are optional.
* `node bench/run-grand.mjs --tier regression` delegates to Arena. Supply the same `--adaptive-lattice`, `--wasm-file`, `--workers` and `--out` arguments as in the Arena command above. The standard Grand tier runs Native only.
* [Grand](../bench/run-grand.mjs) fetches sources on a cache miss and stores shards in `QRISTAL_GRAND_CACHE` or `bench/.cache/grand/`. Upstream availability and access terms apply. Both runners write to `bench/.cache/reports/` by default. Grand includes only channel and coordinates for each ungraded discovery. The optional `--include-exploratory-payloads` flag is for private analysis. Keep such reports out of Git.
* Check `observationPolicy` in both reports and `wasmObservationPolicy` in Arena. For Analytic, omit `--adaptive-lattice` and use the default Wasm file. Recompute both arms on the same host and label repeated inputs. Wall times, deadline-limited scores and the optional competitor rows can vary.

The [older Arena](../bench/baselines/v0.3.0-benchmark.json) and [older Grand](../bench/baselines/v0.3.1-grand-standard.json) files retain their historical labels and grader semantics. The field tests and optical diagnostics need separate input archives. See the [recovery contract](RECOVERY_CONTRACT.md#reproducing-and-interpreting-measurements) for how to capture and validate a trace.
