# qristal field capture

Field app 0.2.0 uses the [Android SDK 0.6.0](../../packages/android/README.md).

The back camera reads QR codes on a square preview. Tap **저장** to keep the current analyzed frame or **미판독 저장** to keep an unreadable example. **자동 저장** saves the next stable encounter once. Select a row to inspect the SDK result, annotate a place or ground truth, replay the original grayscale input, or export the collection. **다른 각도 추가** starts a related manual capture.

## When the camera submits a frame

CameraX keeps the newest frame. The [analyzer](src/main/java/dev/qristal/field/FieldModel.kt) reads the same cropped luma plane as the SDK. Its [cadence controller](src/main/java/dev/qristal/field/Acquisition.kt) compares each callback with the last **admitted** frame. A quiet scene gets another opportunity after 85 ms. A scene change or local motion can admit a frame immediately. The motion test samples an array of 24 × 24 values and removes the mean change inside each of 64 patches. Two patches must each have a mean absolute residual of at least 32 luma levels.

A change, a new or lost target, or the first unresolved hypothesis can open a 250 ms acquisition interval. A repeat of the same verified target closes it. A static unresolved search cannot extend it on its own. Rebinding the lens resets the reference. Storage and duplicate suppression still depend on [encounters](src/main/java/dev/qristal/field/Encounters.kt).

The measurement log records `frameAdmission`, `throttledSincePrevious` and the sensor interval when available. A skipped callback has no SDK result. Separate time between exposures, analyzer wait and SDK wall time when measuring first acquisition.

## Build and install

Use JDK 17, the Android SDK with platform 35, build-tools 35.0.0, CMake 3.22.1 and NDK 27.0.12077973. Set `ANDROID_HOME` to the SDK and `JAVA_HOME` to JDK 17. Run these commands from the repository root.

```sh
rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
apps/field-android/build.sh
adb install -r apps/field-android/build/outputs/apk/debug/qristal-field-debug.apk
```

The script builds the three Rust static libraries and release AAR, then builds the app against that AAR. The APK uses a debug signature for device testing. Camera access is required at runtime. Location is optional. The manifest also declares `INTERNET` for map tiles. Android grants this permission at install time. Android can grant approximate or precise access. Run `QRISTAL_OBSERVATION=ADAPTIVE apps/field-android/build.sh` to build the field policy and its learned-lattice AAR together. The default invocation selects the Analytic build. Keep the app revision and archive digest with each run. Camera exposure and lens metadata depend on the device. Check the time alignment of available gyroscope and camera samples before using them to analyze motion.

## Field controls

- CameraX supplies the range of the zoom strip. The phone may blend or crop its cameras. Use the reported focal length and physical ID in the HUD or the capture details to identify the actual lens. The requested zoom and the Camera2 result are stored separately. Changing zoom clears intermediate decoder state while keeping duplicate suppression for the current encounter.
- Check the location badge before saving. A fix must precede the frame by at most 60 seconds. If the camera clock cannot be compared with the location clock, the reference is the analyzer start. Manual place annotations remain separate from the sensor fix.
- A 2:1 map previews the selected capture. With no recorded fix, the preview shows the other located records with an explicit warning. Tap the preview to open the complete map. Nearby pins are grouped and each record remains selectable. Use **전체 보기** to return to the full set.
- Map rendering requests the visible map area over HTTPS from [OpenStreetMap](https://operations.osmfoundation.org/policies/tiles/). The server sees the tile indices, which identify the viewed region, plus ordinary HTTP connection information. The app caches tiles and keeps the pin overlay usable when the basemap is unavailable. QR data, capture photos and SDK logs stay local unless the operator exports them. **외부 지도** passes the selected coordinate to the chosen map app.
- The detail view keeps a fixed area for loading, available results and unused stages. **확대** opens a viewer with pinch zoom, double tap and drag. Select an LLR cell there to inspect the archived value and its input coordinates. **SDK 기록 ↓** jumps to the already expanded logs. The displayed deadline comparison uses the observed SDK call duration, separate from search status and the internal timer.

The Android instrumentation suite exercises the installed AAR through the Kotlin API, including shutdown during concurrent calls, padded direct planes, bitmaps and winning sample coordinates. Build the app first, then run `apps/field-android/gradlew -p apps/field-android connectedDebugAndroidTest` on a connected phone or emulator.

For a controlled replay, `ArchivedSdkReplayTest` accepts a packed Gray8 file at `cache/qristal-fixture.gray8` in the debug app. Supply the runner arguments `fixtureWidth`, `fixtureHeight`, `fixtureSha256` and `payloadSha256`. It records ten 42 ms calls and one offline call in `cache/qristal-fixture-result.json`. Setting `winningCenters=1` checks the traced grid dimensions and exports its coordinates and LLRs as little-endian floats. The fixture must have a known payload and produce an offline trace with retained centers for that check. For held-out captures of uncertain readability, `allowOfflineMiss=1` records empty results as misses and still checks every returned payload against the supplied hash.

## Stored observations

Each save atomically publishes an app-private bundle with the exact cropped Gray8 input, its SHA-256, capture geometry, thumbnail and live SDK result. The live budget is 42 ms. An offline replay stores its own timing, RS and optical trace alongside the original observation. Export writes a ZIP through the Android document picker. It contains `manifest.jsonl`, `frames/<id>.gray8`, `thumbnails/<id>.jpg`, and trace arrays for reanalyzed samples. Sensor timestamps are stored as decimal nanosecond strings so JSON readers can preserve their precision.

## Inspect a capture

Choose **실시간** for the result captured during detection. **원본 재분석** runs a new offline search on the saved Gray8 frame. Use **재분석** to inspect that separate result. The channel, transpose flag, sample coordinates, likelihoods and corrected bytes all belong to the selected run. The engine can choose a different solution on replay.

- **원본** shows the unmodified Gray8 crop, rotated for display.
- **판독점** plots saved module centers in orange. Tap to switch between the crop and the full frame. Exposure integration uses reference positions for a multi-pixel measurement. If centers are missing the UI labels the available rectification controls or quadrilateral. The padded live brackets are display guides. Dashed segments indicate corner-only support. A step over five times the median spacing on its axis is flagged for inspection in the point viewer. The HUD can omit an unsupported arm without altering any saved coordinate.
- **정류** shows a recorded raster when available. A direct chart can sample only the apertures in rectified coordinates. **정류 좌표계 표본** and **전체 영상 미기록** indicate that the coordinates are known and the full image was not captured. The inspector never fills in the missing image with a new warp. Direct lattice measurements can skip rectification entirely.
- **LLR** maps the sampled floats to gray for inspection. Zero is orange and the display clips magnitudes at 1. Tap a cell to see its signed value, row, column and available source coordinates. Return to 판독점 to locate that cell. The stored tri-state threshold is a separate diagnostic.
- **복호** shows corrected data codewords and Reed–Solomon block counts. These are the result of decoding. No payload rendering is used to reconstruct the input.
- **경로** displays the recorded QRT2 sections. These can include unsuccessful observations, scheduler decisions and the optical support of a winning read. On registered curves, compare the original and accepted samples. The inspector accounts for the winning transpose when joining logical cells to detector-order evidence.

Schemas 5 and 6 export the available live arrays under `live/<id>/`, including `module-centers.f32le` (interleaved unrotated crop x/y in pixels), `module-llr.f32le`, and `rectified.gray8` for a recorded rectified input. Samples use decoder row order, including the winning transpose. Missing arrays stay missing. Schema 4 live records typically contain coordinates only. A saved replay cannot fill gaps in a live run.

Schema 6 stores `recovery.qrt2` when present and marks that run with `traceFormat = 6`. Runs without a receipt keep format 5. Export separates `live/<id>/` and `trace/<id>/`. Missing historical evidence stays marked as unavailable. Treat the ZIP as sensitive. It can include camera images, location, timestamps, sensor observations and QR contents.

## Measure a camera session

Tap 성능 측정 in the camera HUD to start, and 측정 종료 to finish. Leaving the camera also closes the measurement. The ZIP includes `measurements/<id>/session.json` and `frames.jsonl`. Each processed camera frame, including misses, has payload byte hashes, SDK stage timings, same-thread CPU time, wall time, luma copy time, sensor timestamp, analyzed frame interval, camera metadata when the capture timestamps match, and a cached device snapshot. Recovery measurements include stage intervals and the scheduler admission log when supplied by the SDK, even when a frame has no symbol. Snapshots are refreshed approximately every three seconds. Thermal status is the Android severity. Temperature and current are battery readings. Process CPU is a percentage of one core, and PSS is recorded in KiB. Camera timestamps are subtracted from elapsed realtime only when the camera declares that time base. The session records the intentional callback skips, completed analyses, written rows and logging queue drops. An interrupted recording retains its open status and any flushed rows. Raw images are retained for individually saved samples.

## Repeat the monitor test on macOS

Use the [optical plan](bench/optical_plan.py) to generate a local camera test. Run from the repository root with ImageMagick, Swift and Python 3 available. Set `OPENCV_CURVED` to the OpenCV Extra curved-image folder containing `dataset_config.json`. Select a new output folder for each run.

```sh
work=$(mktemp -d)
app=apps/field-android/bench
cargo run --locked --manifest-path bench/Cargo.toml --release \
  -p qristal-sim --example export_optical -- "$work/inputs"
magick mogrify -format png "$work"/inputs/*.pgm
python3 "$app/optical_plan.py" "$work/inputs" "$OPENCV_CURVED" "$work/plan.json"
swiftc "$app/OpticalDisplay.swift" -o "$work/display"
```

Connect one authorized test device, aim it at the left side of the built-in display and start **성능 측정**. Keep the camera view active. The following steps estimate clock offset over ADB and record presentation times.

```sh
python3 "$app/clock_sample.py" "$work/clock-before.json"
"$work/display" "$work/plan.json" "$work/scene-intervals.jsonl"
python3 "$app/clock_sample.py" "$work/clock-after.json"
```

On a POSIX host, add `--stream` to both clock commands to reuse one USB shell per sample set. Keep the same method on both builds. Inspect `halfRttMs` before comparing small time differences. It describes a synchronization round trip and does not measure display latency.

Stop recording and export the measurement. Copy `frames.jsonl` and `session.json` from that measurement into `$work` alongside the two clock samples and `scene-intervals.jsonl`. Pass the directory as one argument.

```sh
python3 "$app/score_optical.py" "$work"
```

The [local scorer](bench/score_optical.py) reports three populations. Keep the plan, build, device and budget with each result.

| Measure | Eligible calls |
|---|---|
| Frame accuracy and `onTimePresentations` | Exclude 250 ms at each end of the display. Count a single exact response within the SDK budget. |
| `firstOnTime75Ms` | Exclude 75 ms at each end, then time the first on-time exact result from display onset to SDK return. This uses the [0.5.0 field study](../../docs/BENCHMARKS_0_5.md#saved-gray8-and-live-camera) timing rule. Report the number acquired alongside the latency distribution. |
| `sessionSdkWallLate` | Count every SDK call, including transitions and misses. |

For each presentation, `initialExposure75Ms`, `untilWinningExposure75Ms` and `winningExposureToReturn75Ms` separate the initial wait, later exposures and final processing. The times depend on clock alignment. If the camera provides no capture offset the scorer uses the analyzer time. Check `strictPrefixCoverageComplete` before interpreting `strictPrefix75Presentations`, which also requires all eligible calls through the first acquisition to meet the budget. The legacy `firstExactAfter50ms` starts at 50 ms, excludes the final 250 ms and has no deadline filter.

For a digital control, the QRB3 stream command belongs to `qristal-bench`. This step reads the unique file-backed scenes in the plan. Use `--features adaptive-lattice` on the build line to compare with an Adaptive app.

```sh
cargo build --locked --release --manifest-path bench/Cargo.toml -p qristal-bench
bench/target/release/qristal-bench observation-policy
python3 "$app/digital_reference.py" "$work/plan.json" \
  bench/target/release/qristal-bench "$work/reference.json"
```
