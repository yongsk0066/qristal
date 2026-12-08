# `dev.qristal:qristal-android` — Zero-Copy Native Android QR SDK

Zero-dependency pure-Rust QR restoration engine (`qristal`) packaged for Android (`arm64-v8a` NEON, `armeabi-v7a`, `x86_64`) with **zero YUV→RGB color conversion**, **zero camera pixel copies**, **zero JNI object-reflection overhead**, and **Android 15+ (API 35) 16 KB ELF page alignment**.

## Highlights

- **Zero-Copy CameraX `YUV_420_888` Ingest**: Passes `ImageProxy.planes[0].buffer` (`DirectByteBuffer` luma `Y` plane) with arbitrary `rowStride`, `pixelStride`, and `cropRect` directly into Rust (`ImageView::with_stride` / ARM64 NEON `vld2q_u8`) in ~15 ns.
- **Zero-Copy `Bitmap` Ingest**: Locks `Bitmap.Config.ARGB_8888` and `ALPHA_8` pixels in-place via `<android/bitmap.h>` (`AndroidBitmap_lockPixels`).
- **Zero-Reflection `QRS1`/`QRE1` Wire Bridge**: Writes compact binary results (`~300 B` steady-state) straight into a reusable `DirectByteBuffer`, keeping steady-state 60fps allocations near zero and making ProGuard/R8 consumer rules completely immune to Kotlin data-class obfuscation.
- **Sub-Millisecond Coroutine Preemption**: `QristalEngine.requestAbort()` writes an `AtomicBool` checked at every sub-millisecond rung checkpoint inside `AnytimeScheduler`, safely aborting in-flight frames before `imageProxy.close()`.
- **No Unnecessary Rotation Copy**: Decodes directly on unrotated sensor buffers and maps the 4 returned corner points onto `PreviewView` / Jetpack Compose `Canvas` via `QristalCoordinateTransform`.

## Quick Start (CameraX + Kotlin Coroutines)

```kotlin
val engine = QristalEngine.create()
val analyzer = QristalCameraXAnalyzer(
    engine = engine,
    options = QristalDecodeOptions(deadlineMs = 16, maxSymbols = 1),
    onDecoded = { output ->
        output.symbols.firstOrNull()?.let { sym ->
            Log.i("Qristal", "Decoded V${sym.version} (${sym.channel}): ${sym.text}")
        }
    }
)
imageAnalysis.setAnalyzer(Executors.newSingleThreadExecutor(), analyzer)
```

## Building Native Libraries (Android NDK)

```bash
# Cross-compile staticlib `libqristal_ffi.a` for each Android ABI (16 KB ELF alignment enabled)
cargo build --release --target aarch64-linux-android -p qristal-ffi
cargo build --release --target armv7-linux-androideabi -p qristal-ffi
cargo build --release --target x86_64-linux-android -p qristal-ffi
```
