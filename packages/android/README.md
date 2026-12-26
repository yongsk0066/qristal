# qristal for Android

The 0.6.0 AAR supplies a Kotlin API and Rust libraries for arm64-v8a, armeabi-v7a and x86_64. The minimum Android API level is 24. The native libraries use 16 KiB segment alignment.

For a prebuilt SDK, download one [release AAR](https://github.com/yongsk0066/qristal/releases/tag/v0.6.0). Choose `qristal-v0.6.0-android-analytic.aar` for the default build or `qristal-v0.6.0-android-adaptive.aar` to enable the fitted policies. Verify its entry in `SHA256SUMS.txt`. Copy the selected file into the app module as `libs/qristal-android-release.aar` and use the dependencies below. You can skip the source build.

## Build and integrate

Use JDK 17, the Android SDK with platform 35, build-tools 35.0.0, CMake 3.22.1 and NDK 27.0.12077973. Set `ANDROID_HOME` and run from the repository root.

```sh
rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
apps/field-android/gradlew -p packages/android assembleRelease
```

Copy `packages/android/build/outputs/aar/qristal-android-release.aar` to your app module's `libs` directory. A Kotlin app using CameraX can declare the following dependencies.

```kotlin
dependencies {
    implementation(files("libs/qristal-android-release.aar"))
    implementation("androidx.camera:camera-core:1.4.1")
}
```

For a local Maven build, run `apps/field-android/gradlew -p packages/android publishToMavenLocal` and use `dev.qristal:qristal-android:0.6.0` with `mavenLocal()`. CameraX is supplied by the application. The [field app](../../apps/field-android/README.md) uses the AAR directly.

## Decode a camera stream

Reuse one `dev.qristal.android.QristalEngine` per stream. In this fragment, `imageAnalysis` is the bound CameraX use case and `executor` is a single-thread executor owned by the application.

```kotlin
val engine = QristalEngine()
val analyzer = QristalCameraXAnalyzer(
    engine = engine,
    options = DecodeOptions(deadlineMs = 42, maxSymbols = 1, withGeometry = true),
    onResult = { result, width, height, rotation ->
        // Post the preview update to the UI thread.
        // The analyzer closes the ImageProxy after this callback.
    }
)
imageAnalysis.setAnalyzer(executor, analyzer)
```

Stop new work with `imageAnalysis.clearAnalyzer()`. Drain queued callbacks, close the engine and shut down any executor you own. `requestAbort()` signals cooperative cancellation. `close()` blocks until active native users have finished and releases the handle. Encode and decode calls on a shared engine are serialized. Preserve the distinction between an exception, an empty result and a successful read. `SearchStatus.COMPLETE` includes an early accepted read.

The analyzer passes a direct Y plane and its crop to JNI. `decodeDirectPlane` accepts a direct buffer with row and pixel strides. The engine gathers strided luma as needed. `decodeByteArray` accepts heap data. Bitmap decoding locks ARGB_8888 or ALPHA_8 pixels during the call.

## Select a policy

The default build uses Analytic. Build both fitted options with the command below. It writes the same AAR filename. Save the AAR hash when comparing builds.

```sh
apps/field-android/gradlew -p packages/android -PqristalLearnedLattice=true assembleRelease
```

Select `ObservationPolicy.ADAPTIVE`, `LEARNED` or `ANALYTIC` when constructing the engine. Requesting an unavailable policy fails at creation. This example reads a sequence of packed Gray8 crops of equal dimensions.

```kotlin
val options = DecodeOptions(deadlineMs = 42, maxSymbols = 1, withRecovery = true)
QristalEngine(policy = ObservationPolicy.ADAPTIVE).use { engine ->
    for (pixels in frames) {
        val result = engine.decodeByteArray(pixels, width, height, options = options)
        val receipt = result.trace?.recovery?.toByteArray()
        // Keep any receipt with its source crop, timestamp and AAR identity.
    }
}
```

## Interpret a trace

`DecodeOptions` defaults to 30 ms, one symbol and no trace. The CameraX helper's own default is 28 ms. Set the budget explicitly for comparisons. The first applicable row below wins.

| Options enabled | Native mode | Evidence |
| --- | ---: | --- |
| `withRecovery` and `withTrace` | 5 | Full trace with QRT2 |
| `withRecovery` | 4 | Winning samples and QRT2, including recorded attempts on a miss |
| `withTrace` | 1 | Full trace, including preprocessing and finder proposals |
| `withSamples` | 3 | Winning samples and a raster only if consumed |
| `withGeometry` | 2 | Winning geometry, when available |
| None | 0 | Symbols, timing and search status |

QRS1 bytes 70 and 71 hold the revision and sampling flags. Revision 1 identifies the sampler and uses the high flag bit for transpose. Revision 2 adds QRT2. Legacy revision 0 cannot identify the sampler reliably. Modes 2 and 3 omit snapshots on misses.

For the first winning symbol, `moduleCenters[2*i]` and `moduleCenters[2*i+1]` locate `softLlr[i]` in the unrotated input crop when centers are present. Negative scores indicate dark cells. These arrays already follow decoder order. Map logical indices to raw [QRT2](src/main/kotlin/dev/qristal/android/RecoveryTrace.kt) indices with `recovery.inputIndex(i, trace.transposed)`. Check `trace.sampling` before interpreting an empty raster. An exposure-integrated measurement may use multiple taps around a reference center.

The plane API returns corners in input space. The CameraX analyzer rotates and optionally mirrors **corners** into upright space. Apply that transform once to trace positions before mapping to the preview. Four corners alone give no evidence of curvature along an edge.

The [recovery contract](../../docs/RECOVERY_CONTRACT.md) describes incomplete searches, registration, remeasurement, and the limits of a verifier result. An offline replay is a separate measurement.
