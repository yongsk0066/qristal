package dev.qristal.android.internal;

import java.nio.ByteBuffer;

/**
 * Desktop JVM JNI declaration mirroring `QristalNative.kt` so CI can compile and run
 * `packages/android/src/main/cpp/qristal_jni.c` against `libqristal_ffi.a` on Linux/macOS OpenJDK.
 */
public final class QristalNative {
    public static native long nativeCreate();

    public static native void nativeDestroy(long handle);

    public static native void nativeRequestAbort(long handle);

    public static native int nativeDecodeDirectPlane(
        long handle,
        ByteBuffer planeBuf,
        int planeOffsetBytes,
        int width,
        int height,
        int rowStride,
        int pixelStride,
        int format,
        int deadlineMs,
        int maxSymbols,
        boolean withTrace,
        ByteBuffer outWireBuf
    );

    public static native int nativeDecodeByteArray(
        long handle,
        byte[] pixels,
        int width,
        int height,
        int rowStride,
        int pixelStride,
        int format,
        int deadlineMs,
        int maxSymbols,
        boolean withTrace,
        ByteBuffer outWireBuf
    );

    public static native int nativeEncode(
        long handle,
        byte[] payload,
        boolean isRawBytes,
        int ecLevel,
        int versionOrZero,
        int maskOrNeg1,
        boolean emitUtf8Eci,
        ByteBuffer outWireBuf
    );

    public static native int nativeCopyLastWire(
        long handle,
        ByteBuffer outWireBuf
    );
}
