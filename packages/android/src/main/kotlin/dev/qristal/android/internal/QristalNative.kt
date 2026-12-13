package dev.qristal.android.internal

import android.graphics.Bitmap
import java.nio.ByteBuffer

/**
 * Low-level JNI bridge bound to `libqristal_jni.so` (`packages/android/src/main/cpp/qristal_jni.c`).
 */
internal object QristalNative {
    init {
        System.loadLibrary("qristal_jni")
    }

    @JvmStatic
    external fun nativeCreate(): Long

    @JvmStatic
    external fun nativeCreateWithPolicy(policy: Int): Long

    @JvmStatic
    external fun nativeDestroy(handle: Long)

    @JvmStatic
    external fun nativeShutdown(handle: Long)

    @JvmStatic
    external fun nativePrepareDecode(handle: Long)

    @JvmStatic
    external fun nativeRequestAbort(handle: Long)

    @JvmStatic
    external fun nativeDecodeDirectPlane(
        handle: Long,
        planeBuf: ByteBuffer,
        planeOffsetBytes: Int,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int,
        format: Int,
        deadlineMs: Int,
        maxSymbols: Int,
        traceMode: Int,
        outWireBuf: ByteBuffer?,
    ): Int

    @JvmStatic
    external fun nativeDecodeByteArray(
        handle: Long,
        pixels: ByteArray,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int,
        format: Int,
        deadlineMs: Int,
        maxSymbols: Int,
        traceMode: Int,
        outWireBuf: ByteBuffer?,
    ): Int

    @JvmStatic
    external fun nativeDecodeBitmap(
        handle: Long,
        bitmap: Bitmap,
        deadlineMs: Int,
        maxSymbols: Int,
        traceMode: Int,
        outWireBuf: ByteBuffer?,
    ): Int

    @JvmStatic
    external fun nativeEncode(
        handle: Long,
        payload: ByteArray,
        isRawBytes: Boolean,
        ecLevel: Int,
        versionOrZero: Int,
        maskOrNeg1: Int,
        emitUtf8Eci: Boolean,
        outWireBuf: ByteBuffer?,
    ): Int

    @JvmStatic
    external fun nativeCopyLastWire(
        handle: Long,
        outWireBuf: ByteBuffer,
    ): Int
}
