package dev.qristal.android

import android.graphics.Bitmap
import android.media.Image
import dev.qristal.android.internal.QristalNative
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Reusable, zero-copy pure-Rust `qristal` QR vision & ISO/IEC 18004 codec engine for Android.
 *
 * Threading model:
 * - Each `QristalEngine` instance owns internal Rust scratch workspaces and a reusable
 *   `DirectByteBuffer` for zero-reflection `QRS1`/`QRE1` binary wire decoding.
 * - Decode/encode calls are serialized via an instance lock; [requestAbort] is lock-free and safe
 *   to invoke from any thread (e.g., UI lifecycle pause or CameraX shutdown).
 * - Always call [close] (or Kotlin `.use { ... }`) to release native memory deterministically.
 */
class QristalEngine(
    initialWireCapacityBytes: Int = DEFAULT_WIRE_CAPACITY_BYTES,
) : Closeable {
    private val closed = AtomicBoolean(false)
    private val decodeLock = Any()

    @Volatile
    private var nativeHandle: Long = QristalNative.nativeCreate().also { h ->
        check(h != 0L) { "Failed to allocate native QristalEngine" }
    }

    private var wireBuf: ByteBuffer = ByteBuffer.allocateDirect(
        initialWireCapacityBytes.coerceAtLeast(16 * 1024)
    )

    /**
     * Thread-safe, lock-free cooperative cancellation signal for an in-flight decode call.
     */
    fun requestAbort() {
        val h = nativeHandle
        if (h != 0L && !closed.get()) {
            QristalNative.nativeRequestAbort(h)
        }
    }

    /**
     * Zero-copy decode of a direct [ByteBuffer] pixel plane (e.g., CameraX `ImageProxy.planes[0]`
     * `YUV_420_888` Y-luma plane with arbitrary `rowStride`, `pixelStride`, and `planeOffsetBytes`).
     */
    fun decodeDirectPlane(
        plane: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int = width,
        pixelStride: Int = 1,
        format: PixelFormat = PixelFormat.GRAY8,
        planeOffsetBytes: Int = 0,
        options: DecodeOptions = DecodeOptions(),
    ): DecodeResult = synchronized(decodeLock) {
        val h = requireOpenHandle()
        require(plane.isDirect) {
            "decodeDirectPlane requires a direct ByteBuffer; use decodeByteArray for heap buffers"
        }
        val written = QristalNative.nativeDecodeDirectPlane(
            handle = h,
            planeBuf = plane,
            planeOffsetBytes = planeOffsetBytes,
            width = width,
            height = height,
            rowStride = rowStride,
            pixelStride = pixelStride,
            format = format.ffiCode,
            deadlineMs = options.deadlineMs,
            maxSymbols = options.maxSymbols,
            withTrace = options.withTrace,
            outWireBuf = wireBuf,
        )
        readDecodeWire(h, written)
    }

    /**
     * Zero-copy decode directly from an Android `android.media.Image` (`YUV_420_888` Y-plane),
     * automatically respecting `image.cropRect` via byte offset without copying pixels.
     */
    fun decodeYuv420Image(
        image: Image,
        options: DecodeOptions = DecodeOptions(),
    ): DecodeResult {
        val yPlane = image.planes[0]
        val crop = image.cropRect
        val width = if (crop != null && crop.width() > 0) crop.width() else image.width
        val height = if (crop != null && crop.height() > 0) crop.height() else image.height
        val rowStride = yPlane.rowStride
        val pixelStride = yPlane.pixelStride
        val offset = if (crop != null && (crop.top > 0 || crop.left > 0)) {
            crop.top * rowStride + crop.left * pixelStride
        } else {
            0
        }
        return decodeDirectPlane(
            plane = yPlane.buffer,
            width = width,
            height = height,
            rowStride = rowStride,
            pixelStride = pixelStride,
            format = PixelFormat.GRAY8,
            planeOffsetBytes = offset,
            options = options,
        )
    }

    /**
     * Decodes a heap [ByteArray] (`GRAY8`, `RGBA8`, or `BGRA8`).
     */
    fun decodeByteArray(
        pixels: ByteArray,
        width: Int,
        height: Int,
        rowStride: Int = 0,
        pixelStride: Int = 1,
        format: PixelFormat = PixelFormat.GRAY8,
        options: DecodeOptions = DecodeOptions(),
    ): DecodeResult = synchronized(decodeLock) {
        val h = requireOpenHandle()
        val written = QristalNative.nativeDecodeByteArray(
            handle = h,
            pixels = pixels,
            width = width,
            height = height,
            rowStride = rowStride,
            pixelStride = pixelStride,
            format = format.ffiCode,
            deadlineMs = options.deadlineMs,
            maxSymbols = options.maxSymbols,
            withTrace = options.withTrace,
            outWireBuf = wireBuf,
        )
        readDecodeWire(h, written)
    }

    /**
     * Zero-copy decode of an Android [Bitmap] via `AndroidBitmap_lockPixels`.
     * Automatically falls back to a temporary `ARGB_8888` copy only if the input is `HARDWARE` or
     * `RGB_565`.
     */
    fun decodeBitmap(
        bitmap: Bitmap,
        options: DecodeOptions = DecodeOptions(),
    ): DecodeResult = synchronized(decodeLock) {
        val h = requireOpenHandle()
        var written = QristalNative.nativeDecodeBitmap(
            handle = h,
            bitmap = bitmap,
            deadlineMs = options.deadlineMs,
            maxSymbols = options.maxSymbols,
            withTrace = options.withTrace,
            outWireBuf = wireBuf,
        )
        if (written == -1) {
            val converted = bitmap.copy(Bitmap.Config.ARGB_8888, false)
                ?: throw IllegalArgumentException("Failed to convert Bitmap to ARGB_8888")
            try {
                written = QristalNative.nativeDecodeBitmap(
                    handle = h,
                    bitmap = converted,
                    deadlineMs = options.deadlineMs,
                    maxSymbols = options.maxSymbols,
                    withTrace = options.withTrace,
                    outWireBuf = wireBuf,
                )
            } finally {
                converted.recycle()
            }
        }
        readDecodeWire(h, written)
    }

    /**
     * Encodes a UTF-8 string into an ISO/IEC 18004 QR matrix.
     */
    fun encode(
        text: String,
        options: EncodeOptions = EncodeOptions(),
    ): EncodedMatrix = encodeInternal(
        payload = text.toByteArray(StandardCharsets.UTF_8),
        isRawBytes = false,
        options = options,
    )

    /**
     * Encodes raw binary bytes into an ISO/IEC 18004 QR matrix (Byte mode).
     */
    fun encodeBytes(
        bytes: ByteArray,
        options: EncodeOptions = EncodeOptions(),
    ): EncodedMatrix = encodeInternal(
        payload = bytes,
        isRawBytes = true,
        options = options,
    )

    private fun encodeInternal(
        payload: ByteArray,
        isRawBytes: Boolean,
        options: EncodeOptions,
    ): EncodedMatrix = synchronized(decodeLock) {
        val h = requireOpenHandle()
        val written = QristalNative.nativeEncode(
            handle = h,
            payload = payload,
            isRawBytes = isRawBytes,
            ecLevel = options.ecLevel.wireCode,
            versionOrZero = options.version,
            maskOrNeg1 = options.mask,
            emitUtf8Eci = options.emitUtf8Eci,
            outWireBuf = wireBuf,
        )
        require(written >= 16) { "qristal encode failed for payload (${payload.size} bytes)" }
        ensureWireCopied(h, written)
        WireReader.parseEncodeWire(wireBuf, written)
    }

    private fun readDecodeWire(handle: Long, written: Int): DecodeResult {
        if (written <= 0) {
            return DecodeResult(
                symbols = emptyList(),
                hypothesisEvaluations = 0,
                timings = TimingsUs(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                trace = null,
            )
        }
        ensureWireCopied(handle, written)
        return WireReader.parseDecodeWire(wireBuf, written)
    }

    private fun ensureWireCopied(handle: Long, requiredBytes: Int) {
        if (requiredBytes > wireBuf.capacity()) {
            var nextCap = wireBuf.capacity().coerceAtLeast(16 * 1024)
            while (nextCap < requiredBytes) {
                nextCap = nextCap shl 1
            }
            wireBuf = ByteBuffer.allocateDirect(nextCap)
            val copied = QristalNative.nativeCopyLastWire(handle, wireBuf)
            check(copied == requiredBytes) {
                "Failed to copy native wire buffer ($copied != $requiredBytes)"
            }
        }
    }

    private fun requireOpenHandle(): Long {
        check(!closed.get() && nativeHandle != 0L) { "QristalEngine has already been closed" }
        return nativeHandle
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            val h = nativeHandle
            if (h != 0L) {
                QristalNative.nativeRequestAbort(h)
            }
            synchronized(decodeLock) {
                val live = nativeHandle
                nativeHandle = 0L
                if (live != 0L) {
                    QristalNative.nativeDestroy(live)
                }
            }
        }
    }

    companion object {
        private const val DEFAULT_WIRE_CAPACITY_BYTES = 128 * 1024
    }
}
