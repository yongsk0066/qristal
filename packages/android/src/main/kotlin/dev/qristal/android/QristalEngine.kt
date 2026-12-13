package dev.qristal.android

import android.graphics.Bitmap
import android.media.Image
import dev.qristal.android.internal.QristalNative
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets

class EngineClosedException internal constructor() : IllegalStateException("QristalEngine has already been closed")

/**
 * Reusable Rust-backed `qristal` QR vision & ISO/IEC 18004 codec engine for Android.
 *
 * Threading model:
 * - Each `QristalEngine` instance owns internal Rust scratch workspaces and a reusable
 *   `DirectByteBuffer` for zero-reflection `QRS1`/`QRE1` binary wire decoding.
 * - Decode/encode calls are serialized via an instance lock; [requestAbort] uses a separate handle lock and is safe
 *   to invoke from any thread (e.g., UI lifecycle pause or CameraX shutdown).
 * - Always call [close] (or Kotlin `.use { ... }`) to release native memory deterministically.
 */
class QristalEngine @JvmOverloads constructor(
    initialWireCapacityBytes: Int = DEFAULT_WIRE_CAPACITY_BYTES,
    val policy: ObservationPolicy = ObservationPolicy.DEFAULT,
) : Closeable {
    private val handleLock = Any()
    private val decodeLock = Any()

    private var wireBuf: ByteBuffer = ByteBuffer.allocateDirect(
        initialWireCapacityBytes.coerceAtLeast(16 * 1024)
    )

    private var nativeHandle: Long = (if (policy == ObservationPolicy.DEFAULT)
        QristalNative.nativeCreate() else QristalNative.nativeCreateWithPolicy(policy.code)).also { h ->
        check(h != 0L) { "Native engine unavailable for policy $policy" }
    }

    /**
     * Cooperatively cancels an in-flight decode without waiting for the decode lock.
     */
    fun requestAbort() = synchronized(handleLock) {
        if (nativeHandle != 0L) QristalNative.nativeRequestAbort(nativeHandle)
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
        planeOffsetBytes: Int = plane.position(),
        options: DecodeOptions = DecodeOptions(),
    ): DecodeResult = synchronized(decodeLock) {
        val h = requireOpenHandle(forDecode = true)
        require(plane.isDirect) {
            "decodeDirectPlane requires a direct ByteBuffer; use decodeByteArray for heap buffers"
        }
        val step = if (format == PixelFormat.GRAY8) pixelStride.toLong().coerceAtLeast(1L) else 4L
        val span = (width.toLong() - 1L) * step + if (format == PixelFormat.GRAY8) 1L else 4L
        val stride = if (rowStride == 0) span else rowStride.toLong()
        require(width > 0 && height > 0 && pixelStride >= 0 && stride >= span &&
            planeOffsetBytes >= 0 && span <= plane.limit().toLong() - planeOffsetBytes &&
            height - 1L <= (plane.limit().toLong() - planeOffsetBytes - span) / stride) { "Invalid direct plane layout or limit" }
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
            traceMode = options.traceMode,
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
            planeOffsetBytes = yPlane.buffer.position() + offset,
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
        val h = requireOpenHandle(forDecode = true)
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
            traceMode = options.traceMode,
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
        val h = requireOpenHandle(forDecode = true)
        var written = QristalNative.nativeDecodeBitmap(
            handle = h,
            bitmap = bitmap,
            deadlineMs = options.deadlineMs,
            maxSymbols = options.maxSymbols,
            traceMode = options.traceMode,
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
                    traceMode = options.traceMode,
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
        check(written != -2) { "Native encoder failed internally; recreate this engine" }
        require(written >= 16) { "qristal encode failed for payload (${payload.size} bytes)" }
        ensureWireCopied(h, written)
        WireReader.parseEncodeWire(wireBuf, written)
    }

    private fun readDecodeWire(handle: Long, written: Int): DecodeResult {
        check(written != -2) { "Native decoder failed internally; recreate this engine" }
        require(written > 0) { "Native decoder rejected the input plane or output buffer" }
        ensureWireCopied(handle, written)
        return WireReader.parseDecodeWire(wireBuf, written)
    }

    private fun ensureWireCopied(handle: Long, requiredBytes: Int) {
        if (requiredBytes > wireBuf.capacity()) {
            var nextCap = wireBuf.capacity().coerceAtLeast(16 * 1024)
            while (nextCap < requiredBytes) {
                nextCap = if (nextCap > Int.MAX_VALUE / 2) requiredBytes else nextCap * 2
            }
            wireBuf = ByteBuffer.allocateDirect(nextCap)
            val copied = QristalNative.nativeCopyLastWire(handle, wireBuf)
            check(copied == requiredBytes) {
                "Failed to copy native wire buffer ($copied != $requiredBytes)"
            }
        }
    }

    private fun requireOpenHandle(forDecode: Boolean = false): Long = synchronized(handleLock) {
        if (nativeHandle == 0L) throw EngineClosedException()
        if (forDecode) QristalNative.nativePrepareDecode(nativeHandle)
        nativeHandle
    }

    override fun close() {
        val handle = synchronized(handleLock) {
            val live = nativeHandle
            if (live != 0L) {
                nativeHandle = 0L
                QristalNative.nativeShutdown(live)
            }
            live
        }
        synchronized(decodeLock) {
            if (handle != 0L) QristalNative.nativeDestroy(handle)
        }
    }

    companion object {
        private const val DEFAULT_WIRE_CAPACITY_BYTES = 128 * 1024
    }
}
