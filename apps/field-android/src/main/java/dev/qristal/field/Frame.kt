package dev.qristal.field

import android.os.Debug
import android.os.SystemClock
import org.json.JSONObject
import android.util.Base64
import androidx.camera.core.ImageProxy
import dev.qristal.android.DecodeOptions
import dev.qristal.android.DecodeResult
import dev.qristal.android.Point2D
import dev.qristal.android.QristalCoordinateTransform
import dev.qristal.android.QristalEngine
import kotlin.math.max

internal const val LIVE_BUDGET_MS = 42

internal data class Frame(
    val gray: ByteArray, val width: Int, val height: Int, val bufferWidth: Int, val bufferHeight: Int,
    val left: Int, val top: Int, val rowStride: Int, val pixelStride: Int, val rotation: Int,
    val timestampNs: Long, val wallMs: Long, val cameraId: String, val result: DecodeResult,
    val corners: List<Point2D>, val target: Target?, val signature: IntArray,
    val perf: JSONObject, val device: JSONObject?,
) {
    val symbol get() = result.symbols.firstOrNull()
}

internal fun readFrame(engine: QristalEngine, image: ImageProxy, cameraId: String, startNs: Long,
    perf: JSONObject, device: JSONObject?, capture: CaptureMetadata): Frame {
    val wall = System.currentTimeMillis()
    val crop = image.cropRect
    val width = crop.width()
    val height = crop.height()
    val plane = image.planes[0]
    val row = plane.rowStride
    val pixel = plane.pixelStride
    val buf = plane.buffer.duplicate()
    val offset = buf.position() + crop.top * row + crop.left * pixel
    val cpuStart = Debug.threadCpuTimeNanos()
    val processCpuStart = android.os.Process.getElapsedCpuTime()
    val sdkStart = SystemClock.elapsedRealtimeNanos()
    val result = engine.decodeDirectPlane(buf, width, height, row, pixel, planeOffsetBytes = offset,
        options = DecodeOptions(deadlineMs = LIVE_BUDGET_MS, withSamples = true, withRecovery = true))
    val sdkEnd = SystemClock.elapsedRealtimeNanos()
    val processCpuMs = android.os.Process.getElapsedCpuTime() - processCpuStart
    val cpuEnd = Debug.threadCpuTimeNanos()
    // The snapshot and the result share the exact samples, before this ImageProxy is closed.
    val gray = ByteArray(width * height)
    for (y in 0 until height) {
        val start = offset + y * row
        if (pixel == 1) {
            buf.position(start)
            buf.get(gray, y * width, width)
        } else for (x in 0 until width) gray[y * width + x] = buf.get(start + x * pixel)
    }
    val copyEnd = SystemClock.elapsedRealtimeNanos()
    val rotation = image.imageInfo.rotationDegrees
    val swap = rotation == 90 || rotation == 270
    val sym = result.symbols.firstOrNull()
    val corners = QristalCoordinateTransform.rotateCorners(sym?.corners.orEmpty(), width, height, rotation).map {
        Point2D(it.x / (if (swap) height else width), it.y / (if (swap) width else height))
    }
    val target = if (sym != null && corners.size == 4) {
        val key = Base64.encodeToString(sym.rawBytes, Base64.NO_WRAP) + "/" + sym.fnc1FirstPosition + "/" +
            sym.fnc1SecondIndicator + "/" + sym.structuredAppend + "/" + sym.segments.mapNotNull { it.eciDesignator }
        Target(key, corners.map { it.x }.average(), corners.map { it.y }.average(),
            max(corners.maxOf { it.x } - corners.minOf { it.x }, corners.maxOf { it.y } - corners.minOf { it.y }))
    } else null
    val signature = IntArray(64) { i ->
        val x = ((i % 8 * 2 + 1) * width / 16).coerceAtMost(width - 1)
        val y = ((i / 8 * 2 + 1) * height / 16).coerceAtMost(height - 1)
        gray[y * width + x].toInt() and 255
    }
    perf.put("analyzerStartNs", startNs).put("sdkStartNs", sdkStart).put("sdkEndNs", sdkEnd)
        .put("sdkWallUs", (sdkEnd - sdkStart) / 1000)
        .put("inputPlane", JSONObject()
            .put("imageWidth", image.width).put("imageHeight", image.height)
            .put("left", crop.left).put("top", crop.top).put("width", width).put("height", height)
            .put("rowStride", row).put("pixelStride", pixel).put("offsetBytes", offset)
            .put("rotationDegrees", rotation))
        .put("processCpuDuringSdkMs", processCpuMs).put("sdkThreadCpuUs", (cpuEnd - cpuStart) / 1000).put("copyUs", (copyEnd - sdkEnd) / 1000)
        .put("readWallUs", (SystemClock.elapsedRealtimeNanos() - startNs) / 1000)
        .put("capture", capture.take(image.imageInfo.timestamp))
    return Frame(gray, width, height, image.width, image.height, crop.left, crop.top, row, pixel, rotation,
        image.imageInfo.timestamp, wall, cameraId, result, corners, target, signature, perf, device)
}
