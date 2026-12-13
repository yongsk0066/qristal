package dev.qristal.android

import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy

/**
 * Pure coordinate mapper transforming decoded QR corners from raw CameraX sensor buffer space
 * (`rotationDegrees` = 0/90/180/270) into upright display / PreviewView normalized or pixel space.
 */
object QristalCoordinateTransform {
    /**
     * Rotates a point `(x, y)` in raw sensor crop coordinates `(srcWidth x srcHeight)` clockwise by
     * `rotationDegrees` (`0`, `90`, `180`, or `270`) into upright image coordinates.
     */
    fun rotatePoint(
        point: Point2D,
        srcWidth: Int,
        srcHeight: Int,
        rotationDegrees: Int,
        mirrorX: Boolean = false,
    ): Point2D {
        val deg = ((rotationDegrees % 360) + 360) % 360
        val rotated = when (deg) {
            90 -> Point2D(srcHeight - point.y, point.x)
            180 -> Point2D(srcWidth - point.x, srcHeight - point.y)
            270 -> Point2D(point.y, srcWidth - point.x)
            else -> point
        }
        if (!mirrorX) return rotated
        val uprightWidth = if (deg == 90 || deg == 270) srcHeight else srcWidth
        return Point2D(uprightWidth - rotated.x, rotated.y)
    }

    /**
     * Maps all 4 QR corner points from raw CameraX sensor crop space into upright image space.
     */
    fun rotateCorners(
        corners: List<Point2D>,
        srcWidth: Int,
        srcHeight: Int,
        rotationDegrees: Int,
        mirrorX: Boolean = false,
    ): List<Point2D> = corners.map {
        rotatePoint(it, srcWidth, srcHeight, rotationDegrees, mirrorX)
    }
}

/**
 * Zero-copy CameraX [ImageAnalysis.Analyzer] backed by [QristalEngine].
 *
 * Reads `ImageProxy.planes[0]` (`YUV_420_888` Y-luma plane) directly via `GetDirectBufferAddress`
 * without allocating a `Bitmap` or copying pixels into Kotlin/Java heap, applies `cropRect` via
 * zero-copy pointer offset, and guarantees `imageProxy.close()` on every code path.
 */
class QristalCameraXAnalyzer(
    private val engine: QristalEngine,
    private val options: DecodeOptions = DecodeOptions(deadlineMs = 28, maxSymbols = 1),
    private val mirrorFrontCamera: Boolean = false,
    private val onResult: (result: DecodeResult, uprightWidth: Int, uprightHeight: Int, rotationDegrees: Int) -> Unit,
) : ImageAnalysis.Analyzer {

    override fun analyze(imageProxy: ImageProxy) {
        try {
            val yPlane = imageProxy.planes[0]
            val crop = imageProxy.cropRect
            val srcWidth = if (crop.width() > 0) crop.width() else imageProxy.width
            val srcHeight = if (crop.height() > 0) crop.height() else imageProxy.height
            val rowStride = yPlane.rowStride
            val pixelStride = yPlane.pixelStride
            val offsetBytes = if (crop.top > 0 || crop.left > 0) {
                crop.top * rowStride + crop.left * pixelStride
            } else {
                0
            }

            val raw = try { engine.decodeDirectPlane(
                plane = yPlane.buffer,
                width = srcWidth,
                height = srcHeight,
                rowStride = rowStride,
                pixelStride = pixelStride,
                format = PixelFormat.GRAY8,
                planeOffsetBytes = yPlane.buffer.position() + offsetBytes,
                options = options,
            ) } catch (_: EngineClosedException) { return }

            val rot = imageProxy.imageInfo.rotationDegrees
            val uprightW = if (rot == 90 || rot == 270) srcHeight else srcWidth
            val uprightH = if (rot == 90 || rot == 270) srcWidth else srcHeight

            val transformed = if (raw.symbols.isEmpty() || (rot == 0 && !mirrorFrontCamera)) {
                raw
            } else {
                raw.copy(
                    symbols = raw.symbols.map { sym ->
                        sym.copy(
                            corners = QristalCoordinateTransform.rotateCorners(
                                corners = sym.corners,
                                srcWidth = srcWidth,
                                srcHeight = srcHeight,
                                rotationDegrees = rot,
                                mirrorX = mirrorFrontCamera,
                            )
                        )
                    }
                )
            }
            onResult(transformed, uprightW, uprightH, rot)
        } finally {
            imageProxy.close()
        }
    }
}
