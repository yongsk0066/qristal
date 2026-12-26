package dev.qristal.field

import java.nio.ByteBuffer
import kotlin.math.abs

/** Valid only during the CameraX callback. Both the change detector and SDK see this exact crop. */
internal class LumaCrop(
    source: ByteBuffer, val width: Int, val height: Int,
    val row: Int, val pixel: Int, val left: Int, val top: Int,
) {
    val buffer: ByteBuffer = source.duplicate()
    val offset = buffer.position() + top * row + left * pixel
    val signature = IntArray(64) { i ->
        val x = (i % 8 * 2 + 1) * width / 16
        val y = (i / 8 * 2 + 1) * height / 16
        buffer.get(offset + y * row + x * pixel).toInt() and 255
    }

    // Put the 3×3 neighborhood of each scene sample in contiguous slots.
    // Absolute reads also handle a cropped, interleaved plane with row padding.
    fun sampleMotion(out: ByteArray) {
        for (y in 0 until 24) {
            val src = offset + (2 * y + 1) * height / 48 * row
            val dst = (y / 3) * 72 + (y % 3) * 3
            for (x in 0 until 24) {
                out[dst + (x / 3) * 9 + x % 3] = buffer.get(src + (2 * x + 1) * width / 48 * pixel)
            }
        }
    }

    fun snapshot(): ByteArray {
        val gray = ByteArray(width * height)
        for (y in 0 until height) {
            val start = offset + y * row
            if (pixel == 1) {
                buffer.position(start)
                buffer.get(gray, y * width, width)
            } else for (x in 0 until width) gray[y * width + x] = buffer.get(start + x * pixel)
        }
        return gray
    }
}

internal fun differentScene(a: IntArray, b: IntArray): Boolean =
    a.indices.sumOf { abs(a[it] - b[it]) } > a.size * 16

/**
 * Runs on the single KEEP_ONLY_LATEST analyzer. Never retain an image or enqueue an extra read.
 * Compare with the last admitted frame so slow movement accumulates across skipped callbacks.
 * Scene change can open a burst. A static, unresolved search cannot keep renewing one.
 */
internal class AcquisitionCadence {
    private var lastScene: IntArray? = null
    private var lastStart = 0L
    private var burstUntil = 0L
    private var lastKey: String? = null
    private var searching = false

    private var reference = ByteArray(64 * 9)
    private var current = ByteArray(64 * 9)

    enum class Reason { FIRST, CHANGE, MOTION, ACQUIRE, PERIODIC }

    // The full-frame average dilutes a small translating symbol. Remove each
    // patch's mean change to discount exposure drift. Require two patches so
    // a single bright reflection cannot keep the analyzer at camera rate.
    private fun localMotion(): Boolean {
        var active = 0
        for (i in current.indices step 9) {
            var sum = 0
            for (j in i until i + 9) sum += delta(j)
            var residual = 0
            for (j in i until i + 9) residual += abs(9 * delta(j) - sum)
            if (residual >= 9 * 9 * 32 && ++active == 2) return true
        }
        return false
    }

    private fun delta(j: Int) = (current[j].toInt() and 255) - (reference[j].toInt() and 255)

    fun admit(now: Long, crop: LumaCrop): Reason? {
        crop.sampleMotion(current)
        val reason = admit(now, crop.signature, lastScene != null && localMotion()) ?: return null
        val temp = reference
        reference = current
        current = temp
        return reason
    }

    fun admit(now: Long, scene: IntArray, moving: Boolean = false): Reason? {
        val previous = lastScene
        val reason = when {
            previous == null -> Reason.FIRST
            differentScene(previous, scene) -> Reason.CHANGE
            moving -> Reason.MOTION
            now < burstUntil -> Reason.ACQUIRE
            now - lastStart >= IDLE_MS -> Reason.PERIODIC
            else -> return null
        }
        if (reason == Reason.CHANGE || reason == Reason.MOTION) burstUntil = now + ACQUIRE_MS
        lastStart = now
        lastScene = scene
        return reason
    }

    fun observed(key: String?, evidence: Boolean) {
        val pending = key == null && evidence
        when {
            key != lastKey || (pending && !searching) -> burstUntil = lastStart + ACQUIRE_MS
            key != null -> burstUntil = lastStart
        }
        lastKey = key
        searching = pending
    }

    private companion object {
        const val IDLE_MS = 85L
        const val ACQUIRE_MS = 250L
    }
}
