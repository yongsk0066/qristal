package dev.qristal.android

import kotlin.math.abs

/** Signed weight for both (dx, dy) and (-dx, -dy) in the same L0 exposure. */
data class ExposureTap(val dx: Int, val dy: Int, val coefficient: Int)

/**
 * One completed motion observation. [plane] contains the actual unrectified
 * Gray8 pixels. It can be a rejected proposal even on a successful frame.
 * The sign of [motion] cannot be inferred from a symmetric integration.
 * [reduced] is populated only if the L0 source differs from the sensor frame.
 */
class ExposureEvidence internal constructor(
    val accepted: Boolean, val width: Int, val height: Int,
    val column: Int, val row: Int, val window: Int,
    val motion: Point2D, val peak: Float, val correlation: Double, val violations: Double,
    val marginX: Int, val marginY: Int, val divisor: Int, val center: Int,
    val taps: List<ExposureTap>, val coarse: Int, val native: Int?,
    val estimateUs: Long, val inverseUs: Long, val coarseUs: Long, val nativeUs: Long, val readUs: Long,
    val reduced: ByteArray, val plane: ByteArray,
) {
    init {
        require(width in 128..2048 && height in 128..2048 && window == 128)
        require(column in 0..width-window && row in 0..height-window)
        require(kotlin.math.hypot(motion.x, motion.y) in 1.0..24.0 && peak.isFinite() && peak > 0f)
        require(correlation in -1.000001..1.000001 && violations in 0.0..1.0)
        require(marginX in 0..(width-1)/2 && marginY in 0..(height-1)/2)
        require(divisor > 0 && (divisor and (divisor-1)) == 0)
        require(taps.isNotEmpty() && taps.all {
            it.dx in -marginX..marginX && it.dy in -marginY..marginY &&
                (it.dx != 0 || it.dy != 0) && it.coefficient != 0
        })
        require(center + taps.sumOf { 2L * it.coefficient } == divisor.toLong())
        val norm = abs(center.toLong()) + taps.sumOf { abs(2L * it.coefficient) }
        require(norm * 255 + divisor/2 <= Int.MAX_VALUE)
        require(coarse in 0..64 && (native == null || (native in 0..64 && coarse < 2)))
        require(!accepted || (native ?: coarse) >= 2)
        require(minOf(estimateUs, inverseUs, coarseUs, nativeUs, readUs) >= 0)
        require(plane.size == width*height && (reduced.isEmpty() || reduced.size == plane.size))
    }

    /** Replay the recorded filter at a single integer L0 pixel for audit. */
    fun recomputeAt(input: ByteArray, x: Int, y: Int): Int {
        val source = if (reduced.isEmpty()) input else reduced
        require(source.size == width*height && x in 0 until width && y in 0 until height)
        val i = y * width + x
        fun sample(p: Int) = source[p].toInt() and 255
        if (x < marginX || x >= width-marginX || y < marginY || y >= height-marginY) return sample(i)
        var sum = center * sample(i) + divisor/2
        for (t in taps) {
            val j = t.dx + width * t.dy
            sum += t.coefficient * (sample(i+j) + sample(i-j))
        }
        return (sum shr Integer.numberOfTrailingZeros(divisor)).coerceIn(0,255)
    }
}
