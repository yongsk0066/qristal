package dev.qristal.android

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot

/** Pixel-center indices on the measured L0 plane. Right and bottom are exclusive. */
data class CellFootprint(val left: Int, val top: Int, val right: Int, val bottom: Int) {
    val cx get() = (left + right - 1) * 0.5
    val cy get() = (top + bottom - 1) * 0.5
}

/** Before the codec transpose. A null finderErrors denotes an extrapolated location. */
data class RegisteredCellGrid(
    val origin: Point2D,
    val u: Point2D,
    val v: Point2D,
    val finderErrors: IntArray?,
    val correlation: Float?,
    val streamSupport: Float?,
    val paritySupport: FloatArray,
    val input: FloatArray,
)

/**
 * Exact area integration on the L0 raster. [sources] share logical addresses.
 * Disjoint appearances are combined under a conditional common-message
 * hypothesis. Correlation and parity agreement are vetoes, not confidence
 * intervals. All entry points take sampling order. Map a decoded cell with
 * [RecoveryTrace.inputIndex] first.
 */
data class CellEvidence(
    val size: Int,
    val width: Int,
    val height: Int,
    val radius: Double,
    val samplingUs: Long,
    val associationUs: Long,
    val verificationUs: Long,
    val checkUs: Long,
    val coherence: FloatArray,
    val sources: List<RegisteredCellGrid>,
) {
    fun footprint(source: Int, cell: Int): CellFootprint {
        require(cell in 0 until size * size)
        val g = sources[source]
        val c = cell % size
        val r = cell / size
        val x = g.origin.x + c * g.u.x + r * g.v.x
        val y = g.origin.y + c * g.u.y + r * g.v.y
        return CellFootprint(
            ceil(x - radius).toInt().coerceIn(0, width),
            ceil(y - radius).toInt().coerceIn(0, height),
            (floor(x + radius).toInt() + 1).coerceIn(0, width),
            (floor(y + radius).toInt() + 1).coerceIn(0, height),
        )
    }

    /** Reproduce the arithmetic used by the engine, including Float rounding. */
    fun combinedLlr(cell: Int): Float {
        require(cell in 0 until size * size)
        val s = sources.first().input[cell]
        if (coherence.isNotEmpty()) return s * coherence[cell] * coherence[cell]
        if (sources.size == 1) return s
        var sum = 0f
        for (source in sources) sum += source.input[cell]
        return sum
    }

    internal fun verify() {
        require(size in 21..177 && (size - 17) % 4 == 0)
        require(width in 1..65535 && height in 1..65535 && radius.isFinite() && radius > 0.0)
        require(samplingUs >= 0 && associationUs >= 0 && verificationUs >= 0 && checkUs >= 0)
        require(sources.size in 1..6 && sources.first().finderErrors != null)
        val repeat = sources.size > 1
        if (repeat) require(sources.count { it.finderErrors != null } >= 2)
        require(coherence.isEmpty() || (!repeat && coherence.size == size * size && coherence.all { it in 0f..1f }))
        val a = sources.first()
        val pitch = hypot(a.u.x, a.u.y)
        require(pitch.isFinite() && pitch >= 3.0)
        require((a.u.x == 0.0 || a.u.y == 0.0) && a.u.x == a.v.y && a.u.y == -a.v.x)
        require(abs(radius - pitch * (if (repeat) 1.0 / 3.0 else 0.46)) <= 1e-9)
        sources.forEachIndexed { k, g ->
            require(g.u == a.u && g.v == a.v)
            require(g.origin.x in -0.5..width - 0.5 && g.origin.y in -0.5..height - 0.5)
            g.finderErrors?.let { require(it.size == 3 && it.all { e -> e in 0..49 }) }
            require(g.input.size == size * size && g.input.all { it.isFinite() && abs(it) <= 5.80f })
            require(g.paritySupport.size == a.paritySupport.size)
            if (repeat) {
                require(g.correlation != null && g.correlation in 0f..1.001f)
                require(g.streamSupport != null && g.streamSupport in 0f..1.001f)
                require(g.paritySupport.isNotEmpty() && g.paritySupport.all { it in 0f..1.001f })
                for (j in 0 until k) {
                    val b = sources[j]
                    require(maxOf(abs(b.origin.x - g.origin.x), abs(b.origin.y - g.origin.y)) >= pitch * (size - 0.05))
                }
            } else require(g.correlation == null && g.streamSupport == null && g.paritySupport.isEmpty())
            // Monotone, axis-aligned sequences. A positive interior cell radius
            // at each endpoint guarantees nonempty windows on both axes.
            for (i in intArrayOf(0, size * size - 1)) {
                val box = footprint(k, i)
                require(box.left < box.right && box.top < box.bottom)
            }
        }
    }
}
