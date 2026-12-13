package dev.qristal.android

/**
 * ISO/IEC 18004 Reed-Solomon error correction level.
 */
enum class EcLevel(internal val wireCode: Int) {
    L(0),
    M(1),
    Q(2),
    H(3);

    companion object {
        internal fun fromWire(code: Int): EcLevel = when (code) {
            0 -> L
            1 -> M
            2 -> Q
            3 -> H
            else -> throw IllegalArgumentException("Unknown EC code")
        }
    }
}

/**
 * Pixel memory layout accepted by zero-copy native planar entrypoints.
 */
enum class PixelFormat(internal val ffiCode: Int) {
    GRAY8(0),
    RGBA8(1),
    BGRA8(2),
}

/**
 * 2D floating-point coordinate in source image pixel space.
 */
data class Point2D(
    val x: Double,
    val y: Double,
)

/**
 * Structured Append metadata (ISO/IEC 18004 Section 8).
 */
data class StructuredAppend(
    val symbolIndex: Int,
    val totalSymbols: Int,
    val parity: Int,
)

/**
 * Per-block Reed-Solomon error correction trace.
 */
data class RsBlockTrace(
    val blockIndex: Int,
    val totalCodewords: Int,
    val dataCodewords: Int,
    val ecCodewords: Int,
    val correctedErrors: Int,
    val success: Boolean,
    val method: String,
)

/**
 * Decoded ISO/IEC 18004 mode segment trace.
 */
data class SegmentTrace(
    val mode: String,
    val characterCount: Int,
    val bitOffset: Int,
    val bitLength: Int,
    val eciDesignator: Int?,
    val resolvedCharset: String?,
    val rawBytes: ByteArray,
    val text: String,
)

/**
 * Verified QR symbol decoded by `qristal`.
 */
data class DecodedSymbol(
    val text: String,
    val rawBytes: ByteArray,
    val dataCodewords: ByteArray,
    val version: Int,
    val ecLevel: EcLevel,
    val mask: Int,
    val formatErrors: Int,
    val rsErrorsCorrected: Int,
    val fnc1FirstPosition: Boolean,
    val fnc1SecondIndicator: String?,
    val structuredAppend: StructuredAppend?,
    val corners: List<Point2D>,
    val channel: String,
    val rsBlocks: List<RsBlockTrace>,
    val segments: List<SegmentTrace>,
)

/**
 * Microsecond-resolution per-stage timings reported by the Rust vision engine.
 */
data class TimingsUs(
    val conditionUs: Double,
    val finderUs: Double,
    val manifoldUs: Double,
    val warpUs: Double,
    val sampleUs: Double,
    val decodeUs: Double,
    val totalUs: Double,
)

/**
 * Full trace or a geometry-only snapshot on a hit when withGeometry is enabled.
 */
data class FrameConditionTrace(
    val width: Int,
    val height: Int,
    val minLuma: Int,
    val maxLuma: Int,
    val meanLuma: Double,
    val shadowGradient: Double,
    val anisotropy: Double,
    val isStructuredCandidate: Boolean,
    val histogram: IntArray,
    val grayscale: ByteArray,
    val binary: ByteArray,
    val threshold: FloatArray,
)

data class FinderTrace(
    val center: Point2D,
    val size: Double,
    val score: Double,
    val polarity: Int,
    val corners: List<Point2D>,
)

data class ManifoldTrace(
    val version: Int,
    val qrSize: Int,
    val outputSize: Int,
    val contentOffset: Double,
    val modulePitch: Double,
    val homography: DoubleArray,
    val k1: Double,
    val cylKappa: Double,
    val gridN: Int,
    val controlCoords: FloatArray,
    val corners: List<Point2D>,
    val alignmentSource: Point2D?,
    val alignmentRectified: Point2D?,
)

data class ChartEvidence(
    val cycleRank: Int, val geometryDof: Int, val observationRank: Int, val keyBits: Int,
    val retainedJoins: Int, val verifiedJoins: Int, val coupledFit: Boolean,
    val shifts: List<Pair<Int, Int>>,
)

/** Branch reported by the winning Rust sampler, not inferred from a scheduler label. */
enum class SamplingSource { UNKNOWN, DIRECT, ADAPTIVE, RECTIFIED, EXPOSURE, GLOBAL, ADAPTIVE_SEAM, GLOBAL_SEAM, WEIGHTED, JOINED, TEMPORAL }

/** Fixed per engine. Unsupported learned policies fail at creation. */
enum class ObservationPolicy(internal val code: Int) {
    DEFAULT(0), ANALYTIC(2), LEARNED(3), ADAPTIVE(4)
}

data class DecodeTraceSnapshot @JvmOverloads constructor(
    val conditioned: FrameConditionTrace?,
    val winningChannel: String,
    val finders: List<FinderTrace>,
    val manifold: ManifoldTrace?,
    val rectifiedSize: Int,
    val rectifiedGray: ByteArray,
    val qrSize: Int,
    val softLlr: FloatArray,
    val triState: ByteArray,
    val unmaskedBits: ByteArray,
    val formatEcLevel: Int?,
    val formatMask: Int?,
    val formatErrors: Int?,
    val versionDecoded: Int?,
    val rsBlocks: List<RsBlockTrace>,
    val segments: List<SegmentTrace>,
    val moduleCenters: FloatArray = floatArrayOf(),
    val chart: ChartEvidence? = null,
    val sampling: SamplingSource = SamplingSource.UNKNOWN,
    val transposed: Boolean = false,
    val wireRevision: Int = 0,
    val recovery: RecoveryTrace? = null,
)

/**
 * Options controlling per-frame decoding budgets and diagnostic trace capture.
 */
data class DecodeOptions @JvmOverloads constructor(
    val deadlineMs: Int = 30,
    val maxSymbols: Int = 1,
    val withTrace: Boolean = false,
    /** Opt in to the first winning geometry only. Full trace takes priority. */
    val withGeometry: Boolean = false,
    /** Actual winning samples including LLRs and a raster only when consumed. */
    val withSamples: Boolean = false,
    /** Winning samples, and an indexed QRT2 receipt even on a miss. */
    val withRecovery: Boolean = false,
) {
    internal val traceMode: Int get() = when {
        withRecovery -> if (withTrace) 5 else 4
        withTrace -> 1
        withSamples -> 3
        withGeometry -> 2
        else -> 0
    }
}

enum class SearchStatus { COMPLETE, BUDGET_LIMITED, DEADLINE_REACHED, CANCELLED }

/**
 * Complete result of one `QristalEngine` decode call.
 */
data class DecodeResult @JvmOverloads constructor(
    val symbols: List<DecodedSymbol>,
    val hypothesisEvaluations: Int,
    val timings: TimingsUs,
    val trace: DecodeTraceSnapshot?,
    val searchStatus: SearchStatus = SearchStatus.COMPLETE,
)

/**
 * Options controlling ISO/IEC 18004 QR matrix encoding.
 */
data class EncodeOptions(
    val ecLevel: EcLevel = EcLevel.M,
    val version: Int = 0,
    val mask: Int = -1,
    val emitUtf8Eci: Boolean = false,
)

/**
 * Encoded ISO/IEC 18004 QR matrix returned by `QristalEngine.encode`.
 */
data class EncodedMatrix(
    val version: Int,
    val ecLevel: EcLevel,
    val mask: Int,
    val size: Int,
    val modules: ByteArray,
    val penaltyScore: Int,
) {
    /**
     * Returns `true` if the module at `(row, col)` is dark (`1`).
     */
    fun isDark(row: Int, col: Int): Boolean = modules[row * size + col].toInt() != 0
}
