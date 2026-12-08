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
        internal fun fromWire(code: Int): EcLevel = when (code and 3) {
            0 -> L
            1 -> M
            2 -> Q
            else -> H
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
 * Optional diagnostic trace snapshot emitted when `withTrace = true`.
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

data class DecodeTraceSnapshot(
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
)

/**
 * Options controlling per-frame decoding budgets and diagnostic trace capture.
 */
data class DecodeOptions(
    val deadlineMs: Int = 30,
    val maxSymbols: Int = 1,
    val withTrace: Boolean = false,
)

/**
 * Complete result of one `QristalEngine` decode call.
 */
data class DecodeResult(
    val symbols: List<DecodedSymbol>,
    val hypothesisEvaluations: Int,
    val timings: TimingsUs,
    val trace: DecodeTraceSnapshot?,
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
