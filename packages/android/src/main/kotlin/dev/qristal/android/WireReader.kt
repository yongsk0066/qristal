package dev.qristal.android

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets

/**
 * Zero-reflection parser for canonical `QRS1` (decode) and `QRE1` (encode) little-endian binary
 * wire buffers produced by `qristal-trace::wire`.
 */
internal object WireReader {
    private class Cursor(private val buf: ByteBuffer, private val limit: Int) {
        init {
            require(limit in 0..buf.capacity()) { "Invalid wire length" }
            buf.order(ByteOrder.LITTLE_ENDIAN)
            buf.position(0)
            buf.limit(limit)
        }

        fun remaining() = buf.remaining()
        fun startsWith(marker: Int): Boolean = remaining() >= 4 && buf.getInt(buf.position()) == marker
        fun recovery(n: Int): RecoveryTrace {
            require(remaining() in 12..RecoveryTrace.MAX_BYTES)
            return RecoveryTrace.read(ByteArray(remaining()).also { buf.get(it) }, n)
        }
        private fun need(n: Int) = require(remaining() >= n) { "Truncated wire field" }
        fun u8(): Int { need(1); return buf.get().toInt() and 0xFF }
        fun u32(): Int { need(4); return buf.int }
        fun f64(): Double { need(8); return buf.double }
        fun count(minBytes: Int): Int = u32().also {
            require(it in 0..(remaining() / minBytes)) { "Invalid wire element count" }
        }

        fun bytes(): ByteArray {
            val len = u32()
            require(len in 0..remaining()) { "Invalid wire byte length" }
            val out = ByteArray(len)
            if (len > 0) {
                buf.get(out)
            }
            return out
        }

        fun str(): String {
            val raw = bytes()
            return if (raw.isEmpty()) "" else String(raw, StandardCharsets.UTF_8)
        }

        fun f32Array(): FloatArray {
            val count = u32()
            require(count in 0..remaining() / 4) { "Invalid wire float count" }
            val out = FloatArray(count)
            // Android's direct buffer checks and native access are expensive per module.
            // This little-endian view starts at the current (possibly unaligned) position.
            // It never escapes the call. Own the floats even if the next frame reuses buf.
            if (count > 0) {
                buf.asFloatBuffer().get(out)
                buf.position(buf.position() + count * 4)
            }
            return out
        }

        fun corners4(): List<Point2D> = listOf(
            Point2D(f64(), f64()),
            Point2D(f64(), f64()),
            Point2D(f64(), f64()),
            Point2D(f64(), f64()),
        )

        fun rsBlocks(): List<RsBlockTrace> {
            val count = count(25)
            if (count == 0) return emptyList()
            val list = ArrayList<RsBlockTrace>(count)
            for (i in 0 until count) {
                list.add(
                    RsBlockTrace(
                        blockIndex = u32(),
                        totalCodewords = u32(),
                        dataCodewords = u32(),
                        ecCodewords = u32(),
                        correctedErrors = u32(),
                        success = u8() != 0,
                        method = str(),
                    )
                )
            }
            return list
        }

        fun segments(): List<SegmentTrace> {
            val count = count(33)
            if (count == 0) return emptyList()
            val list = ArrayList<SegmentTrace>(count)
            for (i in 0 until count) {
                val mode = str()
                val characterCount = u32()
                val bitOffset = u32()
                val bitLength = u32()
                val hasEci = u8() != 0
                val eciVal = u32()
                val charset = str()
                val rawBytes = bytes()
                val text = str()
                list.add(
                    SegmentTrace(
                        mode = mode,
                        characterCount = characterCount,
                        bitOffset = bitOffset,
                        bitLength = bitLength,
                        eciDesignator = if (hasEci) eciVal else null,
                        resolvedCharset = charset.ifEmpty { null },
                        rawBytes = rawBytes,
                        text = text,
                    )
                )
            }
            return list
        }
    }

    fun parseDecodeWire(buf: ByteBuffer, byteLength: Int): DecodeResult {
        require(byteLength >= 72) { "Truncated QRS1 decode result ($byteLength bytes)" }
        val r = Cursor(buf, byteLength)
        val m0 = r.u8()
        val m1 = r.u8()
        val m2 = r.u8()
        val m3 = r.u8()
        require(m0 == 0x51 && m1 == 0x52 && m2 == 0x53 && m3 == 0x31) {
            "Invalid QRS1 binary wire header"
        }

        val symbolCount = r.count(105)
        val hypothesisEvaluations = r.u32()
        val timings = TimingsUs(
            conditionUs = r.f64(),
            finderUs = r.f64(),
            manifoldUs = r.f64(),
            warpUs = r.f64(),
            sampleUs = r.f64(),
            decodeUs = r.f64(),
            totalUs = r.f64(),
        )
        val hasTrace = r.u8() != 0
        val status = requireNotNull(SearchStatus.entries.getOrNull(r.u8())) { "Invalid search status" }
        val revision = r.u8()
        val flags = r.u8()
        require(revision in 0..2 && (revision > 0 || flags == 0) && (revision < 2 || hasTrace)) { "Unknown QRS1 revision" }
        val sampling = requireNotNull(SamplingSource.entries.getOrNull(flags and 127)) { "Unknown sampler" }
        val transposed = flags and 128 != 0

        val symbols = ArrayList<DecodedSymbol>(symbolCount)
        for (i in 0 until symbolCount) {
            val version = r.u8()
            val ecLevel = EcLevel.fromWire(r.u8())
            val mask = r.u8()
            val formatErrors = r.u8()
            val rsErrorsCorrected = r.u32()
            val fnc1FirstPosition = r.u8() != 0
            val hasSa = r.u8() != 0
            val saIndex = r.u8()
            val saTotal = r.u8()
            val saParity = r.u8()
            val corners = r.corners4()
            val channel = r.str()
            val text = r.str()
            val rawBytes = r.bytes()
            val dataCodewords = r.bytes()
            val fnc1Sec = r.str()
            val rsBlocks = r.rsBlocks()
            val segments = r.segments()
            symbols.add(
                DecodedSymbol(
                    text = text,
                    rawBytes = rawBytes,
                    dataCodewords = dataCodewords,
                    version = version,
                    ecLevel = ecLevel,
                    mask = mask,
                    formatErrors = formatErrors,
                    rsErrorsCorrected = rsErrorsCorrected,
                    fnc1FirstPosition = fnc1FirstPosition,
                    fnc1SecondIndicator = fnc1Sec.ifEmpty { null },
                    structuredAppend = if (hasSa) StructuredAppend(saIndex, saTotal, saParity) else null,
                    corners = corners,
                    channel = channel,
                    rsBlocks = rsBlocks,
                    segments = segments,
                )
            )
        }

        val trace: DecodeTraceSnapshot? = if (hasTrace) {
            val conditioned: FrameConditionTrace? = if (r.u8() != 0) {
                val width = r.u32()
                val height = r.u32()
                val minLuma = r.u8()
                val maxLuma = r.u8()
                val isStructuredCandidate = r.u8() != 0
                val meanLuma = r.f64()
                val shadowGradient = r.f64()
                val anisotropy = r.f64()
                val histogram = IntArray(256) { r.u32() }
                val grayscale = r.bytes()
                val binary = r.bytes()
                val threshold = r.f32Array()
                FrameConditionTrace(
                    width = width,
                    height = height,
                    minLuma = minLuma,
                    maxLuma = maxLuma,
                    meanLuma = meanLuma,
                    shadowGradient = shadowGradient,
                    anisotropy = anisotropy,
                    isStructuredCandidate = isStructuredCandidate,
                    histogram = histogram,
                    grayscale = grayscale,
                    binary = binary,
                    threshold = threshold,
                )
            } else {
                null
            }

            val winningChannel = r.str()
            val finderCount = r.count(37)
            val finders = ArrayList<FinderTrace>(finderCount)
            for (i in 0 until finderCount) {
                val cx = r.f64()
                val cy = r.f64()
                val size = r.f64()
                val score = r.f64()
                val polarity = r.u8()
                val cc = r.count(16)
                val fc = ArrayList<Point2D>(cc)
                for (k in 0 until cc) {
                    fc.add(Point2D(r.f64(), r.f64()))
                }
                finders.add(FinderTrace(Point2D(cx, cy), size, score, polarity, fc))
            }

            val manifold: ManifoldTrace? = if (r.u8() != 0) {
                val version = r.u8()
                val qrSize = r.u32()
                val outputSize = r.u32()
                val contentOffset = r.f64()
                val modulePitch = r.f64()
                val homography = DoubleArray(9) { r.f64() }
                val k1 = r.f64()
                val cylKappa = r.f64()
                val gridN = r.u32()
                val controlCoords = r.f32Array()
                val corners = r.corners4()
                val hasAlign = r.u8() != 0
                val alignmentSource = if (hasAlign) Point2D(r.f64(), r.f64()) else null
                val alignmentRectified = if (hasAlign) Point2D(r.f64(), r.f64()) else null
                ManifoldTrace(
                    version = version,
                    qrSize = qrSize,
                    outputSize = outputSize,
                    contentOffset = contentOffset,
                    modulePitch = modulePitch,
                    homography = homography,
                    k1 = k1,
                    cylKappa = cylKappa,
                    gridN = gridN,
                    controlCoords = controlCoords,
                    corners = corners,
                    alignmentSource = alignmentSource,
                    alignmentRectified = alignmentRectified,
                )
            } else {
                null
            }

            val rectifiedSize = r.u32()
            val rectifiedGray = r.bytes()
            val qrSize = r.u32()
            val softLlr = r.f32Array()
            val triState = r.bytes()
            require(qrSize in 0..177 && rectifiedSize in 0..65535)
            require(rectifiedSize.toLong() * rectifiedSize == rectifiedGray.size.toLong())
            require(softLlr.isEmpty() || softLlr.size == qrSize * qrSize)
            require(triState.size == softLlr.size)
            if (revision > 0 && rectifiedSize != 0) require(sampling == SamplingSource.RECTIFIED)
            val unmaskedBits = r.bytes()
            val hasFmt = r.u8() != 0
            val fmtEc = r.u8()
            val fmtMask = r.u8()
            val fmtErrs = r.u8()
            val hasVer = r.u8() != 0
            val verDec = r.u8()
            val rsBlocks = r.rsBlocks()
            val segments = r.segments()

            var centers = floatArrayOf()
            var chart: ChartEvidence? = null
            if (r.startsWith(0x314d5351)) {
                require(r.u32() == 0x314d5351) { "Invalid QSM1 extension" }
                centers = r.f32Array()
                require(centers.size.toLong() == 2L * qrSize * qrSize) { "Invalid module-center count" }
                if (r.u8() != 0) {
                    val cycle = r.u32()
                    val dof = r.u32()
                    val rank = r.u32()
                    val key = r.u32()
                    val retained = r.u32()
                    val verified = r.u32()
                    val coupled = r.u8() != 0
                    val count = r.u32()
                    require(count in 0..r.remaining()/2)
                    val shifts = List(count) { r.u8().toByte().toInt() to r.u8().toByte().toInt() }
                    chart = ChartEvidence(cycle, dof, rank, key, retained, verified, coupled, shifts)
                }
            }
            DecodeTraceSnapshot(
                moduleCenters = centers, chart = chart, sampling = sampling,
                recovery = if (revision == 2) r.recovery(qrSize) else null,
                transposed = transposed, wireRevision = revision,
                conditioned = conditioned,
                winningChannel = winningChannel,
                finders = finders,
                manifold = manifold,
                rectifiedSize = rectifiedSize,
                rectifiedGray = rectifiedGray,
                qrSize = qrSize,
                softLlr = softLlr,
                triState = triState,
                unmaskedBits = unmaskedBits,
                formatEcLevel = if (hasFmt) fmtEc else null,
                formatMask = if (hasFmt) fmtMask else null,
                formatErrors = if (hasFmt) fmtErrs else null,
                versionDecoded = if (hasVer) verDec else null,
                rsBlocks = rsBlocks,
                segments = segments,
            )
        } else {
            null
        }

        require(r.remaining() == 0) { "Trailing QRS1 bytes" }
        return DecodeResult(
            symbols = symbols,
            hypothesisEvaluations = hypothesisEvaluations,
            timings = timings,
            trace = trace,
            searchStatus = status,
        )
    }

    fun parseEncodeWire(buf: ByteBuffer, byteLength: Int): EncodedMatrix {
        require(byteLength >= 16) { "QRE1 wire buffer too short ($byteLength bytes)" }
        val r = Cursor(buf, byteLength)
        val m0 = r.u8()
        val m1 = r.u8()
        val m2 = r.u8()
        val m3 = r.u8()
        require(m0 == 0x51 && m1 == 0x52 && m2 == 0x45 && m3 == 0x31) {
            "Invalid QRE1 binary wire header"
        }
        val version = r.u8()
        val ecLevel = EcLevel.fromWire(r.u8())
        val mask = r.u8()
        r.u8()
        val size = r.u32()
        val modules = r.bytes()
        val penaltyScore = r.u32()
        require(version in 1..40 && size == 17 + version * 4 && modules.size == size * size && r.remaining() == 0)
        return EncodedMatrix(
            version = version,
            ecLevel = ecLevel,
            mask = mask,
            size = size,
            modules = modules,
            penaltyScore = penaltyScore,
        )
    }
}
