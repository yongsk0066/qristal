package dev.qristal.android

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

/** The trace is evidence from one invocation. Entries are not independent certifications. */
data class WorkInterval(val work: String, val channel: String, val startUs: Long, val durationUs: Long)
data class Handoff(
    val startUs: Long, val durationUs: Long, val before: String, val identity: String,
    val after: String, val result: String,
)

/** Optional second read using measured edge positions. Both initial arrays
 * are in detector order. Use RecoveryTrace.inputIndex to join the final grid. */
data class EdgeFitEvidence(
    val sourceChannel: String, val sourceSampling: SamplingSource,
    val support: Int, val edges: Int, val steps: Int,
    val before: Int, val after: Int, val initialCenters: List<Point2D>,
    val initialLlr: List<Float>,
)

data class DecisionEstimate(
    val correctByDeadlineBp: Int, val completeByDeadlineBp: Int,
    val timeFractionBp: Int, val parents: Int,
)

/** A second local lattice measurement can share the first view's edge detector.
 * Disagreements are integer edge conflicts, distinct from an RS witness. */
data class MetricDecision(
    val outcome: String, val priorEdges: Int, val priorConflicts: Int, val measuredEdges: Int,
    val measuredConflicts: Int, val peaks: Int, val costUs: Long, val used: Boolean,
    val alternative: Boolean, val forecast: DecisionEstimate?,
)

/** Phase in cycles. A null axis was not observed. */
data class PhaseAxis(val phase: Float, val concentrationSquared: Float)
data class MetricSite(val before: Point2D, val after: Point2D, val u: PhaseAxis?, val v: PhaseAxis?)
/** Site indices correspond to AssignedCorner.vertex. Inherited coordinates are
 * prior-frame geometry. An empty list denotes an unrecorded measurement. */
data class MetricGeometry(
    val inherited: Boolean,
    val sites: List<MetricSite>,
    val frames: MetricFrames? = null,
)

/** The two columns are the local u and v vectors, in row-major storage order. */
data class LocalFrame(val a: Double, val b: Double, val c: Double, val d: Double) {
    fun map(u: Double, v: Double) = Point2D(a*u + b*v, c*u + d*v)
    internal val norm get() = maxOf(abs(a) + abs(b), abs(c) + abs(d))
}

/** The pilot may be an angular corner fit or the first phase fit. The
 * second fit used the actual robust prior. All three are in finder units. */
data class SiteFrames(val pilot: LocalFrame, val prior: LocalFrame, val fitted: LocalFrame)
data class MetricFrames(val method: String, val basis: LocalFrame, val sites: List<SiteFrames>) {
    internal fun checkAgainst(points: List<MetricSite>) {
        require(method in setOf("phase", "reciprocal"))
        require(points.size == sites.size)
        points.forEachIndexed { i, p ->
            fun delta(v: PhaseAxis?) = v?.let { .5 * it.phase * it.concentrationSquared } ?: 0.0
            val frame = sites[i].fitted
            val q = frame.map(delta(p.u), delta(p.v))
            val shift = basis.map(q.x, q.y)
            // Two floats per axis are rounded on the wire. The position
            // and both frame matrices are f64. Never reconstruct an
            // address from the rounded diagnostic values.
            val tol = 1e-7 * (1.0 + basis.norm * frame.norm)
            require(tol.isFinite())
            require(abs((p.after.x - p.before.x) - shift.x) <= tol)
            require(abs((p.after.y - p.before.y) - shift.y) <= tol)
        }
    }
}
data class MetricRecord(val decision: MetricDecision?, val failed: MetricGeometry?)

data class FrameRegistration(
    val fromSize: Int, val size: Int, val turns: Int, val startU: Int, val startV: Int,
    val fromScore: Float, val predicted: Float, val coverage: Float,
    val measured: Float?, val reused: Boolean,
)

data class ChartCursor(
    val proposal: String, val calls: Int, val queue: Int,
    val stepsU: Int, val stepsV: Int, val cutAxis: Int,
    val demand: Long, val sent: Long,
)

/** Counts before capping and a diagnostic 64/12 cap on strict matches.
 * The latter is a counterfactual, never an extra scanner invocation. */
data class JoinProjection(
    val checked: Int, val rejected: Int, val legacyUnretained: Int, val legacyUnverified: Int,
    val supportsTested: Int, val supportsPruned: Int, val probes: Int,
)

data class JoinEvidence(
    val elapsedUs: Long, val outcome: String, val verifiedPayload: Boolean, val complete: Boolean,
    val clipped: Boolean, val budgetStop: Boolean, val ledgerStop: Boolean,
    val formats: Int, val combinations: Int, val keyBits: Int, val strict: Int,
    val collisions: Int, val exact: Int, val single: Int, val higher: Int, val checked: Int,
    val dropped: Int, val unverified: Int, val verified: Int, val work: Int,
)

enum class DecisionStatus {
    INTERRUPTED, UNAVAILABLE, NO_SITES, NO_GRAPH, NO_RESULT, ACCEPTED, DUPLICATE
}

/** prepareEnd, sitesEnd and graphEnd are cumulative boundaries. Other times
 * are durations. registrationUs is included in solveUs. */
data class DecisionRecord(
    val phase: String, val view: String, val requested: String, val conditioned: String,
    val peer: String, val selected: String, val status: DecisionStatus, val resumed: Boolean,
    val startUs: Long, val remainingUs: Long, val prepareEndUs: Long,
    val sitesEndUs: Long, val graphEndUs: Long, val solveUs: Long, val readUs: Long,
    val verifyUs: Long, val elapsedUs: Long, val registrationUs: Long, val revisitRemainingUs: Long,
    val acquisition: DecisionEstimate?, val addresses: DecisionEstimate?, val revisit: DecisionEstimate?,
    val previousViews: Int, val previousProbes: Int, val previousGraphs: Int,
    val previousSupport: Float?, val previousConflict: Float?, val previousOriginGap: Float?,
    val support: Float?, val originGap: Float?, val vertices: Int, val edges: Int,
    val disagreements: Int, val components: Int, val pitch: Float, val observedFraction: Float,
    val attempted: Int, val reads: Int, val deep: Int, val aliases: Int,
    val registration: FrameRegistration?, val entered: ChartCursor?, val exited: ChartCursor?,
    val noHitReads: Int, val failedRead: FailedRead?, val join: JoinEvidence?,
)

/** Not bound to a decoded symbol. This probe may use a different grid and format. */
data class FailedRead(
    val size: Int, val limitedOnReturn: Boolean, val input: AddressEvidence, val revision: RevisionEvidence,
)
/** A scheduler offer precedes execution. Spatial deduplication can still
 * reject it. Jobs held in an earlier window retain their queue number. */
data class QueueOffer(
    val seq: Long, val work: String, val channel: String, val reason: String,
    val startUs: Long, val gateUs: Long, val remainingUs: Long, val frameRemainingUs: Long,
    val evaluations: Long, val evalLimit: Long, val trials: Long, val spentQ48: Long,
)
data class AdmissionLog(val omitted: Int, val entries: List<QueueOffer>) {
    internal fun check() {
        require(omitted >= 0)
        val previous = mutableMapOf<Long, QueueOffer>()
        var last: QueueOffer? = null
        entries.forEach { a ->
            require(a.seq >= 0 && a.startUs >= 0 && a.gateUs > 0 && a.remainingUs in 0L..a.frameRemainingUs)
            require(a.evaluations >= 0 && a.evalLimit >= 0 && a.trials in 0L..a.spentQ48)
            when (a.reason) {
                "admit" -> require(a.remainingUs >= a.gateUs && a.evaluations < a.evalLimit)
                "hold", "drop" -> require(a.remainingUs in 1L until a.gateUs && a.evaluations < a.evalLimit)
                "deadline" -> require(a.remainingUs == 0L)
                "evaluations" -> require(a.evaluations >= a.evalLimit)
                "cancelled" -> Unit
                else -> error("Unrecognized admission event")
            }
            previous.put(a.seq, a)?.let { b ->
                require(a.work == b.work && a.channel == b.channel && b.reason !in setOf("admit", "drop"))
            }
            last?.let { b ->
                require(a.startUs >= b.startUs && a.evaluations >= b.evaluations)
                require(a.trials >= b.trials && a.spentQ48 >= b.spentQ48)
            }
            last = a
        }
    }
}

data class TraceSchedule(
    val omittedIntervals: Int, val intervals: List<WorkInterval>,
    val omittedHandoffs: Int, val handoffs: List<Handoff>,
    val omittedDecisions: Int, val decisions: List<DecisionRecord>,
)

data class PoseFinder(val role: Int, val observation: FinderTrace)
data class FinderRings(val role: Int, val corners: List<Point2D>)
data class PoseEvidence(val seeds: List<PoseFinder>, val rings: List<FinderRings>)
data class ComponentShift(val component: Int, val u: Int, val v: Int, val support: Int)
data class AssignedCorner(val vertex: Int, val component: Int, val u: Int, val v: Int, val source: Point2D)
data class AddressEvidence(
    val anchorFrame: Boolean, val sparse: Boolean, val resumed: Boolean, val interrupted: Boolean,
    val anchorScore: Float?, val voteScore: Float?, val commonTests: Int,
    val comparisonUs: Long, val readUs: Long, val verifyUs: Long, val registration: FrameRegistration?,
    val shifts: List<ComponentShift>, val corners: List<AssignedCorner>,
    /** For input module i, the grid addresses v*(N+1)+u touched during interpolation. */
    val stencils: List<IntArray>,
)

data class WitnessBit(val symbol: Int, val mask: Int, val streamBit: Int, val module: Int)
data class CheckRow(val block: Int, val syndrome: ByteArray, val lambda: ByteArray, val support: List<WitnessBit>) {
    fun oddPairing(): Boolean = syndrome.indices.fold(0) { sum, i ->
        sum xor ((syndrome[i].toInt() and lambda[i].toInt() and 255).countOneBits() and 1)
    } == 1
}

data class RereadSite(
    val module: Int, val moved: Boolean, val beforeXY: Point2D, val afterXY: Point2D,
    val beforeSupport: Pair<Point2D, Point2D>?, val afterSupport: Pair<Point2D, Point2D>?,
    val beforeLuma: Float?, val afterLuma: Float?, val beforeLlr: Float,
    val afterLlr: Float, val suspected: Int,
)
data class AlignmentProbe(val module: Int, val xy: Point2D, val response: Double, val span: Int)
data class RevisionEvidence(
    val mask: Int, val ecLevel: Int, val sameAsWinner: Boolean, val layoutRebuilt: Boolean,
    val levelsChanged: Boolean, val beforeConflicts: Int, val afterConflicts: Int,
    val changedSigns: Int, val changedSymbols: Int, val changedErasures: Int,
    val updatedBlocks: Int, val rebuiltBases: Int, val moved: Int, val affectedLlr: Int, val total: Int,
    val parserEnd: Int?, val parserDimension: Int?, val beforeNullity: Int?, val afterNullity: Int?,
    val elapsedUs: Long, val independentProbes: List<Int>, val alignment: AlignmentProbe?,
    val rows: List<CheckRow>, val sites: List<RereadSite>,
)
data class SurfaceFitEvidence(
    val incidence: List<Point2D>, val incidenceEdges: List<List<Int>>, val maxIncidenceChange: Double,
    val logScaleDefect: Double?, val closureDefect: Double?, val maxCondition: Double?,
    val maxRelativeDefect: Double?, val innerIterations: Int, val cornerSteps: Int, val phaseSteps: Int,
    val invisible: Int, val invalidCells: Int, val supportedContacts: Int,
    val untestedContacts: Int, val overlapErased: Boolean, val initialRms: Double, val fittedRms: Double,
)
data class FacetEvidence(
    val ids: ByteArray, val seam: ByteArray, val occluded: ByteArray, val transforms: List<DoubleArray>,
)
/** Signed DFT bins and the actual demodulation and integer address of
 * the winning proposal. Its subsequent optical refinement is separate. */
data class CarrierEvidence(
    val k: Int, val l: Int, val concentration: Double, val patches: Int,
    val passes: Int, val demodulation: DoubleArray,
    val originU: Int, val originV: Int, val du: Int, val dv: Int,
    val fftUs: Long, val patchesUs: Long, val solveUs: Long, val scanUs: Long,
    val attempts: Int,
)

/** The L0 rectangle used for detection. Sampling can extend outside it.
 * The binarized image can be closed. The L0 luminance is never closed. */
data class SearchWindow(
    val planeWidth: Int, val planeHeight: Int,
    val left: Int, val top: Int, val width: Int, val height: Int,
    val stride: Int, val closed: Boolean, val inverted: Boolean,
    val carrier: CarrierEvidence?,
) {
    /** Transform a point on the original detector plane to the proposal
     * before finder-based optical refinement. No final geometry is inferred. */
    fun carrierAddress(p: Point2D): Point2D? {
        val c = carrier ?: return null
        val x = (p.x - left + .5) / stride - .5 - (width / stride / 2)
        val y = (p.y - top + .5) / stride - .5 - (height / stride / 2)
        val m = c.demodulation
        val w = m[6] * x + m[7] * y + m[8]
        val u = (m[0] * x + m[1] * y + m[2]) / w - c.originU
        val v = (m[3] * x + m[4] * y + m[5]) / w - c.originV
        return Point2D(c.du * u + c.dv * v, -c.dv * u + c.du * v)
            .takeIf { it.x.isFinite() && it.y.isFinite() }
    }
}

/** All coordinates are on the current detection plane before conversion
 * to the input sensor. Corners bound the measured support, which can
 * include a quiet border. Controls contain only measured coordinates. */
data class BoundaryControl(val module: Point2D, val pixel: Point2D)
data class BoundaryEvidence(
    val planeWidth: Int, val planeHeight: Int,
    val initial: IntArray, val search: IntArray, val participation: Float,
    val corners: List<Point2D>, val angle: Double, val strength: Double,
    val rotation: Int, val quiet: Int, val trials: Int, val addressScore: Double,
    val controls: List<BoundaryControl>, val edgeRefined: Boolean, val moduleToPlane: DoubleArray,
    val boundaryUs: Long, val addressUs: Long, val controlsUs: Long, val verificationUs: Long,
)

/** Nine actual taps per module in sampler order. Each row of the
 * finite response has nine weights, ordered like the measured taps.
 * [restored] predates likelihood clipping and all RS corrections. */
data class TransferEvidence(
    val taps: FloatArray, val weights: FloatArray,
    val pedestal: Float, val sigma: Double?, val pilots: List<Int>,
    val fitRms: Double, val damping: Float, val iterations: Int, val residual: Double,
    val restored: FloatArray,
) {
    val side get() = if (sigma == null) 3 else 5
    fun measured(cell: Int): FloatArray {
        require(cell in restored.indices)
        return taps.copyOfRange(9 * cell, 9 * cell + 9)
    }
}


/** A projected aperture censored at one sensor rail. Energy and threshold
 * are the values used by the reader. A missing format bit is a one in its
 * mask, in acquisition order (first sample is bit 14). */
data class RailEvidence(
    val taps: FloatArray, val scale: Float, val variance: Float,
    val energy: FloatArray, val threshold: FloatArray,
    val anchor: Int, val erasedFirst: Int, val erasedSecond: Int,
) {
    fun measured(cell: Int): FloatArray {
        require(cell in energy.indices)
        return taps.copyOfRange(9 * cell, 9 * cell + 9)
    }
    val firstCount get() = erasedFirst.countOneBits()
    val secondCount get() = erasedSecond.countOneBits()
}

/** A secondary support with a complete narrower tier plus a single
 * charged column outside [wide]. A module index addresses the sampler. */
data class OutsideChange(
    val block: Int, val module: Int, val wide: Int, val alternatives: Int, val reserveBits: Int,
)

/** The row excludes the original prefix only. [outside] is its support
 * on the remaining unlocked positions. It is not a list of corrections. */
data class PrefixConflict(
    val block: Int, val prefix: Int, val syndrome: ByteArray, val witness: ByteArray,
    val candidates: List<Int>, val outside: List<Int>,
)

data class OuterSample(
    val module: Int, val previous: Float, val cost: Int, val taps: FloatArray,
    val replacement: Float?,
)

data class ObservationExchange(
    val radius: Double, val samplingUs: Long, val conflicts: List<PrefixConflict>,
    val samples: List<OuterSample>, val changedSymbols: Int, val changedSigns: Int,
    val dirtyBlocks: Int, val rebuiltBases: Int,
) {
    /** Coordinates of the eight actual additional taps, without reusing
     * the central tap. Unobserved cells have no outer footprint. */
    fun positions(aperture: ApertureEvidence, cell: Int): List<Point2D> {
        if (samples.none { it.module == cell }) return emptyList()
        val p = aperture.centers[cell]
        return List(8) { j ->
            val i = if (j < 4) j else j + 1
            val q = Point2D(p.x + (i%3-1)*radius, p.y + (i/3-1)*radius)
            aperture.source?.project(q) ?: q
        }
    }
}

/** One-sided cover order on the original nine-tap footprint. Opposing
 * observations, charged exceptions and parity fills have separate owners. */
data class VisibilityEvidence(
    val taps: FloatArray, val support: ByteArray, val discrepancy: FloatArray,
    val anchor: Int, val erasedFirst: Int, val erasedSecond: Int,
    val exceptions: List<OutsideChange>, val exchange: ObservationExchange?,
) {
    fun measured(cell: Int): FloatArray {
        require(cell in support.indices)
        return taps.copyOfRange(9 * cell, 9 * cell + 9)
    }
}

private fun String?.isScreen() = this == "dark-screen" || this == "light-screen"


private fun String?.isRail() = this == "light-rail" || this == "dark-rail"

data class FormatSupport(val first: Int, val second: Int, val reserveBits: Int)

/** Format support for the ranked repair of a phase-adjusted aperture.
 * The printed high bit is bit 14. A set bit in an erasure mask was unobserved. */
data class OrderedFormat(
    val support: FormatSupport, val anchor: Int, val firstErased: Int, val secondErased: Int,
)

/** Observed response at fixed centers. The two tails are the second
 * and eighth order statistics when a cover model used them. */
data class LocalResponse(
    val model: String, val low: Float, val high: Float,
    val tails: List<Pair<Float, Float>>, val residual: FloatArray,
    val format: FormatSupport?,
)

data class AperturePhase(
    val boundaries: Int, val condition: Double, val initialRms: Double, val finalRms: Double,
    val tangent: DoubleArray,
)

/**
 * The actual nine bilinear taps have x and y offsets -radius, 0, +radius
 * about each chart center. With a source map the nine points are individually
 * projected to the actual L0 plane, otherwise they are raster pixels. Arrays are in
 * sampler order. Use inputIndex for transposed QR grids. The optional
 * order uses 1 for earliest and 255 for excluded known positions. It is not an LLR.
 * [filled] contains the separately solved missing signs in sampler order,
 * with true meaning dark after the QR mask has been reapplied.
 */
data class ApertureEvidence(
    val phase: AperturePhase?, val response: LocalResponse?,
    val radius: Double, val centers: List<Point2D>, val luma: FloatArray,
    val costs: ByteArray, val thresholds: ByteArray, val admitted: List<Int>, val changed: List<Int>,
    val phaseUs: Long?, val samplingUs: Long, val regressionUs: Long, val verificationUs: Long,
    val source: OpticalPlane?,
    val filled: Map<Int, Boolean> = emptyMap(),
) {
    val boundaries get() = phase?.boundaries
    val initialRms get() = phase?.initialRms
    val finalRms get() = phase?.finalRms
    val tangent get() = phase?.tangent
    val condition get() = phase?.condition
    fun measuredCenter(index: Int) = centers[index].let { source?.project(it) ?: it }
    fun samples(index: Int): List<Point2D> {
        val p = centers[index]
        return List(9) { i ->
            val q = Point2D(p.x + (i%3-1)*radius, p.y + (i/3-1)*radius)
            source?.project(q) ?: q
        }
    }
}

data class OpticalPlane(val width: Int, val height: Int, val chartToPlane: DoubleArray) {
    fun project(p: Point2D): Point2D {
        val h = chartToPlane
        val d = h[6]*p.x + h[7]*p.y + h[8]
        val x = (h[0]*p.x + h[1]*p.y + h[2])/d
        val y = (h[3]*p.x + h[4]*p.y + h[5])/d
        require(x in 0.0..width-1.0 && y in 0.0..height-1.0)
        return Point2D(x, y)
    }
}

data class OpticalFrame(val id: Long, val geometry: Int, val centers: FloatArray)
data class TemporalEvidence(
    val conditionalGain: Int, val remaining: Int, val overlap: Int, val paths: Int, val elapsedUs: Long,
    /** 0..frames.lastIndex, 255 for unassigned (including function modules). */
    val source: ByteArray, val frames: List<OpticalFrame>,
)

/**
 * QRT2 receipts use raw sampling indices before any codec transpose. The SDK
 * LLR and moduleCenters arrays are in logical order. Use [inputIndex] to
 * join them. Large sections are decoded only on inspection. The indexed
 * buffer is privately owned and never aliases the next camera invocation.
 */
class RecoveryTrace private constructor(
    val size: Int, private val owned: ByteArray, private val sections: Map<Int, ByteBuffer>,
) {
    fun toByteArray(): ByteArray = owned.copyOf()
    fun inputIndex(logical: Int, transposed: Boolean): Int {
        require(logical in 0 until size * size)
        return if (transposed) (logical % size) * size + logical / size else logical
    }
    private fun <T> section(id: Int, read: ReceiptReader.() -> T): T? = sections[id]?.let { bytes ->
        val cursor = ReceiptReader(bytes.duplicate(), size)
        val value = cursor.read()
        require(cursor.left == 0) { "QRT2 section size mismatch" }
        value
    }

    val schedule by lazy { requireNotNull(section(1) { schedule() }) }
    val admissionLog by lazy { section(27) { admissions() }?.also { it.check() } }
    /** Indexed like schedule.decisions. Missing in earlier version 2 receipts. */
    val projections by lazy {
        section(15) { projections() }?.also { entries ->
            require(entries.size == schedule.decisions.size)
            entries.forEachIndexed { i, screen ->
                val join = schedule.decisions[i].join
                require((join == null) == (screen == null))
                if (screen != null && join != null) {
                    require(screen.checked in 0..join.checked && screen.rejected in 0..screen.checked)
                    require(screen.supportsPruned in 0..screen.supportsTested && screen.probes >= 0)
                    require(screen.legacyUnretained in 0..join.strict)
                    require(screen.legacyUnverified in 0..(join.strict - screen.legacyUnretained))
                }
            }
        }
    }
    val edgeFit by lazy { section(30) { edgeFit() } }
    val pose by lazy { section(2) { pose() } }
    val addresses by lazy { section(3) { addresses() } }
    /** Parallel to schedule.decisions when recorded. */
    val metrics by lazy {
        val frames = section(14) { failedFrames() }
        section(11) { metrics() }?.let { values ->
            require(values.size == schedule.decisions.size)
            require(frames == null || frames.size == values.size)
            values.mapIndexed { i, row ->
                val detail = frames?.get(i)
                if (frames != null) require((detail == null) == (row.failed == null))
                val failed = row.failed?.copy(frames = detail)
                failed?.checkAgainst(schedule.decisions[i].failedRead?.input)
                row.copy(failed = failed)
            }
        }
    }
    val metric by lazy {
        section(12) { metric() }?.copy(frames = section(13) { frames() })?.also { it.checkAgainst(addresses) }
    }
    private fun MetricGeometry.checkAgainst(input: AddressEvidence?) {
        requireNotNull(input)
        frames?.checkAgainst(sites)
        if (sites.isEmpty()) return
        for (corner in input.corners) require(sites.getOrNull(corner.vertex)?.after == corner.source)
    }
    val revision by lazy { section(4) { revision() } }
    val surface by lazy { section(5) { surface() } }
    val facets by lazy { section(6) { facets() } }
    val hasCrease: Boolean get() = 25 in sections
    val crease by lazy {
        section(25) { crease() }?.also {
            it.checkAgainst(size, requireNotNull(addresses), requireNotNull(surface), requireNotNull(facets))
        }
    }
    /** One timing entry per decision, including interrupted and withheld fits.
     * The section is absent in older archives or when no such work was offered. */
    val projectionWork by lazy {
        section(26) { projectionWork() }?.also { entries ->
            require(entries.size == schedule.decisions.size)
            entries.forEachIndexed { i, work ->
                val d = schedule.decisions[i]
                if (work != null) work.checkAgainst(d) else require(d.attempted and 256 == 0)
            }
        }
    }
    /** One slot per decision. Absent on older recordings. No winning
     * decode is required to retrieve queue ids or ledger consumption. */
    val graphSteps by lazy {
        section(29) { graphSteps() }?.also { entries ->
            require(entries.size == schedule.decisions.size)
            var previous: GraphStep? = null
            entries.forEachIndexed { i, action ->
                if (action != null) {
                    action.checkAgainst(schedule.decisions[i], previous, admissionLog, projectionWork?.get(i))
                    previous = action
                }
            }
        }
    }

    /** Parallel to schedule.decisions. A queued handoff and a dispatch are
     * separate observations. A missing section conveys no execution facts. */
    val observationRoutes by lazy {
        section(28) { routes() }?.also { entries ->
            require(entries.size == schedule.decisions.size)
            entries.forEachIndexed { i, route ->
                route?.checkAgainst(schedule.decisions[i], projectionWork?.get(i))
            }
        }
    }
    val hasPatterns: Boolean get() = 17 in sections
    /** Parallel to schedule.decisions. Absent on old or non-participating frames. */
    val patternTrials by lazy {
        section(17) { patternTrials() }?.also { entries ->
            require(entries.size == schedule.decisions.size)
            entries.forEachIndexed { i, r ->
                val d = schedule.decisions[i]
                require((d.attempted and 128 != 0) == (r != null))
                r?.checkAgainst(d)
            }
        }
    }
    val hasCells: Boolean get() = 18 in sections
    val cells by lazy { section(18) { cellEvidence() } }
    val hasExposure: Boolean get() = 16 in sections
    val exposure by lazy { section(16) { exposure() } }
    val temporal by lazy { section(7) { temporal() } }
    val hasSearchWindow: Boolean get() = 19 in sections
    val searchWindow by lazy { section(19) { searchWindow() } }
    val boundary by lazy { section(21) { boundary() } }
    val visibility by lazy {
        val a = aperture
        val v = section(24) { visibility(requireNotNull(a)) }
        require((v != null) == a?.response?.model.isScreen())
        v
    }
    val rail by lazy {
        val a = aperture
        val r = section(23) { rail(requireNotNull(a)) }
        require((r != null) == a?.response?.model.isRail())
        r
    }
    val hasTransfer: Boolean get() = 22 in sections
    val transfer by lazy {
        val a = aperture
        val e = section(22) { transfer(requireNotNull(a)) }
        val model = a?.response?.model
        require((e != null) == (model == "radial-transfer" || model == "directed-transfer"))
        e
    }
    val aperture by lazy { section(20) { fixedAperture() } ?: section(8) {
        aperture(section(9) { opticalPlane() }, section(10) { erasureLift() }.orEmpty())
    } }
    /** Absent on ordinary reads and on archives made before section 31. */
    val orderedFormat by lazy {
        section(31) { orderedFormat() }?.also { require(requireNotNull(aperture).costs.isNotEmpty()) }
    }

    /** Forces validation of all typed records when accepting an exported receipt. */
    fun validate() {
        schedule
        admissionLog
        projections
        projectionWork
        observationRoutes
        graphSteps
        patternTrials
        cells
        metrics
        metric
        pose
        edgeFit
        orderedFormat
        addresses
        revision
        surface
        facets
        crease
        temporal
        exposure?.let { e ->
            if (e.accepted) {
                require(size > 0)
                aperture?.source?.let { s -> require(e.width == s.width && e.height == s.height) }
            }
        }
        rail
        visibility
        transfer
        boundary?.let { q ->
            aperture?.source?.let { p ->
                require(q.planeWidth == p.width && q.planeHeight == p.height)
                val map = OpticalPlane(q.planeWidth, q.planeHeight, q.moduleToPlane)
                val a = requireNotNull(aperture)
                if (a.response != null) {
                    for (i in a.centers.indices) {
                        val u = map.project(Point2D(i%size+0.5, i/size+0.5))
                        val v = a.measuredCenter(i)
                        require(kotlin.math.hypot(u.x - v.x, u.y - v.y) < 1e-4)
                    }
                }
            }
        }
        searchWindow?.let { w ->
            aperture?.source?.let { p ->
                require(w.planeWidth == p.width && w.planeHeight == p.height)
            }
        }
        aperture?.let { a ->
            if (a.source != null) for (i in a.centers.indices) a.samples(i)
        }
    }

    companion object {
        internal const val MAX_BYTES = 32 * 1024 * 1024

        /** Validate an archived binary receipt, retaining ownership of a private copy. */
        fun fromByteArray(bytes: ByteArray, expectedSize: Int): RecoveryTrace {
            require(bytes.size in 12..MAX_BYTES)
            return read(bytes.copyOf(), expectedSize).also { it.validate() }
        }

        internal fun read(owned: ByteArray, expectedSize: Int): RecoveryTrace {
            require(owned.size in 12..MAX_BYTES)
            val b = ByteBuffer.wrap(owned).order(ByteOrder.LITTLE_ENDIAN)
            require(b.int == 0x32545251 && b.int == b.remaining()) { "Invalid QRT2 header" }
            val size = b.int
            require(size == expectedSize && (size == 0 || size in 21..177 && (size - 17) % 4 == 0))
            val sections = mutableMapOf<Int, ByteBuffer>()
            while (b.hasRemaining()) {
                require(b.remaining() >= 5)
                val tag = b.get().toInt() and 255
                val bytes = b.int
                require(tag in 1..31 && tag !in sections && bytes in 1..b.remaining())
                val slice = b.slice()
                slice.limit(bytes)
                sections[tag] = slice
                b.position(b.position() + bytes)
            }
            require(1 in sections && (4 !in sections || 3 in sections) && ((9 !in sections && 10 !in sections) || 8 in sections))
            require(20 !in sections || 8 !in sections)
            require(31 !in sections || 8 in sections)
            require(21 !in sections || (19 !in sections && 2 in sections))
            require(22 !in sections || 20 in sections)
            require(25 !in sections || (3 in sections && 5 in sections && 6 in sections))
            require(24 !in sections || (20 in sections && 23 !in sections && 22 !in sections))
            require(23 !in sections || (20 in sections && 22 !in sections))
            require(12 !in sections || 3 in sections)
            require(13 !in sections || 12 in sections)
            require(14 !in sections || 11 in sections)
            // A failed attempt may carry timing, hypotheses and work
            // checkpoints. Winner geometry and final cells require a symbol.
            require(size != 0 || sections.keys.all { it == 1 || it == 11 || it in 14..17 || it in 26..29 })
            return RecoveryTrace(size, owned, sections)
        }
    }
}


private class ReceiptReader(private val b: ByteBuffer, private val n: Int) {
    init { b.order(ByteOrder.LITTLE_ENDIAN) }
    val left get() = b.remaining()
    private val cells = n * n
    private fun need(k: Int) = require(k <= left) { "Truncated QRT2 section" }
    private fun byte(): Int { need(1); return b.get().toInt() and 255 }
    private fun flag() = byte().also { require(it <= 1) } == 1
    private fun short(): Int { need(2); return b.short.toInt() and 65535 }
    private fun cell() = short().also { require(it < cells) }
    private fun int(): Int { need(4); return b.int }
    private fun long(): Long { need(8); return b.long }
    private fun f(): Float { need(4); return b.float }
    private fun d(): Double { need(8); return b.double }
    private fun xy() = Point2D(d(), d())
    private fun count(cost: Int, limit: Int) = int().also { require(it in 0..minOf(limit, left / cost)) }
    private fun bytes(limit: Int) = ByteArray(count(1, limit)).also { b.get(it) }
    private fun text() = bytes(256).toString(Charsets.UTF_8)
    fun edgeFit(): EdgeFitEvidence {
        val channel = text().also { require(it.isNotEmpty()) }
        val mode = when (byte()) {
            2 -> SamplingSource.ADAPTIVE
            5 -> SamplingSource.GLOBAL
            9 -> SamplingSource.JOINED
            else -> throw IllegalArgumentException("Unexpected edge fit source")
        }
        val support = int().also { require(it in 1..cells) }
        val edges = int().also { require(it in 1..(2 * n * (n - 1))) }
        val steps = int().also { require(it in 1..255) }
        val before = int().also { require(it in 1..cells) }
        val after = int().also { require(it in 0 until before) }
        require(count(4, 2 * cells) == 2 * cells)
        val centers = List(cells) {
            Point2D(f().toDouble(), f().toDouble()).also { require(it.x.isFinite() && it.y.isFinite()) }
        }
        require(count(4, cells) == cells)
        val llr = List(cells) { f().also { require(it.isFinite()) } }
        return EdgeFitEvidence(channel, mode, support, edges, steps, before, after, centers, llr)
    }
    private fun <T> opt(read: () -> T): T? = if (flag()) read() else null
    private fun <T> list(cost: Int, limit: Int, read: () -> T): List<T> = List(count(cost, limit)) { read() }
    private fun estimate() = opt { DecisionEstimate(short(), short(), short(), short()) }
    private fun registration() = opt {
        FrameRegistration(short(), short(), byte(), int(), int(), f(), f(), f(), opt { f() }, flag())
    }
    private fun cursor() = opt {
        ChartCursor(text(), byte(), int(), int(), int(), byte(), long(), long())
    }
    private fun join() = opt {
        JoinEvidence(
            long(), text(), flag(), flag(), flag(), flag(), flag(), int(), int(), int(), int(),
            int(), int(), int(), int(), int(), int(), int(), int(), int(),
        )
    }
    private fun decision() = DecisionRecord(
        text(), text(), text(), text(), text(), text(),
        requireNotNull(DecisionStatus.entries.getOrNull(byte())), flag(),
        long(), long(), long(), long(), long(), long(), long(), long(), long(), long(), long(),
        estimate(), estimate(), estimate(), byte(), byte(), byte(),
        opt { f() }, opt { f() }, opt { f() }, opt { f() }, opt { f() },
        int(), int(), int(), int(), f(), f(), short(), short(), short(), short(),
        registration(), cursor(), cursor(), short(), opt {
            val size = int().also { require(it in 21..57 && (it - 17) % 4 == 0) }
            val limited = flag()
            val probe = ReceiptReader(b, size)
            FailedRead(size, limited, probe.addresses(), requireNotNull(opt { probe.revision() }))
        }, join(),
    )
    fun metric(): MetricGeometry {
        fun point() = xy().also { require(it.x.isFinite() && it.y.isFinite()) }
        fun axis(phase: Float, power: Float): PhaseAxis? {
            if (!flag()) {
                require(phase == 0f && power == 0f)
                return null
            }
            require(phase in -.5f..0.5f && power in 0f..1f)
            return PhaseAxis(phase, power)
        }
        return MetricGeometry(flag(), list(50, 2500) {
            val p = point()
            val q = point()
            val u = f()
            val v = f()
            val pu = f()
            val pv = f()
            MetricSite(p, q, axis(u, pu), axis(v, pv))
        })
    }
    fun frames(): MetricFrames {
        fun real() = d().also { require(it.isFinite()) }
        fun matrix() = LocalFrame(real(), real(), real(), real())
        return MetricFrames(text(), matrix(), list(96, 2500) { SiteFrames(matrix(), matrix(), matrix()) })
    }
    fun projections() = list(1, 64) { opt { JoinProjection(int(), int(), int(), int(), int(), int(), int()) } }
    fun failedFrames() = list(1, 64) { opt { frames() } }
    fun metrics() = list(2, 64) {
        val choice = opt {
            MetricDecision(text(), int(), int(), int(), int(), int(), long(), flag(), flag(), estimate())
                .also {
                    require(it.priorConflicts in 0..it.priorEdges && it.measuredConflicts in 0..it.measuredEdges)
                    require(it.peaks >= 0 && it.costUs >= 0)
                }
        }
        MetricRecord(choice, opt { metric() })
    }
    fun schedule() = TraceSchedule(
        int(), list(24, 256) { WorkInterval(text(), text(), long(), long()) },
        int(), list(32, 64) { Handoff(long(), long(), text(), text(), text(), text()) },
        int(), list(152, 64) { decision() },
    )
    fun pose() = PoseEvidence(
        list(38, 3) {
            PoseFinder(byte(), FinderTrace(xy(), d(), d(), byte(), list(16, 4) { xy() }))
        },
        list(193, 3) { FinderRings(byte(), List(12) { xy() }) },
    )
    fun addresses() = AddressEvidence(
        flag(), flag(), flag(), flag(), opt { f() }, opt { f() }, int(), long(), long(), long(),
        registration(),
        list(16, 65536) { ComponentShift(int(), int(), int(), int()) },
        list(32, 65536) { AssignedCorner(int(), int(), int(), int(), xy()) },
        list(1, cells) {
            IntArray(byte().also { require(it <= 8) }) {
                short().also { require(it < (n + 1) * (n + 1)) }
            }
        }.also { require(it.isEmpty() || it.size == cells) },
    )
    private fun row(): CheckRow {
        val block = short()
        val syndrome = bytes(68)
        val lambda = bytes(68)
        require(lambda.size == syndrome.size)
        return CheckRow(block, syndrome, lambda, list(7, cells) {
            WitnessBit(short(), byte(), short(), cell())
        })
    }
    private fun site() = RereadSite(
        cell(), flag(), xy(), xy(), opt { xy() to xy() }, opt { xy() to xy() },
        opt { f() }, opt { f() }, f(), f(), byte().toByte().toInt(),
    )
    fun revision() = RevisionEvidence(
        byte(), byte(), flag(), flag(), flag(), int(), int(), int(), int(), int(), int(), int(),
        int(), int(), int().also { require(it == cells) },
        opt { int() }, opt { int() }, opt { int() }, opt { int() }, long(),
        list(2, cells) { short() }, opt { AlignmentProbe(cell(), xy(), d(), short()) },
        list(14, 256) { row() }, list(32, cells) { site() },
    )
    private fun creaseMap() = CreaseMap(
        list(24, 3) { DoubleArray(3) { d() } }, list(24, 6) { DoubleArray(3) { d() } },
    )
    fun crease() = CreaseFit(
        flag(), flag(), int(), int(), int(), creaseMap(),
        opt { PinComparison(List(3) { xy() }, creaseMap(), d(), d(), int(), flag()) },
        creaseMap(), creaseMap(), creaseMap(),
        list(12, 9) { CreaseEdge(int(), int(), int()) },
        list(20, 25) { CreaseTap(xy(), f()) },
        d(), opt { d() }, f(), f(), int(), int(), int(), int(), int(), long(), long(), long(),
    )
    fun surface() = SurfaceFitEvidence(
        list(16, 16384) { xy() }, list(4, 16384) { list(4, 65536) { int() } }, d(),
        opt { d() }, opt { d() }, opt { d() }, opt { d() },
        int(), int(), int(), int(), int(), int(), int(), flag(), d(), d(),
    )
    private fun plane() = bytes(cells).also { require(it.size == cells) }
    fun facets() = FacetEvidence(
        plane(), plane(), plane(), list(72, 256) { DoubleArray(9) { d() } },
    ).also { f -> require(f.ids.all { (it.toInt() and 255) < f.transforms.size }) }
    fun admissions() = AdmissionLog(int(), list(84, 128) {
        QueueOffer(long(), text(), text(), text(), long(), long(), long(), long(), long(), long(), long(), long())
    })
    fun graphSteps() = list(1, 64) {
        opt {
            GraphStep(
                long(), long(), long(), long(), byte(), byte(), byte(), byte(),
                text(), long(), long(), long(),
                WorkCounter(long(), long()), WorkCounter(long(), long()), WorkCounter(long(), long()),
            )
        }
    }
    fun routes() = list(1, 64) {
        opt {
            ObservationRoute(
                text(), text(), text(), text(), text(), byte(),
                long(), long(), long(), long(), long(), int(), int(), byte(), byte(),
            )
        }
    }
    fun projectionWork() = list(1, 64) {
        opt {
            ProjectionWork(
                flag(), byte(), byte(), byte(), byte(), byte(),
                text(), text(), text(), long(), long(), long(), long(), long(),
                WorkCounter(long(), long()), WorkCounter(long(), long()), WorkCounter(long(), long()),
            )
        }
    }
    fun patternTrials() = list(1, 64) {
        opt {
            PatternRegistration(
                int(), text(), flag(), f(), opt { f() }, int(), int(), int(), int(), int(), int(),
                long(), long(), long(), long(), long(),
                list(77, 49) {
                    PatternObservation(byte(), xy(), xy(), LocalFrame(d(), d(), d(), d()), d(), int())
                },
            )
        }
    }

    fun cellEvidence(): CellEvidence {
        require(n != 0)
        fun vector(limit: Int) = FloatArray(count(4, limit)) { f() }
        return CellEvidence(
            n, int(), int(), d(), long(), long(), long(), long(), vector(cells),
            list(59, 6) {
                RegisteredCellGrid(
                    xy(), xy(), xy(), opt { IntArray(3) { byte() } }, opt { f() }, opt { f() },
                    vector(81), vector(cells),
                )
            },
        ).also { it.verify() }
    }

    fun exposure() = ExposureEvidence(
        flag(), int(), int(), int(), int(), int(), xy(), f(), d(), d(),
        int(), int(), int(), int(), list(12, 128) { ExposureTap(int(), int(), int()) },
        int(), opt { int() }, long(), long(), long(), long(), long(),
        bytes(2048*2048), bytes(2048*2048),
    ).also { require(!it.accepted || n > 0) }

    fun opticalPlane() = OpticalPlane(
        int().also { require(it in 2..65535) }, int().also { require(it in 2..65535) },
        DoubleArray(9) { d().also { require(it.isFinite()) } },
    )
    fun searchWindow(): SearchWindow {
        val w = int()
        val h = int()
        val x = int()
        val y = int()
        val rw = int()
        val rh = int()
        require(w in 2..65535 && h in 2..65535 && x in 0 until w && y in 0 until h)
        require(rw in 2..w-x && rh in 2..h-y)
        val stride = byte()
        val closed = flag()
        val inverted = flag()
        require(stride == 1 || stride == 2 || stride == 4)
        val carrier = opt {
            CarrierEvidence(
                int(), int(), d(), int(), int(),
                DoubleArray(9) { d().also { require(it.isFinite()) } },
                int(), int(), int(), int(), long(), long(), long(), long(), int(),
            ).also { c ->
                require(!closed && !inverted && minOf(rw, rh) / stride >= 130)
                require(c.k in 3..96 && c.l in -64..64 && c.k*c.k + c.l*c.l <= 96*96)
                require(c.concentration.isFinite() && c.concentration > 0)
                require(c.patches in 1..576 && c.passes in 1..10 && c.attempts in 1..6)
                require(c.originU in -256..256 && c.originV in -256..256)
                require(c.du in -1..1 && c.dv in -1..1 && c.du*c.du + c.dv*c.dv == 1)
                require(minOf(c.fftUs, c.patchesUs, c.solveUs, c.scanUs) >= 0)
                require(c.demodulation[8] == 1.0)
            }
        }
        require(carrier != null || stride == 2)
        return SearchWindow(w, h, x, y, rw, rh, stride, closed, inverted, carrier)
    }
    fun boundary(): BoundaryEvidence {
        fun number() = d().also { require(it.isFinite()) }
        val w = int().also { require(it in 128..65535) }
        val h = int().also { require(it in 128..65535) }
        fun window(): IntArray {
            val v = IntArray(4) { int() }
            require(v[0] in 0 until w && v[1] in 0 until h)
            require(v[2] in 128..w-v[0] && v[3] in 128..h-v[1])
            return v
        }
        val initial = window()
        val search = window()
        for (i in 0..1) {
            require(search[i] <= initial[i] && search[i]+search[i+2] >= initial[i]+initial[i+2])
        }
        val participation = f().also { require(it > 0f && it <= 1.001f) }
        val corners = List(4) { Point2D(number(), number()) }
        val angle = number()
        val strength = number().also { require(it > 0) }
        val rotation = int().also { require(it in 0..3) }
        val quiet = int().also { require(it in 0..12) }
        val trials = int().also { require(it in 1..480) }
        val score = number().also { require(it > 0) }
        val count = if (n == 21) 3 else 4
        val targets = listOf(
            Point2D(3.5, 3.5), Point2D(n-3.5, 3.5), Point2D(3.5, n-3.5), Point2D(n-6.5, n-6.5),
        )
        val controls = list(32, 6 * count) {
            BoundaryControl(Point2D(number(), number()), Point2D(number(), number()))
        }
        require(controls.isNotEmpty() && controls.size % count == 0)
        controls.forEachIndexed { index, control ->
            require(control.module == targets[index % count])
        }
        val refined = flag()
        val m = DoubleArray(9) { number() }
        val map = OpticalPlane(w, h, m)
        for (i in 0..2) map.project(targets[i])
        fun duration() = long().also { require(it >= 0) }
        return BoundaryEvidence(
            w, h, initial, search, participation, corners, angle, strength,
            rotation, quiet, trials, score, controls, refined, m,
            duration(), duration(), duration(), duration(),
        )
    }
    private fun submoduleTaps(a: ApertureEvidence): FloatArray {
        val taps = FloatArray(9 * count(36, cells).also { require(it == cells) }) { f().also { require(it in 0f..255.001f) } }
        for (i in a.luma.indices) {
            var sum = 0f
            for (j in 0..8) sum += taps[i*9+j]
            require(kotlin.math.abs(sum/9f - a.luma[i]) <= .0001f)
        }
        return taps
    }
    fun rail(a: ApertureEvidence): RailEvidence {
        val response = requireNotNull(a.response)
        require(response.model.isRail())
        val support = requireNotNull(response.format)
        val taps = submoduleTaps(a)
        val scale = f().also { require(it in 32f..255.001f) }
        val variance = f().also { require(it.isFinite() && it >= 1f) }
        fun row() = FloatArray(count(4, cells).also { require(it == cells) }) {
            f().also { require(it.isFinite() && it >= 0f) }
        }
        val energy = row()
        val threshold = row()
        for (i in energy.indices) {
            require(3f * threshold[i] + .001f >= maxOf(.375f * scale, energy[i]))
        }
        val (word, aMask, bMask) = checkedFormat(support)
        return RailEvidence(taps, scale, variance, energy, threshold, word, aMask, bMask)
    }

    fun orderedFormat(): OrderedFormat {
        val support = formatSupport(allowErasures = true)
        val (anchor, first, second) = checkedFormat(support)
        return OrderedFormat(support, anchor, first, second)
    }

    private fun formatSupport(allowErasures: Boolean) = FormatSupport(byte(), byte(), byte()).also {
        val d = maxOf(it.first, it.second)
        require(minOf(it.first, it.second) == 0 && d <= 3)
        require(it.reserveBits == intArrayOf(1, 7, 10, 14)[d] || (allowErasures && it.reserveBits == 29))
    }

    private fun checkedFormat(support: FormatSupport): Triple<Int, Int, Int> {
        val word = short().also { require(it < 32768) }
        var remainder = word xor 0x5412
        for (i in 14 downTo 10) if (remainder and (1 shl i) != 0) {
            remainder = remainder xor (0x537 shl (i - 10))
        }
        require(remainder == 0)
        val aMask = short().also { require(it < 32768) }
        val bMask = short().also { require(it < 32768) }
        val u = aMask.countOneBits()
        val v = bMask.countOneBits()
        if (u + v == 0) {
            require(support.reserveBits != 29)
        } else {
            require(support.reserveBits == 29)
            require(minOf(u + support.first, v + support.second) == 0)
            require(u + v + 2 * (support.first + support.second) <= 6)
        }
        return Triple(word, aMask, bMask)
    }

    fun visibility(a: ApertureEvidence): VisibilityEvidence {
        val response = requireNotNull(a.response)
        require(response.model.isScreen())
        val taps = submoduleTaps(a)
        val support = bytes(cells).also { require(it.size == cells && it.all { v -> v.toInt() in 0..9 }) }
        val discrepancy = FloatArray(count(4, cells).also { require(it == cells) }) {
            f().also { require(it in -1.00001f..1.00001f) }
        }
        val (word, first, second) = checkedFormat(requireNotNull(response.format))
        fun cost(i: Int) = a.costs[i].toInt() and 255
        fun block() = int().also { require(it in a.thresholds.indices) }
        val changed = a.changed.toHashSet()
        val exceptions = list(10, a.thresholds.size) {
            val b = block()
            val module = cell().also { require(it in changed) }
            val prefix = byte()
            require((a.thresholds[b].toInt() and 255) <= prefix && cost(module) in (prefix + 1)..254)
            val alternatives = short().also { require(it in 1..cells) }
            val reserve = byte().also { require(it == 1 + 32 - (alternatives - 1).countLeadingZeroBits()) }
            OutsideChange(b, module, prefix, alternatives, reserve)
        }
        require(exceptions.distinctBy { it.block }.size == exceptions.size)
        require(exceptions.distinctBy { it.module }.size == exceptions.size)
        val revisited = HashMap<Int, OuterSample>()
        val exchange = opt {
            val radius = d().also { require(it.isFinite() && it > a.radius) }
            val sampling = long().also { require(it in 0..a.samplingUs) }
            val used = HashSet<Int>()
            val prefixes = IntArray(cells)
            val conflicts = list(21, a.thresholds.size) {
                val b = block()
                val prefix = byte().also { require(it in 1..253) }
                val syndrome = bytes(68)
                val witness = bytes(68)
                require(syndrome.isNotEmpty() && syndrome.size == witness.size)
                val weight = syndrome.indices.sumOf { i ->
                    (syndrome[i].toInt() and witness[i].toInt() and 255).countOneBits()
                }
                require(weight % 2 == 1)
                fun fresh() = cell().also { require(used.add(it) && it !in a.filled) }
                val candidates = list(2, cells) { fresh().also { prefixes[it] = prefix } }
                val outside = list(2, cells) { fresh().also { require(cost(it) in (prefix + 1)..254) } }
                require(candidates.isNotEmpty() && outside.isNotEmpty())
                PrefixConflict(b, prefix, syndrome, witness, candidates, outside)
            }
            require(conflicts.isNotEmpty() && conflicts.distinctBy { it.block }.size == conflicts.size)
            val requested = conflicts.flatMap { it.candidates }
            val samples = list(40, cells) {
                val module = cell()
                val previous = f().also { require(it.isFinite() && it != 0f) }
                val tier = byte().also { require(it in 1..prefixes[module]) }
                val outer = FloatArray(8) { f().also { require(it in 0f..255.001f) } }
                val replacement = opt {
                    f().also { require(it.isFinite() && it != 0f && (it < 0f) != (previous < 0f)) }
                }
                require(cost(module) == if (replacement == null) tier else 255)
                OuterSample(module, previous, tier, outer, replacement)
            }
            require(requested == samples.map { it.module })
            for (s in samples) revisited[s.module] = s
            val symbols = int()
            val signs = int()
            val dirty = int()
            val rebuilt = int()
            require(symbols in 1..signs && signs == samples.count { it.replacement != null })
            require(dirty == conflicts.size && rebuilt == 0)
            require(conflicts.all { c -> c.candidates.any { revisited[it]?.replacement != null } })
            ObservationExchange(radius, sampling, conflicts, samples, symbols, signs, dirty, rebuilt)
        }
        // Sensor and parity provenance have different domains. A retired
        // observation can never reappear as a charged or filled position.
        val sign = if (response.model == "dark-screen") -1f else 1f
        val delta = response.high - response.low
        val mid = (response.high + response.low) * .5f
        fun score(low: Float) = (sign * (low - delta * .125f) * 14f / delta).coerceIn(-12f, 12f)
        for (i in 0 until cells) {
            val prior = revisited[i]
            var minimum = Float.MAX_VALUE
            for (j in 0..8) minimum = minOf(minimum, sign * (taps[9*i+j] - mid))
            val measured = score(minimum)
            val tier = if (sign * measured > 0) {
                (1f + (1f - discrepancy[i]) * 126.5f).coerceIn(1f, 254f).toInt()
            } else 255
            require(tier == (prior?.cost ?: cost(i)))
            if (prior != null) {
                require(kotlin.math.abs(prior.previous - measured) < .0001f)
                val secondScore = score(prior.taps.minOf { sign * (it - mid) })
                require((secondScore * sign < 0f) == (prior.replacement != null))
                prior.replacement?.let { require(kotlin.math.abs(it - secondScore) < .0001f) }
            }
        }
        return VisibilityEvidence(taps, support, discrepancy, word, first, second, exceptions, exchange)
    }


    fun transfer(a: ApertureEvidence): TransferEvidence {
        val response = requireNotNull(a.response)
        require(response.format == null && a.costs.isEmpty() && a.filled.isEmpty())
        val radial = response.model == "radial-transfer"
        require(radial || response.model == "directed-transfer")
        fun rows(n: Int) = 9 * count(36, n).also { require(it == n) }
        val taps = submoduleTaps(a)
        val weights = FloatArray(rows(if (radial) 25 else 9)) { f().also { require(it.isFinite()) } }
        val pedestal = f().also { require(it.isFinite()) }
        val sigma = opt { d().also { require(it.isFinite() && it > 0.0) } }
        require(radial == (sigma != null))
        val pilots = list(2, cells) { cell() }
        require(pilots.size >= 32 && pilots.zipWithNext().all { (a, b) -> a < b })
        fun error() = d().also { require(it.isFinite() && it >= 0) }
        val fitRms = error()
        val damping = f().also { require(it.isFinite() && it > 0f) }
        val iterations = int().also { require(it in 1..26) }
        val residual = error()
        val restored = FloatArray(count(4, cells).also { require(it == cells) }) {
            f().also { require(it.isFinite()) }
        }
        return TransferEvidence(taps, weights, pedestal, sigma, pilots, fitRms, damping, iterations, residual, restored)
    }

    fun fixedAperture(): ApertureEvidence {
        fun level() = f().also { require(it in 0f..255.001f) }
        val model = text().also {
            require(it.isRail() || it.isScreen() || it in setOf("local-envelope", "dark-cover", "light-cover", "local-mean", "radial-transfer", "directed-transfer"))
        }
        val low = level()
        val high = level()
        val cover = model == "dark-cover" || model == "light-cover"
        require(high - low >= (if (model == "local-envelope" || cover || model.isScreen()) 10f else 4f))
        val expected = if (cover) cells else 0
        val tails = list(8, expected) { (level() to level()).also { require(it.first <= it.second) } }
        require(tails.size == expected)
        val field = if (model == "local-mean" || model.isScreen()) cells else expected
        val residual = FloatArray(count(4, field).also { require(it == field) }) {
            f().also { require(it.isFinite() && (model != "local-mean" || it in 0f..255.001f)) }
        }
        val format = opt { formatSupport(model.isRail() || model.isScreen()) }
        val meta = LocalResponse(model, low, high, tails, residual, format)
        val source = opt { opticalPlane() }
        return aperture(source, erasureLift(allowEmpty = true), meta)
    }
    fun erasureLift(allowEmpty: Boolean = false): Map<Int, Boolean> {
        val assignments = list(3, cells) { cell() to flag() }
        val lift = assignments.toMap()
        require((allowEmpty || lift.isNotEmpty()) && lift.size == assignments.size)
        return lift
    }
    fun aperture(
        source: OpticalPlane?, filled: Map<Int, Boolean>, response: LocalResponse? = null,
    ): ApertureEvidence {
        fun positive() = d().also { require(it.isFinite() && it > 0.0) }
        fun rms() = d().also { require(it.isFinite() && it >= 0.0) }
        val phase = if (response == null) AperturePhase(
            int().also { require(it in 1..2*cells) }, positive(), rms(), rms(),
            DoubleArray(8) { d().also { require(it.isFinite()) } },
        ) else null
        val x = ApertureEvidence(
            phase, response, positive(),
            list(16, cells) { xy().also { require(it.x.isFinite() && it.y.isFinite()) } },
            FloatArray(count(4, cells).also { require(it == cells) }) { f().also { require(it in 0f..255.001f) } },
            bytes(cells), bytes(256), list(2, cells) { cell() }, list(2, cells) { cell() },
            long().also { require(it >= 0 && (phase != null || it == 0L)) }.takeIf { phase != null },
            long(), long(), long(), source, filled,
        )
        require(x.centers.size == cells && x.costs.none { it.toInt() == 0 })
        require(minOf(x.samplingUs, x.regressionUs, x.verificationUs) >= 0)
        if (response != null) require((response.format != null) == x.costs.isNotEmpty())

        if (x.costs.isEmpty()) {
            require(x.thresholds.isEmpty() && x.admitted.isEmpty() && x.changed.isEmpty() && x.filled.isEmpty())
        } else {
            require(x.costs.size == cells && x.thresholds.isNotEmpty() && (x.changed.isNotEmpty() || x.filled.isNotEmpty()))
            val support = x.admitted.toSet()
            require(support.size == x.admitted.size && x.changed.toSet().size == x.changed.size)
            require(x.filled.keys.none { it in support })
            require(x.changed.all { it in support } && support.none { x.costs[it].toInt() == -1 })
        }
        return x
    }
    fun temporal() = TemporalEvidence(
        int(), int(), int(), int(), long(), plane(),
        list(14, 32) {
            OpticalFrame(long(), short(), FloatArray(count(4, 2 * cells).also {
                require(it == 2 * cells)
            }) { f() })
        },
    ).also { t -> require(t.source.all { it.toInt() == -1 || (it.toInt() and 255) < t.frames.size }) }
}
