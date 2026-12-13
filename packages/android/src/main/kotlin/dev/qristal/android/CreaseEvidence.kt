package dev.qristal.android

import kotlin.math.abs
import kotlin.math.hypot

/** In the input chart orientation. u and v are in modules from the upper left
 * grid boundary. The origin of pixel coordinates is the input sensor image. */
data class CreaseMap(val lines: List<DoubleArray>, val terms: List<DoubleArray>) {
    private fun hinge(i: Int, x: Double, y: Double): Double {
        val l = lines[i]
        return l[0] * x + l[1] * y + l[2]
    }

    /** Evaluate a saved map. This does not sample an image or run any inference. */
    fun project(u: Double, v: Double, n: Int): Point2D? {
        if (n <= 0) return null
        val x = u / n - 0.5
        val y = v / n - 0.5
        fun coordinate(i: Int): Double {
            var h = terms[0][i] * x + terms[1][i] * y + terms[2][i]
            for (k in lines.indices) h += maxOf(0.0, hinge(k, x, y)) * terms[k+3][i]
            return h
        }
        val w = coordinate(2)
        if (!w.isFinite() || w <= 0.0) return null
        val p = Point2D(coordinate(0) / w, coordinate(1) / w)
        return p.takeIf { it.x.isFinite() && it.y.isFinite() }
    }

    internal fun checkShape(count: Int) {
        require(lines.size == count && terms.size == count + 3)
        require((lines + terms).all { t -> t.size == 3 && t.all { it.isFinite() } })
        require(lines.all { abs(hypot(it[0], it[1]) - 1.0) < 1e-7 })
    }
}

data class PinComparison(
    val centers: List<Point2D>, val proposed: CreaseMap, val originalScore: Double,
    val proposedScore: Double, val comparedSteps: Int, val selected: Boolean,
)

data class CreaseTap(val sensor: Point2D, val luma: Float)
data class CreaseEdge(val low: Int, val high: Int, val line: Int)

/** Evidence specific to an accepted straight-line CHART proposal.
 * Rank is conditional on fixed lines and the retained corner correspondences.
 * A search over shortlisted candidates provides no uniqueness guarantee. */
data class CreaseFit(
    val transferred: Boolean, val interior: Boolean, val closureRank: Int,
    val degrees: Int, val rank: Int, val initial: CreaseMap, val pins: PinComparison?,
    val seed: CreaseMap, val proposal: CreaseMap, val fitted: CreaseMap,
    val edges: List<CreaseEdge>, val taps: List<CreaseTap>,
    val seedScore: Double, val siblingScore: Double?, val targetScore: Float, val rankScore: Float,
    val trials: Int, val shortlist: Int, val selectedIndex: Int, val interiorSteps: Int, val finalSteps: Int,
    val fitUs: Long, val searchUs: Long, val refineUs: Long,
) {
    internal fun checkAgainst(n: Int, a: AddressEvidence, s: SurfaceFitEvidence, f: FacetEvidence) {
        require(n >= 25 && a.corners.isNotEmpty())
        require(!transferred || (!a.anchorFrame && !a.sparse))
        initial.checkShape(2)
        seed.checkShape(2)
        proposal.checkShape(3)
        fitted.checkShape(3)
        require(seedScore.isFinite() && siblingScore?.isFinite() != false)
        require(targetScore.isFinite() && rankScore.isFinite())
        require(shortlist in 1..minOf(32, trials) && selectedIndex in 0 until shortlist)
        require(interiorSteps in 0..6 && finalSteps in 0..2 && s.phaseSteps == interiorSteps + finalSteps)
        require(fitUs >= 0 && searchUs >= 0 && refineUs >= 0)
        require(interior || (pins == null && interiorSteps == 0))
        pins?.let { p ->
            p.proposed.checkShape(2)
            require(p.centers.size == 3 && p.centers.all { it.x.isFinite() && it.y.isFinite() })
            require(p.proposedScore.isFinite() && p.originalScore.isFinite())
            require(p.comparedSteps in 0..minOf(2, interiorSteps))
            require(p.selected == (p.proposedScore > p.originalScore))
        }
        require(s.incidence.size == s.incidenceEdges.size)
        require(f.transforms.size == 4 + s.incidence.size && edges.size == 3 + 2 * s.incidence.size)
        require(degrees == 17 && rank in 0..minOf(degrees, a.corners.size * 2))
        require(closureRank == 6 * s.incidence.size)
        require(edges.distinct().size == edges.size)
        require(edges.all { it.low >= 0 && it.low < it.high && it.high < f.transforms.size && it.line in 0..2 })
        for (star in s.incidenceEdges) {
            require(star.size == 4 && star.distinct().size == 4 && star.all { it in edges.indices })
            require(star.groupingBy { edges[it].line }.eachCount().values.sorted() == listOf(2, 2))
        }
        require(taps.size == 25)
        var target = 0f
        // Accumulation order follows the native column scan, before final refinement.
        for (col in 0..4) for (row in 0..4) {
            val t = taps[row * 5 + col]
            val p = requireNotNull(proposal.project(n - 8.5 + col, n - 8.5 + row, n))
            require(t.luma in 0f..255.001f && hypot(p.x - t.sensor.x, p.y - t.sensor.y) < 1e-4)
            val sign = if (maxOf(abs(col - 2), abs(row - 2)) == 1) -1f else 1f
            target += sign * (255f - t.luma)
        }
        require(abs(target - targetScore) < 0.01f)
        for (i in f.ids.indices) {
            val h = f.transforms[f.ids[i].toInt() and 255]
            val u = i % n + 0.5
            val v = i / n + 0.5
            val w = h[6]*u + h[7]*v + h[8]
            val p = requireNotNull(fitted.project(u, v, n))
            require(w > 0.0 && hypot((h[0]*u+h[1]*v+h[2])/w-p.x, (h[3]*u+h[4]*v+h[5])/w-p.y) < 1e-4)
        }
    }
}

/** Shared frame counters immediately before and after a bounded attempt. */
data class WorkCounter(val before: Long, val after: Long) {
    val delta: Long get() = after - before
    init { require(before >= 0 && after >= before) }
}

/** A completion refers only to the selected beam and enabled verification.
 * Elapsed time overlaps the enclosing decision. All offsets use the frame clock. */
data class ProjectionWork(
    val interior: Boolean, val reused: Int, val fitted: Int,
    val shortlist: Int, val selected: Int, val tried: Int,
    val stage: String, val outcome: String, val reason: String,
    val reserveUs: Long, val startUs: Long, val limitUs: Long, val elapsedUs: Long, val spillUs: Long,
    val evaluations: WorkCounter, val trials: WorkCounter, val spentQ48: WorkCounter,
) {
    internal fun checkAgainst(d: DecisionRecord) {
        require(stage in setOf("admission", "base", "transport", "beam", "refine", "sample", "verify", "evidence"))
        require(outcome in setOf("withheld", "interrupted", "bounded-miss", "verified"))
        require(reason in setOf("", "cancelled", "deadline", "evaluations", "allowance"))
        require((outcome == "withheld" || outcome == "interrupted") == reason.isNotEmpty())
        require((stage == "admission") == (outcome == "withheld"))
        require((d.attempted and 256 == 0) == (outcome == "withheld"))
        require(reused in 0..3 && fitted in 0..3 && reused and fitted == reused)
        require(shortlist in 0..32 && tried in 0..selected && tried <= d.reads)
        require(selected == minOf(shortlist, if (interior) 1 else 4))
        if (outcome == "verified") {
            require(stage == "evidence" && tried > 0 && d.status == DecisionStatus.ACCEPTED)
        }
        require(d.startUs >= 0 && startUs >= d.startUs && elapsedUs >= 0 && d.elapsedUs >= elapsedUs)
        require(startUs - d.startUs <= d.elapsedUs - elapsedUs)
        require(reserveUs >= 0 && limitUs >= 0 && elapsedUs <= Long.MAX_VALUE - startUs)
        require(spillUs == (startUs + elapsedUs - maxOf(limitUs, startUs)).coerceAtLeast(0))
        require(trials.delta <= spentQ48.delta)
    }
}
