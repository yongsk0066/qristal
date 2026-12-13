package dev.qristal.android

/** Consensus used by the solver. Address is the pattern center in modules.
 * Center and both columns of the basis are in input pixels. Peak is the
 * contrast response of the highest ranked vote, not a payload probability. */
data class PatternObservation(
    val width: Int,
    val address: Point2D,
    val center: Point2D,
    val basis: LocalFrame,
    val peak: Double,
    val votes: Int,
)

/** One attempt, including failures. Substage times are part of the
 * corresponding solve, sample and check costs in [DecisionRecord]. */
class PatternRegistration internal constructor(
    val size: Int, val outcome: String, val deep: Boolean,
    val before: Float, val after: Float?,
    val constrained: Int, val edges: Int, val groups: Int,
    val reduced: Int, val moved: Int, val retained: Int,
    val observeUs: Long, val graphUs: Long, val fitUs: Long,
    val sampleUs: Long, val verifyUs: Long,
    val patterns: List<PatternObservation>,
) {
    val accepted: Boolean get() = outcome == "accepted"

    internal fun checkAgainst(d: DecisionRecord) {
        require(size in 25..177 && (size - 17) % 4 == 0)
        require(d.vertices in 1..2500 && d.attempted and 128 != 0)
        require(outcome in listOf("observe", "no-alignment", "thin", "graph", "no-edge",
            "fit", "filtered", "alias", "sample", "sampled", "accepted", "no-hit"))
        require(before in -1f..1f && (after == null || after in -1f..1f))
        val checked = accepted || outcome == "no-hit"
        require((after != null) == (checked || outcome == "sampled"))
        require(!deep || checked && d.deep > 0)
        require(!accepted || d.status == DecisionStatus.ACCEPTED)
        require(constrained in 0..d.vertices && groups in 0..d.vertices)
        require(moved in 0..d.vertices && retained in 0..d.vertices)
        require(edges in 0..(64*d.vertices) && reduced in 0..edges)
        val costs = listOf(observeUs, graphUs, fitUs, sampleUs, verifyUs)
        require(costs.all { it in 0..Long.MAX_VALUE/5 })
        require(observeUs + graphUs + fitUs <= d.solveUs)
        require(sampleUs <= d.readUs && verifyUs <= d.verifyUs)
        if (checked) require(groups > 0 && retained >= 24 && patterns.any { it.width == 5 })
        require(patterns.distinctBy { it.address }.size == patterns.size)
        for (p in patterns) {
            require(p.width == 5 || p.width == 7)
            require(p.votes in 1..20_000 && p.peak in 0.0..5.0)
            require(p.center.x.isFinite() && p.center.y.isFinite())
            with(p.basis) { require(norm.isFinite() && (a*this.d-b*c).isFinite() && a*this.d != b*c) }
            val f = p.width / 2.0
            for (x in listOf(p.address.x, p.address.y)) {
                require(x in f..(size - f) && x % 1 == 0.5)
            }
        }
    }
}
