package dev.qristal.android

/** Scheduling and solver facts for one R4 decision. Zero scale means no
 * target was computed. A yield is an offer, and dispatch starts preparation.
 * Neither proves that a candidate was evaluated or a payload accepted. */
data class ObservationRoute(
    val offer: String,
    val projection: String,
    val transfer: String,
    val continuation: String,
    val refit: String,
    val scaleEighths: Int,
    val reserveUs: Long,
    val handoffRemainingUs: Long,
    val handoffEvaluations: Long,
    val handoffTrials: Long,
    val handoffSpentQ48: Long,
    val restoredSteps: Int,
    val computedSteps: Int,
    val suspendedPass: Int,
    val suspendedStep: Int,
) {
    internal fun checkAgainst(d: DecisionRecord, work: ProjectionWork?) {
        require(offer in setOf("", "primary", "available", "already-seen", "no-slot", "invalid-grid", "scale-alias", "not-detail"))
        require(projection in setOf("", "disabled", "terminal", "unsupported", "lower-support", "insufficient-sites", "eligible", "time-gate"))
        require(transfer in setOf("", "yield", "dispatch", "verified", "expired", "cancelled", "evaluations", "ledger", "too-late"))
        require(continuation in setOf("", "verified", "projection", "address", "advance"))
        require(refit in setOf("", "open", "after-probe", "held", "declined", "retry", "expired", "resampled", "reevaluate"))
        require(scaleEighths == 0 || scaleEighths in 4..16)
        require(reserveUs >= 0 && handoffRemainingUs >= 0 && handoffEvaluations >= 0)
        require(handoffTrials in 0..handoffSpentQ48)
        require(restoredSteps in 0..96 && computedSteps in 0..384)
        require(suspendedPass in 0..2 && suspendedStep in 0..47)
        if (suspendedPass == 0) require(suspendedStep == 0)
        if (suspendedPass != 0) {
            require(d.status != DecisionStatus.ACCEPTED && d.vertices > 0)
            require(restoredSteps + computedSteps >= suspendedStep)
        }
        if (offer == "available") require(scaleEighths > 0 && d.phase == "metric")
        if (transfer == "dispatch") {
            require(scaleEighths > 0 && d.view == "compact" && d.conditioned == "reserved-compact")
        }
        if (transfer == "yield") require(reserveUs > 0 && handoffRemainingUs >= reserveUs)
        if (continuation == "verified" || transfer == "verified") require(d.status == DecisionStatus.ACCEPTED)
        if (reserveUs > 0) {
            require(offer == "available" && transfer.isNotEmpty())
            require(projection == "eligible" || projection == "time-gate")
            require(reserveUs <= d.remainingUs && handoffRemainingUs <= d.remainingUs)
        } else {
            require(handoffRemainingUs == 0L && handoffEvaluations == 0L && handoffTrials == 0L && handoffSpentQ48 == 0L)
        }
        if (work != null) require(reserveUs == work.reserveUs)
    }
}
