package dev.qristal.android

/**
 * Identity of one lattice action within a reader session. [frame] and [seq]
 * refer to the job that ran. [rootFrame], [rootSeq] and [graph] identify
 * the retained graph across handoffs. These counters have no meaning across
 * processes. A refreshed measurement gets its own number. A zero graph means
 * that no graph was emitted by this action.
 *
 * The admission window can expire before the action returns. The counters
 * cover just this decision, excluding the enclosing rung's final accounting.
 */
data class GraphStep(
    val frame: Long,
    val seq: Long,
    val rootFrame: Long,
    val rootSeq: Long,
    val graph: Int,
    val predecessor: Int,
    val scaleEighths: Int,
    val waiting: Int,
    val source: String,
    val admissionUs: Long,
    val admissionEvaluations: Long,
    val limitUs: Long,
    val evaluations: WorkCounter,
    val trials: WorkCounter,
    val spentQ48: WorkCounter,
) {
    internal fun checkAgainst(
        d: DecisionRecord, previous: GraphStep?, queue: AdmissionLog?, work: ProjectionWork?,
    ) {
        if (previous != null) {
            require(previous.frame == frame && previous.evaluations.after <= evaluations.before)
            require(previous.trials.after <= trials.before && previous.spentQ48.after <= spentQ48.before)
        }
        if (queue != null) {
            val admission = queue.entries.firstOrNull { it.seq == seq && it.reason == "admit" }
            if (admission == null) {
                require(queue.omitted > 0)
            } else {
                require(admission.work == "Rung4LatticeChartAtlas" && admission.evalLimit == admissionEvaluations)
                require(admission.startUs <= d.startUs && admission.evaluations <= evaluations.before)
                require(admission.trials <= trials.before && admission.spentQ48 <= spentQ48.before)
            }
        }
        if (work != null) {
            require(evaluations.encloses(work.evaluations) && trials.encloses(work.trials))
            require(spentQ48.encloses(work.spentQ48))
        }
        require(frame > 0 && rootFrame in 1L..frame && seq >= 0 && rootSeq >= 0)
        require(admissionUs > 0 && admissionEvaluations > 0 && limitUs > 0)
        require(scaleEighths == 0 || scaleEighths in 4..16)
        require(waiting in 0..3 && (graph == 0 || predecessor < graph))
        require((graph == 0) == (d.vertices == 0))
        require(trials.before <= spentQ48.before && trials.after <= spentQ48.after)
        require(trials.delta <= spentQ48.delta)
        when (source) {
            "detector" -> require(predecessor == 0 && !d.resumed)
            "prior", "shared" -> require(predecessor > 0 && !d.resumed)
            "remeasure" -> require(predecessor > 0 && d.resumed)
            "phase-fit" -> require(d.resumed && scaleEighths > 0 && predecessor == 0)
            "resume" -> require(d.resumed && graph > 0)
            "advance" -> require(!d.resumed && graph > 0)
            else -> throw IllegalArgumentException("Invalid graph action")
        }
    }
}

private fun WorkCounter.encloses(child: WorkCounter) =
    before <= child.before && child.after <= after
