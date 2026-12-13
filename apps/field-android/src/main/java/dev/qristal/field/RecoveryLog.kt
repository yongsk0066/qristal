package dev.qristal.field

import dev.qristal.android.ChartCursor
import dev.qristal.android.DecisionEstimate
import dev.qristal.android.RecoveryTrace
import dev.qristal.android.RevisionEvidence
import org.json.JSONArray
import org.json.JSONObject

/** Metrics worker only. A missing section means no evidence, never a zero-cost operation. */
internal fun RecoveryTrace.metrics(): JSONObject {
    fun ChartCursor.json() = JSONObject()
        .put("proposal", proposal).put("calls", calls).put("queue", queue)
        .put("stepsU", stepsU).put("stepsV", stepsV).put("cutAxis", cutAxis)
        .put("demand", demand).put("sent", sent)
    fun DecisionEstimate.json() = JSONObject()
        .put("parents", parents).put("correctBp", correctByDeadlineBp)
        .put("completeBp", completeByDeadlineBp).put("timeFractionBp", timeFractionBp)
    fun RevisionEvidence.json() = JSONObject()
        .put("before", beforeConflicts).put("after", afterConflicts).put("us", elapsedUs)
        .put("affectedLlr", affectedLlr).put("total", total).put("moved", moved)
        .put("updatedBlocks", updatedBlocks).put("rebuiltBases", rebuiltBases)
        .put("signs", changedSigns).put("symbols", changedSymbols)
        .put("layoutRebuilt", layoutRebuilt).put("levelsChanged", levelsChanged)
        .put("beforeNullity", beforeNullity).put("afterNullity", afterNullity)
        .put("probes", independentProbes.size).put("witnessRows", rows.size)
    val decisions = JSONArray()
    for ((i, d) in schedule.decisions.withIndex()) {
        val row = JSONObject()
            .put("phase", d.phase).put("view", d.view).put("resumed", d.resumed)
            .put("requested", d.requested).put("conditioned", d.conditioned)
            .put("peer", d.peer).put("selected", d.selected).put("status", d.status.name)
            .put("startUs", d.startUs).put("remainingUs", d.remainingUs)
            .put("prepareEndUs", d.prepareEndUs).put("sitesEndUs", d.sitesEndUs).put("graphEndUs", d.graphEndUs)
            .put("elapsedUs", d.elapsedUs).put("solveUs", d.solveUs).put("readUs", d.readUs)
            .put("verifyUs", d.verifyUs).put("registrationUs", d.registrationUs)
            .put("vertices", d.vertices).put("edges", d.edges).put("components", d.components)
            .put("disagreements", d.disagreements).put("support", d.support?.takeIf { it.isFinite() })
            .put("gap", d.originGap?.takeIf { it.isFinite() }).put("attempted", d.attempted)
            .put("reads", d.reads).put("deep", d.deep).put("aliases", d.aliases)
            .put("entered", d.entered?.json()).put("exited", d.exited?.json())
            .put("acquisition", d.acquisition?.json()).put("addresses", d.addresses?.json())
            .put("revisit", d.revisit?.json()).put("noHitReads", d.noHitReads)
            .put("failedProbe", d.failedRead?.revision?.json())
        patternTrials?.get(i)?.let { p ->
            row.put("patterns", JSONObject().put("outcome", p.outcome).put("size", p.size)
                .put("before", p.before).put("after", p.after).put("deep", p.deep)
                .put("finders", p.patterns.count { it.width == 7 }).put("alignment", p.patterns.count { it.width == 5 })
                .put("constrained", p.constrained).put("edges", p.edges)
                .put("groups", p.groups).put("reduced", p.reduced)
                .put("moved", p.moved).put("retained", p.retained)
                .put("observeUs", p.observeUs).put("graphUs", p.graphUs).put("fitUs", p.fitUs)
                .put("sampleUs", p.sampleUs).put("verifyUs", p.verifyUs))
        }
        d.join?.let { j ->
            row.put("join", JSONObject().put("elapsedUs", j.elapsedUs).put("outcome", j.outcome)
                .put("checked", j.checked).put("dropped", j.dropped).put("strict", j.strict)
                .put("single", j.single).put("higher", j.higher).put("complete", j.complete)
                .put("verified", j.verified).put("unverified", j.unverified))
        }
        decisions.put(row)
    }
    // A miss can exhaust the budget during discovery, before the first
    // lattice decision. Preserve the work that ran and the queue's own
    // admission estimates separately. Nested durations must not be added.
    return JSONObject().put("decisions", decisions).put("omittedDecisions", schedule.omittedDecisions)
        .put("omittedIntervals", schedule.omittedIntervals)
        .put("intervals", JSONArray().apply {
            schedule.intervals.forEach { i ->
                put(JSONObject().put("work", i.work).put("channel", i.channel)
                    .put("startUs", i.startUs).put("durationUs", i.durationUs))
            }
        })
        .put("admissionLog", admissionLog?.let { log ->
            JSONObject().put("omitted", log.omitted).put("entries", JSONArray().apply {
                log.entries.forEach { a ->
                    put(JSONObject().put("seq", a.seq).put("work", a.work).put("channel", a.channel)
                        .put("reason", a.reason).put("startUs", a.startUs).put("gateUs", a.gateUs)
                        .put("remainingUs", a.remainingUs).put("frameRemainingUs", a.frameRemainingUs)
                        .put("evaluations", a.evaluations).put("evalLimit", a.evalLimit)
                        .put("trials", a.trials).put("spentQ48", a.spentQ48))
                }
            })
        })
        .put("edgeFit", edgeFit?.let { fit ->
            JSONObject().put("sourceChannel", fit.sourceChannel).put("sourceSampling", fit.sourceSampling.name)
                .put("support", fit.support).put("edges", fit.edges).put("steps", fit.steps)
                .put("before", fit.before).put("after", fit.after)
        })
        .put("omittedHandoffs", schedule.omittedHandoffs)
        .put("handoffs", JSONArray().apply {
            schedule.handoffs.forEach { h ->
                put(JSONObject().put("startUs", h.startUs).put("durationUs", h.durationUs)
                    .put("before", h.before).put("identity", h.identity).put("after", h.after).put("result", h.result))
            }
        }).put("winnerRevision", revision?.json()).put("temporalGain", temporal?.conditionalGain)
        .put("cells", cells?.let { c ->
            JSONObject().put("sources", c.sources.size)
                .put("detected", c.sources.count { it.finderErrors != null })
                .put("tempered", c.coherence.isNotEmpty())
                .put("associationUs", c.associationUs).put("samplingUs", c.samplingUs)
                .put("verificationUs", c.verificationUs).put("checkUs", c.checkUs)
                .put("minParity", c.sources.mapNotNull { it.paritySupport.minOrNull() }.minOrNull())
        })
        .put("searchWindow", searchWindow?.let { w ->
            JSONObject().put("planeWidth", w.planeWidth).put("planeHeight", w.planeHeight)
                .put("left", w.left).put("top", w.top).put("width", w.width).put("height", w.height)
                .put("stride", w.stride).put("closed", w.closed).put("inverted", w.inverted)
                .put("carrier", w.carrier?.let { c ->
                    JSONObject().put("k", c.k).put("l", c.l).put("concentration", c.concentration)
                        .put("patches", c.patches).put("passes", c.passes).put("attempts", c.attempts)
                        .put("originU", c.originU).put("originV", c.originV).put("du", c.du).put("dv", c.dv)
                        .put("fftUs", c.fftUs).put("patchesUs", c.patchesUs).put("solveUs", c.solveUs)
                        .put("scanUs", c.scanUs).put("demodulation", JSONArray(c.demodulation.toList()))
                })
        })
        .put("boundary", boundary?.let { b ->
            JSONObject().put("planeWidth", b.planeWidth).put("planeHeight", b.planeHeight)
                .put("initial", JSONArray(b.initial.toList())).put("search", JSONArray(b.search.toList()))
                .put("participation", b.participation).put("angleRadians", b.angle).put("strength", b.strength)
                .put("rotation", b.rotation).put("quiet", b.quiet).put("trials", b.trials)
                .put("addressScore", b.addressScore).put("controls", b.controls.size)
                .put("edgeRefined", b.edgeRefined).put("moduleToPlane", JSONArray(b.moduleToPlane.toList()))
                .put("boundaryUs", b.boundaryUs).put("addressUs", b.addressUs)
                .put("controlsUs", b.controlsUs).put("verificationUs", b.verificationUs)
        })
        .put("transfer", transfer?.let { t ->
            JSONObject().put("side", t.side).put("pilots", t.pilots.size).put("sigma", t.sigma)
                .put("pedestal", t.pedestal).put("fitRms", t.fitRms).put("damping", t.damping)
                .put("iterations", t.iterations).put("residual", t.residual)
                .put("weights", t.weights.size).put("taps", t.taps.size)
        })
        .put("aperture", aperture?.let { a ->
            JSONObject().put("source", if (a.source == null) "rectified" else "projective-l0")
                .put("orderedFormat", orderedFormat?.let { f ->
                    JSONObject().put("anchor", f.anchor)
                        .put("firstDistance", f.support.first).put("secondDistance", f.support.second)
                        .put("firstErased", f.firstErased).put("secondErased", f.secondErased)
                        .put("reserveBits", f.support.reserveBits)
                })
                .put("response", a.response?.let { r ->
                    JSONObject().put("model", r.model).put("low", r.low).put("high", r.high)
                        .put("tails", r.tails.size).put("residuals", r.residual.size)
                        .put("firstDistance", r.format?.first).put("secondDistance", r.format?.second)
                        .put("reserveBits", r.format?.reserveBits)
                })
                .put("phaseUs", a.phaseUs).put("samplingUs", a.samplingUs)
                .put("regressionUs", a.regressionUs).put("verificationUs", a.verificationUs)
                .put("initialRms", a.initialRms).put("finalRms", a.finalRms).put("boundaries", a.boundaries)
                .put("admittedBits", a.admitted.size).put("changedBits", a.changed.size)
                .put("filledBits", a.filled.size)
        })
}
