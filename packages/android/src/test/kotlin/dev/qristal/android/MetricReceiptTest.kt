package dev.qristal.android

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.*
import org.junit.Test

/** Independent encodings of the extension, including a call with no winner. */
class MetricReceiptTest {
    private fun receipt(size: Int, build: ByteBuffer.() -> Unit): ByteArray {
        val w = ByteBuffer.allocate(16384).order(ByteOrder.LITTLE_ENDIAN)
        w.putInt(0x32545251).putInt(0).putInt(size)
        w.section(1) {
            repeat(5) { putInt(0) }
            putInt(1)
            put(ByteArray(164)) // empty decision
        }
        w.build()
        w.putInt(4, w.position() - 8)
        return w.array().copyOf(w.position())
    }
    private fun ByteBuffer.section(tag: Int, contents: ByteBuffer.() -> Unit) {
        put(tag.toByte())
        val start = position()
        putInt(0)
        contents()
        putInt(start, position() - start - 4)
    }

    @Test fun verifiedEdgeRegistrationPreservesInputOrderAndRejectsInvalidMeasurements() {
        val n = 21
        fun packet(size: Int = n, blocks: Int = 1, len: Int = 2*n*n, bad: Float = 0f, after: Int = 4, mode: Byte = 2) =
            receipt(size) {
                repeat(blocks) {
                    section(30) {
                        val channel = "lattice-refined-tree".toByteArray()
                        putInt(channel.size).put(channel).put(mode)
                        putInt(416).putInt(301).putInt(3).putInt(19).putInt(after)
                        putInt(len)
                        repeat(n*n) { i -> putFloat(i.toFloat() + bad).putFloat((i+2).toFloat()) }
                        putInt(n*n)
                        repeat(n*n) { i -> putFloat(-i.toFloat()) }
                    }
                }
            }
        val trace = RecoveryTrace.fromByteArray(packet(), n)
        val fit = requireNotNull(trace.edgeFit)
        assertEquals(SamplingSource.ADAPTIVE, fit.sourceSampling)
        assertEquals(n*n, fit.initialCenters.size)
        assertEquals(Point2D(21.0, 23.0), fit.initialCenters[trace.inputIndex(1, true)])
        assertEquals(-21f, fit.initialLlr[trace.inputIndex(1, true)], 0f)
        assertEquals(4, fit.after)
        assertNull(RecoveryTrace.fromByteArray(packet(blocks = 0), n).edgeFit)
        for (bad in listOf(packet(blocks = 2), packet(len = n*n), packet(bad = Float.NaN),
            packet(after = 19), packet(mode = 10))) {
            assertThrows(IllegalArgumentException::class.java) { RecoveryTrace.fromByteArray(bad, n) }
        }
        assertThrows(IllegalArgumentException::class.java) { RecoveryTrace.fromByteArray(packet(size = 0), 0) }
    }

    @Test fun tangentFormatNeedsAnExactAnchorAndItsMeasuredReserve() {
        val n = 21
        fun packet(aperture: Boolean = true, ranked: Boolean = true, present: Boolean = true,
                   word: Int = 0x5412, first: Int = 0, second: Int = 3,
                   distance: Int = 2, reserve: Int = 29) = receipt(n) {
            if (aperture) section(8) {
                putInt(12).putDouble(1.0).putDouble(0.1).putDouble(0.05)
                repeat(8) { putDouble(0.0) }
                putDouble(1.0).putInt(n*n)
                repeat(n*n) { putDouble(1.0).putDouble(2.0) }
                putInt(n*n)
                repeat(n*n) { putFloat(100f) }
                if (ranked) {
                    putInt(n*n).put(ByteArray(n*n) { 1 })
                    putInt(1).put(1)
                    repeat(2) { putInt(1).putShort(0) }
                } else repeat(4) { putInt(0) }
                repeat(4) { putLong(10) }
            }
            if (present) section(31) {
                put(0).put(distance.toByte()).put(reserve.toByte())
                putShort(word.toShort()).putShort(first.toShort()).putShort(second.toShort())
            }
        }
        val f = requireNotNull(RecoveryTrace.fromByteArray(packet(), n).orderedFormat)
        assertEquals(OrderedFormat(FormatSupport(0, 2, 29), 0x5412, 0, 3), f)
        assertNull(RecoveryTrace.fromByteArray(packet(present = false), n).orderedFormat)
        assertEquals(10, RecoveryTrace.fromByteArray(packet(second = 0, reserve = 10), n)
            .orderedFormat?.support?.reserveBits)
        for (bad in listOf(packet(aperture = false), packet(ranked = false), packet(word = 0x5413),
            packet(first = 1), packet(distance = 3), packet(second = 0), packet(reserve = 10),
            packet(second = 0, reserve = 7))) {
            assertThrows(IllegalArgumentException::class.java) { RecoveryTrace.fromByteArray(bad, n) }
        }
    }

    @Test fun interruptedSearchMetadataSurvivesNoWinner() {
        fun raw(rows: Int = 1, scale: Int = 0, extra: Int = 0) = receipt(0) {
            section(27) { putInt(3).putInt(0) }
            section(26) { putInt(1).put(0) }
            section(28) {
                putInt(rows).put(1)
                repeat(5) { putInt(0) }
                put(scale.toByte())
                repeat(5) { putLong(0) }
                putInt(0).putInt(0).put(0).put(0)
            }
            if (extra != 0) section(extra) { put(0) }
        }
        val bytes = raw()
        val t = RecoveryTrace.fromByteArray(bytes, 0)
        t.validate()
        assertEquals(3, requireNotNull(t.admissionLog).omitted)
        assertNull(requireNotNull(t.projectionWork).single())
        assertEquals(0, requireNotNull(t.observationRoutes?.single()).computedSteps)
        assertArrayEquals(bytes, t.toByteArray())
        val old = RecoveryTrace.fromByteArray(receipt(0) {}, 0)
        assertNull(old.observationRoutes)
        val route = requireNotNull(t.observationRoutes?.single())
        assertThrows(IllegalArgumentException::class.java) {
            route.copy(refit = "invalid").checkAgainst(t.schedule.decisions.single(), null)
        }
        for (scale in 4..16) RecoveryTrace.fromByteArray(raw(scale = scale), 0).validate()
        for (bad in listOf(raw(2), raw(scale = 3), raw(scale = 17), raw(extra = 2), raw(extra = 25),
            raw(extra = 26), raw(extra = 29))) {
            assertThrows(IllegalArgumentException::class.java) { RecoveryTrace.fromByteArray(bad, 0).validate() }
        }
    }

    @Test fun graphStepsOnMissHaveAnIdentityAndMonotoneCharges() {
        fun raw(root: Long = 42, graph: Int = 0, after: Long = 66, predecessor: Int = 0,
                waiting: Int = 2, source: String = "detector", count: Int = 1, scale: Int = 12) = receipt(0) {
            section(29) {
                putInt(count).put(1)
                putLong(42).putLong(9).putLong(root).putLong(9)
                put(graph.toByte()).put(predecessor.toByte()).put(scale.toByte()).put(waiting.toByte())
                putInt(source.length).put(source.toByteArray())
                putLong(14667).putLong(18).putLong(39000)
                putLong(2).putLong(3).putLong(3).putLong(4).putLong(33).putLong(after)
            }
        }
        val bytes = raw()
        val trace = RecoveryTrace.fromByteArray(bytes, 0)
        trace.validate()
        val g = requireNotNull(trace.graphSteps?.single())
        assertEquals(9L, g.seq)
        assertEquals(42L, g.rootFrame)
        assertEquals(WorkCounter(33, 66), g.spentQ48)
        assertEquals(0, g.graph)
        val d = trace.schedule.decisions.single()
        val admission = QueueOffer(9, "Rung4LatticeChartAtlas", "test", "admit", 0, 400, 900, 900, 1, 18, 1, 12)
        g.checkAgainst(d, null, AdmissionLog(0, listOf(admission)), null)
        g.checkAgainst(d, null, AdmissionLog(1, emptyList()), null)
        for (bad in listOf(admission.copy(seq = 3), admission.copy(evalLimit = 99),
            admission.copy(evaluations = 3), admission.copy(trials = 5),
            admission.copy(spentQ48 = 35), admission.copy(reason = "hold"))) {
            assertThrows(IllegalArgumentException::class.java) {
                g.checkAgainst(d, null, AdmissionLog(0, listOf(bad)), null)
            }
        }
        assertThrows(IllegalArgumentException::class.java) { g.checkAgainst(d, g, null, null) }
        assertThrows(IllegalArgumentException::class.java) {
            g.copy(spentQ48 = WorkCounter(33, 33)).checkAgainst(d, null, null, null)
        }
        assertArrayEquals(bytes, trace.toByteArray())
        assertNull(RecoveryTrace.fromByteArray(receipt(0) {}, 0).graphSteps)
        for (scale in 4..16) RecoveryTrace.fromByteArray(raw(scale = scale), 0).validate()
        for (bad in listOf(raw(scale = 3), raw(scale = 17), raw(root = 43), raw(graph = 2), raw(predecessor = 1), raw(after = 32),
            raw(source = "resume"), raw(source = "other"), raw(waiting = 4), raw(count = 2))) {
            assertThrows(IllegalArgumentException::class.java) {
                RecoveryTrace.fromByteArray(bad, 0).validate()
            }
        }
    }

    @Test fun secondMeasurementOnMiss() {
        fun raw(n: Int = 1, failed: Boolean = false) = receipt(0) {
            section(11) {
                putInt(n)
                if (n > 0) {
                    put(1).putInt(5).put("prior".toByteArray())
                    putInt(80).putInt(5).putInt(90).putInt(8).putInt(880)
                    putLong(680).put(0).put(0).put(1)
                    for (s in intArrayOf(3200, 5500, 850, 99)) putShort(s.toShort())
                    if (failed) put(1).put(1).putInt(0) else put(0)
                }
            }
        }
        val t = RecoveryTrace.fromByteArray(raw(), 0)
        val m = requireNotNull(t.metrics?.single()?.decision)
        assertEquals(680L, m.costUs)
        assertFalse(m.used)
        assertEquals(99, m.forecast?.parents)
        assertNull(t.metric)
        assertNull(RecoveryTrace.fromByteArray(receipt(0) {}, 0).metrics)
        for (bad in listOf(raw(0), raw(2), raw(failed = true))) {
            assertThrows(IllegalArgumentException::class.java) { RecoveryTrace.fromByteArray(bad, 0) }
        }
    }

    @Test fun optionalFramesAgreeWithTheRecordedPosition() {
        fun trial(fit: Double = 2.0, length: Int = 1, parent: Boolean = true) = receipt(21) {
            section(3) {
                put(ByteArray(35)).putInt(0).putInt(1)
                putInt(0).putInt(0).putInt(7).putInt(8).putDouble(1.5).putDouble(3.0)
                putInt(0)
            }
            if (parent) section(12) {
                put(0).putInt(1)
                putDouble(1.25).putDouble(3.0).putDouble(1.50).putDouble(3.0)
                putFloat(.25f).putFloat(0f).putFloat(.5f).putFloat(0f).put(1).put(0)
            }
            section(13) {
                fun matrix(a: Double) { putDouble(a).putDouble(0.0).putDouble(0.0).putDouble(1.0) }
                putInt(5).put("phase".toByteArray())
                matrix(2.0)
                putInt(length)
                repeat(length) { matrix(1.0); matrix(1.6); matrix(fit) }
            }
        }
        val t = RecoveryTrace.fromByteArray(trial(), 21)
        val f = requireNotNull(t.metric?.frames)
        assertEquals("phase", f.method)
        assertEquals(1.6, f.sites.single().prior.a, 0.0)
        for (bad in listOf(trial(Double.NaN), trial(1.9), trial(length = 0), trial(parent = false))) {
            assertThrows(IllegalArgumentException::class.java) { RecoveryTrace.fromByteArray(bad, 21) }
        }
    }

    @Test fun phaseRequiresCorrespondingVertexAndFiniteMeasurement() {
        fun raw(i: Int = 0, x: Double = 1.5, f: Float = .25f, v: Float = 0f,
                power: Float = .75f, present: Byte = 1, address: Boolean = true, count: Int = 1) = receipt(21) {
            if (address) section(3) {
                put(ByteArray(35)).putInt(0).putInt(1)
                putInt(i).putInt(0).putInt(7).putInt(8).putDouble(x).putDouble(3.0)
                putInt(0)
            }
            section(12) {
                put(1).putInt(count)
                putDouble(1.3).putDouble(3.0).putDouble(1.5).putDouble(3.0)
                putFloat(f).putFloat(v).putFloat(power).putFloat(0f).put(present).put(0)
            }
        }
        val t = RecoveryTrace.fromByteArray(raw(), 21)
        val g = requireNotNull(t.metric)
        assertTrue(g.inherited)
        val p = g.sites.single()
        assertEquals(t.addresses?.corners?.single()?.source, p.after)
        assertEquals(PhaseAxis(.25f, .75f), p.u)
        assertNull(p.v)
        for (bad in listOf(raw(i = -1), raw(i = 1), raw(x = 2.0), raw(f = Float.NaN),
            raw(f = -.6f), raw(v = .1f), raw(present = 2), raw(power = 1.1f),
            raw(address = false), raw(count = 2501))) {
            assertThrows(IllegalArgumentException::class.java) { RecoveryTrace.fromByteArray(bad, 21) }
        }
    }

    @Test fun measuredPatternsAreScopedToTheAttemptAndTheInput() {
        fun packet(width: Byte = 5, x: Double = 18.5, edgeRows: Int = 100, charged: Long = 280,
                   after: Float = 0.92f, votes: Int = 4, label: String = "no-hit", mask: Int = 128) = receipt(0) {
            val origin = position() - 164
            put(origin + 24, 4) // NO_RESULT
            putLong(origin + 66, 300L).putLong(origin + 74, 400L).putLong(origin + 82, 500L)
            putInt(origin + 125, 48)
            putShort(origin + 149, mask.toShort()).putShort(origin + 151, 1)
            section(17) {
                putInt(1).put(1).putInt(25).putInt(label.length).put(label.toByteArray())
                put(0).putFloat(.5f).put(1).putFloat(after)
                putInt(15).putInt(edgeRows).putInt(8).putInt(22).putInt(6).putInt(40)
                putLong(10).putLong(10).putLong(charged).putLong(30).putLong(40)
                putInt(1).put(width).putDouble(x).putDouble(18.5)
                putDouble(110.5).putDouble(140.5)
                putDouble(4.0).putDouble(-1.5).putDouble(1.0).putDouble(3.0)
                putDouble(1.25).putInt(votes)
            }
        }
        val trace = RecoveryTrace.fromByteArray(packet(), 0)
        assertTrue(trace.hasPatterns)
        val value = requireNotNull(trace.patternTrials?.single())
        assertFalse(value.accepted)
        assertEquals(280L, value.fitUs)
        assertEquals(Point2D(4.0, 1.0), value.patterns.single().basis.map(1.0, 0.0))
        assertEquals(Point2D(110.5, 140.5), value.patterns.single().center)
        for (bad in listOf(packet(width = 6), packet(x = Double.NaN), packet(edgeRows = 12),
            packet(charged = 281L), packet(after = Float.NaN), packet(label = "accepted"),
            packet(votes = -1), packet(mask = 64))) {
            assertThrows(IllegalArgumentException::class.java) { RecoveryTrace.fromByteArray(bad, 0) }
        }
    }

}
