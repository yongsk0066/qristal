package dev.qristal.android

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.*
import org.junit.Test

class WireReaderTest {
    private fun header(revision: Int = 1, flags: Int = 0) =
        ByteBuffer.allocate(256).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("QRS1".toByteArray())
            position(70)
            put(revision.toByte())
            put(flags.toByte())
        }

    private fun raster(flags: Int) = header(flags = flags).apply {
        put(68, 1) // Trace present
        put(0).putInt(0).putInt(0).put(0) // No conditioning, channel, finders or mesh
        putInt(2).putInt(4).put(byteArrayOf(1, 2, 3, 4))
        repeat(4) { putInt(0) } // No QR size, LLRs, states or unmasked data
        repeat(6) { put(0) } // Format and version fields
        repeat(2) { putInt(0) } // No blocks or segments
    }

    private fun parse(buf: ByteBuffer) = WireReader.parseDecodeWire(buf, buf.position())

    @Test fun legacyAndCurrentMiss() {
        for (revision in 0..1) {
            val result = parse(header(revision).put(69, 2))
            assertEquals(SearchStatus.DEADLINE_REACHED, result.searchStatus)
            assertTrue(result.symbols.isEmpty())
            assertNull(result.trace)
        }
    }

    @Test fun rasterNeedsRectifiedSampler() {
        val trace = requireNotNull(parse(raster(0x83)).trace)
        assertEquals(SamplingSource.RECTIFIED, trace.sampling)
        assertTrue(trace.transposed)
        assertArrayEquals(byteArrayOf(1,2,3,4), trace.rectifiedGray)
        assertThrows(IllegalArgumentException::class.java) { parse(raster(2)) }
    }

    @Test fun rejectUnknownAndMalformedFields() {
        for (bad in listOf(header(2), header(0, 1), header(flags = 127), header().put(69, 99),
            header().putInt(4, Int.MAX_VALUE), header().put(0), raster(3).putInt(73, -1),
            raster(3).putInt(86, Int.MAX_VALUE), raster(3).putInt(98, -1))) {
            assertThrows(IllegalArgumentException::class.java) { parse(bad) }
        }
        val truncated = raster(3)
        assertThrows(IllegalArgumentException::class.java) {
            WireReader.parseDecodeWire(truncated, truncated.position() - 1)
        }
    }

    @Test fun fullThenWinningThenGeometry() {
        val compact = DecodeOptions(withSamples = true, withGeometry = true)
        assertEquals(3, compact.traceMode)
        assertEquals(1, compact.copy(withTrace = true).traceMode)
        assertEquals(2, compact.copy(withSamples = false).traceMode)
        assertEquals(0, DecodeOptions().traceMode)
    }

    private fun schedule(n: Int) = ByteBuffer.allocate(41).order(ByteOrder.LITTLE_ENDIAN).apply {
        putInt(0x32545251).putInt(33).putInt(n)
        put(1).putInt(24)
        repeat(3) { i -> putInt(i).putInt(0) }
    }.array()

    @Test fun recoveryOwnsEvidenceOnMissAndRejectsBrokenSections() {
        val wire = header(2).apply {
            put(68, 1)
            put(0).putInt(0).putInt(0).put(0)
            repeat(6) { putInt(0) }
            repeat(6) { put(0) }
            putInt(0).putInt(0)
            put(schedule(0))
        }
        val t = requireNotNull(parse(wire).trace?.recovery)
        wire.array().fill(0)
        assertEquals(1, t.schedule.omittedHandoffs)
        assertEquals(2, t.schedule.omittedDecisions)
        assertArrayEquals(schedule(0), t.toByteArray())
        assertEquals(4, DecodeOptions(withRecovery = true).traceMode)
        assertEquals(5, DecodeOptions(withTrace = true, withRecovery = true).traceMode)
        val a = schedule(0)
        val repeated = a + a.copyOfRange(12, a.size)
        repeated[4] = (repeated.size - 8).toByte()
        val wrong = listOf(a.copyOf(40), repeated, schedule(21), schedule(0).apply { this[13] = 25 },
            schedule(0).apply { this[12] = 4 }, schedule(0).apply { this[21] = 1 })
        wrong.forEach { raw ->
            assertThrows(IllegalArgumentException::class.java) { RecoveryTrace.fromByteArray(raw, 0) }
        }
    }

    @Test fun unalignedBulkArraysKeepLittleEndianBitsAndLogicalIndices() {
        val n = 21
        val count = n * n
        val bits = intArrayOf(0, Int.MIN_VALUE, 1, 0x3f800000, 0x7f7fffff, -0x42000000)
        val bytes = ByteBuffer.allocateDirect(16384).order(ByteOrder.LITTLE_ENDIAN)
        // Vary byte alignment by changing the UTF-8 channel length.
        repeat(4) { padding ->
            bytes.clear()
            bytes.put(header(2, 0x81).put(68, 1).array(), 0, 72)
            bytes.put(0).putInt(padding).put(ByteArray(padding) { 65 }).putInt(0).put(0)
            bytes.putInt(0).putInt(0).putInt(n).putInt(count)
            repeat(count) { bytes.putInt(bits[it % bits.size]) }
            bytes.putInt(count).put(ByteArray(count)).putInt(0)
            repeat(6) { bytes.put(0) }
            bytes.putInt(0).putInt(0).putInt(0x314d5351).putInt(2 * count)
            repeat(2 * count) { bytes.putFloat((it - 19).toFloat()) }
            bytes.put(0).put(schedule(n))
            val tr = requireNotNull(parse(bytes).trace)
            bytes.clear()
            bytes.put(ByteArray(bytes.capacity()))
            assertArrayEquals(IntArray(count) { bits[it % bits.size] }, tr.softLlr.map { it.toRawBits() }.toIntArray())
            assertArrayEquals(FloatArray(2 * count) { (it - 19).toFloat() }, tr.moduleCenters, 0f)
            val receipt = requireNotNull(tr.recovery)
            assertEquals(n, receipt.inputIndex(1, tr.transposed))
            assertEquals(1, receipt.inputIndex(1, false))
            assertThrows(IllegalArgumentException::class.java) { receipt.inputIndex(count, false) }
        }
    }
    @Test fun actualApertureEvidenceAndSupportBounds() {
        val n = 21
        val count = n * n
        val wire = ByteBuffer.allocate(16000).order(ByteOrder.LITTLE_ENDIAN)
        wire.put(schedule(n)).put(8)
        val offset = wire.position()
        wire.putInt(0).putInt(90).putDouble(3.5).putDouble(.11).putDouble(.02)
        repeat(8) { wire.putDouble(.03 * it) }
        wire.putDouble(.9).putInt(count)
        repeat(count) { wire.putDouble(it + .1).putDouble(it + .3) }
        wire.putInt(count)
        repeat(count) { wire.putFloat((it % 255) + .11f) }
        wire.putInt(count).put(ByteArray(count) { if (it == 17) 7 else -1 })
        wire.putInt(1).put(7).putInt(1).putShort(17).putInt(1)
        val changed = wire.position()
        wire.putShort(17)
        repeat(4) { wire.putLong(12L + it) }
        wire.putInt(4, wire.position() - 8).putInt(offset, wire.position() - offset - 4)
        fun read() = RecoveryTrace.fromByteArray(wire.array().copyOf(wire.position()), n)
        val receipt = read()
        receipt.validate()
        val a = requireNotNull(receipt.aperture)
        assertEquals(17.1, a.centers[17].x, 0.0)
        assertEquals(17.11f, a.luma[17], 0.00001f)
        assertEquals(listOf(17), a.changed)
        assertEquals(15L, a.verificationUs)
        wire.putShort(changed, 16)
        assertThrows(IllegalArgumentException::class.java) { read().validate() }
        wire.putShort(changed, count.toShort())
        assertThrows(IllegalArgumentException::class.java) { read().validate() }
        wire.putShort(changed, 17).putDouble(offset + 8, Double.NaN)
        assertThrows(IllegalArgumentException::class.java) { read().validate() }
        assertNull(RecoveryTrace.fromByteArray(schedule(n), n).aperture)
    }

    @Test fun windowAndFixedRadiometryAreNotAnUnmeasuredPhase() {
        val n = 21
        val count = n*n
        val wire = ByteBuffer.allocate(32000).order(ByteOrder.LITTLE_ENDIAN)
        wire.put(schedule(n))
        fun len(begin: Int) { wire.putInt(begin, wire.position() - begin - 4) }
        fun read() = RecoveryTrace.fromByteArray(wire.array().copyOf(wire.position()), n)
        wire.put(19)
        val search = wire.position()
        wire.putInt(0).putInt(780).putInt(850).putInt(13).putInt(14).putInt(705).putInt(723)
        wire.put(2).put(0).put(0).put(1)
        wire.putInt(81).putInt(-2).putDouble(.08).putInt(41).putInt(7)
        fun identity() { repeat(9) { wire.putDouble(if (it % 4 == 0) 1.0 else 0.0) } }
        identity()
        wire.putInt(-7).putInt(-8)
        val direction = wire.position()
        wire.putInt(0).putInt(1)
        repeat(4) { wire.putLong(it.toLong()) }
        wire.putInt(2)
        len(search)
        wire.put(20)
        val record = wire.position()
        val model = "local-envelope".toByteArray()
        wire.putInt(0).putInt(model.size).put(model)
        wire.putFloat(22f).putFloat(243f).putInt(0).putInt(0)
        wire.put(1).put(0).put(2)
        val reserve = wire.position()
        wire.put(10).put(1).putInt(780).putInt(850)
        identity()
        wire.putInt(0).putDouble(.5).putInt(count)
        repeat(count) { wire.putDouble(2.0 + it).putDouble(3.0 + it) }
        wire.putInt(count)
        repeat(count) { wire.putFloat(82f) }
        wire.putInt(count).put(ByteArray(count) { if (it == 7) 2 else -1 })
        wire.putInt(1).put(2).putInt(1).putShort(7).putInt(1).putShort(7)
        val timing = wire.position()
        repeat(4) { wire.putLong(it.toLong()) }
        len(record)
        wire.putInt(4, wire.position() - 8)
        val result = read()
        val w = requireNotNull(result.searchWindow)
        assertEquals(81, requireNotNull(w.carrier).k)
        // Center on reduced plane is at (176,180), i.e. (365.5,374.5) in L0.
        val addr = requireNotNull(w.carrierAddress(Point2D(365.5,374.5)))
        assertEquals(8.0, addr.x, 0.0)
        assertEquals(-7.0, addr.y, 0.0)
        val a = requireNotNull(result.aperture)
        assertNull(a.phase)
        assertNull(a.phaseUs)
        assertEquals(10, a.response?.format?.reserveBits)
        assertEquals(9, a.samples(0).size)
        wire.putLong(timing, 9)
        assertThrows(IllegalArgumentException::class.java) { read() }
        wire.putLong(timing, 0).put(reserve, 1)
        assertThrows(IllegalArgumentException::class.java) { read() }
        wire.put(reserve, 10).putInt(direction, 1)
        assertThrows(IllegalArgumentException::class.java) { read() }
        wire.putInt(direction, 0).putInt(search + 12, Int.MAX_VALUE)
        assertThrows(IllegalArgumentException::class.java) { read() }
    }




    @Test fun visibilityTighteningIsDistinctFromParityAndIncompleteReceiptsFailClosed() {
        // Synthetic wire shape only. RecoverySmoke checks the actual
        // coordinate map, signs, costs, parity rows and SDK integration.
        val n = 21
        val k = n*n
        val w = ByteBuffer.allocate(100000).order(ByteOrder.LITTLE_ENDIAN)
        w.put(schedule(n))
        fun end(pos: Int) { w.putInt(pos, w.position() - pos - 4) }
        fun read(): RecoveryTrace {
            w.putInt(4, w.position() - 8)
            return RecoveryTrace.fromByteArray(w.array().copyOf(w.position()), n)
        }
        fun reject() { assertThrows(IllegalArgumentException::class.java) { read() } }
        val name = "dark-screen".toByteArray()
        w.put(20)
        val fixed = w.position()
        w.putInt(0).putInt(name.size).put(name)
        w.putFloat(30f).putFloat(230f).putInt(0).putInt(k)
        repeat(k) { w.putFloat(0f) }
        w.put(1).put(0).put(0).put(1).put(0).putInt(0).putDouble(.31).putInt(k)
        repeat(k) { w.putDouble(.5+it%n).putDouble(.5+it/n) }
        w.putInt(k)
        repeat(k) { w.putFloat(30f) }
        w.putInt(k).put(ByteArray(k) { if (it == 224) (-1).toByte() else if (it == 223) (-2).toByte() else 1 })
        w.putInt(1).put(5).putInt(2).putShort(222).putShort(223).putInt(1).putShort(223)
        w.putLong(0).putLong(50).putLong(0).putLong(0)
        end(fixed)
        reject()
        w.put(24)
        val start = w.position()
        w.putInt(0).putInt(k)
        repeat(k*9) { w.putFloat(30f) }
        w.putInt(k).put(ByteArray(k)).putInt(k)
        repeat(k) { w.putFloat(if (it == 223) -1f else 1f) }
        w.putShort(0x5412).putShort(0).putShort(0)
        w.putInt(1).putInt(0).putShort(223).put(10).putShort(6)
        val charge = w.position()
        w.put(4).put(1).putDouble(.4).putLong(45)
        w.putInt(1).putInt(0).put(11).putInt(2).put(5).put(0).putInt(2)
        val witness = w.position()
        w.put(1).put(0).putInt(2).putShort(222).putShort(224).putInt(1)
        val outside = w.position()
        w.putShort(223).putInt(2)
        w.putShort(222).putFloat(-5.25f).put(1)
        repeat(8) { w.putFloat(30f) }
        w.put(0).putShort(224).putFloat(-5.25f).put(1)
        repeat(8) { w.putFloat(if (it == 7) 230f else 30f) }
        w.put(1)
        val replacement = w.position()
        w.putFloat(8.75f).putInt(1).putInt(1).putInt(1).putInt(0)
        end(start)
        val t = read()
        val v = requireNotNull(t.visibility)
        val e = requireNotNull(v.exchange)
        val a = requireNotNull(t.aperture)
        assertEquals(223, v.exceptions.single().module)
        assertEquals(listOf(223), a.changed)
        assertEquals(8.75f, requireNotNull(e.samples[1].replacement), 0f)
        assertEquals(listOf(223), e.conflicts.single().outside)
        assertEquals(8, e.positions(a, 222).size)
        assertEquals(0, e.positions(a, 223).size)
        assertEquals((224%n)+.1, e.positions(a, 224).first().x, .0001)
        w.put(charge, 3)
        reject()
        w.put(charge, 4).put(witness, 5)
        reject()
        w.put(witness, 1).putShort(outside, 224)
        reject()
        w.putShort(outside, 223).putFloat(replacement, 8f)
        reject()
        w.putFloat(replacement, 8.75f).putInt(replacement+16, 1)
        reject()
    }


    @Test fun railKeepsTheMeasuredFormatMaskAndChargedPunctures() {
        val n = 29
        val cells = n * n
        val w = ByteBuffer.allocate(100000).order(ByteOrder.LITTLE_ENDIAN)
        w.put(schedule(n))
        fun end(pos: Int) { w.putInt(pos, w.position() - pos - 4) }
        fun read(): RecoveryTrace {
            w.putInt(4, w.position() - 8)
            return RecoveryTrace.fromByteArray(w.array().copyOf(w.position()), n)
        }
        fun reject() { assertThrows(IllegalArgumentException::class.java) { read() } }
        val name = "light-rail".toByteArray()
        w.put(20)
        val fixed = w.position()
        w.putInt(0).putInt(name.size).put(name)
        w.putFloat(43f).putFloat(255f).putInt(0).putInt(0)
        w.put(1).put(0).put(1)
        val reserve = w.position()
        w.put(29)
        w.put(0).putInt(1).putShort(300).put(0).putDouble(.31).putInt(cells)
        repeat(cells) { w.putDouble(.5+it%n).putDouble(.5+it/n) }
        w.putInt(cells)
        repeat(cells) { w.putFloat(if (it == 300) 255f else 44f) }
        w.putInt(cells).put(ByteArray(cells) { 1 })
        w.putInt(1).put(0).putInt(0).putInt(0)
        repeat(4) { w.putLong(0L) }
        end(fixed)
        reject()

        w.put(23)
        val start = w.position()
        w.putInt(0).putInt(cells)
        val raw = w.position()
        repeat(cells*9) { w.putFloat(if (it / 9 == 300) 255f else 44f) }
        w.putFloat(211f).putFloat(1f)
        w.putInt(cells)
        repeat(cells) { w.putFloat(if (it == 300) 0f else 211f) }
        w.putInt(cells)
        repeat(cells) { w.putFloat(211f/3f) }
        val anchor = w.position()
        w.putShort(0x5412).putShort(0).putShort(15)
        end(start)
        val v = requireNotNull(read().rail)
        assertEquals(4, v.secondCount)
        assertEquals(0, v.firstCount)
        assertArrayEquals(FloatArray(9) { 255f }, v.measured(300), 0f)
        w.putShort(anchor+4, 31)
        reject()
        w.putShort(anchor+4, 15).putShort(anchor+2, 1)
        reject()
        w.putShort(anchor+2, 0).putShort(anchor, 0x5413)
        reject()
        w.putShort(anchor, 0x5412).put(reserve, 7)
        reject()
        w.put(reserve, 29).putFloat(raw, 11f)
        reject()
        w.putFloat(raw, 44f).putFloat(anchor-4, Float.NaN)
        reject()
    }


    @Test fun phaseResolvedReceiptRequiresItsOriginalSamplerAndOrderedSupport() {
        val n = 21
        val cells = n * n
        val w = ByteBuffer.allocate(54000).order(ByteOrder.LITTLE_ENDIAN)
        w.put(schedule(n))
        fun end(pos: Int) { w.putInt(pos, w.position() - pos - 4) }
        fun read(): RecoveryTrace {
            w.putInt(4, w.position() - 8)
            return RecoveryTrace.fromByteArray(w.array().copyOf(w.position()), n)
        }
        fun reject() { assertThrows(IllegalArgumentException::class.java) { read() } }
        val name = "directed-transfer".toByteArray()
        w.put(20)
        val fixed = w.position()
        w.putInt(0).putInt(name.size).put(name)
        w.putFloat(43f).putFloat(221f).putInt(0).putInt(0)
        w.put(0).put(1).putInt(200).putInt(200)
        repeat(9) { w.putDouble(if (it in listOf(0,4,8)) 1.0 else 0.0) }
        w.putInt(0).putDouble(.31).putInt(cells)
        repeat(cells) { w.putDouble(.5+it%n).putDouble(.5+it/n) }
        w.putInt(cells)
        repeat(cells) { w.putFloat(44f) }
        repeat(4) { w.putInt(0) }
        repeat(4) { w.putLong(0L) }
        end(fixed)
        reject()

        w.put(22)
        val start = w.position()
        w.putInt(0).putInt(cells)
        val raw = w.position()
        repeat(9*cells) { w.putFloat(44f) }
        val rows = w.position()
        w.putInt(9)
        repeat(81) { w.putFloat(if (it/9 == 4) 86f else 0f) }
        w.putFloat(130f).put(0).putInt(32)
        val pilots = w.position()
        repeat(32) { w.putShort(it.toShort()) }
        w.putDouble(.0).putFloat(.001f).putInt(13).putDouble(0.001)
        w.putInt(cells)
        repeat(cells) { w.putFloat(-1f) }
        end(start)
        val transfer = requireNotNull(read().transfer)
        assertEquals(3, transfer.side)
        assertArrayEquals(FloatArray(9) { 44f }, transfer.measured(1), 0f)
        w.putInt(rows, 25)
        reject()
        w.putInt(rows, 9).putFloat(raw, 21f)
        reject()
        w.putFloat(raw, 44f).putShort(pilots, 1)
        reject()
        w.putShort(pilots, 0).putFloat(w.position()-4, Float.NaN)
        reject()
        w.putFloat(w.position()-4, -1f)

        w.put(2).putInt(8).putInt(0).putInt(0)
        w.put(21)
        val boundary = w.position()
        w.putInt(0).putInt(200).putInt(200)
        repeat(2) { w.putInt(0).putInt(0).putInt(200).putInt(200) }
        w.putFloat(.21f)
        repeat(8) { w.putDouble((it%2).toDouble()) }
        w.putDouble(.24).putDouble(291.0).putInt(3).putInt(0).putInt(10).putDouble(1.2)
        val controls = w.position()
        w.putInt(3)
        repeat(3) {
            val x = if (it == 1) 17.5 else 3.5
            val y = if (it == 2) 17.5 else 3.5
            w.putDouble(x).putDouble(y).putDouble(x).putDouble(y)
        }
        w.put(0)
        val matrix = w.position()
        repeat(9) { w.putDouble(if (it in listOf(0,4,8)) 1.0 else 0.0) }
        repeat(4) { w.putLong(3L) }
        end(boundary)
        assertEquals(3, requireNotNull(read().boundary).controls.size)
        w.putInt(controls, 4)
        reject()
        w.putInt(controls, 3).putDouble(controls+4, 5.0)
        reject()
        w.putDouble(controls+4, 3.5).putDouble(matrix+16, 0.25)
        reject()
        w.putDouble(matrix+16, 0.0).putInt(boundary+12, Int.MAX_VALUE)
        reject()
    }

}
