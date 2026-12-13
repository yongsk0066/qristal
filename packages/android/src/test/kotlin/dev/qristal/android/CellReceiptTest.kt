package dev.qristal.android

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.*
import org.junit.Test

class CellReceiptTest {
    private fun receipt(n: Int = 21, dx: Double = 120.0, weight: Float? = null, input: Float = 2f): ByteArray {
        val b = ByteBuffer.allocate(20_000).order(ByteOrder.LITTLE_ENDIAN)
        b.putInt(0x32545251).putInt(0).putInt(n)
        b.put(1).putInt(24)
        repeat(6) { b.putInt(0) }
        b.put(18)
        val marker = b.position()
        b.putInt(0)
        val repeat = weight == null
        b.putInt(256).putInt(120).putDouble(if (repeat) 5.0 * (1.0 / 3.0) else 5.0 * .46)
        repeat(4) { b.putLong(it.toLong()) }
        if (weight == null) b.putInt(0) else {
            b.putInt(441)
            repeat(441) { b.putFloat(weight) }
        }
        b.putInt(if (repeat) 2 else 1)
        repeat(if (repeat) 2 else 1) { k ->
            b.putDouble(3.0 + dx * k).putDouble(4.0)
            b.putDouble(5.0).putDouble(0.0).putDouble(0.0).putDouble(5.0)
            b.put(1).put(0).put(1).put(3)
            if (repeat) b.put(1).putFloat(.8f).put(1).putFloat(.76f).putInt(1).putFloat(.52f)
            else b.put(0).put(0).putInt(0)
            b.putInt(441)
            repeat(441) { b.putFloat(if (k == 0) input else -4f) }
        }
        b.putInt(marker, b.position() - marker - 4)
        b.putInt(4, b.position() - 8)
        return b.array().copyOf(b.position())
    }

    @Test fun orderedInputsReplayTheVerifier() {
        val trace = RecoveryTrace.fromByteArray(receipt(), 21)
        trace.validate()
        val c = requireNotNull(trace.cells)
        assertEquals(2, c.sources.size)
        assertEquals(CellFootprint(127, 13, 130, 16), c.footprint(1, 43))
        assertEquals(-2f, c.combinedLlr(43), 0f)
        val tc = requireNotNull(RecoveryTrace.fromByteArray(receipt(weight = .5f), 21).cells)
        assertEquals(.5f, tc.combinedLlr(0), 0f)
    }

    @Test fun malformedEvidenceIsNotAValidReceipt() {
        for (bad in listOf(receipt(dx = 10.0), receipt(input = Float.NaN),
                receipt(weight = 2f), receipt(dx = 1000.0))) {
            assertTrue(runCatching { RecoveryTrace.fromByteArray(bad, 21).validate() }.isFailure)
        }
    }
}
