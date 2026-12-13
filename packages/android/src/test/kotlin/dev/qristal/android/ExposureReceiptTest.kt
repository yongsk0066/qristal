package dev.qristal.android

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.*
import org.junit.Test

class ExposureReceiptTest {
    private fun receipt(winner: Boolean, center: Int = 6, x: Int = 1, length: Int = 128*128,
                        size: Int = if (winner) 21 else 0): ByteArray {
        val b = ByteBuffer.allocate(20_000).order(ByteOrder.LITTLE_ENDIAN)
        b.putInt(0x32545251).putInt(0).putInt(size)
        b.put(1).putInt(24)
        repeat(6) { b.putInt(0) }
        b.put(16)
        val marker = b.position()
        b.putInt(0)
        b.put(if (winner) 1.toByte() else 0.toByte())
        b.putInt(128).putInt(128).putInt(0).putInt(0).putInt(128)
        b.putDouble(7.0).putDouble(-1.0).putFloat(0.1f).putDouble(.3).putDouble(0.0)
        b.putInt(1).putInt(0).putInt(4).putInt(center)
        b.putInt(1).putInt(x).putInt(0).putInt(-1)
        b.putInt(0).put(1).putInt(2)
        repeat(5) { b.putLong(it * 100L) }
        b.putInt(0).putInt(length).put(ByteArray(128*128) { 68 })
        b.putInt(marker,b.position() - marker - 4)
        b.putInt(4,b.position() - 8)
        return b.array().copyOf(b.position())
    }

    @Test fun recordedPlaneAndSymmetricReplay() {
        val bytes = receipt(true)
        val trace = RecoveryTrace.fromByteArray(bytes,21)
        bytes.fill(0)
        assertTrue(trace.hasExposure)
        val e = requireNotNull(trace.exposure)
        assertTrue(e.accepted)
        assertEquals(2, e.native)
        assertEquals(300L, e.nativeUs)
        val uniform = ByteArray(128*128) { 68 }
        assertArrayEquals(uniform, e.plane)
        for (y in 0 until 128) for (x in 0 until 128) {
            assertEquals(68, e.recomputeAt(uniform,x,y))
        }
        uniform[42] = 127
        assertEquals(157, e.recomputeAt(uniform,42,0))
        assertEquals(53, e.recomputeAt(uniform,43,0))
        assertEquals(68, e.recomputeAt(uniform,0,0))
        assertFalse(requireNotNull(RecoveryTrace.fromByteArray(receipt(false),0).exposure).accepted)
    }

    @Test fun inconsistentReceiptsCannotBeDisplayed() {
        for (bad in listOf(receipt(false, center = 7), receipt(false, x = 2), receipt(false, length = 15),
            receipt(true, size = 0), receipt(false, x = Int.MIN_VALUE))) {
            assertThrows(IllegalArgumentException::class.java) { RecoveryTrace.fromByteArray(bad,0) }
        }
    }
}
