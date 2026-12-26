package dev.qristal.field

import java.nio.ByteBuffer
import org.junit.Assert.*
import org.junit.Test
import dev.qristal.field.AcquisitionCadence.Reason

class AcquisitionTest {
    private val blank = IntArray(64)
    private val changed = IntArray(64) { 17 }

    @Test fun signatureUsesTheSameStridedCropAsTheReadWithoutConsumingTheSource() {
        for (pixel in 1..3) for (w in listOf(1, 7, 16, 37)) {
            val h = w + 2
            val row = (w + 4) * pixel + 3
            val source = ByteBuffer.allocateDirect((h + 6) * row)
            source.position(5)
            val bytes = ByteArray(w * h) { (it * 127).toByte() }
            bytes.forEachIndexed { i, b ->
                source.put(5 + (i / w + 3) * row + (i % w + 2) * pixel, b)
            }
            val plane = LumaCrop(source, w, h, row, pixel, 2, 3)
            assertEquals(5, plane.buffer.position())
            assertArrayEquals(bytes, plane.snapshot())
            val expected = IntArray(64) { i ->
                val x = (i % 8 * 2 + 1) * w / 16
                val y = (i / 8 * 2 + 1) * h / 16
                bytes[y * w + x].toInt() and 255
            }
            assertArrayEquals(expected, plane.signature)
            assertEquals(5, source.position())
        }
    }

    @Test fun idleUsesAdmittedReferenceAndMovementDoesNotWait() {
        val c = AcquisitionCadence()
        assertEquals(Reason.FIRST, c.admit(0, blank))
        c.observed(null, false)
        assertNull(c.admit(33, IntArray(64) { 12 }))
        assertEquals(Reason.CHANGE, c.admit(66, changed))
        c.observed(null, false)
        assertEquals(Reason.ACQUIRE, c.admit(99, changed))
        c.observed(null, false)
        assertEquals(Reason.CHANGE, c.admit(132, blank))
    }

    @Test fun unresolvedStaticEvidenceHasBoundedBurstAndPeriodicRetry() {
        val c = AcquisitionCadence()
        assertEquals(Reason.FIRST, c.admit(0, blank))
        c.observed(null, true)
        for (t in 30L..240L step 30L) {
            assertEquals(Reason.ACQUIRE, c.admit(t, blank))
            c.observed(null, true)
        }
        assertNull(c.admit(250, blank))
        assertNull(c.admit(324, blank))
        assertEquals(Reason.PERIODIC, c.admit(325, blank))
        c.observed(null, true)
        assertNull(c.admit(340, blank))
        assertEquals(Reason.FIRST, AcquisitionCadence().admit(340, blank))
    }

    @Test fun confirmingAndLosingAHitBothRequestFreshFrames() {
        val c = AcquisitionCadence()
        c.admit(5, blank)
        c.observed("A", false)
        assertEquals(Reason.ACQUIRE, c.admit(38, blank))
        c.observed("A", false)
        assertNull(c.admit(71, blank))
        assertEquals(Reason.PERIODIC, c.admit(140, blank))
        c.observed(null, false)
        assertEquals(Reason.ACQUIRE, c.admit(173, blank))
        c.observed("B", true)
        assertEquals(Reason.ACQUIRE, c.admit(206, blank))
        c.observed("C", true)
        assertEquals(Reason.ACQUIRE, c.admit(239, blank))
    }

    @Test fun patchMotionUsesPaddedPixelsAndTheLastAdmittedReference() {
        // Each 3×3 block has an unchanged center. Both scene signatures match.
        fun frame(changed: Int, step: Int = 0): LumaCrop {
            val src = ByteBuffer.allocateDirect(64 * 27)
            src.position(2)
            for (y in 0..23) for (x in 0..23) {
                val high = y < 3 && x < changed * 3 && (x + y) % 2 != 0 && !(y == 1 && x % 3 == 1)
                src.put(2 + (1 + y) * 64 + (x + 2) * 2, ((if (high) 210 else 20) + step).toByte())
            }
            return LumaCrop(src, 24, 24, 64, 2, 2, 1)
        }
        val c = AcquisitionCadence()
        assertEquals(Reason.FIRST, c.admit(1, frame(0)))
        assertNull(c.admit(20, frame(0, 11)))
        assertNull(c.admit(30, frame(1)))
        assertArrayEquals(frame(0).signature, frame(2).signature)
        assertEquals(Reason.MOTION, c.admit(50, frame(2)))
        assertEquals(Reason.ACQUIRE, c.admit(81, frame(2, 5)))
        assertEquals(Reason.PERIODIC, c.admit(370, frame(2)))
        assertNull(c.admit(395, frame(2)))
    }
}
