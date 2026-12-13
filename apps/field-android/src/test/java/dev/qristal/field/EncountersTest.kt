package dev.qristal.field

import org.junit.Assert.*
import org.junit.Test

class EncountersTest {
    private val paper = IntArray(64) { if (it % 5 == 0) 20 else 200 }
    private val empty = IntArray(64) { 244 }
    private val a = Target("first", 0.35, 0.5, 0.21)
    private val b = a.copy(key = "second")

    @Test fun heldQrStaysOneEncounterWithJitterAndMisses() {
        val tracks = Encounters()
        val first = tracks.observe(a, paper, 0)
        assertFalse(first.stable)
        for (i in 1..100) {
            val hit = if (i % 5 == 0) null else a.copy(x = a.x + i % 3 / 100.0)
            val sample = tracks.observe(hit, paper, i * 100L)
            if (hit != null) { assertEquals(first.id, sample.id); assertTrue(sample.stable) }
        }
    }

    @Test fun visibleDepartureRearmsButPauseAloneDoesNot() {
        val tracks = Encounters()
        val id = tracks.observe(a, paper, 0).id
        assertEquals(id, tracks.observe(a, paper, 8000).id)
        tracks.observe(null, empty, 8100)
        assertEquals(id, tracks.observe(a, paper, 8500).id)
        tracks.observe(null, empty, 8600)
        tracks.observe(null, empty, 10300)
        assertNotEquals(id, tracks.observe(a, paper, 10400).id)
    }

    @Test fun conflictingObservationsMustSettleBeforeAutosave() {
        val tracks = Encounters()
        tracks.observe(a, paper, 0)
        assertFalse(tracks.observe(b, paper, 100).stable)
        assertFalse(tracks.observe(b, paper, 200).stable)
        assertTrue(tracks.observe(b, paper, 300).stable)
    }

    @Test fun spatiallySeparatedPrintsCanHaveTheSameBytes() {
        val tracks = Encounters()
        val left = tracks.observe(a.copy(x = .1), paper, 0)
        val right = tracks.observe(a.copy(x = .9), paper, 100)
        assertNotEquals(left.id, right.id)
    }

    @Test fun unreadableSceneCanBeManuallyCapturedOnceAndNeverStabilizesAsARead() {
        val tracks = Encounters()
        val first = tracks.observe(null, empty, 0)
        assertEquals(first, tracks.observe(null, empty, 200))
        assertFalse(first.stable)
        assertNotEquals(first.id, tracks.observe(null, paper, 300).id)
    }
}
