package dev.qristal.field

import java.util.UUID
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max

internal data class Target(val key: String, val x: Double, val y: Double, val span: Double)
internal data class Encounter(val id: String, val stable: Boolean)

/** An encounter lasts across a decoder miss. A wall-clock pause alone never ends one. */
internal class Encounters {
    private data class Track(val id: String, var target: Target, var scene: IntArray, var leftAt: Long? = null)
    private data class Vote(val id: String?, val time: Long)
    private val tracks = mutableListOf<Track>()
    private val votes = ArrayDeque<Vote>()
    private var missId = UUID.randomUUID().toString()
    private var missScene: IntArray? = null

    fun observe(target: Target?, scene: IntArray, now: Long): Encounter {
        val match = target?.let { hit ->
            tracks.filter { it.target.key == hit.key }.minByOrNull { distance(it.target, hit) }
                ?.takeIf { distance(it.target, hit) <= max(0.28, max(it.target.span, hit.span) * 0.8) }
        }
        tracks.forEach { track ->
            if (track !== match && (target != null || different(track.scene, scene))) {
                if (track.leftAt == null) track.leftAt = now
            } else track.leftAt = null
        }
        tracks.removeAll { it.leftAt?.let { first -> now - first >= 1600 } == true }
        while (votes.isNotEmpty() && (votes.size >= 3 || now - votes.first().time > 500)) votes.removeFirst()
        if (target == null) {
            votes.addLast(Vote(null, now))
            val first = missScene
            if (first == null || different(first, scene)) {
                missId = UUID.randomUUID().toString()
                missScene = scene
            }
            return Encounter(missId, false)
        }
        missScene = null
        val track = match ?: Track(UUID.randomUUID().toString(), target, scene).also { tracks.add(it) }
        track.target = target
        track.scene = scene
        votes.addLast(Vote(track.id, now))
        val others = votes.any { it.id != null && it.id != track.id }
        return Encounter(track.id, !others && votes.count { it.id == track.id } >= 2)
    }

    private fun distance(a: Target, b: Target) = hypot(a.x - b.x, a.y - b.y)

    private fun different(a: IntArray, b: IntArray): Boolean {
        return a.indices.sumOf { abs(a[it] - b[it]) } > a.size * 16
    }
}
