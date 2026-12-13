package dev.qristal.field

import kotlin.math.*

/** Coordinates in the recorded WGS84 datum. Tile math uses normalized Web Mercator. */
internal data class GeoFix(val lat: Double, val lon: Double, val accuracyM: Double? = null) {
    init {
        require(lat in -90.0..90.0 && lon in -180.0..180.0)
    }
    val world: MapPoint get() {
        val a = Math.toRadians(lat.coerceIn(-85.05112878,85.05112878))
        return MapPoint((lon+180)/360, ((1-asinh(tan(a))/PI)/2).coerceIn(0.0, 1.0))
    }
    val metersPerWorld get() = 40075016.686 * cos(Math.toRadians(lat.coerceIn(-85.05112878,85.05112878)))
}

internal data class MapPoint(val x: Double, val y: Double)
internal data class MapViewPort(val x: Double, val y: Double, val zoom: Double) {
    fun worldSize(tilePx: Double) = tilePx * 2.0.pow(zoom)
    fun offset(p: MapPoint, tilePx: Double): MapPoint {
        val side = worldSize(tilePx)
        val dx = p.x-x
        return MapPoint((dx-floor(dx+0.5))*side, (p.y-y)*side)
    }

    // Pan and scale about the previous finger centroid in viewport-relative pixels.
    fun move(tilePx: Double, centerX: Double, centerY: Double, dx: Double, dy: Double, factor: Double): MapViewPort {
        if (!factor.isFinite() || factor <= 0) return this
        val next = (zoom + log2(factor)).coerceIn(0.0,19.0)
        val a = worldSize(tilePx)
        val b = tilePx * 2.0.pow(next)
        val newX = x + centerX/a - (centerX+dx)/b
        val newY = y + centerY/a - (centerY+dy)/b
        return MapViewPort(newX-floor(newX), newY.coerceIn(0.0,1.0), next)
    }

    companion object {
        fun single(fix: GeoFix, heightDp: Double): MapViewPort {
            val p = fix.world
            val span = max(170.0, 2.8*(fix.accuracyM ?: 90.0))
            val z = log2(fix.metersPerWorld*heightDp / (span*256))
            return MapViewPort(p.x,p.y,z.coerceIn(0.0,17.5))
        }
        fun fit(fixes: List<GeoFix>, widthDp: Double, heightDp: Double): MapViewPort {
            require(fixes.isNotEmpty())
            val points = fixes.map { it.world }
            // Cut at the largest gap to fit both sides of the antimeridian.
            val xs = points.map { it.x }.sorted()
            val split = xs.indices.maxBy { (xs.getOrNull(it+1) ?: xs[0]+1) - xs[it] }
            val left = xs[(split+1)%xs.size]
            val right = xs[split] + if (split == xs.lastIndex) 0 else 1
            val top = points.minOf { it.y }
            val bottom = points.maxOf { it.y }
            if (right-left < 1e-12 && bottom-top < 1e-12)
                return single(fixes.first(), min(widthDp,heightDp))
            val z = log2(min(widthDp / (256*(right-left)), heightDp / (256*(bottom-top))))
            return MapViewPort(((left+right)/2)%1, (top+bottom)/2, z.coerceIn(0.0,18.0))
        }
    }
}

internal data class MapGroup(val p: MapPoint, val members: List<Int>)

/** Group nearby hits without changing their recorded locations. Every member is selectable. */
internal fun pinGroups(points: List<MapPoint>, diameter: Double, selected: Int): List<MapGroup> {
    val grid = hashMapOf<Pair<Int,Int>, MutableList<Int>>()
    val groups = mutableListOf<MutableList<Int>>()
    fun add(i: Int) {
        val p = points[i]
        val col = floor(p.x/diameter).toInt()
        val row = floor(p.y/diameter).toInt()
        for (x in col-1..col+1) for (y in row-1..row+1) {
            val nearby = grid[x to y] ?: continue
            for (idx in nearby) {
                val anchor = points[groups[idx].first()]
                if (hypot(p.x-anchor.x,p.y-anchor.y) < diameter) {
                    groups[idx].add(i)
                    return
                }
            }
        }
        grid.getOrPut(col to row) { mutableListOf() }.add(groups.size)
        groups.add(mutableListOf(i))
    }
    if (selected in points.indices) add(selected)
    for (i in points.indices) if (i != selected) add(i)
    return groups.map { MapGroup(points[it.first()], it) }
}
