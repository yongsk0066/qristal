package dev.qristal.field

import androidx.compose.ui.unit.IntSize
import org.junit.Assert.*
import org.junit.Test
import kotlin.math.abs

class MapProjectionTest {
    @Test fun fitKeepsTheDatelineTogether() {
        val points = listOf(GeoFix(35.0,179.96),GeoFix(35.01,-179.98),GeoFix(35.0,179.96))
        val view = MapViewPort.fit(points,280.0,340.0)
        assertTrue(view.zoom > 10.0)
        points.forEach {
            val p = view.offset(it.world,256.0)
            assertTrue(abs(p.x) <= 140.00001 && abs(p.y) <= 170.00001)
        }
    }

    @Test fun repeatedShotsStayCenteredAndAllAreSelectable() {
        val one = GeoFix(37.5665,126.978,25.0)
        val v = MapViewPort.fit(List(25) { one },304.0,440.0)
        val p = v.offset(one.world,256.0)
        assertEquals(0.0,p.x,.000001)
        assertEquals(0.0,p.y,.000001)
        val overlap = List(25) { p } + listOf(MapPoint(42.0,4.0), MapPoint(43.0,6.0))
        val groups = pinGroups(overlap,39.0,16)
        assertEquals(2,groups.size)
        assertEquals(16,groups.first().members.first())
        assertEquals(25,groups.first().members.size)
        assertEquals(overlap.indices.toList(),groups.flatMap { it.members }.sorted())
    }

    @Test fun gestureAnchorSurvivesZoomAndPan() {
        val view = MapViewPort(.97, .41, 7.0)
        val tile = 896.0
        val marker = MapPoint(.969, .411)
        val p = view.offset(marker,tile)
        val changed = view.move(tile,p.x,p.y,62.0,-43.0,2.45)
        val moved = changed.offset(marker,tile)
        assertEquals(p.x+62.0,moved.x,1e-6)
        assertEquals(p.y-43.0,moved.y,1e-6)
        assertEquals(view,view.move(tile,1.0,1.0,0.0,0.0,Double.NaN))
    }

    @Test fun datelineTilesWrapAndExactlyCoverTheVisibleRectangle() {
        for (zoom in listOf(2.1, 6.69, 18.92,19.0)) {
            val size = IntSize(1440,1822)
            val tiles = visibleTiles(MapViewPort(.999999,.5,zoom),size,3.5f)
            assertTrue(tiles.all { it.id.x in 0 until (1 shl it.id.z) && it.id.y in 0 until (1 shl it.id.z) })
            val covered = tiles.sumOf {
                val w = minOf(it.at.x+it.dimensions.width,size.width)-maxOf(0,it.at.x)
                val h = minOf(it.at.y+it.dimensions.height,size.height)-maxOf(0,it.at.y)
                w*h
            }
            assertEquals(size.width*size.height,covered)
        }
    }

    @Test fun badLocationsAreNotReplacedWithAnOrigin() {
        assertThrows(IllegalArgumentException::class.java) { GeoFix(90.01,0.0) }
        assertThrows(IllegalArgumentException::class.java) { GeoFix(0.0,Double.NaN) }
        assertTrue(GeoFix(-90.0,-180.0).world.y in 0.0..1.0)
        val coarse=MapViewPort.single(GeoFix(37.5,126.5,2500.0),180.0)
        val fine=MapViewPort.single(GeoFix(37.5,126.5,5.0),180.0)
        assertTrue(coarse.zoom < fine.zoom)
    }
}
