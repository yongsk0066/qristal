package dev.qristal.field

import androidx.compose.ui.geometry.Offset
import org.junit.Assert.*
import org.junit.Test
import kotlin.math.*

class SymbolSurfaceTest {
    private val corners = floatArrayOf(0f,0f,200f,0f,200f,200f,0f,200f)
    @Test fun bothWindingsPadOutwardAndFollowQuarticCameraCorners() {
        val edge = SymbolSurface.from(0,null,0,null,0.0,0.0,0,corners)!!.boundary(48)
        for (loop in listOf(edge, listOf(edge[0])+edge.drop(1).reversed())) {
            val paths = hudBrackets(loop,1f)
            assertEquals(4, paths.size)
            val tl = paths[0]
            assertEquals(-7.5f, tl.minOf { it.x },0.001f)
            assertEquals(-7.5f, tl.minOf { it.y },0.001f)
            assertTrue(tl.none { it.x == -7.5f && it.y == -7.5f })
            assertTrue(tl.all { it.x <= 29 && it.y <= 29 })
        }
        cameraQuarter.forEach { (x,y) -> assertEquals(1f, x.pow(4)+y.pow(4),0.0001f) }
    }

    @Test fun warpedFieldBeatsQuadAndExtrapolatesExactlyHalfACell() {
        val n = 33
        val centers = FloatArray(n*n*2) { i ->
            val x = (i/2%n)+0.5f
            val y = (i/2/n)+0.5f
            if (i%2==0) 6*x else 6*y + 14*sin(PI*x/n).toFloat()
        }
        val map = SymbolSurface.from(n, centers,0,null,0.0,0.0,0,corners)!!
        assertEquals(0f,map.at(0f,0f).x,0.001f)
        assertEquals(198f,map.at(1f,1f).x,0.001f)
        assertEquals(14f,map.at(.5f,0f).y,0.001f)
        assertTrue(hudBrackets(map.boundary(48),1f)[0].last().y > -4f)
    }

    @Test fun controlGridTrimsQuietZoneAndInvalidDataFallsBack() {
        val grid = FloatArray(18) { i -> (if (i%2==0) i/2%3 else i/6) * 125f }
        val g = SymbolSurface.from(21,null,3,grid,20.0,10.0,251,corners)!!
        assertEquals(20f,g.at(0f,0f).x,0.001f)
        assertEquals(230f,g.at(1f,1f).y,0.001f)
        grid[4] = Float.NaN
        assertFalse(SymbolSurface.from(21,null,3,grid,20.0,10.0,251,corners)!!.hasField)
        assertNull(SymbolSurface.from(0,null,0,null,0.0,0.0,0,floatArrayOf()))
        assertTrue(hudBrackets(List(48){ Offset.Zero },1f).isEmpty())
    }

    @Test fun noisyBoundaryCannotMakeTheBracketArmsRipple() {
        val edge = SymbolSurface.from(0,null,0,null,0.0,0.0,0,corners)!!.boundary(48)
        val noisy = edge.mapIndexed { i, p ->
            val shift = when (i % 4) { 0 -> 0f; 1 -> 7f; 2 -> -5f; else -> 3f }
            p + if (i / 48 % 2 == 0) Offset(0f, shift) else Offset(shift, 0f)
        }
        val paths = hudBrackets(noisy, 1f)
        assertEquals(4, paths.size)
        for (path in paths) {
            for (arm in listOf(path.take(11), path.takeLast(11))) {
                val turns = arm.windowed(3).map { (a, b, c) ->
                    val u = b - a
                    val v = c - b
                    assertTrue(u.x*v.x + u.y*v.y > 0f)
                    u.x*v.y - u.y*v.x
                }
                assertFalse(turns.any { it > 0.001f } && turns.any { it < -0.001f })
            }
        }
    }
}
