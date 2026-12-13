package dev.qristal.field

import androidx.compose.ui.geometry.Offset
import org.junit.Assert.*
import org.junit.Test

class GridQualityTest {
    private val n = 33
    private val grid = FloatArray(n*n*2) { i ->
        if (i%2 == 0) (i/2%n+.5f)*12f else (i/2/n+.5f)*2f
    }

    @Test fun narrowAxesAreMeasuredSeparately() {
        val spacing = centerSpacing(grid,n,400,100)
        assertEquals(12f,spacing.across,0f)
        assertEquals(2f,spacing.down,0f)
        assertEquals(0,spacing.largeSteps)
        assertEquals(-1,spacing.reviewCell)
    }

    @Test fun selectsTheActualIsolatedPointWithoutMovingIt() {
        val i = 22*n+16
        grid[2*i] = 350f
        grid[2*i+1] = 81f
        val original = grid.clone()
        val spacing = centerSpacing(grid,n,400,100)
        assertEquals(i,spacing.reviewCell)
        assertEquals(4,spacing.largeSteps)
        assertEquals(5,spacing.flagged.count { it })
        assertEquals(0,spacing.outside)
        assertArrayEquals(original,grid,0f)
        grid[2*i] = 400f
        assertEquals(1,centerSpacing(grid,n,400,100).outside)
    }

    @Test fun implausibleExtrapolationDoesNotFlipTheOtherThreeBrackets() {
        val corners = floatArrayOf(0f,0f,200f,0f,200f,200f,0f,200f)
        val edge = SymbolSurface.from(0,null,0,null,0.0,0.0,0,corners)!!.boundary(48)
        val all = hudBrackets(edge,1f)
        for (k in 0..3) {
            val broken = edge.toMutableList()
            broken[k*48] = Offset(1800f,-2200f)
            val lines = hudBrackets(broken,1f)
            assertEquals(3,lines.size)
            assertEquals(all.filterIndexed { i,_ -> i!=k },lines)
        }
    }

    @Test fun noHudAcrossLargeJumpOnAnArm() {
        val normal = SymbolSurface.from(0,null,0,null,0.0,0.0,0,
            floatArrayOf(0f,0f,200f,0f,200f,200f,0f,200f))!!.boundary(48)
        val bent = normal.toMutableList()
        bent[4] = Offset(240f,170f)
        assertEquals(3,hudBrackets(bent,1f).size)
    }
}
