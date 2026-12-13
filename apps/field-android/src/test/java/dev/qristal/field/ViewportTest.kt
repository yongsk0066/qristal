package dev.qristal.field

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import org.junit.Assert.*
import org.junit.Test

class ViewportTest {
    @Test fun zoomStepsRespectTheBoundCamera() {
        assertEquals(listOf(.6f,1f,2f,3f,5f,10f),zoomSteps(.6f,10f))
        assertEquals(listOf(1f,2f,2.5f),zoomSteps(1f,2.5f))
        assertEquals(listOf(1f),zoomSteps(1f,1f))
        assertTrue(zoomSteps(Float.NaN,5f).isEmpty())
        assertTrue(zoomSteps(2f,1f).isEmpty())
    }

    @Test fun cellIdentitySurvivesMagnificationAndPan() {
        val size=Size(570f,570f)
        val start=StageViewport()
        val p=Offset(80f,-60f)
        val i=start.index(p,size,57)
        assertEquals(22*57+36,i)
        val change=start.move(p,Offset.Zero,3f,size,size)
        assertEquals(i,change.index(p,size,57))
        val drag=Offset(22f,-15f)
        assertEquals(i,change.move(p,drag,1f,size,size).index(p+drag,size,57))
        assertEquals(-1,start.index(Offset(285f,12f),size,57))
        assertEquals(-1,start.index(Offset.Zero,size,0))
    }

    @Test fun clampPreventsLosingImageOnDoubleTapAndDrag() {
        val size=Size(600f,400f)
        val view=StageViewport().move(Offset.Zero,Offset(2000f,2000f),2f,size,Size(600f,800f))
        assertEquals(Offset(300f,0f),view.pan)
        assertEquals(StageViewport(),view.move(Offset.Zero,Offset.Zero,.2f,size,Size(600f,800f)))
    }
}
