package dev.qristal.field

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.*
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import java.util.Locale
import kotlin.math.*

/** Image pixels and LLR hit tests share this transform. The saved bitmap never changes. */
internal data class StageViewport(val zoom: Float=1f, val pan: Offset=Offset.Zero) {
    fun move(at: Offset, delta: Offset, factor: Float, fitted: Size, screen: Size): StageViewport {
        if (!factor.isFinite() || factor<=0f) return this
        val z=(zoom*factor).coerceIn(1f,12f)
        val p=at+delta-(at-pan)*(z/zoom)
        val x=max(0f,(fitted.width*z-screen.width)/2)
        val y=max(0f,(fitted.height*z-screen.height)/2)
        return StageViewport(z,Offset(p.x.coerceIn(-x,x),p.y.coerceIn(-y,y)))
    }

    fun index(at: Offset, fitted: Size, n: Int): Int {
        if(n<=0) return -1
        val u=(at.x-pan.x)/(zoom*fitted.width)+.5f
        val v=(at.y-pan.y)/(zoom*fitted.height)+.5f
        if(u !in 0f..<1f || v !in 0f..<1f) return -1
        return (v*n).toInt()*n+(u*n).toInt()
    }
}

@Composable internal fun StageZoom(bitmap: Bitmap, title: String, n: Int = 0,
    llr: FloatArray? = null, centers: FloatArray? = null, initialCell: Int = -1, close: (Int)->Unit) {
    val raster = remember(bitmap) { bitmap.asImageBitmap() }
    var cell by remember(bitmap) { mutableIntStateOf(initialCell) }
    Dialog(onDismissRequest={close(cell)},properties=DialogProperties(usePlatformDefaultWidth=false,decorFitsSystemWindows=false)) {
        Column(Modifier.fillMaxSize().background(Color(0xff181919)).safeDrawingPadding()) {
            var view by remember(bitmap) { mutableStateOf(StageViewport()) }
            Row(Modifier.fillMaxWidth().padding(horizontal=10.dp),verticalAlignment=Alignment.CenterVertically) {
                TextButton(onClick={close(cell)}) { Text("닫기",color=Color.White) }
                Text(title,Modifier.weight(1f),fontSize=13.sp,color=Color.White)
                Text("%.1f×".format(Locale.US,view.zoom),color=Color.White,fontSize=12.sp)
                TextButton(onClick={view=StageViewport()}) { Text("맞춤",color=Color.White) }
            }
            val caption=if(n>0 && cell in 0 until n*n) {
                "${cell/n+1}행 ${cell%n+1}열" +
                    (llr?.getOrNull(cell)?.let { " · LLR %+.4f".format(Locale.US,it) } ?: "") +
                    (centers?.let { " · (%.2f, %.2f) px".format(Locale.US,it[2*cell],it[2*cell+1]) } ?: "")
            } else "두 번 탭 또는 두 손가락으로 확대" + if(n>0) " · 셀 선택" else ""
            Text(caption,Modifier.padding(horizontal=16.dp,vertical=8.dp).heightIn(min=24.dp),color=Color.White,fontSize=12.sp)
            BoxWithConstraints(Modifier.fillMaxWidth().weight(1f).padding(bottom=38.dp).clipToBounds()) {
                val screen=Size(constraints.maxWidth.toFloat(),constraints.maxHeight.toFloat())
                val ratio=min(screen.width/bitmap.width,screen.height/bitmap.height)
                val fit=Size(bitmap.width*ratio,bitmap.height*ratio)
                val center=Offset(screen.width/2,screen.height/2)
                Canvas(Modifier.fillMaxSize().pointerInput(bitmap,screen) {
                    detectTransformGestures { at,pan,z,_ -> view=view.move(at-center,pan,z,fit,screen) }
                }.pointerInput(bitmap,screen) {
                    detectTapGestures(onDoubleTap={ at ->
                        view=if(view.zoom>=2.9f) StageViewport() else view.move(at-center,Offset.Zero,3f/view.zoom,fit,screen)
                    }) { at ->
                        val index=view.index(at-center,fit,n)
                        if(index>=0) cell=if(index==cell)-1 else index
                    }
                }) {
                    val span=Size(fit.width*view.zoom,fit.height*view.zoom)
                    val p=center+view.pan-Offset(span.width/2,span.height/2)
                    drawImage(raster,dstOffset=IntOffset(p.x.roundToInt(),p.y.roundToInt()),
                        dstSize=IntSize(span.width.roundToInt().coerceAtLeast(1),span.height.roundToInt().coerceAtLeast(1)),
                        filterQuality=FilterQuality.None)
                    if(n>0 && cell in 0 until n*n) {
                        val pitch=span.width/n
                        drawRect(Accent,p+Offset((cell%n)*pitch,(cell/n)*pitch),Size(pitch,pitch),style=Stroke(2.dp.toPx()))
                    }
                }
            }

        }
    }
}
