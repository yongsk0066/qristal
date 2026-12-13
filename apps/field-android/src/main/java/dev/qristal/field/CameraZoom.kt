package dev.qristal.field

import androidx.activity.ComponentActivity
import androidx.camera.core.Camera
import androidx.camera.core.ZoomState
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.Observer
import java.util.Locale
import kotlin.math.abs

internal fun zoomSteps(minimum: Float, maximum: Float): List<Float> {
    if (!minimum.isFinite() || !maximum.isFinite() || minimum<=0 || minimum>maximum) return emptyList()
    val values = listOf(minimum,1f,2f,3f,5f,10f,minOf(maximum,10f))
    return values.filter { it in minimum..maximum }.distinct().sorted().fold(mutableListOf()) { out, v ->
        if (out.isEmpty() || v - out.last() > .04f) out.add(v)
        out
    }
}

private fun zoomName(v: Float) = when {
    v < .95f -> "초광각"
    v < 1.05f -> "광각"
    v < 2.8f -> "확대"
    else -> "망원"
}

private fun zoomText(v: Float) = if (v == v.toInt().toFloat()) "${v.toInt()}×" else "%.1f×".format(Locale.US,v)

/** CameraX operates the same logical camera for preview and analysis. Lens choice
 * is made by the camera HAL. Save the actual physical ID from the capture result. */
@Composable internal fun ZoomStrip(camera: Camera, activity: ComponentActivity, vm: FieldModel, modifier: Modifier) {
    val data = camera.cameraInfo.zoomState
    var state by remember(camera) { mutableStateOf(data.value) }
    var desired by remember(camera) { mutableFloatStateOf(vm.requestedZoom) }
    val executor = remember(activity) { ContextCompat.getMainExecutor(activity) }
    fun change(ratio: Float) {
        val current = data.value ?: return
        val ratioClamped = ratio.coerceIn(current.minZoomRatio,current.maxZoomRatio)
        desired = ratioClamped
        val ticket = vm.beginZoom(ratioClamped)
        val applied = camera.cameraControl.setZoomRatio(ratioClamped)
        applied.addListener({
            val ok = runCatching { applied.get() }.isSuccess
            val restored = if (ok) ratioClamped else data.value?.zoomRatio ?: 1f
            if (vm.endZoom(ticket,restored,ok)) desired = restored
        },executor)
    }
    DisposableEffect(camera,activity) {
        val observer = Observer<ZoomState> { state = it }
        data.observe(activity,observer)
        val lifecycle = LifecycleEventObserver { _,event ->
            if (event == Lifecycle.Event.ON_RESUME && abs((data.value?.zoomRatio ?: 1f)-vm.requestedZoom) > .005f)
                change(vm.requestedZoom)
        }
        activity.lifecycle.addObserver(lifecycle)
        onDispose {
            activity.lifecycle.removeObserver(lifecycle)
            data.removeObserver(observer)
        }
    }
    val info = state ?: return
    val choices = remember(info.minZoomRatio,info.maxZoomRatio) { zoomSteps(info.minZoomRatio,info.maxZoomRatio) }
    if (choices.size < 2) return
    Row(modifier.clip(RoundedCornerShape(16.dp)).background(Color(0xc5161717))
        .horizontalScroll(rememberScrollState()).selectableGroup(),verticalAlignment=Alignment.CenterVertically) {
        for (value in choices) {
            val chosen = abs(desired-value)<.01f
            val label = zoomText(value)
            val name = zoomName(value)
            val color = if (chosen) Color(0xffffda40) else Color.White
            Column(Modifier.width(48.dp).height(48.dp)
                .selectable(selected=chosen,role=Role.RadioButton) { if (!chosen) change(value) }
                .semantics { contentDescription="$name $label" },
                horizontalAlignment=Alignment.CenterHorizontally,verticalArrangement=Arrangement.Center) {
                Text(label,fontSize=13.sp,lineHeight=16.sp,fontWeight=if (chosen) FontWeight.Bold else FontWeight.Medium,
                    color=color,maxLines=1)
                Text(name,fontSize=10.sp,lineHeight=12.sp,color=color.copy(alpha=if (chosen) 1f else .74f),maxLines=1)
            }
        }
    }
}
