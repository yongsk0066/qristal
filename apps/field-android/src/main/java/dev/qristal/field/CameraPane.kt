package dev.qristal.field

import android.annotation.SuppressLint
import android.hardware.camera2.CameraCharacteristics
import androidx.camera.camera2.interop.Camera2Interop
import android.util.Size as AndroidSize
import android.view.MotionEvent
import androidx.activity.ComponentActivity
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Outline
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.*
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.view.doOnLayout
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import dev.qristal.android.Point2D
import dev.qristal.android.QristalCoordinateTransform
import kotlin.math.*

private object CameraShape : Shape {
    override fun createOutline(size: Size, layoutDirection: LayoutDirection, density: Density): Outline {
        val radius = minOf(with(density) { 32.dp.toPx() }, size.minDimension / 2)
        val path = Path()
        fun corner(cx: Float, cy: Float, start: Int) {
            for ((x,y) in cameraQuarter) {
                val p = when (start) {
                    0 -> Offset(x, y)
                    90 -> Offset(-y, x)
                    180 -> Offset(-x, -y)
                    else -> Offset(y, -x)
                }
                path.lineTo(cx + radius*p.x, cy + radius*p.y)
            }
        }
        path.moveTo(radius, 0f)
        corner(size.width - radius, radius, 270)
        corner(size.width - radius, size.height - radius, 0)
        corner(radius, size.height - radius, 90)
        corner(radius, radius, 180)
        path.close()
        return Outline.Generic(path)
    }
}

@Composable
internal fun CameraPane(vm: FieldModel, activity: ComponentActivity, permitted: Boolean, modifier: Modifier, request: () -> Unit) {
    val glass = Color(0xdc171817)
    Box(modifier.clip(CameraShape).background(Color(0xff272826))) {
        if (!permitted) {
            CameraAction("카메라 사용", true, Modifier.align(Alignment.Center), request)
            return@Box
        }
        val view = remember(activity) { PreviewView(activity).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        } }
        AndroidView({ view }, Modifier.fillMaxSize())
        var retry by remember { mutableIntStateOf(0) }
        var boundCamera by remember(view,retry) { mutableStateOf<Camera?>(null) }
        BindCamera(activity, view, vm, retry) { boundCamera=it }
        val observation = vm.live
        if (observation != null) CornerOverlay(observation.frame, Modifier.fillMaxSize())
        Box(Modifier.align(Alignment.TopEnd).padding(end = 10.dp, top = 3.dp)
            .heightIn(min = 48.dp).toggleable(vm.automatic && !vm.addingAngle, enabled = !vm.addingAngle, role = Role.Switch, onValueChange = { vm.switchAutomatic() }),
            contentAlignment = Alignment.Center) {
            Row(Modifier.clip(RoundedCornerShape(8.dp)).background(glass).padding(horizontal = 8.dp, vertical = 5.dp),
                horizontalArrangement = Arrangement.spacedBy(7.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("자동 저장", fontSize = 12.sp, color = Color.White)
                val on = vm.automatic && !vm.addingAngle
                Canvas(Modifier.size(25.dp, 14.dp)) {
                    val round = androidx.compose.ui.geometry.CornerRadius(size.height / 2)
                    if (on) drawRoundRect(Accent, cornerRadius = round)
                    else drawRoundRect(Color.LightGray, topLeft = Offset(0.5.dp.toPx(), 0.5.dp.toPx()),
                        size = Size(size.width - 1.dp.toPx(), size.height - 1.dp.toPx()), cornerRadius = round, style = Stroke(1.dp.toPx()))
                    drawCircle(if (on) Color.Black else Color.LightGray, radius = 4.dp.toPx(),
                        center = Offset(if (on) size.width - 7.dp.toPx() else 7.dp.toPx(), size.height / 2))
                }
            }
        }
        Box(Modifier.align(Alignment.TopStart).padding(start = 10.dp, top = 3.dp).heightIn(min = 48.dp)
            .clickable(role = Role.Button, onClick = vm::toggleMeasurement), contentAlignment = Alignment.Center) {
            Text(if (vm.measuring) "측정 종료" else "성능 측정", Modifier.clip(RoundedCornerShape(8.dp))
                .background(glass).padding(horizontal = 8.dp, vertical = 5.dp), color = Color.White, fontSize = 12.sp)
        }
        FixStatus(vm, Modifier.align(Alignment.TopCenter).padding(top = 3.dp))
        if (vm.addingAngle) {
            androidx.activity.compose.BackHandler { vm.cancelAngle() }
            Text("다른 각도 · 수동 저장     × 취소", Modifier.align(Alignment.TopCenter)
                .padding(top=50.dp).background(glass,RoundedCornerShape(8.dp))
                .clickable(role=Role.Button) { vm.cancelAngle() }.padding(horizontal=12.dp,vertical=9.dp),
                fontSize=12.sp,color=Color.White)
        }
        boundCamera?.let { camera ->
            ZoomStrip(camera,activity,vm,Modifier.align(Alignment.BottomCenter).padding(bottom=58.dp))
        }
        val error = vm.cameraError
        if (error != null) {
            Column(Modifier.align(Alignment.Center).background(glass).padding(10.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Text(error, color = Color.White, fontSize = 12.sp, maxLines = 3)
                CameraAction("다시 열기", true, Modifier) { retry++ }
            }
        }
        if (observation != null) {
            val id = observation.encounter.id
            val done = vm.saved(id)
            Row(Modifier.align(Alignment.BottomCenter).fillMaxWidth().padding(horizontal = 12.dp, vertical = 7.dp),
                verticalAlignment = Alignment.CenterVertically) {
                val symbol = observation.frame.symbol
                val capture=observation.frame.perf.optJSONObject("capture")
                val focal=capture?.optDouble("focalLengthMm")?.takeIf { it.isFinite() && it>0 }
                if (focal!=null) {
                    val lens = capture.optJSONObject("lens")?.optString("id")?.takeIf { it.isNotBlank() }
                    val optics = "%.1f mm".format(java.util.Locale.US,focal) + (lens?.let { " · ID $it" } ?: "")
                    Text(optics, Modifier.clip(RoundedCornerShape(7.dp)).background(glass)
                        .padding(horizontal=7.dp,vertical=4.dp),color=Color.White,fontSize=11.sp,maxLines=1)
                    Spacer(Modifier.width(6.dp))
                }
                Box(Modifier.weight(1f)) {
                    if (symbol != null) Text(symbol.text.ifBlank { "바이너리 QR" },
                        Modifier.clip(RoundedCornerShape(5.dp)).background(glass).padding(horizontal = 7.dp, vertical = 3.dp),
                        fontSize = 12.sp, color = Color.White, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
                Spacer(Modifier.width(7.dp))
                val label = when { done -> "저장됨"; vm.writing[id] == true -> "저장 중"; symbol == null -> "미판독 저장"; else -> "저장" }
                CameraAction(label, !done && vm.writing[id] != true, Modifier) { vm.save(observation) }
            }
        }
    }
}

@Composable private fun CameraAction(label: String, enabled: Boolean, modifier: Modifier, select: () -> Unit) {
    Box(modifier.sizeIn(minWidth = 48.dp, minHeight = 48.dp).clickable(enabled = enabled, role = Role.Button, onClick = select),
        contentAlignment = Alignment.Center) {
        Text(label, Modifier.clip(RoundedCornerShape(8.dp)).background(if (enabled) Color(0xffefefeb) else Color(0xdc171817))
            .padding(horizontal = 15.dp, vertical = 7.dp), fontSize = 13.sp, fontWeight = FontWeight.Medium,
            color = if (enabled) Color(0xff171817) else Color.White)
    }
}

@Composable private fun CornerOverlay(frame: Frame, modifier: Modifier) {
    val symbol = frame.symbol ?: return
    val surface = remember(frame) { SymbolSurface.live(frame.result.trace, symbol.corners) } ?: return
    val edge = remember(surface) {
        val steps = (frame.result.trace?.qrSize ?: 0).coerceIn(48,177)
        surface.boundary(steps).map { p ->
            QristalCoordinateTransform.rotatePoint(Point2D(p.x.toDouble(), p.y.toDouble()),
                frame.width, frame.height, frame.rotation)
        }
    }
    Canvas(modifier) {
        val swap = frame.rotation == 90 || frame.rotation == 270
        val w = if (swap) frame.height else frame.width
        val h = if (swap) frame.width else frame.height
        val scale = max(size.width / w, size.height / h)
        val screen = edge.map { p -> Offset((p.x.toFloat()-w/2f)*scale + size.width/2,
            (p.y.toFloat()-h/2f)*scale + size.height/2) }
        val path = Path()
        for (line in hudBrackets(screen, density)) {
            line.forEachIndexed { i, p -> if (i == 0) path.moveTo(p.x,p.y) else path.lineTo(p.x,p.y) }
        }
        // A dashed outline means only the four detector corners were recorded.
        val dash = if (surface.hasField) null else androidx.compose.ui.graphics.PathEffect.dashPathEffect(
            floatArrayOf(6.dp.toPx(), 3.5.dp.toPx()))
        fun stroke(width: Float) = Stroke(width, cap = StrokeCap.Round, join = StrokeJoin.Round, pathEffect = dash)
        drawPath(path, Color(0x72000000), style = stroke(3.25.dp.toPx()))
        drawPath(path, Color(0xffffd62b), style = stroke(2.15.dp.toPx()))
    }
}

@androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
@SuppressLint("ClickableViewAccessibility")
@Composable private fun BindCamera(activity: ComponentActivity, view: PreviewView, vm: FieldModel, retry: Int, onCamera: (Camera) -> Unit) {
    DisposableEffect(view, retry) {
        val main = ContextCompat.getMainExecutor(activity)
        val providerFuture = ProcessCameraProvider.getInstance(activity)
        var disposed = false
        val generation = java.util.concurrent.atomic.AtomicInteger(vm.startCamera())
        val preview = Preview.Builder().build()
        val strategy = ResolutionStrategy(AndroidSize(960, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)
        val captured = CaptureMetadata(activity.applicationContext)
        val builder = ImageAnalysis.Builder().setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(strategy).build())
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        Camera2Interop.Extender(builder).setSessionCaptureCallback(captured)
        val analysis = builder.build()
        var provider: ProcessCameraProvider? = null
        view.keepScreenOn = true
        val observer = LifecycleEventObserver { _, event -> when (event) {
            Lifecycle.Event.ON_STOP -> vm.stopCamera(generation.get())
            Lifecycle.Event.ON_START -> generation.set(vm.startCamera())
            else -> Unit
        } }
        activity.lifecycle.addObserver(observer)
        view.doOnLayout {
            providerFuture.addListener({
                if (!disposed) try {
                    val p = providerFuture.get()
                    provider = p
                    preview.setSurfaceProvider(view.surfaceProvider)
                    val group = UseCaseGroup.Builder().addUseCase(preview).addUseCase(analysis)
                        .setViewPort(requireNotNull(view.viewPort)).build()
                    val camera = p.bindToLifecycle(activity, CameraSelector.DEFAULT_BACK_CAMERA, group)
                    onCamera(camera)
                    val info = Camera2CameraInfo.from(camera.cameraInfo)
                    val realtime = info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
                        CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
                    analysis.setAnalyzer(vm.analyzer) { frame -> vm.analyze(frame, info.cameraId, generation.get(), realtime, captured) }
                    view.setOnTouchListener { _, event ->
                        if (event.action == MotionEvent.ACTION_UP) {
                            val spot = view.meteringPointFactory.createPoint(event.x, event.y)
                            camera.cameraControl.startFocusAndMetering(FocusMeteringAction.Builder(spot).build())
                        }
                        true
                    }
                } catch (e: Exception) { vm.cameraFailed(generation.get(), e) }
            }, main)
        }
        onDispose {
            disposed = true
            activity.lifecycle.removeObserver(observer)
            vm.stopCamera(generation.get())
            analysis.clearAnalyzer()
            provider?.unbind(preview, analysis)
            view.keepScreenOn = false
            view.setOnTouchListener(null)
        }
    }
}
