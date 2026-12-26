package dev.qristal.field

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color as Pixel
import android.graphics.Matrix
import android.graphics.Paint
import androidx.compose.foundation.Canvas as Overlay
import androidx.compose.foundation.Image
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import java.io.File
import java.nio.ByteBuffer
import org.json.JSONObject
import java.nio.ByteOrder
import java.util.Locale

private enum class Stage(val label: String) { SOURCE("원본"), GEOMETRY("판독점"), WARP("정류"), CELLS("LLR"), RS("복호"), ROUTE("경로") }
private data class Plate(val bitmap: Bitmap?, val note: String, val states: ByteArray? = null,
                         val llr: FloatArray? = null, val n: Int = 0, val focus: Bitmap? = null, val centers: FloatArray? = null, val reviewCell: Int = -1)

private fun xy(array: JSONArray?): FloatArray {
    if (array == null) return floatArrayOf()
    return FloatArray(array.length() * 2) { i -> array.getJSONArray(i / 2).getDouble(i % 2).toFloat() }
}

private fun traceFolder(sample: Sample, run: JSONObject, live: Boolean): File? =
    if (live) File(sample.dir, "live")
    else run.optString("traceDirectory").takeIf { it.matches(Regex("trace[-a-zA-Z0-9]*")) }?.let { File(sample.dir, it) }

private fun traceFloats(dir: File?, name: String, count: Int): FloatArray? {
    if (count <= 0 || dir == null) return null
    val file = File(dir, name)
    if (!file.isFile || file.length() != count * 4L) return null
    val data = file.readBytes().takeIf { it.size == count * 4 } ?: return null
    val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
    return FloatArray(count) { buf.float }.takeIf { v -> v.all { it.isFinite() } }
}

internal fun storedCenters(sample: Sample, run: JSONObject, live: Boolean): FloatArray? {
    val size = run.optInt("qrSize").takeIf { it in 21..177 } ?: return null
    return traceFloats(traceFolder(sample, run, live), "module-centers.f32le", 2 * size * size)
}

internal fun storedLlr(sample: Sample, run: JSONObject, live: Boolean): FloatArray? {
    val size = run.optInt("qrSize").takeIf { it in 21..177 } ?: return null
    return traceFloats(traceFolder(sample, run, live), "module-llr.f32le", size * size)
}

private class TraceImage(private val sample: Sample, private val live: Boolean) {
    private val input = sample.meta.getJSONObject("input")
    private val w = input.getInt("width")
    private val h = input.getInt("height")
    private val rotation = input.getInt("rotationDegrees")
    private val replay = sample.meta.optJSONObject("replay")
    private val run = if (live) sample.live else requireNotNull(replay)
    private val symbol = run.optJSONArray("symbols")?.optJSONObject(0)
    private val source = if (live) "실시간" else "재분석"
    private val channel = symbol?.optString("channel").orEmpty()
    private val mode = run.optString("sampling", "UNKNOWN")
    private val n = run.optInt("qrSize").takeIf { it in 21..177 } ?: 0
    private val trace = traceFolder(sample, run, live)
    private val missing = if (symbol == null) "$source · 판독 성공 결과 없음" else "$source · 당시 미기록"
    private fun bytes(name: String) = trace?.let { File(it, name) }?.takeIf { it.isFile }?.readBytes()
    private fun original() = File(sample.dir, "input.gray8").readBytes()
    private fun floats(name: String, count: Int) = traceFloats(trace, name, count)
    private val centers by lazy { storedCenters(sample, run, live) }
    private fun rotate(b: Bitmap): Bitmap = if (rotation == 0) b else
        Bitmap.createBitmap(b, 0, 0, b.width, b.height, Matrix().apply { postRotate(rotation.toFloat()) }, false)
    private fun newLayer(): Pair<Bitmap, Canvas> {
        val bitmap = grayBitmap(original(), w, h, 0, 1200).copy(Bitmap.Config.ARGB_8888, true)
        return bitmap to Canvas(bitmap).apply { scale(bitmap.width.toFloat() / w, bitmap.height.toFloat() / h) }
    }

    fun render(stage: Stage, cell: Int): Plate = when (stage) {
        Stage.SOURCE -> Plate(grayBitmap(original(), w, h, rotation, 1200), "Gray8 · 입력 크롭 $w × $h · 표시 회전 $rotation°")
        Stage.GEOMETRY -> geometry(cell)
        Stage.WARP -> warp()
        Stage.CELLS -> cells()
        Stage.RS, Stage.ROUTE -> error("Separate inspector")
    }

    private fun geometry(cell: Int): Plate {
        if (symbol == null) return Plate(null, missing)
        val (bitmap, canvas) = newLayer()
        val unit = maxOf(w, h) / 290f
        val pen = Paint(Paint.ANTI_ALIAS_FLAG)
        val samples = centers
        val side = run.optInt("gridSize").takeIf { it in 2..177 } ?: 0
        val controls = if (mode == "RECTIFIED") floats("grid-controls.f32le", 2*side*side) else null
        val corners = xy(symbol.optJSONArray("corners"))
        val points = samples ?: controls ?: corners
        if (points.isEmpty() || points.any { !it.isFinite() }) return Plate(null, missing)
        pen.color = when {
            samples != null -> Pixel.rgb(255,155,46)
            controls != null -> Pixel.rgb(70,211,245)
            else -> Pixel.rgb(255,214,43)
        }
        val spacing = samples?.let { centerSpacing(it,n,w,h) }
        if (spacing != null && cell in 0 until n*n) {
            // These segments just connect saved points to aid navigation. Never
            // interpolate the center or bridge an anomalously long step.
            pen.strokeWidth = .45f * unit
            fun segment(a: Int, b: Int, horizontal: Boolean) {
                val x = points[a*2]
                val y = points[a*2+1]
                val u = points[b*2]
                val v = points[b*2+1]
                if (!spacing.extreme(kotlin.math.hypot(x-u,y-v),horizontal))
                    canvas.drawLine(x,y,u,v,pen)
            }
            val color = pen.color
            pen.color = Pixel.argb(220,30,186,234)
            for (j in 1 until n) {
                val i = cell/n*n+j
                segment(i-1,i,true)
                val k = j*n+cell%n
                segment(k-n,k,false)
            }
            pen.color = color
        }
        val radius = if (points.size == 8) 1.9f else 0.56f
        for (i in points.indices step 2) canvas.drawCircle(points[i],points[i+1],radius*unit,pen)
        if (spacing != null && spacing.reviewCell >= 0) {
            pen.color = Pixel.rgb(238,46,62)
            pen.style = Paint.Style.STROKE
            pen.strokeWidth = unit * .55f
            for (i in spacing.flagged.indices) if (spacing.flagged[i])
                canvas.drawCircle(points[2*i],points[2*i+1],1.25f*unit,pen)
        }
        if (samples != null && cell in 0 until n*n) {
            pen.style = Paint.Style.STROKE
            pen.strokeWidth = unit
            pen.color = Pixel.BLACK
            canvas.drawCircle(samples[2*cell],samples[2*cell+1],3.5f*unit,pen)
            pen.color = Pixel.YELLOW
            canvas.drawCircle(samples[2*cell],samples[2*cell+1],2.6f*unit,pen)
        }
        val boundary = List(points.size / 2) { Offset(points[2*it], points[2*it+1]) }
        val chart = run.optJSONObject("chart")
        val model = when {
            chart != null -> if (chart.optBoolean("coupledFit")) "접합 제약 적용" else "독립 면 사영"
            run.optDouble("cylinderKappa",0.0) != 0.0 -> "원통 보정"
            run.optDouble("radialK1",0.0) != 0.0 -> "방사 보정"
            else -> when (channel) {
                "projective-remeasured" -> "이전 사영 좌표에서 경계 재측정"
                "lattice-remeasured" -> "이전 격자 재측정"
                "lattice-motion" -> "이동 보정"
                "lattice-exposure" -> "노출 혼합 보정"
                "lattice-tree-rough", "lattice-tree" -> "트리 기반 주소"
                "lattice-native-tree" -> "원본 해상도 · 트리 주소"
                "lattice-analytic" -> "격자 주소 완화 · 기하 신뢰도"
                "lattice-learned" -> "격자 주소 완화 · 학습 신뢰도"
                "lattice-relaxed" -> "격자 주소 완화"
                "lattice-syndrome-address" -> "신드롬 기반 주소 수정"
                "lattice-rank-reobserved" -> "정렬 무늬 재관측"
                "lattice-mincut", "lattice-mincut-weighted" -> "정수 격자 최적화"
                else -> observationTitle(channel)
            }
        }
        val note = listOfNotNull(model,channel.takeIf { it.isNotBlank() }).distinct().joinToString(" · ")
        val label = when {
            samples != null && cell in 0 until n*n -> String.format(Locale.US,
                "%d행 %d열 · (%.2f, %.2f) px", cell/n+1, cell%n+1, samples[cell*2], samples[cell*2+1]) +
                (floats("module-llr.f32le",n*n)?.getOrNull(cell)?.let { String.format(Locale.US, " · LLR %+.4f", it) } ?: "") +
                if (mode=="EXPOSURE") " · 노출 혼합 기준점" else ""
            samples != null && mode == "EXPOSURE" -> "노출 혼합 모델의 기준 위치 · LLR에서 셀 선택"
            samples != null -> "주황 · 판독 중심 $n × $n · LLR에서 셀 선택"
            controls != null -> "파랑 · 정류 제어점 $side × $side · 개별 판독점 미기록"
            else -> "노랑 · 저장된 꼭짓점 4개 · 개별 판독점 미기록"
        }
        val zoom = boundary.let { pts ->
            val sx = bitmap.width.toFloat()/w
            val sy = bitmap.height.toFloat()/h
            val x0 = pts.minOf { it.x } * sx
            val x1 = pts.maxOf { it.x } * sx
            val y0 = pts.minOf { it.y } * sy
            val y1 = pts.maxOf { it.y } * sy
            val side = (maxOf(x1-x0,y1-y0)*1.34f).toInt().coerceAtMost(minOf(bitmap.width, bitmap.height))
            if (side < 12 || side >= minOf(bitmap.width,bitmap.height)) null else {
                val x = ((x0+x1-side)/2).toInt().coerceIn(0,bitmap.width-side)
                val y = ((y0+y1-side)/2).toInt().coerceIn(0,bitmap.height-side)
                rotate(Bitmap.createBitmap(bitmap,x,y,side,side))
            }
        }
        val gap = spacing?.let {
            val pitch = String.format(Locale.US,"중앙 간격 %.1f × %.1f px · 최대 %.1f px",it.across,it.down,it.peak)
            val issue = if (it.reviewCell < 0) "" else
                "\n빨강 · 축별 중앙값의 ${GAP_MULTIPLIER.toInt()}배 초과 ${it.largeSteps}곳 · 화면 밖 ${it.outside}점"
            pitch + issue
        }
        return Plate(rotate(bitmap), listOfNotNull(note.takeIf { it.isNotEmpty() },label,gap).joinToString("\n"),
            focus = zoom, reviewCell = spacing?.reviewCell ?: -1)
    }

    private fun warp(): Plate {
        if (symbol == null) return Plate(null, missing)
        if (channel.startsWith("motion-")) {
            return Plate(null, "정류 사용 안 함 · 노출 이동을 보정한 영상에서 직접 측정 · 경로의 노출 탭 확인")
        }
        return when (rasterUse(mode, channel, centers != null)) {
            RasterUse.DIRECT -> Plate(null, "정류 사용 안 함 · 입력에서 모듈을 직접 측정")
            RasterUse.UNKNOWN -> Plate(null, "판독에 쓴 정류 영상인지 확인할 수 없는 이전 기록")
            RasterUse.INPUT -> {
                val size = run.optInt("rectifiedSize")
                val data = bytes("rectified.gray8")
                when {
                    size == 0 && mode == "RECTIFIED" -> Plate(null, "정류 좌표에서 판독 · 전체 영상 미기록")
                    size !in 1..8192 || data?.size != size*size -> Plate(null, missing)
                    else -> Plate(grayBitmap(data, size, size, 0, size), "판독과 같은 좌표·보간으로 얻은 정류 영상 ${rectifiedTitle(size)}")
                }
            }
        }
    }

    private fun cells(): Plate {
        if (symbol == null || n == 0) return Plate(null, missing)
        val llr = floats("module-llr.f32le", n*n) ?: return Plate(null, missing)
        val states = ByteArray(n*n) { i -> if (llr[i] < 0f) 1 else if (llr[i] > 0f) 0 else -1 }
        val colors = IntArray(n*n) { i ->
            val ink = when (states[i].toInt()) {
                1 -> 26
                0 -> 240
                else -> -1
            }
            if (ink < 0) Pixel.rgb(255,110,62) else {
                val strength = kotlin.math.abs(llr[i]).coerceAtMost(1f)
                val l = (128 + (ink - 128)*strength).toInt()
                Pixel.rgb(l,l,l)
            }
        }
        val note = "복호기 입력 $n × $n · 명암은 |LLR| 1에서 포화 · 주황은 0"
        return Plate(Bitmap.createBitmap(colors, n, n, Bitmap.Config.ARGB_8888),
            note, states, llr, n, centers = centers)
    }
}

@Composable internal fun StageInspector(vm: FieldModel, sample: Sample) {
    var stage by androidx.compose.runtime.saveable.rememberSaveable(sample.id) { mutableStateOf(Stage.SOURCE) }
    val replay = sample.meta.optJSONObject("replay")
    var live by androidx.compose.runtime.saveable.rememberSaveable(sample.id) { mutableStateOf(true) }
    val run = if (live) sample.live else replay ?: sample.live
    val channel = run.optJSONArray("symbols")?.optJSONObject(0)?.optString("channel") ?: "미판독"
    val sampler = samplerTitle(run.optString("sampling"), channel)
    val revision = run.optString("traceDirectory")
    var focused by androidx.compose.runtime.saveable.rememberSaveable(sample.id) { mutableStateOf(true) }
    var cell by androidx.compose.runtime.saveable.rememberSaveable(sample.id, live, revision) { mutableIntStateOf(-1) }
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        for ((isLive, name) in listOf(true to "실시간", false to "재분석")) {
            if (isLive || replay != null) TextButton(onClick = { live = isLive }) {
                Text(name, fontSize = 12.sp, fontWeight = if (live == isLive) FontWeight.Bold else FontWeight.Normal)
            }
        }
        if (replay == null) TextButton(onClick = { vm.replay(sample) }, enabled = !vm.busy) {
            Text(if (vm.busy) "재분석 중" else "원본 재분석", fontSize = 12.sp)
        }
        Spacer(Modifier.weight(1f))
        Text(if (channel == "미판독") "판독 결과 없음" else sampler, fontSize = 11.sp,
            color=MaterialTheme.colorScheme.onSurfaceVariant)
    }
    val order = if (run.optBoolean("transposed")) " · 전치" else ""
    if (channel != "미판독") Text(channel + order, fontSize=11.sp,
        fontFamily=androidx.compose.ui.text.font.FontFamily.Monospace,color=MaterialTheme.colorScheme.onSurfaceVariant)
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Stage.entries.forEach { item ->
            Box(Modifier.weight(1f).heightIn(min = 48.dp).clickable(role = Role.Tab) { stage = item },
                contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(item.label, fontSize = 13.sp, fontWeight = if (stage == item) FontWeight.Bold else FontWeight.Normal)
                    Spacer(Modifier.height(3.dp))
                    Spacer(Modifier.size(16.dp, 2.dp).background(if (stage == item) MaterialTheme.colorScheme.onSurface else Color.Transparent))
                }
            }
        }
    }
    // The document and map keep the same position across loading, failure,
    // every raster aspect ratio, and long per-attempt text.
    Column(Modifier.fillMaxWidth().height(336.dp).clip(androidx.compose.ui.graphics.RectangleShape)) {
        if (stage == Stage.ROUTE) {
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
                RecoveryInspector(sample, live, run, cell)
            }
        }
        else if (stage == Stage.RS) DecodedBytes(run) else key(sample.id, live, revision, stage, if (stage == Stage.GEOMETRY) cell else -1) {
            val image by produceState<Plate?>(null) {
                value = withContext(Dispatchers.IO) { runCatching { TraceImage(sample, live).render(stage, cell) }
                    .getOrElse { Plate(null, "저장된 단계 파일을 열 수 없습니다.") } }
            }
            val plate = image
            val bitmap = (if (focused) plate?.focus else null) ?: plate?.bitmap
            BoxWithConstraints(Modifier.fillMaxWidth().height(250.dp)
                .background(MaterialTheme.colorScheme.onSurface.copy(alpha=.055f),RoundedCornerShape(12.dp)),
                contentAlignment = Alignment.Center) {
                val ratio = bitmap?.let { it.width.toFloat() / it.height } ?: 1f
                val width = if (bitmap==null) maxWidth else minOf(maxWidth, 250.dp*ratio)
                val height = if (bitmap==null) 250.dp else width / ratio
                // Every pixel of a diagnostic input must remain visible, including corner modules.
                Box(Modifier.size(width,height), contentAlignment = Alignment.Center) {
                    if (bitmap != null && plate != null) {
                        val interactive = if (plate.n > 0) Modifier.pointerInput(plate) {
                            detectTapGestures { at ->
                                val col = (at.x * plate.n / size.width).toInt().coerceIn(0, plate.n-1)
                                val row = (at.y * plate.n / size.height).toInt().coerceIn(0, plate.n-1)
                                val selected = row * plate.n + col
                                cell = if (cell == selected) -1 else selected
                            }
                        } else if (plate.focus != null) Modifier.clickable(
                            onClickLabel = if (focused) "전체 사진 보기" else "QR 확대") { focused = !focused }
                        else Modifier
                        Image(bitmap.asImageBitmap(), stage.label + " 단계 사진", Modifier.fillMaxSize().then(interactive),
                            contentScale = ContentScale.FillBounds, filterQuality = if (plate.n > 0) FilterQuality.None else FilterQuality.Low)
                        if (cell >= 0 && plate.n > 0) Overlay(Modifier.fillMaxSize()) {
                            val pitch = size.width / plate.n
                            drawRect(Color(0xffff693d), Offset((cell % plate.n)*pitch, (cell / plate.n)*pitch),
                                Size(pitch, pitch), style = Stroke(2.dp.toPx()))
                        }
                    } else Text(plate?.note ?: "불러오는 중", Modifier.padding(20.dp), fontSize = 13.sp,
                        textAlign = androidx.compose.ui.text.style.TextAlign.Center)
                }
            }
            var enlarged by remember { mutableStateOf(false) }
            if (enlarged && bitmap!=null && plate!=null) {
                StageZoom(bitmap,stage.label,plate.n,plate.llr,plate.centers,cell) { selected ->
                    enlarged = false
                    if (plate.n>0) cell = selected
                }
            }
            val i = cell
            val caption = if (plate?.states != null && i in plate.states.indices) {
                val label = plate.llr?.getOrNull(i)?.let { String.format(Locale.US, "LLR %+.4f", it) }.orEmpty()
                val point = plate.centers?.let { String.format(Locale.US, " · (%.2f, %.2f) px", it[2*i], it[2*i+1]) }.orEmpty()
                "${i / plate.n + 1}행 ${i % plate.n + 1}열 · $label$point"
            } else if (bitmap != null) plate?.note.orEmpty() else ""
            if (caption.isNotEmpty()) Row(Modifier.fillMaxWidth().heightIn(max=if (stage==Stage.CELLS) 58.dp else 84.dp).verticalScroll(rememberScrollState()), verticalAlignment = Alignment.CenterVertically) {
                Text(caption, Modifier.weight(1f).padding(top = 5.dp), fontSize = 11.sp,lineHeight=15.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
                if (stage == Stage.GEOMETRY && (cell >= 0 || (plate?.reviewCell ?: -1) >= 0)) {
                    TextButton(onClick = { cell = if (cell >= 0) -1 else plate?.reviewCell ?: -1 },
                        modifier=Modifier.width(58.dp),contentPadding=PaddingValues(0.dp)) {
                        Text(if (cell >= 0) "해제" else "위치 확인", fontSize = 11.sp)
                    }
                }
                if (plate?.focus != null) TextButton(onClick = { focused = !focused },
                    modifier=Modifier.width(46.dp),contentPadding=PaddingValues(0.dp)) {
                    Text(if (focused) "전체" else "QR만", fontSize = 11.sp)
                }
                if (bitmap!=null) TextButton(onClick={enlarged=true},modifier=Modifier.width(51.dp),
                    contentPadding=PaddingValues(0.dp)) { Text("확대 ↗",fontSize=11.sp) }
            }
        }
        if (stage == Stage.CELLS || stage == Stage.RS) run.optJSONArray("symbols")?.optJSONObject(0)?.let { symbol ->
            Text("마스크 " + symbol.optInt("mask") + " · " + symbol.optString("ec") + " · RS 보정 " +
                symbol.optInt("rsCorrected") + "개", fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable private fun DecodedBytes(run: org.json.JSONObject) {
    val symbol = run.optJSONArray("symbols")?.optJSONObject(0)
    val words = remember(symbol) {
        symbol?.optString("dataCodewordsBase64")?.let {
            runCatching { android.util.Base64.decode(it, android.util.Base64.DEFAULT) }.getOrNull()
        }
    }
    Column(Modifier.fillMaxWidth().height(292.dp).clip(RoundedCornerShape(12.dp))
        .background(MaterialTheme.colorScheme.onSurface.copy(alpha = 0.06f)).padding(12.dp)
        .verticalScroll(rememberScrollState())) {
        if (symbol == null || words == null || words.isEmpty()) {
            Text("이 실행에서 복호된 데이터 없음", fontSize = 12.sp)
        } else {
            Text("RS 처리 후 데이터 코드워드 · " + words.size + " B", fontSize = 12.sp, fontWeight = FontWeight.Medium)
            val blocks = symbol.optJSONArray("rsBlocks")
            if (blocks != null) for (index in 0 until blocks.length()) {
                val b = blocks.getJSONObject(index)
                Text("블록 " + (index+1) + "  " + b.optString("method") + "  ·  보정 " +
                    b.optInt("corrected") + " / " + b.optInt("total"), fontSize = 11.sp)
            }
            Spacer(Modifier.height(8.dp))
            val hex = remember(words) {
                words.toList().chunked(8).mapIndexed { row, bytes ->
                    String.format(Locale.US,"%04X   ",row*8) + bytes.joinToString(" ") {
                        String.format(Locale.US,"%02X",it.toInt() and 255)
                    }
                }.joinToString("\n")
            }
            androidx.compose.foundation.text.selection.SelectionContainer {
                Text(hex, fontSize = 12.sp, lineHeight = 17.sp, fontFamily = androidx.compose.ui.text.font.FontFamily.Monospace)
            }
        }
    }
}
