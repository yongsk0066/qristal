package dev.qristal.field

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.location.LocationManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import kotlinx.coroutines.launch
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.util.Locale

@Composable internal fun DetailScreen(vm: FieldModel, sample: Sample, export: () -> Unit) {
    val context = LocalContext.current
    var mapOpen by rememberSaveable(sample.id) { mutableStateOf(false) }
    var editing by rememberSaveable(sample.id) { mutableStateOf(false) }
    val entries = vm.samples.toList()
    val pins = remember(entries) { entries.mapNotNull { it.capturePin() } }
    val pin = remember(sample) { sample.capturePin() }
    val savedScreen = rememberSaveableStateHolder()
    if (mapOpen && pins.isNotEmpty()) {
        HistoryMap(pins, sample.id, entries.size, { mapOpen = false }) { item ->
            mapOpen = false
            if (item.id != sample.id) vm.show(item)
        }
        return
    }
    savedScreen.SaveableStateProvider("capture") {
        val scroll = rememberLazyListState()
        val scope = rememberCoroutineScope()
        val header = if (scroll.firstVisibleItemIndex < 3) "SDK 기록 ↓" else "처음으로 ↑"
        Column(Modifier.fillMaxSize()) {
            Row(Modifier.fillMaxWidth().padding(horizontal = 5.dp),verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = vm::back, modifier = Modifier.width(48.dp)
                    .semantics { contentDescription = "촬영 화면으로" },contentPadding = PaddingValues(0.dp)) {
                    Text("←", fontSize = 22.sp)
                }
                TextButton(onClick = { editing = true },enabled = !vm.busy,contentPadding = PaddingValues(horizontal=6.dp)) {
                    Text("저장 장소 편집",fontSize=12.sp)
                }
                TextButton(onClick = { vm.anotherAngle(sample) },enabled = !vm.busy,contentPadding = PaddingValues(horizontal=6.dp)) {
                    Text("다른 각도 추가",fontSize=12.sp)
                }
                Spacer(Modifier.weight(1f))
                TextButton(onClick = {
                    val target = if (scroll.firstVisibleItemIndex < 3) 3 else 0
                    scope.launch { scroll.animateScrollToItem(target) }
                },contentPadding = PaddingValues(horizontal=7.dp)) {
                    Text(header,fontSize=12.sp)
                }
            }
            LazyColumn(state=scroll,modifier=Modifier.fillMaxWidth().weight(1f),
                contentPadding=PaddingValues(start=16.dp,end=16.dp,bottom=22.dp)) {
                item("summary") { CaptureSummary(sample) }
                item("process") { Column { StageInspector(vm,sample) } }
                item("location") {
                    Column {
                        Spacer(Modifier.height(4.dp))
                        CaptureLocation(pin,sample.location,pins) { mapOpen = true }
                    }
                }
                item("sdk") { Column { SdkRecord(sample) } }
                item("device") { Column { DeviceRecord(sample) } }
                item("original") { Column { CaptureRecord(sample) } }
                item("actions") {
                    Row(Modifier.fillMaxWidth(),horizontalArrangement=Arrangement.SpaceBetween) {
                        TextButton(onClick = { vm.replay(sample) },enabled = !vm.busy) {
                            Text(if (vm.busy) "처리 중" else "원본으로 상세 재분석",fontSize=13.sp)
                        }
                        TextButton(onClick = export,enabled = !vm.busy) { Text("전체 내보내기",fontSize=13.sp) }
                    }
                }
            }
        }
    }
    if (editing) EditRecord(context, sample, { editing = false }) { place, truth ->
        vm.annotate(sample, place, truth)
        editing = false
    }
}

@Composable private fun CaptureSummary(sample: Sample) {
    val symbol = sample.live.optJSONArray("symbols")?.optJSONObject(0)
    val label = sample.place.takeIf { it.isNotBlank() && sample.meta.optJSONObject("place")?.optString("source") != "capture" }
    Column(Modifier.fillMaxWidth()) {
        Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
            Text(listOfNotNull(stamp(sample.time),label).joinToString(" · "),Modifier.weight(1f),
                fontSize=12.sp,color=MaterialTheme.colorScheme.onSurfaceVariant,maxLines=1,overflow=TextOverflow.Ellipsis)
            if (symbol != null) Text("V${symbol.optInt("version")} · ${symbol.optString("ec")}    RS ${symbol.optInt("rsCorrected")}",
                fontSize=11.sp,fontFamily=FontFamily.Monospace)
        }
        Text(sample.text.ifBlank { if (symbol == null) "미판독 장면" else "바이너리 QR" },
            Modifier.padding(top=4.dp,bottom=8.dp),fontSize=18.sp,lineHeight=23.sp,fontWeight=FontWeight.SemiBold,
            maxLines=2,overflow=TextOverflow.Ellipsis)
        CaptureTiming(sample)
    }
}

@Composable private fun Section(title: String, minor: String = "") {
    HorizontalDivider(Modifier.padding(top=12.dp),color=MaterialTheme.colorScheme.onSurface.copy(alpha=.16f))
    Row(Modifier.fillMaxWidth().padding(top=13.dp,bottom=9.dp),verticalAlignment=Alignment.CenterVertically) {
        Text(title,Modifier.weight(1f),fontSize=15.sp,fontWeight=FontWeight.SemiBold)
        if (minor.isNotBlank()) Text(minor,fontSize=11.sp,color=MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable private fun Fact(name: String, value: String) {
    Row(Modifier.fillMaxWidth().padding(vertical=3.dp),horizontalArrangement=Arrangement.spacedBy(12.dp)) {
        Text(name,Modifier.weight(.40f),fontSize=12.sp,lineHeight=17.sp,color=MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value,Modifier.weight(.60f),fontSize=12.sp,lineHeight=17.sp,fontFamily=FontFamily.Monospace)
    }
}

private fun JSONObject.stringOrNull(key: String) =
    if (isNull(key)) null else optString(key).takeIf { it.isNotBlank() }
private fun JSONObject.fmt(key: String, format: String, divisor: Double = 1.0) =
    optDouble(key).takeIf { it.isFinite() }?.let { String.format(Locale.US,format,it/divisor) }

@Composable private fun SdkRecord(sample: Sample) {
    val meta=sample.meta
    val p=meta.optJSONObject("performance")
    Section("SDK 판독 기록",meta.optString("sdkRevision"))
    Fact("SDK 버전",meta.stringOrNull("sdkVersion") ?: "미기록")
    if (p!=null) {
        p.fmt("sdkWallUs","%.3f ms",1000.0)?.let { Fact("SDK 호출 전체",it) }
        p.fmt("captureToAnalyzerUs","%.3f ms",1000.0)?.let { Fact("센서 → 분석 시작",it) }
        p.fmt("copyUs","%.3f ms",1000.0)?.let { Fact("원본 복사",it) }
        p.fmt("readWallUs","%.3f ms",1000.0)?.let { Fact("프레임 처리",it) }
        p.fmt("sdkThreadCpuUs","%.3f ms",1000.0)?.let { Fact("호출 스레드 CPU",it) }
        p.fmt("processCpuDuringSdkMs","%.0f ms")?.let { Fact("앱 전체 CPU",it) }
        p.fmt("analyzedSensorIntervalUs","%.2f ms",1000.0)?.let { Fact("분석 프레임 간격",it) }
        p.stringOrNull("throttledSincePrevious")?.let { Fact("건너뛴 프레임",it) }
    }
    RunFacts("실시간",sample.live,live=true)
    RecordedSchedule(sample,sample.live,true)
    meta.optJSONObject("replay")?.let { run ->
        Section("원본 재분석",run.optString("sdkRevision"))
        RunFacts("재분석",run)
        RecordedSchedule(sample,run,false)
    }
}

@Composable private fun DeviceRecord(sample: Sample) {
    val m=sample.meta
    val input=m.getJSONObject("input")
    val p=m.optJSONObject("performance")
    val c=p?.optJSONObject("capture")
    val env=p?.optJSONObject("environment")
    Section("카메라와 센서",m.optString("device"))
    Fact("입력", "Gray8 · ${input.optInt("width")} × ${input.optInt("height")} · ${input.optInt("rotationDegrees")}°")
    if (input.has("bufferWidth")) Fact("센서 버퍼","${input.optInt("bufferWidth")} × ${input.optInt("bufferHeight")}")
    if (input.has("cropLeft")) Fact("크롭 시작점","${input.optInt("cropLeft")}, ${input.optInt("cropTop")} px")
    if (input.has("sourceRowStride")) Fact("행 / 픽셀 간격","${input.optInt("sourceRowStride")} / ${input.optInt("sourcePixelStride")} B")
    input.stringOrNull("cameraTimestampNs")?.let { Fact("센서 시각 (ns)",it) }
    Fact("카메라 ID",c?.stringOrNull("logicalId") ?: input.stringOrNull("cameraId") ?: "미기록")
    val lens = c?.optJSONObject("lens")?.stringOrNull("id") ?: c?.stringOrNull("activePhysicalId")
    Fact("실제 렌즈 ID",lens ?: "기기 미보고")
    p?.fmt("requestedZoom","%.2f×")?.let { Fact("선택 배율",it) }
    c?.let {
        it.fmt("focalLengthMm","%.2f mm")?.let { value -> Fact("초점 거리",value) }
        it.fmt("zoomRatio","%.2f×")?.let { value -> Fact("촬영 배율",value) }
        it.fmt("aperture","f/%.2f")?.let { value -> Fact("조리개",value) }
        it.fmt("focusDiopters","%.2f D")?.let { value -> Fact("초점 설정",value) }
        it.fmt("exposureNs","%.3f ms",1e6)?.let { value -> Fact("노출 시간",value) }
        it.stringOrNull("iso")?.let { value -> Fact("감도","ISO $value") }
        it.fmt("frameDurationNs","%.2f ms",1e6)?.let { value -> Fact("프레임 길이",value) }
        if (it.has("afState") && it.has("aeState")) Fact("AF / AE 상태","${it.optInt("afState")} / ${it.optInt("aeState")}")
        if (it.has("oisMode") && it.has("videoStabilizationMode"))
            Fact("OIS / 영상 안정화","${it.optInt("oisMode")} / ${it.optInt("videoStabilizationMode")}")
    }
    val gyro = env?.optJSONObject("gyroscope")
    if (gyro != null && listOf("x","y","z").all { gyro.optDouble(it).isFinite() }) {
        val axes = listOf("x","y","z").map { gyro.getDouble(it) }
        Fact("자이로 X / Y / Z",axes.joinToString(" / ") { "%.3f".format(Locale.US,it) } + " rad/s")
        Fact("각속도 크기","%.3f rad/s".format(Locale.US,kotlin.math.sqrt(axes.sumOf { it*it })))
        gyro.fmt("offsetUs","%+.2f ms",1000.0)?.let { Fact("센서 시각 차이",it) }
        gyro.optJSONArray("samplesNsXYZ")?.let { Fact("주변 자이로 표본","${it.length()}개") }
    } else Fact("자이로",if (gyro==null) "미기록" else "동기화된 표본 없음")
    Section("기기 상태","Android API ${m.optInt("api")}")
    val d=m.optJSONObject("deviceSnapshot")
    if (d==null) Text("저장된 기기 상태 없음",fontSize=12.sp) else {
        d.fmt("appPssKiB","%.1f MiB",1024.0)?.let { Fact("앱 메모리 PSS",it) }
        d.fmt("batteryPct","%.0f%%")?.let { Fact("배터리",it) }
        d.fmt("batteryTempC","%.1f °C")?.let { Fact("배터리 온도",it) }
        d.stringOrNull("thermalStatus")?.let { Fact("Android 열 상태",it) }
    }
}

@Composable private fun CaptureRecord(sample: Sample) {
    val truth = sample.meta.optJSONObject("groundTruth")
    val mode = if (sample.meta.optString("mode") == "auto") "자동 저장" else "수동 저장"
    Section("촬영 기록",mode)
    val input = sample.meta.getJSONObject("input")
    Fact("촬영 시각",java.text.SimpleDateFormat("yyyy.MM.dd  HH:mm:ss.SSS",Locale.KOREA).apply {
        sample.meta.stringOrNull("timeZone")?.let { timeZone = java.util.TimeZone.getTimeZone(it) }
    }.format(java.util.Date(sample.time)))
    sample.meta.stringOrNull("timeZone")?.let { Fact("시간대",it) }
    if (sample.place.isNotBlank()) Fact("저장 장소",sample.place)
    Fact("정답 검토",when (truth?.optString("status")) {
        "confirmed_text" -> truth.optString("text")
        "verified_non_qr" -> "QR 없음"
        else -> "미검토"
    })
    SelectionContainer {
        Column {
            if (sample.text.isNotBlank()) Fact("판독 원문",sample.text)
            Fact("기록 ID",sample.id)
            sample.meta.stringOrNull("parentId")?.let { Fact("원본 각도 ID",it) }
            input.stringOrNull("sha256")?.let { Fact("Gray8 SHA-256",it) }
        }
    }
}


@Composable private fun CaptureTiming(sample: Sample) {
    val budgetMs = sample.live.optInt("deadlineMs")
    val wall = sample.sdkWallUs
    val budget = budgetMs * 1000L
    val exceeded = wall != null && budget > 0L && wall > budget
    val elapsed = wall?.let { it/1000.0 } ?: sample.ms
    val status = when {
        wall == null -> "엔진 내부"
        budget <= 0 -> "SDK 호출"
        exceeded -> "SDK 초과"
        else -> "SDK 기한 내"
    }
    val result = if ((sample.live.optJSONArray("symbols")?.length() ?: 0) > 0) "판독" else "미판독"
    Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
        Text("$result · $status", Modifier.weight(1f), fontSize = 12.sp,
            color = if (exceeded) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface)
        Text(String.format(Locale.US, "%.2f", elapsed) +
            (if (wall != null && budget > 0) " / $budgetMs" else "") + " ms",
            fontFamily = FontFamily.Monospace, fontSize = 12.sp)
    }
    if (wall != null && budget > 0) {
        val accent = if (exceeded) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface
        androidx.compose.foundation.Canvas(Modifier.fillMaxWidth().padding(vertical = 6.dp).height(3.dp)) {
            drawRect(accent.copy(alpha=.11f))
            drawRect(accent,size=size.copy(width=size.width * (wall.toFloat()/budget).coerceIn(0f,1f)))
        }
    }
    val engine = String.format(Locale.US, "엔진 %.2f ms",sample.ms)
    val policy = sample.live.optString("observationPolicy").takeIf { it.isNotBlank() }
    val search = when (sample.live.optString("searchStatus")) {
        "COMPLETE" -> "탐색 완료"
        "BUDGET_LIMITED" -> "탐색 예산 제한"
        "DEADLINE_REACHED" -> "탐색 마감"
        "CANCELLED" -> "탐색 취소"
        else -> null
    }
    Text(listOfNotNull(policy,if (wall != null) engine else null,search).joinToString(" · "),
        color = MaterialTheme.colorScheme.onSurfaceVariant,fontSize=11.sp)
}

@Composable private fun RunFacts(title: String, run: JSONObject, live: Boolean = false) {
    val symbols = run.getJSONArray("symbols")
    val timing = run.optJSONObject("timingsUs") ?: JSONObject()
    Spacer(Modifier.height(8.dp)); Text(title, fontWeight = FontWeight.Medium, fontSize = 13.sp)
    run.optString("observationPolicy").takeIf { it.isNotBlank() }?.let { Fact("관측 정책",it) }
    run.optString("searchStatus").takeIf { it.isNotBlank() }?.let { Fact("탐색 상태",it) }
    Fact("시간 예산", if (run.getInt("deadlineMs") == 0) "오프라인" else run.getInt("deadlineMs").toString() + " ms")
    Fact("심볼 / 가설 평가", symbols.length().toString() + " / " + run.getInt("hypothesisEvaluations"))
    for ((key, name) in listOf("condition" to "전처리", "finder" to "Finder", "manifold" to "기하",
        "warp" to "기하 후보 평가 합계", "sample" to "샘플링", "decode" to "디코드", "total" to "합계")) {
        val us = timing.optDouble(key)
        if (us > 0) Fact(name, String.format(Locale.US, "%.2f ms", us / 1000.0))
    }
    symbols.optJSONObject(0)?.let { s ->
        Fact("QR / EC / 마스크", "V" + s.getInt("version") + " / " + s.getString("ec") + " / " + s.getInt("mask"))
        Fact("채널", s.getString("channel"))
        val blocks = s.optJSONArray("rsBlocks")
        Fact("RS 보정 / 블록", s.getInt("rsCorrected").toString() + " / " + (blocks?.length() ?: "미기록"))
        if (blocks != null) for (i in 0 until blocks.length()) {
            val b = blocks.optJSONObject(i) ?: continue
            Fact("RS 블록 ${i+1}", "${b.optString("method")} · 보정 ${b.optInt("corrected")} · EC ${b.optInt("ec")}")
        }
        if (!live) Fact("재분석 원문", s.optString("text").ifBlank { "바이너리 QR" })
    }
    run.optJSONObject("chart")?.let { chart ->
        Fact("채택한 기하", if (chart.optBoolean("coupledFit")) "접합 제약 적용" else "독립 면 사영")
        if (run.optInt("traceFormat") >= 5) {
            Fact("관측 랭크 / 자유도", chart.optInt("observationRank").toString() + " / " + chart.optInt("geometryDof"))
        }
        Fact("결합 후보 검증 / 보유", chart.optInt("verifiedJoins").toString() + " / " + chart.optInt("retainedJoins"))
    }
    if (run.has("qrSize") && run.optInt("qrSize")>0) Fact("격자 크기","${run.optInt("qrSize")} × ${run.optInt("qrSize")}")
    if (run.has("transposed")) Fact("배열 전치",if (run.optBoolean("transposed")) "적용" else "없음")
    if (run.has("finders")) Fact("탐색 중 기록한 후보", run.getJSONArray("finders").length().toString())
    if (run.has("sampling")) Fact("판독 입력", samplerTitle(run.optString("sampling"),symbols.optJSONObject(0)?.optString("channel").orEmpty()))
    if (run.optString("sampling") == "RECTIFIED") {
        Fact("정류 영상", rectifiedTitle(run.optInt("rectifiedSize")))
    }
}

@Composable private fun EditRecord(context: Context, sample: Sample, close: () -> Unit,
                                   save: (JSONObject?, JSONObject) -> Unit) {
    var place by remember { mutableStateOf(sample.place) }
    var geo by remember { mutableStateOf(sample.meta.optJSONObject("place")) }
    val previous = sample.meta.getJSONObject("groundTruth")
    var kind by remember { mutableStateOf(previous.optString("status", "unreviewed")) }
    var truth by remember { mutableStateOf(previous.optString("text")) }
    var hint by remember { mutableStateOf("") }
    fun locate() {
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) != PackageManager.PERMISSION_GRANTED) return
        val manager = context.getSystemService(Context.LOCATION_SERVICE) as LocationManager
        val fix = manager.getProviders(true).mapNotNull { runCatching { manager.getLastKnownLocation(it) }.getOrNull() }
            .maxByOrNull { it.time }
        if (fix == null) { hint = "최근 위치가 없습니다. 장소를 직접 입력할 수 있습니다."; return }
        val label = String.format(Locale.US, "%.2f, %.2f", fix.latitude, fix.longitude)
        geo = JSONObject().put("source", "approximate").put("label", label).put("measuredAtMs", fix.time)
            .put("accuracyM", fix.accuracy.toDouble())
        place = label
        hint = "대략적 위치 · " + stamp(fix.time)
    }
    val location = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        if (it) locate() else hint = "장소를 직접 입력할 수 있습니다."
    }
    AlertDialog(onDismissRequest = close, title = { Text("장소·정답", fontSize = 16.sp) }, text = {
        Column(Modifier.verticalScroll(rememberScrollState())) {
            OutlinedTextField(place, { place = it; geo = null }, singleLine = true, label = { Text("장소") })
            TextButton(onClick = {
                if (ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED) locate()
                else location.launch(Manifest.permission.ACCESS_COARSE_LOCATION)
            }) { Text("기기의 대략적 위치 사용", fontSize = 12.sp) }
            if (hint.isNotEmpty()) Text(hint, fontSize = 12.sp)
            listOf("unreviewed" to "미검토", "confirmed_text" to "원문 확인", "verified_non_qr" to "QR 없음").forEach { (k, name) ->
                Row(Modifier.fillMaxWidth().clickable { kind = k }.heightIn(min = 48.dp), verticalAlignment = Alignment.CenterVertically) {
                    RadioButton(selected = k == kind, onClick = null)
                    Spacer(Modifier.width(9.dp)); Text(name, fontSize = 13.sp)
                }
            }
            if (kind == "confirmed_text") OutlinedTextField(truth, { truth = it }, label = { Text("확인한 원문") })
        }
    }, confirmButton = {
        TextButton(enabled = kind != "confirmed_text" || truth.isNotEmpty(), onClick = {
            val annotation = JSONObject().put("status", kind)
            if (kind == "confirmed_text") annotation.put("text", truth).put("utf8Base64", truth.toByteArray(Charsets.UTF_8).b64())
            val loc = if (place.isBlank()) null else geo ?: JSONObject().put("source", "manual").put("label", place)
            save(loc, annotation)
        }) { Text("저장") }
    }, dismissButton = { TextButton(onClick = close) { Text("닫기") } })
}
