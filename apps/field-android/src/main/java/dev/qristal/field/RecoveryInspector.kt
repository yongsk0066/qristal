package dev.qristal.field

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.qristal.android.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.util.Locale

private enum class Layer(val title: String) {
    COST("시간"), EXPOSURE("노출"), POSE("파인더"), PATTERN("무늬"), ADDRESS("주소"), PROBE("재관측"), EDGE("경계 보정"), APERTURE("표본"), TRANSFER("광학"), SURFACE("면"), TIME("프레임")
}

private data class RouteView(val notes: List<String>, val plot: Bitmap? = null)
private data class Receipt(val trace: RecoveryTrace? = null, val note: String = "")

private fun receipt(sample: Sample, run: JSONObject, live: Boolean): Receipt {
    val dir = if (live) "live" else run.optString("traceDirectory")
    if (!run.optBoolean("recoveryRecorded")) {
        return Receipt(note = "이 판독에서는 경로를 기록하지 않았습니다.")
    }
    return try {
        require(live || dir.matches(Regex("trace[-a-zA-Z0-9]*")))
        val path = File(File(sample.dir, dir), "recovery.qrt2")
        require(path.length() in 12L..32L * 1024 * 1024)
        Receipt(RecoveryTrace.fromByteArray(path.readBytes(), run.getInt("qrSize")))
    } catch (_: Exception) {
        Receipt(note = "저장된 경로 파일을 검증할 수 없습니다.")
    }
}

@Composable private fun Caption(label: String, strong: Boolean = false) {
    Text(label, fontSize = if (strong) 12.sp else 11.sp, lineHeight = 16.sp,
        fontWeight = if (strong) FontWeight.SemiBold else FontWeight.Normal,
        color = if (strong) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant)
}

@Composable private fun Selector(titles: List<String>, current: Int, change: (Int) -> Unit) {
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState())) {
        titles.forEachIndexed { i, label ->
            TextButton(onClick = { change(i) }, contentPadding = PaddingValues(horizontal = 8.dp)) {
                Caption(if (i == current) "● $label" else label, i == current)
            }
        }
    }
}

/** Kept outside the interactive route inspector so a recorded failure and
 * its actual work intervals are readable without expanding any controls. */
@Composable internal fun RecordedSchedule(sample: Sample, run: JSONObject, live: Boolean) {
    key(sample.id,live,run.optString("traceDirectory")) {
        val loaded by produceState<Receipt?>(null) {
            value=withContext(Dispatchers.IO) { receipt(sample,run,live) }
        }
        Spacer(Modifier.height(10.dp))
        val trace=loaded?.trace
        if (trace==null) {
            Caption(loaded?.note ?: "경로를 여는 중")
        } else {
            ScheduleStrip(trace,run)
            if(trace.schedule.intervals.isEmpty()) Caption("기록된 시간 구간 없음")
            trace.schedule.intervals.forEachIndexed { i, block ->
                Row(Modifier.fillMaxWidth().padding(vertical=3.dp),
                    horizontalArrangement=Arrangement.spacedBy(10.dp)) {
                    Column(Modifier.weight(1f)) {
                        Caption("${i+1}  ${block.work}",true)
                        if (block.channel.isNotBlank()) Caption(block.channel)
                    }
                    Column(horizontalAlignment=Alignment.End) {
                        Caption(block.durationUs.ms(),true)
                        Caption("시작 ${block.startUs.ms()}")
                    }
                }
            }
            trace.schedule.decisions.forEachIndexed { i, decision ->
                Caption("격자 ${i+1} · ${decision.view} · ${decision.phase} · ${decision.status}" +
                    if(decision.resumed) " · 재개" else "")
            }
        }
    }
}

/** A historical failed read and a winner may have different sizes and origins. */
@Composable internal fun RecoveryInspector(sample: Sample, live: Boolean, run: JSONObject, cell: Int) {
    key(sample.id, live, run.optString("traceDirectory")) {
        val loaded by produceState<Receipt?>(null) {
            value = withContext(Dispatchers.IO) { receipt(sample, run, live) }
        }
        val trace = loaded?.trace
        if (trace == null) {
            Caption(loaded?.note ?: "경로를 여는 중")
        } else {
            EvidenceView(trace, sample, run, cell, live)
        }
    }
}

@Composable private fun EvidenceView(trace: RecoveryTrace, sample: Sample, run: JSONObject, cell: Int, live: Boolean) {
    val failures = remember(trace) { trace.schedule.decisions.withIndex().filter { it.value.failedRead != null } }
    var layer by remember(trace) { mutableStateOf(Layer.COST) }
    var which by remember { mutableIntStateOf(if (trace.size == 0 && failures.isNotEmpty()) 1 else 0) }
    val attempts = remember(trace) { trace.patternTrials.orEmpty().indices.filter { trace.patternTrials?.get(it) != null } }
    var pattern by remember(trace) {
        mutableIntStateOf(attempts.indexOfFirst { trace.patternTrials?.get(it)?.accepted == true }.coerceAtLeast(0))
    }
    val tabs = Layer.entries.filter {
        (it != Layer.EXPOSURE || trace.hasExposure) && (it != Layer.PATTERN || attempts.isNotEmpty()) &&
            (it != Layer.TRANSFER || trace.hasTransfer) && (it != Layer.EDGE || trace.edgeFit != null)
    }
    Selector(tabs.map { it.title }, tabs.indexOf(layer)) { layer = tabs[it] }
    if (layer == Layer.PATTERN && attempts.size > 1) {
        Selector(attempts.map { i ->
            "#${i+1} · ${trace.schedule.decisions[i].view} · " +
                if (trace.patternTrials?.get(i)?.accepted == true) "채택" else "시도"
        }, pattern) { pattern = it }
    }
    var footprint by remember(trace) { mutableIntStateOf(0) }
    if (layer == Layer.APERTURE && trace.hasCells) {
        val c = requireNotNull(trace.cells)
        val options = listOf("입력 위치") + c.sources.indices.map { "표본 ${it + 1}" } +
            if (c.coherence.isEmpty()) listOf("판독 LLR") else listOf("판독 LLR", "신뢰 가중치")
        Selector(options, footprint) { footprint = it }
    }
    var transferPage by remember(trace) { mutableIntStateOf(0) }
    if (layer == Layer.TRANSFER) {
        Selector(listOf("복원", "평균", "고정 무늬") + (1..9).map { "표본 $it" }, transferPage) { transferPage = it }
    }
    val creaseSteps = remember(trace) {
        val t = trace.crease
        buildList {
            add("면 분할")
            if (t != null) {
                add("초기 적합")
                if (t.pins != null) add("파인더 후보")
                if (t.interiorSteps > 0 || t.pins?.selected == true) add("내부 정합")
                add("정렬 무늬")
                add("최종 좌표")
            }
        }
    }
    var creaseStep by remember(trace) { mutableIntStateOf(0) }
    if (layer == Layer.SURFACE && creaseSteps.size > 1) {
        Selector(creaseSteps, creaseStep) { creaseStep = it }
    }
    val canSwitch = layer == Layer.ADDRESS || layer == Layer.PROBE
    if (canSwitch && failures.isNotEmpty()) {
        Selector(listOf(if (trace.size > 0) "채택" else "채택 없음") +
            failures.map { "미판독 #${it.index + 1} · ${it.value.view}" }, which) { which = it }
    }
    val idx = if (canSwitch) which else 0
    val failed = failures.getOrNull(idx - 1)?.value?.failedRead
    val rawCell = if (failed == null && cell in 0 until trace.size * trace.size)
        trace.inputIndex(cell, run.optBoolean("transposed")) else -1
    key(layer, idx, rawCell, pattern, footprint, transferPage, creaseStep) {
        val plot by produceState<RouteView?>(null) {
            value = withContext(Dispatchers.Default) {
                try {
                    if (layer == Layer.PATTERN) patternView(trace, sample, attempts[pattern])
                    else if (layer == Layer.SURFACE && creaseStep > 0)
                        creaseView(trace, sample, rawCell, creaseSteps[creaseStep])
                    else if (layer == Layer.TRANSFER) transferView(trace, rawCell, transferPage)
                    else if (layer == Layer.APERTURE && trace.hasCells)
                        cellView(requireNotNull(trace.cells), sample, rawCell, footprint)
                    else routeView(trace, layer, sample, run, failed, rawCell, live)
                } catch (_: Exception) {
                    RouteView(listOf("이 경로의 저장 자료를 열 수 없습니다."))
                }
            }
        }
        plot?.let { view ->
            view.plot?.let { b ->
                var enlarged by remember(b) { mutableStateOf(false) }
                if (enlarged) StageZoom(b,layer.title) { enlarged=false }
                Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
                    Image(b.asImageBitmap(), layer.title, Modifier.clickable(onClickLabel="경로 이미지 확대") { enlarged=true }.heightIn(max = 264.dp).aspectRatio(b.width.toFloat() / b.height),
                        filterQuality = if (layer == Layer.TIME || layer == Layer.TRANSFER || (layer == Layer.APERTURE && trace.hasCells && footprint > 0) || (layer == Layer.SURFACE && creaseStep == 0)) FilterQuality.None else FilterQuality.Low)
                }
            }
            if (layer == Layer.COST) ScheduleStrip(trace, run)
            Column(Modifier.fillMaxWidth().heightIn(max = 282.dp).verticalScroll(rememberScrollState())) {
                view.notes.forEachIndexed { i, text -> Caption(text, i == 0) }
            }
        }
    }
}

private fun Number?.fmt(): String = this?.toDouble()?.takeIf { it.isFinite() }
    ?.let { String.format(Locale.ROOT, "%.3f", it) } ?: "미관측"
private fun Long.ms() = (this / 1000.0).fmt() + " ms"
private fun Point2D.xy() = "(" + x.fmt() + ", " + y.fmt() + ")"


/** Plot recorded offsets on one clock. Overlap is possible, so never add
 * nested intervals or synthesize bars for the unrecorded time. */
@Composable private fun ScheduleStrip(trace: RecoveryTrace, run: JSONObject) {
    val log = trace.schedule
    val blocks = log.intervals
    val longest = blocks.maxByOrNull { it.durationUs } ?: return
    val total = maxOf(1L,run.optJSONObject("timingsUs")?.optLong("total",0L) ?: 0L,
        blocks.maxOf { it.startUs + it.durationUs })
    val ink = MaterialTheme.colorScheme.onSurface
    val accent = androidx.compose.ui.graphics.Color(0xffe75630)
    Caption("최장 기록 구간 · ${longest.work} · ${longest.durationUs.ms()}",true)
    androidx.compose.foundation.Canvas(Modifier.fillMaxWidth()
        .padding(vertical = 8.dp).height((4*blocks.size).coerceIn(24,96).dp)) {
        val scale = size.width/total.toFloat()
        val step = size.height / blocks.size
        for ((i,span) in blocks.withIndex()) {
            if (span.durationUs <= 0) continue
            drawRect(if (span === longest) accent else ink.copy(alpha=.72f),
                topLeft=androidx.compose.ui.geometry.Offset(scale*span.startUs,i*step),
                size=androidx.compose.ui.geometry.Size(span.durationUs*scale,step*.85f))
        }
    }
    Caption("0 ~ ${total.ms()} · ${blocks.size}구간 · 격자 결정 ${log.decisions.size}회 · 재개 ${log.decisions.count { it.resumed }}회")
    if (log.omittedIntervals > 0 || log.omittedDecisions > 0)
        Caption("일부 미기록 · 구간 ${log.omittedIntervals}개 · 결정 ${log.omittedDecisions}개")
    Spacer(Modifier.height(7.dp))
}

private fun scheduleNotes(trace: RecoveryTrace) = buildList {
    val schedule = trace.schedule
    trace.edgeFit?.let {
        add("경계 보정 · ${it.sourceChannel}에서 원본 재측정 · 불일치 ${it.before} → ${it.after}칸")
    }
    add("측정 순서 · 시작 시각 / 소요 시간")
    schedule.intervals.forEach {
        add("${it.startUs.ms()}  ${it.work} · ${it.channel}  /  ${it.durationUs.ms()}")
    }
    if (schedule.omittedIntervals != 0) add("미기록 구간 ${schedule.omittedIntervals}개")
    trace.admissionLog?.let { log ->
        val held = log.entries.filter { it.reason == "hold" }.map { it.seq }.toSet()
        val opened = log.entries.filter { it.reason == "admit" }.map { it.seq }.toSet()
        add("대기열 선택 ${opened.size} · 보류 ${held.size} · 이후 선택 ${held.intersect(opened).size}")
        // A queue admission does not imply that a distinct observation took place.
        val changes = log.entries.filter { it.seq in held || it.reason != "admit" }
        changes.take(8).forEach { a ->
            val reason = when (a.reason) {
                "hold" -> "보류"
                "admit" -> "재선택"
                "drop" -> "시간 부족"
                "evaluations" -> "평가 한도"
                "deadline" -> "마감"
                else -> "중단"
            }
            add("Q${a.seq} $reason · ${a.channel} · 예상 ${a.gateUs.ms()} · 구간 ${a.remainingUs.ms()} / 잔여 ${a.frameRemainingUs.ms()}")
        }
        if (changes.size > 8) add("추가 선택 기록 ${changes.size - 8}건은 원본에 포함")
        if (log.omitted > 0) add("대기열 미기록 ${log.omitted}건")
    }
    schedule.decisions.forEachIndexed { i, d ->
        add("#${i+1}  ${d.phase} · ${d.view} · ${d.status} · ${d.elapsedUs.ms()}")
        add("시작 ${d.startUs.ms()} · 잔여 ${d.remainingUs.ms()} · ${if (d.resumed) "이어서" else "신규"}")
        trace.graphSteps?.get(i)?.let { s ->
            val how = when (s.source) {
                "detector" -> "새 관측"
                "shared" -> "같은 검출점 재사용"
                "prior" -> "기존 간격 후보"
                "remeasure" -> "새 프레임에서 다시 측정"
                "phase-fit" -> "이전 위상 관측으로 격자 추정"
                "resume" -> "등록된 격자 이어서 계산"
                else -> "같은 프레임에서 계속"
            }
            val scale = if (s.scaleEighths == 0) "" else " · ${s.scaleEighths}/8×"
            val source = if (s.predecessor > 0) " · 이전 G${s.predecessor}" else ""
            val key = if (s.graph == 0) "그래프 미생성" else "G${s.graph}"
            add("$how · $key$source$scale")
            add("관측 시작 F${s.rootFrame} Q${s.rootSeq} · 현재 F${s.frame} Q${s.seq}")
            add("선택 한도 ${s.admissionUs.ms()} · 실행 한도 ${s.limitUs.ms()} · 대기 ${s.waiting}개")
            add("이번 평가 +${s.evaluations.after - s.evaluations.before} · 검증 +${s.trials.after - s.trials.before} · Q48 +${s.spentQ48.after - s.spentQ48.before}")
        }
        if (d.conditioned == "reserved-reciprocal") {
            add("같은 모서리에서 간격 재추정 · 다음 배율 비용을 고려한 제안")
            add("주소 선택 ${d.selected}")
        } else {
            add("요청 ${d.requested} · 조건부 ${d.conditioned} · 선택 ${d.selected}")
        }
        add("누적 준비 ${d.prepareEndUs.ms()} · 관측 ${d.sitesEndUs.ms()} · 그래프 ${d.graphEndUs.ms()}")
        add("주소 ${d.solveUs.ms()} (등록 ${d.registrationUs.ms()} 포함) · 읽기 ${d.readUs.ms()} · 검증 ${d.verifyUs.ms()}")
        add("정점 ${d.vertices} · 간선 ${d.edges} · 성분 ${d.components} · 충돌 ${d.disagreements}")
        trace.observationRoutes?.get(i)?.let { r ->
            if (r.computedSteps + r.restoredSteps > 0 || r.suspendedPass > 0) {
                val pause = if (r.suspendedPass == 0) "" else " · 중단 ${r.suspendedPass}차 ${r.suspendedStep}회 후"
                add("주소 PCG · 이전 완료 ${r.restoredSteps} · 이번 +${r.computedSteps}$pause")
            }
            if (r.offer.isNotEmpty() && r.offer != "primary") {
                val scale = if (r.scaleEighths == 0) "" else " · ${r.scaleEighths}/8×"
                add("다음 독립 관측 · ${r.offer}$scale")
            }
            if (r.projection.isNotBlank() && r.projection != "disabled") add("접힘 후보 · ${r.projection}")
            if (r.reserveUs > 0) {
                add("예약 ${r.reserveUs.ms()} · 양도 판단 시 잔여 ${r.handoffRemainingUs.ms()}")
                add("누적 평가 ${r.handoffEvaluations} · 검증 ${r.handoffTrials} · Q48 ${r.handoffSpentQ48}")
            }
            when (r.transfer) {
                "yield" -> add("Compact에 우선권 양도 · 시작 여부는 다음 관측 참조")
                "dispatch" -> add("Compact 준비 시작 · ${r.scaleEighths}/8×")
                "" -> Unit
                else -> add("우선권 종료 · ${r.transfer}")
            }
            if (r.refit.isNotBlank()) {
                val state = when (r.refit) {
                    "after-probe" -> "첫 후보 계산 대기"
                    "held" -> "관측 보류"
                    "open" -> "후보 선택"
                    "resampled" -> "새 검출점으로 그래프 생성"
                    "retry" -> "중단 후 재시도 대기"
                    "expired" -> "재시도 종료"
                    "declined" -> "선택하지 않음"
                    "reevaluate" -> "재관측 조건 확인"
                    else -> r.refit
                }
                add("간격 재추정 · $state")
            }
            if (r.continuation == "projection" || r.continuation == "address") {
                add("미완료 · ${r.continuation}")
            }
        }
        trace.projectionWork?.get(i)?.let { p ->
            val state = when (p.outcome) {
                "verified" -> "통과"
                "interrupted" -> "중단"
                "withheld" -> "진입 보류"
                else -> "선택 범위 내 미판독"
            }
            val note = if (p.reason.isBlank()) "" else " · ${p.reason}"
            add("접힘 $state · ${p.stage}$note · ${p.elapsedUs.ms()} (위 시간에 포함)")
            add("후보 ${p.shortlist} · 선택 ${p.selected} · 검증 진입 ${p.tried} · 이어받은 기하 ${p.reused.countOneBits()}개")
            add("다음 관측용 ${p.reserveUs.ms()} · 작업 마감 ${p.limitUs.ms()} · 초과 ${p.spillUs.ms()}")
            add("가설 평가 +${p.evaluations.delta} · 검증 원장 +${p.trials.delta} · Q48 +${p.spentQ48.delta}")
        }
        trace.patternTrials?.get(i)?.let { p ->
            add("무늬 ${p.patterns.size} · 주소 변경 ${p.moved} · ${p.outcome}")
        }
        trace.metrics?.get(i)?.decision?.let { m ->
            val label = when {
                m.alternative && m.outcome == "angular" -> "같은 모서리 · 각도 재추정"
                m.alternative && m.outcome == "reciprocal" -> "같은 모서리 · 각도와 위상 재추정"
                m.outcome == "retry" -> "기존 각도 격자 재사용"
                m.outcome == "phase" -> "위상 2회 추정"
                m.outcome == "reciprocal" -> "각도 추정 후 위상 보정"
                m.outcome == "prior" -> "각도 추정 유지"
                m.outcome == "unsupported" -> "위상 지지 부족"
                m.outcome == "interrupted" -> "위상 추정 중단"
                else -> m.outcome
            }
            val peaks = if (m.peaks > 0) "에지 극대점 ${m.peaks}개" else "극대점 수 미기록"
            add("$label · ${m.costUs.ms()} · $peaks")
            if (m.priorEdges > 0) add("각도 격자 충돌 ${m.priorConflicts}/${m.priorEdges}")
            if (m.measuredEdges > 0) add("위상 격자 충돌 ${m.measuredConflicts}/${m.measuredEdges}")
            m.forecast?.let { e -> add("위상 정책의 원래 제안 · 기한 내 정답 예측 ${e.correctByDeadlineBp / 100.0}% · 기준 장면 ${e.parents}") }
        }
        val branches = listOf("트리", "수식", "학습", "통합", "완화", "주변화", "이동", "무늬", "접힘")
            .filterIndexed { bit, _ -> d.attempted and (1 shl bit) != 0 }
        if (branches.isNotEmpty()) add("시도 " + branches.joinToString(" · "))
        add("표본화 ${d.reads} · 심층 ${d.deep} · 중복 ${d.aliases}")
        add("지지 ${d.support.fmt()} · 원점 차 ${d.originGap.fmt()}")
        listOf("관측" to d.acquisition, "주소" to d.addresses, "재관측" to d.revisit).forEach { (name, e) ->
            if (e != null) add("$name 예측 · 기한 내 정답 ${e.correctByDeadlineBp/100.0}% · 완료 ${e.completeByDeadlineBp/100.0}% · 기준 장면 ${e.parents}")
        }
        for ((label, k) in listOf("진입" to d.entered, "종료" to d.exited)) {
            if (k != null) add("$label ${k.proposal} · 대기 ${k.queue} · U/V ${k.stepsU}/${k.stepsV} · 흐름 ${k.sent}/${k.demand}")
        }
        d.join?.let {
            add("RS 결합 ${it.outcome} · ${it.elapsedUs.ms()} · 검증 ${it.verified}/${it.checked}")
            add("일치 ${it.strict} · 단일 ${it.single} · 다중 ${it.higher} · 미검증 ${it.unverified}")
            add("키 ${it.keyBits}비트 · 불일치 ${it.collisions} · 보존 제외 ${it.dropped}")
            trace.projections?.get(i)?.let { p ->
                add("확정 데이터 문법 검사 ${p.checked} · 제외 ${p.rejected}")
                if (p.supportsTested != 0) add("오류 위치 가설 ${p.supportsTested}개 · 전체 주소에서 배제 ${p.supportsPruned}개")
                add("키 조회 ${p.probes}회 · 전체 제약 검사 ${it.checked}회")
                add("이전 한도 가정 · 보존 제외 ${p.legacyUnretained} · 미검증 ${p.legacyUnverified}")
            }
            if (!it.complete || it.clipped) add("일부 탐색 · 전체 후보의 가능성은 미확정")
        }
    }
    if (schedule.omittedDecisions != 0) add("미기록 결정 ${schedule.omittedDecisions}개")
    if (schedule.decisions.isEmpty()) add("기록된 격자 결정 없음")
}

private fun grid(n: Int, cell: Int, color: (Int) -> Int): Bitmap {
    require(n in 21..177)
    val data = IntArray(n*n) { if (it == cell) Color.YELLOW else color(it) }
    return Bitmap.createBitmap(data, n, n, Bitmap.Config.ARGB_8888)
}

private fun tint(id: Int) = Color.HSVToColor(floatArrayOf((id*137.508f+21f)%360f, .80f, .96f))

/** A diagnostic display uses a copy of the input crop. No interpolated contours. */
private class Photo(sample: Sample) {
    private val input = sample.meta.getJSONObject("input")
    private val w = input.getInt("width")
    private val h = input.getInt("height")
    private val unit = maxOf(w, h) / 310f
    private val image = grayBitmap(File(sample.dir, "input.gray8").readBytes(), w, h, 0, 1200)
        .copy(Bitmap.Config.ARGB_8888, true)
    private val surface = Canvas(image).apply { scale(image.width.toFloat() / w, image.height.toFloat() / h) }
    private val pen = Paint(Paint.ANTI_ALIAS_FLAG)
    fun point(v: Point2D, color: Int, radius: Float = 1.5f) {
        pen.style = Paint.Style.FILL
        val x = v.x.toFloat() + .5f
        val y = v.y.toFloat() + .5f
        if (radius >= 1.5f) {
            pen.color = Color.BLACK
            surface.drawCircle(x, y, (radius+.7f)*unit, pen)
        }
        pen.color = color
        surface.drawCircle(x, y, radius*unit, pen)
    }
    fun line(a: Point2D, b: Point2D, color: Int) {
        pen.strokeWidth = unit*.7f
        pen.color = color
        surface.drawLine(a.x.toFloat()+.5f, a.y.toFloat()+.5f, b.x.toFloat()+.5f, b.y.toFloat()+.5f, pen)
    }
    fun boundary(b: BoundaryEvidence) {
        fun toInput(p: Point2D) = Point2D(
            (p.x+.5)*w/b.planeWidth-.5, (p.y+.5)*h/b.planeHeight-.5,
        )
        val color = Color.rgb(255, 105, 30)
        val edge = b.corners.map(::toInput)
        for (i in 0..3) line(edge[i], edge[(i+1)%4], color)
        b.controls.groupBy { it.module }.values.forEach { steps ->
            steps.zipWithNext { a, z -> line(toInput(a.pixel), toInput(z.pixel), Color.MAGENTA) }
            point(toInput(steps.last().pixel), Color.MAGENTA, 1.8f)
        }
    }
    fun window(r: SearchWindow) {
        // Rectangle edges, not pixel centers. Show the detector extent in
        // the unrotated input chart before the common display rotation.
        pen.style = Paint.Style.STROKE
        pen.strokeWidth = unit*.8f
        pen.color = Color.rgb(255, 105, 30)
        val x = w.toFloat() / r.planeWidth
        val y = h.toFloat() / r.planeHeight
        surface.drawRect(r.left*x, r.top*y, (r.left+r.width)*x, (r.top+r.height)*y, pen)
        pen.style = Paint.Style.FILL
    }
    fun finish(): Bitmap {
        val angle = input.getInt("rotationDegrees")
        return if (angle == 0) image else Bitmap.createBitmap(image, 0, 0, image.width, image.height,
            Matrix().apply { postRotate(angle.toFloat()) }, false)
    }
}

private fun cellView(e: CellEvidence, sample: Sample, cell: Int, page: Int): RouteView {
    val measured = e.sources
    val full = 127.5f / 22f
    val n = e.size
    val notes = mutableListOf<String>()
    val kind = when {
        measured.size > 1 -> "반복 위치 ${measured.size}곳 · 독립 잡음 가정"
        e.coherence.isNotEmpty() -> "면적 평균 · 주변 3×3 신뢰 가중"
        else -> "면적 평균"
    }
    notes.add("$kind · L0 ${e.width}×${e.height}")
    notes.add("반경 ${e.radius.fmt()} px · 추출 ${e.samplingUs.ms()} · 결합 ${e.associationUs.ms()}")
    notes.add("판독 ${e.verificationUs.ms()} · 블록 대조 ${e.checkUs.ms()}")
    val plot = if (page == 0) {
        val image = Photo(sample)
        val input = sample.meta.getJSONObject("input")
        val sx = input.getInt("width").toDouble() / e.width
        val sy = input.getInt("height").toDouble() / e.height
        fun at(x: Double, y: Double) = Point2D((x + .5) * sx - .5, (y + .5) * sy - .5)
        for (k in measured.indices) {
            val id = tint(k)
            val edge = intArrayOf(0, n-1, n*n-1, n*(n-1)).map { i ->
                val area = e.footprint(k, i)
                at(area.cx, area.cy)
            }
            for (side in 0..3) image.line(edge[side], edge[(side+1)%4], id)
            image.point(edge.first(), id)
            if (cell >= 0) {
                val box = e.footprint(k, cell)
                image.point(at(box.cx, box.cy), Color.YELLOW, 2.3f)
            }
        }
        notes.add("선은 바깥 표본의 중심을 연결합니다. 색 점은 각 격자의 첫 표본입니다.")
        image.finish()
    } else {
        val src = measured.getOrNull(page-1)
        val weights = page == measured.size + 2
        notes.add(when {
            weights -> "가중 전 계수 · 검정 0 ~ 흰색 1"
            src != null -> "결합 전 LLR · 격자 입력 순서"
            else -> "코덱 입력 LLR · 격자 입력 순서"
        })
        grid(n, cell) { i ->
            val v = when {
                weights -> e.coherence[i]
                src != null -> .5f + .5f * src.input[i] / full
                else -> .5f + .5f * e.combinedLlr(i) / (full * measured.size)
            }
            val level = (255 * v).toInt().coerceIn(0, 255)
            Color.rgb(level, level, level)
        }
    }
    for ((k, g) in measured.withIndex()) {
        val source = g.finderErrors?.joinToString("/")?.let { "파인더 오차 $it" } ?: "이동 추정"
        notes.add("#${k + 1} · 원점 ${g.origin.xy()} · $source")
        if (g.paritySupport.isNotEmpty()) {
            notes.add("기준 상관 ${g.correlation.fmt()} · 전체 ${g.streamSupport.fmt()} · 패리티 최저 ${g.paritySupport.minOrNull().fmt()}")
            if (page == k + 1) g.paritySupport.toList().chunked(4).forEachIndexed { b, supports ->
                notes.add(supports.mapIndexed { j, x -> "B${b * 4 + j} ${x.fmt()}" }.joinToString(" · "))
            }
        }
        if (cell >= 0) {
            val area = e.footprint(k, cell)
            notes.add("x ${area.left}…${area.right-1} · y ${area.top}…${area.bottom-1} · LLR ${g.input[cell].fmt()}")
        }
    }
    if (cell >= 0) {
        e.coherence.getOrNull(cell)?.let { notes.add("주변 계수 ${it.fmt()} · 제곱 적용") }
        notes.add("판독 LLR ${e.combinedLlr(cell).fmt()}")
    }
    if (measured.size > 1) notes.add("서로 다른 위치가 같은 내용을 담았다고 가정합니다. 블록 대조는 동일성을 증명하지 않습니다.")
    return RouteView(notes, plot)
}

private fun timeView(trace: RecoveryTrace, cell: Int): RouteView {
    val t = trace.temporal
    val plot = t?.let {
        grid(trace.size, cell) { i ->
            val source = it.source[i].toInt() and 255
            if (source in it.frames.indices) tint(source) else Color.DKGRAY
        }
    }
    return RouteView(buildList {
        add("프레임 사이 전달 · R4")
        trace.schedule.handoffs.forEach { h ->
            val offered = when {
                h.after.startsWith("kept-") -> "앞선 작업 유지 (${h.after.removePrefix("kept-")})"
                h.after == "none" -> "전달 제안 없음"
                else -> h.after
            }
            add("${h.before} → $offered · ${h.identity} · ${h.result} · ${h.durationUs.ms()}")
        }
        if (trace.schedule.handoffs.isEmpty()) add("기록된 전달 내역 없음")
        if (trace.schedule.omittedHandoffs > 0) add("미기록 ${trace.schedule.omittedHandoffs}건")
        if (t != null) {
            add("입력 격자 · 프레임별 출처 · 회색은 미사용")
            add("조건부 정보 이득 ${t.conditionalGain} · 남은 차원 ${t.remaining} · 겹침 ${t.overlap} · ${t.elapsedUs.ms()}")
            t.frames.forEachIndexed { i, f ->
                val count = t.source.count { it.toInt() and 255 == i }
                add("#${f.id} · 기하 ${f.geometry} · ${count}개")
            }
            if (cell >= 0) {
                val source = t.source[cell].toInt() and 255
                val f = t.frames.getOrNull(source)
                if (f != null && f.centers.size >= 2*cell+2) {
                    add("노랑 · #${f.id} 입력 (${f.centers[cell*2].fmt()}, ${f.centers[cell*2+1].fmt()}) px")
                } else add("선택 위치의 원본 프레임 표본 없음")
            }
        } else add("여러 프레임에서 가져온 채택 표본 기록 없음")
    }, plot)
}

/** Draw the saved CHART coefficients over the original input. Only the
 * colored marker taps are optical samples at this particular search step. */
private fun creaseView(trace: RecoveryTrace, sample: Sample, cell: Int, step: String): RouteView {
    val fit = requireNotNull(trace.crease)
    val n = trace.size
    val photo = Photo(sample)
    val map = when (step) {
        "초기 적합" -> fit.initial
        "파인더 후보" -> requireNotNull(fit.pins).proposed
        "내부 정합" -> fit.seed
        "정렬 무늬" -> fit.proposal
        else -> fit.fitted
    }
    val ink = Color.argb(174, 53, 232, 243)
    for (i in 0 until n*n) {
        val p = map.project(i % n + 0.5, i / n + 0.5, n) ?: continue
        photo.point(p, ink, 0.65f)
    }
    val notes = buildList {
        add("$step · ${map.lines.size}개 접힘선")
        add("청록 · 저장된 변환식으로 계산한 모듈 중심")
        if (step == "파인더 후보") {
            val p = requireNotNull(fit.pins)
            for (center in p.centers) photo.point(center, Color.MAGENTA, 2.5f)
            add("자홍 · 파인더 사각형의 대각선 교점")
            add("${p.comparedSteps}회 보정 뒤 비교 · " + if (p.selected) "파인더 후보 채택" else "초기 적합 유지")
            add("초기 ${p.originalScore.fmt()} · 후보 ${p.proposedScore.fmt()}")
        } else if (step == "정렬 무늬") {
            for (tap in fit.taps) photo.point(tap.sensor, Color.rgb(255, 120, 34), 1.55f)
            add("주황 · 후보 평가에 쓴 정렬 무늬 25점")
            add("후보 ${fit.trials}개 · 최종 ${fit.shortlist}개 중 ${fit.selectedIndex + 1}위")
            add("무늬 ${fit.targetScore.fmt()} · 결합 점수 ${fit.rankScore.fmt()}")
            add("관측 밝기 · 입력 격자 순서")
            fit.taps.chunked(5).forEach { row -> add(row.joinToString("   ") { it.luma.fmt() }) }
        } else if (step == "내부 정합") {
            add("위상 보정 ${fit.interiorSteps}회 · 점수 ${fit.seedScore.fmt()}")
            fit.siblingScore?.let { add("비교한 다른 주소의 점수 ${it.fmt()}") }
        } else if (step == "최종 좌표") {
            add("추가 보정 ${fit.finalSteps}회 · 실제 광학값은 표본 탭에서 확인")
        }
        if (cell in 0 until n*n) {
            val u = cell % n + 0.5
            val v = cell / n + 0.5
            map.project(u, v, n)?.let {
                photo.point(it, Color.YELLOW, 2.1f)
                add("노랑 · 선택한 중심 ${it.xy()} px")
            }
        }
    }
    return RouteView(notes, photo.finish())
}

private fun surfaceView(trace: RecoveryTrace, cell: Int): RouteView {
    val a = trace.surface
    val b = trace.facets
    val plot = b?.let {
        grid(trace.size, cell) { i ->
            when {
                (it.occluded.getOrNull(i)?.toInt() ?: 0) != 0 -> Color.BLACK
                it.seam[i].toInt() != 0 -> Color.WHITE
                else -> tint(it.ids[i].toInt() and 255)
            }
        }
    }
    return RouteView(buildList {
        if (b != null) {
            add("입력 격자 · 면 ${b.transforms.size}개 · 흰색 경계 · 검정 가림")
            if (cell in b.ids.indices) {
                val id = b.ids[cell].toInt() and 255
                add("노랑 · 면 $id · 경계 ${b.seam[cell]} · 가림 ${b.occluded.getOrNull(cell) ?: "미기록"}")
                b.transforms.getOrNull(id)?.toList()?.chunked(3)?.forEach { row ->
                    add(row.joinToString("    ") { it.fmt() })
                }
            }
        } else add("채택된 면 지도 없음")
        if (a != null) {
            trace.crease?.let { c ->
                add("고정 접힘선 관측 랭크 ${c.rank}/${c.degrees} · 순환 제약 랭크 ${c.closureRank}")
                add("적합 ${c.fitUs.ms()} · 후보 탐색 ${c.searchUs.ms()} · 최종 보정 ${c.refineUs.ms()}")
                add("주소 " + if (c.transferred) "동일 검출점에서 트리로 이전" else "현재 관측 유지")
            }
            add("공유 교차점 ${a.incidence.size}개 · 좌표 변경 최대 ${a.maxIncidenceChange.fmt()}")
            add("스케일 잔차 ${a.logScaleDefect.fmt()} · 순환 잔차 ${a.closureDefect.fmt()}")
            add("조건수 최대 ${a.maxCondition.fmt()} · 상대 잔차 최대 ${a.maxRelativeDefect.fmt()}")
            add("적합 RMS ${a.initialRms.fmt()} → ${a.fittedRms.fmt()} · 내부 반복 ${a.innerIterations}")
            add("코너 ${a.cornerSteps} · 위상 ${a.phaseSteps} · 무효 셀 ${a.invalidCells}")
            add("가림 ${a.invisible} · 겹침 소거 ${if (a.overlapErased) "적용" else "미적용"}")
        } else add("표면 적합 내역 없음")
    }, plot)
}

private fun exposureView(trace: RecoveryTrace, sample: Sample): RouteView {
    val e = trace.exposure ?: return RouteView(listOf("이동 보정 영상 미기록"))
    val input = sample.meta.getJSONObject("input")
    val rotation = input.getInt("rotationDegrees")
    val before = if (e.reduced.isEmpty()) File(sample.dir, "input.gray8").readBytes() else e.reduced
    val b = grayBitmap(e.plane, e.width, e.height, 0, 1200).copy(Bitmap.Config.ARGB_8888, true)
    val canvas = Canvas(b)
    val pen = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = Color.YELLOW
        strokeWidth = maxOf(b.width, b.height) / 440f
    }
    val x = b.width.toFloat() / e.width
    val y = b.height.toFloat() / e.height
    canvas.drawRect(e.column*x, e.row*y, (e.column+e.window)*x, (e.row+e.window)*y, pen)
    val plot = if (rotation == 0) b else Bitmap.createBitmap(b, 0, 0, b.width, b.height,
        Matrix().apply { postRotate(rotation.toFloat()) }, false)
    val notes = buildList {
        add(if (e.accepted) "채택 · 판독에 쓴 노출 보정 영상" else "미채택 · 별도 관측에 쓴 노출 보정 영상")
        add("L0 ${e.width} × ${e.height} · 노랑 ${e.window} × ${e.window} 추정 영역")
        add("입력 축 변위 ±${e.motion.xy()} px · 방향 부호 미정")
        add("피크 ${e.peak.fmt()} · 역상관 ${e.correlation.fmt()} · 진폭 초과 ${(100 * e.violations).fmt()}%")
        add("대칭 ${e.taps.size}쌍 · 가장자리 ${e.marginX}, ${e.marginY} px 원본 유지")
        add("축소 고리 ${e.coarse}개 · 원본 크기 " + (e.native?.let { "${it}개" } ?: "미실행"))
        add("추정 ${e.estimateUs.ms()} · 보정 ${e.inverseUs.ms()}")
        add("축소 탐색 ${e.coarseUs.ms()} · 원본 크기 ${e.nativeUs.ms()} · 검증 ${e.readUs.ms()}")
        val cx = e.column + e.window/2
        val cy = e.row + e.window/2
        if (before.size == e.plane.size) {
            val stored = e.plane[cy * e.width + cx].toInt() and 255
            val recomputed = e.recomputeAt(before, cx, cy)
            add("추정 영역 중심 ($cx, $cy) · 저장 $stored · 계수로 재계산 $recomputed")
        }
    }
    return RouteView(notes, plot)
}

/** Only receipt values are displayed. The transfer is never fitted on the viewer. */
private fun transferView(trace: RecoveryTrace, cell: Int, page: Int): RouteView {
    val t = requireNotNull(trace.transfer)
    val a = requireNotNull(trace.aperture)
    val n = trace.size
    val fitted = t.pilots.toHashSet()
    val plot = grid(n, cell) { i ->
        val y = when (page) {
            0 -> (t.restored[i] + 1f) * 127.5f
            in 1..2 -> a.luma[i]
            else -> t.taps[9*i + page-3]
        }.coerceIn(0f, 255f).toInt()
        if (page == 2 && i in fitted) Color.CYAN else Color.rgb(y, y, y)
    }
    return RouteView(buildList {
        add(when (page) {
            0 -> "복원 명암 · −1 검정 / +1 흰색 · LLR 변환 전"
            1 -> "표본 평균 · 각 칸에서 측정한 9점의 산술평균"
            2 -> "하늘색 · 광학 계수 추정에 쓴 고정 무늬 ${t.pilots.size}칸"
            else -> "표본 ${page-2} · 왼쪽 위부터 가로로 세 점씩"
        })
        val model = if (t.sigma == null) "방향성" else "가우스 · σ ${t.sigma.fmt()}칸"
        add("$model · ${t.side} × ${t.side} · 기준 밝기 ${t.pedestal.fmt()}")
        add("고정 무늬 적합 RMS ${t.fitRms.fmt()} · 감쇠 ${t.damping}")
        add("켤레기울기 ${t.iterations}회 · 상대 잔차 ${String.format(Locale.ROOT, "%.2g", t.residual)}")
        if (cell in t.restored.indices) {
            add("(${cell%n}, ${cell/n}) · 평균 ${a.luma[cell].fmt()} · 복원 ${t.restored[cell].fmt()}")
            t.measured(cell).asList().chunked(3).forEach { row ->
                add(row.joinToString("   ") { it.fmt() })
            }
            val tap = if (page >= 3) page-3 else 4
            add("표본 ${tap+1}에 기여하는 이웃 칸의 가중치")
            for (row in 0 until t.side) {
                add((0 until t.side).joinToString("   ") { col -> t.weights[9*(row*t.side+col)+tap].fmt() })
            }
        } else add("LLR에서 칸을 선택하면 판독에 쓴 9개 밝기와 광학 계수를 표시합니다.")
    }, plot)
}


private fun apertureView(trace: RecoveryTrace, sample: Sample, run: JSONObject, live: Boolean, cell: Int): RouteView {
    val a = trace.aperture ?: return RouteView(listOf("채택된 9점 표본 기록 없음"))
    val n = trace.size
    val admitted = a.admitted.toHashSet()
    val changed = a.changed.toHashSet()
    val erased = a.filled
    val green = Color.rgb(0, 233, 132)
    val exchange = trace.visibility?.exchange
    val tightened = exchange?.samples.orEmpty().filter { it.replacement != null }.map { it.module }.toHashSet()
    val second = exchange?.samples?.firstOrNull { it.module == cell }
    val outer = exchange?.positions(a, cell).orEmpty()
    val violet = Color.rgb(165, 118, 255)
    val dir = if (live) "live" else run.optString("traceDirectory").also {
        require(it.matches(Regex("trace[-a-zA-Z0-9]*")))
    }
    val input = sample.meta.getJSONObject("input")
    val plane = a.source
    val exposure = trace.exposure?.takeIf { it.accepted && plane != null }
    val inverted = plane != null && trace.searchWindow?.inverted == true
    val label = when {
        inverted -> "반전 L0 영상"
        plane == null -> "정류 영상"
        exposure != null -> "노출 보정 L0 영상"
        else -> "직접 읽은 L0 영상"
    }
    val file = if (plane == null) File(File(sample.dir, dir), "rectified.gray8") else File(sample.dir, "input.gray8")
    val w = plane?.width ?: run.optInt("rectifiedSize")
    val h = plane?.height ?: w
    val recorded = if (exposure != null) exposure.width == w && exposure.height == h else
        w in 1..8192 && h in 1..8192 && file.isFile && file.length() == w.toLong()*h &&
            (plane == null || (input.getInt("width") == w && input.getInt("height") == h))
    val center = if (cell in a.centers.indices) a.measuredCenter(cell) else null
    val taps = if (center == null) emptyList() else a.samples(cell)
    val notes = buildList {
        val model = a.response
        val route = if (model != null) "고정 좌표" else "경계 재관측"
        add(route + if (a.costs.isNotEmpty()) " · 순위 기반 부호 복원" else " · 일반 복호")
        trace.orderedFormat?.let { f ->
            val s = f.support
            add("포맷 차이 ${s.first} / ${s.second}칸 · 검증 비용 ${s.reserveBits}비트")
            add("포맷 소거 ${f.firstErased.countOneBits()} / ${f.secondErased.countOneBits()}칸 · 기준 사본 0x${f.anchor.toString(16)}")
        }
        a.phase?.let { phase ->
            add("흑백 경계 ${phase.boundaries}개 · 수직 오차 RMS ${phase.initialRms.fmt()} → ${phase.finalRms.fmt()}칸")
            add("위치 보정 ${a.phaseUs?.ms()} · 조건수 ${phase.condition.fmt()}")
        }
        model?.let { r ->
            val name = when (r.model) {
                "radial-transfer" -> "가우스 광학 복원"
                "directed-transfer" -> "방향성 광학 복원"
                "local-mean" -> "주변 밝기 보정"
                "dark-rail" -> "암부 포화"
                "light-rail" -> "반사광 포화"
                "dark-screen" -> "어두운 가림 · 표본별 가시성"
                "light-screen" -> "밝은 가림 · 표본별 가시성"
                "dark-cover" -> "어두운 가림"
                "light-cover" -> "밝은 가림"
                else -> "국소 명암 범위"
            }
            add("$name · 밝기 P15 ${r.low.fmt()} · P85 ${r.high.fmt()}")
            r.format?.let { add("포맷 차이 ${it.first} / ${it.second}칸 · 검증 비용 ${it.reserveBits}비트") }
            trace.rail?.let { v ->
                add("포맷 소거 ${v.firstCount} / ${v.secondCount}칸 · 기준 사본 0x${v.anchor.toString(16)}")
                add("대비 기준 ${v.scale.fmt()} · 2차 차분 분산 ${v.variance.fmt()}")
                if (cell in v.energy.indices) {
                    add("명암·기울기 ${v.energy[cell].fmt()} · 임계값 ${v.threshold[cell].fmt()}")
                    add("9점 실측 " + v.measured(cell).joinToString("  ") { it.fmt() })
                }
            }
            if (r.model == "local-mean") r.residual.getOrNull(cell)?.let { bg ->
                add("주변 밝기 ${bg.fmt()} · 차이 ${(a.luma[cell]-bg).fmt()}")
            }
            r.tails.getOrNull(cell)?.let { (lo, hi) ->
                add("9점 중 두 번째 ${lo.fmt()} · 여덟 번째 ${hi.fmt()} · 회귀 잔차 ${r.residual[cell].fmt()}")
            }
        }
        trace.visibility?.let { v ->
            add("포맷 소거 ${v.erasedFirst.countOneBits()} / ${v.erasedSecond.countOneBits()}칸 · 기준 0x${v.anchor.toString(16)}")
            if (cell in v.support.indices) {
                add("반대색이 선명한 이웃 ${v.support[cell]}칸 · 주변 밝기 잔차 점수 ${v.discrepancy[cell].fmt()}")
                add("9점 실측 " + v.measured(cell).joinToString("  ") { it.fmt() })
            }
            for (x in v.exceptions) {
                val thin = a.thresholds[x.block].toInt() and 255
                add("블록 ${x.block} · 범위 밖 정정 1칸 (#${x.module}) · 한계 ${x.wide} → $thin")
                add("추가 후보 ${x.alternatives}개 · 비용 ${x.reserveBits}비트")
            }
            v.exchange?.let { e ->
                add("재측정 ${e.samples.size}칸 · 초록은 관측 부호가 바뀐 ${e.changedSigns}칸 · ${e.samplingUs.ms()}")
                add("다시 푼 블록 ${e.dirtyBlocks}/${a.thresholds.size} · 바뀐 심볼 ${e.changedSymbols} · 소거 기저 재계산 ${e.rebuiltBases}")
                for (c in e.conflicts) {
                    val w = c.witness.sumOf { (it.toInt() and 255).countOneBits() }
                    add("블록 ${c.block} · 비용 ${c.prefix}까지 모순 · 검사식 ${w}개 결합")
                    add("범위 내 ${c.candidates.size}칸 재측정 · 범위 밖 관련 ${c.outside.size}칸")
                    if (cell in c.outside) add("선택한 칸은 최초 모순 검사식에 참여")
                }
                second?.let { obs ->
                    add("추가 8점 " + obs.taps.joinToString("  ") { it.fmt() })
                    val value = obs.replacement
                    add(if (value == null) "재측정 후 LLR 유지 ${obs.previous.fmt()}"
                        else "재측정 LLR ${obs.previous.fmt()} → ${value.fmt()} · 원래 비용 ${obs.cost}")
                }
            }
        }

        add("측정 ${a.samplingUs.ms()} · 밝기 계산 ${a.regressionUs.ms()} · 검증 ${a.verificationUs.ms()}")
        if (a.costs.isNotEmpty()) {
            add("하늘색 · 변경 허용 ${admitted.size}칸  /  주황 · RS가 바꾼 ${changed.size}칸")
            if (erased.isNotEmpty()) add("보라 · 관측을 보류해 RS로 채운 ${erased.size}칸")
            add("블록별 비용 한계 " + a.thresholds.take(8).joinToString(" · ") { (it.toInt() and 255).toString() } +
                if (a.thresholds.size > 8) " 외 ${a.thresholds.size-8}개" else "")
        }
        if (center != null) {
            add("선택한 표본 · $label 좌표 ${center.xy()} px · 9점 평균 ${a.luma[cell].fmt()}")
            if (a.costs.isNotEmpty()) {
                val cost = a.costs[cell].toInt() and 255
                val label = when {
                    cell in erased -> if (erased.getValue(cell)) "소거 · 검정으로 복원" else "소거 · 흰색으로 복원"
                    cell in changed -> "정정됨"
                    cell in admitted -> "허용 범위 내 유지"
                    cell in tightened -> "재측정 부호를 사용 · RS 변경 제외"
                    cost == 255 -> "순위에서 제외"
                    else -> "허용 범위 밖"
                }
                add(if (cell in erased || cost == 255) label else "$label · 비용 $cost · 작을수록 우선")
            }
        }
        if (!recorded) add("해당 $label 미저장 · 기록한 9점 평균으로 표시")
        else if (center != null) add("노랑 · 실제 3 × 3 표본 · 차트 간격 ${a.radius.fmt()} px")
        else add("$label 위 판독 중심 · LLR에서 칸을 선택하면 해당 위치를 확대합니다.")
        if (recorded && outer.isNotEmpty()) add("초록 외곽 8점 · 실제로 추가 측정한 위치")
    }
    val orange = Color.rgb(255, 94, 20)
    if (!recorded) return RouteView(notes, grid(n, cell) { i ->
        val y = a.luma[i].toInt().coerceIn(0, 255)
        when (i) {
            in tightened -> green
            in erased -> violet
            in changed -> orange
            in admitted -> Color.CYAN
            else -> Color.rgb(y, y, y)
        }
    })
    val bytes = exposure?.plane ?: file.readBytes().also { pixels ->
        // The file is the recorded input. Reconstruct the pointwise
        // complement only at equal resolution and only for a direct read.
        if (inverted) for (i in pixels.indices) pixels[i] = pixels[i].toInt().inv().toByte()
    }
    require(bytes.size == w*h)
    val span = if (center == null) 0 else (taps.maxOf {
        kotlin.math.hypot(it.x - center.x, it.y - center.y)
    } * 23).toInt().coerceIn(1, minOf(w, h))
    val cw = if (center == null) w else span
    val ch = if (center == null) h else span
    val x0 = ((center?.x ?: 0.0) - cw*.5).toInt().coerceIn(0, w - cw)
    val y0 = ((center?.y ?: 0.0) - ch*.5).toInt().coerceIn(0, h - ch)
    val crop = if (center == null) bytes else ByteArray(cw * ch).apply {
        for (j in 0 until ch) bytes.copyInto(this, j*cw, (y0+j)*w+x0, (y0+j)*w+x0+cw)
    }
    val source = grayBitmap(crop, cw, ch, 0, 1200)
    val plot = Bitmap.createBitmap(maxOf(1, 900*cw/maxOf(cw,ch)), maxOf(1, 900*ch/maxOf(cw,ch)), Bitmap.Config.ARGB_8888)
    val canvas = Canvas(plot)
    canvas.drawBitmap(source, null, android.graphics.Rect(0, 0, plot.width, plot.height), null)
    val pen = Paint(Paint.ANTI_ALIAS_FLAG)
    fun dot(x: Double, y: Double, color: Int, radius: Float) {
        val u = ((x - x0 + .5) * plot.width / cw).toFloat()
        val v = ((y - y0 + .5) * plot.height / ch).toFloat()
        pen.color = Color.BLACK
        canvas.drawCircle(u, v, radius + 1f, pen)
        pen.color = color
        canvas.drawCircle(u, v, radius, pen)
    }
    for (i in a.centers.indices) {
        if (i == cell) continue
        val p = a.measuredCenter(i)
        when (i) {
            in tightened -> dot(p.x, p.y, green, 7f)
            in erased -> dot(p.x, p.y, violet, 7f)
            in changed -> dot(p.x, p.y, orange, 7f)
            in admitted -> dot(p.x, p.y, Color.CYAN, 5f)
            else -> dot(p.x, p.y, Color.LTGRAY, 1.7f)
        }
    }
    for (tap in outer) dot(tap.x, tap.y, green, 4f)
    for (tap in taps) dot(tap.x, tap.y, Color.YELLOW, 5f)
    return RouteView(notes, plot)
}


private fun patternView(trace: RecoveryTrace, sample: Sample, index: Int): RouteView {
    val p = requireNotNull(trace.patternTrials?.get(index))
    val d = trace.schedule.decisions[index]
    val image by lazy { Photo(sample) }
    val notes = buildList {
        add("#${index+1} · ${d.view} · ${p.size} × ${p.size} · " + when (p.outcome) {
            "accepted" -> "검증 통과"
            "no-hit" -> "미판독"
            "alias" -> "같은 후보"
            "no-alignment" -> "정렬 무늬 미관측"
            "thin", "filtered" -> "대응점 부족"
            "no-edge" -> "연결 없음"
            else -> "중단 · ${p.outcome}"
        })
        add("고정 무늬 일치도  ${p.before.fmt()} → ${p.after.fmt()}")
        add("제약 ${p.constrained}/${d.vertices} · 주소 변경 ${p.moved} · 유지 ${p.retained}")
        add("간선 ${p.edges} → ${p.reduced} · 묶음 ${p.groups}")
        add("관측 ${p.observeUs.ms()} · 연결 ${p.graphUs.ms()} · 추정 ${p.fitUs.ms()}")
        add("표본 ${p.sampleUs.ms()} · 검증 ${p.verifyUs.ms()}")
        if (p.patterns.isEmpty()) add("완료된 무늬 관측 없음")
        else add("노랑 파인더 · 하늘색 정렬 · 선은 국소 격자 한 칸")
        for (a in p.patterns) {
            val color = if (a.width == 7) Color.YELLOW else Color.CYAN
            val c = a.center
            for (axis in listOf(a.basis.map(1.0, 0.0), a.basis.map(0.0, 1.0))) {
                image.line(c, Point2D(c.x + axis.x, c.y + axis.y), color)
            }
            image.point(c, color, 2.1f)
            add("${a.width} × ${a.width} · 모듈 ${a.address.xy()} · 화소 ${c.xy()}")
            add("지지 ${a.votes} · 최대 응답 ${a.peak.fmt()}")
        }
    }
    return RouteView(notes, if (p.patterns.isEmpty()) null else image.finish())
}

private fun edgeView(trace: RecoveryTrace, sample: Sample, run: JSONObject, rawCell: Int, live: Boolean): RouteView {
    val fit = requireNotNull(trace.edgeFit)
    val centers = storedCenters(sample, run, live)
        ?: return RouteView(listOf("최종 판독점 미기록 · 좌표 비교 불가"))
    require(centers.size == 2 * fit.initialCenters.size)
    val photo = Photo(sample)
    val input = sample.meta.getJSONObject("input")
    val w = input.getDouble("width")
    val h = input.getDouble("height")
    fun inside(p: Point2D) = p.x in 0.0..w && p.y in 0.0..h
    // Initial samples follow the detector. The saved final array follows
    // decoded module order. Transposition is its own inverse.
    val transposed = run.optBoolean("transposed")
    fun final(i: Int): Point2D {
        val j = 2 * trace.inputIndex(i, transposed)
        return Point2D(centers[j].toDouble(), centers[j + 1].toDouble())
    }
    val orange = Color.rgb(255, 110, 20)
    var maxShift = 0.0
    fit.initialCenters.forEachIndexed { i, a ->
        val b = final(i)
        val d = kotlin.math.hypot(b.x - a.x, b.y - a.y)
        maxShift = maxOf(maxShift, d)
        if (inside(a) && inside(b) && d >= 1.0) {
            photo.line(a, b, Color.argb(95, 255, 255, 255))
            photo.point(a, orange, .65f)
        }
        if (inside(b)) photo.point(b, Color.CYAN, .55f)
    }
    val notes = buildList {
        add("주황 · 1px 이상 이동한 첫 표본   청록 · 최종 판독점")
        add("${fit.sourceChannel} · ${fit.sourceSampling} · 지지 ${fit.support}칸")
        add("경계 ${fit.edges}개 · ${fit.steps}회 보정 · 최대 이동 ${maxShift.fmt()}px")
        add("코드와 표본의 불일치 ${fit.before} → ${fit.after}칸 · 같은 코드워드 재확인")
        if (trace.addresses != null) add("주소 탭의 보간 근거는 보정 전 표본에 해당합니다.")
        fit.initialCenters.getOrNull(rawCell)?.let { a ->
            val b = final(rawCell)
            if (inside(a) && inside(b)) photo.line(a, b, Color.YELLOW)
            if (inside(a)) photo.point(a, orange, 3f)
            if (inside(b)) photo.point(b, Color.CYAN, 2f)
            add("선택한 칸 · ${a.xy()} → ${b.xy()}")
            val logical = trace.inputIndex(rawCell, transposed)
            val after = storedLlr(sample, run, live)?.getOrNull(logical)?.fmt() ?: "미기록"
            add("LLR · ${fit.initialLlr[rawCell].fmt()} → $after")
        }
    }
    return RouteView(notes, photo.finish())
}

private fun routeView(trace: RecoveryTrace, layer: Layer, sample: Sample, run: JSONObject, failed: FailedRead?, rawCell: Int, live: Boolean): RouteView {
    when (layer) {
        Layer.COST -> return RouteView(scheduleNotes(trace))
        Layer.EDGE -> return edgeView(trace, sample, run, rawCell, live)
        Layer.EXPOSURE -> return exposureView(trace, sample)
        Layer.SURFACE -> return surfaceView(trace, rawCell)
        Layer.APERTURE -> return apertureView(trace, sample, run, live, rawCell)
        Layer.TIME -> return timeView(trace, rawCell)
        else -> Unit
    }
    val n = failed?.size ?: trace.size
    val index = mutableListOf<String>()
    if (failed != null) {
        index.add("미판독 시도 · $n × $n · " + if (failed.limitedOnReturn) "중단 시점" else "성공 없음")
    }
    val image by lazy { Photo(sample) }
    var visible = false
    when (layer) {
        Layer.POSE -> {
            trace.searchWindow?.let { w ->
                image.window(w)
                visible = true
                val method = when {
                    w.carrier != null -> "격자 위상"
                    w.inverted -> "반전"
                    else -> "원극성"
                }
                index.add("주황 · L0 탐색 창 (${w.left}, ${w.top}) · ${w.width} × ${w.height} / ${w.planeWidth} × ${w.planeHeight}")
                index.add("검출 1/${w.stride} · $method" + if (w.closed) " · 닫힘 연산" else "")
                w.carrier?.let { c ->
                    index.add("128점 FFT (${c.k}, ${c.l}) · 강도 ${c.concentration.fmt()} · ${c.attempts}번째 시도")
                    index.add("위상 표본 ${c.patches}곳 · ${c.passes}회 적합 · 원점 (${c.originU}, ${c.originV}) · u축 (${c.du}, ${c.dv})")
                    index.add("FFT ${c.fftUs.ms()} · 채택 후보의 위상 ${c.patchesUs.ms()} · 적합 ${c.solveUs.ms()} · 탐색과 검증 ${c.scanUs.ms()}")
                }
            }
            trace.boundary?.let { b ->
                image.boundary(b)
                visible = true
                val target = if (b.quiet == 0) "잉크" else "밝은 바탕 · 여백 ${b.quiet}칸"
                index.add("주황 · $target · 측정 각도 ${Math.toDegrees(b.angle).fmt()}°")
                index.add("탐색 ${b.search.joinToString(" ")} · 에너지 참여율 ${(b.participation*100).fmt()}%")
                index.add("주소 후보 ${b.trials}개 · 시작 모서리 ${b.rotation+1} · 정합 ${b.addressScore.fmt()}")
                val perStep = if (n == 21) 3 else 4
                index.add("자홍 · 대칭 중심 ${b.controls.size/perStep}회 보정" +
                    if (b.edgeRefined) " · 경계 법선으로 추가 보정" else "")
                if (perStep == 4) index.add("우하단 정렬 중심 · 검출면 ${b.controls.last().pixel.xy()}")
                index.add("외곽 ${b.boundaryUs.ms()} · 주소 ${b.addressUs.ms()} · 위치 ${b.controlsUs.ms()} · 확인 ${b.verificationUs.ms()}")
            }
            val pose = trace.pose
            val alignment = run.optJSONArray("alignment")
            val roles = listOf("TL", "TR", "BL")
            index.add("채택 포즈 · 입력 기준 · 노랑 파인더 · 하늘색 관측 고리")
            val path = run.optJSONArray("symbols")?.optJSONObject(0)?.optString("channel")
            val base = path?.removePrefix("motion-")
            val pair = base == "two-finder-reobserved" || base == "two-finder-phase"
            pose?.seeds?.forEach {
                val f = it.observation
                val peak = pair && f.corners.isEmpty()
                val label = when {
                    trace.boundary != null -> "최종 사영 중심 · 고리 상관"
                    trace.searchWindow?.carrier != null -> "격자 고리 상관"
                    peak -> "고리 상관 · 거리 감점 포함"
                    f.corners.isEmpty() -> "중심 후보"
                    else -> "외곽 관측"
                }
                image.point(f.center, if (peak) Color.GREEN else Color.YELLOW, 2.4f)
                visible = true
                index.add("${roles.getOrNull(it.role)}  ${f.center.xy()}  $label  ${f.score.fmt()}")
                if (peak) index.add("녹색 · 두 파인더로 재탐색한 위치 · 최종 사영 보정 전")
            }
            pose?.rings?.forEach { ring ->
                ring.corners.forEach { image.point(it, Color.CYAN) }
                if (ring.corners.isNotEmpty()) visible = true
            }
            if (pose?.seeds.isNullOrEmpty()) index.add("채택 파인더 기록 없음")
            if (alignment != null) {
                val xy = Point2D(alignment.getDouble(0), alignment.getDouble(1))
                image.point(xy, Color.MAGENTA, 2.5f)
                index.add("자홍 · 정렬 관측 ${xy.xy()}")
                visible = true
            } else index.add("기록된 정렬 관측 없음")
            run.optJSONArray("homography")?.let { h ->
                index.add(if (run.optInt("rectifiedSize") > 0) "정류에 사용된 H" else "사영 행렬 H · 정류 영상 미기록")
                for (i in 0..2) index.add((0..2).joinToString("    ") { h.getDouble(it+3*i).fmt() })
            }
        }
        Layer.ADDRESS -> {
            if (failed == null && trace.edgeFit != null) index.add("경계 보정 전 첫 표본의 주소")
            val a = failed?.input ?: trace.addresses
            if (a == null) return RouteView(index + "기록된 격자 주소 없음")
            val metric = if (failed == null) trace.metric else {
                val attempt = trace.schedule.decisions.indexOfFirst { it.failedRead === failed }
                trace.metrics?.getOrNull(attempt)?.failed
            }
            val stencil = a.stencils.getOrNull(rawCell)
            val chosen = stencil?.toSet().orEmpty()
            val involved = mutableListOf<AssignedCorner>()
            for (v in a.corners) {
                val use = v.u in 0..n && v.v in 0..n
                image.point(v.source, if (use) tint(v.component) else Color.GRAY, .94f)
                visible = true
                if (use && v.v*(n+1)+v.u in chosen) involved.add(v)
            }
            if (metric != null) {
                val origin = if (metric.inherited) "앞 프레임의 기하" else "이 프레임의 기하"
                val sites = metric.sites
                fun frame(m: dev.qristal.android.LocalFrame) =
                    "[${m.a.fmt()}, ${m.b.fmt()} / ${m.c.fmt()}, ${m.d.fmt()}]"
                metric.frames?.let { f ->
                    val method = if (f.method == "phase") "위상 2회" else "각도 → 위상"
                    index.add("$method · 파인더 기저(px) ${frame(f.basis)}")
                }
                if (sites.isEmpty()) {
                    index.add("$origin · 위상 관측 사용 · 이동 전 좌표 미기록")
                } else {
                    index.add("$origin · 위상 U ${sites.count { it.u != null }} · V ${sites.count { it.v != null }} / ${sites.size}")
                    // A failed trial has no winner cell. Its addresses remain
                    // selectable by provenance without borrowing the winner's grid.
                    val focus = if (rawCell >= 0) involved else a.corners.take(3)
                    if (focus.isNotEmpty()) index.add("하늘색 원 관측 → 노랑 사용점 · 위상(주기) / 집중도 R²")
                    fun phase(axis: PhaseAxis?) = axis?.let { "${it.phase.fmt()} / ${it.concentrationSquared.fmt()}" } ?: "미관측"
                    for (v in focus.take(8)) {
                        val p = sites[v.vertex]
                        image.line(p.before, p.after, Color.WHITE)
                        image.point(p.before, Color.CYAN, 2.6f)
                        image.point(p.after, Color.YELLOW, 1.6f)
                        index.add("#${v.vertex}  ${p.before.xy()} → ${p.after.xy()}")
                        index.add("U ${phase(p.u)}  ·  V ${phase(p.v)}")
                        metric.frames?.sites?.get(v.vertex)?.let { f ->
                            index.add("첫 추정 ${frame(f.pilot)}")
                            index.add("이웃 기준 ${frame(f.prior)}")
                            index.add("간선 계산 ${frame(f.fitted)}")
                        }
                    }
                }
            } else {
                involved.forEach { image.point(it.source, Color.YELLOW, 2.3f) }
            }
            val origin = when {
                failed == null && trace.crease?.transferred == true -> "대응점으로 이전한 원점"
                a.anchorFrame -> "기준 원점"
                else -> "투표 원점"
            }
            index.add("$origin · ${a.corners.size}개 · 색별 연결 성분 · 회색 범위 밖")
            index.add("기준 ${a.anchorScore.fmt()} · 투표 ${a.voteScore.fmt()} · 공통 검사 ${a.commonTests}개")
            index.add("비교 ${a.comparisonUs.ms()} · 읽기 ${a.readUs.ms()} · 검증 ${a.verifyUs.ms()}")
            if (a.interrupted) index.add("시간 또는 탐색 상한에 도달")
            a.registration?.let { r ->
                index.add("등록 ${r.fromSize} → ${r.size} · ¼회전 × ${r.turns} · 시작 (${r.startU}, ${r.startV})")
                index.add("예측 ${r.predicted.fmt()} · 재측정 ${r.measured.fmt()} · ${if (r.reused) "재사용" else "미사용"}")
            }
            if (stencil != null) {
                index.add("노랑 · 보간 주소 " + if (stencil.isEmpty()) "없음" else
                    stencil.joinToString("  ") { "(${it%(n+1)}, ${it/(n+1)})" })
                involved.take(8).forEach { index.add("정점 ${it.vertex} · ${it.u}, ${it.v}  →  ${it.source.xy()}") }
            } else if (failed == null) index.add("LLR에서 셀을 선택하면 해당 보간 주소를 표시합니다.")
            a.shifts.take(12).forEach { index.add("성분 ${it.component} · 이동 (${it.u}, ${it.v}) · 지지 ${it.support}") }
            if (a.shifts.size > 12) index.add("외 ${a.shifts.size-12}개 성분")
        }
        Layer.PROBE -> {
            val r = failed?.revision ?: trace.revision
            if (r == null) return RouteView(index + "해당 경로에 기록된 재관측 없음")
            index.add("마스크 ${r.mask} · 충돌 ${r.beforeConflicts} → ${r.afterConflicts} · ${r.elapsedUs.ms()}")
            if (failed == null && !r.sameAsWinner) index.add("재관측 당시 가정과 최종 형식이 다릅니다.")
            index.add("LLR ${r.affectedLlr}/${r.total} · 부호 변화 ${r.changedSigns} · 이동 ${r.moved} · 블록 ${r.updatedBlocks}")
            index.add("잔여 차원 ${r.beforeNullity ?: "미산출"} → ${r.afterNullity ?: "미산출"} · 기저 재구성 ${r.rebuiltBases}")
            if (r.levelsChanged || r.layoutRebuilt) index.add("${if (r.levelsChanged) "전역 명암 변경" else ""} ${if (r.layoutRebuilt) "배치 재구성" else ""}")
            r.alignment?.let {
                image.point(it.xy, Color.MAGENTA, 3.8f)
                visible = true
                index.add("자홍 · 정렬 재탐색 ${it.xy.xy()} · 응답 ${it.response.fmt()} · 범위 ${it.span}")
            }
            val support = r.rows.flatMap { it.support }.map { it.module }.toSet()
            r.sites.forEach { s ->
                if (s.moved) {
                    image.line(s.beforeXY, s.afterXY, Color.WHITE)
                    image.point(s.beforeXY, Color.CYAN, 1.1f)
                }
                image.point(s.afterXY, if (s.module in support) Color.rgb(255, 97, 36) else Color.GREEN, .85f)
                visible = true
            }
            index.add("하늘색 이동 전 · 주황 증인 지지 · 초록 기타 기록점")
            val site = r.sites.firstOrNull { it.module == rawCell }
                ?: if (rawCell < 0) r.sites.firstOrNull { it.moved } ?: r.sites.firstOrNull() else null
            if (site != null) {
                image.point(site.afterXY, Color.YELLOW, 2.6f)
                index.add("노랑 · 입력 ${site.module / n + 1}행 ${site.module % n + 1}열 · LLR ${site.beforeLlr.fmt()} → ${site.afterLlr.fmt()}")
                index.add("${site.beforeXY.xy()} → ${site.afterXY.xy()}")
                site.beforeSupport?.let { index.add("이전 표본 ${it.first.xy()} · ${it.second.xy()}") }
                site.afterSupport?.let { index.add("다음 표본 ${it.first.xy()} · ${it.second.xy()}") }
            } else if (rawCell >= 0) index.add("선택한 셀의 재관측 기록 없음")
            index.add("모순 증인 ${r.rows.size}개 · 독립 관측 ${r.independentProbes.size}개")
            r.rows.take(8).forEach { row ->
                val local = site?.let { s -> row.support.firstOrNull { it.module == s.module } }
                index.add("블록 ${row.block} · λᵀs = ${if (row.oddPairing()) "1" else "0"} · 지지 ${row.support.size}비트" +
                    (local?.let { " · 심볼 ${it.symbol} · 비트 ${it.streamBit}" } ?: ""))
            }
            if (r.rows.size > 8) index.add("외 ${r.rows.size-8}개 증인")
        }
        else -> error("Unreachable layer")
    }
    return RouteView(index, if (visible) image.finish() else null)
}
