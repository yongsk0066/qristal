package dev.qristal.field

import android.app.Application
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.ImageProxy
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import dev.qristal.android.DecodeOptions
import dev.qristal.android.QristalEngine
import org.json.JSONObject
import java.io.File
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

internal data class Live(val frame: Frame, val encounter: Encounter)

internal class FieldModel(app: Application) : AndroidViewModel(app) {
    private val environment = CaptureEnvironment(app)
    fun refreshLocation() = environment.refreshLocation()
    val analyzer = Executors.newSingleThreadExecutor()
    private val disk = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private val records = Records(File(app.filesDir, "samples"))
    private val session = UUID.randomUUID().toString()
    private fun newEngine() = QristalEngine(
        policy = dev.qristal.android.ObservationPolicy.valueOf(BuildConfig.OBSERVATION),
    )
    // The analyzer is the sole owner of the native temporal state.
    private var analyzerEngine: QristalEngine? = null
    private var activeLensEpoch = -1
    @Volatile var requestedZoom = 1f
        private set
    @Volatile private var lensEpoch = 0
    @Volatile private var changingLens = false

    fun beginZoom(value: Float): Int {
        changingLens = true
        requestedZoom = value
        newest.set(null)
        live = null
        return ++lensEpoch
    }

    fun endZoom(ticket: Int, applied: Float, ok: Boolean): Boolean {
        if (ticket != lensEpoch) return false
        requestedZoom = applied
        changingLens = false
        if (!ok) notice = "배율을 변경할 수 없습니다."
        return true
    }
    private var encounters = Encounters()
    private var blockedAutoId: String? = null
    private var siblingOf by mutableStateOf<Sample?>(null)
    val addingAngle get() = siblingOf != null
    fun cancelAngle() {
        val parent = siblingOf ?: return
        if (writing.isNotEmpty()) return
        siblingOf = null
        selected = parent.id
    }
    @Volatile private var epoch = 0
    private data class PendingFrame(val token: Int, val lens: Int, val frame: Frame)
    private val newest = AtomicReference<PendingFrame?>(null)
    private val deliveryScheduled = AtomicBoolean(false)
    private val performance = Performance(app) { fail("성능 기록에 실패했습니다", it) }
    var hasMeasurements by mutableStateOf(false)
        private set
    var measuring by mutableStateOf(false)
        private set
    private var lastEpoch = -1
    private var previousSensor = 0L
    private var skipped = 0
    private var cadence = AcquisitionCadence()
    private var frames = 0
    private var hits = 0
    private var lastLog = 0L
    var live by mutableStateOf<Live?>(null)
        private set
    val samples = mutableStateListOf<Sample>()
    val writing = mutableStateMapOf<String, Boolean>()
    private val saved = mutableStateMapOf<String, Boolean>()
    var automatic by mutableStateOf(false)
        private set
    var selected by mutableStateOf<String?>(null)
        private set
    var cameraError by mutableStateOf<String?>(null)
        private set
    var notice by mutableStateOf<String?>(null)
    var busy by mutableStateOf(false)
        private set

    init {
        disk.execute {
            val storedMetrics = File(app.filesDir, "measurements").listFiles().orEmpty().any { File(it, "session.json").isFile }
            if (storedMetrics) main.post { hasMeasurements = true }
            runCatching { records.list() }.onSuccess { found -> main.post {
                val known = samples.mapTo(mutableSetOf()) { it.id }
                samples.addAll(found.filter { known.add(it.id) })
            } }.onFailure { fail("기록을 열 수 없습니다", it) }
        }
    }

    fun startCamera(): Int {
        environment.start()
        cameraError = null
        return ++epoch
    }

    fun stopCamera(token: Int) {
        if (epoch != token) return
        epoch++
        lensEpoch++
        changingLens = false
        environment.stop()
        stopMeasurement("camera_closed")
        newest.set(null)
        live = null
    }

    fun cameraFailed(token: Int, error: Throwable) {
        if (epoch == token) {
            cameraError = "카메라를 열 수 없습니다. " + (error.localizedMessage ?: "")
            Log.e("QristalField", "camera", error)
        }
    }

    fun toggleMeasurement() {
        if (measuring) stopMeasurement("stopped") else { performance.begin(); measuring = true; hasMeasurements = true }
    }
    private fun stopMeasurement(reason: String) {
        if (measuring) { performance.end(reason); measuring = false }
    }

    fun analyze(image: ImageProxy, cameraId: String, token: Int, realtime: Boolean, capture: CaptureMetadata) {
        try {
            val cameraEpoch=lensEpoch
            if (epoch != token || changingLens) return
            val zoom=requestedZoom
            if (activeLensEpoch != cameraEpoch) {
                analyzerEngine?.close()
                analyzerEngine = null
                activeLensEpoch = cameraEpoch
                lastEpoch = -1
            }
            val startNs = SystemClock.elapsedRealtimeNanos()
            val now = startNs / 1_000_000
            if (lastEpoch != token) {
                lastEpoch = token
                previousSensor = 0
                cadence = AcquisitionCadence()
                skipped = 0
            }
            val rect = image.cropRect
            val plane = image.planes[0]
            val crop = LumaCrop(plane.buffer, rect.width(), rect.height(),
                plane.rowStride, plane.pixelStride, rect.left, rect.top)
            val admission = cadence.admit(now, crop)
            performance.callback(admission == null)
            if (admission == null) { skipped++; return }
            val ts = image.imageInfo.timestamp
            val info = JSONObject().put("throttledSincePrevious", skipped).put("sensorClockRealtime", realtime)
            if (previousSensor > 0) info.put("analyzedSensorIntervalUs", (ts - previousSensor) / 1000)
            if (realtime) info.put("captureToAnalyzerUs", (startNs - ts) / 1000)
            info.put("frameAdmission", admission.name)
            previousSensor = ts
            skipped = 0
            info.put("requestedZoom",zoom.toDouble())
            val engine = analyzerEngine ?: newEngine().also { analyzerEngine = it }
            val frame = readFrame(engine, image, crop, cameraId, startNs, info, performance.device, capture)
            if (epoch != token || lensEpoch != cameraEpoch || changingLens) return
            // Leave detailed receipt parsing to the recorder. The analyzer only
            // needs to know whether a hypothesis actually ran.
            val search = frame.result.hypothesisEvaluations > 0
            cadence.observed(frame.target?.key, search)
            info.put("environment", environment.snapshot(if (realtime) ts else startNs, realtime))
            performance.log(frame)
            newest.set(PendingFrame(token,cameraEpoch,frame))
            scheduleDelivery()
        } catch (e: Exception) {
            main.post { cameraFailed(token, e) }
        } catch (e: LinkageError) {
            main.post { cameraFailed(token, e) }
        } finally { image.close() }
    }

    private fun scheduleDelivery() {
        if (!deliveryScheduled.compareAndSet(false, true)) return
        main.post {
            newest.getAndSet(null)?.let { if (epoch == it.token && it.lens == lensEpoch && !changingLens) accept(it.frame) }
            deliveryScheduled.set(false)
            if (newest.get() != null) scheduleDelivery()
        }
    }

    private fun accept(frame: Frame) {
        val now = SystemClock.elapsedRealtime()
        cameraError = null
        val observation = Live(frame, encounters.observe(frame.target, frame.signature, now))
        frames++
        if (frame.target != null) hits++
        // The encounter can span a dropout. The HUD and manual action must
        // refer to the last delivered image, including a real failed read.
        live = observation
        if (now - lastLog >= 3000) {
            Log.d("QristalField", "live frames=$frames hits=$hits camera=" + frame.cameraId +
                " crop=" + frame.width + "x" + frame.height + " ts=" + frame.timestampNs +
                " lastUs=" + frame.result.timings.totalUs.toLong())
            lastLog = now
        }
        if (automatic && observation.encounter.stable && siblingOf == null && observation.encounter.id != blockedAutoId) {
            save(observation, "auto")
        }
    }

    fun switchAutomatic() {
        automatic = !automatic
        blockedAutoId = if (automatic) live?.encounter?.id else null
    }

    fun saved(id: String) = saved[id] == true

    fun save(view: Live, mode: String = "manual") {
        val id = view.encounter.id
        if (writing[id] == true || saved(id)) return
        val parent = siblingOf
        if (parent != null && writing.isNotEmpty()) return
        writing[id] = true
        disk.execute {
            runCatching { records.save(id, session, parent?.meta?.getString("physicalGroupId") ?: id, parent?.id, mode, view.frame) }
                .onSuccess { row -> main.post {
                    writing.remove(id)
                    saved[id] = true
                    if (siblingOf?.id == parent?.id) siblingOf = null
                    if (samples.none { it.id == row.id }) samples.add(0, row)
                    Log.i("QristalField", "stored mode=$mode id=$id ts=" + view.frame.timestampNs +
                        " symbols=" + view.frame.result.symbols.size)
                } }.onFailure { e -> main.post {
                    writing.remove(id)
                    if (mode == "auto") blockedAutoId = id
                    fail("저장에 실패했습니다", e)
                } }
        }
    }

    fun show(sample: Sample) { siblingOf = null; selected = sample.id }
    fun back() { selected = null }
    fun anotherAngle(sample: Sample) {
        siblingOf = sample
        encounters = Encounters()
        live = null
        selected = null
    }

    fun annotate(sample: Sample, place: JSONObject?, truth: JSONObject) = update("기록을 편집하지 못했습니다") {
        records.annotate(sample, place, truth)
    }

    fun replay(sample: Sample) = update("재분석에 실패했습니다") {
        val input = sample.meta.getJSONObject("input")
        val bytes = File(sample.dir, "input.gray8").readBytes()
        check(bytes.size.toLong() == input.getLong("width") * input.getLong("height")) { "원본 크기 불일치" }
        input.optString("sha256").takeIf { it.isNotBlank() }?.let { expected ->
            check(java.security.MessageDigest.getInstance("SHA-256").digest(bytes).hex() == expected) { "원본 체크섬 불일치" }
        }
        val result = newEngine().use {
            it.decodeByteArray(bytes, input.getInt("width"), input.getInt("height"),
                options = DecodeOptions(deadlineMs = 0, withTrace = true, withRecovery = true))
        }
        records.replay(sample, result)
    }

    private fun update(message: String, action: () -> Sample) {
        if (busy) return
        busy = true
        disk.execute {
            runCatching(action).onSuccess { row -> main.post {
                val i = samples.indexOfFirst { it.id == row.id }
                if (i >= 0) samples[i] = row
                busy = false
            } }.onFailure { e -> main.post { busy = false; fail(message, e) } }
        }
    }

    fun export(uri: Uri) {
        if (busy) return
        busy = true
        disk.execute {
            runCatching {
                performance.flush()
                val out = requireNotNull(getApplication<Application>().contentResolver.openOutputStream(uri, "wt"))
                out.use(records::export)
            }.onSuccess { main.post { notice = "기록을 내보냈습니다."; busy = false } }
                .onFailure { e -> main.post { busy = false; fail("내보내기에 실패했습니다", e) } }
        }
    }

    private fun fail(message: String, e: Throwable) {
        Log.e("QristalField", message, e)
        main.post { notice = message + " · " + (e.localizedMessage ?: e.javaClass.simpleName) }
    }

    override fun onCleared() {
        epoch++
        analyzer.execute { analyzerEngine?.close(); analyzerEngine=null }
        analyzer.execute { performance.close() }
        analyzer.shutdown()
        disk.shutdown()
        super.onCleared()
    }
}
