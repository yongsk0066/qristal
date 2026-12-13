package dev.qristal.field

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.util.AtomicFile
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/** Match camera metadata to the Y plane by sensor timestamp. Camera callbacks can arrive out of order. */
internal class CaptureMetadata(context: Context) : CameraCaptureSession.CaptureCallback() {
    private val manager = context.getSystemService(CameraManager::class.java)
    private val descriptors = mutableMapOf<String, JSONObject>()
    private fun describeLens(id: String): JSONObject = descriptors.getOrPut(id) {
        val out = JSONObject().put("id", id)
        try {
            val c = manager.getCameraCharacteristics(id)
            out.put("facing", when (c[CameraCharacteristics.LENS_FACING]) {
                CameraCharacteristics.LENS_FACING_BACK -> "back"
                CameraCharacteristics.LENS_FACING_FRONT -> "front"
                CameraCharacteristics.LENS_FACING_EXTERNAL -> "external"
                else -> "unknown"
            }).put("sensorOrientationDegrees", c[CameraCharacteristics.SENSOR_ORIENTATION])
                .put("hardwareLevel", c[CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL])
            c[CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE]?.let {
                out.put("sensorWidthMm", it.width.toDouble()).put("sensorHeightMm", it.height.toDouble())
            }
            c[CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE]?.let {
                out.put("sensorWidthPx", it.width).put("sensorHeightPx", it.height)
            }
            c[CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS]?.let { out.put("focalLengthsMm", JSONArray(it.toList())) }
            c[CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES]?.let { out.put("apertures", JSONArray(it.toList())) }
            c[CameraCharacteristics.LENS_INTRINSIC_CALIBRATION]?.let { out.put("intrinsics", JSONArray(it.toList())) }
            if (Build.VERSION.SDK_INT >= 28) out.put("physicalIds", JSONArray(c.physicalCameraIds.toList()))
        } catch (_: android.hardware.camera2.CameraAccessException) {
            out.put("status", "characteristics_unavailable")
        } catch (_: IllegalArgumentException) {
            out.put("status", "characteristics_unavailable")
        } catch (_: SecurityException) {
            out.put("status", "permission_unavailable")
        }
        out
    }
    private val recent = LinkedHashMap<Long, JSONObject>()
    private var lastOptics: String? = null
    @Synchronized override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
        val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
        val logical = session.device.id
        val active = if (Build.VERSION.SDK_INT >= 29) result[CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID] else null
        val camera = describeLens(logical)
        val single = camera.optJSONArray("physicalIds")?.length() == 0
        val lens = active ?: logical.takeIf { single }
        val data = JSONObject().put("timestampNs", ts).put("logicalId", logical).put("activePhysicalId", active)
            .put("camera", camera).put("lens", lens?.let(::describeLens))
            .put("lensSource", if (active != null) "capture_result" else if (single) "single_camera" else "unreported")
            .put("aperture", result[CaptureResult.LENS_APERTURE]).put("oisMode", result[CaptureResult.LENS_OPTICAL_STABILIZATION_MODE])
            .put("videoStabilizationMode", result[CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE])
            .put("focusState", result[CaptureResult.LENS_STATE]).put("afMode", result[CaptureResult.CONTROL_AF_MODE])
            .put("aeMode", result[CaptureResult.CONTROL_AE_MODE]).put("aeCompensation", result[CaptureResult.CONTROL_AE_EXPOSURE_COMPENSATION])
            .put("awbMode", result[CaptureResult.CONTROL_AWB_MODE]).put("awbState", result[CaptureResult.CONTROL_AWB_STATE])
            .put("flashMode", result[CaptureResult.FLASH_MODE]).put("flashState", result[CaptureResult.FLASH_STATE])
            .put("rollingShutterSkewNs", result[CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW])
            .put("noiseReductionMode", result[CaptureResult.NOISE_REDUCTION_MODE])
            .put("frameNumber", result.frameNumber)
            .put("exposureNs", result.get(CaptureResult.SENSOR_EXPOSURE_TIME))
            .put("iso", result.get(CaptureResult.SENSOR_SENSITIVITY))
            .put("frameDurationNs", result.get(CaptureResult.SENSOR_FRAME_DURATION))
            .put("focalLengthMm", result.get(CaptureResult.LENS_FOCAL_LENGTH))
            .put("focusDiopters", result.get(CaptureResult.LENS_FOCUS_DISTANCE))
            .put("afState", result.get(CaptureResult.CONTROL_AF_STATE)).put("aeState", result.get(CaptureResult.CONTROL_AE_STATE))
        result[CaptureResult.SCALER_CROP_REGION]?.let { data.put("sensorCropLTRB", JSONArray(listOf(it.left,it.top,it.right,it.bottom))) }
        if (Build.VERSION.SDK_INT >= 30) data.put("zoomRatio", result[CaptureResult.CONTROL_ZOOM_RATIO])
        val optics = "lens=$lens mm=${data.optString("focalLengthMm")} zoom=${data.optString("zoomRatio")}"
        if (optics!=lastOptics) {
            android.util.Log.i("QristalOptics",optics)
            lastOptics=optics
        }
        recent[ts] = data
        if (recent.size > 48) recent.remove(recent.keys.first())
    }
    @Synchronized fun take(ts: Long) = recent.remove(ts)
}

internal class Performance(private val context: Context, private val error: (Throwable) -> Unit) {
    private val worker = Executors.newSingleThreadExecutor()
    private val waiting = AtomicInteger()
    private val root = File(context.filesDir, "measurements")
    @Volatile var device: JSONObject? = null
        private set
    private var lastPoll = -5_000L
    private var previousSystemMs = 0L
    private var previousCpuMs = 0L
    private class Session(val dir: File, val started: Long) {
        var writer: BufferedWriter? = null
        var firstError: String? = null
        var written = 0
        var dropped = 0
        var callbacks = 0
        var skipped = 0
        var attempted = 0
    }
    private var session: Session? = null

    private fun describe(): JSONObject {
        val memory = ActivityManager.MemoryInfo()
        (context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(memory)
        val power = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val battery = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        val state = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val now = SystemClock.elapsedRealtime()
        val cpu = Process.getElapsedCpuTime()
        val runtime = Runtime.getRuntime()
        val out = JSONObject().put("timestampMs", System.currentTimeMillis()).put("elapsedMs", now)
            .put("model", Build.MODEL).put("manufacturer", Build.MANUFACTURER).put("api", Build.VERSION.SDK_INT)
            .put("abis", JSONArray(Build.SUPPORTED_ABIS.toList())).put("availableProcessors", runtime.availableProcessors())
            .put("memoryTotalBytes", memory.totalMem).put("memoryAvailableBytes", memory.availMem)
            .put("lowMemory", memory.lowMemory).put("appPssKiB", Debug.getPss())
            .put("nativeHeapBytes", Debug.getNativeHeapAllocatedSize()).put("javaHeapUsedBytes", runtime.totalMemory() - runtime.freeMemory())
            .put("processCpuMs", cpu).put("powerSave", power.isPowerSaveMode)
        if (Build.VERSION.SDK_INT >= 31) out.put("soc", Build.SOC_MODEL).put("socVendor", Build.SOC_MANUFACTURER)
        if (Build.VERSION.SDK_INT >= 29) out.put("thermalStatus", power.currentThermalStatus)
        if (previousSystemMs > 0 && now > previousSystemMs)
            out.put("processCpuPctOneCore", 100.0 * (cpu - previousCpuMs) / (now - previousSystemMs))
        previousCpuMs = cpu
        previousSystemMs = now
        if (state != null) {
            val level = state.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
            val scale = state.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
            if (level >= 0 && scale > 0) out.put("batteryPct", 100.0 * level / scale)
            if (state.hasExtra(BatteryManager.EXTRA_TEMPERATURE)) out.put("batteryTempC", state.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) / 10.0)
            if (state.hasExtra(BatteryManager.EXTRA_VOLTAGE)) out.put("batteryVoltageMv", state.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0))
            out.put("plugged", state.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0))
        }
        val current = battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
        if (current != Int.MIN_VALUE) out.put("deviceBatteryCurrentUa", current)
        return out
    }

    @Synchronized fun begin() {
        if (session != null) return
        val s = Session(File(root, UUID.randomUUID().toString()), System.currentTimeMillis())
        session = s
        worker.execute {
            runCatching {
                check(s.dir.mkdirs())
                summary(s, "open")
                s.writer = File(s.dir, "frames.jsonl").bufferedWriter()
            }.onFailure { s.firstError = it.toString(); error(it) }
        }
    }

    @Synchronized fun callback(skipped: Boolean) {
        session?.let { it.callbacks++; if (skipped) it.skipped++ }
        val now = SystemClock.elapsedRealtime()
        if (now - lastPoll >= 3000) {
            lastPoll = now
            worker.execute { runCatching { device = describe() } }
        }
    }

    @Synchronized fun log(frame: Frame) {
        val s = session ?: return
        s.attempted++
        if (waiting.get() >= 64) { s.dropped++; return }
        val perf = frame.perf
        val snapshot = frame.device
        val result = frame.result
        val time = frame.wallMs
        val sensor = frame.timestampNs
        val w = frame.width
        val h = frame.height
        val camera = frame.cameraId
        waiting.incrementAndGet()
        worker.execute {
            try {
                val writer = s.writer ?: return@execute
                val hashes = JSONArray()
                val channels = JSONArray()
                result.symbols.forEach {
                    hashes.put(MessageDigest.getInstance("SHA-256").digest(it.rawBytes).hex())
                    channels.put(it.channel)
                }
                val row = JSONObject().put("atMs", time).put("sensorNs", sensor).put("camera", camera)
                    .put("width", w).put("height", h).put("payloadSha256", hashes).put("channels", channels)
                    .put("searchStatus", result.searchStatus.name).put("hypotheses", result.hypothesisEvaluations).put("sdkUs", timingJson(result))
                    .put("frame", perf).put("device", snapshot)
                result.trace?.recovery?.let { row.put("recovery", it.metrics()) }
                writer.appendLine(row.toString())
                s.written++
                if (s.written % 12 == 0) writer.flush()
            } catch (e: Exception) { if (s.firstError == null) { s.firstError = e.toString(); error(e) } }
            finally { waiting.decrementAndGet() }
        }
    }

    private fun summary(s: Session, status: String) {
        val record = JSONObject().put("schemaVersion", 2).put("id", s.dir.name).put("startedAtMs", s.started)
            .put("observationPolicy", BuildConfig.OBSERVATION)
            .put("sdkRevision", BuildConfig.SDK_REVISION).put("budgetMs", LIVE_BUDGET_MS).put("status", status)
        if (status != "open") record.put("endedAtMs", System.currentTimeMillis()).put("deliveredCallbacks", s.callbacks)
            .put("throttledCallbacks", s.skipped).put("completedAnalyses", s.attempted).put("writtenFrames", s.written)
            .put("queueDrops", s.dropped).put("writeError", s.firstError)
        val file = AtomicFile(File(s.dir, "session.json"))
        val stream = file.startWrite()
        try { stream.write(record.toString().toByteArray()); file.finishWrite(stream) }
        catch (e: Exception) { file.failWrite(stream); throw e }
    }

    @Synchronized fun end(reason: String) {
        val s = session ?: return
        session = null
        worker.execute { runCatching { s.writer?.close(); summary(s, reason) }.onFailure(error) }
    }
    fun flush() { worker.submit {}.get() }
    fun close() { end("app_closed"); worker.shutdown() }
}
