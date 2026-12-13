package dev.qristal.field

import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Build
import android.util.AtomicFile
import android.util.Base64
import dev.qristal.android.BuildConfig as SdkBuild
import dev.qristal.android.DecodeResult
import dev.qristal.android.DecodeTraceSnapshot
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.TimeZone
import java.util.UUID
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.max
import kotlin.math.roundToInt

internal data class Sample(val id: String, val dir: File, val meta: JSONObject) {
    val live: JSONObject get() = meta.getJSONObject("live")
    val text: String get() = live.optJSONArray("symbols")?.optJSONObject(0)?.optString("text").orEmpty()
    val ms: Double get() = live.getJSONObject("timingsUs").getDouble("total") / 1000
    val sdkWallUs: Long? get() = meta.optJSONObject("performance")?.optLong("sdkWallUs",-1L)?.takeIf { it >= 0 }
    val time: Long get() = meta.getLong("capturedAtMs")
    val place: String get() = meta.optJSONObject("place")?.optString("label").orEmpty()
}

internal fun ByteArray.hex() = joinToString("") { "%02x".format(it) }
internal fun ByteArray.b64() = Base64.encodeToString(this, Base64.NO_WRAP)

internal fun timingJson(result: DecodeResult): JSONObject {
    val t = result.timings
    return JSONObject().put("condition", t.conditionUs).put("finder", t.finderUs)
        .put("manifold", t.manifoldUs).put("warp", t.warpUs).put("sample", t.sampleUs)
        .put("decode", t.decodeUs).put("total", t.totalUs)
}

internal fun runJson(result: DecodeResult, budget: Int, trace: Boolean): JSONObject {
    val times = timingJson(result)
    val symbols = JSONArray()
    result.symbols.forEach { s ->
        val blocks = JSONArray()
        s.rsBlocks.forEach { b ->
            blocks.put(JSONObject().put("index", b.blockIndex).put("total", b.totalCodewords)
                .put("data", b.dataCodewords).put("ec", b.ecCodewords).put("corrected", b.correctedErrors)
                .put("success", b.success).put("method", b.method))
        }
        val segments = JSONArray()
        s.segments.forEach { seg ->
            segments.put(JSONObject().put("mode", seg.mode).put("bits", seg.bitLength).put("bitOffset", seg.bitOffset)
                .put("characterCount", seg.characterCount).put("eci", seg.eciDesignator).put("charset", seg.resolvedCharset)
                .put("rawBase64", seg.rawBytes.b64()))
        }
        val corners = JSONArray()
        s.corners.forEach { corners.put(JSONArray().put(it.x).put(it.y)) }
        symbols.put(JSONObject().put("text", s.text).put("rawBase64", s.rawBytes.b64())
            .put("dataCodewordsBase64", s.dataCodewords.b64()).put("version", s.version).put("ec", s.ecLevel.name)
            .put("mask", s.mask).put("channel", s.channel).put("rsCorrected", s.rsErrorsCorrected)
            .put("formatErrors", s.formatErrors).put("corners", corners).put("rsBlocks", blocks)
            .put("fnc1First", s.fnc1FirstPosition).put("fnc1Second", s.fnc1SecondIndicator)
            .put("structuredAppend", s.structuredAppend?.let { a -> JSONObject().put("index", a.symbolIndex)
                .put("total", a.totalSymbols).put("parity", a.parity) }).put("segments", segments))
    }
    return JSONObject().put("deadlineMs", budget).put("withTrace", trace).put("maxSymbols", 1)
        .put("sdkVersion", SdkBuild.QRISTAL_VERSION).put("sdkRevision", BuildConfig.SDK_REVISION)
        .put("observationPolicy", BuildConfig.OBSERVATION).put("searchStatus", result.searchStatus.name).put("hypothesisEvaluations", result.hypothesisEvaluations).put("timingsUs", times).put("symbols", symbols)
}

internal fun grayBitmap(gray: ByteArray, width: Int, height: Int, rotation: Int, limit: Int): Bitmap {
    val scale = minOf(1.0, limit.toDouble() / max(width, height))
    val w = (width * scale).roundToInt().coerceAtLeast(1)
    val h = (height * scale).roundToInt().coerceAtLeast(1)
    val argb = IntArray(w * h) { i ->
        val v = gray[(i / w * height / h) * width + (i % w * width / w)].toInt() and 255
        0xff000000.toInt() or (v * 0x010101)
    }
    val bmp = Bitmap.createBitmap(argb, w, h, Bitmap.Config.ARGB_8888)
    if (rotation == 0) return bmp
    return Bitmap.createBitmap(bmp, 0, 0, w, h, Matrix().apply { postRotate(rotation.toFloat()) }, false)
        .also { if (it !== bmp) bmp.recycle() }
}

private fun JSONObject.writeGeometry(tr: DecodeTraceSnapshot, saveFloats: (String, FloatArray) -> Unit) {
    put("qrSize", tr.qrSize).put("winningChannel", tr.winningChannel)
    put("geometrySpace", "cropped-gray8-before-rotation")
    put("wireRevision", tr.wireRevision).put("sampling", tr.sampling.name)
    put("transposed", tr.transposed).put("rectifiedSize", tr.rectifiedSize)
    put("traceFormat", if (tr.recovery != null) 6 else 5)
    put("observationPolicy", BuildConfig.OBSERVATION)
    put("recoveryRecorded", tr.recovery != null)
    saveFloats("module-llr.f32le", tr.softLlr)
    tr.manifold?.let { saveFloats("grid-controls.f32le", it.controlCoords) }
    saveFloats("module-centers.f32le", tr.moduleCenters)
    tr.chart?.let { c -> put("chart", JSONObject()
        .put("cycleRank", c.cycleRank).put("geometryDof", c.geometryDof).put("observationRank", c.observationRank)
        .put("coupledFit", c.coupledFit).put("keyBits", c.keyBits).put("retainedJoins", c.retainedJoins)
        .put("verifiedJoins", c.verifiedJoins).put("shifts", JSONArray(c.shifts.map { listOf(it.first,it.second) }))) }
    fun point(p: dev.qristal.android.Point2D) = JSONArray().put(p.x).put(p.y)
    tr.manifold?.let { m ->
        put("gridSize", m.gridN)
        // A lattice's homography can be a seed or identity. It is not the read map.
        if (tr.sampling.name == "RECTIFIED" && m.gridN == 0) put("homography", JSONArray(m.homography.toList()))
        put("controlRole", if (tr.sampling.name == "RECTIFIED") "warp-controls" else "derived")
        put("outputSize", m.outputSize).put("modulePitch", m.modulePitch)
        .put("manifoldCorners", JSONArray(m.corners.map(::point))).put("alignment", m.alignmentSource?.let(::point))
        .put("radialK1", m.k1).put("cylinderKappa", m.cylKappa).put("contentOffset", m.contentOffset) }
}

private fun FloatArray.littleEndian(): ByteArray {
    val buf = ByteBuffer.allocate(size * 4).order(ByteOrder.LITTLE_ENDIAN)
    buf.asFloatBuffer().put(this)
    return buf.array()
}

/** A sample becomes visible in a single directory rename. The manifest can always be rebuilt. */
internal class Records(private val root: File) {
    fun list(): List<Sample> {
        root.mkdirs()
        val files = root.listFiles().orEmpty()
        val stale = System.currentTimeMillis() - 24 * 60 * 60 * 1000L
        files.filter { it.isDirectory && it.name.startsWith(".pending-") && it.lastModified() < stale }
            .forEach { it.deleteRecursively() }
        return files.filter { it.isDirectory && !it.name.startsWith(".") }
            .map { read(it) }.sortedByDescending { it.time }
    }

    private fun read(dir: File) = Sample(dir.name, dir, JSONObject(String(AtomicFile(File(dir, "record.json")).readFully(), Charsets.UTF_8)))

    private fun writeJson(file: File, data: JSONObject) {
        val atomic = AtomicFile(file)
        val stream = atomic.startWrite()
        try {
            stream.write(data.toString().toByteArray(Charsets.UTF_8))
            atomic.finishWrite(stream)
        } catch (e: Exception) {
            atomic.failWrite(stream)
            throw e
        }
    }

    fun save(id: String, session: String, group: String, parent: String?, mode: String, frame: Frame): Sample {
        val dest = File(root, id)
        if (dest.isDirectory) return read(dest)
        root.mkdirs()
        val pending = File(root, ".pending-" + UUID.randomUUID())
        check(pending.mkdir()) { "임시 저장 공간을 열 수 없습니다." }
        try {
            FileOutputStream(File(pending, "input.gray8")).use { it.write(frame.gray); it.fd.sync() }
            val thumb = grayBitmap(frame.gray, frame.width, frame.height, frame.rotation, 144)
            try {
                FileOutputStream(File(pending, "thumb.jpg")).use {
                    check(thumb.compress(Bitmap.CompressFormat.JPEG, 85, it)); it.fd.sync()
                }
            } finally { thumb.recycle() }
            val input = JSONObject().put("format", "GRAY8").put("width", frame.width).put("height", frame.height)
                .put("bufferWidth", frame.bufferWidth).put("bufferHeight", frame.bufferHeight)
                .put("cropLeft", frame.left).put("cropTop", frame.top).put("sourceRowStride", frame.rowStride)
                .put("sourcePixelStride", frame.pixelStride).put("rotationDegrees", frame.rotation)
                .put("mirror", false).put("cameraId", frame.cameraId).put("cameraTimestampNs", frame.timestampNs.toString())
                .put("sha256", MessageDigest.getInstance("SHA-256").digest(frame.gray).hex())
            val meta = JSONObject().put("schemaVersion", 6).put("id", id).put("sessionId", session)
                .put("encounterId", id).put("frameId", session + "/" + frame.cameraId + "/" + frame.timestampNs)
                .put("wallTimeSource", "analysis_start").put("cameraFacing", "back")
                .put("physicalGroupId", group).put("parentId", parent).put("mode", mode)
                .put("capturedAtMs", frame.wallMs).put("savedAtMs", System.currentTimeMillis())
                .put("timeZone", TimeZone.getDefault().id).put("input", input).put("framePath", "frames/$id.gray8")
                .put("thumbnailPath", "thumbnails/$id.jpg").put("appVersion", BuildConfig.VERSION_NAME)
                .put("sdkVersion", SdkBuild.QRISTAL_VERSION).put("sdkRevision", BuildConfig.SDK_REVISION)
                .put("device", Build.MODEL).put("api", Build.VERSION.SDK_INT)
                .put("groundTruth", JSONObject().put("status", "unreviewed"))
                .put("performance", frame.perf).put("deviceSnapshot", frame.device)
                .put("live", runJson(frame.result, LIVE_BUDGET_MS, false))
            frame.result.trace?.let { tr ->
                val live = meta.getJSONObject("live")
                val dir = File(pending, "live")
                check(dir.mkdir())
                val arrays = JSONObject()
                live.put("withSamples", tr.softLlr.isNotEmpty()).put("arrays", arrays)
                fun save(name: String, bytes: ByteArray) {
                    if (bytes.isEmpty()) return
                    FileOutputStream(File(dir, name)).use { it.write(bytes); it.fd.sync() }
                    arrays.put(name, "live/$id/$name")
                }
                live.writeGeometry(tr) { name, values -> save(name, values.littleEndian()) }
                tr.recovery?.let { save("recovery.qrt2", it.toByteArray()) }
                save("tri-state.bin", tr.triState)
                save("unmasked.bin", tr.unmaskedBits)
                save("rectified.gray8", tr.rectifiedGray)
            }
            frame.perf.optJSONObject("environment")?.optJSONObject("location")?.takeIf { it.has("latitude") }?.let {
                meta.put("place", JSONObject().put("source", "capture").put("label", "%.5f, %.5f".format(java.util.Locale.US, it.getDouble("latitude"), it.getDouble("longitude"))))
            }
            writeJson(File(pending, "record.json"), meta)
            check(pending.renameTo(dest)) { "표본을 확정하지 못했습니다." }
            return Sample(id, dest, meta)
        } finally { if (pending.exists()) pending.deleteRecursively() }
    }

    fun annotate(sample: Sample, place: JSONObject?, truth: JSONObject): Sample {
        val meta = read(sample.dir).meta
        if (place == null) meta.remove("place") else meta.put("place", place)
        meta.put("groundTruth", truth)
        writeJson(File(sample.dir, "record.json"), meta)
        return Sample(sample.id, sample.dir, meta)
    }

    fun replay(sample: Sample, result: DecodeResult): Sample {
        val meta = read(sample.dir).meta
        val data = runJson(result, 0, true)
        val previous = meta.optJSONObject("replay")?.optString("traceDirectory", "trace")
        var next: File? = null
        try {
            result.trace?.let { tr ->
                val dir = File(sample.dir, "trace-" + UUID.randomUUID())
                check(dir.mkdir()) { "트레이스 저장 공간을 열 수 없습니다." }
                next = dir
                data.put("traceDirectory", dir.name)
                val arrays = JSONObject()
                fun save(name: String, bytes: ByteArray) {
                    if (bytes.isEmpty()) return
                    FileOutputStream(File(dir, name)).use { it.write(bytes); it.fd.sync() }
                    arrays.put(name, "trace/" + sample.id + "/" + name)
                }
                save("rectified.gray8", tr.rectifiedGray)
                save("tri-state.bin", tr.triState)
                save("unmasked.bin", tr.unmaskedBits)
                fun saveFloats(name: String, values: FloatArray) {
                    if (values.isEmpty()) return
                    save(name, values.littleEndian())
                }
                data.writeGeometry(tr, ::saveFloats)
                tr.recovery?.let { save("recovery.qrt2", it.toByteArray()) }
                fun point(p: dev.qristal.android.Point2D) = JSONArray().put(p.x).put(p.y)
                val finders = JSONArray()
                tr.finders.forEach { f -> finders.put(JSONObject().put("x", f.center.x).put("y", f.center.y)
                    .put("score", f.score).put("size", f.size).put("polarity", f.polarity)
                    .put("corners", JSONArray(f.corners.map(::point)))) }
                data.put("finders", finders).put("qrSize", tr.qrSize).put("rectifiedSize", tr.rectifiedSize).put("arrays", arrays)
                tr.conditioned?.let { c ->
                    save("conditioned.bin", c.binary)
                    data.put("conditionWidth", c.width).put("conditionHeight", c.height)
                        .put("meanLuma", c.meanLuma).put("histogram", JSONArray(c.histogram.toList()))
                }

            }
            meta.put("replay", data)
            writeJson(File(sample.dir, "record.json"), meta)
        } catch (e: Exception) {
            next?.deleteRecursively()
            throw e
        }
        if (previous != null && previous != next?.name) File(sample.dir, previous).deleteRecursively()
        return Sample(sample.id, sample.dir, meta)
    }

    fun export(output: OutputStream) {
        val samples = list()
        ZipOutputStream(output.buffered()).use { zip ->
            zip.putNextEntry(ZipEntry("manifest.jsonl"))
            samples.forEach { zip.write((it.meta.toString() + "\n").toByteArray(Charsets.UTF_8)) }
            zip.closeEntry()
            fun add(path: String, file: File) {
                zip.putNextEntry(ZipEntry(path)); file.inputStream().use { it.copyTo(zip) }; zip.closeEntry()
            }
            for (s in samples) {
                add("frames/" + s.id + ".gray8", File(s.dir, "input.gray8"))
                add("thumbnails/" + s.id + ".jpg", File(s.dir, "thumb.jpg"))
                File(s.dir, "live").listFiles().orEmpty().filter { it.isFile }.forEach { add("live/" + s.id + "/" + it.name, it) }
                s.meta.optJSONObject("replay")?.let { replay ->
                    val trace = File(s.dir, replay.optString("traceDirectory", "trace"))
                    trace.listFiles().orEmpty().filter { it.isFile }.forEach { add("trace/" + s.id + "/" + it.name, it) }
                }
            }
            val measurements = File(root.parentFile, "measurements")
            measurements.listFiles().orEmpty().filter { it.isDirectory }.forEach { session ->
                for (name in listOf("session.json", "frames.jsonl")) {
                    val file = File(session, name)
                    if (file.isFile) add("measurements/" + session.name + "/" + name, file)
                }
            }
        }
    }
}
