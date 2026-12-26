package dev.qristal.field

import android.os.BatteryManager
import android.os.PowerManager
import android.os.SystemClock
import android.os.Process
import androidx.test.platform.app.InstrumentationRegistry
import dev.qristal.android.DecodeOptions
import dev.qristal.android.QristalEngine
import dev.qristal.android.RecoveryTrace
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.BufferedWriter
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.zip.CRC32

/** Same manifest and CRC convention as bench/gray8_receipts. Compatible
 * with the earlier five-argument DecodeOptions for matched experiments. */
class RecoveryReplayTest {
    private fun digest(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { src ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val bytes = src.read(buffer)
                if (bytes < 0) break
                md.update(buffer, 0, bytes)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    private fun crc(values: FloatArray?): Long {
        val crc = CRC32()
        if (values != null) for (v in values) {
            val word = v.toRawBits()
            for (j in 0..3) crc.update(word ushr (8 * j))
        }
        return crc.value
    }

    @Test fun matchedGray8() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.containsKey("recoveryManifest"))
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val pm = context.getSystemService(PowerManager::class.java)
        val batt = context.getSystemService(BatteryManager::class.java)
        val root = File(context.cacheDir, "recovery-replay")
        val manifest = File(root, "hash")
        assertEquals(args.getString("recoveryManifest"), digest(manifest))
        val hashes = manifest.readLines().associate {
            val pair = it.split("  ", limit = 2)
            require(pair[1].matches(Regex("[a-z0-9.-]+")))
            pair[1] to pair[0]
        }
        fun checked(name: String) = File(root, name).also {
            require(name in hashes)
            assertEquals(name, hashes.getValue(name), digest(it))
        }
        val policy = args.getString("policy", "DEFAULT")
        val recovery = args.getString("recovery") == "1"
        val descriptor = if (policy == "DEFAULT") null else Class.forName("dev.qristal.android.ObservationPolicy")
        val choice = descriptor?.enumConstants?.single { it.toString() == policy }
        val factory = descriptor?.let { QristalEngine::class.java.getConstructor(Int::class.javaPrimitiveType, it) }
        fun create(): QristalEngine = factory?.newInstance(128 * 1024, choice) ?: QristalEngine()
        val rows = checked(args.getString("set", "all") + ".tsv").readLines().map { it.split('\t') }
        require(rows.any { it.getOrNull(5) != "?" })
        val logActions = args.getString("recoveryEvents") == "1"
        require(!logActions || recovery)
        val paced = args.getString("paced") == "1"
        val direct = args.getString("direct") == "1"
        val padding = args.getString("padding", "0").toInt()
        val offset = args.getString("offset", "0").toInt()
        require(padding in 0..4096 && offset in 0..1_048_576)
        require(direct || padding == 0 && offset == 0)
        var plane = ByteBuffer.allocateDirect(0)
        var dueNs = 0L
        val data = rows.map { it[1] }.distinct().associateWith { RandomAccessFile(checked(it), "r") }
        val duration = args.getString("deadline", "42").toInt()
        val options = if (recovery) {
            val constructor = DecodeOptions::class.java.constructors.single { it.parameterCount == 6 }
            constructor.newInstance(duration, 1, false, false, false, true) as DecodeOptions
        } else DecodeOptions::class.java.constructors.single { it.parameterCount == 5 }
            .newInstance(duration, 1, false, false, true) as DecodeOptions
        var wrong = 0
        var engine: QristalEngine? = null
        var last = ""
        var frame = byteArrayOf()
        var actions: BufferedWriter? = null
        try {
            // Keep the same QRT2 fields as live capture, including misses.
            // Logging between calls affects load. Run timing comparisons separately.
            if (logActions) actions = File(root, "actions.jsonl").bufferedWriter()
            File(root, "result.tsv").bufferedWriter().use { out ->
                out.appendLine("key\thit\twrong\tchannel\telapsed_us\tqr\tllr_crc\tcenter_crc\tengine_us\tstatus\tcpu_us\tprocess_ms\tthermal\tenergy_nwh\tcurrent_ua\twire\tpopulation\tpace_delta_us\tinput\tstride\toffset")
                for (row in rows) {
                    require(row.size in 6..8)
                    val width = row[3].toInt()
                    val height = row[4].toInt()
                    val size = Math.multiplyExact(width, height)
                    if (frame.size != size) frame = ByteArray(size)
                    data.getValue(row[1]).apply {
                        seek(row[2].toLong())
                        readFully(frame)
                    }
                    val track = row.getOrNull(6).orEmpty()
                    if (track.isEmpty() || track != last) {
                        engine?.close()
                        engine = create()
                    }
                    last = track
                    val current = requireNotNull(engine)
                    // Repack only the captured luminance, outside the timed
                    // call. Stride and offset are test parameters, never
                    // reconstructed claims about the original ImageProxy.
                    val stride = Math.addExact(width, padding)
                    if (direct) {
                        val extent = Math.addExact(offset, Math.multiplyExact(stride, height))
                        if (plane.capacity() != extent) plane = ByteBuffer.allocateDirect(extent)
                        plane.clear()
                        for (y in 0 until height) {
                            plane.position(offset + y * stride)
                            plane.put(frame, y * width, width)
                        }
                        plane.rewind()
                    }
                    // Restore the acquisition cadence independently of the
                    // measured JNI call. A late frame never resets this clock.
                    var skewUs = 0L
                    if (paced) {
                        val intervalUs = row[7].toLong()
                        require(intervalUs in 0L..2_000_000L && (dueNs != 0L || intervalUs == 0L))
                        if (dueNs == 0L) dueNs = SystemClock.elapsedRealtimeNanos()
                        dueNs += intervalUs * 1000L
                        val gap = dueNs - SystemClock.elapsedRealtimeNanos()
                        if (gap > 0) Thread.sleep(gap / 1_000_000, (gap % 1_000_000).toInt())
                        skewUs = (SystemClock.elapsedRealtimeNanos() - dueNs) / 1000L
                    }
                    val cpu = android.os.Debug.threadCpuTimeNanos()
                    val process = Process.getElapsedCpuTime()
                    val t = SystemClock.elapsedRealtimeNanos()
                    val result = if (direct) {
                        current.decodeDirectPlane(plane, width, height, stride, 1, planeOffsetBytes = offset, options = options)
                    } else current.decodeByteArray(frame, width, height, options = options)
                    val wall = (SystemClock.elapsedRealtimeNanos() - t + 999) / 1000
                    val threadUs = (android.os.Debug.threadCpuTimeNanos() - cpu) / 1000
                    val processMs = Process.getElapsedCpuTime() - process
                    // Transition frames must exercise the very same engine,
                    // but lack a truth label. A negative remains fully scored.
                    val population = when (row[5]) {
                        "?" -> { require(track.isNotEmpty()); "context" }
                        "-" -> "negative"
                        else -> "target"
                    }
                    val expected = row[5].takeIf { population == "target" }?.let { hex ->
                        require(hex.length % 2 == 0)
                        ByteArray(hex.length / 2) { hex.substring(it * 2, it * 2 + 2).toInt(16).toByte() }
                    }
                    val bad = result.symbols.count {
                        population != "context" && (expected == null || !it.rawBytes.contentEquals(expected))
                    }
                    wrong += bad
                    val snap = result.trace
                    if (recovery) {
                        require(requireNotNull(snap).wireRevision == 2)
                        val receipt = requireNotNull(snap.javaClass.getMethod("getRecovery").invoke(snap))
                        receipt.javaClass.getMethod("validate").invoke(receipt)
                        actions?.appendLine(
                            JSONObject().put("key", row[0]).put("deadlineMs", duration)
                                .put("sdkWallUs", wall).put("engineUs", result.timings.totalUs)
                                .put("status", result.searchStatus.toString())
                                .put("hit", result.symbols.size).put("wrong", bad)
                                .put("recovery", (receipt as RecoveryTrace).metrics()).toString()
                        )
                    }
                    val thermal = if (android.os.Build.VERSION.SDK_INT >= 29) pm.currentThermalStatus else -1
                    out.appendLine(listOf(
                        row[0], result.symbols.size, bad, result.symbols.firstOrNull()?.channel.orEmpty(),
                        wall, snap?.qrSize ?: 0, crc(snap?.softLlr), crc(snap?.moduleCenters),
                        result.timings.totalUs, result.searchStatus, threadUs, processMs, thermal,
                        batt.getLongProperty(BatteryManager.BATTERY_PROPERTY_ENERGY_COUNTER),
                        batt.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW), snap?.wireRevision ?: 0,
                        population, skewUs, if (direct) "direct" else "array", stride, offset,
                    ).joinToString("\t"))
                }
            }
        } finally {
            engine?.close()
            data.values.forEach { it.close() }
            actions?.close()
        }
        assertEquals(0, wrong)
    }
}
