package dev.qristal.field

import androidx.test.platform.app.InstrumentationRegistry
import dev.qristal.android.DecodeOptions
import dev.qristal.android.ObservationPolicy
import dev.qristal.android.Point2D
import dev.qristal.android.QristalEngine
import dev.qristal.android.RecoveryTrace
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest
import kotlin.math.abs

/** Independent replay of the actual nine taps with no re-estimation of geometry.
 * Opt in with a checksummed cache. Verifying every sample is outside timed runs. */
class ApertureReplayTest {
    private fun bilinear(bytes: ByteArray, width: Int, height: Int, p: Point2D): Double {
        val u = p.x.coerceIn(0.0, width - 1.0)
        val v = p.y.coerceIn(0.0, height - 1.0)
        val x = u.toInt()
        val y = v.toInt()
        val x1 = minOf(width - 1, x + 1)
        val y1 = minOf(height - 1, y + 1)
        fun at(col: Int, row: Int) = bytes[row * width + col].toInt() and 255
        fun row(j: Int) = at(x, j) * (1.0 - (u-x)) + at(x1, j) * (u-x)
        return row(y) * (1.0 - (v-y)) + row(y1) * (v-y)
    }

    private fun sha(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { src ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val count = src.read(buffer)
                if (count < 0) break
                md.update(buffer, 0, count)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    @Test fun replayTaps() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.containsKey("apertureSet"))
        val root = File(InstrumentationRegistry.getInstrumentation().targetContext.cacheDir, "recovery-replay")
        val manifest = File(root, "hash")
        assertEquals(requireNotNull(args.getString("recoveryManifest")), sha(manifest))
        val hashes = manifest.readLines().associate { it.substringAfter("  ") to it.substringBefore("  ") }
        fun checked(name: String): File {
            require(name.matches(Regex("[a-z0-9.-]+")) && name in hashes)
            val f = File(root, name)
            assertEquals(name, hashes.getValue(name), sha(f))
            return f
        }
        val set = checked(args.getString("apertureSet") + ".tsv")
        val lines = set.readLines().map { it.split('\t') }
        val sources = lines.map { it[1] }.distinct().associateWith { checked(it) }
        val options = DecodeOptions(deadlineMs = 42, withRecovery = true)
        var hits = 0
        File(root, "aperture.tsv").bufferedWriter().use { log ->
            log.appendLine("key\tplane\tsize\tboundaries\tinitial\tfinal\tphase_us\tsample_us\tregress_us\tverify_us\tadmitted\tchanged\tmax_luma_error\tfilled\tknown_flips\tinferred_dark\tinferred_white")
            for (row in lines) {
                val w = row[3].toInt()
                val h = row[4].toInt()
                val input = ByteArray(Math.multiplyExact(w, h))
                RandomAccessFile(sources.getValue(row[1]), "r").use { it.seek(row[2].toLong()); it.readFully(input) }
                val result = QristalEngine(policy = ObservationPolicy.ADAPTIVE).use {
                    it.decodeByteArray(input, w, h, options = options)
                }
                if (result.symbols.isEmpty()) continue
                val observed = result.symbols.single().rawBytes.joinToString("") { "%02x".format(it) }
                assertEquals(row[0], row[5], observed)
                val tr = requireNotNull(result.trace)
                val trace = RecoveryTrace.fromByteArray(requireNotNull(tr.recovery).toByteArray(), tr.qrSize)
                trace.validate()
                val a = trace.aperture ?: continue
                val plane = a.source
                val pixels = when {
                    plane == null -> tr.rectifiedGray
                    trace.exposure?.accepted == true -> requireNotNull(trace.exposure).plane
                    trace.searchWindow?.inverted == true -> ByteArray(input.size) { input[it].toInt().inv().toByte() }
                    else -> input
                }
                val width = plane?.width ?: tr.rectifiedSize
                val height = plane?.height ?: tr.rectifiedSize
                // Test corpus uses native L0 frames without pyramid reduction.
                require(pixels.size == width*height)
                if (plane != null) {
                    require(width == w && height == h)
                    require(tr.rectifiedGray.isEmpty() && tr.moduleCenters.size == 2 * tr.qrSize * tr.qrSize)
                }
                require(a.changed.none { it in a.filled })
                for (i in a.filled.keys) require(tr.softLlr[trace.inputIndex(i, tr.transposed)] == 0f)
                for (i in a.admitted) require(tr.softLlr[trace.inputIndex(i, tr.transposed)] != 0f)
                var error = 0.0
                for (i in a.centers.indices) {
                    val taps = a.samples(i)
                    val intensity = taps.sumOf { bilinear(pixels, width, height, it) } / 9.0
                    error = maxOf(error, abs(intensity - a.luma[i]))
                    if (plane != null) {
                        val k = trace.inputIndex(i, tr.transposed)
                        assertEquals(taps[4].x, tr.moduleCenters[2*k].toDouble(), 0.0001)
                        assertEquals(taps[4].y, tr.moduleCenters[2*k+1].toDouble(), 0.0001)
                    }
                }
                require(error < 0.0002) { "Replayed luma disagrees by $error" }
                log.appendLine(listOf(row[0], if (plane == null) "rectified" else "l0", tr.qrSize, a.boundaries,
                    a.initialRms, a.finalRms, a.phaseUs, a.samplingUs, a.regressionUs, a.verificationUs,
                    a.admitted.size, a.changed.size, error, a.filled.size, a.changed.joinToString(","),
                    a.filled.filterValues { it }.keys.joinToString(","),
                    a.filled.filterValues { !it }.keys.joinToString(",")).joinToString("\t"))
                hits++
            }
        }
        require(hits > 0) { "This sample set did not exercise any aperture" }
    }
}
