package dev.qristal.field

import androidx.test.platform.app.InstrumentationRegistry
import android.os.SystemClock
import android.os.Process
import android.os.PowerManager
import dev.qristal.android.DecodeOptions
import dev.qristal.android.QristalEngine
import java.io.File
import java.security.MessageDigest
import org.junit.Assert.*
import org.junit.Test

/** Opt-in ordered Gray8 regression. Frames share one expected byte string.
 * The engine resets between independently acquired runs. Output excludes payloads. */
class SeriesReplayTest {
    @Test fun replay() {
        val args = InstrumentationRegistry.getArguments()
        org.junit.Assume.assumeTrue(args.containsKey("seriesSha256"))
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val dir = ctx.cacheDir
        val blob = File(dir, "audit-series.gray8")
        val groups = args.getString("groups")!!.split(",").map { it.toInt() }
        val side = args.getString("side")!!.toInt()
        val frame = ByteArray(side*side)
        val payload = args.getString("expected")!!.toByteArray()
        val power = ctx.getSystemService(PowerManager::class.java)
        fun thermal() = if (android.os.Build.VERSION.SDK_INT >= 29) power.currentThermalStatus else -1
        val digest = MessageDigest.getInstance("SHA-256")
        blob.inputStream().buffered().use { input ->
            val chunk = ByteArray(65536)
            while (true) {
                val read = input.read(chunk)
                if (read < 0) break
                digest.update(chunk,0,read)
            }
        }
        assertEquals(args.getString("seriesSha256"), digest.digest().joinToString("") { "%02x".format(it) })
        assertEquals(groups.sum().toLong()*frame.size, blob.length())
        val samples = args.getString("samples") == "1"
        val constructor = DecodeOptions::class.java.constructors.single { it.parameterCount == if (samples) 5 else 4 }
        var wrong = 0
        File(dir, "audit-result.tsv").bufferedWriter().use { out ->
            out.appendLine("budget\tgroup\tindex\twall_us\tcpu_ms\tthermal\tcount\twrong\tchannel")
            for (ms in args.getString("budgets")!!.split(",").map { it.toInt() }) {
                val options = (if (samples) constructor.newInstance(ms,1,false,false,true)
                    else constructor.newInstance(ms,1,false,true)) as DecodeOptions
                blob.inputStream().use { stream ->
                    val input = java.io.DataInputStream(stream)
                    groups.forEachIndexed { group, count ->
                        QristalEngine().use { engine ->
                            repeat(count) { index ->
                                input.readFully(frame)
                                val cpu = Process.getElapsedCpuTime()
                                val start = SystemClock.elapsedRealtimeNanos()
                                val r = engine.decodeByteArray(frame,side,side,options=options)
                                val us = (SystemClock.elapsedRealtimeNanos()-start)/1000
                                val cpuMs = Process.getElapsedCpuTime()-cpu
                                val bad = r.symbols.count { !it.rawBytes.contentEquals(payload) }
                                wrong += bad
                                out.appendLine(listOf(ms,group,index,us,cpuMs,thermal(),r.symbols.size,bad,
                                    r.symbols.firstOrNull()?.channel ?: "-").joinToString("\t"))
                            }
                        }
                    }
                }
            }
        }
        assertEquals(0,wrong)
    }
}
