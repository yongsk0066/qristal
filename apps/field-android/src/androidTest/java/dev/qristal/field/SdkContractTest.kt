package dev.qristal.field

import android.graphics.Bitmap
import dev.qristal.android.*
import java.nio.ByteBuffer
import org.junit.Assert.*
import org.junit.Test

class SdkContractTest {
    @Test fun configuredPolicyOpensAndReturnsReceiptsOnHitsAndMisses() {
        QristalEngine(policy = ObservationPolicy.valueOf(BuildConfig.OBSERVATION)).use { engine ->
            val message = "QRISTAL-POLICY"
            val qr = engine.encode(message)
            val w = (qr.size + 8) * 4
            val luma = ByteArray(w * w) { i ->
                val x = i % w / 4 - 4
                val y = i / w / 4 - 4
                val black = x in 0 until qr.size && y in 0 until qr.size &&
                    qr.modules[y * qr.size + x].toInt() != 0
                if (black) 0 else -1
            }
            val options = DecodeOptions(deadlineMs = 0, withRecovery = true)
            val hit = engine.decodeByteArray(luma, w, w, options = options)
            assertEquals(message, hit.symbols.single().text)
            val trace = requireNotNull(hit.trace)
            assertEquals(2, trace.wireRevision)
            assertEquals(qr.size * qr.size, trace.softLlr.size)
            requireNotNull(trace.recovery).validate()
            val miss = engine.decodeByteArray(ByteArray(w * w), w, w, options = options)
            assertTrue(miss.symbols.isEmpty())
            val receipt = requireNotNull(miss.trace?.recovery)
            receipt.validate()
            val metrics = receipt.metrics()
            val intervals = metrics.getJSONArray("intervals")
            assertEquals(receipt.schedule.omittedIntervals, metrics.getInt("omittedIntervals"))
            assertEquals(receipt.schedule.intervals.size, intervals.length())
            receipt.schedule.intervals.forEachIndexed { index, work ->
                val logged = intervals.getJSONObject(index)
                assertEquals(work.work, logged.getString("work"))
                assertEquals(work.channel, logged.getString("channel"))
                assertEquals(work.startUs, logged.getLong("startUs"))
                assertEquals(work.durationUs, logged.getLong("durationUs"))
            }
            val offers = receipt.admissionLog
            assertEquals(offers != null, metrics.has("admissionLog"))
            if (offers != null) {
                val log = metrics.getJSONObject("admissionLog")
                assertEquals(offers.omitted, log.getInt("omitted"))
                val rows = log.getJSONArray("entries")
                assertEquals(offers.entries.size, rows.length())
                offers.entries.forEachIndexed { index, offer ->
                    val row = rows.getJSONObject(index)
                    assertEquals(offer.seq, row.getLong("seq"))
                    assertEquals(offer.reason, row.getString("reason"))
                    assertEquals(offer.gateUs, row.getLong("gateUs"))
                    assertEquals(offer.frameRemainingUs, row.getLong("frameRemainingUs"))
                }
            }
        }
    }

    @Test fun compiledAarHonorsInputPositionAndReportsTheWinningSamples() {
        val engine = QristalEngine()
        try {
            val msg = "QRISTAL-SDK"
            val qr = engine.encode(msg)
            val n = qr.size
            val w = n+8
            val offset = 7
            val stride = 2*w+3
            val plane = ByteBuffer.allocateDirect(offset+w*stride)
            val argb = IntArray(w*w)
            for (row in 0 until w) for (col in 0 until w) {
                val dark = row in 4 until n+4 && col in 4 until n+4 && qr.modules[(row-4)*n+col-4].toInt() != 0
                plane.put(offset+row*stride+col*2, (if (dark) 0 else 255).toByte())
                argb[row*w+col] = if (dark) android.graphics.Color.BLACK else android.graphics.Color.WHITE
            }
            plane.position(offset)
            val options = DecodeOptions(deadlineMs = 0, withTrace = true)
            val result = engine.decodeDirectPlane(plane,w,w,stride,2,options=options)
            assertEquals(msg,result.symbols.single().text)
            val trace = requireNotNull(result.trace)
            assertEquals(2*n*n, trace.moduleCenters.size)
            for (i in 0 until n*n) {
                val x = trace.moduleCenters[2*i].toInt()
                val y = trace.moduleCenters[2*i+1].toInt()
                assertTrue(x in 0 until w && y in 0 until w)
                assertEquals(argb[y*w+x] == android.graphics.Color.BLACK,trace.softLlr[i] < 0f)
            }
            val compact = DecodeOptions(deadlineMs = 0, withGeometry = true)
            val hit = engine.decodeDirectPlane(plane,w,w,stride,2,options=compact)
            val spatial = requireNotNull(hit.trace)
            assertEquals(msg, hit.symbols.single().text)
            assertEquals(hit.symbols.single().channel, spatial.winningChannel)
            assertNull(spatial.conditioned)
            assertTrue(spatial.finders.isEmpty() && spatial.softLlr.isEmpty() && spatial.rectifiedGray.isEmpty())
            assertArrayEquals(trace.moduleCenters, spatial.moduleCenters, 0f)
            assertNull(engine.decodeByteArray(ByteArray(64*64),64,64, options=compact).trace)
            val sampled = DecodeOptions(deadlineMs = 0, withSamples = true)
            val winner = requireNotNull(engine.decodeDirectPlane(plane,w,w,stride,2,options=sampled).trace)
            assertEquals(1, winner.wireRevision)
            assertEquals(SamplingSource.DIRECT, winner.sampling)
            assertNull(winner.conditioned)
            assertEquals(0, winner.rectifiedSize)
            assertTrue(winner.rectifiedGray.isEmpty())
            assertArrayEquals(trace.moduleCenters, winner.moduleCenters, 0f)
            assertArrayEquals(trace.softLlr, winner.softLlr, 0f)
            assertArrayEquals(trace.unmaskedBits, winner.unmaskedBits)
            assertNull(engine.decodeByteArray(ByteArray(64*64),64,64,options=sampled).trace)
            val bitmap = Bitmap.createBitmap(argb,w,w,Bitmap.Config.ARGB_8888)
            try { assertEquals(msg, engine.decodeBitmap(bitmap,options).symbols.single().text) }
            finally { bitmap.recycle() }
            plane.limit(offset+5)
            assertThrows(IllegalArgumentException::class.java) { engine.decodeDirectPlane(plane,w,w,stride,2) }
            assertThrows(IllegalArgumentException::class.java) { engine.decodeByteArray(byteArrayOf(),w,w) }
            assertTrue(engine.decodeByteArray(ByteArray(64*64),64,64).symbols.isEmpty())
        } finally {
            engine.close()
        }
        engine.requestAbort()
        engine.close()
        assertThrows(EngineClosedException::class.java) { engine.encode("closed") }
    }
    @Test fun closingAnEngineWhileCallsAreActiveReleasesQueuedWorkers() {
        val workers = java.util.concurrent.Executors.newFixedThreadPool(3)
        try {
            repeat(12) {
                val engine = QristalEngine()
                val barrier = java.util.concurrent.CyclicBarrier(4)
                val calls = (0 until 2).map {
                    workers.submit {
                        barrier.await()
                        try { engine.decodeByteArray(ByteArray(384*384),384,384) }
                        catch (_: EngineClosedException) {}
                    }
                }
                val abort = workers.submit { barrier.await(); repeat(32) { engine.requestAbort() } }
                barrier.await()
                engine.close()
                for (f in calls + abort) f.get(5,java.util.concurrent.TimeUnit.SECONDS)
                assertThrows(EngineClosedException::class.java) { engine.encode("closed") }
            }
        } finally { workers.shutdownNow() }
    }
}
