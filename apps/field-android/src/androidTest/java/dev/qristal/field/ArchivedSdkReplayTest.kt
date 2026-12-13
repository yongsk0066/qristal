package dev.qristal.field

import dev.qristal.android.*
import java.nio.ByteBuffer
import org.junit.Assert.*
import org.junit.Test

class ArchivedSdkReplayTest {
    /** Optional same-image A/B using a packed Gray8 fixture in the target application's cache. */
    @Test fun archivedGray8ThroughPublishedSdk() {
        val args = androidx.test.platform.app.InstrumentationRegistry.getArguments()
        org.junit.Assume.assumeTrue(args.containsKey("fixtureSha256"))
        val dir = androidx.test.platform.app.InstrumentationRegistry.getInstrumentation().targetContext.cacheDir
        val pixels = java.io.File(dir, "qristal-fixture.gray8").readBytes()
        fun digest(data: ByteArray) = java.security.MessageDigest.getInstance("SHA-256").digest(data).joinToString("") { "%02x".format(it) }
        assertEquals(args.getString("fixtureSha256"), digest(pixels))
        val w = requireNotNull(args.getString("fixtureWidth")).toInt()
        val h = requireNotNull(args.getString("fixtureHeight")).toInt()
        val expected = requireNotNull(args.getString("payloadSha256"))
        assertEquals(w*h, pixels.size)
        val reports = org.json.JSONArray()
        QristalEngine().use { engine ->
            for (deadline in listOf(42,0)) {
                repeat(if (deadline == 42) 10 else 1) {
                    val start = android.os.SystemClock.elapsedRealtimeNanos()
                    val result = engine.decodeByteArray(pixels,w,h,options=DecodeOptions(deadlineMs=deadline,withTrace=deadline==0,withSamples=deadline==42))
                    val wallUs = (android.os.SystemClock.elapsedRealtimeNanos()-start)/1000
                    val hashes = result.symbols.map { digest(it.rawBytes) }
                    reports.put(org.json.JSONObject().put("deadlineMs",deadline).put("wallUs",wallUs)
                        .put("exact",expected in hashes).put("wrong",hashes.any { it!=expected })
                        .put("channels",org.json.JSONArray(result.symbols.map { it.channel })))
                    assertTrue(hashes.all { it == expected })
                    val traceInfo = result.trace
                    if (hashes.isNotEmpty()) {
                        val t = requireNotNull(traceInfo)
                        assertEquals(t.qrSize*t.qrSize, t.softLlr.size)
                        assertNotEquals(SamplingSource.UNKNOWN, t.sampling)
                        if (t.sampling == SamplingSource.RECTIFIED) {
                            assertTrue(t.rectifiedGray.isNotEmpty())
                            assertEquals(t.rectifiedSize*t.rectifiedSize,t.rectifiedGray.size)
                        } else {
                            assertTrue(t.rectifiedGray.isEmpty())
                            assertEquals(0, t.rectifiedSize)
                        }
                        reports.getJSONObject(reports.length()-1)
                            .put("sampler", t.sampling.name).put("rasterBytes", t.rectifiedGray.size)
                            .put("centers",t.moduleCenters.size/2).put("llr",t.softLlr.size)
                    } else if (deadline != 0) assertNull(traceInfo)
                    if (deadline == 0) {
                        if (args.getString("allowOfflineMiss") != "1") {
                            assertEquals(listOf(expected),hashes)
                        }
                        if (hashes.isNotEmpty() && args.getString("winningCenters") == "1") {
                            val trace = requireNotNull(result.trace)
                            assertEquals(2*trace.qrSize*trace.qrSize,trace.moduleCenters.size)
                            assertEquals(trace.qrSize*trace.qrSize, trace.softLlr.size)
                            listOf("xy" to trace.moduleCenters,"llr" to trace.softLlr).forEach { (key, data) ->
                                val bytes = ByteBuffer.allocate(4*data.size).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                                data.forEach { value -> bytes.putFloat(value) }
                                java.io.File(dir,"qristal-fixture-$key.f32le").writeBytes(bytes.array())
                            }
                        }
                    }
                }
            }
        }
        java.io.File(dir, "qristal-fixture-result.json").writeText(reports.toString())
    }

}
