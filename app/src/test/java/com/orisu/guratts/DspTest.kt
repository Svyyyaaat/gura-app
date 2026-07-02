package com.orisu.guratts

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Host-JVM tests for the DSP that feeds RMVPE — validated against the Python
 *  reference that produced the shipped demo audio. */
class DspTest {

    @Test
    fun fftMatchesNaiveDft() {
        val n = 1024
        val fft = RealFft(n)
        val rnd = java.util.Random(42)
        val x = FloatArray(n) { rnd.nextFloat() * 2f - 1f }
        val re = x.copyOf()
        val im = FloatArray(n)
        fft.forward(re, im)
        // naive DFT at a spread of bins
        for (k in intArrayOf(0, 1, 7, 128, 300, 511, 512)) {
            var sr = 0.0
            var si = 0.0
            for (j in 0 until n) {
                val a = -2.0 * PI * j * k / n
                sr += x[j] * cos(a)
                si += x[j] * sin(a)
            }
            assertEquals("re[$k]", sr, re[k].toDouble(), 1e-2)
            assertEquals("im[$k]", si, im[k].toDouble(), 1e-2)
        }
    }

    @Test
    fun logMelMatchesPythonGolden() {
        val melBytes = javaClass.classLoader!!
            .getResourceAsStream("mel_filters_128x513.bin")!!.readBytes()
        val fb = ByteBuffer.wrap(melBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val mel = FloatArray(fb.remaining()).also { fb.get(it) }

        val golden = JSONObject(
            javaClass.classLoader!!.getResourceAsStream("golden_logmel.json")!!
                .readBytes().decodeToString()
        )
        val n = golden.getInt("n")
        val x = FloatArray(n) {
            (sin(2.0 * PI * 220.0 * it / 16000.0) +
                0.3 * sin(2.0 * PI * 1000.0 * it / 16000.0)).toFloat()
        }
        val out = MelSpectrogram(mel).compute(x)
        assertEquals(golden.getInt("frames"), out[0].size)
        val points = golden.getJSONArray("points")
        for (i in 0 until points.length()) {
            val p = points.getJSONObject(i)
            val expect = p.getDouble("value")
            val got = out[p.getInt("mel")][p.getInt("frame")].toDouble()
            assertEquals("mel=${p.getInt("mel")} frame=${p.getInt("frame")}", expect, got, 2e-3)
        }
    }

    @Test
    fun resamplerPreservesToneAndAmplitude() {
        val srIn = 24000
        val srOut = 16000
        val secs = 1.0
        val x = FloatArray((srIn * secs).toInt()) {
            (0.5 * sin(2.0 * PI * 440.0 * it / srIn)).toFloat()
        }
        val y = Resampler.resample(x, srIn, srOut)
        assertTrue("length ~ 2/3", abs(y.size - srOut * secs) < 8)
        // Goertzel power at 440 Hz vs 700 Hz (avoid edges)
        fun goertzel(sig: FloatArray, hz: Double, sr: Int): Double {
            val w = 2.0 * PI * hz / sr
            var s0: Double; var s1 = 0.0; var s2 = 0.0
            for (i in 400 until sig.size - 400) {
                s0 = sig[i] + 2.0 * cos(w) * s1 - s2
                s2 = s1; s1 = s0
            }
            return sqrt(s1 * s1 + s2 * s2 - 2.0 * cos(w) * s1 * s2)
        }
        val p440 = goertzel(y, 440.0, srOut)
        val p700 = goertzel(y, 700.0, srOut)
        assertTrue("tone survives resampling", p440 > 50.0 * p700)
        // amplitude preserved within 5%
        var peak = 0f
        for (i in 400 until y.size - 400) peak = maxOf(peak, abs(y[i]))
        assertEquals(0.5, peak.toDouble(), 0.025)
    }

    @Test
    fun edgeDrmTokenShape() {
        val tok = EdgeTts.secMsGec()
        assertEquals(64, tok.length)
        assertTrue(tok.all { it.isDigit() || it in 'A'..'F' })
    }
}
