package com.orisu.guratts

import ai.onnxruntime.OnnxTensor
import java.io.Closeable
import java.util.Random
import kotlin.math.ln
import kotlin.math.roundToLong

/**
 * RVC voice conversion: ContentVec content features + RMVPE pitch -> Gura net_g.
 * Input 16 kHz mono speech, output 40 kHz mono Gura audio.
 *
 * Matches RVC's canonical inference (not the buggy community ONNX script):
 *  - excitation noise scaled by 0.66666 (models.py); full-scale noise causes rasp
 *  - F0 median-filtered with kernel 3 (pipeline.py filter_radius)
 *  - input reflect-padded 0.3 s per side, output trimmed proportionally,
 *    to avoid boundary artifacts on each chunk
 */
class GuraPipeline(
    vecPath: String,
    private val rmvpe: Rmvpe
) : Closeable {

    companion object {
        const val NOISE_SCALE = 0.66666f
        const val PAD_16K = 4800 // 0.3 s
    }

    private val vec = Ort.session(vecPath)
    private var net: ai.onnxruntime.OrtSession? = null
    private var netPath: String? = null
    private val rng = Random()
    val outputSampleRate = 40000

    /** Load (or switch) the target voice model. */
    fun loadVoiceModel(path: String) {
        if (path == netPath) return
        net?.close()
        net = Ort.session(path)
        netPath = path
    }

    /** @param pitchSemitones transpose applied to F0. */
    fun convert(wav16kIn: FloatArray, pitchSemitones: Int): FloatArray {
        val netg = net ?: throw IllegalStateException("voice model not loaded")

        // reflect-pad input against chunk-edge artifacts
        val p = minOf(PAD_16K, wav16kIn.size - 2)
        val wav16k = FloatArray(wav16kIn.size + 2 * p)
        for (i in 0 until p) wav16k[i] = wav16kIn[p - i]
        System.arraycopy(wav16kIn, 0, wav16k, p, wav16kIn.size)
        for (i in 0 until p) wav16k[p + wav16kIn.size + i] = wav16kIn[wav16kIn.size - 2 - i]

        // 1) ContentVec features: [1,1,N] -> embed [1, T, 768]
        val (embed, embShape) = run {
            val src = Ort.floatTensor(wav16k, longArrayOf(1, 1, wav16k.size.toLong()))
            src.use {
                vec.run(mapOf("source" to src)).use { r ->
                    Ort.readFloat(r.get(0) as OnnxTensor)
                }
            }
        }
        val tFrames = embShape[1].toInt()
        val dim = embShape[2].toInt() // 768
        val length = tFrames * 2      // repeat each frame twice (50 -> 100 fps)

        val feats = FloatArray(length * dim)
        for (t in 0 until tFrames) {
            val srcOff = t * dim
            System.arraycopy(embed, srcOff, feats, (2 * t) * dim, dim)
            System.arraycopy(embed, srcOff, feats, (2 * t + 1) * dim, dim)
        }

        // 2) F0 via RMVPE (100 fps), median filter 3, interpolate to `length`
        val rawF0 = medfilt3(rmvpe.f0(wav16k))
        val f0 = interpTo(rawF0, length)

        // 3) pitchf (float, transposed) and coarse pitch (int 1..255)
        val scale = Math.pow(2.0, pitchSemitones / 12.0).toFloat()
        val pitchf = FloatArray(length)
        val pitch = LongArray(length)
        val melMin = 1127.0 * ln(1.0 + 50.0 / 700.0)
        val melMax = 1127.0 * ln(1.0 + 1100.0 / 700.0)
        for (i in 0 until length) {
            val v = f0[i] * scale
            pitchf[i] = v
            var mel = 1127.0 * ln(1.0 + v / 700.0)
            if (mel > 0.0) mel = (mel - melMin) * 254.0 / (melMax - melMin) + 1.0
            if (mel <= 1.0) mel = 1.0
            if (mel > 255.0) mel = 255.0
            pitch[i] = mel.roundToLong()
        }

        // 4) excitation noise at canonical 0.66666 scale
        val rnd = FloatArray(192 * length)
        for (i in rnd.indices) rnd[i] = rng.nextGaussian().toFloat() * NOISE_SCALE

        // 5) net_g forward
        val phone = Ort.floatTensor(feats, longArrayOf(1, length.toLong(), dim.toLong()))
        val phoneLen = Ort.longTensor(longArrayOf(length.toLong()), longArrayOf(1))
        val pitchT = Ort.longTensor(pitch, longArrayOf(1, length.toLong()))
        val pitchfT = Ort.floatTensor(pitchf, longArrayOf(1, length.toLong()))
        val ds = Ort.longTensor(longArrayOf(0), longArrayOf(1))
        val rndT = Ort.floatTensor(rnd, longArrayOf(1, 192, length.toLong()))

        try {
            netg.run(
                mapOf(
                    "phone" to phone, "phone_lengths" to phoneLen,
                    "pitch" to pitchT, "pitchf" to pitchfT,
                    "ds" to ds, "rnd" to rndT
                )
            ).use { r ->
                val (audio, _) = Ort.readFloat(r.get(0) as OnnxTensor)
                // trim the padding proportionally, clamp to [-1, 1]
                val trim = (p.toDouble() / wav16k.size * audio.size).toInt()
                val out = FloatArray(audio.size - 2 * trim)
                for (i in out.indices) {
                    val v = audio[trim + i]
                    out[i] = if (v > 1f) 1f else if (v < -1f) -1f else v
                }
                return out
            }
        } finally {
            phone.close(); phoneLen.close(); pitchT.close()
            pitchfT.close(); ds.close(); rndT.close()
        }
    }

    private fun medfilt3(x: FloatArray): FloatArray {
        if (x.size < 3) return x
        val out = FloatArray(x.size)
        out[0] = x[0]
        out[x.size - 1] = x[x.size - 1]
        for (i in 1 until x.size - 1) {
            val a = x[i - 1]; val b = x[i]; val c = x[i + 1]
            out[i] = maxOf(minOf(a, b), minOf(maxOf(a, b), c)) // median of 3
        }
        return out
    }

    private fun interpTo(src: FloatArray, target: Int): FloatArray {
        if (src.isEmpty()) return FloatArray(target)
        if (src.size == target) return src
        val out = FloatArray(target)
        if (target == 1) { out[0] = src[0]; return out }
        val ratio = (src.size - 1).toFloat() / (target - 1).toFloat()
        for (i in 0 until target) {
            val pos = i * ratio
            val lo = pos.toInt()
            val hi = minOf(lo + 1, src.size - 1)
            val frac = pos - lo
            out[i] = src[lo] * (1f - frac) + src[hi] * frac
        }
        return out
    }

    override fun close() {
        vec.close()
        net?.close()
        rmvpe.close()
    }
}
