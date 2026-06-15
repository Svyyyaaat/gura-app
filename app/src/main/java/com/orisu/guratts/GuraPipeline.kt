package com.orisu.guratts

import ai.onnxruntime.OnnxTensor
import java.io.Closeable
import java.util.Random
import kotlin.math.ln

/**
 * RVC voice conversion: ContentVec content features + YIN pitch -> Gura net_g.
 * Input is 16 kHz mono speech (from MmsTts). Output is 40 kHz mono Gura audio.
 *
 * Ported 1:1 from the validated Python reference (RVC OnnxRVC), substituting
 * YIN for the F0 method. No retrieval index is used (matches the reference).
 */
class GuraPipeline(vecPath: String, guraPath: String) : Closeable {

    private val vec = Ort.session(vecPath)
    private val net = Ort.session(guraPath)
    private val rng = Random()
    val outputSampleRate = 40000

    /** @param pitchSemitones transpose applied to F0 (Gura sits well around +7). */
    fun convert(wav16k: FloatArray, pitchSemitones: Int): FloatArray {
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
        val length = tFrames * 2      // np.repeat(embed, 2, axis=1)

        // feats[2t] = feats[2t+1] = embed[t]
        val feats = FloatArray(length * dim)
        for (t in 0 until tFrames) {
            val srcOff = t * dim
            val a = (2 * t) * dim
            val b = (2 * t + 1) * dim
            System.arraycopy(embed, srcOff, feats, a, dim)
            System.arraycopy(embed, srcOff, feats, b, dim)
        }

        // 2) F0 via YIN (hop 160 @ 16k ~= 100 fps), interpolated to `length`
        val rawF0 = Yin.f0(wav16k, sr = 16000, hop = 160, win = 1024)
        val f0 = interpTo(rawF0, length)

        // 3) pitchf (float, transposed) and coarse pitch (int 1..255)
        val scale = Math.pow(2.0, pitchSemitones / 12.0).toFloat()
        val pitchf = FloatArray(length)
        val pitch = LongArray(length)
        val melMin = (1127.0 * ln(1.0 + 50.0 / 700.0))
        val melMax = (1127.0 * ln(1.0 + 1100.0 / 700.0))
        for (i in 0 until length) {
            val v = f0[i] * scale
            pitchf[i] = v
            var mel = 1127.0 * ln(1.0 + v / 700.0)
            if (mel > 0.0) mel = (mel - melMin) * 254.0 / (melMax - melMin) + 1.0
            if (mel <= 1.0) mel = 1.0
            if (mel > 255.0) mel = 255.0
            pitch[i] = Math.rint(mel).toLong()
        }

        // 4) random excitation rnd [1,192,length]
        val rnd = FloatArray(192 * length)
        for (i in rnd.indices) rnd[i] = rng.nextGaussian().toFloat()

        // 5) net_g forward
        val phone = Ort.floatTensor(feats, longArrayOf(1, length.toLong(), dim.toLong()))
        val phoneLen = Ort.longTensor(longArrayOf(length.toLong()), longArrayOf(1))
        val pitchT = Ort.longTensor(pitch, longArrayOf(1, length.toLong()))
        val pitchfT = Ort.floatTensor(pitchf, longArrayOf(1, length.toLong()))
        val ds = Ort.longTensor(longArrayOf(0), longArrayOf(1))
        val rndT = Ort.floatTensor(rnd, longArrayOf(1, 192, length.toLong()))

        val inputs = mapOf(
            "phone" to phone,
            "phone_lengths" to phoneLen,
            "pitch" to pitchT,
            "pitchf" to pitchfT,
            "ds" to ds,
            "rnd" to rndT
        )
        try {
            net.run(inputs).use { r ->
                val (audio, _) = Ort.readFloat(r.get(0) as OnnxTensor)
                // clamp to [-1, 1]
                for (i in audio.indices) {
                    val v = audio[i]
                    audio[i] = if (v > 1f) 1f else if (v < -1f) -1f else v
                }
                return audio
            }
        } finally {
            phone.close(); phoneLen.close(); pitchT.close()
            pitchfT.close(); ds.close(); rndT.close()
        }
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
        net.close()
    }
}
