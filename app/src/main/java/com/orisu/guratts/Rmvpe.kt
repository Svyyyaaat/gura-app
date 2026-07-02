package com.orisu.guratts

import ai.onnxruntime.OnnxTensor
import java.io.Closeable
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * RMVPE pitch estimator (ONNX). Mirrors RVC's implementation exactly:
 * log-mel {sr 16k, n_fft/win 1024, hop 160, 128 mels, fmin 30, fmax 8000,
 * HTK scale, magnitude STFT, periodic hann, reflect-pad center, clamp 1e-5},
 * time padded to a multiple of 32 frames, salience decoded by a weighted
 * average of cents over ±4 bins around the argmax, threshold 0.03.
 * Validated against librosa.pyin (median error < 3 Hz on speech).
 */
class Rmvpe(modelPath: String, melBasis: FloatArray) : Closeable {

    companion object {
        const val N_FFT = 1024
        const val HOP = 160
        const val N_MELS = 128
        const val N_BINS = N_FFT / 2 + 1 // 513
        const val THRESHOLD = 0.03f
    }

    private val session = Ort.session(modelPath)
    private val melSpec = MelSpectrogram(melBasis)
    private val cents = DoubleArray(360) { 20.0 * it + 1997.3794084376191 }

    /** F0 at 100 fps for 16 kHz input; 0 = unvoiced. */
    fun f0(x16k: FloatArray): FloatArray {
        val logMel = melSpec.compute(x16k) // [128][T]
        val t = logMel[0].size
        val tPad = 32 * ((t - 1) / 32 + 1)

        // input tensor [1, 128, tPad], zero-padded on the right like RVC
        val data = FloatArray(N_MELS * tPad)
        for (m in 0 until N_MELS) {
            System.arraycopy(logMel[m], 0, data, m * tPad, t)
        }
        val input = Ort.floatTensor(data, longArrayOf(1, N_MELS.toLong(), tPad.toLong()))
        val hidden: FloatArray
        input.use {
            session.run(mapOf("input" to input)).use { r ->
                val (h, shape) = Ort.readFloat(r.get(0) as OnnxTensor)
                require(shape[2].toInt() == 360) { "unexpected rmvpe output ${shape.toList()}" }
                hidden = h // [1, tPad, 360] flattened
            }
        }

        val out = FloatArray(t)
        for (frame in 0 until t) {
            val off = frame * 360
            var best = 0
            var maxSal = 0f
            for (b in 0 until 360) {
                val v = hidden[off + b]
                if (v > maxSal) { maxSal = v; best = b }
            }
            if (maxSal <= THRESHOLD) continue
            var num = 0.0
            var den = 0.0
            for (d in -4..4) {
                val b = best + d
                if (b < 0 || b >= 360) continue // matches RVC's zero padding of salience
                val s = hidden[off + b].toDouble()
                num += s * cents[b]
                den += s
            }
            val centsPred = num / den
            out[frame] = (10.0 * Math.pow(2.0, centsPred / 1200.0)).toFloat()
        }
        return out
    }

    override fun close() = session.close()
}

/**
 * Log-mel spectrogram matching RVC's RMVPE front-end (see Rmvpe docs).
 * Pure JVM math — covered by host unit tests against the Python reference.
 */
class MelSpectrogram(private val mel: FloatArray) {
    private val hann =
        FloatArray(Rmvpe.N_FFT) { 0.5f * (1f - cos(2.0 * Math.PI * it / Rmvpe.N_FFT).toFloat()) }
    private val fft = RealFft(Rmvpe.N_FFT)

    init {
        require(mel.size == Rmvpe.N_MELS * Rmvpe.N_BINS) { "mel basis must be 128x513 floats" }
    }

    /** Returns [128][1 + N/160]. */
    fun compute(x: FloatArray): Array<FloatArray> {
        val nfft = Rmvpe.N_FFT
        val nbins = Rmvpe.N_BINS
        val nmels = Rmvpe.N_MELS
        val pad = nfft / 2
        val n = x.size
        val xp = FloatArray(n + 2 * pad)
        for (i in 0 until pad) xp[i] = x[pad - i]                 // reflect head
        System.arraycopy(x, 0, xp, pad, n)
        for (i in 0 until pad) xp[pad + n + i] = x[n - 2 - i]     // reflect tail
        val frames = 1 + n / Rmvpe.HOP
        val out = Array(nmels) { FloatArray(frames) }
        val re = FloatArray(nfft)
        val im = FloatArray(nfft)
        val mag = FloatArray(nbins)
        for (f in 0 until frames) {
            val start = f * Rmvpe.HOP
            for (i in 0 until nfft) {
                re[i] = xp[start + i] * hann[i]
                im[i] = 0f
            }
            fft.forward(re, im)
            for (b in 0 until nbins) mag[b] = sqrt(re[b] * re[b] + im[b] * im[b])
            for (m in 0 until nmels) {
                var acc = 0f
                val row = m * nbins
                for (b in 0 until nbins) acc += mel[row + b] * mag[b]
                out[m][f] = ln(max(acc, 1e-5f))
            }
        }
        return out
    }
}

/** In-place iterative radix-2 complex FFT (n must be a power of two). */
class RealFft(private val n: Int) {
    private val cosT = FloatArray(n / 2)
    private val sinT = FloatArray(n / 2)
    private val rev = IntArray(n)

    init {
        require(Integer.bitCount(n) == 1) { "n must be a power of 2" }
        for (i in 0 until n / 2) {
            cosT[i] = cos(2.0 * Math.PI * i / n).toFloat()
            sinT[i] = sin(2.0 * Math.PI * i / n).toFloat()
        }
        val bits = Integer.numberOfTrailingZeros(n)
        for (i in 0 until n) rev[i] = Integer.reverse(i) ushr (32 - bits)
    }

    fun forward(re: FloatArray, im: FloatArray) {
        for (i in 0 until n) {
            val j = rev[i]
            if (j > i) {
                var t = re[i]; re[i] = re[j]; re[j] = t
                t = im[i]; im[i] = im[j]; im[j] = t
            }
        }
        var len = 2
        while (len <= n) {
            val half = len / 2
            val step = n / len
            var i = 0
            while (i < n) {
                var k = 0
                for (j in i until i + half) {
                    // twiddle w = e^{-2*pi*i*k/n} = (cosT[k], -sinT[k])
                    val wr = cosT[k]
                    val wi = -sinT[k]
                    val vr = re[j + half] * wr - im[j + half] * wi
                    val vi = re[j + half] * wi + im[j + half] * wr
                    re[j + half] = re[j] - vr
                    im[j + half] = im[j] - vi
                    re[j] += vr
                    im[j] += vi
                    k += step
                }
                i += len
            }
            len = len shl 1
        }
    }
}
