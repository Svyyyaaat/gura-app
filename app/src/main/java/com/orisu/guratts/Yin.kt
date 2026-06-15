package com.orisu.guratts

/**
 * YIN fundamental-frequency estimator. Mirrors the numpy reference validated
 * against librosa.pyin (median abs error a few Hz on voiced frames), which is
 * well within tolerance for RVC's NSF pitch source.
 *
 * Returns one f0 value per frame (0 for unvoiced) at the given hop.
 */
object Yin {
    fun f0(
        x: FloatArray,
        sr: Int = 16000,
        hop: Int = 160,
        win: Int = 1024,
        fmin: Float = 65f,
        fmax: Float = 1200f,
        threshold: Float = 0.15f
    ): FloatArray {
        val tauMin = maxOf(2, (sr / fmax).toInt())
        val tauMax = minOf(win / 2, (sr / fmin).toInt())
        val n = x.size
        val nFrames = if (n < win) 1 else 1 + (n - win) / hop
        val out = FloatArray(nFrames)

        val d = FloatArray(tauMax + 1)
        val cmnd = FloatArray(tauMax + 1)
        val frame = FloatArray(win)

        for (i in 0 until nFrames) {
            val start = i * hop
            // copy frame with zero padding at the tail
            for (j in 0 until win) {
                val idx = start + j
                frame[j] = if (idx < n) x[idx] else 0f
            }
            // difference function
            for (tau in 1..tauMax) {
                var sum = 0f
                val lim = win - tau
                var j = 0
                while (j < lim) {
                    val diff = frame[j] - frame[j + tau]
                    sum += diff * diff
                    j++
                }
                d[tau] = sum
            }
            // cumulative mean normalized difference
            cmnd[0] = 1f
            var running = 0f
            for (tau in 1..tauMax) {
                running += d[tau]
                cmnd[tau] = if (running > 0f) d[tau] * tau / running else 1f
            }
            // absolute threshold
            var tau = -1
            var t = tauMin
            while (t < tauMax) {
                if (cmnd[t] < threshold) {
                    while (t + 1 < tauMax && cmnd[t + 1] < cmnd[t]) t++
                    tau = t
                    break
                }
                t++
            }
            if (tau == -1) {
                // fallback: global minimum in the search range
                var best = tauMin
                for (k in tauMin until tauMax) if (cmnd[k] < cmnd[best]) best = k
                if (cmnd[best] > 0.6f) {
                    out[i] = 0f
                    continue
                }
                tau = best
            }
            // parabolic interpolation around tau
            var tauF = tau.toFloat()
            if (tau in 2 until tauMax - 1) {
                val a = cmnd[tau - 1]
                val b = cmnd[tau]
                val c = cmnd[tau + 1]
                val denom = a + c - 2f * b
                if (denom != 0f) tauF = tau + 0.5f * (a - c) / denom
            }
            out[i] = if (tauF > 0f) sr / tauF else 0f
        }
        return out
    }
}
