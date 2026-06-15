package com.orisu.guratts

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

/**
 * Ensures all model files are present in the app's files dir:
 *  - Gura net_g: bundled in the APK as split asset parts, concatenated here.
 *  - MMS TTS + ContentVec: downloaded once from public HuggingFace mirrors
 *    (free, no API key, no rate limiting), then used fully offline.
 */
class ModelManager(private val ctx: Context) {

    companion object {
        const val MMS_URL = "https://huggingface.co/Xenova/mms-tts-eng/resolve/main/onnx/model.onnx"
        const val VEC_URL = "https://huggingface.co/DogManTC/test-rvc-onnx/resolve/main/vec-768-layer-12.onnx"
        const val MMS_BYTES = 114_258_806L
        const val VEC_BYTES = 377_655_729L
        val GURA_PARTS = listOf(
            "models/gura_talk_v2.onnx.part00",
            "models/gura_talk_v2.onnx.part01",
            "models/gura_talk_v2.onnx.part02"
        )
    }

    val guraPath: String get() = File(ctx.filesDir, "gura_talk_v2.onnx").absolutePath
    val mmsPath: String get() = File(ctx.filesDir, "mms_model.onnx").absolutePath
    val vecPath: String get() = File(ctx.filesDir, "vec.onnx").absolutePath

    fun vocabJson(): String =
        ctx.assets.open("mms/vocab.json").bufferedReader().use { it.readText() }

    fun interface Progress {
        fun update(message: String, fraction: Float)
    }

    /** Idempotent. Throws on hard failure (e.g. no network on first run). */
    fun ensureModels(progress: Progress) {
        // 1) Gura: concatenate bundled asset parts.
        val gura = File(guraPath)
        if (!gura.exists() || gura.length() < 100_000_000L) {
            progress.update("Preparing Gura voice model…", 0f)
            FileOutputStream(gura).use { out ->
                var done = 0L
                val total = 110_376_127L
                for (part in GURA_PARTS) {
                    ctx.assets.open(part).use { input ->
                        val buf = ByteArray(1 shl 20)
                        while (true) {
                            val r = input.read(buf)
                            if (r < 0) break
                            out.write(buf, 0, r)
                            done += r
                            progress.update("Preparing Gura voice model…", done.toFloat() / total)
                        }
                    }
                }
            }
        }

        // 2) MMS TTS model.
        ensureDownload(File(mmsPath), MMS_URL, MMS_BYTES, "Downloading TTS model (MMS)…", progress)

        // 3) ContentVec.
        ensureDownload(File(vecPath), VEC_URL, VEC_BYTES, "Downloading voice encoder…", progress)
    }

    fun ready(): Boolean =
        File(guraPath).length() > 100_000_000L &&
            File(mmsPath).length() > 50_000_000L &&
            File(vecPath).length() > 200_000_000L

    private fun ensureDownload(
        dest: File,
        url: String,
        expected: Long,
        label: String,
        progress: Progress
    ) {
        if (dest.exists() && dest.length() >= expected - 4096) return
        progress.update(label, 0f)
        val tmp = File(dest.absolutePath + ".part")
        var conn = URL(url).openConnection() as HttpURLConnection
        try {
            conn.connectTimeout = 30000
            conn.readTimeout = 60000
            conn.instanceFollowRedirects = true
            conn.connect()
            // Manually follow a redirect to a different host/protocol if needed.
            var redirects = 0
            while (conn.responseCode in 300..399 && redirects < 5) {
                val loc = conn.getHeaderField("Location") ?: break
                conn.disconnect()
                conn = URL(loc).openConnection() as HttpURLConnection
                conn.connectTimeout = 30000
                conn.readTimeout = 60000
                conn.connect()
                redirects++
            }
            val total = if (conn.contentLengthLong > 0) conn.contentLengthLong else expected
            conn.inputStream.use { input ->
                FileOutputStream(tmp).use { out ->
                    val buf = ByteArray(1 shl 20)
                    var done = 0L
                    var lastPct = -1
                    while (true) {
                        val r = input.read(buf)
                        if (r < 0) break
                        out.write(buf, 0, r)
                        done += r
                        val pct = ((done * 100) / total).toInt()
                        if (pct != lastPct) {
                            lastPct = pct
                            progress.update(label, done.toFloat() / total)
                        }
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
        if (!tmp.renameTo(dest)) {
            tmp.copyTo(dest, overwrite = true)
            tmp.delete()
        }
    }
}
