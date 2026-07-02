package com.orisu.guratts

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Ensures all model files are present in the app's files dir:
 *  - Gura voice models (net_g): bundled in the APK as split asset parts,
 *    concatenated here on first run.
 *  - ContentVec + RMVPE: downloaded once from public HuggingFace mirrors
 *    (free, no API key), then used fully offline.
 * Edge TTS needs no model download (network service).
 */
class ModelManager(private val ctx: Context) {

    companion object {
        const val VEC_URL =
            "https://huggingface.co/DogManTC/test-rvc-onnx/resolve/main/vec-768-layer-12.onnx"
        const val VEC_BYTES = 377_655_729L
        const val RMVPE_URL =
            "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx"
        const val RMVPE_BYTES = 361_688_443L
        const val GURA_BYTES = 110_376_127L

        /** Voice models bundled as split assets: display name -> asset base name. */
        val VOICE_MODELS = linkedMapOf(
            "GuraTalkV2" to "gura_talk_v2",
            "GuraWhisperV4 (660ep)" to "gura_whisper_v4"
        )
    }

    val vecPath: String get() = File(ctx.filesDir, "vec.onnx").absolutePath
    val rmvpePath: String get() = File(ctx.filesDir, "rmvpe.onnx").absolutePath
    fun voiceModelPath(base: String): String =
        File(ctx.filesDir, "$base.onnx").absolutePath

    /** 128x513 float32 LE mel filterbank (HTK scale) shipped in assets. */
    fun melBasis(): FloatArray {
        val bytes = ctx.assets.open("dsp/mel_filters_128x513.bin").use { it.readBytes() }
        val fb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val out = FloatArray(fb.remaining())
        fb.get(out)
        return out
    }

    fun interface Progress {
        fun update(message: String, fraction: Float)
    }

    /** Idempotent. Throws on hard failure (e.g. no network on first run). */
    fun ensureModels(progress: Progress) {
        // Clean up files from the previous app version.
        File(ctx.filesDir, "mms_model.onnx").delete()

        for ((label, base) in VOICE_MODELS) {
            val dest = File(voiceModelPath(base))
            if (dest.length() < GURA_BYTES) {
                assembleParts(dest, base, "Preparing $label…", progress)
            }
        }
        ensureDownload(File(vecPath), VEC_URL, VEC_BYTES, "Downloading voice encoder…", progress)
        ensureDownload(File(rmvpePath), RMVPE_URL, RMVPE_BYTES, "Downloading pitch model…", progress)
    }

    fun ready(): Boolean =
        VOICE_MODELS.values.all { File(voiceModelPath(it)).length() >= GURA_BYTES } &&
            File(vecPath).length() > 200_000_000L &&
            File(rmvpePath).length() > 200_000_000L

    private fun assembleParts(dest: File, base: String, label: String, progress: Progress) {
        val parts = ctx.assets.list("models")!!
            .filter { it.startsWith("$base.onnx.part") }
            .sorted()
        check(parts.isNotEmpty()) { "missing bundled model parts for $base" }
        val tmp = File(dest.absolutePath + ".tmp")
        FileOutputStream(tmp).use { out ->
            var done = 0L
            for (part in parts) {
                ctx.assets.open("models/$part").use { input ->
                    val buf = ByteArray(1 shl 20)
                    while (true) {
                        val r = input.read(buf)
                        if (r < 0) break
                        out.write(buf, 0, r)
                        done += r
                        progress.update(label, done.toFloat() / GURA_BYTES)
                    }
                }
            }
        }
        check(tmp.length() == GURA_BYTES) { "model $base assembled to wrong size ${tmp.length()}" }
        if (!tmp.renameTo(dest)) {
            tmp.copyTo(dest, overwrite = true); tmp.delete()
        }
    }

    private fun ensureDownload(
        dest: File, url: String, expected: Long, label: String, progress: Progress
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
            check(conn.responseCode in 200..299) { "$label HTTP ${conn.responseCode}" }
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
        check(tmp.length() >= expected - 4096) { "$label incomplete (${tmp.length()} bytes)" }
        if (!tmp.renameTo(dest)) {
            tmp.copyTo(dest, overwrite = true); tmp.delete()
        }
    }
}
