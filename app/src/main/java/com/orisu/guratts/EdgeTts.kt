package com.orisu.guratts

import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.sin

/**
 * Client for Microsoft Edge's free read-aloud TTS endpoint (same service the
 * `edge-tts` Python library uses). Produces 16 kHz mono float audio ready for
 * the RVC stage. Requires network at synthesis time; there is no key and no
 * hard quota for personal use.
 */
class EdgeTts(private val cacheDir: File) {

    companion object {
        private const val TRUSTED_CLIENT_TOKEN = "6A5AA1D4EAFF4E9FB37E23D68491D6F4"
        private const val CHROMIUM_FULL_VERSION = "131.0.2903.99"
        private const val WSS_URL =
            "wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1"
        private const val OUTPUT_FORMAT = "audio-24khz-48kbitrate-mono-mp3"

        val VOICES = listOf(
            "en-US-AnaNeural",      // child voice — closest register to Gura
            "en-US-JennyNeural",
            "en-US-AvaNeural",
            "en-US-AriaNeural",
            "en-US-MichelleNeural"
        )

        /** Sec-MS-GEC DRM token: SHA-256 of (windows-epoch ticks rounded to 5 min + token). */
        fun secMsGec(): String {
            var ticks = System.currentTimeMillis() / 1000L + 11644473600L
            ticks -= ticks % 300L
            val toHash = "${ticks * 10_000_000L}$TRUSTED_CLIENT_TOKEN"
            val digest = MessageDigest.getInstance("SHA-256").digest(toHash.toByteArray())
            return digest.joinToString("") { "%02X".format(it) }
        }
    }

    private val client = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .build()

    /** Synthesize one chunk of text. Returns 16 kHz mono float PCM. */
    fun synth(text: String, voice: String, ratePercent: Int = 0): FloatArray {
        val mp3 = synthMp3(text, voice, ratePercent)
        val (pcm24k, sr) = decodeMp3(mp3)
        return if (sr == 16000) pcm24k else Resampler.resample(pcm24k, sr, 16000)
    }

    private fun synthMp3(text: String, voice: String, ratePercent: Int): ByteArray {
        val connectionId = UUID.randomUUID().toString().replace("-", "")
        val url = "$WSS_URL?TrustedClientToken=$TRUSTED_CLIENT_TOKEN" +
            "&Sec-MS-GEC=${secMsGec()}&Sec-MS-GEC-Version=1-$CHROMIUM_FULL_VERSION" +
            "&ConnectionId=$connectionId"

        val request = Request.Builder()
            .url(url)
            .header("Pragma", "no-cache")
            .header("Cache-Control", "no-cache")
            .header("Origin", "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold")
            .header(
                "User-Agent",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 " +
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/$CHROMIUM_FULL_VERSION"
            )
            .build()

        val audio = ByteArrayOutputStream()
        val done = CountDownLatch(1)
        var error: String? = null

        val listener = object : WebSocketListener() {
            override fun onOpen(ws: WebSocket, response: Response) {
                val ts = java.util.Date().toString()
                ws.send(
                    "X-Timestamp:$ts\r\n" +
                        "Content-Type:application/json; charset=utf-8\r\n" +
                        "Path:speech.config\r\n\r\n" +
                        """{"context":{"synthesis":{"audio":{"metadataoptions":{""" +
                        """"sentenceBoundaryEnabled":"false","wordBoundaryEnabled":"false"},""" +
                        """"outputFormat":"$OUTPUT_FORMAT"}}}}"""
                )
                val rate = if (ratePercent >= 0) "+$ratePercent%" else "$ratePercent%"
                val ssml =
                    "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>" +
                        "<voice name='$voice'><prosody pitch='+0Hz' rate='$rate' volume='+0%'>" +
                        escapeXml(text) +
                        "</prosody></voice></speak>"
                ws.send(
                    "X-RequestId:$connectionId\r\n" +
                        "Content-Type:application/ssml+xml\r\n" +
                        "X-Timestamp:$ts\r\nPath:ssml\r\n\r\n" + ssml
                )
            }

            override fun onMessage(ws: WebSocket, text: String) {
                if (text.contains("Path:turn.end")) {
                    ws.close(1000, null)
                    done.countDown()
                }
            }

            override fun onMessage(ws: WebSocket, bytes: ByteString) {
                val data = bytes.toByteArray()
                if (data.size < 2) return
                val headerLen = ((data[0].toInt() and 0xFF) shl 8) or (data[1].toInt() and 0xFF)
                if (data.size < 2 + headerLen) return
                val header = String(data, 2, headerLen, Charsets.UTF_8)
                if (header.contains("Path:audio")) {
                    audio.write(data, 2 + headerLen, data.size - 2 - headerLen)
                }
            }

            override fun onFailure(ws: WebSocket, t: Throwable, response: Response?) {
                error = "Edge TTS connection failed: ${t.message}" +
                    (response?.let { " (HTTP ${it.code})" } ?: "")
                done.countDown()
            }

            override fun onClosed(ws: WebSocket, code: Int, reason: String) {
                done.countDown()
            }
        }

        client.newWebSocket(request, listener)
        if (!done.await(60, TimeUnit.SECONDS)) error = "Edge TTS timed out"
        error?.let { throw RuntimeException(it) }
        if (audio.size() == 0) throw RuntimeException("Edge TTS returned no audio")
        return audio.toByteArray()
    }

    private fun escapeXml(s: String): String = s
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\"", "&quot;")
        .replace("'", "&apos;")

    /** Decode MP3 bytes to mono float PCM via MediaCodec. Returns (pcm, sampleRate). */
    private fun decodeMp3(mp3: ByteArray): Pair<FloatArray, Int> {
        val tmp = File.createTempFile("edge", ".mp3", cacheDir)
        try {
            tmp.writeBytes(mp3)
            val extractor = MediaExtractor()
            extractor.setDataSource(tmp.absolutePath)
            var trackIndex = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                if (f.getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true) {
                    trackIndex = i; format = f; break
                }
            }
            require(trackIndex >= 0 && format != null) { "No audio track in TTS response" }
            extractor.selectTrack(trackIndex)
            val mime = format.getString(MediaFormat.KEY_MIME)!!
            val codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, null, null, 0)
            codec.start()

            val pcm = ByteArrayOutputStream()
            var outSampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            while (!outputDone) {
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(10_000)
                    if (inIdx >= 0) {
                        val buf = codec.getInputBuffer(inIdx)!!
                        val size = extractor.readSampleData(buf, 0)
                        if (size < 0) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }
                val outIdx = codec.dequeueOutputBuffer(info, 10_000)
                when {
                    outIdx >= 0 -> {
                        val buf = codec.getOutputBuffer(outIdx)!!
                        val bytes = ByteArray(info.size)
                        buf.get(bytes)
                        pcm.write(bytes)
                        codec.releaseOutputBuffer(outIdx, false)
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
                    }
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val f = codec.outputFormat
                        outSampleRate = f.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        channels = f.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                    }
                }
            }
            codec.stop(); codec.release(); extractor.release()

            val raw = pcm.toByteArray()
            val nSamples = raw.size / 2 / channels
            val out = FloatArray(nSamples)
            var idx = 0
            for (i in 0 until nSamples) {
                var acc = 0f
                for (c in 0 until channels) {
                    val lo = raw[idx].toInt() and 0xFF
                    val hi = raw[idx + 1].toInt()
                    acc += ((hi shl 8) or lo).toShort().toFloat() / 32768f
                    idx += 2
                }
                out[i] = acc / channels
            }
            return out to outSampleRate
        } finally {
            tmp.delete()
        }
    }
}

/** Windowed-sinc rational resampler (used for Edge's 24 kHz → pipeline's 16 kHz). */
object Resampler {
    private const val TAPS = 32

    fun resample(x: FloatArray, srIn: Int, srOut: Int): FloatArray {
        if (srIn == srOut) return x
        val ratio = srIn.toDouble() / srOut.toDouble()
        val outLen = (x.size / ratio).toInt()
        val fc = 0.5 * minOf(srIn, srOut) / srIn * 0.9 // normalized cutoff w/ margin
        val out = FloatArray(outLen)
        val half = TAPS / 2
        for (n in 0 until outLen) {
            val center = n * ratio
            val i0 = center.toInt()
            var acc = 0.0
            var wsum = 0.0
            for (k in -half until half) {
                val i = i0 + k
                if (i < 0 || i >= x.size) continue
                val t = center - i
                val sinc = if (t == 0.0) 2.0 * fc else sin(2.0 * PI * fc * t) / (PI * t)
                // Hann window over the tap span
                val w = 0.5 * (1.0 + kotlin.math.cos(PI * t / half))
                val h = sinc * w
                acc += x[i] * h
                wsum += h
            }
            // normalizing by the kernel sum keeps unity gain at all phases
            out[n] = if (wsum != 0.0) (acc / wsum).toFloat() else 0f
        }
        return out
    }
}
