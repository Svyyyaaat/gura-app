package com.orisu.guratts

import ai.onnxruntime.OnnxTensor
import org.json.JSONObject
import java.io.Closeable

/**
 * VITS TTS front-end using the MMS-English ONNX model (facebook/mms-tts-eng,
 * ONNX export by Xenova). Outputs 16 kHz mono speech which feeds straight into
 * ContentVec and the YIN pitch tracker without any resampling.
 *
 * Tokenization matches HF's VitsTokenizer with add_blank=True:
 *   ids = [blank] + (charId, blank) for each kept character
 * where blank == 0. Text is lowercased and characters outside the 38-symbol
 * vocabulary (e.g. most punctuation) are dropped.
 */
class MmsTts(modelPath: String, vocabJson: String) : Closeable {

    private val session = Ort.session(modelPath)
    private val vocab: Map<Char, Long>
    private val blank: Long = 0L
    val sampleRate = 16000

    init {
        val obj = JSONObject(vocabJson)
        val map = HashMap<Char, Long>(obj.length() * 2)
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            if (k.length == 1) map[k[0]] = obj.getLong(k)
        }
        vocab = map
    }

    private fun tokenize(text: String): LongArray {
        val lower = text.lowercase()
        val ids = ArrayList<Long>(lower.length * 2 + 1)
        ids.add(blank)
        for (ch in lower) {
            val id = vocab[ch] ?: continue
            ids.add(id)
            ids.add(blank)
        }
        // Guarantee at least one real token so the model never sees an empty line.
        if (ids.size <= 1) {
            ids.add(vocab[' '] ?: 0L)
            ids.add(blank)
        }
        return ids.toLongArray()
    }

    /** Synthesize 16 kHz mono audio for a single chunk of text. */
    fun synth(text: String): FloatArray {
        val ids = tokenize(text)
        val n = ids.size.toLong()
        val mask = LongArray(ids.size) { 1L }
        val inIds = Ort.longTensor(ids, longArrayOf(1, n))
        val inMask = Ort.longTensor(mask, longArrayOf(1, n))
        inIds.use {
            inMask.use {
                session.run(mapOf("input_ids" to inIds, "attention_mask" to inMask)).use { res ->
                    val (audio, _) = Ort.readFloat(res.get(0) as OnnxTensor)
                    return audio
                }
            }
        }
    }

    override fun close() = session.close()
}
