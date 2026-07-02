package com.orisu.guratts

import android.os.Bundle
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var input: EditText
    private lateinit var voiceSpinner: Spinner
    private lateinit var modelSpinner: Spinner
    private lateinit var pitchBar: SeekBar
    private lateinit var pitchLabel: TextView
    private lateinit var speakBtn: Button
    private lateinit var saveBtn: Button
    private lateinit var status: TextView
    private lateinit var progress: ProgressBar

    private lateinit var models: ModelManager
    private lateinit var edgeTts: EdgeTts
    private var pipeline: GuraPipeline? = null

    @Volatile private var busy = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        input = findViewById(R.id.input)
        voiceSpinner = findViewById(R.id.voice)
        modelSpinner = findViewById(R.id.model)
        pitchBar = findViewById(R.id.pitch)
        pitchLabel = findViewById(R.id.pitchLabel)
        speakBtn = findViewById(R.id.speak)
        saveBtn = findViewById(R.id.save)
        status = findViewById(R.id.status)
        progress = findViewById(R.id.progress)

        models = ModelManager(this)
        edgeTts = EdgeTts(cacheDir)

        voiceSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item, EdgeTts.VOICES
        )
        modelSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item,
            ModelManager.VOICE_MODELS.keys.toList()
        )

        pitchBar.max = 24            // -12..+12
        pitchBar.progress = 12       // default 0 (AnaNeural already sits in Gura's register)
        updatePitchLabel()
        pitchBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) = updatePitchLabel()
            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })

        speakBtn.setOnClickListener { run(save = false) }
        saveBtn.setOnClickListener { run(save = true) }

        setControlsEnabled(false)
        prepareModels()
    }

    private fun pitchSemitones(): Int = pitchBar.progress - 12

    private fun updatePitchLabel() {
        val v = pitchSemitones()
        pitchLabel.text = getString(R.string.pitch_label, if (v >= 0) "+$v" else "$v")
    }

    private fun setControlsEnabled(enabled: Boolean) {
        speakBtn.isEnabled = enabled
        saveBtn.isEnabled = enabled
        voiceSpinner.isEnabled = enabled
        modelSpinner.isEnabled = enabled
    }

    private fun setProgress(message: String, fraction: Float) {
        runOnUiThread {
            status.text = message
            if (fraction < 0f) {
                progress.isIndeterminate = true
                progress.visibility = View.VISIBLE
            } else {
                progress.isIndeterminate = false
                progress.visibility = View.VISIBLE
                progress.progress = (fraction.coerceIn(0f, 1f) * 100).toInt()
            }
        }
    }

    private fun prepareModels() {
        lifecycleScope.launch {
            try {
                setProgress(getString(R.string.preparing), -1f)
                withContext(Dispatchers.IO) {
                    models.ensureModels { msg, frac -> setProgress(msg, frac) }
                    setProgress(getString(R.string.loading_models), -1f)
                    val rmvpe = Rmvpe(models.rmvpePath, models.melBasis())
                    pipeline = GuraPipeline(models.vecPath, rmvpe)
                }
                setProgress(getString(R.string.ready), 1f)
                runOnUiThread { progress.visibility = View.GONE }
                setControlsEnabled(true)
            } catch (e: Exception) {
                setProgress(getString(R.string.setup_failed, e.message ?: "error"), 0f)
            }
        }
    }

    private fun run(save: Boolean) {
        if (busy) return
        val text = input.text.toString().trim()
        if (text.isEmpty()) {
            Toast.makeText(this, R.string.enter_text, Toast.LENGTH_SHORT).show()
            return
        }
        val p = pipeline ?: run {
            Toast.makeText(this, R.string.not_ready, Toast.LENGTH_SHORT).show()
            return
        }
        busy = true
        setControlsEnabled(false)
        val key = pitchSemitones()
        val voice = voiceSpinner.selectedItem as String
        val modelBase = ModelManager.VOICE_MODELS.values.toList()[modelSpinner.selectedItemPosition]
        lifecycleScope.launch {
            try {
                val audio = withContext(Dispatchers.Default) {
                    p.loadVoiceModel(models.voiceModelPath(modelBase))
                    val chunks = TextChunker.chunk(text)
                    val parts = ArrayList<FloatArray>(chunks.size)
                    val gap = FloatArray((p.outputSampleRate * 0.12f).toInt())
                    for ((i, chunk) in chunks.withIndex()) {
                        setProgress(
                            getString(R.string.synthesizing, i + 1, chunks.size),
                            i.toFloat() / chunks.size
                        )
                        val base = edgeTts.synth(chunk, voice)   // 16 kHz (network)
                        val gura = p.convert(base, key)          // 40 kHz (on-device)
                        parts.add(gura)
                        if (i < chunks.size - 1) parts.add(gap)
                    }
                    concat(parts)
                }
                setProgress(getString(R.string.ready), 1f)
                runOnUiThread { progress.visibility = View.GONE }

                if (save) {
                    val out = withContext(Dispatchers.IO) {
                        val dir = File(getExternalFilesDir(null), "out").apply { mkdirs() }
                        val f = File(dir, "gura_${System.currentTimeMillis()}.wav")
                        AudioUtil.writeWav(f, audio, p.outputSampleRate)
                        f
                    }
                    shareWav(out)
                } else {
                    withContext(Dispatchers.IO) {
                        AudioUtil.play(audio, p.outputSampleRate)
                    }
                }
            } catch (e: Exception) {
                setProgress(getString(R.string.synth_failed, e.message ?: "error"), 0f)
            } finally {
                busy = false
                setControlsEnabled(true)
            }
        }
    }

    private fun shareWav(file: File) {
        runOnUiThread {
            val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
            val share = android.content.Intent(android.content.Intent.ACTION_SEND).apply {
                type = "audio/wav"
                putExtra(android.content.Intent.EXTRA_STREAM, uri)
                addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            status.text = getString(R.string.saved, file.absolutePath)
            startActivity(android.content.Intent.createChooser(share, getString(R.string.share_wav)))
        }
    }

    private fun concat(parts: List<FloatArray>): FloatArray {
        var total = 0
        for (a in parts) total += a.size
        val out = FloatArray(total)
        var off = 0
        for (a in parts) {
            System.arraycopy(a, 0, out, off, a.size)
            off += a.size
        }
        return out
    }

    override fun onDestroy() {
        super.onDestroy()
        AudioUtil.stop()
        pipeline?.close()
    }
}
