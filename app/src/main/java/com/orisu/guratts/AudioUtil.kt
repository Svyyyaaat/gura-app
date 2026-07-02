package com.orisu.guratts

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

object AudioUtil {

    @Volatile
    private var current: AudioTrack? = null

    fun stop() {
        synchronized(this) {
            current?.let {
                try { it.pause(); it.flush(); it.stop() } catch (_: Exception) {}
                it.release()
            }
            current = null
        }
    }

    /** Blocking playback of float [-1,1] mono audio. */
    fun play(samples: FloatArray, sampleRate: Int) {
        stop()
        val pcm = floatToPcm16(samples)
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(pcm.size.coerceAtMost(1 shl 16))
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .build()
            )
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setBufferSizeInBytes(minBuf)
            .build()
        synchronized(this) { current = track }
        track.play()
        var off = 0
        while (off < pcm.size) {
            val written = track.write(pcm, off, pcm.size - off)
            if (written <= 0) break
            off += written
        }
        // Wait until the playback head actually reaches the end (or stop() is
        // called from another thread), so the buffered tail isn't cut off.
        try {
            while (current === track && track.playbackHeadPosition < pcm.size) {
                Thread.sleep(30)
            }
        } catch (_: Exception) {
        }
        synchronized(this) {
            if (current === track) {
                try { track.stop() } catch (_: Exception) {}
                track.release()
                current = null
            }
        }
    }

    private fun floatToPcm16(samples: FloatArray): ShortArray {
        val out = ShortArray(samples.size)
        for (i in samples.indices) {
            var v = samples[i]
            if (v > 1f) v = 1f else if (v < -1f) v = -1f
            out[i] = (v * 32767f).toInt().toShort()
        }
        return out
    }

    /** Write a 16-bit PCM mono WAV file. */
    fun writeWav(file: File, samples: FloatArray, sampleRate: Int) {
        val pcm = floatToPcm16(samples)
        val dataBytes = pcm.size * 2
        RandomAccessFile(file, "rw").use { raf ->
            raf.setLength(0)
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            header.put("RIFF".toByteArray())
            header.putInt(36 + dataBytes)
            header.put("WAVE".toByteArray())
            header.put("fmt ".toByteArray())
            header.putInt(16)
            header.putShort(1)                 // PCM
            header.putShort(1)                 // mono
            header.putInt(sampleRate)
            header.putInt(sampleRate * 2)      // byte rate
            header.putShort(2)                 // block align
            header.putShort(16)                // bits per sample
            header.put("data".toByteArray())
            header.putInt(dataBytes)
            raf.write(header.array())
            val bb = ByteBuffer.allocate(dataBytes).order(ByteOrder.LITTLE_ENDIAN)
            for (s in pcm) bb.putShort(s)
            raf.write(bb.array())
        }
    }
}
