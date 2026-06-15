package com.orisu.guratts

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import java.nio.LongBuffer

/** Shared ONNX Runtime environment and small helpers. */
object Ort {
    val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    fun session(path: String, threads: Int = 4): OrtSession {
        val opts = OrtSession.SessionOptions()
        opts.setIntraOpNumThreads(threads)
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        return env.createSession(path, opts)
    }

    fun floatTensor(data: FloatArray, shape: LongArray): OnnxTensor =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape)

    fun longTensor(data: LongArray, shape: LongArray): OnnxTensor =
        OnnxTensor.createTensor(env, LongBuffer.wrap(data), shape)

    /** Read the first output of a result as a FloatArray plus its shape. */
    fun readFloat(t: OnnxTensor): Pair<FloatArray, LongArray> {
        val shape = t.info.shape
        val fb = t.floatBuffer
        val arr = FloatArray(fb.remaining())
        fb.get(arr)
        return arr to shape
    }
}
