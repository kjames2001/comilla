package com.jarvis.comilla

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.util.Log
import java.io.File
import java.nio.FloatBuffer

/**
 * ONNX Runtime wrapper around the exported Auto-AVSR visual encoder + CTC head.
 *
 * Contract (verified against the exported graph):
 *   input  "pixels" float32 [1, T, 88, 88], already normalised as
 *          (pixel / 255 - 0.421) / 0.165
 *   output "logits" float32 [1, T, 5049]
 */
class VsrEngine {

    @Volatile var ready = false
        private set

    @Volatile var loadError: String? = null
        private set

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var vocab: Vocab? = null

    /** Loads the model and vocabulary. Call from a background thread. */
    @Synchronized
    fun load(modelPath: String, vocabText: String, language: Language) {
        try {
            val e = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions()
            opts.setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(1, 6))
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            val s = e.createSession(File(modelPath).absolutePath, opts)
            // Refuse a model that belongs to the other language.
            val shape = (s.outputInfo["logits"]?.info as? ai.onnxruntime.TensorInfo)?.shape
            val width = shape?.lastOrNull() ?: -1L
            val v = Vocab(vocabText, language)
            if (width != (v.size + 2).toLong()) {
                s.close()
                throw IllegalStateException(
                    "model outputs $width classes but the ${language.label} vocabulary needs ${v.size + 2}; " +
                        "install the ${language.label} model",
                )
            }
            session = s
            env = e
            vocab = v
            ready = true
            loadError = null
        } catch (t: Throwable) {
            Log.e(TAG, "model load failed", t)
            loadError = t.message ?: t.toString()
            ready = false
        }
    }

    /**
     * Transcribes one window of mouth frames (chronological 88x88 crops).
     * Returns the recognised text, or "" when nothing was decoded.
     */
    @Synchronized
    fun transcribe(frames: List<MouthTracker.MouthFrame>): String {
        val e = env ?: return ""
        val s = session ?: return ""
        val v = vocab ?: return ""
        if (frames.isEmpty()) return ""
        val t = frames.size
        val plane = MouthTracker.SIDE * MouthTracker.SIDE
        val data = FloatArray(t * plane)
        for ((i, f) in frames.withIndex()) {
            val base = i * plane
            val px = f.pixels
            for (j in 0 until plane) {
                data[base + j] = ((px[j].toInt() and 0xFF) / 255f - 0.421f) / 0.165f
            }
        }
        return try {
            OnnxTensor.createTensor(
                e, FloatBuffer.wrap(data),
                longArrayOf(1, t.toLong(), MouthTracker.SIDE.toLong(), MouthTracker.SIDE.toLong()),
            ).use { tensor ->
                s.run(mapOf("pixels" to tensor)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val logits = (result.get(0).value as Array<Array<FloatArray>>)[0]
                    v.decodeGreedy(logits)
                }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "inference failed", t)
            ""
        }
    }

    @Synchronized
    fun close() {
        try { session?.close() } catch (_: Throwable) {}
        session = null
        env = null
        ready = false
    }

    companion object {
        private const val TAG = "VsrEngine"
    }
}
