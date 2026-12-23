package com.jarvis.comilla

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.DataInputStream
import java.io.File
import java.io.FileInputStream
import java.io.BufferedInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Runs the real Kotlin MouthTracker, Recording and Vocab on frames, landmarks
 * and logits dumped by export/dump_parity.py, and checks them against the
 * Python reference that passed the end-to-end recognition test.
 *
 * PARITY_DIR=/path/to/parity/en ./gradlew testDebugUnitTest
 */
class ParityTest {

    private val dir: File? = System.getenv("PARITY_DIR")?.let(::File)

    private class Frame(val t: Double, val w: Int, val h: Int, val lm: FloatArray, val gray: ByteArray) {
        val hasFace get() = lm.any { it != 0f }
    }

    private class Ref(val crop: ByteArray?, val openness: Double)

    private fun DataInputStream.le(n: Int): ByteBuffer {
        val b = ByteArray(n)
        readFully(b)
        return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
    }

    private fun stream(name: String) = DataInputStream(BufferedInputStream(FileInputStream(File(dir, name)), 1 shl 20))

    private fun loadFrames(count: Int): List<Frame> = stream("frames.bin").use { s ->
        List(count) {
            val head = s.le(16)
            val t = head.double
            val w = head.int
            val h = head.int
            val lmBuf = s.le(478 * 3 * 4)
            val lm = FloatArray(478 * 3) { lmBuf.float }
            val gray = ByteArray(w * h).also { s.readFully(it) }
            Frame(t, w, h, lm, gray)
        }
    }

    private fun loadRefs(count: Int): List<Ref> = stream("crops.bin").use { s ->
        List(count) {
            if (s.readByte().toInt() == 0) Ref(null, 0.0)
            else {
                val o = s.le(8).double
                Ref(ByteArray(88 * 88).also { s.readFully(it) }, o)
            }
        }
    }

    @Test
    fun trackerRecordingAndDecoderMatchPythonReference() {
        assumeTrue("PARITY_DIR not set", dir != null && File(dir, "count.txt").exists())
        val count = File(dir, "count.txt").readText().trim().toInt()
        val frames = loadFrames(count)
        val refs = loadRefs(count)

        // 1. MouthTracker: crops and openness.
        val tracker = MouthTracker()
        val recording = Recording()
        val indexOfTime = HashMap<Double, Int>()
        val windows = ArrayList<Recording.Window>()
        var maxPixelDiff = 0
        var pixelsOff = 0
        var maxOpenDiff = 0.0
        for ((i, f) in frames.withIndex()) {
            val mouth = if (f.hasFace) tracker.frame(f.gray, f.w, f.h, f.lm, f.t) else { tracker.reset(); null }
            val ref = refs[i]
            assertEquals("face/crop presence at frame $i", ref.crop != null, mouth != null)
            if (mouth == null) continue
            for (j in 0 until 88 * 88) {
                val d = Math.abs((mouth.pixels[j].toInt() and 0xFF) - (ref.crop!![j].toInt() and 0xFF))
                if (d > maxPixelDiff) maxPixelDiff = d
                if (d > 0) pixelsOff++
            }
            maxOpenDiff = maxOf(maxOpenDiff, Math.abs(mouth.openness - ref.openness))
            indexOfTime[mouth.time] = i
            recording.append(mouth)
            while (true) windows += recording.next() ?: break
        }
        recording.endUtterance()
        while (true) windows += recording.next() ?: break

        val tracked = refs.count { it.crop != null }
        println("tracker: frames=$count tracked=$tracked maxPixelDiff=$maxPixelDiff " +
            "pixelsOff=$pixelsOff/${tracked * 88 * 88} maxOpennessDiff=$maxOpenDiff")
        assertTrue("crop pixels differ by more than 1 level", maxPixelDiff <= 1)
        assertTrue("openness differs", maxOpenDiff < 1e-6)

        // 2. Recording: identical windows (frames and final flags).
        val expected = File(dir, "windows.txt").readLines().filter { it.isNotBlank() }
        val got = windows.map { w ->
            "${if (w.isFinal) 1 else 0} " + w.frames.joinToString(",") { indexOfTime.getValue(it.time).toString() }
        }
        println("recording: windows=${got.size} expected=${expected.size}")
        assertEquals("utterance windows", expected, got)

        // 3. Vocab: greedy CTC text from the same logits.
        val language = Language.from(System.getenv("PARITY_LANG") ?: "en")
        val vocabFile = File(System.getenv("PARITY_VOCAB") ?: "src/main/assets/${language.vocabAsset}")
        val vocab = Vocab(vocabFile.readText(), language)
        val texts = File(dir, "texts.txt").readLines()
        stream("logits.bin").use { s ->
            for (k in expected.indices) {
                val head = s.le(8)
                val t = head.int
                val v = head.int
                val buf = s.le(t * v * 4)
                val logits = Array(t) { FloatArray(v) { buf.float } }
                val text = vocab.decodeGreedy(logits)
                println("window $k: '$text'")
                assertEquals("decoded text window $k", texts[k], text)
            }
        }
    }
}
