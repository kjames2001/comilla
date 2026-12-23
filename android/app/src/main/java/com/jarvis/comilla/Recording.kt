package com.jarvis.comilla

/**
 * Resamples camera frames at 25 fps and segments them into utterance windows.
 * Direct port of Comilla's Recording.swift.
 *
 * Completed windows stay available until the recognizer takes them; a partial
 * (draft) read always uses the freshest frames.
 */
class Recording {

    companion object {
        const val START_MOTION = 0.043
        const val SUSTAIN_MOTION = 0.020
    }

    class Window(val frames: List<MouthTracker.MouthFrame>, val isFinal: Boolean)

    private val ready = ArrayDeque<Window>()
    private val frames = ArrayList<MouthTracker.MouthFrame>()
    private var previous: MouthTracker.MouthFrame? = null
    private var nextTime = 0.0
    private var lastMotion = 0
    private var lastRead = 0

    fun append(frame: MouthTracker.MouthFrame) {
        if (!frame.time.isFinite() || !frame.openness.isFinite()) return
        if (frame.pixels.size != MouthTracker.SIDE * MouthTracker.SIDE) return
        try {
            val prev = previous
            if (prev == null || frame.time <= prev.time || frame.time - prev.time >= 0.32) {
                endUtterance()
                sample(frame)
                nextTime = frame.time + 0.04
                return
            }
            while (nextTime <= frame.time + 0.0001) {
                // Nearest-neighbour resample onto the 25 fps grid.
                sample(if (nextTime - prev.time < frame.time - nextTime) prev else frame)
                nextTime += 0.04
            }
        } finally {
            // Swift: defer { previous = frame }
            previous = frame
        }
    }

    private fun sample(frame: MouthTracker.MouthFrame) {
        frames.add(frame)
        if (frames.size < 6) return
        // Ignore one bad landmark. Smaller movements can sustain speech once
        // it has started. Keep four frames before the first movement.
        // Sustain threshold lowered from Comilla's 0.030 (Apple Vision) to
        // 0.020: MediaPipe VIDEO-mode landmarks are temporally smoothed, so
        // lip-openness swings are smaller (measured on the multivsr clip).
        val gaps = frames.subList(frames.size - 6, frames.size).map { it.openness }.sorted()
        if (gaps[4] - gaps[1] > (if (lastMotion == 0) START_MOTION else SUSTAIN_MOTION)) {
            lastMotion = frames.size
        }
        if (lastMotion == 0) {
            if (frames.size >= 10) frames.removeAt(0)
        } else if (frames.size - lastMotion >= 15) {
            finish()
        } else if (frames.size >= 230) {
            // Split a long utterance at the most closed mouth between 190 and
            // 205 frames. Reserve at least one second for the next window.
            var cut = 190
            for (i in 191..205) {
                if (frames[i].openness < frames[cut].openness) cut = i
            }
            ready.addLast(Window(ArrayList(frames.subList(0, cut)), true))
            frames.subList(0, cut).clear()
            lastMotion -= cut
            lastRead = 0
        }
    }

    fun endUtterance() {
        finish()
        previous = null
    }

    private fun finish() {
        if (lastMotion > 0 && frames.size >= 10) {
            // Swift's prefix() clamps; subList does not.
            val end = minOf(lastMotion + 4, frames.size)
            ready.addLast(Window(ArrayList(frames.subList(0, end)), true))
        }
        frames.clear()
        lastMotion = 0
        lastRead = 0
    }

    val hasFinal: Boolean get() = ready.isNotEmpty()

    val hasUpdate: Boolean
        get() {
            if (hasFinal) return true
            // Keep the 400 ms cadence even if one read runs late. Require
            // fresh motion before spending another pass on nearly identical
            // frames.
            return frames.size in 20..190 &&
                frames.size / 10 > lastRead / 10 && lastMotion > lastRead + 3
        }

    fun next(): Window? {
        if (ready.isNotEmpty()) return ready.removeFirst()
        if (!hasUpdate) return null
        lastRead = frames.size
        return Window(ArrayList(frames), false)
    }
}
