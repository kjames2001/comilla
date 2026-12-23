package com.jarvis.comilla

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Mouth crop tracker, ported from Comilla's MouthTracker.swift.
 *
 * The crop follows auto_avsr preprocessing: a similarity transform maps the
 * eye centres and the mouth onto the 20-words mean face (eyes 54.3 px apart,
 * mouth 63.9 px below their midpoint), then an 88x88 patch is cut around the
 * mouth. Rotation and scale come from landmarks averaged over a short trailing
 * window; translation follows the current frame.
 *
 * Landmarks come from MediaPipe Face Landmarker (478 points, normalised).
 * Not thread-safe: use one instance per frame stream, from one thread.
 */
class MouthTracker {

    data class MouthFrame(
        val time: Double,
        /** 88x88 row-major grayscale bytes (full range). */
        val pixels: ByteArray,
        /** Inner lip gap divided by mouth width. Gates motion, not a model input. */
        val openness: Double,
    )

    companion object {
        const val SIDE = 88

        /** Reference points in the 256x256 mean face (y-down): image-left eye, image-right eye, mouth centre. */
        private val REFERENCE = listOf(
            Pt(102.07394306, 94.27230352),
            Pt(156.36130542, 93.57815605),
            Pt(129.31337323, 157.82299635),
        )

        /** Trailing smoothing window: auto_avsr uses +/-6 frames at 25 fps. */
        private const val WINDOW = 0.24

        /** A longer gap between frames starts a new track. */
        private const val MAX_GAP = 0.5

        // MediaPipe face-mesh landmark groups. The eyes use the standard
        // MediaPipe equivalents of dlib 36-41 / 42-47, whose means define the
        // eye centres of the auto_avsr mean face.
        private val EYE_A = intArrayOf(33, 160, 158, 133, 153, 144)
        private val EYE_B = intArrayOf(362, 385, 387, 263, 373, 380)
        private val OUTER_LIPS = intArrayOf(
            61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
            291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
        )
        private val INNER_LIPS = intArrayOf(
            78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
            308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
        )
    }

    private class Face(
        val anchors: Array<Pt>,      // [imageLeftEye, imageRightEye, mouth], y-down pixels
        val innerLips: List<Pt>,
        val outerLips: List<Pt>,
    )

    private val history = ArrayList<Pair<Double, Face>>()

    /** Forget the smoothing window (camera switch, face lost). */
    fun reset() = history.clear()

    /**
     * @param gray      full-frame grayscale bytes, row-major (w*h), full range
     * @param width     frame width in pixels
     * @param height    frame height in pixels
     * @param landmarks 478*3 normalised face-mesh points (x, y, z)
     * @return the mouth crop, or null when no usable face is visible
     */
    fun frame(
        gray: ByteArray,
        width: Int,
        height: Int,
        landmarks: FloatArray,
        time: Double,
    ): MouthFrame? {
        val face = detect(width, height, landmarks) ?: run {
            history.clear()
            return null
        }

        if (history.isNotEmpty()) {
            val last = history[history.size - 1].first
            if (time <= last || time - last > MAX_GAP) history.clear()
        }
        history.add(time to face)
        while (history.isNotEmpty() && time - history[0].first > WINDOW) history.removeAt(0)

        // Average the anchors over the window, then move them onto the current
        // frame (as auto_avsr does).
        val n = history.size.toDouble()
        val sums = Array(3) { i ->
            var sx = 0.0; var sy = 0.0
            for ((_, f) in history) { sx += f.anchors[i].x; sy += f.anchors[i].y }
            sx to sy
        }
        val cur = face.anchors
        val curMeanX = (cur[0].x + cur[1].x + cur[2].x) / 3.0
        val curMeanY = (cur[0].y + cur[1].y + cur[2].y) / 3.0
        val histMeanX = (sums[0].first + sums[1].first + sums[2].first) / (3.0 * n)
        val histMeanY = (sums[0].second + sums[1].second + sums[2].second) / (3.0 * n)
        val shiftX = curMeanX - histMeanX
        val shiftY = curMeanY - histMeanY
        val smoothed = Array(3) { i ->
            Pt(sums[i].first / n + shiftX, sums[i].second / n + shiftY)
        }

        val transform = Similarity.fit(
            listOf(smoothed[0], smoothed[1], smoothed[2]),
            REFERENCE,
        ) ?: return null
        val center = transform.apply(smoothed[2])
        val pixels = crop(gray, width, height, transform, center) ?: return null

        val inner = smoothedInner(face, transform)
        val outer = smoothedOuter(face, transform)
        val w = extent(outer.map { it.x })
        if (w <= 0.0) return null
        val openness = extent(inner.map { it.y }) / w
        return MouthFrame(time, pixels, openness)
    }

    // Lips are transformed with the same transform; smoothing only applies to
    // the three anchors, matching the reference implementation.
    private fun smoothedInner(face: Face, t: Similarity): List<Pt> = face.innerLips.map { t.apply(it) }
    private fun smoothedOuter(face: Face, t: Similarity): List<Pt> = face.outerLips.map { t.apply(it) }

    // MARK: - Landmarks

    private fun detect(width: Int, height: Int, lm: FloatArray): Face? {
        if (lm.size < 478 * 3) return null
        fun group(ids: IntArray): Pt {
            var x = 0.0; var y = 0.0
            for (i in ids) { x += lm[i * 3].toDouble(); y += lm[i * 3 + 1].toDouble() }
            return Pt(x / ids.size * width, y / ids.size * height)
        }
        fun points(ids: IntArray): List<Pt> = ids.map { Pt(lm[it * 3].toDouble() * width, lm[it * 3 + 1].toDouble() * height) }

        val outerPoints = points(OUTER_LIPS)
        val innerPoints = points(INNER_LIPS)
        if (outerPoints.size < 2 || innerPoints.size < 2) return null

        var left = group(EYE_A)
        var right = group(EYE_B)
        var mx = 0.0; var my = 0.0
        for (p in outerPoints + innerPoints) { mx += p.x; my += p.y }
        val mouth = Pt(mx / (outerPoints.size + innerPoints.size), my / (outerPoints.size + innerPoints.size))

        // Order the eyes so that the mouth lies below the eye line in an
        // upright, unmirrored face (y-down coordinates).
        val cross = (right.x - left.x) * (mouth.y - left.y) - (right.y - left.y) * (mouth.x - left.x)
        if (cross < 0) { val t = left; left = right; right = t }

        val inImage = mouth.x >= 0 && mouth.y >= 0 && mouth.x <= width && mouth.y <= height
        val eyeDist = Math.hypot(right.x - left.x, right.y - left.y)
        if (!inImage || eyeDist < 1.0) return null
        return Face(arrayOf(left, right, mouth), innerPoints, outerPoints)
    }

    // MARK: - Crop

    /** Samples the 88x88 patch around [center] (reference coordinates) with bilinear filtering. */
    private fun crop(
        gray: ByteArray,
        width: Int,
        height: Int,
        transform: Similarity,
        center: Pt,
    ): ByteArray {
        val side = SIDE
        val origin = Pt(center.x - side / 2.0, center.y - side / 2.0)
        val out = ByteArray(side * side)
        fun value(x: Int, y: Int): Float =
            if (x < 0 || y < 0 || x >= width || y >= height) 0f
            // Kotlin bytes are signed: mask to 0..255.
            else (gray[y * width + x].toInt() and 0xFF).toFloat()
        for (row in 0 until side) {
            for (column in 0 until side) {
                // Pixel centres sit at +0.5.
                val p = transform.invert(Pt(origin.x + column + 0.5, origin.y + row + 0.5))
                val sx = p.x - 0.5
                val sy = p.y - 0.5
                val x0 = Math.floor(sx).toInt()
                val y0 = Math.floor(sy).toInt()
                val fx = (sx - x0).toFloat()
                val fy = (sy - y0).toFloat()
                val top = value(x0, y0) * (1f - fx) + value(x0 + 1, y0) * fx
                val bottom = value(x0, y0 + 1) * (1f - fx) + value(x0 + 1, y0 + 1) * fx
                val v = top * (1f - fy) + bottom * fy
                out[row * side + column] = min(255, max(0, Math.round(v))).toByte()
            }
        }
        return out
    }
}

private fun extent(values: List<Double>): Double {
    if (values.isEmpty()) return 0.0
    return values.max() - values.min()
}