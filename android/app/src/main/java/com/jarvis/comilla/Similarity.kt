package com.jarvis.comilla

import kotlin.math.abs

/** 2D point, y-down image coordinates. */
data class Pt(val x: Double, val y: Double) {
    operator fun plus(o: Pt) = Pt(x + o.x, y + o.y)
    operator fun minus(o: Pt) = Pt(x - o.x, y - o.y)
    operator fun times(k: Double) = Pt(x * k, y * k)
}

/**
 * Least-squares similarity transform (rotation + uniform scale + translation),
 * ported from Comilla's MouthTracker.swift. Solves x' = R*s*x + t in complex
 * form: a + bi with R*s = [[a, -b], [b, a]].
 */
class Similarity private constructor(
    private val a: Double,
    private val b: Double,
    private val tx: Double,
    private val ty: Double,
) {
    fun apply(p: Pt): Pt = Pt(a * p.x - b * p.y + tx, b * p.x + a * p.y + ty)

    fun invert(p: Pt): Pt {
        val qx = p.x - tx
        val qy = p.y - ty
        val d = a * a + b * b
        if (d < 1e-12) return p
        return Pt((a * qx + b * qy) / d, (-b * qx + a * qy) / d)
    }

    companion object {
        /** Fit source -> target. Returns null when the points are degenerate. */
        fun fit(from: List<Pt>, to: List<Pt>): Similarity? {
            if (from.size != to.size || from.size < 2) return null
            val n = from.size.toDouble()
            val fx = from.sumOf { it.x } / n
            val fy = from.sumOf { it.y } / n
            val gx = to.sumOf { it.x } / n
            val gy = to.sumOf { it.y } / n
            var sxx = 0.0; var syy = 0.0; var sxy = 0.0
            var cxx = 0.0; var cyy = 0.0; var cxy = 0.0; var cyx = 0.0
            for (i in from.indices) {
                val xc = from[i].x - fx
                val yc = from[i].y - fy
                val xt = to[i].x - gx
                val yt = to[i].y - gy
                sxx += xc * xc; syy += yc * yc; sxy += xc * yc
                cxx += xc * xt; cyy += yc * yt
                cxy += xc * yt; cyx += yc * xt
            }
            val d = sxx + syy
            if (d < 1e-9) return null
            val a = (cxx + cyy) / d
            val b = (cxy - cyx) / d
            val tx = gx - (a * fx - b * fy)
            val ty = gy - (b * fx + a * fy)
            return Similarity(a, b, tx, ty)
        }
    }
}