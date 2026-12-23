package com.jarvis.comilla

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import kotlin.math.abs
import kotlin.math.sqrt

/** One physical camera the device reports, with a human label. */
data class LensEntry(
    val id: String,
    val facing: Int,
    val label: String,
    val equivMm: Int,
)

/**
 * Enumerates every physical lens (main, ultrawide, tele, periscope, front)
 * via Camera2 so the user can pick any of them, not just front/back.
 */
object CameraPicker {

    fun list(ctx: Context): List<LensEntry> {
        val mgr = ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val out = ArrayList<LensEntry>()
        for (id in mgr.cameraIdList) {
            val chars = try {
                mgr.getCameraCharacteristics(id)
            } catch (_: Throwable) {
                continue
            }
            val facing = chars.get(CameraCharacteristics.LENS_FACING)
                ?: CameraCharacteristics.LENS_FACING_BACK
            if (facing == CameraCharacteristics.LENS_FACING_EXTERNAL) continue
            val fl = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f
            val sensor = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            val diag = if (sensor != null) {
                sqrt((sensor.width * sensor.width + sensor.height * sensor.height).toDouble()).toFloat()
            } else 0f
            // 35 mm-equivalent focal length: physical mm x (43.27 / sensor diagonal mm).
            val equiv = if (fl > 0f && diag > 0f) (fl * 43.27f / diag).toInt() else 0
            val label = when {
                facing == CameraCharacteristics.LENS_FACING_FRONT -> "Front"
                equiv == 0 -> "Back"
                equiv < 20 -> "Back · Ultrawide"
                equiv < 65 -> "Back · Wide"
                equiv < 130 -> "Back · Tele"
                else -> "Back · Super tele"
            }
            // Some devices report logical duplicates; keep lenses >= 5 mm apart.
            val dup = out.any { it.facing == facing && abs(it.equivMm - equiv) < 5 }
            if (!dup) out += LensEntry(id, facing, label, equiv)
        }
        // Back lenses wide to tele, front last.
        return out.sortedWith(
            compareBy({ if (it.facing == CameraCharacteristics.LENS_FACING_FRONT) 1 else 0 }, { it.equivMm }),
        )
    }

    fun labelFor(ctx: Context, id: String?): String? =
        if (id == null) null else list(ctx).firstOrNull { it.id == id }?.label
}
