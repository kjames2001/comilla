package com.jarvis.comilla

import android.content.Context
import java.io.File

/** Persisted settings and model locations shared by the activity and service. */
object Prefs {
    private const val PREFS = "comilla"
    private const val KEY_LANGUAGE = "language"
    private const val KEY_FRONT = "front_camera"
    private const val KEY_LENS = "lens_id"

    fun language(ctx: Context): Language =
        Language.from(ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_LANGUAGE, "en"))

    fun setLanguage(ctx: Context, language: Language) =
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY_LANGUAGE, language.code).apply()

    fun frontCamera(ctx: Context): Boolean =
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(KEY_FRONT, true)

    fun setFrontCamera(ctx: Context, front: Boolean) =
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(KEY_FRONT, front).apply()

    /** Explicit physical lens (Camera2 id) the user picked, or null for the front/back default. */
    fun lensId(ctx: Context): String? =
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_LENS, null)

    fun setLensId(ctx: Context, id: String?) =
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY_LENS, id).apply()

    /** Where the in-app picker installs a model. */
    fun installTarget(ctx: Context, language: Language): File =
        File(File(ctx.filesDir, "models").apply { mkdirs() }, language.modelFile)

    /**
     * Installed model for [language]: the picker location first, then the
     * adb-pushable external dir (/sdcard/Android/data/<pkg>/files/models).
     */
    fun findModel(ctx: Context, language: Language): File? {
        val dirs = listOfNotNull(File(ctx.filesDir, "models"), ctx.getExternalFilesDir("models"))
        val names = listOf(language.modelFile, "vsr_${language.code}_int8.onnx", "vsr_${language.code}_fp32.onnx")
        for (dir in dirs) for (name in names) {
            val f = File(dir, name)
            if (f.isFile && f.length() > 1_000_000) return f
        }
        return null
    }
}
