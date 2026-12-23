package com.jarvis.comilla

import android.content.Context
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView

/**
 * Floating pill shown while dictation runs behind another app:
 * live text, Insert, camera switch, Stop. Must be used on the main thread.
 */
class OverlayController(private val context: Context) {

    interface Callbacks {
        fun onInsert()
        fun onToggleCamera()
        fun onStop()
    }

    private val windowManager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private val main = Handler(Looper.getMainLooper())
    private var root: LinearLayout? = null
    private var label: TextView? = null
    private var current = ""

    private val gold = 0xFFD4AF37.toInt()
    private val dark = 0xFF1A1A1A.toInt()

    fun show(callbacks: Callbacks) {
        if (root != null) return
        if (!android.provider.Settings.canDrawOverlays(context)) return
        val dp = context.resources.displayMetrics.density
        val pill = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding((12 * dp).toInt(), (6 * dp).toInt(), (6 * dp).toInt(), (6 * dp).toInt())
            background = GradientDrawable().apply {
                cornerRadius = 20 * dp
                setColor(0xE61A1A1A.toInt())
                setStroke((1.5f * dp).toInt(), gold)
            }
        }
        val textView = TextView(context).apply {
            setTextColor(0xFFF5F5F5.toInt())
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            maxLines = 2
            ellipsize = TextUtils.TruncateAt.START
            this.text = placeholder(current)
        }
        pill.addView(textView, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))

        fun button(label: String, onClick: () -> Unit) = Button(context).apply {
            text = label
            isAllCaps = false
            minWidth = 0
            minimumWidth = 0
            setTextColor(dark)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            background = GradientDrawable().apply {
                cornerRadius = 14 * dp
                setColor(gold)
            }
            setPadding((12 * dp).toInt(), (6 * dp).toInt(), (12 * dp).toInt(), (6 * dp).toInt())
            setOnClickListener { onClick() }
        }
        val lp = {
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).also { it.marginStart = (6 * dp).toInt() }
        }
        pill.addView(button("Insert") { callbacks.onInsert() }, lp())
        pill.addView(button("Cam") { callbacks.onToggleCamera() }, lp())
        pill.addView(button("Stop") { callbacks.onStop() }, lp())

        val params = WindowManager.LayoutParams(
            (context.resources.displayMetrics.widthPixels * 0.94f).toInt(),
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            // Never take focus: the target app's field must keep it.
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            y = (48 * dp).toInt()
        }
        try {
            windowManager.addView(pill, params)
            root = pill
            label = textView
        } catch (t: Throwable) {
            android.util.Log.e("Overlay", "addView failed", t)
        }
    }

    fun updateText(text: String) {
        main.post {
            current = text
            label?.text = placeholder(text)
        }
    }

    /** Briefly shows a status message, then restores the live text. */
    fun flash(message: String) {
        main.post {
            label?.text = message
            main.postDelayed({ label?.text = placeholder(current) }, 1500)
        }
    }

    fun hide() {
        main.post {
            root?.let { runCatching { windowManager.removeView(it) } }
            root = null
            label = null
        }
    }

    private fun placeholder(text: String) = if (text.isBlank()) "listening…" else text
}
