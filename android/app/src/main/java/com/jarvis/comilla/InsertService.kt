package com.jarvis.comilla

import android.accessibilityservice.AccessibilityService
import android.os.Bundle
import android.view.accessibility.AccessibilityNodeInfo

/**
 * Inserts recognized text at the caret of the currently focused editable
 * field. Used only on explicit user action (the overlay's Insert button);
 * window contents are never read or logged otherwise.
 */
class InsertService : AccessibilityService() {

    companion object {
        @Volatile
        var instance: InsertService? = null

        /** @return true when text was inserted into a focused field. */
        fun insert(text: String): Boolean = instance?.doInsert(text) ?: false

        fun connected(): Boolean = instance != null
    }

    override fun onServiceConnected() {
        instance = this
    }

    override fun onUnbind(intent: android.content.Intent?): Boolean {
        instance = null
        return super.onUnbind(intent)
    }

    override fun onAccessibilityEvent(event: android.view.accessibility.AccessibilityEvent?) {
        // Intentionally unused.
    }

    override fun onInterrupt() {
        // Intentionally unused.
    }

    private fun doInsert(text: String): Boolean {
        if (text.isBlank()) return false
        val root = rootInActiveWindow ?: return false
        var node = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT) ?: return false
        // Walk up a few levels: focus often lands on a wrapper, not the editor.
        var hops = 0
        while (!node.isEditable && hops < 6) {
            val parent = node.parent ?: return false
            node.recycle()
            node = parent
            hops++
        }
        if (!node.isEditable) return false

        val old = node.text?.toString() ?: ""
        var sel = node.textSelectionEnd
        if (sel < 0 || sel > old.length) sel = old.length
        val newText = old.substring(0, sel) + text + old.substring(sel)

        val args = Bundle()
        args.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, newText)
        val ok = node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
        if (ok) {
            val caret = sel + text.length
            val selArgs = Bundle()
            selArgs.putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, caret)
            selArgs.putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, caret)
            node.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, selArgs)
        }
        return ok
    }
}