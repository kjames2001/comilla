package com.jarvis.comilla

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.widget.Button
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView
    private lateinit var liveText: TextView
    private lateinit var permText: TextView
    private lateinit var startBtn: Button
    private lateinit var cameraBtn: Button
    private lateinit var langBtn: Button
    private lateinit var zoomBar: SeekBar
    private lateinit var preview: PreviewView
    private val handler = Handler(Looper.getMainLooper())

    private var language = Language.ENGLISH
    @Volatile private var copying = false
    private var copyStatus: String? = null

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { }

    private val modelPicker = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri -> uri?.let { copyModel(it) } }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        statusText = findViewById(R.id.status)
        liveText = findViewById(R.id.liveText)
        permText = findViewById(R.id.permText)
        startBtn = findViewById(R.id.startBtn)
        cameraBtn = findViewById(R.id.cameraBtn)
        langBtn = findViewById(R.id.langBtn)
        preview = findViewById(R.id.preview)
        zoomBar = findViewById(R.id.zoomBar)
        language = Prefs.language(this)
        langBtn.setOnClickListener { switchLanguage() }
        preview.implementationMode = PreviewView.ImplementationMode.COMPATIBLE

        findViewById<Button>(R.id.modelBtn).setOnClickListener { modelPicker.launch(arrayOf("*/*")) }
        startBtn.setOnClickListener { toggleDictation() }
        cameraBtn.setOnClickListener { showLensPicker() }
        zoomBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                if (fromUser) DictationService.instance?.setLinearZoom(progress / 100f)
            }

            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })
        findViewById<Button>(R.id.copyBtn).setOnClickListener { copyText() }
        findViewById<Button>(R.id.clearBtn).setOnClickListener { DictationService.instance?.clearText() }
        permText.setOnClickListener { openMissingPermission() }

        requestRuntimePermissions()
    }

    override fun onResume() {
        super.onResume()
        DictationService.instance?.let {
            it.setActivityVisible(true)
            it.attachPreview(preview.surfaceProvider)
        }
        handler.post(poller)
    }

    override fun onPause() {
        super.onPause()
        handler.removeCallbacks(poller)
        DictationService.instance?.let {
            it.attachPreview(null)
            it.setActivityVisible(false)
        }
    }

    // MARK: - Permissions

    private fun requestRuntimePermissions() {
        val wanted = mutableListOf<String>()
        if (!granted(Manifest.permission.CAMERA)) wanted += Manifest.permission.CAMERA
        if (Build.VERSION.SDK_INT >= 33 && !granted(Manifest.permission.POST_NOTIFICATIONS)) {
            wanted += Manifest.permission.POST_NOTIFICATIONS
        }
        if (wanted.isNotEmpty()) permissionLauncher.launch(wanted.toTypedArray())
    }

    private fun granted(p: String) =
        ContextCompat.checkSelfPermission(this, p) == PackageManager.PERMISSION_GRANTED

    private fun openMissingPermission() {
        when {
            !Settings.canDrawOverlays(this) -> startActivity(
                Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")),
            )
            !InsertService.connected() -> startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        }
    }

    // MARK: - Model

    private fun copyModel(uri: Uri) {
        if (copying) return
        copying = true
        copyStatus = "copying model…"
        Thread {
            copyStatus = try {
                val lang = language
                val dest = Prefs.installTarget(this, lang)
                val tmp = File(dest.parentFile, dest.name + ".part")
                contentResolver.openInputStream(uri)?.use { input ->
                    tmp.outputStream().use { input.copyTo(it, 1 shl 20) }
                } ?: error("cannot open the file")
                if (dest.exists()) dest.delete()
                if (!tmp.renameTo(dest)) error("rename failed")
                "${lang.label} model installed (${dest.length() shr 20} MiB). Press Start."
            } catch (t: Throwable) {
                "model copy failed: ${t.message}"
            }
            copying = false
        }.start()
    }

    private fun modelInstalled(): Boolean = Prefs.findModel(this, language) != null

    private fun switchLanguage() {
        language = if (language == Language.ENGLISH) Language.CHINESE else Language.ENGLISH
        Prefs.setLanguage(this, language)
        copyStatus = null
        // A running session keeps its model; restart it on the new language.
        if (DictationService.instance != null) {
            startService(Intent(this, DictationService::class.java).setAction(DictationService.ACTION_STOP))
            handler.postDelayed({ toggleDictation() }, 700)
        }
    }

    // MARK: - Dictation control

    private fun toggleDictation() {
        if (DictationService.instance != null) {
            startService(Intent(this, DictationService::class.java).setAction(DictationService.ACTION_STOP))
            return
        }
        if (!granted(Manifest.permission.CAMERA)) {
            requestRuntimePermissions()
            return
        }
        if (!modelInstalled()) {
            Toast.makeText(this, "Install the ${language.label} model first (Model button)", Toast.LENGTH_LONG).show()
            return
        }
        Prefs.setLanguage(this, language)
        val i = Intent(this, DictationService::class.java)
            .setAction(DictationService.ACTION_START)
        ContextCompat.startForegroundService(this, i)
        // The service publishes its instance in onCreate; attach the preview then.
        handler.postDelayed({
            DictationService.instance?.let {
                it.setActivityVisible(true)
                it.attachPreview(preview.surfaceProvider)
            }
        }, 400)
    }

    private fun showLensPicker() {
        val lenses = CameraPicker.list(this)
        if (lenses.isEmpty()) return
        val labels = lenses.map { l ->
            if (l.equivMm > 0) "${l.label} · ${l.equivMm}mm" else l.label
        }.toTypedArray()
        val currentId = DictationService.instance?.currentLensId ?: Prefs.lensId(this)
        val checked = lenses.indexOfFirst { it.id == currentId }
        AlertDialog.Builder(this)
            .setTitle("Camera")
            .setSingleChoiceItems(labels, checked) { d, which ->
                val id = lenses[which].id
                val svc = DictationService.instance
                if (svc != null) svc.selectLens(id) else Prefs.setLensId(this, id)
                d.dismiss()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun copyText() {
        val text = DictationService.instance?.displayText().orEmpty().ifBlank { liveText.text.toString() }
        if (text.isBlank() || text == getString(R.string.live_hint)) {
            Toast.makeText(this, "Nothing recognized yet", Toast.LENGTH_SHORT).show()
            return
        }
        getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("Comilla", text))
        Toast.makeText(this, "Copied", Toast.LENGTH_SHORT).show()
    }

    // MARK: - Status

    private val poller = object : Runnable {
        override fun run() {
            val svc = DictationService.instance
            if (svc != null) {
                startBtn.text = "Stop"
                val face = if (svc.faceVisible) "mouth tracked" else "no face"
                statusText.text = "${svc.statusText} · $face · ${"%.0f".format(svc.fps)} fps"
                val shown = svc.displayText()
                liveText.text = shown.ifBlank { getString(R.string.live_hint) }
                zoomBar.isEnabled = true
                val target = (svc.linearZoom * 100).toInt()
                if (!zoomBar.isPressed && Math.abs(zoomBar.progress - target) > 1) {
                    zoomBar.progress = target
                }
            } else {
                startBtn.text = "Start"
                statusText.text = copyStatus
                    ?: if (modelInstalled()) "${language.label} model ready: press Start"
                    else "no ${language.label} model: press Model"
                zoomBar.isEnabled = false
            }
            val lensId = svc?.currentLensId ?: Prefs.lensId(this@MainActivity)
            cameraBtn.text = CameraPicker.labelFor(this@MainActivity, lensId)
                ?: if (Prefs.frontCamera(this@MainActivity)) "Front cam" else "Back cam"
            langBtn.text = language.label
            val a11y = if (InsertService.connected()) "insert service on" else "insert service OFF (tap)"
            val overlay = if (Settings.canDrawOverlays(this@MainActivity)) "overlay on" else "overlay OFF (tap)"
            permText.text = "$a11y · $overlay"
            handler.postDelayed(this, 300)
        }
    }
}
