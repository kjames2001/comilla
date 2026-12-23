package com.jarvis.comilla

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Matrix
import android.hardware.camera2.CameraCharacteristics
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleService
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Owns the camera, the landmark tracker, the frame recorder and the ONNX
 * session while dictation runs. Shows a floating pill when the UI is not in
 * the foreground so text can be inserted into any focused field.
 */
class DictationService : LifecycleService() {

    companion object {
        const val ACTION_START = "com.jarvis.comilla.action.START"
        const val ACTION_STOP = "com.jarvis.comilla.action.STOP"
        const val ACTION_TOGGLE_CAMERA = "com.jarvis.comilla.action.TOGGLE_CAMERA"
        const val ACTION_SELECT_LENS = "com.jarvis.comilla.action.SELECT_LENS"
        const val ACTION_SET_ZOOM = "com.jarvis.comilla.action.SET_ZOOM"
        const val EXTRA_LENS_ID = "lens_id"
        const val EXTRA_LINEAR_ZOOM = "linear_zoom"

        private const val TAG = "Dictation"
        private const val CHANNEL = "dictation"
        private const val NOTIFY_ID = 1

        @Volatile
        var instance: DictationService? = null
            private set
    }

    private var cameraProvider: ProcessCameraProvider? = null
    private var previewUseCase: Preview? = null
    private var previewSurface: Preview.SurfaceProvider? = null
    private var camera: Camera? = null
    /** Explicit physical lens id, or null for the front/back default. */
    private var lensId: String? = null
    @Volatile var lensFront = true
        private set
    /** Last linear zoom applied, 0..1 (0 = min zoom). */
    @Volatile var linearZoom = 0f
        private set
    val currentLensId: String? get() = lensId
    @Volatile private var faceLandmarker: FaceLandmarker? = null
    private val analyzerExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    private val tracker = MouthTracker()
    private val recording = Recording()
    private val engine = VsrEngine()
    private lateinit var overlay: OverlayController

    private var lastTs = 0L
    private var pixelBuffer = IntArray(0)
    private var grayBuffer = ByteArray(0)
    private var stopped = false

    /** Committed text from finished utterances. */
    @Volatile var latestText = ""
        private set
    /** Partial text from the utterance in progress. */
    @Volatile var draftText = ""
        private set
    @Volatile var statusText = "starting"
        private set
    @Volatile var faceVisible = false
        private set
    @Volatile var fps = 0f
        private set

    private var fpsCount = 0
    private var fpsWindowStart = 0L

    override fun onCreate() {
        super.onCreate()
        instance = this
        language = Prefs.language(this)
        lensFront = Prefs.frontCamera(this)
        lensId = Prefs.lensId(this)
        overlay = OverlayController(this)
        createChannel()
        startForegroundCompat(buildNotification("Loading model…"))
        statusText = "loading model"

        scope.launch {
            val lang = language
            val vocab = assets.open(lang.vocabAsset).bufferedReader().use { it.readText() }
            val model = Prefs.findModel(this@DictationService, lang)
            if (model == null) {
                setStatus("no ${lang.label} model: press Model in the app")
            } else {
                setStatus("loading ${lang.label} model…")
                engine.load(model.absolutePath, vocab, lang)
                setStatus(if (engine.ready) "ready (${lang.label}): mouth the words" else "model error: ${engine.loadError}")
            }
        }

        scope.launch {
            try {
                val options = FaceLandmarker.FaceLandmarkerOptions.builder()
                    .setBaseOptions(BaseOptions.builder().setModelAssetPath("face_landmarker.task").build())
                    .setRunningMode(RunningMode.VIDEO)
                    .setNumFaces(1)
                    .build()
                faceLandmarker = FaceLandmarker.createFromOptions(applicationContext, options)
            } catch (t: Throwable) {
                Log.e(TAG, "face landmarker failed", t)
                setStatus("landmarker error: ${t.message}")
            }
        }

        startCamera()
        startRecognitionLoop()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // LifecycleService needs this to move to STARTED, which starts CameraX.
        super.onStartCommand(intent, flags, startId)
        when (intent?.action) {
            ACTION_STOP -> {
                stopEverything()
                return START_NOT_STICKY
            }
            ACTION_TOGGLE_CAMERA -> toggleCamera()
            ACTION_SELECT_LENS -> intent.getStringExtra(EXTRA_LENS_ID)?.let { selectLens(it) }
            ACTION_SET_ZOOM -> setLinearZoom(intent.getFloatExtra(EXTRA_LINEAR_ZOOM, 0f))
        }
        return START_NOT_STICKY
    }

    // MARK: - Camera

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                cameraProvider = future.get()
                bindUseCases()
            } catch (t: Throwable) {
                Log.e(TAG, "camera provider failed", t)
                setStatus("camera error: ${t.message}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    fun toggleCamera() {
        // Pill button: step to the next physical lens (back wide -> tele -> ... -> front).
        cycleLens()
    }

    fun cycleLens() {
        val lenses = CameraPicker.list(this)
        if (lenses.isEmpty()) return
        val cur = lenses.indexOfFirst { it.id == lensId }
        selectLens(lenses[(if (cur < 0) 0 else cur + 1) % lenses.size].id)
    }

    /** Bind a specific physical lens by Camera2 id; null falls back to front/back default. */
    fun selectLens(id: String?) {
        lensId = id
        Prefs.setLensId(this, id)
        val entry = id?.let { lid -> CameraPicker.list(this).firstOrNull { it.id == lid } }
        lensFront = if (entry != null) {
            entry.facing == CameraCharacteristics.LENS_FACING_FRONT
        } else {
            Prefs.frontCamera(this)
        }
        // A new track: landmarks from another camera are unrelated.
        synchronized(recording) { recording.endUtterance() }
        ContextCompat.getMainExecutor(this).execute {
            try {
                bindUseCases()
            } catch (t: Throwable) {
                Log.e(TAG, "rebind failed", t)
                setStatus("camera error: ${t.message}")
            }
        }
    }

    /** Linear zoom 0..1 applied to the bound camera (0 = min zoom ratio). */
    fun setLinearZoom(z: Float) {
        linearZoom = z.coerceIn(0f, 1f)
        try {
            camera?.cameraControl?.setLinearZoom(linearZoom)
        } catch (t: Throwable) {
            Log.w(TAG, "zoom failed", t)
        }
    }

    private fun bindUseCases() {
        val provider = cameraProvider ?: return
        var selector = selectorForLens()
        if (!provider.hasCamera(selector)) {
            if (lensId != null) {
                // Chosen lens vanished; fall back to the facing default.
                selector = defaultSelector()
                if (!provider.hasCamera(selector)) {
                    setStatus("no camera available")
                    return
                }
            } else {
                setStatus("no ${if (lensFront) "front" else "back"} camera")
                return
            }
        }
        @Suppress("DEPRECATION")
        val analysis = ImageAnalysis.Builder()
            .setTargetResolution(Size(720, 1280))
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()
        analysis.setAnalyzer(analyzerExecutor) { proxy -> analyze(proxy) }

        val preview = Preview.Builder().build()
        previewUseCase = preview
        previewSurface?.let { preview.setSurfaceProvider(it) }

        provider.unbindAll()
        camera = provider.bindToLifecycle(this, selector, analysis, preview)
        camera?.let { cam ->
            // The camera may still be binding; apply zoom now and once more shortly.
            val applyZoom = Runnable {
                try {
                    cam.cameraControl.setLinearZoom(linearZoom)
                } catch (_: Throwable) {
                }
            }
            applyZoom.run()
            Handler(Looper.getMainLooper()).postDelayed(applyZoom, 400)
        }
        tracker.reset()
        val label = CameraPicker.labelFor(this, lensId)
            ?: if (lensFront) "front" else "back"
        setStatus(if (engine.ready) "ready: $label camera" else statusText)
    }

    /**
     * Selector for the user's chosen physical lens. CameraX 1.5 takes the
     * Camera2 id directly; when the id is gone the caller falls back to the
     * facing default.
     */
    private fun selectorForLens(): CameraSelector {
        val id = lensId ?: return defaultSelector()
        return CameraSelector.Builder().setPhysicalCameraId(id).build()
    }

    private fun defaultSelector(): CameraSelector =
        if (lensFront) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA

    /** Attach (or detach with null) the activity's PreviewView surface. */
    fun attachPreview(surface: Preview.SurfaceProvider?) {
        ContextCompat.getMainExecutor(this).execute {
            previewSurface = surface
            previewUseCase?.setSurfaceProvider(surface)
        }
    }

    private fun analyze(proxy: ImageProxy) {
        try {
            val landmarker = faceLandmarker ?: return
            val rotation = proxy.imageInfo.rotationDegrees
            val raw = proxy.toBitmap()
            // Make the frame upright, as the reference crop expects.
            val bitmap = if (rotation != 0) {
                val m = Matrix().apply { postRotate(rotation.toFloat()) }
                Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true).also { raw.recycle() }
            } else raw
            val w = bitmap.width
            val h = bitmap.height

            // detectForVideo needs strictly increasing timestamps.
            val ts = maxOf(lastTs + 1, SystemClock.elapsedRealtime())
            lastTs = ts
            val result = landmarker.detectForVideo(BitmapImageBuilder(bitmap).build(), ts)

            val n = w * h
            if (pixelBuffer.size < n) pixelBuffer = IntArray(n)
            if (grayBuffer.size < n) grayBuffer = ByteArray(n)
            bitmap.getPixels(pixelBuffer, 0, w, 0, 0, w, h)
            bitmap.recycle()
            for (i in 0 until n) {
                val c = pixelBuffer[i]
                // Same weights as cv2.COLOR_RGB2GRAY.
                val y = (299 * ((c shr 16) and 0xFF) + 587 * ((c shr 8) and 0xFF) + 114 * (c and 0xFF) + 500) / 1000
                grayBuffer[i] = y.toByte()
            }

            val faces = result.faceLandmarks()
            var mouth: MouthTracker.MouthFrame? = null
            if (faces.size == 1 && faces[0].size >= 478) {
                val face = faces[0]
                val arr = FloatArray(478 * 3)
                for (i in 0 until 478) {
                    arr[i * 3] = face[i].x()
                    arr[i * 3 + 1] = face[i].y()
                    arr[i * 3 + 2] = face[i].z()
                }
                mouth = tracker.frame(grayBuffer, w, h, arr, ts / 1000.0)
            } else {
                tracker.reset()
            }
            faceVisible = mouth != null
            if (mouth != null) synchronized(recording) { recording.append(mouth) }
            countFps()
        } catch (t: Throwable) {
            Log.e(TAG, "analyze failed", t)
        } finally {
            proxy.close()
        }
    }

    private fun countFps() {
        val now = SystemClock.elapsedRealtime()
        if (fpsWindowStart == 0L) fpsWindowStart = now
        fpsCount++
        if (now - fpsWindowStart >= 1000) {
            fps = fpsCount * 1000f / (now - fpsWindowStart)
            fpsCount = 0
            fpsWindowStart = now
        }
    }

    // MARK: - Recognition loop

    private fun startRecognitionLoop() {
        scope.launch {
            while (isActive) {
                val window = synchronized(recording) { recording.next() }
                if (window != null && engine.ready) {
                    val t0 = SystemClock.elapsedRealtime()
                    val text = engine.transcribe(window.frames)
                    val ms = SystemClock.elapsedRealtime() - t0
                    Log.i(TAG, "window frames=${window.frames.size} final=${window.isFinal} ${ms}ms -> '$text'")
                    if (window.isFinal) {
                        if (text.isNotEmpty()) {
                            latestText = if (latestText.isBlank()) text else "$latestText $text"
                        }
                        draftText = ""
                    } else {
                        draftText = text
                    }
                    overlay.updateText(displayText())
                }
                delay(if (window == null) 100 else 20)
            }
        }
    }

    fun displayText(): String = listOf(latestText, draftText).filter { it.isNotBlank() }.joinToString(" ")

    fun clearText() {
        latestText = ""
        draftText = ""
        overlay.updateText("")
    }

    /** Hands the committed text to the caller and clears it. */
    fun takeText(): String {
        val text = displayText()
        clearText()
        return text
    }

    // MARK: - Overlay

    fun setActivityVisible(visible: Boolean) {
        ContextCompat.getMainExecutor(this).execute {
            if (stopped) return@execute
            if (visible) overlay.hide() else overlay.show(overlayCallbacks)
            overlay.updateText(displayText())
        }
    }

    private val overlayCallbacks = object : OverlayController.Callbacks {
        override fun onInsert() {
            val text = displayText()
            if (text.isBlank()) {
                overlay.flash("nothing recognized yet")
                return
            }
            if (InsertService.insert(text)) {
                clearText()
                overlay.flash("inserted")
            } else {
                overlay.flash("focus a text field first")
            }
        }

        override fun onToggleCamera() = toggleCamera()

        override fun onStop() = stopEverything()
    }

    // MARK: - Model

    @Volatile var language: Language = Language.ENGLISH
        private set

    // MARK: - Notification

    private fun setStatus(text: String) {
        statusText = text
        updateNotification(text)
    }

    private fun createChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(CHANNEL, "Dictation", NotificationManager.IMPORTANCE_LOW)
            getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        }
    }

    private fun buildNotification(text: String): Notification {
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val stop = PendingIntent.getService(
            this, 1, Intent(this, DictationService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, CHANNEL)
            .setContentTitle("Comilla silent dictation")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentIntent(open)
            .addAction(0, "Stop", stop)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .build()
    }

    private fun updateNotification(text: String) {
        if (stopped) return
        getSystemService(NotificationManager::class.java).notify(NOTIFY_ID, buildNotification(text))
    }

    private fun startForegroundCompat(notification: Notification) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            startForeground(NOTIFY_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        } else {
            startForeground(NOTIFY_ID, notification)
        }
    }

    // MARK: - Teardown

    private fun stopEverything() {
        if (stopped) return
        stopped = true
        try { cameraProvider?.unbindAll() } catch (_: Throwable) {}
        camera = null
        previewUseCase = null
        overlay.hide()
        scope.cancel()
        analyzerExecutor.shutdown()
        try { faceLandmarker?.close() } catch (_: Throwable) {}
        faceLandmarker = null
        engine.close()
        instance = null
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        stopEverything()
        super.onDestroy()
    }
}
