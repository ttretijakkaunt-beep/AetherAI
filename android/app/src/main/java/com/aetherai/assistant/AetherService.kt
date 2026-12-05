package com.aetherai.assistant

import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import android.os.PowerManager
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import java.util.Locale
import java.util.UUID
import kotlin.math.sqrt

class AetherService : Service(), TextToSpeech.OnInitListener {

    companion object {
        const val ACTION_START = "com.aetherai.START"
        const val ACTION_STOP = "com.aetherai.STOP"
        const val EXTRA_API_KEY = "api_key"
        const val EXTRA_WAKE_WORD = "wake_word"

        private const val CHANNEL_ID = "aether_channel"
        private const val NOTIF_ID = 1001
        private const val SAMPLE_RATE = 16000
        private const val FRAME_SAMPLES = 480 // 30 ms

        val isRunning = MutableStateFlow(false)
        val statusText = MutableStateFlow("Остановлен")
        val logText = MutableStateFlow("")

        fun appendLog(line: String) {
            val prev = logText.value
            val lines = (if (prev.isEmpty()) emptyList() else prev.lines()) + line
            logText.value = lines.takeLast(30).joinToString("\n")
        }
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var loopJob: Job? = null
    private var tts: TextToSpeech? = null
    private var ttsReady = CompletableDeferred<Boolean>()
    private var wakeLock: PowerManager.WakeLock? = null
    private var activeUtterance: CompletableDeferred<Unit>? = null

    private var apiKey: String = ""
    private var wakeWord: String = "эфир"

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        tts = TextToSpeech(this, this)
        tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) {}
            override fun onDone(utteranceId: String?) {
                activeUtterance?.complete(Unit)
            }
            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) {
                activeUtterance?.complete(Unit)
            }
        })
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            tts?.language = Locale("ru", "RU")
            ttsReady.complete(true)
        } else {
            ttsReady.complete(false)
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_START -> {
                apiKey = intent.getStringExtra(EXTRA_API_KEY).orEmpty().trim()
                wakeWord = intent.getStringExtra(EXTRA_WAKE_WORD).orEmpty().trim().lowercase()
                    .ifEmpty { "эфир" }
                startForeground(NOTIF_ID, buildNotification("Слушаю «$wakeWord»"))
                acquireWakeLock()
                startListeningLoop()
            }
        }
        return START_STICKY
    }

    private fun startListeningLoop() {
        if (loopJob?.isActive == true) return
        isRunning.value = true
        appendLog("▶ Запуск (кодовое слово: «$wakeWord»)")

        loopJob = scope.launch {
            withTimeoutOrNull(5000) { ttsReady.await() }
            enableBluetoothMic()

            try {
                runAudioLoop()
            } catch (e: Exception) {
                appendLog("❌ Ошибка: ${e.message}")
                statusText.value = "Ошибка"
            } finally {
                disableBluetoothMic()
                isRunning.value = false
                statusText.value = "Остановлен"
            }
        }
    }

    @SuppressLint("MissingPermission")
    private suspend fun runAudioLoop() {
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(FRAME_SAMPLES * 4)

        val audioSource = MediaRecorder.AudioSource.VOICE_COMMUNICATION
        val recorder = AudioRecord(
            audioSource,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf * 2
        )

        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            appendLog("❌ Не удалось открыть микрофон")
            recorder.release()
            return
        }

        recorder.startRecording()
        statusText.value = "Слушаю «$wakeWord»..."

        val frame = ShortArray(FRAME_SAMPLES)
        val speechBuf = ArrayList<Short>(SAMPLE_RATE * 10)
        var inSpeech = false
        var silenceMs = 0
        var waitingQuestion = false
        var questionWaitStartMs = 0L

        val rmsThreshold = 450.0
        val endSilenceMs = 900
        val maxUtteranceSamples = SAMPLE_RATE * 10

        try {
            while (scope.isActive && isRunning.value) {
                val read = recorder.read(frame, 0, frame.size)
                if (read <= 0) continue

                if (waitingQuestion && !inSpeech) {
                    if (System.currentTimeMillis() - questionWaitStartMs > 9000) {
                        waitingQuestion = false
                        statusText.value = "Слушаю «$wakeWord»..."
                    }
                }

                val rms = calcRms(frame, read)
                if (rms > rmsThreshold) {
                    if (!inSpeech) {
                        inSpeech = true
                        speechBuf.clear()
                    }
                    silenceMs = 0
                    for (i in 0 until read) speechBuf.add(frame[i])
                } else if (inSpeech) {
                    silenceMs += 30
                    for (i in 0 until read) speechBuf.add(frame[i])
                    if (silenceMs >= endSilenceMs || speechBuf.size >= maxUtteranceSamples) {
                        inSpeech = false
                        val samples = speechBuf.toShortArray()
                        speechBuf.clear()

                        // Игнорируем слишком короткие щелчки (< 0.35 с)
                        if (samples.size < SAMPLE_RATE * 0.35) {
                            continue
                        }

                        recorder.stop()
                        val nextWait = processUtterance(samples, waitingQuestion)
                        waitingQuestion = nextWait
                        if (waitingQuestion) {
                            questionWaitStartMs = System.currentTimeMillis()
                            statusText.value = "Слушаю вопрос..."
                        } else {
                            statusText.value = "Слушаю «$wakeWord»..."
                        }
                        recorder.startRecording()
                    }
                }
            }
        } finally {
            try { recorder.stop() } catch (_: Exception) {}
            recorder.release()
        }
    }

    private suspend fun processUtterance(samples: ShortArray, waitingQuestion: Boolean): Boolean {
        return try {
            statusText.value = "Распознаю..."
            val wav = WavUtil.pcm16ToWav(samples, SAMPLE_RATE)
            val text = GroqClient.transcribe(wav, apiKey)
            if (text.isBlank()) return waitingQuestion

            if (!waitingQuestion) {
                val lower = text.lowercase()
                val idx = lower.indexOf(wakeWord)
                if (idx == -1) {
                    return false
                }
                appendLog("🎯 Услышал: «$text»")
                val after = text.substring(idx + wakeWord.length).trim(' ', ',', '.', '!', '?', ':', ';')
                if (after.length >= 4) {
                    answerQuestion(after)
                    return false
                } else {
                    speakAndWait("Слушаю")
                    return true
                }
            } else {
                appendLog("🗣 Вопрос: «$text»")
                answerQuestion(text)
                return false
            }
        } catch (e: Exception) {
            appendLog("❌ Ошибка: ${e.message}")
            false
        }
    }

    private suspend fun answerQuestion(question: String) {
        statusText.value = "Думаю..."
        val t0 = System.currentTimeMillis()
        val answer = GroqClient.ask(question, apiKey)
        val sec = (System.currentTimeMillis() - t0) / 1000.0
        appendLog("🤖 (${String.format("%.1f", sec)} с): $answer")
        statusText.value = "Говорю..."
        speakAndWait(answer)
    }

    private suspend fun speakAndWait(text: String) {
        if (text.isBlank()) return
        val am = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        @Suppress("DEPRECATION")
        am.isSpeakerphoneOn = false
        val deferred = CompletableDeferred<Unit>()
        activeUtterance = deferred
        val id = UUID.randomUUID().toString()
        val params = Bundle().apply {
            putInt(TextToSpeech.Engine.KEY_PARAM_STREAM, AudioManager.STREAM_VOICE_CALL)
        }
        // Небольшая пауза в канале, чтобы не проглотить первый слог
        tts?.playSilentUtterance(150, TextToSpeech.QUEUE_FLUSH, null)
        tts?.speak(text, TextToSpeech.QUEUE_ADD, params, id)
        withTimeoutOrNull(20000) { deferred.await() }
        activeUtterance = null
    }

    private fun calcRms(buf: ShortArray, len: Int): Double {
        var sum = 0.0
        for (i in 0 until len) {
            val v = buf[i].toDouble()
            sum += v * v
        }
        return sqrt(sum / len)
    }

    private fun enableBluetoothMic() {
        val am = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        am.mode = AudioManager.MODE_IN_COMMUNICATION
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val btDevice = am.availableCommunicationDevices.firstOrNull {
                it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                it.type == AudioDeviceInfo.TYPE_BLE_HEADSET
            }
            if (btDevice != null) {
                am.setCommunicationDevice(btDevice)
                appendLog("🎧 Микрофон: Bluetooth-наушники")
            } else {
                appendLog("📱 Микрофон: телефон (BT не найден)")
            }
        } else {
            @Suppress("DEPRECATION")
            if (am.isBluetoothScoAvailableOffCall) {
                @Suppress("DEPRECATION")
                am.startBluetoothSco()
                @Suppress("DEPRECATION")
                am.isBluetoothScoOn = true
                appendLog("🎧 Микрофон: Bluetooth SCO")
            }
        }
    }

    private fun disableBluetoothMic() {
        val am = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            am.clearCommunicationDevice()
        } else {
            @Suppress("DEPRECATION")
            am.stopBluetoothSco()
            @Suppress("DEPRECATION")
            am.isBluetoothScoOn = false
        }
        am.mode = AudioManager.MODE_NORMAL
    }

    @SuppressLint("WakelockTimeout")
    private fun acquireWakeLock() {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "AetherAI::MicLock")
        wakeLock?.acquire()
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "Эфир",
                NotificationManager.IMPORTANCE_LOW
            )
            getSystemService(NotificationManager::class.java).createNotificationChannel(ch)
        }
    }

    private fun buildNotification(text: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Эфир")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentIntent(openIntent)
            .setOngoing(true)
            .build()
    }

    override fun onDestroy() {
        isRunning.value = false
        loopJob?.cancel()
        scope.cancel()
        tts?.stop()
        tts?.shutdown()
        try { wakeLock?.release() } catch (_: Exception) {}
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
