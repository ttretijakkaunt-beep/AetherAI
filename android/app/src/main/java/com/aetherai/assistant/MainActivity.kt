package com.aetherai.assistant

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView
    private lateinit var apiKeyInput: EditText
    private lateinit var wakeWordInput: EditText
    private lateinit var toggleBtn: Button
    private lateinit var logText: TextView

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        if (grants[Manifest.permission.RECORD_AUDIO] == true) {
            startAssistant()
        } else {
            Toast.makeText(this, "Нужен доступ к микрофону", Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        statusText = findViewById(R.id.statusText)
        apiKeyInput = findViewById(R.id.apiKeyInput)
        wakeWordInput = findViewById(R.id.wakeWordInput)
        toggleBtn = findViewById(R.id.toggleBtn)
        logText = findViewById(R.id.logText)

        val prefs = getSharedPreferences("aether_prefs", MODE_PRIVATE)
        apiKeyInput.setText(prefs.getString("api_key", ""))
        wakeWordInput.setText(prefs.getString("wake_word", "эфир"))

        toggleBtn.setOnClickListener {
            if (AetherService.isRunning.value) {
                stopService(Intent(this, AetherService::class.java).apply {
                    action = AetherService.ACTION_STOP
                })
            } else {
                requestPermsAndStart()
            }
        }

        lifecycleScope.launch {
            AetherService.isRunning.collect { running ->
                toggleBtn.text = if (running) "Остановить" else "Запустить"
            }
        }
        lifecycleScope.launch {
            AetherService.statusText.collect { statusText.text = it }
        }
        lifecycleScope.launch {
            AetherService.logText.collect { logText.text = it }
        }
    }

    private fun requestPermsAndStart() {
        val needed = mutableListOf(Manifest.permission.RECORD_AUDIO)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            needed.add(Manifest.permission.BLUETOOTH_CONNECT)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            needed.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        val missing = needed.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isEmpty()) {
            startAssistant()
        } else {
            permLauncher.launch(missing.toTypedArray())
        }
    }

    private fun startAssistant() {
        val key = apiKeyInput.text.toString().trim()
        if (key.isEmpty()) {
            Toast.makeText(this, "Вставь ключ Groq (gsk_...)", Toast.LENGTH_LONG).show()
            return
        }
        val wake = wakeWordInput.text.toString().trim().ifEmpty { "эфир" }

        getSharedPreferences("aether_prefs", MODE_PRIVATE).edit()
            .putString("api_key", key)
            .putString("wake_word", wake)
            .apply()

        val intent = Intent(this, AetherService::class.java).apply {
            action = AetherService.ACTION_START
            putExtra(AetherService.EXTRA_API_KEY, key)
            putExtra(AetherService.EXTRA_WAKE_WORD, wake)
        }
        ContextCompat.startForegroundService(this, intent)
    }
}
