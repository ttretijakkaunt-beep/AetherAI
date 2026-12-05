package com.aetherai.assistant

import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit

object GroqClient {
    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(25, TimeUnit.SECONDS)
        .writeTimeout(15, TimeUnit.SECONDS)
        .build()

    private const val SYSTEM_PROMPT =
        "Ты голосовой ассистент «Эфир». Отвечай на русском языке кратко и по делу: " +
        "1–3 коротких предложения, без списков, без markdown, без звёздочек и скобок. " +
        "Твой ответ будет зачитан вслух в наушник."

    fun transcribe(wavBytes: ByteArray, apiKey: String): String {
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "file",
                "audio.wav",
                wavBytes.toRequestBody("audio/wav".toMediaType())
            )
            .addFormDataPart("model", "whisper-large-v3-turbo")
            .addFormDataPart("language", "ru")
            .addFormDataPart("response_format", "json")
            .build()

        val req = Request.Builder()
            .url("https://api.groq.com/openai/v1/audio/transcriptions")
            .addHeader("Authorization", "Bearer $apiKey")
            .post(body)
            .build()

        client.newCall(req).execute().use { resp ->
            val raw = resp.body?.string().orEmpty()
            if (!resp.isSuccessful) {
                throw RuntimeException("STT ${resp.code}: $raw")
            }
            return JSONObject(raw).optString("text", "").trim()
        }
    }

    fun ask(
        question: String,
        apiKey: String,
        model: String = "openai/gpt-oss-20b"
    ): String {
        val messages = JSONArray()
            .put(JSONObject().put("role", "system").put("content", SYSTEM_PROMPT))
            .put(JSONObject().put("role", "user").put("content", question))

        val payload = JSONObject()
            .put("model", model)
            .put("messages", messages)
            .put("max_tokens", 600)
            .put("temperature", 0.4)
            .put("reasoning_effort", "low")

        val req = Request.Builder()
            .url("https://api.groq.com/openai/v1/chat/completions")
            .addHeader("Authorization", "Bearer $apiKey")
            .post(payload.toString().toRequestBody("application/json".toMediaType()))
            .build()

        client.newCall(req).execute().use { resp ->
            val raw = resp.body?.string().orEmpty()
            if (!resp.isSuccessful) {
                throw RuntimeException("LLM ${resp.code}: $raw")
            }
            val choices = JSONObject(raw).getJSONArray("choices")
            return choices.getJSONObject(0)
                .getJSONObject("message")
                .optString("content", "")
                .trim()
        }
    }
}
