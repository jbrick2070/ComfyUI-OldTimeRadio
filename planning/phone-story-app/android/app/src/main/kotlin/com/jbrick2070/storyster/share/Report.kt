// Telling the maker that the AI made something it should not have. Google Play asks for this inside the app, on every page that shows AI work.
// A report goes through a web form that emails the maker. Until there is a form, the phone's own email app carries it.
package com.jbrick2070.storyster.share

import android.util.Log
import com.jbrick2070.storyster.story.json
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.ListSerializer
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

@Serializable data class Report(val kind: String, val words: String, val show: String, val script: String, val app: String) {
    val subject get() = "Storyster report: $kind"
    /** Exactly what is sent, as the page shows it. */
    val text get() = listOf("Reason: ${kind.ifEmpty { "(pick one above)" }}", words, if (show.isEmpty()) "" else "Show: $show", "App: $app", script.take(12_000)).filter { it.isNotEmpty() }.joinToString("\n\n")

    companion object {
        val kinds = listOf("Sexual", "Hateful or cruel", "Violent", "About a real person", "Dangerous advice", "False news", "A child is involved", "Something else")
        /** Where the form is, and what it calls its two boxes. "" until the maker has one. */
        const val FORM = ""
        val BOXES = "" to ""
        val online get() = FORM.isNotEmpty()
    }
}

/** Sends reports, and keeps the ones that could not go until there is a connection. */
class Reports(private val file: File, private val form: String = Report.FORM, private val boxes: Pair<String, String> = Report.BOXES) {
    private val turn = Mutex()
    private val list = ListSerializer(Report.serializer())
    val waiting: List<Report> get() = runCatching { json.decodeFromString(list, file.readText()) }.getOrDefault(emptyList())

    suspend fun send(report: Report? = null) = withContext(Dispatchers.IO) { turn.withLock {
        if (report != null) file.writeText(json.encodeToString(list, waiting + report))   // kept first, so closing the app cannot lose it
        if (form.isEmpty()) return@withLock
        while (true) {
            val one = waiting.firstOrNull() ?: break
            try { post(one) } catch (e: IOException) { Log.i("Storyster", "REPORT_WAITS ${e.message}"); break }
            file.writeText(json.encodeToString(list, waiting.drop(1)))
        }
    } }

    private fun post(report: Report) {
        val line = URL(form).openConnection() as HttpURLConnection
        try {
            line.requestMethod = "POST"; line.doOutput = true; line.connectTimeout = 15_000; line.readTimeout = 15_000
            fun s(v: String) = URLEncoder.encode(v, "UTF-8")
            line.outputStream.use { it.write("${s(boxes.first)}=${s(report.subject)}&${s(boxes.second)}=${s(report.text)}".toByteArray()) }
            if (line.responseCode != 200) throw IOException("the form answered ${line.responseCode}")
        } finally { line.disconnect() }
    }
}
