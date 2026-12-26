// Everything made in the app, kept until it is deleted. Each show is a folder with item.json and its files,
// so a later maker can build on what is there.
package com.jbrick2070.storyster.story

import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import java.io.File

/** app: the version that made it. reported: when its owner told us something is wrong with it. */
@Serializable data class Show(
    val id: String, val title: String, val seconds: Double, val made: Long, val cues: List<Cue>, val script: Script, val sheet: SoundSheet,
    val app: String = "", val writer: String = "", val voice: String = "", val look: String = "shadow", val reported: Long? = null)

class Shelf(private val root: File) {
    var shows by mutableStateOf(emptyList<Show>()); private set
    var trouble by mutableStateOf("")

    init {
        root.mkdirs()
        root.listFiles()?.filter { it.name.startsWith("part-") }?.forEach { it.deleteRecursively() }   // the app was closed while keeping it
        shows = root.listFiles().orEmpty().mapNotNull { home -> runCatching { json.decodeFromString<Show>(File(home, "item.json").readText()) }.getOrNull()?.takeIf { it.id == home.name && sound(it).exists() } }.sortedByDescending { it.made }
    }

    fun home(show: Show) = File(root, show.id)
    fun sound(show: Show) = File(home(show), "sound.m4a")
    fun show(id: String?) = shows.firstOrNull { it.id == id }

    /** Puts a finished show on the shelf. `fill` writes its files into a new folder, which only takes its place once everything is there. */
    suspend fun keep(show: Show, fill: suspend (File) -> Unit) {
        val part = File(root, "part-${show.id}")
        withContext(Dispatchers.IO) {
            try {
                part.deleteRecursively(); part.mkdirs()
                fill(part)
                File(part, "item.json").writeText(json.encodeToString(Show.serializer(), show))
                home(show).deleteRecursively()
                if (!part.renameTo(home(show))) throw Trouble("The show could not be kept.")
            } finally { part.deleteRecursively() }
        }
        shows = listOf(show) + shows.filter { it.id != show.id }
        Log.i("Storyster", "SHELF kept, ${shows.size} on it")
    }

    fun update(show: Show) {
        val file = File(home(show), "item.json")
        val next = File(home(show), "item.part")
        try { next.writeText(json.encodeToString(Show.serializer(), show)); next.renameTo(file); shows = shows.map { if (it.id == show.id) show else it } } catch (e: java.io.IOException) { trouble = "That could not be kept. The phone may be full." }
    }

    fun delete(show: Show) {
        File(home(show), "item.json").delete()   // whatever happens next, it is gone from the list
        home(show).deleteRecursively()
        shows = shows.filter { it.id != show.id }
    }
}
