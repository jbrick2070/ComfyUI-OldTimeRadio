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

/** app: the version that made it. safety: the rules it was checked with. reported: when its owner told us something is wrong with it. */
@Serializable data class Show(
    val id: String, val title: String, val seconds: Double, val made: Long, val cues: List<Cue>, val script: Script, val sheet: SoundSheet,
    val app: String = "", val writer: String = "", val voice: String = "", val look: String = "shadow", val reported: Long? = null, val safety: String? = null)

/** famous: whether a show is one of the classics that come with the app. movies: throws away what was made to share of one. reader: whether the AI that reads everything is on this phone. */
class Shelf(private val root: File, private val famous: (Show) -> Boolean = { false }, private val movies: (Show) -> Unit = {}, private val reader: () -> Boolean = { false }) {
    var shows by mutableStateOf(emptyList<Show>()); private set
    /** Made with older rules, so they wait until they were looked at again. */
    var checking by mutableStateOf(emptyList<Show>()); private set
    /** Stopped by the rules. They can only be deleted. */
    var held by mutableStateOf(emptyList<Show>()); private set
    var trouble by mutableStateOf("")

    init {
        root.mkdirs()
        root.listFiles()?.filter { it.name.startsWith("part-") }?.forEach { it.deleteRecursively() }   // the app was closed while keeping it
        val all = root.listFiles().orEmpty().mapNotNull { home -> runCatching { json.decodeFromString<Show>(File(home, "item.json").readText()) }.getOrNull()?.takeIf { it.id == home.name && sound(it).exists() } }.sortedByDescending { it.made }
        val now = Safety.shared.version
        val smart = reader()
        shows = all.filter { it.safety == now || it.safety == "$now words" && !smart }   // what only the word rules saw has to wait as soon as the reader is here
        held = all.filter { it.safety == "$now held" }
        checking = all - shows.toSet() - held.toSet()
    }

    /**
     * Looks at one show again. `judge` is null when there is no reader on this phone, and `fine` says whether a little picture may be seen.
     * Trouble that is not about the show, such as a reader that will not start, leaves it waiting for the next time.
     */
    suspend fun check(show: Show, judge: Judge?, fine: suspend (File) -> Boolean) {
        val rules = Safety.shared
        var whole = true
        var bad = false
        var out = false   // a picture was taken out
        try { if (!famous(show)) whole = rules.read((listOf(show.title) + show.cues.map { it.text } + show.script.words).joinToString("\n"), judge = judge) } catch (e: Held) { bad = true }
        if (!bad) for (n in show.script.cast.indices) File(home(show), "actor-$n.png").takeIf { it.exists() }?.let { if (!fine(it)) { it.delete(); movies(show); out = true } }   // a show is whole without it
        if (checking.none { it.id == show.id }) return   // it was deleted meanwhile
        checking = checking.filter { it.id != show.id }
        if (bad) movies(show)
        val next = show.copy(safety = rules.version + if (bad) " held" else if (whole) "" else " words")
        write(next)   // on a full phone the old note stays, and it is looked at again next time
        if (bad) held = held + next else shows = (shows + next).sortedByDescending { it.made }
        Log.i("Storyster", "SHELF checked, ${if (bad) "held back" else "fine"}${if (out) ", a picture was taken out" else ""}")
    }
    /** Whether only the word rules and the pictures are left to look at, so no reader has to be opened. */
    fun quick(show: Show) = famous(show) || Safety.shared.held(show.script.words) != null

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

    fun update(show: Show) { if (write(show)) shows = shows.map { if (it.id == show.id) show else it } else trouble = "That could not be kept. The phone may be full." }
    private fun write(show: Show): Boolean {
        val next = File(home(show), "item.part")
        return try { next.writeText(json.encodeToString(Show.serializer(), show)); next.renameTo(File(home(show), "item.json")) } catch (e: java.io.IOException) { false }
    }

    fun delete(show: Show) {
        File(home(show), "item.json").delete()   // whatever happens next, it is gone from the list
        home(show).deleteRecursively()
        shows = shows.filter { it.id != show.id }; held = held.filter { it.id != show.id }; checking = checking.filter { it.id != show.id }
        movies(show)
    }
}
