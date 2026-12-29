// The one record every show is built around, the same one the iPhone keeps (writer-test/ios/Script.swift and Ledger.swift).
// A writer fills it in; voices, music and pictures read it and nothing further upstream.
package com.jbrick2070.storyster.story

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

val json = Json { ignoreUnknownKeys = true; encodeDefaults = true; explicitNulls = false }

/** look: what a camera would see; "" for a voice that is never seen, null when nobody has said yet. */
@Serializable data class CastMember(val name: String, val gender: String = "", val card: String = "", val look: String? = null)

/** speaker "" is a sound cue. */
@Serializable data class ScriptRow(val speaker: String, val text: String)

/** The real news behind a made-up story. */
@Serializable data class Origin(val title: String, val outlet: String, val date: String, val link: String)

/** picture: the empty place in a painter's words. object: one thing to show close up, "" if there is none. */
@Serializable data class Scene(val place: String = "", val picture: String = "", val `object`: String = "", val rows: List<ScriptRow> = emptyList())

@Serializable data class Script(
    val version: Int = 1, val bank: String = "", val title: String = "", val logline: String = "", val credit: String = "",
    val opening: String = "", val closing: String = "", val music: String = "",
    val cast: List<CastMember> = emptyList(), val scenes: List<Scene> = emptyList(), val origin: Origin? = null) {

    /** Fills what the writer left out, so no maker ever meets a hole. */
    fun complete() = copy(
        cast = cast.map { c ->
            if (c.look != null) c else {
                val kind = when { c.gender == "female" -> "woman"; c.gender == "male" -> "man"; c.card.isEmpty() -> "a person"; else -> "" }
                c.copy(look = listOf(kind, c.card).filter { it.isNotEmpty() }.joinToString(", "))
            }
        },
        scenes = scenes.map { if (it.picture.isEmpty()) it.copy(picture = it.place) else it })

    /** Every word of it, for the safety rules. */
    val words: String get() = (listOf(title, logline, credit, opening) + cast.flatMap { listOf(it.name, it.card, it.look ?: "") } + scenes.flatMap { s -> listOf(s.place, s.picture, s.`object`) + s.rows.flatMap { listOf(it.speaker, it.text) } } + listOf(closing, origin?.title ?: "", origin?.outlet ?: "")).filter { it.isNotEmpty() }.joinToString("\n")

    /** What is still missing, in words, or null. */
    val fault: String? get() {
        if (title.isEmpty() || opening.isEmpty() || closing.isEmpty() || credit.isEmpty()) return "The title, the credit or the announcer’s words are missing."
        if (scenes.size !in 1..MOST) return "It has ${scenes.size} scenes."
        scenes.indexOfFirst { s -> s.rows.none { it.speaker.isNotEmpty() } }.let { if (it >= 0) return "Scene ${it + 1} has no words." }
        val known = cast.map { it.name }.toSet() + setOf(ANNOUNCER, "")
        scenes.flatMap { it.rows }.firstOrNull { it.speaker !in known }?.let { return "${it.speaker} is not in the cast." }
        return null
    }

    /** Every row in the order it is heard, with its act: 0 opens the show, then each scene, and 5 closes it. */
    val performed: List<Pair<ScriptRow, Int>> get() =
        listOf(ScriptRow(ANNOUNCER, opening) to 0) + scenes.flatMapIndexed { n, s -> s.rows.map { it to n + 1 } } + (ScriptRow(ANNOUNCER, closing) to 5)

    /** The whole show on paper. */
    val paper: String get() = listOf(title.uppercase(), credit, "ANNOUNCER: $opening", text(scenes), "ANNOUNCER: $closing").filter { it.isNotEmpty() }.joinToString("\n\n") + "\n"

    companion object {
        const val ANNOUNCER = "ANNOUNCER"
        const val MOST = 4   // the music has room for four scenes

        /** Scenes as people write them: SCENE: where, NAME: words, [SOUND: what]. */
        fun text(scenes: List<Scene>) = scenes.joinToString("\n\n") { scene ->
            val lines = mutableListOf("SCENE: ${scene.place}")
            var last = ""
            for (row in scene.rows) {
                if (row.speaker.isEmpty()) lines += "[SOUND: ${row.text}]"
                else if (row.speaker == last) lines[lines.size - 1] += " " + row.text
                else lines += "${row.speaker}: ${row.text}"
                last = row.speaker
            }
            lines.joinToString("\n")
        }
    }
}

/** One line of the finished show and where it sits in the sound. `end` is when the next thing may start. */
@Serializable data class Cue(
    val who: String, val text: String, val sounds: String, val start: Double, val end: Double, val act: Int,
    val take: Double? = null,       // where this row starts in the voices-only recording
    val effect: String? = null,     // what a sound cue became
    val missed: Boolean? = null)    // true when some or all of the line could not be spoken

/** What the voices, the effects and the music did with a script. */
@Serializable data class SoundSheet(
    val voices: Map<String, String> = emptyMap(), val music: String = "", val rooms: List<String> = emptyList(),
    val note: String = "", val fault: String = "")

object Ledger {
    /** The first thing missing or wrong in a finished show's record, in words, or null when it is whole. */
    fun fault(script: Script, cues: List<Cue>, sheet: SoundSheet, seconds: Double): String? {
        script.fault?.let { return it }
        val rows = script.performed
        if (rows.size != cues.size) return "The script has ${rows.size} rows and the sound has ${cues.size}."
        for ((n, cue) in cues.withIndex()) {
            val (row, act) = rows[n]
            val which = "Row ${n + 1}"
            if (row.speaker != cue.who || row.text != cue.text || act != cue.act) return "$which is not what the script says."
            if (!(cue.end > cue.start) || cue.start < 0 || cue.end > seconds + 0.1) return "$which has no time in the show."
            if (n > 0 && cue.start < cues[n - 1].end - 0.01) return "$which starts before the last one ends."
            if (cue.take == null) return "$which does not say where its recording is."
            if (cue.who.isEmpty() != (cue.effect != null)) return "$which does not say what became of its sound."
            if (cue.who.isNotEmpty() && cue.sounds.isEmpty() && cue.missed != true) return "$which has no voice and does not say so."
            if (cue.who.isNotEmpty() && sheet.voices[cue.who] == null) return "${cue.who} has no voice."
        }
        val used = rows.map { it.first.speaker }.toSet().mapNotNull { sheet.voices[it] }
        if (used.size <= 12 && used.toSet().size != used.size) return "Two people share a voice."
        if (sheet.music.isEmpty()) return "The music is not named."
        if (sheet.rooms.size != script.scenes.size || "" in sheet.rooms) return "A scene does not say how its place sounds."
        script.cast.firstOrNull { it.look == null }?.let { return "${it.name} has no look." }
        script.scenes.indexOfFirst { it.picture.isEmpty() }.let { if (it >= 0) return "Scene ${it + 1} has no picture." }
        return null
    }
}
