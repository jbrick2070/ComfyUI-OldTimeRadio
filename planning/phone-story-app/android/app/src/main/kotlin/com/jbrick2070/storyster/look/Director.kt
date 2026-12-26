// What the eye sees while a show plays, as data. The Director turns a finished show into shots; nothing here draws.
// The same cuts as writer-test/ios/Visuals.swift and Assembly.swift.
package com.jbrick2070.storyster.look

import com.jbrick2070.storyster.sound.Effects
import com.jbrick2070.storyster.sound.Style
import com.jbrick2070.storyster.story.Cue
import com.jbrick2070.storyster.story.Scene
import com.jbrick2070.storyster.story.Script
import com.jbrick2070.storyster.story.Show
import com.jbrick2070.storyster.story.cut
import kotlin.math.max
import kotlin.math.min

enum class ShotKind { Title, Wide, Two, Close, Object, Radio, Credits }   // Radio: the announcer, who is a voice and has no body
enum class Move { Hold, Closer, Back, Left, Right }

/** One picture on screen, for a run of rows. scene counts from 0; null when it is in no scene. seen: who is on screen, left to right. */
data class Shot(val kind: ShotKind, val scene: Int?, val first: Int, val last: Int, val seen: List<String> = emptyList(), val move: Move = Move.Hold, val weather: String = "")

object Director {
    private const val MOST = 3   // people on screen at once

    fun shots(script: Script, cues: List<Cue>): List<Shot> {
        val out = mutableListOf<Shot>()
        var said = 0             // words heard in the last shot
        val shown = mutableSetOf<Int>()
        var due = false
        var talks = 0
        var before = ""          // who was last seen speaking in this scene
        val visible = script.cast.filter { !it.look.isNullOrEmpty() }.map { it.name }.toSet()
        fun place(name: String) = script.cast.indexOfFirst { it.name == name }.coerceAtLeast(0)   // whoever is first in the cast is always on the left
        for ((i, cue) in cues.withIndex()) {
            val words = cue.text.cut { it == ' ' }.size
            fun cutTo(kind: ShotKind, scene: Int?, seen: List<String> = emptyList(), move: Move = Move.Hold) { out += Shot(kind, scene, i, i, seen, move, scene?.let { weather(script.scenes[it]) } ?: ""); said = words }
            fun stay() { out[out.size - 1] = out.last().copy(last = i); said += words }
            val fresh = i == 0 || cues[i - 1].act != cue.act
            val now = out.lastOrNull()
            if (fresh) { due = false; talks = 0; before = "" }
            if (cue.act == 0 || cue.act == 5) { if (fresh) cutTo(if (cue.act == 0) ShotKind.Title else ShotKind.Credits, null, move = if (cue.act == 0) Move.Closer else Move.Back) else stay(); continue }
            val n = cue.act - 1
            val scene = script.scenes[n]
            if (cue.who == Script.ANNOUNCER) { if (!fresh && now?.kind == ShotKind.Radio) stay() else cutTo(ShotKind.Radio, n); continue }
            if (cue.who.isNotEmpty() && n !in shown && mentions(cue.text, scene.`object`)) due = true
            // Whoever speaks here or in the next few lines may be in the wide picture. Anyone later has not come in yet.
            fun wide() {
                val near = cues.drop(i).takeWhile { it.act == cue.act }.filter { it.who.isNotEmpty() }.take(5).map { it.who }.filter { it in visible }.distinct()
                cutTo(ShotKind.Wide, n, near.take(MOST).sortedBy(::place), listOf(Move.Closer, Move.Left, Move.Right, Move.Back)[n % 4])
            }
            val speaker = if (cue.who in visible) cue.who else ""
            val last = before
            if (speaker.isNotEmpty()) before = speaker
            if (fresh || now == null || now.kind == ShotKind.Radio) { wide(); continue }
            if (cue.who.isEmpty()) { stay(); continue }   // a sound is heard over whatever is on screen
            if (due) { due = false; shown += n; cutTo(ShotKind.Object, n, move = Move.Closer); continue }
            if (speaker.isEmpty()) { if (now.kind == ShotKind.Wide && said + words <= 45) stay() else wide(); continue }   // a voice nobody sees
            if (now.kind == ShotKind.Close && now.seen == listOf(speaker) && said + words <= 45) { stay(); continue }
            if (now.kind == ShotKind.Two && speaker in now.seen && said + words <= 24) { stay(); continue }   // a quick exchange
            talks++
            val other = if (last != speaker) last else ""
            // Both faces when a talk begins, now and then after that, and for a line too short to cut to.
            if (other.isNotEmpty() && (talks % 4 == 1 || words < 4)) cutTo(ShotKind.Two, n, listOf(other, speaker).sortedBy(::place)) else cutTo(ShotKind.Close, n, listOf(speaker), Move.Closer)
        }
        return out
    }

    /** The place's name and what is in it: "wooden steps, weak light" alone would not say it is a back porch. */
    fun placeWords(scene: Scene) = when {
        scene.place.isEmpty() || scene.picture.contains(scene.place, true) -> scene.picture.ifEmpty { "a quiet room" }
        scene.picture.isEmpty() -> scene.place
        else -> "${scene.place}, ${scene.picture}"
    }

    /** Whether these words name the object. "A small bone charm on wet stone" is a charm, so stones do not count. */
    fun mentions(words: String, thing: String): Boolean {
        val name = thing(thing)
        if (name.length <= 2) return false
        val names = forms(name)
        return words.lowercase().cut { !it.isLetter() }.any { w -> forms(w).any { it in names } }
    }
    fun forms(word: String): Set<String> = when {   // the word, and what it could be one of
        word.length <= 3 || !word.endsWith("s") || word.endsWith("ss") -> setOf(word)
        listOf("xes", "ches", "shes", "sses").any { word.endsWith(it) } -> setOf(word, word.dropLast(1), word.dropLast(2))
        else -> setOf(word, word.dropLast(1))
    }
    private val stops = setOf("on", "in", "of", "with", "beside", "at", "by", "under", "near", "from", "over", "behind", "inside", "throwing", "holding", "burning", "lying", "that", "which", "against", "for", "to")
    private val done = setOf("written", "covered", "filled", "shaped", "wrapped", "tied", "marked", "stained", "carved", "engraved", "etched", "hidden", "tucked", "hanging", "sitting", "resting", "made", "sealed", "framed", "pinned", "addressed", "folded", "locked", "painted", "soaked", "stuffed")
    private val vague = setOf("pair", "piece", "set", "bunch", "pile", "stack", "bit")
    /** The one word an object is called by. */
    fun thing(words: String): String {
        fun noun(all: List<String>): String {
            val front = all.takeWhile { it !in stops }
            val rest = all.drop(front.size)
            val thing = (if (rest.isEmpty()) front.lastOrNull() else front.lastOrNull { it !in done }) ?: ""
            return if (thing in vague && rest.firstOrNull() == "of") noun(rest.drop(1)) else thing
        }
        return noun((words.lowercase().cut { it in ",.;(" }.firstOrNull() ?: "").cut { !it.isLetter() })
    }

    /** From the place, its picture and its sounds, not from what people say about the weather. */
    fun weather(scene: Scene): String {
        val said = (listOf(scene.place, scene.picture) + scene.rows.filter { it.speaker.isEmpty() }.map { it.text }).joinToString(" ").lowercase().cut { !it.isLetter() }.toSet()
        return listOf("snow" to setOf("snow", "snowy", "blizzard"), "rain" to setOf("rain", "rainy", "raining", "storm", "stormy", "thunder", "thunderstorm"), "fog" to setOf("fog", "foggy", "mist", "misty")).firstOrNull { row -> row.second.any { it in said } }?.first ?: ""
    }
}

/** Words on screen for a moment. Two short lines at most; a longer speech turns pages. */
class Caption(val who: String, val lines: List<String>, val start: Double, val end: Double)
/** One line at the end of the show: "Written by", "Gemma 4 E2B". */
class Credit(val job: String, val name: String)

/** The frame it is shown in. letters: in one caption line. */
enum class Shape(val width: Int, val height: Int, val letters: Int) { Wide(1920, 1080, 38), Tall(1080, 1920, 24), Square(1080, 1080, 28) }

/** A whole show laid out in time, for the screen and for a movie file, so the two can never differ. seconds: the sound, and quiet when the credits need it. */
class Reel(show: Show, val shape: Shape = Shape.Wide) {
    class Part(val shot: Shot, val start: Double, val end: Double)
    val title = show.title
    val roll = min(show.seconds, show.cues.lastOrNull()?.end ?: show.seconds)   // when the credits start, after the last word
    val credits = credits(show)
    val seconds = max(show.seconds, roll + min(15.0, max(3.0, 1 + 0.7 * credits.size)))
    val parts: List<Part>
    val captions = show.cues.flatMap { pages(it, shape.letters) }
    init {
        val shots = Director.shots(show.script, show.cues)
        val starts = shots.mapIndexed { i, s -> if (i == 0) 0.0 else show.cues[s.first].start }
        parts = shots.mapIndexed { i, s -> Part(s, starts[i], starts.getOrNull(i + 1) ?: max(starts[i], seconds)) }
    }
    fun part(time: Double) = parts.lastOrNull { it.start <= time } ?: parts.first()
    fun caption(time: Double) = captions.lastOrNull { it.start <= time && time < it.end }

    /** The first thing wrong with the plan, in words, or null when a movie can be made from it. */
    val fault: String? get() {
        if (parts.isEmpty()) return "There is nothing to show."
        if (parts[0].start != 0.0 || parts.last().end != seconds || parts.zipWithNext().any { it.first.end != it.second.start }) return "A moment has no picture."
        parts.indexOfFirst { it.end <= it.start }.let { if (it >= 0) return "Shot ${it + 1} has no time." }
        captions.firstOrNull { it.lines.size > 2 || it.start < 0 || it.end > seconds + 0.1 || it.end <= it.start }?.let { return "A caption does not fit: ${it.lines}" }
        if (captions.zipWithNext().any { it.first.end > it.second.start + 0.01 }) return "Two captions are up at once."
        return null
    }

    companion object {
        /** Breaks words into lines of about this many letters. */
        fun wrap(text: String, letters: Int) = text.cut { it.isWhitespace() }.fold(mutableListOf<String>()) { out, word -> if (out.isNotEmpty() && out.last().length + word.length < letters) out[out.size - 1] += " $word" else out += word; out }

        /** One row as pages, each up for its share of the letters. A sound is captioned only when the record says it was heard. */
        fun pages(cue: Cue, letters: Int): List<Caption> {
            val heard = cue.effect != null && cue.effect != Effects.OFF && cue.effect != Effects.NONE
            if (cue.end <= cue.start || (cue.who.isEmpty() && !heard)) return emptyList()
            val lines = wrap(if (cue.who.isEmpty()) "[${cue.text}]" else cue.text, letters)
            val all = max(1, lines.sumOf { it.length }).toDouble()
            val length = cue.end - cue.start
            var done = 0
            return lines.chunked(2).map { page -> val from = cue.start + length * done / all; done += page.sumOf { it.length }; Caption(cue.who, page, from, cue.start + length * done / all) }
        }

        fun credits(show: Show): List<Credit> {
            val script = show.script
            val heard = script.scenes.flatMap { it.rows }.map { it.speaker }.toSet()
            fun named(name: String) = name.lowercase().split(" ").joinToString(" ") { it.replaceFirstChar(Char::uppercase) }
            return listOfNotNull(show.sheet.voices[Script.ANNOUNCER]?.let { Credit("Announcer", it) }) +
                script.cast.filter { it.name in heard }.mapNotNull { one -> show.sheet.voices[one.name]?.let { Credit(named(one.name), it) } } +
                listOfNotNull(show.sheet.music.takeIf { it.isNotEmpty() && it != Style.None.title }?.let { Credit("Music", it) },
                    script.origin?.let { o -> Credit("From the news", listOf(o.title, o.outlet, o.date).filter { it.isNotEmpty() }.joinToString(", ")) },
                    script.credit.takeIf { it.isNotEmpty() }?.let { Credit("Story", it) },
                    show.writer.takeIf { it.isNotEmpty() }?.let { Credit("Written by", it) }, show.voice.takeIf { it.isNotEmpty() }?.let { Credit("Voices by", it) })
        }
    }
}
