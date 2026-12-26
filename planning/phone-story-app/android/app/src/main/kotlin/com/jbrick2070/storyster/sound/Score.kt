// Music and sound effects made entirely in code: one four-note tune that returns all show, a sting between acts, a quiet bed,
// the sound of each place, and an effect for each sound the script calls for. Nothing here is a recording or a download.
// The same score as writer-test/ios/Score.swift and Rooms.swift, without the AI band, which only runs on iPhone today.
package com.jbrick2070.storyster.sound

import com.jbrick2070.storyster.story.Cue
import com.jbrick2070.storyster.story.cut
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/** Small repeatable random numbers, so the same show always gets the same music. */
class Dice(text: String) {
    private var state: ULong = text.codePoints().toArray().fold(14_695_981_039_346_656_037uL) { sum, c -> (sum xor c.toULong()) * 1_099_511_628_211uL } or 1uL
    fun next(): ULong { state = state xor (state shl 13); state = state xor (state shr 7); state = state xor (state shl 17); return state }
    fun pick(n: Int) = ((next() shr 20) % n.toULong()).toInt()
    fun noise() = (next() shr 40).toFloat() / (1 shl 23) - 1
}

enum class Style(val title: String) {
    Organ("Organ"), Piano("Piano"), None("Voices only");
    companion object {
        /** The iPhone's band has seven styles; each story names one. Here the quiet and jazzy ones go to the piano. */
        fun suits(music: String) = entries.firstOrNull { it.title == music } ?: if (music in setOf("Quiet piano", "Noir jazz", "Big band")) Piano else Organ
    }
}

/** A finished show in stereo at 24 kHz. It is taken to 48 as it is saved, so a long one never fills the memory. */
class Mix(val sound: Clip, val cues: List<Cue>, val rooms: List<String>, val unknown: List<String>)

object Score {
    const val RATE = 24000

    fun produce(voices: FloatArray, cues: List<Cue>, style: Style, title: String, places: List<String>): Mix {
        fun at(seconds: Double) = (seconds * RATE).toInt()
        if (style == Style.None || cues.isEmpty()) {
            val v = Sound.clean(voices.copyOf())
            return Mix(Loudness.set(Clip(v, v.copyOf()), RATE), cues.map { if (it.who.isEmpty()) it.copy(effect = Effects.OFF) else it }, places.map { Effects.OFF }, emptyList())
        }
        val dice = Dice(title)
        val player = Player(style, dice)
        // Lay the voices out again, with room for music between acts and for each effect.
        var length = at(4.6)
        val placed = mutableListOf<Cue>()
        val acts = mutableMapOf<Int, Pair<Double, Double>>()
        val effects = mutableListOf<Pair<String, Double>>()
        val unknown = mutableListOf<String>()
        val stings = mutableListOf<Pair<Int, Double>>()
        val copies = mutableListOf<Triple<Int, Int, Int>>()   // from, to, where
        for ((i, cue) in cues.withIndex()) {
            if (i > 0 && cue.act != cues[i - 1].act) { stings += cue.act to length.toDouble() / RATE; length += at(if (cue.act == 5) 2.2 else 3.0) }
            val start = length.toDouble() / RATE
            val moved = if (cue.who.isEmpty()) {
                val name = Effects.name(cue.text)
                if (name != null) effects += name to start else unknown += cue.text
                length += at(if (name == null) 0.9 else Effects.hold(name))
                cue.copy(start = start, end = length.toDouble() / RATE, effect = name ?: Effects.NONE)
            } else {
                val next = if (i + 1 < cues.size) cues[i + 1].start else voices.size.toDouble() / RATE
                val from = min(at(cue.start), voices.size)
                val to = min(max(at(next), at(cue.start)), voices.size)
                copies += Triple(from, to, length)
                length += to - from
                cue.copy(start = start, end = start + cue.end - cue.start)
            }
            acts[cue.act] = (acts[cue.act]?.first ?: moved.start) to moved.end
            placed += moved
        }
        val last = length.toDouble() / RATE
        length += at(8.5)   // the last chord needs all of it
        val speech = FloatArray(length)
        for ((from, to, where) in copies) voices.copyInto(speech, where, from, to)

        var music = FloatArray(length)
        player.theme(music, 0.0, false)
        for ((act, start) in stings) if (act != 5) player.sting(music, start, act)
        for (act in 1..4) {
            val (from, to) = acts[act] ?: continue
            if (act == 4 || to - from < 22) player.bed(music, from, to, act, act > 2)
            else { player.bed(music, from, from + 10, act, false); player.bed(music, to - 9, to, act, true) }
        }
        player.theme(music, last - 1.2, true)
        music = room(music)
        val noises = FloatArray(length)
        for ((name, start) in effects) Effects.add(name, noises, at(start), dice)

        // Music and long effects dip while anyone speaks, so the words always win.
        val loud = level(speech)
        val musicScale = loud * 0.65f / max(level(music), 1e-5f)
        val step = RATE / 100
        // From a quarter second before each line to its end, pauses included.
        val talking = BooleanArray(length / step + 1)
        for (cue in placed) if (cue.who.isNotEmpty()) for (block in max(0, at(cue.start - 0.25) / step)..max(0, at(cue.end) / step)) if (block < talking.size) talking[block] = true
        var gain = 1f
        for (block in 0 until length step step) {
            val ahead = talking[block / step]
            val from = gain
            gain += ((if (ahead) 0.16f else 1f) - gain) * if (ahead) 0.18f else 0.025f
            for (i in block until min(length, block + step)) music[i] = (music[i] * musicScale + noises[i]) * (from + (gain - from) * (i - block) / step)
        }
        // Each scene's place, from its sting to just past the next one. Two scenes in the same place are one stretch of sound.
        val rooms = places.map(Rooms::name)
        val air = Dice("$title rooms")
        class Stretch(val name: String, val from: Double, var to: Double)
        val scenes = mutableListOf<Stretch>()
        for (act in 1..4) {
            val (first, end) = acts[act] ?: continue
            if (act - 1 !in places.indices) continue
            val name = rooms[act - 1]
            val from = (stings.firstOrNull { it.first == act }?.second ?: first) + 0.8
            val before = scenes.lastOrNull()
            if (before != null && act > 1 && before.name == name && places[act - 1] == places[act - 2]) before.to = end + 1.4 else scenes += Stretch(name, from, end + 1.4)
        }
        val left = music
        val right = music.copyInto(noises)   // a place sounds a little different to each ear, which is what makes it feel wide
        for (scene in scenes) for (side in listOf(left, right)) Rooms.add(scene.name, side, at(scene.from), at(scene.to), loud * 0.045f, air)
        Sound.clean(speech)
        for (i in speech.indices) { left[i] += speech[i]; right[i] += speech[i] }
        return Mix(Loudness.set(Clip(left, right), RATE), placed, rooms, unknown)
    }

    /** How loud something is while it is sounding, leaving out the silences. */
    fun level(x: FloatArray): Float {
        var sum = 0.0
        var count = 0
        for (v in x) if (abs(v) > 0.003f) { sum += v * v; count++ }
        return if (count > 0) sqrt(sum / count).toFloat() else 0f
    }

    /** A small wooden room around the music. */
    private fun room(dry: FloatArray): FloatArray {
        val wet = FloatArray(dry.size)
        for ((delay, back) in listOf(797 to 0.80f, 887 to 0.78f, 1013 to 0.76f, 1117 to 0.74f)) {
            val line = FloatArray(delay)
            var k = 0
            var soft = 0f
            for (i in dry.indices) {
                val y = line[k]
                soft += (y - soft) * 0.55f
                line[k] = dry[i] + soft * back
                wet[i] += y * 0.25f
                k = if (k + 1 == delay) 0 else k + 1
            }
        }
        for (delay in listOf(241, 83)) {
            val line = FloatArray(delay)
            var k = 0
            for (i in wet.indices) {
                val y = line[k]
                val x = wet[i] + y * 0.6f
                line[k] = x
                wet[i] = y - x * 0.6f
                k = if (k + 1 == delay) 0 else k + 1
            }
        }
        for (i in wet.indices) wet[i] = dry[i] * 0.8f + wet[i] * 0.35f
        return wet
    }

    /** The musician: the show's own four notes, in steps above the home note, and how many beats each lasts. */
    class Player(private val style: Style, dice: Dice) {
        private val root = 57.0 + dice.pick(6) - 2   // a minor key somewhere from G to C
        private val chords = ways[dice.pick(ways.size)]
        private val tune = tunes[dice.pick(tunes.size)]
        private val beats = listOf(listOf(1.5, 0.5, 1.0, 1.0), listOf(1.0, 0.5, 0.5, 2.0), listOf(0.5, 0.5, 1.0, 2.0))[dice.pick(3)]
        private val organ = style == Style.Organ

        private fun note(out: FloatArray, pitch: Double, start: Double, length: Double, volume: Float, swell: Double = 0.03) {
            val hz = 440 * 2.0.pow((pitch - 69) / 12)
            val first = max(0, (start * RATE).toInt())
            val tail = if (organ) 0.3 else 0.5
            val n = ((length + tail) * RATE).toInt()
            val rise = if (organ) max(0.03, swell).toFloat() else 0.004f
            for ((times, loud, fade) in if (organ) pipes else strings) {
                if (hz * times >= RATE * 0.45) continue
                val turn = (2 * PI * hz * times / RATE).toFloat()
                val drop = exp(-fade / RATE).toFloat()
                var angle = 0f
                var amp = loud * volume
                for (i in 0 until min(n, out.size - first)) {
                    val t = i.toFloat() / RATE
                    val edge = min(1f, t / rise) * min(1f, (n - i) / (tail * RATE).toFloat())
                    if (organ) {   // its slowly turning speaker
                        out[first + i] += wave(angle) * amp * edge * (1 + 0.13f * wave(t * 38))
                        angle += turn * (1 + 0.0025f * wave(t * 38 + 1))
                    } else { out[first + i] += wave(angle) * amp * edge; angle += turn }
                    if (angle > TURN) angle -= TURN
                    amp *= drop
                }
            }
        }

        /** Plays the tune once. `last` replaces its final note; `major` turns it from a minor key to a happy one. */
        private fun sing(out: FloatArray, start: Double, beat: Double, lift: Double, volume: Float, last: Double? = null, major: Boolean = false) {
            var at = start
            for (i in 0 until 4) {
                val step = if (i == 3) last ?: tune[i] else tune[i]
                note(out, root + lift + if (major && step == 3.0) 4.0 else if (major && step == 8.0) 9.0 else step, at, beats[i] * beat * 0.95, volume)
                at += beats[i] * beat
            }
        }

        fun theme(out: FloatArray, start: Double, ending: Boolean) {
            val beat = if (ending) 0.92 else 0.72
            // The tune over the home chord, then again, leaning on the last chord. At the end of the show it comes back happy.
            val line = listOf(chords[0], chords[0], if (ending) listOf(0.0, 4.0, 7.0) else chords[1], if (ending) listOf(-5.0, -1.0, 2.0) else chords[3])
            sing(out, start, beat, 12.0, 0.30f)
            sing(out, start + beat * 4, beat, 12.0, 0.30f, 2.0, ending)
            for ((i, chord) in line.withIndex()) {
                val at = start + i * beat * 2
                note(out, root - 24 + chord[0], at, beat * 2, 0.34f)
                for ((k, step) in chord.withIndex()) note(out, root - 12 + step + if (organ) 12 else 0, at + if (organ) 0.0 else k * beat / 3, beat * 1.9, 0.15f)
            }
            val close = start + beat * 8   // lands home; the last time it turns major, for a goodnight
            for (step in listOf(-24.0, -12.0, 0.0, if (ending) 4.0 else 3.0, 7.0, 12.0)) note(out, root + step, close, if (ending) 1.6 else 1.2, 0.20f)
        }

        fun sting(out: FloatArray, start: Double, act: Int) {
            // The same tune each time: bright, then low and slow, then with a wrong last note that lands on a scare chord.
            when (act) {
                1 -> { sing(out, start + 0.15, 0.42, 12.0, 0.28f); for (step in listOf(-24, -12, 0, 3)) note(out, root + step, start + 0.15, 1.8, 0.14f) }
                2 -> { sing(out, start + 0.10, 0.52, -12.0, 0.36f); for (step in listOf(-24, -17, -12)) note(out, root + step, start + 0.10, 2.2, 0.16f) }
                else -> { sing(out, start + 0.05, 0.30, if (act == 3) 0.0 else -12.0, 0.32f, 6.0); for (step in listOf(-24, -12, 0, 3, 6, 9)) note(out, root + step + act - 3, start + 1.35, 1.2, 0.27f) }
            }
        }

        fun bed(out: FloatArray, start: Double, end: Double, act: Int, tense: Boolean) {
            var at = start
            var i = 0
            while (at < end - 1) {
                val long = min(4.0, end - at)
                val chord = chords[i % chords.size]
                val singing = i % chords.size == 0 && long == 4.0
                // Under the talk the tune only shows up over its own chord: high in act 1, lower after that, wrong at the end.
                if (singing) sing(out, at + 0.4, 0.85, if (act == 1) 12.0 else if (act == 2) 0.0 else -12.0, if (act > 2) 0.17f else 0.13f, if (act > 2) 6.0 else null)
                if (organ) for (step in if (tense) listOf(chord[0] - 12, chord[0] - 5, chord[0]) else listOf(chord[0] - 12, chord[1], chord[2])) note(out, root + step, at, long, 0.12f, 0.9)
                else {
                    note(out, root - 24 + chord[0], at, long, 0.22f)
                    for ((k, on) in listOf(0.5, 1.5, 2.5, 3.5).withIndex()) if (on < long && !singing) note(out, root + chord[(k + i) % 3] + if (tense) 0 else 12, at + on, 0.8, 0.11f)
                }
                at += 4; i++
            }
        }

        private companion object {
            val home = listOf(0.0, 3.0, 7.0); val sixth = listOf(-4.0, 0.0, 3.0); val fourth = listOf(-7.0, -4.0, 0.0); val fifth = listOf(-5.0, -1.0, 2.0); val seventh = listOf(-2.0, 2.0, 5.0)
            val ways = listOf(listOf(home, sixth, fourth, fifth), listOf(home, fourth, seventh, fifth), listOf(home, seventh, sixth, fifth))
            val tunes = listOf(listOf(7, 8, 7, 3), listOf(0, 3, 7, 12), listOf(12, 7, 8, 7), listOf(0, 7, 5, 3), listOf(3, 2, 0, 7), listOf(7, 3, 5, 0), listOf(0, 2, 3, 7), listOf(12, 8, 7, 3)).map { t -> t.map { it.toDouble() } }
            // Each partial: how many times the pitch, how loud, how fast it dies away.
            val pipes = listOf(Triple(0.5, 0.45f, 0.0), Triple(1.0, 1f, 0.0), Triple(1.5, 0.22f, 0.0), Triple(2.0, 0.55f, 0.0), Triple(3.0, 0.22f, 0.0), Triple(4.0, 0.16f, 0.0))
            val strings = (1..8).map { Triple(it * sqrt(1 + 0.0004 * it * it), it.toDouble().pow(-1.35).toFloat(), 0.7 + 0.55 * it) }
        }
    }
}

internal const val TURN = (2 * PI).toFloat()
private val curve = FloatArray(4097) { sin(2 * PI * it / 4096).toFloat() }
/** A sine from a table: ten times quicker than the real one, and nobody can hear the difference. */
internal fun wave(angle: Float): Float {
    val x = angle * (4096 / TURN)
    val whole = floor(x)
    val i = whole.toInt() and 4095
    return curve[i] + (curve[i + 1] - curve[i]) * (x - whole)
}

/** The quiet sound of a place, under a whole scene, so voices stop sounding as if they were recorded in nothing. */
object Rooms {
    private val table = listOf(
        "rain" to listOf("rain", "storm", "stormy", "rainy", "downpour"),
        "sea" to listOf("lighthouse", "sea", "ocean", "beach", "shore", "harbor", "dock", "pier", "coast", "cove", "boat", "ship", "island", "coastal", "cliff"),
        "hum" to listOf("kitchen", "diner", "bakery", "restaurant", "laboratory", "lab", "hospital", "office", "engine", "station", "submarine", "spaceship", "studio", "deck", "bridge", "factory", "basement", "bunker", "shop", "store"),
        "night" to listOf("garden", "forest", "woods", "field", "farm", "porch", "park", "swamp", "graveyard", "cemetery", "camp", "campfire", "yard", "village"),
        "wind" to listOf("mountain", "desert", "tower", "attic", "rooftop", "roof", "moor", "hill", "cave", "castle", "ruins", "road", "hilltop"),
        "city" to listOf("street", "alley", "city", "apartment", "bar", "cafe", "hotel", "market", "train", "subway", "downtown"))

    /** The sound that suits a place; a plain quiet room when nothing else fits. */
    fun name(place: String): String {
        val said = place.lowercase().cut { !it.isLetter() }
        return table.firstOrNull { row -> row.second.any { key -> said.any { it == key || it == key + "s" } } }?.first ?: "room"
    }

    /** Lays one place's sound over `from` to `end`, fading in and out, at the loudness asked for. */
    fun add(name: String, out: FloatArray, from: Int, end: Int, level: Float, dice: Dice) {
        val n = min(end, out.size) - from
        val rate = Score.RATE.toFloat()
        val fade = 1.2f * rate
        if (from < 0 || n <= rate) return
        var low = 0f; var lower = 0f; var body = 0f; var drop = 0f; var turn = 0f; var sum = 0.0
        val made = FloatArray(n)
        fun swing(every: Float, t: Float) = 0.5f + 0.5f * wave(TURN * t / every)
        fun soft(hiss: Float, keep: Float): Float { low += (hiss - low) * keep; lower += (low - lower) * keep; return lower }
        for (i in 0 until n) {
            val t = i / rate
            val hiss = dice.noise()
            val v = when (name) {
                "sea" -> soft(hiss, 0.16f) * (0.35f + swing(7.3f, t).pow(2) + 0.6f * swing(11.9f, t + 3).pow(2))
                "rain" -> {
                    if (dice.pick(260) == 0) drop = 0.5f   // single drops over the wash
                    drop *= 0.985f
                    (hiss - soft(hiss, 0.5f)) * 0.30f + lower * 0.35f + hiss * drop * 0.6f
                }
                "wind" -> soft(hiss, 0.045f + 0.02f * swing(9.1f, t)) * (0.4f + swing(6.7f, t) * swing(15.3f, t + 2) * 1.6f)
                "night" -> {   // crickets: three quick chirps, then a rest
                    val beat = t % 1.3f
                    turn += TURN * 4150 / rate; if (turn > TURN) turn -= TURN
                    soft(hiss, 0.06f) * 0.5f + if (beat < 0.42f) wave(turn) * abs(wave(beat / 0.14f * PI.toFloat())).pow(2) * 0.035f else 0f
                }
                "city" -> soft(hiss, 0.03f) * (0.6f + swing(8.7f, t).pow(3) * 1.4f)
                "hum" -> {
                    turn += TURN * 120 / rate; if (turn > TURN) turn -= TURN
                    soft(hiss, 0.10f) * 0.35f + (wave(turn) + 0.5f * wave(2 * turn) + 0.2f * wave(3 * turn)) * 0.035f
                }
                else -> soft(hiss, 0.07f) * 0.5f
            }
            body += (v - body) * 0.008f   // take out the rumble no phone can play
            made[i] = v - body
            sum += made[i] * made[i]
        }
        val scale = level / max(sqrt(sum / n).toFloat(), 1e-6f)
        for (i in 0 until n) out[from + i] += made[i] * scale * min(1f, min(i / fade, (n - i) / fade))
    }
}

/** The sound-effects table: noise, thumps and tones shaped to suggest the real thing. */
object Effects {
    const val NONE = "none"
    const val OFF = "off"
    private val table = listOf(
        "knock" to listOf("knock"),
        "thunder" to listOf("thunder", "thunderclap", "lightning"),
        "rain" to listOf("rain", "downpour", "storm"),
        "waves" to listOf("wave", "sea", "surf", "ocean", "tide"),
        "wind" to listOf("wind", "gust", "breeze", "howl"),
        "bell" to listOf("bell", "doorbell", "chime", "gong", "ding"),
        "phone" to listOf("phone", "telephone", "ring"),
        "glass" to listOf("glass", "shatter", "clink", "coin"),
        "whistle" to listOf("whistle"),
        "shot" to listOf("gun", "gunshot", "gunfire", "shot", "bang", "blast", "explosion"),
        "crash" to listOf("crash", "thud", "slam", "bump", "smash", "fall", "falls", "drop"),
        "creak" to listOf("creak", "groan", "hinge", "screech", "scrape", "squeak"),
        "steps" to listOf("footstep", "steps", "walk", "stairs"),
        "clock" to listOf("clock", "tick"),
        "foghorn" to listOf("foghorn", "horn", "ship"),
        "siren" to listOf("siren", "alarm"),
        "engine" to listOf("engine", "car", "truck", "motor", "train", "boat", "whir"),
        "heart" to listOf("heart", "heartbeat", "pulse"),
        "beep" to listOf("beep", "blip", "bleep"),
        "static" to listOf("static", "radio", "crackle", "buzz", "hum"),
        "sizzle" to listOf("sizzle", "sizzling", "fry", "steam", "hiss", "leak"),
        "rustle" to listOf("rustle", "paper", "page", "fabric", "leaves", "shuffle"),
        "water" to listOf("splash", "drip", "water", "pour", "bubble", "gurgle"),
        "metal" to listOf("metal", "metallic", "clank", "clang", "clatter", "rattle", "dishes", "chain"),
        "click" to listOf("click", "switch", "lock", "key", "snap", "latch"),
        "door" to listOf("door"),
        "thump" to listOf("clunk", "thunk", "thump"),
        "rustle" to listOf("slide", "slid", "drag"))   // the vaguest words come last

    /** "Rings" and "knocking" count, but "card" is not a car. */
    fun same(word: String, key: String) = word == key ||
        (word.startsWith(key) && word.drop(key.length) in if (key.length < 4) listOf("s") else listOf("s", "es", "ed", "ing", "y")) ||
        word == key + key.last() + "ed" || word == key + key.last() + "ing" ||   // slammed, humming
        (key.endsWith("e") && (word == key.dropLast(1) + "ing" || word == key.dropLast(1) + "y"))   // crackling, creaky

    fun name(text: String): String? {
        val said = text.lowercase().cut { !it.isLetter() }
        return table.firstOrNull { row -> row.second.any { key -> said.any { same(it, key) } } }?.first
    }

    fun hold(name: String) = when (name) { "rain", "waves", "wind", "engine", "static", "sizzle" -> 1.9; "whistle", "thunder", "siren", "foghorn", "steps", "phone", "clock" -> 2.0; else -> 1.3 }

    fun add(name: String, out: FloatArray, first: Int, dice: Dice) {
        val rate = Score.RATE.toFloat()
        fun put(start: Float, length: Float, sound: (Float) -> Float) {
            val n = (length * rate).toInt()
            val at = first + (start * rate).toInt()
            for (i in 0 until min(n, out.size - at)) out[at + i] += sound(i / rate) * min(1f, (n - i) / (0.02f * rate))
        }
        var low = 0f
        var lower = 0f
        /** Noise with the top taken off; `keep` near 0 is a rumble, near 1 a hiss. */
        fun dull(keep: Float): Float { low += (dice.noise() - low) * keep; lower += (low - lower) * keep; return lower }
        fun bright(keep: Float): Float { val n = dice.noise(); low += (n - low) * keep; return n - low }
        fun tone(hz: Float, t: Float) = wave(TURN * ((hz * t) % 1f))
        fun die(x: Float) = exp(-x)
        fun thump(at: Float, hz: Float, size: Float, fall: Float) = put(at, 0.35f) { t -> (tone(hz * (1 + 0.6f * die(t * 40)), t) + dull(0.25f) * 1.5f) * die(t * fall) * size }
        fun swell(t: Float, whole: Float) = min(1f, t / 0.5f) * min(1f, (whole - t) / 2)
        when (name) {
            "knock" -> for (i in 0 until 3) thump(0.05f + i * 0.24f, 175f, 0.5f, 26f)
            "thump" -> { thump(0.05f, 95f, 0.5f, 18f); thump(0.3f, 78f, 0.28f, 20f) }
            "whistle" -> for ((at, long) in listOf(0f to 0.45f, 0.6f to 1.2f)) put(at, long) { t -> ((tone(622f, t) + tone(740f, t) + tone(932f, t) * 0.8f) * 0.085f + bright(0.5f) * 0.05f) * min(1f, t * 14) * min(1f, (long - t) * 8) }   // a steam train's chord, with breath in it
            "beep" -> for (i in 0 until 3) put(0.05f + i * 0.32f, 0.14f) { t -> tone(1050f, t) * 0.16f * min(1f, t * 200) }
            "door" -> { put(0.05f, 0.05f) { t -> bright(0.4f) * 0.3f * die(t * 90) }; thump(0.35f, 85f, 0.6f, 16f) }
            "crash" -> { thump(0.05f, 62f, 0.75f, 11f); put(0.05f, 0.5f) { t -> dull(0.6f) * 0.8f * die(t * 10) } }
            "shot" -> put(0.05f, 0.9f) { t -> dull(0.75f) * (1.4f * die(t * 22) + 0.25f * die(t * 4)) }
            "steps" -> for (i in 0 until 4) thump(0.05f + i * 0.46f, if (i % 2 == 0) 105f else 92f, 0.32f, 30f)
            "thunder" -> put(0f, 4f) { t -> dull(0.035f) * 5 * (die(t * 1.3f) + 0.5f * die(((t - 0.9f) * 3).pow(2))) }
            "rain" -> put(0f, 8f) { t -> (bright(0.35f) * 0.10f + dull(0.5f) * 0.06f) * swell(t, 8f) }
            "wind" -> put(0f, 7f) { t -> dull(0.05f + 0.03f * wave(t * 1.7f)) * 1.5f * (0.7f + 0.3f * wave(t * 2.3f)) * swell(t, 7f) }
            "waves" -> put(0f, 8f) { t -> dull(0.22f) * 0.8f * (0.5f + 0.5f * wave(t * 1.75f - 1)).pow(2) * swell(t, 8f) }
            "phone" -> for (i in 0 until 2) put(i.toFloat(), 0.62f) { t -> (tone(1330f, t) + tone(1720f, t) * 0.8f) * 0.14f * abs(tone(11f, t)) }
            "bell" -> put(0f, 3f) { t -> (tone(660f, t) * die(t * 1.6f) + tone(1782f, t) * 0.5f * die(t * 3) + tone(2740f, t) * 0.3f * die(t * 5)) * 0.25f }
            "glass" -> repeat(14) { val hz = 2300f + dice.pick(6200); val at = dice.pick(100) / 100f; put(at * at * 0.6f, 0.35f) { t -> tone(hz, t) * die(t * 20) * 0.11f } }
            "clock" -> for (i in 0 until 4) put(0.05f + i * 0.5f, 0.05f) { t -> (tone(if (i % 2 == 0) 2100f else 1650f, t) + bright(0.4f)) * die(t * 130) * 0.3f }
            "click" -> for (at in listOf(0.05f, 0.17f)) put(at, 0.05f) { t -> (tone(1500f, t) + bright(0.4f)) * die(t * 120) * 0.3f }
            "creak" -> { var phase = 0f; put(0.05f, 1.1f) { t -> phase += (55 + 70 * wave(t * 2.6f)) / rate; val p = phase - floor(phase); die(p * 14) * tone(620 + 240 * t, t) * 0.32f * min(1f, t * 6) } }
            "foghorn" -> put(0f, 2.4f) { t -> (tone(98f, t) + tone(196f, t) * 0.6f + tone(294f, t) * 0.35f) * 0.22f * min(1f, t * 5) * min(1f, (2.4f - t) * 2) }
            "siren" -> { var phase = 0f; put(0f, 2.6f) { t -> phase += (720 + 240 * wave(t * 3.4f)) / rate; (wave(TURN * (phase % 1f)) + 0.3f * wave(TURN * (3 * phase % 1f))) * 0.14f * min(1f, t * 3) * min(1f, (2.6f - t) * 2) } }
            "engine" -> put(0f, 5f) { t -> (tone(46f, t) + tone(92f, t) * 0.7f + tone(138f, t) * 0.5f) * 0.13f * (1 + 0.4f * tone(11.5f, t)) * swell(t, 5f) + dull(0.12f) * 0.3f * swell(t, 5f) }
            "heart" -> for (i in 0 until 2) { thump(0.05f + i * 0.75f, 56f, 0.6f, 15f); thump(0.29f + i * 0.75f, 48f, 0.42f, 15f) }
            "static" -> put(0f, 2.2f) { t -> bright(0.3f) * (0.09f + if (dice.pick(900) == 0) 0.6f else 0f) * swell(t, 2.6f) }
            "sizzle" -> put(0f, 5f) { t -> bright(0.6f) * (0.14f + 0.06f * wave(t * 31)) * swell(t, 5f) }
            "rustle" -> for (i in 0 until 3) put(0.05f + i * 0.27f, 0.25f) { t -> bright(0.5f) * 0.22f * wave(t / 0.25f * PI.toFloat()) }
            "metal" -> for (i in 0 until 3) { val up = 1 + dice.pick(30) / 100f; put(0.05f + i * 0.23f, 0.6f) { t -> (tone(870 * up, t) + tone(2210 * up, t) * 0.7f + tone(3940 * up, t) * 0.5f) * die(t * 11) * 0.17f } }
            "water" -> for (i in 0 until 5) { val hz = 500f + dice.pick(700); put(0.05f + i * 0.21f, 0.15f) { t -> tone(hz * (1 + t * 5), t) * die(t * 28) * 0.28f } }
        }
    }
}
