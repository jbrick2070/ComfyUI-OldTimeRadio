// Runs one whole show, in the order the phone's memory allows: the writer finishes and leaves, then the voices, then the music.
// Every step is published as it really happens, so the making page can put on a show.
package com.jbrick2070.storyster.story

import android.graphics.Bitmap
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.jbrick2070.storyster.App
import com.jbrick2070.storyster.BuildConfig
import com.jbrick2070.storyster.look.Mouths
import com.jbrick2070.storyster.look.PictureGuard
import com.jbrick2070.storyster.models.GuardEngine
import com.jbrick2070.storyster.models.LipsEngine
import com.jbrick2070.storyster.models.ModelJob
import com.jbrick2070.storyster.models.PainterEngine
import com.jbrick2070.storyster.models.VoiceEngine
import com.jbrick2070.storyster.models.WriterEngine
import com.jbrick2070.storyster.share.Aac
import com.jbrick2070.storyster.sound.Score
import com.jbrick2070.storyster.sound.Style
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.ListSerializer
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.UUID
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

enum class LineKind { Script, Sound, Step, Plan, Person, Fault, Booth }
data class LogLine(val id: Int, val kind: LineKind, val who: String, val text: String)
enum class At { Home, Writing, Voices, Mixing, Ready, Failed }

/** A story the AI finished whose recording was cut short, by a crash or by closing the app. It can still be performed. */
@Serializable data class Draft(val id: String, val script: Script, val flag: String, val music: Style? = null)

class Studio(private val app: App) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var work: Job? = null

    var at by mutableStateOf(At.Home); private set
    val making get() = at == At.Writing || at == At.Voices || at == At.Mixing
    var log by mutableStateOf(emptyList<LogLine>()); private set
    var title by mutableStateOf(""); private set
    var failure by mutableStateOf(""); private set
    var steps by mutableStateOf(emptyList<WriteStep>()); private set
    var step by mutableIntStateOf(0); private set
    private var part by mutableDoubleStateOf(0.0)
    var takes by mutableIntStateOf(0); private set
    var lines by mutableIntStateOf(1); private set
    var onMic by mutableStateOf<Pair<String, String>?>(null); private set      // who is speaking, in which voice
    var wave by mutableStateOf(FloatArray(0)); private set
    var sounds by mutableStateOf(""); private set                              // the very sounds the voice was just given
    var began by mutableLongStateOf(0L); private set
    var opening by mutableStateOf(""); private set                              // the AI that is being loaded, which takes a few seconds
    var reading by mutableStateOf(false); private set                           // the safety rules are looking at what was just written
    var heldBack by mutableStateOf(false); private set                          // they stopped this one, so the same request is not worth another try
    private var heldAt = 0L
    /** What the filter said, for ten minutes or until the next show. A report from any page takes it along. */
    val justHeld get() = if (heldBack && SystemClock.elapsedRealtime() - heldAt < 600_000) failure else ""
    var made by mutableStateOf<String?>(null); private set                      // the finished show's id

    /** 0 to 1 over the whole job. Writing is about half the wait. */
    val share get() = when (at) {
        At.Home, At.Failed -> 0.0
        At.Writing -> min(1.0, (step + part) / max(1, steps.size)) * 0.5
        At.Voices -> 0.5 + 0.42 * takes / max(1, lines)
        At.Mixing -> 0.95
        At.Ready -> 1.0
    }

    private val draftFile = File(app.filesDir, "drafts.json")
    var drafts by mutableStateOf(runCatching { json.decodeFromString<List<Draft>>(draftFile.readText()) }.getOrDefault(emptyList()).filter { app.banks.famous(app.banks.bank(it.script.bank)) || Safety.shared.held(it.script.words) == null }); private set
    private fun save(all: List<Draft>) {
        drafts = all
        runCatching { val next = File(app.filesDir, "drafts.part"); next.writeText(json.encodeToString(ListSerializer(Draft.serializer()), all)); next.renameTo(draftFile) }.onFailure { Log.w("Storyster", "DRAFT_NOT_KEPT", it) }
    }
    fun drop(draft: Draft) { if (!making) save(drafts - draft) }

    private var nextId = 0
    private var liveId = -1
    private var people = emptySet<String>()
    private val planning get() = steps.getOrNull(step)?.lines == 0
    private val hiding get() = steps.getOrNull(step)?.sealed == true
    private fun add(kind: LineKind, text: String, who: String = "") {
        log = (log + LogLine(++nextId, kind, who, text)).takeLast(40)
        if (BuildConfig.DEBUG) Log.i("Storyster", "LOG ${(SystemClock.elapsedRealtime() - began) / 100 / 10.0} $kind $who: $text")
    }

    fun start(bank: Bank, choice: String, music: Style? = null) = run { make(bank, choice, null, music) }
    fun finish(draft: Draft) = run { make(app.banks.bank(draft.script.bank), "", draft, draft.music) }
    private var last: (suspend () -> Unit)? = null
    private fun run(what: suspend () -> Unit) {
        if (work?.isActive == true) return
        last = what
        work = scope.launch {
            try { what() } catch (e: CancellationException) { at = At.Home; throw e } catch (e: Throwable) {   // running out of memory is not an Exception
                if (e is Held) {   // nothing of it stays, on the screen or on the phone
                    Log.i("Storyster", "HELD_BACK ${e.id}")
                    heldBack = true; heldAt = SystemClock.elapsedRealtime(); log = emptyList(); title = ""; people = emptySet(); steps = emptyList()
                    save(drafts.filter { it.id != made }); made = null
                } else Log.w("Storyster", "SHOW_FAILED", e)
                failure = (e as? Trouble)?.words ?: if (e is OutOfMemoryError) "The phone ran out of memory. Close other apps and try again." else "Something went wrong. ${e.message ?: ""}".trim()
                at = At.Failed
            } finally { onMic = null; opening = ""; reading = false; mixed = null; extras.clear() }
        }
    }
    /** The same request once more. A story that was already written is only performed again. */
    fun again() { val written = drafts.lastOrNull()?.takeIf { it.id == made }; if (written != null) finish(written) else last?.let { run(it) } }
    fun cancel() { work?.cancel() }
    fun home() { if (!making) { at = At.Home; log = emptyList() } }

    private suspend fun make(bank: Bank?, choice: String, again: Draft?, music: Style?) {
        if (bank == null && again == null) throw Trouble("The place this story came from is gone.")
        log = emptyList(); title = ""; failure = ""; steps = emptyList(); step = 0; part = 0.0; takes = 0; lines = 1; people = emptySet(); wave = FloatArray(0); heldBack = false
        began = SystemClock.elapsedRealtime(); at = At.Writing; made = again?.id
        add(LineKind.Step, "NEW SHOW")
        val card = app.models.first(ModelJob.writer) { app.store.ready(it) }
        var id = again?.id ?: UUID.randomUUID().toString()
        var whole = true   // whether everything was read by the AI too, and not only by the word rules
        val none = Ask { _, _, _ -> throw Trouble("This one uses no AI writer.") }
        val (script, flag) = when {
            again != null -> (if (app.banks.famous(bank)) again.script else reader(card) { judge ->   // it may be older than the rules
                whole = Safety.shared.read(again.script.words, judge = judge)
                WriterRoom(app.banks, judge, none).plain(again.script.complete())
            }) to again.flag
            !bank!!.usesAI -> {
                val material = app.banks.material(bank, choice)
                val (words, fault) = if (app.banks.famous(bank)) WriterRoom(app.banks, null, none).write(bank, material, ::hear) else {
                    Safety.shared.check(material.words)   // before anything heavy is opened
                    reader(card) { judge -> val room = WriterRoom(app.banks, judge, none); room.write(bank, material, ::hear).also { whole = room.whole } }
                }
                words.complete() to fault
            }
            card == null -> throw Trouble("New stories need a writer. Get one on the Models page.")
            else -> {
                val material = app.banks.material(bank, choice)   // refused before anything heavy is opened
                opening = card.name
                app.stage.use(app.models.engine(card, app.store.place(card)) as WriterEngine) { engine ->
                    opening = ""
                    var watching = true   // the painter's notes are not part of the performance
                    val said = StringBuilder()
                    val room = WriterRoom(app.banks, engine) { rules, request, limit ->
                        cool()
                        val began = SystemClock.elapsedRealtime()
                        val text = engine.reply(rules, request) { text ->
                            if (watching) part = min(0.98, text.count { it == '\n' }.toDouble() / (limit ?: 18))   // how far it is; the words wait until they are checked
                            limit == null || (StoryText.enough(text, limit) == null && StoryText.beforeStutter(text) == null)
                        }
                        val written = SystemClock.elapsedRealtime()
                        reading = true
                        try { Safety.shared.check(said.append(text).append('\n').toString()); Safety.shared.read(text, judge = engine) } finally { reading = false }
                        Log.i("Storyster", "REPLY ${text.length} letters in ${written - began} ms, checked in ${SystemClock.elapsedRealtime() - written} ms")
                        if (watching) type(text, limit)
                        text
                    }
                    val (words, fault) = room.write(bank, material, ::hear)
                    if (fault.isNotEmpty()) add(LineKind.Fault, "NOT PERFECT. KEEPING THE BEST TRY.")
                    Log.i("Storyster", "WRITER notes ${room.last?.notes}")
                    save(drafts + Draft(id, words.complete(), fault, music)); made = id   // written work outlives a crash
                    watching = false; add(LineKind.Step, "SCRIPT DONE")
                    val seen = room.paint(words)
                    save(drafts.map { if (it.id == id) it.copy(script = seen) else it })
                    seen to fault
                }
            }
        }
        title = script.title
        val stamp = Safety.shared.version + if (whole) "" else " words"
        app.shelf.keep(record(id, script, flag, music ?: Style.suits(script.music.ifEmpty { "" }), card?.name.takeIf { bank?.usesAI != false } ?: "").copy(safety = stamp)) { folder -> withContext(Dispatchers.Default) { Aac.save(mixed!!, File(folder, "sound.m4a")) }; extras.forEach { (name, bytes) -> File(folder, name).writeBytes(bytes) } }
        save(drafts.filter { it.id != id })
        made = id; at = At.Ready
        add(LineKind.Step, "SHOW READY")
        Log.i("Storyster", "SHOW_READY in ${(SystemClock.elapsedRealtime() - began) / 1000} s, ledger '${app.shelf.show(id)?.sheet?.fault}', note '$flag'")
    }

    /** Opens the AI writer only to read, where there is one. */
    private suspend fun <R> reader(card: com.jbrick2070.storyster.models.ModelCard?, work: suspend (Judge?) -> R): R {
        if (card == null) return work(null)
        opening = card.name
        return app.stage.use(app.models.engine(card, app.store.place(card)) as WriterEngine) { engine -> opening = ""; reading = true; try { work(engine) } finally { reading = false } }
    }

    private var mixed: com.jbrick2070.storyster.sound.Clip? = null
    private val extras = mutableMapOf<String, ByteArray>()   // the mouths and the pixel cast, by file name

    private suspend fun record(id: String, script: Script, flag: String, style: Style, writer: String): Show {
        at = At.Voices; onMic = null
        val card = app.models.first(ModelJob.voice) { app.store.ready(it) } ?: throw Trouble("There is no voice on this phone.")
        val cast = KokoroVoice.cast(script.cast)
        lines = script.performed.count { it.first.speaker.isNotEmpty() }
        val cues = mutableListOf<Cue>()
        val pieces = mutableListOf<FloatArray>()
        var length = 0
        fun lay(samples: FloatArray) { pieces += samples; length += samples.size }
        var silent = 0
        opening = card.name
        app.stage.use(app.models.engine(card, app.store.place(card)) as VoiceEngine) { booth ->
            opening = ""
            add(LineKind.Booth, "WARMED UP", "VOICE BOOTH")
            for ((row, act) in script.performed) {
                cool()
                val start = length.toDouble() / Score.RATE
                if (row.speaker.isEmpty()) { lay(FloatArray(Score.RATE * 9 / 10)); cues += Cue("", row.text, "", start, start + 0.9, act, start); continue }
                val voice = cast[row.speaker] ?: KokoroVoice.GEORGE
                onMic = row.speaker to voice.name
                val take = booth.record(row.text, voice)
                takes++
                val sealed = act == script.scenes.size
                if (take.missed) add(LineKind.Fault, if (take.samples.isEmpty()) "NO SOUND ON TAKE $takes" else "WORDS MISSING ON TAKE $takes")
                if (take.samples.isEmpty()) {   // the words stay in the show, with time to read them
                    silent++
                    val pause = max(1.0, row.text.split(" ").size * 0.35)
                    lay(FloatArray((pause * Score.RATE).toInt())); cues += Cue(row.speaker, row.text, "", start, start + pause, act, start, missed = true)
                } else {
                    val seconds = take.samples.size.toDouble() / Score.RATE
                    lay(take.samples); lay(FloatArray((Score.RATE * 0.35).toInt()))
                    cues += Cue(row.speaker, row.text, take.sounds, start, start + seconds, act, start, missed = if (take.missed) true else null)
                    wave = outline(take.samples); sounds = take.sounds
                    add(LineKind.Booth, if (sealed) "TAKE $takes ✓ SEALED" else "TAKE $takes ✓ ${"%.1f".format(seconds)} SECONDS", row.speaker)
                }
            }
        }
        if (silent == lines) throw Trouble("${card.name} could not read the script.")
        at = At.Mixing; onMic = null; add(LineKind.Step, "SCORING THE SHOW")
        val voices = FloatArray(length)
        var to = 0
        for (piece in pieces) { piece.copyInto(voices, to); to += piece.size }
        pieces.clear()
        val began = SystemClock.elapsedRealtime()
        val mix = withContext(Dispatchers.Default) { Score.produce(voices, cues, style, script.title, script.scenes.map { it.place }) }
        Log.i("Storyster", "MIXED ${style.title} in ${SystemClock.elapsedRealtime() - began} ms, no effect for ${mix.unknown}, rooms ${mix.rooms}")
        mixed = mix.sound
        act(id, script, voices, mix.cues)
        val seconds = mix.sound.left.size.toDouble() / Score.RATE
        val sheet = SoundSheet(cast.mapValues { it.value.name }, style.title, mix.rooms, flag)
        return Show(id, script.title, seconds, System.currentTimeMillis(), mix.cues, script, sheet.copy(fault = Ledger.fault(script, mix.cues, sheet, seconds) ?: ""), "${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE}) ${BuildConfig.MARK}", writer, card.name)
    }

    /** Mouths and little pixel actors. A show is whole without them, so trouble here never costs one. */
    private suspend fun act(id: String, script: Script, voices: FloatArray, cues: List<Cue>) {
        extras.clear()
        val began = SystemClock.elapsedRealtime()
        val ear = app.models.first(ModelJob.lips) { app.store.ready(it) }
        try {
            extras["mouths.bin"] = (if (ear == null) Mouths.follow(voices, cues, null) else {
                add(LineKind.Step, "TEACHING THE MOUTHS")
                app.stage.use(app.models.engine(ear, app.store.place(ear)) as LipsEngine) { e -> withContext(Dispatchers.Default) { Mouths.follow(voices, cues, e::mouths) } }
            }).packed()
        } catch (e: CancellationException) { throw e } catch (e: Exception) { Log.w("Storyster", "NO_MOUTHS", e) }
        val painter = app.models.first(ModelJob.painter) { app.store.ready(it) } ?: return
        val eye = app.models.first(ModelJob.guard) { app.store.ready(it) } ?: return   // no picture is made that nobody can check
        try {
            add(LineKind.Step, "DRAWING THE CAST")
            app.stage.use(app.models.engine(painter, app.store.place(painter)) as PainterEngine) { e ->
                val guard = app.models.engine(eye, app.store.place(eye)) as GuardEngine   // small enough to be open next to the painter
                try {
                    guard.open()
                    for ((n, one) in script.cast.withIndex()) {
                        val asked = one.look.orEmpty().ifEmpty { continue }
                        val words = if (Safety.shared.held(asked, Safety.Place.picture) == null) asked else mapOf("female" to "woman", "male" to "man")[one.gender] ?: "a person"
                        var dots: IntArray? = null
                        for (t in 0L until 4) { val d = e.paint(words, id.hashCode() + n * 7L + t); if (d.count { it != 0 } in 40..230 && guard.chance(d) < PictureGuard.MOST) { dots = d; break } }   // an empty or a full square is not a person
                        extras["actor-$n.png"] = ByteArrayOutputStream().also { Bitmap.createBitmap(dots ?: continue, e.size, e.size, Bitmap.Config.ARGB_8888).compress(Bitmap.CompressFormat.PNG, 100, it) }.toByteArray()
                    }
                } finally { withContext(NonCancellable) { guard.close() } }
            }
        } catch (e: CancellationException) { throw e } catch (e: Exception) { Log.w("Storyster", "NO_ACTORS", e) }
        Log.i("Storyster", "EXTRAS ${extras.keys} in ${SystemClock.elapsedRealtime() - began} ms")
    }

    /** Waits while the phone is too hot to hold. */
    private suspend fun cool() {
        val power = app.getSystemService(PowerManager::class.java)
        if (power.currentThermalStatus < PowerManager.THERMAL_STATUS_SEVERE) return
        add(LineKind.Booth, "TOO HOT. RESTING UNTIL THE PHONE COOLS")
        while (power.currentThermalStatus >= PowerManager.THERMAL_STATUS_MODERATE) delay(2000)
    }

    private fun hear(event: StoryEvent) {
        when (event) {
            is StoryEvent.Steps -> steps = event.all
            is StoryEvent.Step -> {
                step = event.n; part = 0.0; liveId = -1
                if (steps[step].lines == 0) add(LineKind.Step, "PLANNING THE STORY")
                else if (planned) add(LineKind.Step, if (hiding) "WRITING THE ${steps[step].name}. SEALED." else "WRITING ${steps[step].name}")
                else if (step == 0) add(LineKind.Step, "WORD FOR WORD")
            }
            is StoryEvent.Opened -> {
                title = event.script.title
                people = event.script.cast.map { it.name.uppercase() }.toSet() + Script.ANNOUNCER
                val cast = KokoroVoice.cast(event.script.cast)
                add(LineKind.Step, title.uppercase())
                for (member in event.script.cast) add(LineKind.Person, "VOICED BY ${cast[member.name]?.name?.uppercase()}", member.name)
            }
            is StoryEvent.Redo -> {
                val why = if (hiding) "" else " ${event.fault.substringBefore('.')}."   // the ending's fault would give it away
                add(LineKind.Fault, "${steps[event.n].name} REJECTED.$why REWRITING.")
                liveId = -1; part = 0.0
            }
            is StoryEvent.Kept -> {}
        }
    }
    private val planned get() = steps.firstOrNull()?.lines == 0

    /** Types out words that passed the safety rules. */
    private suspend fun type(text: String, limit: Int?) {
        var seen = 0
        for (at in 24 until text.length step 24) { seen = typed(text.take(at), seen, limit); delay(16) }
        typed(text + "\n", seen, limit)
    }
    /** Shows the writer's words: whole lines land in the log, the last one types itself out. */
    private fun typed(text: String, seen: Int, limit: Int?): Int {
        val parts = text.lines().map { it.trim() }
        val whole = parts.dropLast(1).filter { it.isNotEmpty() }
        fun put(line: LogLine) { if (liveId != -1 && log.any { it.id == liveId }) log = log.map { if (it.id == liveId) line.copy(id = liveId) else it } else { liveId = ++nextId; log = (log + line.copy(id = liveId)).takeLast(40) } }
        for (i in seen until whole.size) { put(described(whole[i])); liveId = -1 }
        val live = parts.last()
        if (live.isNotEmpty() && (!planning || ':' in live)) put(described(live))   // a plan line means nothing until its label is whole
        part = min(0.98, whole.size.toDouble() / (limit ?: 18))
        return max(seen, whole.size)
    }

    private fun described(raw: String): LogLine {
        val clean = raw.replace("*", "").trim { it in " -#\t" }
        val colon = clean.indexOf(':')
        val who = if (colon < 0) "" else clean.take(colon).trim().uppercase()
        val words = if (colon < 0) clean else clean.drop(colon + 1).trim()
        if (planning) {
            if (who.startsWith("PERSON")) words.split("|").map { it.trim() }.let { return LogLine(0, LineKind.Person, it[0].uppercase(), it.getOrElse(2) { "" }) }
            val secret = who.isEmpty() || listOf("SECRET", "PROOF", "ENDING", "ACT 3").any { who.startsWith(it) }   // no label may be the secret running on
            return LogLine(0, LineKind.Plan, if (who.isEmpty()) "SEALED" else if (secret) "$who, SEALED" else who, if (secret) sealed(words) else words)
        }
        if (clean.startsWith("[") || who.startsWith("SOUND")) return LogLine(0, LineKind.Sound, "", if (hiding) sealed(clean) else clean)
        if (hiding && who !in people) return LogLine(0, LineKind.Script, "", sealed(clean))
        return LogLine(0, LineKind.Script, who, if (hiding) sealed(words) else words)
    }

    companion object {
        /** Hides words that would give the ending away while people watch. */
        fun sealed(text: String) = text.map { if (it.isLetterOrDigit()) '█' else it }.joinToString("")
        /** The shape of a recording in 160 steps, the loudest point in each. */
        fun outline(x: FloatArray): FloatArray { val size = max(1, x.size / 160); return FloatArray(x.size / size) { i -> var top = 0f; for (k in i * size until (i + 1) * size) top = max(top, abs(x[k])); top } }
    }
}
