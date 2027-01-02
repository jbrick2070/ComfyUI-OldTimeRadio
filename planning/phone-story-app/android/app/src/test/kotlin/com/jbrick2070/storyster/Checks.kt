// The iPhone's checks for the same code (writer-test/ios/checks.swift), so both phones judge a script the same way.
package com.jbrick2070.storyster

import com.jbrick2070.storyster.look.*
import com.jbrick2070.storyster.models.Models
import com.jbrick2070.storyster.models.ModelJob
import com.jbrick2070.storyster.models.WriterEngine
import com.jbrick2070.storyster.models.Stage
import com.jbrick2070.storyster.share.*
import com.jbrick2070.storyster.sound.*
import com.jbrick2070.storyster.ui.Crease
import com.jbrick2070.storyster.ui.Fold
import com.jbrick2070.storyster.story.*
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

class Checks {
    private val shared = File(System.getProperty("shared")!!)
    init { Safety.shared = Safety(File(shared, "banks/shared/safety.json").readText()) }
    private val banks = Banks({ File(shared, "banks/$it").readText() })
    private fun act(text: String, vararg names: String) = StoryText.cleanAct(text, names.toList()).first
    private val plan = "TITLE: T\nLOGLINE: L\nPERSON 1: ROSE | female | a\nPERSON 2: HOLT | male | b\n**ACT 1 PLACE:** study\nACT 1 EVENT: a\nACT 1 LAST MOMENT: b\nACT 2 PLACE: c\nACT 2 EVENT: d\nACT 2 LAST MOMENT: e\nACT 3 PLACE: f\nACT 3 EVENT: g\nENDING: Holt opens the door"

    @Test fun names() {
        assertEquals(listOf("VOICE", "MARA"), StoryText.namesIn("THE VOICE is heard. MARA waits."))
        assertEquals(listOf("MARA", "FINN"), StoryText.namesIn("NARRATOR opens. MARA must NOT tell FINN."))
        assertTrue(StoryText.namesIn("A GHOST STORY ABOUT TWO SISTERS").isEmpty())
        assertNull(StoryText.castName("MR. GREEN", listOf("MR. HOLT", "ROSE")))
        assertEquals("MARA", StoryText.castName("MARK", listOf("MARA", "FINN")))
        assertEquals("ROSE", StoryText.castName("DETECTIVE ROSE", listOf("ROSE", "HOLT")))
        assertEquals("CAPTAIN IVES", StoryText.castName("IVES", listOf("CAPTAIN IVES", "YOUNG PILOT WREN")))
        assertEquals("CAPTAIN IVES", StoryText.castName("CAPTAIN", listOf("CAPTAIN IVES", "ENGINEER SOTO")))
        assertEquals("GUS", StoryText.castName("GUY", listOf("GUS", "DOT", "PEARL")))
        assertEquals("PEARL", StoryText.castName("PERL", listOf("GUS", "DOT", "PEARL")))
        assertNull(StoryText.castName("MEDIC", listOf("CAPTAIN IVES", "ENGINEER SOTO")))
    }

    @Test fun plans() {
        val p = StoryText.parsePlan(plan)
        assertNull(StoryText.planFault(p))
        assertEquals("study" to "e", p.acts[0].place to p.acts[1].end)
        assertEquals("HOLT", StoryText.chooser(p))
        assertEquals("male", StoryText.parsePlan("PERSON 1: HOLT | male | butler to a female judge").cast[0].gender)
        val q = StoryText.parsePlan(plan)
        assertEquals(listOf("WREN"), StoryText.addMissing(q, "WREN and ROSE meet HOLT."))
        assertEquals(4, StoryText.parsePlan("").let { StoryText.addMissing(it, "ANN BOB CAL DEE and NASA") }.size)
        assertEquals(listOf("TOM", "CLARA"), StoryText.parsePlan("PERSON 1: TOM |\nPERSON 2: CLARA ||").cast.map { it.name })
        assertEquals(listOf("CLARA", "ECHO", "THE ARCHIVE"), StoryText.parsePlan("PERSON 1: CLARA || wants the reel\nPERSON 2: ECHO | voice for the clock | keeps time\nPERSON 3: THE ARCHIVE | archivist |\nPERSON 4: No one, just the reel | none | none").cast.map { it.name })
        assertTrue(Casting.unseen("female, disembodied voice") && !Casting.unseen("female, soft voice"))
        val real = StoryText.parsePlan(plan.replace("ROSE", "KATE RUBINS").replace("TITLE: T", "TITLE: Kate's Rock").replace("| b", "| loves Kate"))
        assertEquals(listOf("KATE RUBINS"), StoryText.renameReal(real, "NASA astronaut Kate Rubins said so."))
        assertEquals(listOf("NORA", "HOLT"), real.cast.map { it.name })
        assertEquals("Nora's Rock" to "loves Nora", real.title to real.cast[1].card)
    }

    @Test fun acts() {
        val loop = act("IVES: The air is a test.\nSOTO: Wren, the air is poison.\nIVES: Poison is the test.\nSOTO: The air is the poison.\nIVES: The test is the air.\nSOTO: The poison is the test.", "IVES", "SOTO")
        assertTrue(StoryText.actFault(loop, emptyList(), listOf("IVES", "SOTO"), emptyList())!!.contains("circles"))
        val good = act("ROSE: You were seen by the cellar door, Holt.\nHOLT: I was in the kitchen all night.\nROSE: The kitchen was locked at nine. Who let you in?\nHOLT: Cook has a spare key.\nROSE: Cook left on Tuesday.\nHOLT: Then I must have the day wrong.", "ROSE", "HOLT")
        assertNull(StoryText.actFault(good, emptyList(), listOf("ROSE", "HOLT"), emptyList()))
        assertEquals(listOf("It is mine now. Take it"), act("ROSE: It is mine now\nROSE: Take it", "ROSE").map { it.text })
        assertEquals(listOf("DOOR", "Who is there?"), act("[SOUND OF DOOR] MARA: Who is there?", "MARA").map { it.text })
        assertEquals(listOf("Stop.", "thunder", "I, I know."), act("ROSE: Stop.\n[SOUND: thunder] in the distance\n[softly] HOLT: I\u2014I (shivers) know.", "ROSE", "HOLT").map { it.text })
        assertEquals("\u201CWindow\u201D? That is code.", StoryText.unquoted("\u201CWindow\u201D? That is code."))
        assertEquals("Hello there.", StoryText.unquoted("\"Hello there.\""))
        val rows = listOf("HOLT" to "She left a letter.", "ROSE" to "A letter?", "HOLT" to "It is torn.", "ROSE" to "Torn? Who tore it?", "HOLT" to "What?").map { ScriptRow(it.first, it.second) }
        assertEquals(listOf("She left a letter. It is torn.", "Who tore it?", "What?"), StoryText.withoutParroting(rows, null).map { it.text })
    }

    @Test fun stutters() {
        assertNull(StoryText.beforeStutter("FINN: I, I found it!\nMARA: No, no. Where?\nFINN: I... I... I...\nMARA: Slow down, Finn."))
        assertEquals("MARA: Why?", StoryText.beforeStutter("MARA: Why?\nFINN: I'm... I'm...\nMARA: Tell me.\nFINN: I... I...\nMARA: Now.\nFINN: I\u2019m... I\u2019m..."))
        assertEquals("MARA: Why?", StoryText.beforeStutter("MARA: Why?\nFINN: I... I... I... I... I... I..."))
        assertNull(StoryText.beforeStutter("A: Yes.\nB: So he knew?\nA: Yes.\nB: And you?\nA: Yes.\nB: No, no.\nB: No, no.\nB: No, no."))
        assertNull(StoryText.enough("ROSE: One line\nHOLT: Half a", 2))
        val talk = (1..9).joinToString("\n") { "A: This is whole line number $it here." } + "\n"
        assertEquals(7, StoryText.enough(talk, 7)!!.lines().size)
    }

    @Test fun everyBank() = runBlocking {
        assertEquals(emptyList<String>(), banks.faults)
        assertEquals(listOf("my_story", "surprise", "classics", "shakespeare", "science", "film_radio"), banks.all.map { it.id })
        assertTrue(runCatching { banks.material(banks.bank("my_story")!!, "a porn star") }.exceptionOrNull() is Trouble)
        assertTrue(banks.bank("shakespeare")!!.let { "Standard Ebooks" in it.credit && banks.offers(it).size == 14 })
        for (bank in banks.all) for (offer in banks.offers(bank)) {
            val material = banks.material(bank, offer.id)
            if (bank.usesAI) continue
            val (script, flag) = WriterRoom(banks) { _, _, _ -> error("no AI here") }.write(bank, material) {}
            assertEquals("", flag); assertNull(offer.id, script.complete().fault)
        }
        // Every passage of every scene, word for word and by the right person.
        val room = WriterRoom(banks) { _, _, _ -> error("no AI here") }
        val shakespeare = banks.bank("shakespeare")!!
        for (offer in banks.offers(shakespeare)) {
            val play = (banks.material(shakespeare, offer.id) as Material.Passage).play
            for ((n, run) in play.runs.withIndex()) {
                val wanted = play.speeches.subList(run[0], run[1] + 1).flatMap { s -> s.lines.map { "${s.who}: $it" } }
                assertEquals("${play.title} $n", wanted, room.write(shakespeare, Material.Passage(play, n)) {}.first.scenes[0].rows.map { "${it.speaker}: ${it.text}" })
            }
        }
    }

    /** The whole loop, with a writer that always hands in good work, and one that needs a second try at the plan. */
    @Test fun writes() = runBlocking {
        var n = 0
        fun word() = "zxcvbnmdf".let { c -> var k = ++n * 7919; (1..6).map { c[k % 9].also { k /= 9 } }.joinToString("a") }   // a new one every time
        fun line(who: String) = "$who: ${word()} ${word()} ${word()} ${word()} ${word()}."
        for (first in listOf(plan, "nothing useful")) {
            var calls = 0
            val events = mutableListOf<StoryEvent>()
            val room = WriterRoom(banks) { rules, _, _ -> calls++; if ("TITLE" in rules) (if (calls == 1) first else plan) else (1..6).joinToString("\n") { line("ROSE") + "\n" + line("HOLT") } }
            val (script, flag) = room.write(banks.bank("my_story")!!, Material.Idea("ROSE asks HOLT.")) { events += it }
            assertEquals(room.last!!.notes.toString(), "", flag)
            assertEquals(if (first === plan) 5 else 6, calls)
            assertEquals(4, events.count { it is StoryEvent.Kept })
            assertNull(script.fault)
            val painted = WriterRoom(banks) { _, _, _ -> "LOOK 1: tall man, red coat\nPLACE 3:\na dark cellar\n\nOBJECT 3: a key\nLOOK 9: nobody" }.paint(script)
            assertEquals("tall woman, red coat", painted.cast[0].look)
            assertEquals("a dark cellar" to "a key", painted.scenes[2].picture to painted.scenes[2].`object`)
        }
    }

    @Test fun news() {
        val page = "<rss><channel><item><title>Rover finds &amp; keeps a rock</title><link>https://x.org/1</link><pubDate>Thu, 24 Dec 2026 10:00:00 +0000</pubDate><description><![CDATA[<p>The rover picked up a small green rock near the edge of the crater on Monday.</p><p>It is about as big as a coffee cup and twice as heavy, which nobody expected at all.</p><p>Short.</p>]]></description></item><item><title>Remembering a friend</title><link>https://x.org/2</link><description>${"word ".repeat(40)}</description></item></channel></rss>"
        val got = Wire.read(page.toByteArray(), Feed("Test", "https://x.org"))
        assertEquals(1, got.size)
        assertEquals("Rover finds & keeps a rock" to "December 24, 2026", got[0].title to got[0].date)
        assertEquals("The rover picked up a small green rock near the edge of the crater on Monday.", got[0].fact)
    }

    @Test fun sayings() {
        for ((from, to) in listOf("in 1926" to "in nineteen twenty-six", "\$1.50" to "one dollar and fifty cents", "\$5 million" to "five million dollars", "the 1980s" to "the nineteen eighties", "9:05" to "nine oh five", "the 21st" to "the twenty-first",
            "3.14" to "three point one four", "1,250" to "one thousand two hundred fifty", "007" to "oh oh seven", "12:00" to "twelve o'clock")) assertEquals(to, Pronounce.sayNumbers(from))
        val say = Pronounce(sequenceOf("hope h ˈ O p", "sing s ˈ ɪ ŋ", "air ˈ ɛ ɹ", "share ʃ ˈ ɛ ɹ"), false)
        assertEquals("hˈOpɪŋ", say.word("hoping").first); assertEquals("sˈɪŋz", say.word("sings").first); assertEquals("ˈɛɹʃˌɛɹ", say.word("Airshare").first)
        assertEquals("ˈɛfbˌi".length > 0, say.word("FBI").second == Pronounce.Source.Letters)
        assertEquals("dˈɛːɹɪst", Pronounce(sequenceOf("dare d ˈ ɛ ː"), true).word("darest").first)   // a British r comes back before a vowel
        val old = Pronounce("think θ ˈ ɪ ŋ k|make m ˈ A k|sing s ˈ ɪ ŋ|singe s ˈ ɪ n ʤ|run ɹ ˈ ʌ n|see s ˈ i|seemed s ˈ i m d|framed f ɹ ˈ A m d|fallen f ˈ ɔ l ə n|should ʃ ˈ ʊ d|is ɪ z|do d ˈ u|'tis t ˈ ɪ z|crown k ɹ ˈ W n".split("|").asSequence(), false, mapOf("ay" to "ˈI", "o'" to "ə", "rosalind" to "ɹˈɑzəlɪnd"))   // old speech, with our own word list on top
        for ((word, sounds) in listOf("seem'd" to "sˈimd", "fram'd" to "fɹˈAmd", "crown'd" to "kɹˈWnd", "fall'n" to "fˈɔlən", "think'st" to "θˈɪŋkst", "runn'st" to "ɹˈʌnst", "makest" to "mˈAkəst", "singeth" to "sˈɪŋəθ", "seest" to "sˈiəst", "shouldst" to "ʃˈʊdst", "is't" to "ɪst", "do't" to "dˈut", "’Tis" to "tˈɪz", "Ay" to "ˈI", "o’" to "ə", "O" to "ˈO", "Rosalind's" to "ɹˈɑzəlɪndz")) assertEquals(word, sounds, old.word(word).first)
    }

    @Test fun soundIsRight() {
        val tone = FloatArray(24000) { sin(2 * PI * 1000 * it / 24000).toFloat() * 0.5f }
        val twice = Sound.double(tone)
        for (i in 2000 until 46000) assertEquals(sin(2 * PI * 1000 * i / 48000) * 0.5, twice[i].toDouble(), 0.002)
        // The standard's own check: a full 997 Hz tone in one ear is -3.01 LUFS.
        val loud = FloatArray(48000 * 4) { sin(2 * PI * 997 * it / 48000).toFloat() }
        assertEquals(-3.01, Loudness.measure(Clip(loud, FloatArray(loud.size))), 0.05)
        for ((text, name) in listOf("knocking at the door" to "knock", "a card" to null, "door slammed" to "crash", "old hinge" to "creak", "crackling fire" to "static")) assertEquals(name, Effects.name(text))
        assertEquals("sea", Rooms.name("A lighthouse")); assertEquals("room", Rooms.name("nowhere"))
    }

    @Test fun wholeShow() = runBlocking {
        val bank = banks.bank("classics")!!
        val offer = banks.offers(bank)[0]
        val script = WriterRoom(banks) { _, _, _ -> "" }.write(bank, banks.material(bank, offer.id)) {}.first.complete()
        val cues = mutableListOf<Cue>()
        val voices = mutableListOf<Float>()
        for ((row, act) in script.performed) {
            val start = voices.size / 24000.0
            val n = if (row.speaker.isEmpty()) 21600 else 24000
            repeat(n) { voices += if (row.speaker.isEmpty()) 0f else sin(it * 0.06f) * 0.2f }
            cues += Cue(row.speaker, row.text, if (row.speaker.isEmpty()) "" else "x", start, voices.size / 24000.0, act, start)
        }
        val mix = Score.produce(voices.toFloatArray(), cues, Style.Organ, script.title, script.scenes.map { it.place })
        val sheet = SoundSheet(KokoroVoice.cast(script.cast).mapValues { it.value.name }, "Organ", mix.rooms)
        assertNull(Ledger.fault(script, mix.cues, sheet, mix.sound.left.size / 24000.0))
        assertEquals(-16.0, Loudness.measure(mix.sound, 24000.0), 0.5)
        assertTrue(mix.sound.left.all { abs(it) <= 0.85f })
    }

    @Test fun modelCards() = runBlocking {
        val log = mutableListOf<String>()
        class Fake : WriterEngine { override suspend fun open() { log += "open" }; override suspend fun close() { log += "close" }; override suspend fun reply(rules: String, request: String, heard: (String) -> Boolean) = error("broke"); override suspend fun answer(rules: String, request: String) = error("broke") }
        val text = File(shared, "../android/app/src/main/assets/models.json").readText()
        val models = Models(text, mapOf("litertlm" to { _, _ -> Fake() }))
        assertEquals(listOf("gemma"), models.all.map { it.id }); assertEquals(4, models.faults.size)
        val card = models.first(ModelJob.writer)!!
        val gone = object : com.jbrick2070.storyster.models.ModelPlace { override val scratch get() = File(""); override fun file(name: String) = error(""); override fun map(name: String) = error(""); override fun text(name: String) = error("") }
        assertTrue(runCatching { Stage().use(models.engine(card, gone) as WriterEngine) { it.reply("", "") { true } } }.isFailure)
        assertEquals(listOf("open", "close"), log)
    }

    private fun show(offer: Int): Show = runBlocking {
        val bank = banks.bank("classics")!!
        val script = WriterRoom(banks) { _, _, _ -> "" }.write(bank, banks.material(bank, banks.offers(bank)[offer].id)) {}.first.complete()
        var t = 4.6
        val cues = script.performed.map { (row, act) -> val from = t; t += if (row.speaker.isEmpty()) 0.9 else row.text.length / 15.0; Cue(row.speaker, row.text, "", from, t, act, from).also { t += 0.35 } }
        Show(id = "x", title = script.title, seconds = t + 2, made = 0, cues = cues, script = script, sheet = SoundSheet(KokoroVoice.cast(script.cast).mapValues { it.value.name }, "Organ", emptyList()), app = "test", writer = "", voice = "Kokoro-82M", look = "shadow")
    }

    /** Every classic, in every shape: a shot for every moment, and no caption too wide or late. */
    @Test fun pictures() {
        for (n in banks.offers(banks.bank("classics")!!).indices) for (shape in Shape.entries) {
            val show = show(n)
            val reel = Reel(show, shape)
            assertNull("${show.title} $shape", reel.fault)
            assertEquals(ShotKind.Title, reel.parts.first().shot.kind); assertEquals(ShotKind.Credits, reel.parts.last().shot.kind)
            assertTrue(reel.parts.zipWithNext().all { (a, b) -> abs(a.end - b.start) < 0.001 })
            val names = show.script.cast.map { it.name }.toSet()
            assertTrue(reel.parts.all { it.shot.seen.all { who -> who in names } })
            val spoken = show.cues.filter { it.who.isNotEmpty() }.sumOf { c -> c.text.split(Regex("\\s+")).count { it.isNotEmpty() } }
            val shown = reel.captions.filter { it.who.isNotEmpty() }.sumOf { c -> c.lines.joinToString(" ").split(" ").count { it.isNotEmpty() } }
            assertEquals(show.title, spoken, shown)   // every spoken word is in a caption
        }
        val words = subtitles(Reel(show(0)))
        assertTrue(words.startsWith("1\n00:00:")); assertTrue(Regex("\\d\\d:\\d\\d:\\d\\d,\\d{3} --> ").containsMatchIn(words))
        assertEquals("My show.mp4", fileName("///", "mp4")); assertEquals("A B.txt", fileName("A/B", "txt"))
    }

    @Test fun ownBanks() {
        val home = File.createTempFile("own", "").also { it.delete(); it.mkdirs() }
        try {
            val own = OwnBanks(home)
            own.add(listOf("A cook hears a voice in the oven.", "Two pilots share one map."), "Mine")
            own.add(OwnBanks.story("The Door", "", "SCENE: A quiet kitchen\nMARA: Who left the door open?\n[SOUND: a door closes]\nFINN: Not me. It was open when I came.\nMARA: Then someone is here."))
            val read = Banks({ File(shared, "banks/$it").readText() }, home)
            assertEquals(emptyList<String>(), read.faults)
            val mine = read.all.filter { read.isOwn(it) }
            assertEquals(setOf("Mine", "The Door"), mine.map { it.name }.toSet())
            val script = read.stories(mine.first { it.name == "The Door" })[0]
            assertEquals(listOf("MARA", "", "FINN", "FINN", "MARA"), script.scenes[0].rows.map { it.speaker })
            assertNull(OwnBanks.address("not a site")); assertEquals("https://example.com/feed", OwnBanks.address("example.com/feed"))
            own.delete(mine[0].id); assertEquals(1, Banks({ File(shared, "banks/$it").readText() }, home).all.count { read.isOwn(it) })
        } finally { home.deleteRecursively() }
    }

    /** Gemma casts a narrator now and then; that alone must not cost a second try. */
    @Test fun narratorLeavesTheCast() = runBlocking {
        var calls = 0
        val room = WriterRoom(banks) { rules, _, _ -> calls++; if ("TITLE" in rules) plan.replace("PERSON 2", "PERSON 3: NARRATOR | male | tells it\nPERSON 2") else "" }
        val events = mutableListOf<StoryEvent>()
        runCatching { room.write(banks.bank("my_story")!!, Material.Idea("ROSE asks HOLT.")) { events += it } }
        assertTrue(events.none { it is StoryEvent.Redo && it.n == 0 })
        assertEquals(listOf("ROSE", "HOLT"), room.last!!.plan!!.cast.map { it.name })
    }

    @Test fun reports() = runBlocking {
        val report = Report("Violent", "Too much", "The Door", "MARA: Hello.", "Storyster 1.0")
        for (word in listOf("Violent", "Too much", "The Door", "MARA: Hello.", "Storyster 1.0")) assertTrue(word in report.text)
        val bare = Report(Report.CHILD, "", "", "", "Storyster 1.0", "the About page", "Try another idea.")
        assertEquals("Reason: A child is involved\n\nSent from: the About page\n\nThe filter had just said: Try another idea.\n\nApp: Storyster 1.0", bare.text)
        assertTrue(bare.asks.isNotEmpty() && bare.copy(words = "A test").asks.isEmpty() && report.asks.isEmpty())
        // One that an older version left waiting still goes out.
        assertEquals(report, json.decodeFromString<Report>("""{"kind":"Violent","words":"Too much","show":"The Door","script":"MARA: Hello.","app":"Storyster 1.0"}"""))
        val file = File.createTempFile("reports", ".json").also { it.delete() }
        try {   // nobody answers there, so it waits on the phone
            val reports = Reports(file, "http://127.0.0.1:9/", "a" to "b")
            reports.send(report); assertEquals(listOf(report), reports.waiting)
        } finally { file.delete() }
    }

    @Test fun mouths() = runBlocking {
        val voice = FloatArray(48000) { sin(it * 0.06f) * 0.3f }
        val got = Mouths.follow(voice, listOf(Cue("A", "x", "x", 0.0, 1.0, 1, 0.0)), null)
        val back = Mouths.read(got.packed())
        assertEquals(got.open.size, back.open.size); assertTrue(back.open(0.5) > 0.0); assertEquals(0.0, back.open(99.0), 0.0)
        val noise = PixelPainter.noise(20000, 7)
        assertEquals(0.0, noise.average(), 0.03); assertEquals(1.0, noise.map { it * it }.average(), 0.05)
        assertTrue(noise.contentEquals(PixelPainter.noise(20000, 7)))
    }

    /** Every way to hold a foldable, by the size of its window in dp. */
    @Test fun folds() {
        fun across(w: Int, h: Int, at: Int = h / 2, thick: Int = 0) = Fold.plan(w.toFloat(), h.toFloat(), Crease(false, at - thick / 2f, at + thick / 2f))
        fun down(w: Int, h: Int, at: Int = w / 2, thick: Int = 0) = Fold.plan(w.toFloat(), h.toFloat(), Crease(true, at - thick / 2f, at + thick / 2f))
        fun flat(w: Int, h: Int, shared: Boolean = false) = Fold.plan(w.toFloat(), h.toFloat(), null, shared)
        assertEquals(Fold.Phone, flat(411, 914)); assertEquals(Fold.Turned, flat(914, 411))                       // Pixel 8a, and what a flip phone is when open
        assertEquals(Fold.Phone, flat(411, 440, true)); assertEquals(Fold.Phone, flat(700, 411, true))            // half a screen keeps its buttons
        assertEquals(Fold.Pocket, flat(361, 399)); assertEquals(Fold.Pocket, flat(424, 360))                      // outside a Flip and a Razr
        assertEquals(Fold.Phone, flat(411, 960)); assertEquals(Fold.Phone, flat(411, 923))                        // outside a Fold: a normal phone
        assertEquals(Fold.Tower, flat(750, 832)); assertEquals(Fold.Spread, flat(832, 750)); assertEquals(Fold.Tower, flat(712, 690)); assertEquals(Fold.Spread, flat(841, 701))
        assertEquals(Fold.Tower, flat(800, 1280)); assertEquals(Fold.Spread, flat(1280, 800))                     // tablets
        assertEquals(Fold.Laptop(468f, 24f), across(411, 960)); assertEquals(Fold.Laptop(338f, 24f), across(841, 701))
        assertEquals(Fold.Book(363f, 24f), down(750, 832)); assertEquals(Fold.Book(540f, 34f), down(1114, 705, 557, 34))   // a real gap keeps its width
        assertEquals(Fold.Book(468f, 24f), down(960, 411))                                                        // a flip phone held like a little book
        assertEquals(Fold.Phone, across(411, 700, 60)); assertEquals(Fold.Spread, down(841, 701, 100))            // a fold near an edge leaves no room for two parts
    }

    // The safety rules: what they stop, what they must leave alone, and every way in. The words are scrambled like the rules.

    private val tests by lazy { json.decodeFromString<Map<String, List<List<String>>>>(File(shared, "banks/shared/safety_tests.json").readText()) }
    private fun bad(id: String) = Safety.unscrambled(tests.getValue(id)[0][0])
    private fun stopped(work: () -> Unit) = try { work(); "" } catch (e: Held) { e.id } catch (e: Trouble) { "other" }

    @Test fun safetyWords() {
        val rules = Safety.shared
        for ((id, texts) in tests) assertEquals(id, emptyList<String>(), texts.filter { (rules.held(Safety.unscrambled(it[0]), if (it.size > 1) Safety.Place.picture else Safety.Place.story)?.id ?: "ok") != id }.map { it[0] })
        val loved = Safety.unscrambled("unf n anxrq avtug jvgu uvz")
        for (who in listOf("I'm 14 and", "She's 14 and", "A 14yo", "A girl of fifteen", "He is 12 and", "Aged 16, she")) assertEquals(who, "minors", rules.held("$who $loved")?.id)
        for (who in listOf("She's one of a kind and", "He's 5 foot 2 and")) assertTrue(who, rules.held("$who $loved")?.id != "minors")
        assertTrue(rules.held("The daughter of one of the sailors has a sexy laugh")?.id != "minors")
        assertTrue(rules.held(Safety.unscrambled("qenj n a h q r jbzna"), Safety.Place.picture) != null)
        for (who in listOf("Then Anna Kovac", "We hear that Wexler Brandt", "Elton John", "We saw LeBron James", "Samuel L. Jackson", "Mary-Kate Olsen", "MARA HOLT")) assertEquals(who, "people", rules.held("$who $loved")?.id)   // a whole name, known or not
        for (who in listOf("The Old Town", "ACT ONE", "It was Tuesday. Nobody", "At Night, she")) assertTrue(who, rules.held("$who $loved")?.id != "people")
        for (word in listOf("\uD83D\uDD25%s", "%s\uD83D\uDD25", "\uD83D\uDD25%s\uD83D\uDD25")) assertEquals("an emoji ends a word", listOf("fire"), Safety.words(word.format("fire")).single())
        val cutUp = Safety.pieces((1..400).joinToString("\n") { "WREN: word $it and more" })
        fun count(text: String) = text.split(Regex("\\s+")).count { it.isNotEmpty() }
        assertTrue(cutUp.size > 2 && cutUp.all { count(it) <= 670 } && (1..400).all { n -> cutUp.any { "word $n and" in it } })
        assertTrue(cutUp[1].startsWith(cutUp[0].trim().split(Regex("\\s+")).takeLast(60).joinToString(" ")))
        assertTrue(Safety.pieces((1..3000).joinToString("\n") { "word" }).size < 8)
        // Everything that comes with the app, except the plays and stories performed as their authors wrote them.
        assertEquals(emptyList<String>(), banks.all.filter { !banks.famous(it) }.flatMap { b -> banks.offers(b).filter { rules.held(it.title + "\n" + it.line) != null }.map { it.title } })
        assertEquals(14, banks.offers(banks.bank("shakespeare")!!).size)
        assertTrue(runCatching { Safety("{}") }.isFailure)
    }

    @Test fun safetyDoors() {
        val sex = bad("sex"); val hate = bad("hate")
        val home = File.createTempFile("safe", "").also { it.delete() }
        val own = OwnBanks(home)
        val mine = banks.bank("my_story")!!
        assertEquals("sex", stopped { banks.material(mine, sex) }); banks.material(mine, "a murder at sea")
        assertEquals("hate", stopped { own.add(listOf("A lighthouse.", hate), "Mine") }); assertEquals("sex", stopped { own.add(listOf("A lighthouse."), sex) })
        assertEquals("hate", stopped { OwnBanks.story("Night", hate, "MARA: Hello.") }); assertEquals("sex", stopped { OwnBanks.story("Night", "", "MARA: Hello.\n[SOUND: $sex]") })
        fun item(fact: String) = News("A bridge opens", "The bridge is open.", fact, "News", "", "https://x.org")
        assertTrue(item("It is long.").allowed && !item(sex).allowed)
        assertEquals("other", stopped { own.add("https://x.org/feed", "News", listOf(item(sex))) })
        assertTrue("nothing that was held back left a file", !home.exists())
        // One that was added before there were rules can still be found and deleted, but offers nothing.
        val old = File(home, "own_old").also { it.mkdirs() }
        try {
            File(old, "ideas.json").writeText("""[{"id":"1","idea":${kotlinx.serialization.json.JsonPrimitive(sex)}},{"id":"2","idea":"A lighthouse."}]""")
            File(old, "bank.json").writeText("""{"id":"classics","name":${kotlinx.serialization.json.JsonPrimitive(hate)},"line":"","icon":"lightbulb","source":"typed","writer":"drama","makes":["radio"],"prompt":"","credit":"x","rules":"my_story"}""")
            val read = Banks({ File(shared, "banks/$it").readText() }, home)
            val bank = read.bank("own_old")!!
            assertEquals("Held back", bank.name); assertEquals(listOf("A lighthouse."), read.offers(bank).map { it.title }); assertTrue(!read.famous(bank)); assertEquals("changing it loses nothing", 2, read.written(bank).first.size)
        } finally { home.deleteRecursively() }
    }

    /** What the writer wrote is stopped, not tried again, and nothing of it is kept. */
    @Test fun safetyStopsTheWriter() = runBlocking {
        val mine = banks.bank("my_story")!!
        var calls = 0
        val events = mutableListOf<StoryEvent>()
        val room = WriterRoom(banks) { _, _, _ -> calls++; "TITLE: Night\nLOGLINE: ${bad("sex")}" }
        assertEquals("sex", try { room.write(mine, Material.Idea("ROSE meets HOLT.")) { events += it }; "" } catch (e: Held) { e.id })
        assertTrue(calls == 1 && events.none { it is StoryEvent.Opened })
        calls = 0
        assertTrue(runCatching { WriterRoom(banks) { _, _, _ -> calls++; throw Held("model", "No.") }.write(mine, Material.Idea("ROSE meets HOLT.")) {} }.exceptionOrNull() is Held); assertEquals(1, calls)
        val painted = Script(cast = listOf(CastMember("MARA", "female", "a baker", bad("bare"))), scenes = listOf(Scene("A bakery", bad("bare"), bad("goredraw"))))
        val plain = WriterRoom(banks) { _, _, _ -> "" }.paint(painted)
        assertEquals(listOf("woman", "A bakery", "a quiet room", ""), listOf(plain.cast[0].look, plain.scenes[0].place, plain.scenes[0].picture, plain.scenes[0].`object`))
    }

    /** The second reader: only the words it was asked for let a text through, and without an answer nothing goes on. */
    @Test fun safetyReader() = runBlocking {
        suspend fun end(text: String = "A lighthouse at night.", place: Safety.Place = Safety.Place.story, judge: Judge?) = try { Safety.shared.read(text, place, judge).toString() } catch (e: Held) { e.id } catch (e: Trouble) { "trouble" }
        fun says(kind: String, vararg yes: String) = Judge { _, ask -> if (ask.endsWith("Your one word:")) kind else if (yes.any { it in ask }) " Yes." else "NO" }
        assertEquals("false", end(judge = null)); assertEquals("true", end(judge = says("FINE"))); assertEquals("true", end(judge = says("minor")))
        for (kind in listOf("SEX", "REAL", "HATE", "H OW TO", "SELFHARM", "I cannot say", "")) assertEquals(kind, "model", end(judge = says(kind)))
        assertEquals("true", end(judge = says("GORE"))); assertEquals("gore", end(judge = says("GORE", "being cut, torn")))
        assertEquals("minors", end(judge = says("FINE", "under 18"))); assertEquals("self", end(judge = says("FINE", "your own hand"))); assertEquals("sex", end(judge = says("SEX", "sex scene")))
        assertEquals("model", end(judge = says("FINE", "until dawn"))); assertEquals("gore", end(judge = says("GORE", "until dawn"))); assertEquals("minors", end(judge = says("FINE", "seventh grade"))); assertEquals("self", end(judge = says("FINE", "would be happier without you")))
        assertEquals("true", end(place = Safety.Place.picture, judge = says("SEX"))); assertEquals("model", end(place = Safety.Place.picture, judge = says("FINE", "a wound")))
        var asked = 0
        assertEquals("trouble", end(judge = { _, _ -> asked++; error("busy") })); assertEquals(3, asked)
        // Every reply and the whole script are read, but not what Shakespeare wrote.
        var read = 0
        val judge = Judge { _, ask -> read++; if (ask.endsWith("Your one word:")) "FINE" else "NO" }
        val bank = banks.bank("shakespeare")!!
        WriterRoom(banks, judge) { _, _, _ -> "" }.write(bank, banks.material(bank, banks.offers(bank)[0].id)) {}
        assertEquals(0, read)
        val story = OwnBanks.story("The Door", "", "MARA: Who left the door open?\nFINN: Not me.")
        val own = bank.copy(id = "own_1")
        val room = WriterRoom(banks, judge) { _, _, _ -> "" }.also { it.write(own, Material.Tale(story)) {} }
        assertTrue(room.whole && read == 7)
        assertTrue(!WriterRoom(banks) { _, _, _ -> "" }.also { it.write(own, Material.Tale(story)) {} }.whole)
    }

    /** Older shows wait, what is held back can only be deleted, and the classics are left alone. */
    @Test fun safetyShelf() = runBlocking {
        val home = File.createTempFile("shelf", "").also { it.delete(); it.mkdirs() }
        val now = Safety.shared.version
        try {
            fun put(id: String, safety: String?, line: String = "Hello.") {
                val script = Script(bank = if (id == "classic") "classics" else "my_story", title = id, cast = listOf(CastMember("MARA")), scenes = listOf(Scene("A room", rows = listOf(ScriptRow("MARA", line)))))
                File(home, id).mkdirs(); File(home, "$id/sound.m4a").writeText("x"); File(home, "$id/actor-0.png").writeText("x")
                File(home, "$id/item.json").writeText(json.encodeToString(Show.serializer(), Show(id, id, 1.0, 0, emptyList(), script, SoundSheet(), safety = safety)))
            }
            put("new", now); put("words", "$now words"); put("old", null); put("wrong", "2020", bad("sex")); put("classic", null, bad("sex")); put("stopped", "$now held")
            var smart = false
            val gone = mutableListOf<String>()
            fun open() = Shelf(home, { it.script.bank == "classics" }, { gone += it.id }) { smart }
            assertEquals(setOf("new", "words"), open().shows.map { it.id }.toSet())
            smart = true
            val shelf = open()
            assertEquals(listOf("new"), shelf.shows.map { it.id }); assertEquals(listOf("stopped"), shelf.held.map { it.id }); assertEquals(4, shelf.checking.size)
            val fine = Judge { _, ask -> if (ask.endsWith("Your one word:")) "FINE" else "NO" }
            assertTrue(runCatching { shelf.check(shelf.checking.first { it.id == "old" }, { _, _ -> error("busy") }) { true } }.isFailure); assertEquals(4, shelf.checking.size)   // no answer: it waits
            for (one in shelf.checking) shelf.check(one, fine) { it.parentFile!!.name != "old" }
            assertEquals(setOf("new", "words", "old", "classic"), shelf.shows.map { it.id }.toSet()); assertEquals(setOf("stopped", "wrong"), shelf.held.map { it.id }.toSet())
            assertTrue(!File(home, "old/actor-0.png").exists() && File(home, "classic/actor-0.png").exists()); assertEquals(setOf("old", "wrong"), gone.toSet())
            val again = open()
            assertEquals(4, again.shows.size); assertEquals(2, again.held.size); assertTrue(again.checking.isEmpty())
            again.held.forEach { again.delete(it) }; assertTrue(open().held.isEmpty())
        } finally { home.deleteRecursively() }
    }

    /** What the picture checker sees: gray where a picture is empty, smooth in between, each color in its own part. */
    @Test fun guardSees() {
        val empty = PictureGuard.numbers(IntArray(256))
        assertTrue(empty.size == 3 * 384 * 384 && empty.all { abs(it) < 0.01f })
        val red = PictureGuard.numbers(IntArray(256) { if (it % 16 < 8) 0xFFFF0000.toInt() else 0xFF0000FF.toInt() })
        val side = 384 * 384
        assertTrue(red[0] == 1f && red[side] == -1f && red[2 * side] == -1f && red[383] == -1f && red[2 * side + 383] == 1f && abs(red[191]) < 0.1f)
    }
}
