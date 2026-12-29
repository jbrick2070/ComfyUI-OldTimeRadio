// The writers. Each takes a source's material, says up front what its steps are, and hands over scenes as they are finished.
// The order of work comes from OTR's my_story lane; see STORY_LOOP.md. Same as writer-test/ios/Writers.swift and StoryLoop.swift.
package com.jbrick2070.storyster.story

import kotlin.coroutines.cancellation.CancellationException

/** lines: the most it may add; 0 for planning. sealed: hidden while people watch. */
data class WriteStep(val name: String, val lines: Int, val sealed: Boolean = false)

sealed interface StoryEvent {
    data class Steps(val all: List<WriteStep>) : StoryEvent
    data class Step(val n: Int) : StoryEvent
    data class Opened(val script: Script) : StoryEvent          // everything but the rows
    data class Redo(val n: Int, val fault: String) : StoryEvent
    data class Kept(val n: Int, val rows: List<ScriptRow>) : StoryEvent   // these rows are final
}

/** Sends rules and a request to whatever writer model the phone has. `lines` is where a reply may be cut short; null lets it finish. */
fun interface Ask { suspend fun reply(rules: String, request: String, lines: Int?): String }

class StoryResult(val plan: StoryPlan?, val rows: List<ScriptRow>, val calls: Int, val notes: List<String>, val error: String?)

/** judge: the AI that reads everything a second time, when there is one. */
class WriterRoom(private val banks: Banks, private val judge: Judge? = null, private val ask: Ask) {
    /** Whether the second reader saw it all, or it did not need to. */
    var whole = true; private set
    var last: StoryResult? = null; private set

    /** Writes a whole script, or throws saying why not. The second value is what is not perfect about it. */
    suspend fun write(bank: Bank, material: Material, tell: (StoryEvent) -> Unit): Pair<Script, String> {
        var script = Script()
        val kept = mutableSetOf<Int>()
        val hear: (StoryEvent) -> Unit = { event ->
            when (event) {
                is StoryEvent.Opened -> {
                    script = event.script.copy(bank = bank.id, credit = bank.credit)
                    if (material is Material.Real) script = tie(script, material.news)
                    tell(StoryEvent.Opened(script))
                }
                is StoryEvent.Kept -> {
                    if (event.n in script.scenes.indices && kept.add(event.n)) script = script.copy(scenes = script.scenes.mapIndexed { i, s -> if (i == event.n) s.copy(rows = event.rows) else s })
                    tell(event)
                }
                else -> tell(event)
            }
        }
        suspend fun look(words: String) { if (!banks.famous(bank)) whole = Safety.shared.read(words, judge = judge) && whole }
        look(material.words)   // before anything is made of it
        val flag = when {
            bank.writer == Hand.drama && material is Material.Idea -> drama(material.text, null, banks.rules(bank), hear)
            bank.writer == Hand.drama && material is Material.Real -> {
                val item = material.news
                drama("${item.title}\n${item.text}" + if (material.shape.isEmpty()) "" else "\nTHE SHAPE OF THE STORY: ${material.shape}", item.title + " " + item.text, banks.rules(bank), hear)
            }
            bank.writer == Hand.verbatim && material is Material.Tale -> { perform(material.story, hear); "" }
            bank.writer == Hand.verbatim && material is Material.Passage -> { perform(material.play, material.run, hear); "" }
            else -> throw Trouble("${bank.name} gives its writer something it cannot use.")
        }
        if (material is Material.Tale) { if (!banks.famous(bank)) Safety.shared.check(script.words) } else look(script.words)   // the finished script once more, as a whole; a script of one's own was just read
        if (script.fault != null) throw Trouble("It could not finish this one. Try again, or change a few words.")
        return script to flag
    }

    private suspend fun drama(idea: String, news: String?, rules: Map<String, String>, tell: (StoryEvent) -> Unit): String {
        val plan = rules["plan"]
        val act = rules["act"]
        if (plan == null || act == null) throw Trouble("This bank has no plan or act rules.")
        val result = writeStory(idea, news, plan, act, rules["idea"] ?: "THE IDEA", tell, ask)
        last = result
        return result.error ?: ""
    }

    /** The announcer ends a news story by saying what is real, in the newspaper's own words. */
    private fun tie(script: Script, item: News) = script.copy(
        origin = Origin(item.title, item.outlet, item.date, item.link),
        closing = "You have been listening to ${script.title}. The people in it were made up. The news behind it is real. From ${item.outlet}${if (item.date.isEmpty()) "" else ", ${item.date}"}: ${item.fact.ifEmpty { item.title + "." }} Good night.")

    // Famous words as their author wrote them, with no AI at all. Computers cut them to length beforehand.

    private fun perform(story: Story, tell: (StoryEvent) -> Unit) {
        val by = if (story.author.isEmpty()) "" else ", by ${story.author}"
        tell(StoryEvent.Steps(story.scenes.mapIndexed { n, s -> WriteStep("SCENE ${n + 1}", s.rows.size + 1) }))
        tell(StoryEvent.Opened(Script(title = story.title, logline = story.logline, opening = "Tonight, ${story.title}$by. ${story.logline}".trim(),
            closing = "You have been listening to ${story.title}$by${if (story.own == true) "" else ", shortened for radio in the author's own words"}. Good night.",
            music = story.music, cast = story.cast, scenes = story.scenes.map { Scene(it.place, it.picture, it.`object`) })))
        story.scenes.forEachIndexed { n, s ->
            tell(StoryEvent.Step(n))
            tell(StoryEvent.Kept(n, (if (s.bridge.isEmpty()) emptyList() else listOf(ScriptRow(Script.ANNOUNCER, s.bridge))) + s.rows))
        }
    }

    private fun perform(play: Play, run: Int, tell: (StoryEvent) -> Unit) {
        val speeches = play.speeches.subList(play.runs[run][0], play.runs[run][1] + 1)
        val heard = speeches.map { it.who }.toSet()
        val rows = speeches.flatMap { s -> s.lines.map { ScriptRow(s.who, it) } }
        tell(StoryEvent.Steps(listOf(WriteStep("THE TEXT", rows.size))))
        tell(StoryEvent.Step(0))
        tell(StoryEvent.Opened(Script(title = play.title, logline = play.announce, opening = "Tonight, ${play.title}, by William Shakespeare. ${play.announce}",
            closing = "That was part of ${play.title}, ${play.where}, by William Shakespeare, in his own words. The text is from Standard Ebooks. Good night.",
            music = play.music, cast = play.cast.filter { it.name in heard }, scenes = listOf(Scene(play.place, play.picture, play.`object`)))))
        tell(StoryEvent.Kept(0, rows))
    }

    // What a camera would see

    /** Asks once how the people and places look. What the writer already gave stays, and code fills what the AI leaves out. */
    suspend fun paint(script: Script): Script = plain(described(script))

    /** A painter gets no words the rules hold back. The show itself is fine by now, so only the picture turns plain. */
    suspend fun plain(script: Script): Script {
        suspend fun fine(words: String) = words.isBlank() || try { Safety.shared.read(words, Safety.Place.picture, judge); true } catch (e: CancellationException) { throw e } catch (e: Trouble) { false }
        val scenery = fine(script.scenes.flatMap { listOf(it.place, it.picture, it.`object`) }.filter { it.isNotEmpty() }.distinct().joinToString("\n"))   // drawn by code, not by an AI, so one look does unless something is wrong
        return script.copy(
            cast = script.cast.map { c -> if (fine(c.look.orEmpty())) c else c.copy(look = mapOf("female" to "woman", "male" to "man")[c.gender] ?: "a person") },
            scenes = if (scenery) script.scenes else script.scenes.map { s -> Scene(if (fine(s.place)) s.place else "A room", if (fine(s.picture)) s.picture else "a quiet room", if (fine(s.`object`)) s.`object` else "", s.rows) })
    }

    private suspend fun described(script: Script): Script {
        val cast = script.cast.toMutableList()
        val scenes = script.scenes.toMutableList()
        val people = cast.indices.filter { cast[it].look == null }
        val places = scenes.indices.filter { n -> scenes[n].picture.isEmpty() && scenes.take(n).none { it.place == scenes[n].place } }
        val things = scenes.indices.filter { scenes[it].picture.isEmpty() }   // two scenes in one place still have their own thing to show
        val rules = runCatching { banks.shared()["looks"] }.getOrNull()
        if ((people.isEmpty() && places.isEmpty()) || rules == null) return script.complete()
        val request = StringBuilder("THE STORY: ${script.logline}\n")
        val labels = mutableListOf<String>()
        for (i in people) { request.append("PERSON ${i + 1}: ${mapOf("female" to "a woman, ", "male" to "a man, ")[cast[i].gender] ?: "a person or a machine, "}${cast[i].card}\n"); labels += "LOOK ${i + 1}:" }
        for (i in things) {
            val talk = scenes[i].rows.filter { it.speaker.isNotEmpty() }.joinToString(" ") { it.text }.split(" ").filter { it.isNotEmpty() }.take(110).joinToString(" ")
            request.append("SCENE ${i + 1}: ${scenes[i].place}${if (talk.isEmpty()) "" else "\nTHEY SAY: $talk"}\n")
            if (i in places) labels += "PLACE ${i + 1}:"
            labels += "OBJECT ${i + 1}:"
        }
        val reply = try { ask.reply(rules, "${request}Reply with these labels:\n${labels.joinToString("\n")}", null) } catch (e: CancellationException) { throw e } catch (e: Exception) { return script.complete() }
        val given = mutableSetOf<String>()
        for ((label, text) in labeled(reply)) {
            val n = label.substringAfterLast(' ').toInt() - 1
            when (label.substringBeforeLast(' ')) {
                "LOOK" -> if (n in people && describesSomebody(text) && given.add(text.lowercase())) cast[n] = cast[n].copy(look = look(text, cast[n].gender))   // else the cast card says more
                "PLACE" -> if (n in places) for (i in scenes.indices) if (scenes[i].place == scenes[n].place) scenes[i] = scenes[i].copy(picture = text)
                "OBJECT" -> if (n in things) scenes[n] = scenes[n].copy(`object` = text)
            }
        }
        return script.copy(cast = cast, scenes = scenes).complete()
    }

    companion object {
        private val I = RegexOption.IGNORE_CASE
        private val body = Regex("\\b(hair(ed)?|bald|lady|gentlem[ae]n|elderly|glasses|spectacles|sweater|officer|soldier|sailor|face[ds]?|eyes?|beard(ed)?|mustache|moustache|skin(ned)?|shoulders?|clothes|clothing|coat|jacket|dress(ed)?|suit|uniform|shirt|robes?|cloak|gown|apron|hat|cap|hood(ed)?|veil|scarf|boots|armor|rags|machine|robot|android|metal(lic)? (body|frame|shell|skin|arms?|case)|creature|animal|ghost|spirit|monster|fur|feathers|wings|wom[ae]n|m[ae]n|girl|boy|child)\\b", I)

        /** A small model sometimes answers with the room, "a closed door, dim light". */
        fun describesSomebody(text: String) = body.containsMatchIn(text)

        /** The cast list knows who is a man and who is a woman; the AI sometimes mixes them up. */
        fun look(text: String, gender: String): String {
            val (grown, young) = when (gender) { "female" -> "woman" to "girl"; "male" -> "man" to "boy"; else -> return text }
            val fixed = text.replace(Regex("\\b(wo)?man\\b(?!['’])", I), grown).replace(Regex("\\b(boy|girl)\\b(?!['’])", I), young)
            return if (Regex("\\b(woman|man|boy|girl|child)\\b(?!['’])").containsMatchIn(fixed)) fixed else "$grown, $fixed"
        }

        /** Reads "LABEL 1: words", and also a label with its words on the line below. */
        fun labeled(reply: String): List<Pair<String, String>> {
            val out = mutableListOf<Pair<String, String>>()
            var waiting: String? = null
            for (line in reply.lines()) {
                val clean = line.replace("*", "").trim { it in " -#\t" }
                if (clean.isEmpty()) continue
                val label = Regex("^(LOOK|PLACE|OBJECT) (\\d{1,2})\\s*:", I).find(clean)
                if (label != null) {
                    val name = label.value.dropLast(1).trim().uppercase()
                    val text = clean.substring(label.range.last + 1).trim { it in " ." }
                    if (text.isEmpty()) waiting = name else { out += name to text; waiting = null }
                } else waiting?.let { out += it to clean.trim { c -> c in " ." }; waiting = null }
            }
            return out
        }
    }
}

private class Try(val rows: List<ScriptRow>, val strangers: List<String>, val fault: String?, val score: Int)

/** Runs one story: a plan, three acts and an ending, each checked in code and asked for once more when something is off. What the safety rules stop is not tried again: it ends the show. */
suspend fun writeStory(idea: String, news: String?, planRules: String, actRules: String, label: String, tell: (StoryEvent) -> Unit, ask: Ask): StoryResult {
    var calls = 0
    val notes = mutableListOf<String>()
    val rows = mutableListOf<ScriptRow>()
    val faults = mutableListOf<String>()   // still wrong after the redo, so the story is not finished work
    var plan: StoryPlan? = null
    fun done(last: String? = null) = StoryResult(plan, rows, calls, notes, (faults + listOfNotNull(last)).joinToString(" ").ifEmpty { null })
    val said = StringBuilder()
    suspend fun reply(rules: String, request: String, lines: Int? = null): String {
        calls++
        val text = ask.reply(rules, request, lines)
        Safety.shared.check(said.append(text).append('\n').toString())   // with everything before it, so nothing is spread over two acts
        return text
    }

    /** One try at one part: stopped in time, cleaned, and without lines already used. */
    suspend fun tryPart(part: Int, request: String, names: List<String>, mustSpeak: List<String>): Try {
        val limit = StoryText.parts[part].lines
        val text = reply(actRules, request, limit)
        val short = StoryText.enough(text + "\n", limit) ?: text
        val good = StoryText.beforeStutter(short)
        val (all, strangers) = StoryText.cleanAct(good ?: short, names)
        val act = StoryText.withoutParroting(StoryText.newRows(all, rows), rows.lastOrNull { it.speaker.isNotEmpty() })
        var fault = StoryText.actFault(act, strangers, names, mustSpeak, StoryText.parts[part].least)
        // What came before a stutter can stand, except at the end of the play, where it cuts the ending off.
        if (good != null && (part == 3 || fault != null)) fault = StoryText.STUTTER
        val spoken = act.filter { it.speaker.isNotEmpty() }
        val silent = mustSpeak.any { name -> spoken.none { it.speaker == name } }
        return Try(act, strangers, fault, spoken.size - 2 * StoryText.echoes(act) - (if (silent) 10 else 0) - (if (good != null) 5 else 0))
    }

    try {
        val request = "$label: $idea\nPlan it now."
        tell(StoryEvent.Steps(listOf(WriteStep("PLAN", 0)) + StoryText.parts.map { WriteStep(it.name.uppercase(), it.lines, it.name == "ending") }))
        tell(StoryEvent.Step(0))
        var first = ""
        try { first = reply(planRules, request) } catch (e: CancellationException) { throw e } catch (e: Trouble) { throw e } catch (e: Exception) { notes += "plan failed: ${e.message}" }   // it gets its second try below
        var draft = StoryText.parsePlan(first)
        fun repair() {
            // Gemma likes to cast a narrator. The show has an announcer already, so with two others left nobody needs to ask again.
            val others = draft.cast.filterNot { "ANNOUNCER" in it.name || "NARRATOR" in it.name }
            if (others.size >= 2 && others.size < draft.cast.size) { draft.cast.clear(); draft.cast += others; notes += "narrator left out" }
            val added = if (news == null) StoryText.addMissing(draft, idea) else emptyList()   // capitals in the news are NASA and MIT, not people
            if (added.isNotEmpty()) notes += "plan forgot ${added.joinToString(", ")}, put back"
        }
        repair()
        StoryText.planFault(draft)?.let { fault ->
            notes += "plan redo: $fault"
            tell(StoryEvent.Redo(0, fault))
            draft = StoryText.parsePlan(reply(planRules, "$request\nYour last plan had a fault: $fault"))
            repair()
            StoryText.planFault(draft)?.let { plan = draft; return done("plan: $it") }
        }
        if (news != null) StoryText.renameReal(draft, news).let { if (it.isNotEmpty()) notes += "real names changed: ${it.joinToString(", ")}" }
        plan = draft
        tell(StoryEvent.Opened(StoryText.header(draft)))
        val names = draft.cast.map { it.name }
        for (part in StoryText.parts.indices) {
            val title = StoryText.parts[part].name
            tell(StoryEvent.Step(part + 1))
            val unheard = names.filter { name -> rows.none { it.speaker == name } }
            val ordered = StoryText.actPrompt(draft, part, rows, unheard)
            val mustSpeak = when (part) { 2 -> unheard; 3 -> listOf(StoryText.chooser(draft)); else -> emptyList() }
            var best = Try(emptyList(), emptyList(), "That was empty. Write the act.", -99)
            try { best = tryPart(part, ordered, names, mustSpeak) } catch (e: CancellationException) { throw e } catch (e: Trouble) { throw e } catch (e: Exception) { notes += "$title failed: ${e.message}" }
            best.fault?.let { fault ->
                notes += "$title redo: $fault"
                tell(StoryEvent.Redo(part + 1, fault))
                val again = if (fault == StoryText.STUTTER) StoryText.actPrompt(draft, part, rows, unheard, calm = true)   // same words in, same stutter out
                    else "$ordered\nYour last try had a fault: $fault"
                try {
                    val second = tryPart(part, again, names, mustSpeak)
                    if (second.rows.isNotEmpty() && (second.fault == null || best.rows.isEmpty() || second.score > best.score)) best = second
                } catch (e: CancellationException) { throw e } catch (e: Trouble) { throw e } catch (e: Exception) { notes += "$title redo failed: ${e.message}" }   // the first try still stands
                best.fault?.let { faults += "$title: $it" }
            }
            if (best.strangers.isNotEmpty()) notes += "$title dropped lines by ${best.strangers.toSet().sorted().joinToString(", ")}"
            if (best.rows.isEmpty()) return done("$title came back empty")
            rows += best.rows
            tell(StoryEvent.Kept(part, best.rows))
        }
        return done()
    } catch (e: CancellationException) { throw e } catch (e: Trouble) { throw e } catch (e: Exception) { return done(e.message ?: e.toString()) }
}
