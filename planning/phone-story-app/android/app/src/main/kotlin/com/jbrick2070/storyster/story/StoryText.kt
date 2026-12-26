// Reading what a writer model sends back: the plan, each act, and what is wrong with them.
// The same checks as writer-test/ios/StoryLoop.swift; see STORY_LOOP.md for why each one is there.
package com.jbrick2070.storyster.story

data class ActPlan(var place: String = "", var change: String = "", var end: String = "")
data class StoryPlan(
    var title: String = "", var logline: String = "", var secret: String = "", var proof: String = "", var ending: String = "",
    val cast: MutableList<CastMember> = mutableListOf(), val acts: MutableList<ActPlan> = mutableListOf())

data class Part(val name: String, val act: Int, val lines: Int, val least: Int)

object StoryText {
    private val I = RegexOption.IGNORE_CASE
    private fun String.trimAny(chars: String) = trim { it in chars }
    private fun lines(raw: String) = raw.cut { it == '\n' || it == '\r' }
    private fun mark(c: Char) = c == '"' || c == '\u201C' || c == '\u201D'

    fun parsePlan(raw: String): StoryPlan {
        val plan = StoryPlan()
        for (line in lines(raw)) {
            val clean = line.replace("*", "").trimAny(" -#\t")
            val colon = clean.indexOf(':')
            if (colon < 0) continue
            val label = clean.substring(0, colon).trim().uppercase()
            val value = clean.substring(colon + 1).trim()
            val parts = value.dropWhile { it in "| " }.split("|").map { it.trim() }
            when {
                label == "TITLE" -> plan.title = value
                label == "LOGLINE" -> plan.logline = value
                label == "SECRET" -> plan.secret = value
                label == "CLUE" || label == "PROOF" -> plan.proof = value.filterNot(::mark)
                label == "ENDING" -> plan.ending = value
                label.matches(Regex("PERSON [1-4]")) -> {
                    // "PERSON 3: No one" is an answer, not a name
                    if (parts.size < 2 || parts[0].isEmpty() || Regex("^(no one|nobody|none|n/a|not needed)\\b", I).containsMatchIn(parts[0])) continue
                    val card = parts.drop(2).filter { it.isNotEmpty() }.joinToString(", ")
                    plan.cast += CastMember(parts[0].uppercase(), Casting.gender(parts[0], parts[1], card), card.ifEmpty { parts[1] }, if (Casting.unseen(parts[1])) "" else null)
                }
                label.startsWith("ACT ") -> {
                    val n = label.split(" ").filter { it.isNotEmpty() }.getOrNull(1)?.toIntOrNull() ?: continue
                    if (n !in 1..3 || value.isEmpty()) continue
                    while (plan.acts.size < n) plan.acts += ActPlan()
                    when { label.endsWith("PLACE") -> plan.acts[n - 1].place = value; label.endsWith("LAST MOMENT") -> plan.acts[n - 1].end = value; else -> plan.acts[n - 1].change = value }
                }
            }
        }
        return plan
    }

    /** People the listener typed in capitals. Each of them has to be in the cast. */
    fun namesIn(idea: String): List<String> {
        if (idea.none { it.isLowerCase() }) return emptyList()   // typed all in capitals: they mark nobody
        val notPeople = setOf("THE", "NOT", "NEVER", "MUST", "AND", "BUT", "ONLY", "VERY", "ALL", "BOTH", "WHO", "WHY", "SHE", "HER", "HIS", "HIM", "YOU", "THEY", "DOES", "WILL", "REALLY", "NOBODY", "NARRATOR", "ANNOUNCER")
        return idea.cut { !it.isLetter() && it != '\'' }.filter { it.length > 2 && it == it.uppercase() && it !in notPeople }.distinct()
    }

    /** Puts back anyone the plan forgot, so their lines are not thrown away later. */
    fun addMissing(plan: StoryPlan, idea: String): List<String> {
        val named = namesIn(idea)
        fun isIn(name: String, member: String) = name in member.split(" ")
        val missing = named.filter { name ->
            if (plan.cast.any { isIn(name, it.name) }) return@filter false
            val near = castName(name, plan.cast.map { it.name }) ?: return@filter true
            named.any { isIn(it, near) }
        }.take(maxOf(0, 4 - plan.cast.size))   // four voices at most; capitals can also be initials
        for (name in missing) {
            val about = idea.split(".").firstOrNull { it.contains(name) }?.trim() ?: ""
            plan.cast += CastMember(name, Casting.gender(name), about)
        }
        return missing
    }

    private val titles = setOf("MR", "MRS", "MS", "DR", "THE", "CAPTAIN", "DETECTIVE", "PROFESSOR", "DOCTOR", "ENGINEER", "PILOT", "NURSE", "SERGEANT", "SISTER", "BROTHER", "MISS", "LADY", "AUNT", "UNCLE", "OLD", "YOUNG", "BIG", "LITTLE")

    /** Nobody real is put in a made-up story: a character named after someone in the news gets an invented name everywhere. */
    fun renameReal(plan: StoryPlan, news: String): List<String> {
        val all = news.cut { !it.isLetter() }
        val low = all.toSet()
        val high = all.filter { it.first().isUpperCase() }.map { it.uppercase() }.toSet()
        val changed = mutableListOf<String>()
        for (i in plan.cast.indices) {
            val member = plan.cast[i]
            val old = member.name
            val words = old.cut { !it.isLetter() }
            val real = words.filter { it.length > 1 && it !in titles && it in high && it.lowercase() !in low }
            val pool = when (member.gender) { "female" -> listOf("NORA", "VERA", "IRIS", "OPAL", "TESS"); "" -> listOf("ROBIN", "SAGE", "WREN"); else -> listOf("AMOS", "CYRUS", "OTIS", "SILAS", "WALT") }
            if (real.size <= (if (member.gender.isEmpty()) 1 else 0)) continue
            val new = pool.firstOrNull { name -> name !in high && plan.cast.none { it.name.contains(name) } } ?: continue
            val shown = new.lowercase().replaceFirstChar { it.uppercase() }
            fun swap(text: String): String {
                var out = text   // only as a name: "the bell" stays a bell
                for (word in listOf(old) + words.filter { it.length > 1 && it !in titles }) out = out.replace(Regex("\\b(?=\\p{Lu})(?i:${Regex.escape(word)})\\b"), shown)
                return out
            }
            changed += old
            plan.cast[i] = member.copy(name = new)
            for (n in plan.cast.indices) plan.cast[n] = plan.cast[n].copy(card = swap(plan.cast[n].card))
            plan.title = swap(plan.title); plan.logline = swap(plan.logline); plan.secret = swap(plan.secret); plan.proof = swap(plan.proof); plan.ending = swap(plan.ending)
            for (a in plan.acts) { a.place = swap(a.place); a.change = swap(a.change); a.end = swap(a.end) }
        }
        return changed
    }

    fun planFault(plan: StoryPlan): String? {
        val names = plan.cast.map { it.name }
        return when {
            plan.acts.size != 3 || plan.acts.any { it.change.isEmpty() } -> "Each of the three acts needs an EVENT line."
            plan.acts[0].end.isEmpty() || plan.acts[1].end.isEmpty() -> "Acts 1 and 2 each need a LAST MOMENT line."
            names.size !in 2..4 -> "There must be two to four PERSON lines, one person on each, as: PERSON 1: name | male or female | who they are."
            names.toSet().size != names.size -> "Two PERSON lines share a name."
            names.any { "ANNOUNCER" in it || "NARRATOR" in it } -> "Leave the announcer and narrator out of the cast."
            plan.title.isEmpty() || plan.logline.isEmpty() || plan.ending.isEmpty() -> "TITLE, LOGLINE and ENDING must all be filled in."
            else -> null
        }
    }

    /** The show's four writing calls. The last act is two, so its ending is asked for by itself. */
    val parts = listOf(Part("act 1", 0, 12, 5), Part("act 2", 1, 12, 5), Part("act 3", 2, 8, 4), Part("ending", 2, 7, 4))

    /** A line that is only stammering: one word three times running, or a word or two said over and over. */
    fun isStammer(line: String): Boolean {
        val words = wordsSaid(line)
        val kinds = words.toSet()
        if (setOf("no", "yes", "go", "wait", "stop", "please", "help", "run").containsAll(kinds)) return false   // people do say "No, no."
        return longestRun(words) >= 3 || (words.size >= 2 && kinds.size * 2 <= words.size && kinds.size <= 2)
    }

    fun wordsSaid(line: String): List<String> =
        line.substring(line.indexOf(':') + 1).lowercase().replace('\u2019', '\'').cut { !it.isLetterOrDigit() && it != '\'' }

    fun longestRun(words: List<String>): Int {
        var best = 0
        var run = 0
        for ((i, w) in words.withIndex()) { run = if (i > 0 && words[i - 1] == w) run + 1 else 1; best = maxOf(best, run) }
        return best
    }

    /** Where a reply got stuck, as the text before it, or null if it did not. A little hesitation is fine; three such lines are not. */
    fun beforeStutter(raw: String): String? {
        val lines = lines(raw)
        val stammers = mutableListOf<Int>()
        val seen = mutableMapOf<String, MutableList<Int>>()
        fun until(n: Int) = lines.take(n).joinToString("\n")
        for ((i, line) in lines.withIndex()) {
            if (line.trim().startsWith("[")) continue
            val words = wordsSaid(line)
            if (words.isEmpty()) continue
            if (longestRun(words) >= 6) return until(stammers.firstOrNull() ?: i)
            if (isStammer(line)) stammers += i
            if (stammers.size == 3) return until(stammers[0])
            if (words.size < 3) continue   // "Yes." three times is an ordinary answer
            val same = seen.getOrPut(line) { mutableListOf() }.also { it += i }
            if (same.size == 3) return until(same[1])
        }
        return null
    }

    /** Where a reply should stop: after `limit` spoken lines, or where it shrinks to scraps. The writer gets worse the longer it runs. */
    fun enough(raw: String, limit: Int): String? {
        val lines = raw.split("\r\n", "\n", "\r").dropLast(1)   // the last is still being written
        var spoken = 0
        var scraps = listOf<Int>()
        for ((i, line) in lines.withIndex()) {
            val words = wordsSaid(line)
            if (words.isEmpty() || ':' !in line || line.trim().startsWith("[")) continue
            spoken++
            scraps = if (words.size <= 3) scraps + i else emptyList()
            if (scraps.size >= 3 && spoken > 6) return lines.take(scraps[0]).joinToString("\n")
            if (spoken == limit) return lines.take(i + 1).joinToString("\n")
        }
        return null
    }

    /** Takes out "A letter?" when the line before just said "a letter", and joins what is left. */
    fun withoutParroting(rows: List<ScriptRow>, last: ScriptRow?): List<ScriptRow> {
        fun plain(text: String) = wordsSaid("x:$text").map { it.removeSuffix("'s") }.toSet() - setOf("a", "an", "the")
        val real = setOf("i", "you", "he", "she", "it", "we", "they", "who", "what", "why", "where", "when", "how")   // "Were you?" is a question
        val out = mutableListOf<ScriptRow>()
        var before = last?.text ?: ""
        for (row in rows) {
            var text = row.text
            if (row.speaker.isNotEmpty()) {
                val mark = text.indexOf('?')
                if (mark >= 0) {
                    val asked = plain(text.substring(0, mark))
                    if (asked.isNotEmpty() && asked.none { it in real } && asked.size <= 3 && '.' !in text.substring(0, mark) && plain(before).containsAll(asked)) text = text.substring(mark + 1).trim()
                }
                before = row.text
                if (text.isEmpty()) continue
            }
            val end = out.lastOrNull()
            if (end != null && end.speaker.isNotEmpty() && end.speaker == row.speaker) out[out.size - 1] = ScriptRow(end.speaker, end.text + " " + text)
            else out += ScriptRow(row.speaker, text)
        }
        return out
    }

    /** Who the ending names first: the one who chooses. */
    fun chooser(plan: StoryPlan): String {
        for (word in plan.ending.uppercase().cut { !it.isLetter() && it != '\'' }) if (word != "THE") plan.cast.firstOrNull { word in it.name.split(" ") }?.let { return it.name }
        return plan.cast[0].name
    }

    /** The show as far as the plan knows it. The ending happens where act 3 did. */
    fun header(plan: StoryPlan) = Script(
        title = plan.title, logline = plan.logline, opening = "Tonight's story: ${plan.title}. ${plan.logline}",
        closing = "You have been listening to ${plan.title}. Good night.", cast = plan.cast.toList(), scenes = parts.map { Scene(place = plan.acts[it.act].place) })

    const val STUTTER = "The act got stuck repeating itself."

    /** How many lines mostly reuse the words of the few lines before them. */
    fun echoes(rows: List<ScriptRow>): Int {
        val small = setOf("the", "and", "you", "that", "this", "was", "are", "not", "but", "for", "with", "have", "what", "its", "it's", "your", "they", "were", "from", "just")
        val lines = rows.filter { it.speaker.isNotEmpty() }.map { r -> r.text.lowercase().cut { !it.isLetter() && it != '\'' && it != '\u2019' }.filter { it.length > 2 && it !in small }.toSet() }
        return lines.indices.count { i ->
            val before = lines.subList(maxOf(0, i - 4), i).flatten().toSet()
            lines[i].size > 1 && lines[i].count { it in before }.toDouble() / lines[i].size >= 0.6
        }
    }

    /** Drops spoken lines the play has already used, word for word. */
    fun newRows(act: List<ScriptRow>, rows: List<ScriptRow>): List<ScriptRow> {
        fun key(r: ScriptRow) = r.speaker + "|" + r.text.lowercase()
        val seen = rows.filter { it.speaker.isNotEmpty() }.map(::key).toMutableSet()
        return act.filter { it.speaker.isEmpty() || seen.add(key(it)) }
    }

    /** The cast name a label means, or null. Accepts "DETECTIVE ROSE" for "ROSE" and one-letter slips. */
    fun castName(label: String, names: List<String>): String? {
        val key = label.uppercase().trim()
        if (key in names) return key
        val words = key.split(" ").filter { it.isNotEmpty() }.toSet()
        val ranks = setOf("MR", "MR.", "MRS", "MRS.", "MS", "MS.", "DR", "DR.", "DETECTIVE", "CAPTAIN", "ENGINEER")
        val hits = names.filter { name ->
            val all = name.split(" ").filter { it.isNotEmpty() && it != "THE" }.toSet()
            val own = all - ranks
            words.any { it in own.ifEmpty { all } }
        }
        if (hits.size == 1) return hits[0]
        val titled = names.filter { words.isNotEmpty() && it.split(" ").containsAll(words) }   // "CAPTAIN" for "CAPTAIN IVES"
        if (titled.size == 1) return titled[0]
        return names.filter { distance(it, key) == 1 && it.length > 2 && it.first() == key.firstOrNull() }.singleOrNull()
    }

    fun distance(a: String, b: String): Int {
        val row = IntArray(b.length + 1) { it }
        for (i in a.indices) {
            var last = row[0]
            row[0] = i + 1
            for (j in b.indices) {
                val old = row[j + 1]
                row[j + 1] = minOf(old + 1, row[j] + 1, last + if (a[i] == b[j]) 0 else 1)
                last = old
            }
        }
        return row[b.length]
    }

    /** Removes quotation marks only when one pair wraps the whole line. */
    fun unquoted(text: String): String {
        if (text.length < 2 || !mark(text.first()) || !mark(text.last())) return text
        val inside = text.substring(1, text.length - 1)
        return if (inside.any(::mark)) text else inside.trim()
    }

    private val soundWord = Regex("^SOUND\\s*:?\\s*(OF\\s+)?", I)

    /** Script rows from a reply, plus speaker labels nobody in the cast owns. */
    fun cleanAct(raw: String, names: List<String>): Pair<List<ScriptRow>, List<String>> {
        val rows = mutableListOf<ScriptRow>()
        val strangers = mutableListOf<String>()
        for (line in lines(raw)) {
            var text = line.replace("*", "").trim()
            if (text.uppercase().startsWith("[SOUND")) {   // "[SOUND: rain] FINN: words" is a sound and a line
                val close = text.indexOf(']')
                val colon = if (close < 0) -1 else text.indexOf(':', close)
                if (colon > close && castName(text.substring(close + 1, colon), names) != null) {
                    val cue = text.substring(1, close).replace(soundWord, "").trim()
                    if (cue.isNotEmpty()) rows += ScriptRow("", cue)
                    text = text.substring(close + 1).trim()
                }
            }
            if (text.startsWith("[") && !text.uppercase().startsWith("[SOUND")) {
                val close = text.indexOf(']')
                if (close >= 0) {
                    val rest = text.substring(close + 1).trim()
                    val colon = rest.indexOf(':')
                    val last = rows.lastOrNull()
                    if (colon >= 0 && castName(rest.substring(0, colon), names) != null) text = rest   // "[softly] FINN: words" is a normal line
                    else if (rest.isNotEmpty() && !rest.first().isLowerCase() && colon < 0 && last != null && last.speaker.isNotEmpty()) {
                        rows[rows.size - 1] = ScriptRow(last.speaker, last.text + " " + rest)
                        continue
                    }
                }
            }
            if (text.startsWith("[")) {
                val cue = text.substringBefore(']').trimAny("[ ").replace(soundWord, "")
                if (cue.isNotEmpty()) rows += ScriptRow("", cue)
                continue
            }
            val colon = text.indexOf(':')
            if (colon < 0) continue
            val label = text.substring(0, colon).replace(Regex("\\s*\\(.*?\\)"), "")
            if (label.length > 30) continue
            var words = text.substring(colon + 1).replace(Regex("\\([^)]*\\)"), " ").replace(Regex("\\[[^\\]]*\\]"), " ")
            words = words.replace(Regex("\\s*[\u2014\u2013]\\s*$"), "...").replace(Regex("\\s*[\u2014\u2013]\\s*"), ", ").replace(Regex("([.?!]),"), "$1").replace(Regex("\\s+"), " ").trim()
            words = unquoted(words)
            val name = castName(label, names)
            if (name == null) {
                if (!label.uppercase().startsWith("ACT") && !label.uppercase().startsWith("SOUND")) strangers += label
                continue
            }
            if (words.isEmpty()) continue
            val previous = rows.lastOrNull()
            if (previous != null && previous.speaker == name) rows[rows.size - 1] = ScriptRow(name, previous.text + (if (previous.text.last().isLetter() && words.first().isUpperCase()) ". " else " ") + words)
            else rows += ScriptRow(name, words)
        }
        return rows to strangers
    }

    fun actFault(rows: List<ScriptRow>, strangers: List<String>, names: List<String>, unheard: List<String>, least: Int = 5): String? {
        val spoken = rows.filter { it.speaker.isNotEmpty() }
        val said = spoken.sumOf { wordsSaid("x:" + it.text).size }   // joined lines are long, not few
        if (spoken.size < 3 || (spoken.size < least && said < least * 10))
            return strangers.firstOrNull()?.let { "$it is not in the cast. Use only: ${names.joinToString(", ")}." } ?: "That was too short. Write new spoken lines as NAME: words."
        if (echoes(rows) * 3 > spoken.size) return "People repeat each other's words and go in circles. Every line must add a new fact, question or decision."
        val missing = unheard.filter { name -> spoken.none { it.speaker == name } }
        return if (missing.isEmpty()) null else "${missing.joinToString(" and ")} must speak in this act."
    }

    fun actPrompt(plan: StoryPlan, part: Int, previous: List<ScriptRow>, unheard: List<String>, calm: Boolean = false): String {
        val n = parts[part].act
        val act = plan.acts[n]
        val out = StringBuilder("THE STORY: ${plan.logline}\n")
        if (n > 0) out.append("THE SECRET: ${plan.secret}\n")   // act 1 would give it away
        out.append("CAST:\n${plan.cast.joinToString("\n") { "- ${it.name} (${it.gender.ifEmpty { "voice" }}): ${it.card}" }}\n\n")
        if (n > 0) {
            out.append("WHAT HAS HAPPENED:\n")
            for (done in plan.acts.take(n)) out.append("- ${done.change}. ${done.end}\n")
            if (part == 3) out.append("- ${act.change}. The truth is out.\n")
            if (!calm || part == 3) out.append("THE LAST LINES WERE:\n${previous.filter { it.speaker.isNotEmpty() }.takeLast(3).joinToString("\n") { "${it.speaker}: ${it.text}" }}\n")
            out.append("\n")
        }
        when (part) {
            0 -> out.append("WRITE ACT 1 OF 3.\nWHERE: ${act.place}\nWHAT CHANGES: ${act.change}\nIT ENDS: ${act.end}\nSomeone mentions this in passing, in their own words, and nobody explains it: ${plan.proof}\n")
            1 -> out.append("WRITE ACT 2 OF 3.\nWHERE: ${act.place}\nWHAT CHANGES: ${act.change}\nIT ENDS: ${act.end}\nThe story is not over yet. Nobody makes the final choice in this act.\n")
            2 -> out.append("WRITE THE FIRST HALF OF ACT 3.\nWHERE: ${act.place}\nWHAT CHANGES: ${act.change}\nSomeone brings up the clue in their own words: ${plan.proof}\nThe person hiding the secret denies it, then admits the truth out loud.\nNobody makes the final choice yet.\n")
            else -> { val who = chooser(plan); out.append("WRITE THE END OF THE PLAY.\nWHERE: ${act.place}\nNOW THIS HAPPENS: ${plan.ending}\n$who says what they are doing as they do it. The others try to stop it. $who speaks the final line.\n") }
        }
        if ((part == 1 || part == 2) && unheard.isNotEmpty()) out.append("NOT HEARD YET, MUST SPEAK HERE: ${unheard.joinToString(", ")}\n")
        out.append("Write ${parts[part].lines} lines.\nBetween two of them, put one sound from this place on its own line as [SOUND: what it is].\n")
        if (calm) out.append("Everyone is calm and speaks in complete sentences.\n")
        return out.toString()
    }
}
