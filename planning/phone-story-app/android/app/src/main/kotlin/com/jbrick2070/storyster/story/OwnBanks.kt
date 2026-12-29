// Banks people add themselves: ideas, a website's news, or a script. Each is a folder with the same files as one that comes with the app.
// They hold only data, and a broken one is left out by itself. Same rules as writer-test/ios/OwnBanks.swift.
package com.jbrick2070.storyster.story

import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File
import java.net.URI
import java.util.UUID

class OwnBanks(private val folder: File) {
    fun add(ideas: List<String>, name: String): String {
        if (ideas.isEmpty()) throw Trouble("Add at least one idea.")
        (listOf(name) + ideas).forEach { Safety.shared.check(it) }
        return save(name, "Your own ideas.", "lightbulb", "typed", "drama", "my_story", "Who is in it, and what goes wrong?", "An original story from your idea, written by AI.",
            mapOf("ideas" to buildJsonArray { ideas.forEachIndexed { i, one -> add(buildJsonObject { put("id", "${i + 1}"); put("idea", one) }) } }.toString()))
    }
    /** `items` is what the website just sent, which is also what the bank offers when there is no internet. */
    fun add(feed: String, name: String, items: List<News>): String {
        Safety.shared.check(name)
        val fine = items.filter { it.allowed }
        if (fine.isEmpty()) throw Trouble("That address sent no news. Look for the website’s RSS link.")
        return save(name, "News from a site you added.", "newspaper", "feed", "drama", "news", "", "A made-up story, written by AI from a real headline. The announcer reads the real news at the end.",
            mapOf("feeds" to json.encodeToString(FeedList(emptyList(), listOf(Feed(name, feed)))), "saved" to json.encodeToString(fine)))
    }
    fun add(script: Story): String { Safety.shared.check(script.words); return save(script.title, "A script you wrote.", "scroll", "library", "verbatim", null, "", if (script.author.isEmpty()) "Your own script, word for word." else "Written by ${script.author}, word for word.", mapOf("stories" to json.encodeToString(listOf(script)))) }
    fun delete(id: String) { if (id.startsWith("own_")) File(folder, id).deleteRecursively() }

    private fun save(name: String, line: String, icon: String, source: String, writer: String, rules: String?, prompt: String, credit: String, files: Map<String, String>): String {
        val id = "own_" + UUID.randomUUID().toString().take(8)
        val home = File(folder, id)
        try {
            home.mkdirs()
            for ((file, data) in files) File(home, "$file.json").writeText(data)
            val row = buildJsonObject {
                put("id", id); put("name", name); put("line", line); put("icon", icon); put("source", source); put("writer", writer); put("prompt", prompt); put("credit", credit)
                put("makes", buildJsonArray { add(JsonPrimitive("radio")); add(JsonPrimitive("video")) }); if (rules != null) put("rules", rules)
            }
            File(home, "bank.json").writeText(row.toString())   // last, so a half-made bank is never read
        } catch (e: java.io.IOException) { home.deleteRecursively(); throw Trouble("That could not be kept. The phone may be full.") }
        return id
    }

    companion object {
        const val SOUNDS = 80     // each one takes about a second of the show
        const val WORDS = 1200    // about eight minutes

        /** "example.com/feed" and "http://…" become an https address, or null when it is not one. */
        fun address(typed: String): String? {
            var text = typed.trim()
            for (start in listOf("https://", "http://", "feed://")) if (text.startsWith(start, true)) text = text.drop(start.length)
            val url = runCatching { URI("https://$text") }.getOrNull() ?: return null
            val host = url.host ?: return null
            return if ('.' in host && !host.endsWith(".")) url.toString() else null
        }

        /** "GUARD 1", "Mara (softly)": who a label names, or null when it is not a name. */
        private fun speaker(label: String): String? {
            val parts = label.replace(Regex("\\s*(\\([^)]*\\)|\\[[^\\]]*])"), "").split(" ").filter { it.isNotEmpty() }
            if (parts.size !in 1..4 || !parts[0][0].isUpperCase() || !parts.all { it[0].isUpperCase() || it[0].isDigit() }) return null
            return parts.joinToString(" ").takeIf { it.length <= 30 }
        }
        /** "finn: Hello". One small word and a colon at the start of a line is somebody speaking, not the last speech going on. */
        private fun casual(line: String) = Regex("^(\\p{Ll}[\\p{L}'’-]{1,19}):\\s").find(line)?.groupValues?.get(1)?.replaceFirstChar(Char::uppercase)
        private val headers = setOf("TITLE", "BY", "WRITTEN BY", "CAST", "CHARACTERS")   // about the script, so nobody says them
        private val notNames = setOf("Remember", "Listen", "Note", "Warning", "Look", "Wait", "Stop", "Yes", "No", "But", "And", "So", "Please", "Question", "Answer", "Well", "Then", "Now", "First", "Second", "Finally", "Promise me")
        /** "ACT TWO", "THE END", "FADE OUT.": on the page, but nobody says them. */
        private val mark = Regex("^((?i:act\\s+(\\d+|one|two|three|four|five|[ivx]+)|the end)|END OF [A-Z0-9 ]+|FADE (IN|OUT|TO BLACK)|CURTAIN)\\W*$")
        private val signs = listOf(Regex("^SCENE\\b[^:]{0,6}:\\s*", RegexOption.IGNORE_CASE), Regex("^SCENE(\\s+(\\d+|one|two|three|four|five|six|seven|eight|nine|ten|[IVX]+))?\\s*([.—–-]\\s*|$)", RegexOption.IGNORE_CASE))
        /** The place a scene heading gives ("" when it gives none), or null when the line is not a heading. */
        private fun heading(line: String): String? = signs.firstNotNullOfOrNull { it.find(line)?.let { m -> line.substring(m.range.last + 1) } } ?: line.takeIf { Regex("^(INT|EXT)[./]").containsMatchIn(it) }
        private fun isSound(text: String) = Regex("^\\s*SOUND\\b", RegexOption.IGNORE_CASE).containsMatchIn(text)

        /** Reads a script: NAME: words, [SOUND: what], and SCENE: where. A line with no name goes on with the one before. */
        fun story(title: String, author: String, text: String): Story {
            Safety.shared.check(listOf(title, author, text).joinToString("\n"))   // as it was written; what is left of it after reading is checked when it is added
            val lines = text.lines().map { it.trim() }.filter { it.isNotEmpty() && !mark.containsMatchIn(it) }
            fun label(line: String) = line.indexOf(':').takeIf { it > 0 }?.let { speaker(line.take(it)) } ?: casual(line)
            val titled = lines.any { label(it)?.uppercase() == "TITLE" }
            class Part(val place: String) { val rows = mutableListOf<ScriptRow>() }
            val scenes = mutableListOf<Part>()
            val names = mutableListOf<String>()
            var who = ""
            var listing = false                  // inside a list of who is in it, which ends at the first scene or when someone on it speaks
            val listed = mutableSetOf<String>()
            fun sound(words: String) { words.replace(Regex("^SOUND\\b\\s*:?\\s*", RegexOption.IGNORE_CASE), "").trim().let { if (it.isNotEmpty()) scenes.last().rows += ScriptRow("", it) } }
            for ((n, raw) in lines.withIndex()) {
                val place = heading(raw)
                if (place != null) { scenes += Part(place); who = ""; listing = false; continue }
                if (listing && listed.add((label(raw) ?: speaker(raw) ?: raw).uppercase())) continue
                listing = false
                if (names.isEmpty() && raw.uppercase().trim(':', ' ') in setOf("CAST", "CHARACTERS")) { listing = lines.drop(n).any { heading(it) != null }; continue }
                val about = label(raw)
                if (about != null && (about.startsWith("NOTE") || names.isEmpty() && (about.uppercase() in headers || titled && about.uppercase() == "AUTHOR"))) continue
                raw.lastIndexOf('[').let { if (it >= 0 && ']' !in raw.substring(it)) throw Trouble("“${raw.substring(it).take(40)}” starts with [ but never closes it. Add a ] after the sound.") }
                if (scenes.isEmpty()) scenes += Part("")
                var line = raw
                if (line.startsWith("SOUND:", true)) { sound(line); continue }
                while (line.startsWith("[")) {
                    val inside = line.drop(1).substringBefore(']')
                    val rest = line.drop(inside.length + 2).trim()
                    if (rest.isEmpty() || isSound(inside)) sound(inside)   // "[softly] MARA: words" is only how to say it
                    line = rest
                }
                if (line.isEmpty()) continue
                label(line)?.takeIf { it !in notNames }?.let { name ->   // anyone new shows up in the list of voices, where a mistake is easy to see
                    who = name.uppercase(); line = line.substringAfter(':').trim()
                    if (who != Script.ANNOUNCER && who !in names) names += who
                }
                if (who.isEmpty()) throw Trouble("Who says “${line.take(40)}”? Start the line with a name and a colon.")
                while (line.isNotEmpty()) {   // a sound can come in the middle of a speech
                    val open = line.indexOf('[').let { if (it < 0) line.length else it }
                    val words = line.take(open).replace(Regex("^\\s*\\([^)]*\\)|(?<=[.!?…]\\s{0,2})\\(\\p{Ll}[^)]{0,40}\\)"), "")   // "(sighs)" is how to say it
                    if (words.isNotBlank()) for (piece in com.jbrick2070.storyster.sound.Reading.pieces(words)) scenes.last().rows += ScriptRow(who, piece)
                    val inside = line.drop(open + 1).substringBefore(']')
                    if (isSound(inside)) sound(inside)
                    line = line.drop(open + inside.length + 2)
                }
            }
            val count = scenes.flatMap { it.rows }.filter { it.speaker.isNotEmpty() }.sumOf { r -> r.text.split(" ").count { it.isNotEmpty() } }
            if (count == 0) throw Trouble("There are no spoken lines yet. Write them as NAME: words.")
            if (scenes.size > Script.MOST) throw Trouble("A show can have four scenes. This has ${scenes.size}.")
            scenes.indexOfFirst { s -> s.rows.none { it.speaker.isNotEmpty() } }.let { if (it >= 0) throw Trouble("Nobody speaks in scene ${it + 1}.") }
            if (count > WORDS) throw Trouble("This is $count words. A show can have $WORDS.")
            val noises = scenes.sumOf { s -> s.rows.count { it.speaker.isEmpty() } }
            if (noises > SOUNDS) throw Trouble("This has $noises sounds. A show can have $SOUNDS.")
            return Story("mine", title, author, "", "", "", names.filter { n -> scenes.any { s -> s.rows.any { it.speaker == n } } }.map { CastMember(it, Casting.gender(it)) },
                scenes.map { s -> StoryScene(s.place.ifEmpty { "A quiet room" }, text = s.rows.filter { it.speaker.isNotEmpty() }.joinToString(" ") { it.text }, rows = s.rows) }, true)
        }
    }
}
