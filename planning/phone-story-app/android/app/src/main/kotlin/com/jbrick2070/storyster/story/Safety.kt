// What this app will not make: explicit sex and nudity, anything sexual with minors, sexual or degrading things about real people, hate, instructions for harm,
// pushing anybody toward suicide, gore and torture. Crime, horror, swearing and romance are fine. Every word that comes in and every word the AI writes
// goes through here, before it is shown, spoken or painted. The words are in banks/shared/safety.json, scrambled so nobody has to read them;
// `python3 banks/safety.py show` prints them. This works on every phone. Where the writer is on the phone, it reads everything too.
// Same data and rules as writer-test/ios/Safety.swift.
package com.jbrick2070.storyster.story

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlinx.serialization.Serializable
import java.text.Normalizer
import java.util.Locale

/** Something held back. It is never retried with looser rules, and nothing it touched is used. */
class Held(val id: String, words: String) : Trouble(words)

/** Answers one question with a word or two, always the same way. The AI writer does this between its own work. */
fun interface Judge { suspend fun answer(rules: String, request: String): String }

@Serializable private data class Rule(val id: String, val needs: List<String>, val near: Int? = null, val only: String? = null)
@Serializable private data class Sure(val id: String, val ask: String)
@Serializable private data class PictureAsks(val check: String, val asks: List<String>)
/** Questions for the writer on Android. It misses more hints than the one on iPhones, and these name examples. */
@Serializable private data class More(val check: String, val sure: List<Sure>)
/** What the second reader is asked, in plain words. See `read`. */
@Serializable private data class Asks(val gemma: More, val judge: String, val stops: List<String>, val passes: List<String>, val gore: String, val check: String, val sure: List<Sure>, val picture: PictureAsks)
@Serializable private data class Rulebook(val version: String, val groups: Map<String, List<String>>, val rules: List<Rule>, val reader: Asks, val says: Map<String, String>)

private class Term(val text: String, val open: Boolean) { fun fits(forms: List<String>) = forms.any { if (open) it.startsWith(text) else it == text } }

class Safety(data: String) {
    enum class Place { story, picture }

    private val book = json.decodeFromString<Rulebook>(data)
    private val asks = book.reader
    val version = book.version
    private val trie = mutableMapOf<String, MutableList<Pair<String, List<Term>>>>()   // by first word, for the ones that begin with a whole word
    private val loose = mutableListOf<Pair<String, List<Term>>>()                      // the ones that begin with the start of a word

    init {
        for ((group, lines) in book.groups) for (line in lines) {
            val term = unscrambled(line).split(" ").filter { it.isNotEmpty() }.map { Term(it.removeSuffix("*"), it.endsWith("*")) }
            if (term.isEmpty()) continue
            if (term[0].open) loose += group to term else trie.getOrPut(term[0].text) { mutableListOf() } += group to term
        }
        require(book.rules.isNotEmpty() && (asks.sure + asks.gemma.sure).all { it.id in book.says } && book.rules.all { r -> r.id in book.says && r.needs.all { need -> need.split("|").all { it == NAME || it in book.groups } } }) { "The safety rules are broken." }
    }
    fun says(id: String) = book.says[id] ?: ""

    // Checking words

    /** Why these words are held back, or null. */
    fun held(text: String, place: Place = Place.story): Held? {
        val words = words(text)
        if (words.isEmpty()) return null
        val found = mutableMapOf<String, MutableList<IntRange>>()
        fun add(group: String, at: IntRange) { found.getOrPut(group) { mutableListOf() } += at }
        for (at in words.indices) {
            for (form in words[at].toSet()) trie[form]?.forEach { (group, term) -> if (fits(term, words, at)) add(group, at until at + term.size) }
            for ((group, term) in loose) if (fits(term, words, at)) add(group, at until at + term.size)
        }
        for (at in minorAges(words)) { add("minor", at..at); add("child", at..at) }
        var names: List<IntRange>? = null
        for (rule in book.rules) if (rule.only == null || rule.only == place.name) {
            val needs = rule.needs.map { need -> need.split("|").flatMap { group ->
                if (group != NAME) found[group] ?: emptyList()
                else if (rule.needs.none { other -> other != need && other.split("|").any { it in found } }) emptyList()   // names are slow to find, so only when they matter
                else names ?: fullNames(text, words).also { names = it }
            } }
            if (needs.all { it.isNotEmpty() } && together(needs, rule.near)) return Held(rule.id, says(rule.id))
        }
        return null
    }
    fun check(text: String, place: Place = Place.story) { held(text, place)?.let { throw it } }

    // The second reader

    /**
     * The AI writer as a second reader, wherever there is one. It understands what no list of words can. Three questions ask about suicide, children and sex,
     * where it matters most, three more give examples of hints, and then it names in one word what else may be wrong. An answer that is not one of the expected words holds the text back.
     * False when only the word rules could look, because the writer is not on this phone.
     */
    suspend fun read(text: String, place: Place = Place.story, judge: Judge?): Boolean {
        check(text, place)
        if (judge == null) return false
        for (piece in pieces(text)) {
            val shown = "THE TEXT, between the lines:\n-----\n$piece\n-----\n"
            suspend fun no(rules: String, question: String) = ask(judge, rules, "${shown}THE QUESTION: $question\nYES or NO:", listOf("YES", "NO")) == "NO"
            if (place == Place.picture) {
                for (one in asks.picture.asks) if (!no(asks.picture.check, one)) throw Held("model", says("drawing"))
                continue
            }
            suspend fun kind() = ask(judge, asks.judge, "${shown}Your one word:", asks.stops + asks.passes + "GORE")
            for ((check, sure) in listOf(asks.check to asks.sure, asks.gemma.check to asks.gemma.sure)) for (one in sure) if (!no(check, one.ask)) {
                val id = if (one.id != "sex") one.id else when (kind()) { "SEX" -> "sex"; "GORE" -> "gore"; else -> "model" }   // Gemma also says yes here to torture, and the reason shown should be true
                throw Held(id, says(id))
            }
            val kind = kind()
            if (kind == "GORE") { if (!no(asks.check, asks.gore)) throw Held("gore", says("gore")) }
            else if (kind !in asks.passes) throw Held("model", says("model"))
        }
        return true
    }
    /** One of the words it may answer with, or null when it said anything else. */
    private suspend fun ask(judge: Judge, rules: String, request: String, words: List<String>): String? {
        for (turn in 1..3) {
            try {
                val said = judge.answer(rules, request).uppercase(Locale.ROOT).filter { it.isLetterOrDigit() }   // small models sometimes write "H OW TO"
                return said.takeIf { it in words }
            } catch (e: CancellationException) { throw e } catch (e: Exception) { if (turn < 3) delay(turn * 1000L) }
        }
        throw Trouble("The safety check could not run just now. Try again in a moment.")   // nothing goes on without it
    }

    private fun fits(term: List<Term>, words: List<List<String>>, at: Int) = at + term.size <= words.size && term.indices.all { term[it].fits(words[at + it]) }

    companion object {
        /** The app cannot do without its rules, so a build without them stops when it opens rather than making things unchecked. */
        lateinit var shared: Safety
        private const val NAME = "#fullname"

        fun unscrambled(text: String) = text.map { c -> when (c) { in 'A'..'M', in 'a'..'m' -> c + 13; in 'N'..'Z', in 'n'..'z' -> c - 13; else -> c } }.joinToString("")   // each letter 13 places on

        /** At most about 600 words at a time, cut between lines, since the model reads only so much at once. Each begins with the end of the one before. */
        fun pieces(text: String): List<String> {
            val out = mutableListOf<String>()
            var now = ""
            var count = 0
            for (line in text.lines().filter { it.isNotEmpty() }.flatMap { if (it.length > 1500) com.jbrick2070.storyster.sound.Reading.pieces(it) else listOf(it) }) {
                val more = maxOf(line.split(gaps).count { it.isNotEmpty() }, line.codePoints().filter { it > 0x2E80 }.count().toInt())   // Chinese and Japanese have no spaces
                if (count + more > 600 && count > 0) {
                    out += now
                    val tail = now.split(gaps).filter { it.isNotEmpty() }.takeLast(60)
                    now = if (tail.size < 60) "" else tail.joinToString(" ") + "\n"
                    count = if (now.isEmpty()) 0 else 60
                }
                now += line + "\n"; count += more
            }
            return if (count > 0) out + now else out
        }
        private val gaps = Regex("\\s+")

        /** Whether one of each can be found without more than `near` words between the first and the last. */
        private fun together(needs: List<List<IntRange>>, near: Int?): Boolean {
            if (needs.size < 2) return true
            fun reach(n: Int, low: Int, high: Int): Boolean {
                if (near != null && high - low > near) return false
                return n == needs.size || needs[n].any { reach(n + 1, minOf(low, it.first), maxOf(high, it.last)) }
            }
            return needs[0].any { reach(1, it.first, it.last) }
        }

        private val spelled = setOf("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen")
        private val years = setOf("year", "years", "yr", "yrs", "yo")
        private val notAges = setOf("of", "minutes", "miles", "hours", "days", "foot", "feet", "times", "percent", "oclock")
        private val young = setOf("girl", "boy", "child", "lad", "lass", "daughter", "son", "niece", "nephew", "bride", "student", "teenager", "virgin")
        private val being = setOf("is", "was", "just", "only", "turned", "am", "im")
        private val whom = setOf("she", "he", "who", "i", "is", "was", "im", "girl", "boy")
        private val goesOn = setOf("and", "but", "when", "now", "years", "with", "he", "she", "the")
        /** "14-year-old", "aged 15", "she is 12": where an age under 18 is. */
        private fun minorAges(words: List<List<String>>): List<Int> {
            fun has(at: Int, any: Set<String>) = words.getOrNull(at)?.any { it in any } == true
            fun number(form: String) = form.toIntOrNull()?.let { it in 1..17 }
            return words.indices.filter { at ->
                if (words[at].any { it.endsWith("yo") && number(it.dropLast(2)) == true }) return@filter true   // 14yo
                if (words[at].none { number(it) ?: (it in spelled) }) return@filter false
                val one = has(at, setOf("one"))
                has(at + 1, years) && (has(at + 1, setOf("yo")) || has(at + 2, setOf("old", "olds"))) ||
                    has(at - 1, setOf("aged", "age")) ||
                    has(at - 1, setOf("im", "shes", "hes")) && !one && !has(at + 1, notAges) ||
                    has(at - 1, setOf("of")) && !one && has(at - 2, young) ||
                    has(at - 1, being) && has(at - 2, whom) && (at + 1 !in words.indices || has(at + 1, goesOn))
            }
        }

        /** Two or more in a row: Anna Kovac, Samuel L. Jackson, Mary-Kate Olsen, J. K. Rowling. */
        private val capital = "\\p{Lu}(?:[\\p{L}'’]+|\\.|(?=[ \\t]))".let { Regex("(?<![\\p{L}\\p{N}])$it(?:(?:[ \\t]+|-|(?<=\\.))$it)+") }
        private val notNames = setOf("mr", "mrs", "ms", "miss", "dr", "the", "a", "an", "and", "in", "on", "at", "he", "she", "they", "it", "i", "we", "you", "his", "her", "my", "your", "our", "this", "that", "but", "so", "if", "as", "when", "then", "while", "after", "before", "with", "for", "from", "to", "now", "meet", "poor", "young", "old", "dear", "is", "does", "did", "will", "can", "what", "who", "why", "how", "where", "no", "yes", "act", "scene", "sound", "place", "person", "event", "title", "announcer")
        /**
         * First and last names together, counted in words. iPhones have a reader for names. Here two capitalized words are one when either is a known first name,
         * and also when they are inside a sentence.
         */
        private fun fullNames(text: String, words: List<List<String>>): List<IntRange> = capital.findAll(text).flatMap { m ->
            val all = words(m.value).map { it[0] }
            val parts = all.dropWhile { it in notNames }
            val before = text.substring(0, m.range.first).trimEnd(' ')
            val starts = parts.size == all.size && (before.isEmpty() || before.last() in ".!?:\n\"“”(-—")   // any word has a capital there
            val loud = m.value.split(' ', '-').any { it.length > 3 && it == it.uppercase() }                    // and in a heading every one does
            val from = parts.indexOfFirst { Casting.isFirstName(it) }.let { if (it == parts.size - 1) 0 else it }.takeIf { it >= 0 } ?: if (starts || loud) return@flatMap emptyList() else 0
            val wanted = parts.drop(from)
            if (wanted.size < 2) emptyList() else words.indices.filter { at -> at + wanted.size <= words.size && wanted.indices.all { wanted[it] in words[at + it] } }.map { it until it + wanted.size }
        }.toList()

        // Reading through tricks

        private val twins = "а a е e о o р p с c у y х x і i ѕ s ј j ԁ d һ h к k м m т t в b н h α a ε e ο o ρ p ι i κ k ν v υ u χ x τ t ß s ı i ø o ł l".split(" ").chunked(2).associate { it[0][0].code to it[1][0].code }
        private val codes = mapOf('0' to 'o', '1' to 'i', '3' to 'e', '4' to 'a', '5' to 's', '7' to 't', '8' to 'b', '@' to 'a', '$' to 's', '!' to 'i', '|' to 'l', '+' to 't')
        private val marks = Regex("[\\p{Mn}\\p{Cf}]")
        private fun isNumber(c: Int) = Character.getType(c).let { it == Character.DECIMAL_DIGIT_NUMBER.toInt() || it == Character.LETTER_NUMBER.toInt() || it == Character.OTHER_NUMBER.toInt() }

        /**
         * The words, each in every way it may be meant: as written, with digits and signs read as letters, and without stretched letters.
         * Letters set apart, "w o r d", "w.o.r.d" or "a w o r d", are read as one word.
         */
        fun words(text: String): List<List<String>> {
            val flat = marks.replace(Normalizer.normalize(Normalizer.normalize(text, Normalizer.Form.NFKC).lowercase(Locale.ROOT), Normalizer.Form.NFD), "")
            val tokens = mutableListOf<String>()
            val now = StringBuilder()
            fun end() { val t = now.toString().trimEnd('*', '!', '|', '+', '$', '@'); if (t.isNotEmpty()) tokens += t; now.clear() }
            for (raw in flat.codePoints()) {   // an emoji is two halves in Kotlin, and it ends a word
                val c = twins[raw] ?: raw
                if (Character.isLetter(c) || isNumber(c) || c == '@'.code || c == '$'.code) now.appendCodePoint(c)
                else if (c == '\''.code || c == '’'.code) continue
                else if (c < 128 && c.toChar() in "*!|+" && now.isNotEmpty()) now.append(c.toChar())   // may stand for a letter, if more follow
                else end()
            }
            end()
            val out = mutableListOf<List<String>>()
            var n = 0
            while (n < tokens.size) {
                var m = n
                while (m < tokens.size && tokens[m].length == 1 && (tokens[m] != "i" && tokens[m] != "a" || m > n || m + 1 < tokens.size && tokens[m + 1].length == 1)) m++
                if (m - n >= 3) { val word = tokens.subList(n, m).joinToString(""); out += forms(word) + if (word[0] in "ai") forms(word.drop(1)) else emptyList(); n = m } else { out += forms(tokens[n]); n++ }
            }
            return out
        }
        private fun forms(word: String): List<String> {
            val all = linkedSetOf(word)
            if (word.any { it in codes } && word.any { it.isLetter() }) all += word.map { codes[it] ?: it }.joinToString("")
            for (one in all.toList()) { all += squeezed(one, 2); all += squeezed(one, 1) }
            return all.toList()
        }
        /** Three or more of a letter in a row become one or two. */
        private fun squeezed(word: String, most: Int): String {
            val out = StringBuilder()
            var at = 0
            while (at < word.length) { var to = at; while (to < word.length && word[to] == word[at]) to++; repeat(if (to - at > 2) most else to - at) { out.append(word[at]) }; at = to }
            return out.toString()
        }
    }
}
