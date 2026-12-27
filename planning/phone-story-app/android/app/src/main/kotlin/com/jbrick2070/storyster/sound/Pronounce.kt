// Turns English text into Kokoro's sound symbols: a word list first, then word endings, then joined words, then a guess
// from the spelling. The same steps as writer-test/ios/Pronounce.swift, so both phones say a line the same way.
package com.jbrick2070.storyster.sound

import com.jbrick2070.storyster.story.Wire
import java.text.Normalizer

/** `extra` is our own list, banks/shared/say.json: names and old words, in American sounds. */
class Pronounce(lexicon: Sequence<String>, private val british: Boolean, extra: Map<String, String> = emptyMap()) {
    enum class Source { List, Ending, Joined, Letters, Guess }
    private val list = HashMap<String, String>(180_000).also { all ->
        for (line in lexicon) {   // one word per line, followed by its sounds with spaces between them
            val gap = line.indexOf(' ')
            if (gap > 0) all.putIfAbsent(line.substring(0, gap), line.substring(gap).replace(" ", ""))
        }
        for ((word, sounds) in extra) all[word] = if (british) inBritish(sounds) else sounds
    }

    /** The sounds for one word, and where they came from. */
    fun word(original: String): Pair<String, Source> {
        val whole = original.lowercase().replace("’", "'")
        val w = whole.trim('\'')
        if (whole != w && original != original.uppercase()) list[whole]?.let { return it to Source.List }   // 'tis, and o' in "o' the clock"; a closing quote after I is not i'
        list[w]?.let { return it to Source.List }
        ending(w)?.let { return it to Source.Ending }
        if (w.endsWith("'s")) return word(original.dropLast(2)).let { plusS(it.first) to it.second }
        if (original.length in 2..3 && original == original.uppercase() && original.all { it.isLetter() }) return w.mapNotNull { letterNames[it] }.joinToString("") to Source.Letters
        joined(w)?.let { return it to Source.Joined }
        if (w.length > 3 && w.endsWith("es")) return plusS(guess(w.dropLast(1))) to Source.Guess   // Ives
        return guess(w) to Source.Guess
    }

    private fun plusS(s: String): String {
        val last = s.lastOrNull() ?: return s
        return s + if (last in "ptkfθ") "s" else if (last in "szʃʒʧʤ") (if (british) "ɪz" else "ᵻz") else "z"
    }

    /** British voices drop the r of "dare", and say it again before a vowel: daring, darest. */
    private fun linked(s: String, stem: String) = if (british && stem.endsWith("r") && !s.endsWith("ɹ")) s + "ɹ" else s

    /** Builds plurals, possessives, -ed and -ing from a word that is in the list. */
    private fun ending(w: String): String? {
        fun known(stems: List<String>) = stems.filter { it.length > 1 }.firstNotNullOfOrNull { list[it] }
        fun cut(k: Int, add: String = "") = w.dropLast(k) + add
        val n = w.length
        if (w.endsWith("s'")) (list[cut(1)] ?: ending(cut(1)))?.let { return it }
        if (w.endsWith("'s")) (list[cut(2)] ?: ending(cut(2)))?.let { return plusS(it) }
        if (n > 3 && w.endsWith("s") && !w.endsWith("ss")) {
            val stems = listOf(cut(1)) + if (w.endsWith("ies")) listOf(cut(3, "y")) else if (w.endsWith("es")) listOf(cut(2)) else emptyList()
            known(stems)?.let { return plusS(it) }
        }
        fun doubled(k: Int) = cut(k).let { if (it.length > 2 && it[it.length - 1] == it[it.length - 2]) listOf(it.dropLast(1)) else emptyList() }
        if (n > 4 && w.endsWith("ed")) {
            val s = known(listOf(cut(1), cut(2)) + doubled(2) + if (w.endsWith("ied")) listOf(cut(3, "y")) else emptyList())
            if (!s.isNullOrEmpty()) return s + if (s.last() in "td") (if (british) "ɪd" else "ᵻd") else if (s.last() in "pkfθʃsʧ") "t" else "d"
        }
        if (n > 5 && w.endsWith("ing")) {
            // "hoping" is hope, but "singing" is sing: one vowel then one consonant means a dropped e.
            val stem = cut(3)
            val v = "aeiou"
            val dropped = stem.length > 2 && stem[stem.length - 1] !in v && stem[stem.length - 2] in v && stem[stem.length - 3] !in v
            known(if (dropped) listOf(cut(3, "e"), cut(3)) else listOf(cut(3)) + doubled(3) + cut(3, "e"))?.let { return linked(it, stem) + "ɪŋ" }
        }
        if (n > 5 && w.endsWith("ly")) known(listOf(cut(2)))?.let { return it + "li" }
        // How Shakespeare's people talk: seem'd, fall'n, think'st, makest, singeth, shouldst, is't.
        if (n > 3 && (w.endsWith("'d") || w.endsWith("'n"))) return cut(2, "e" + w.takeLast(1)).let { list[it] ?: ending(it) }
        for ((tail, sounds) in listOf("'st" to "st", "est" to if (british) "ɪst" else "əst", "eth" to if (british) "ɪθ" else "əθ")) if (n > 4 && w.endsWith(tail)) {
            val stem = cut(3)
            val v = "aeiou"
            val dropped = stem.length > 1 && (stem.last() in v || (stem.length > 2 && stem[stem.length - 2] in v && stem[stem.length - 3] !in v))
            (known(if (dropped) listOf(cut(3, "e"), stem) else listOf(stem) + doubled(3) + cut(3, "e")) ?: ending(stem))?.let { return (if (sounds == "st") it else linked(it, stem)) + sounds }
        }
        if (n > 5 && (w.endsWith("dst") || w.endsWith("tst"))) (list[cut(2)] ?: ending(cut(2)))?.let { return it + "st" }
        if (w.endsWith("'t")) list[cut(2)]?.let { return (if (it.endsWith("z")) it.dropLast(1) + "s" else it) + "t" }
        return null
    }

    /** "Airshare" becomes "air" and "share". */
    private fun joined(w: String): String? {
        if (w.length < 6) return null
        for (k in 3..w.length - 3) {
            val a = list[w.take(k)] ?: continue
            val b = list[w.drop(k)] ?: ending(w.drop(k)) ?: continue
            return a + b.replace("ˈ", "ˌ")
        }
        return null
    }

    /** A reading from spelling alone, for names nobody has listed. */
    private fun guess(w: String): String {
        val c = Normalizer.normalize(w.filter { it.isLetter() }, Normalizer.Form.NFD).filter { it.isLetter() }
        val parts = mutableListOf<String>()
        var i = 0
        fun vowel(k: Int) = k < c.length && c[k] in "aeiouy"
        while (i < c.length) {
            val ch = c[i]
            if (ch == 'e' && i == c.length - 1 && parts.any { it.first() in vowelSounds }) break   // silent final e
            if (ch == 'y' && i == 0) { parts += "j"; i++; continue }
            // A vowel, one consonant, then another vowel usually makes the first one long.
            val hit = spelled.firstOrNull { c.startsWith(it.first, i) && !(it.first.length == 2 && it.first.endsWith("r") && vowel(i + 2)) }
            val s = short[ch]
            if (hit != null) { parts += hit.second; i += hit.first.length }
            else if (s != null) {
                parts += if (i == c.length - 1) last[ch] ?: s
                    else if (ch == 'a' && i + 3 == c.length && !vowel(i + 1) && c[i + 2] in "aio") "ɑ"   // Mara
                    else if (!vowel(i + 1) && vowel(i + 2)) long[ch] ?: s else s
                i++
            } else i++
        }
        // Stress the first vowel, or the one before a final open vowel in longer names.
        val vowels = parts.indices.filter { parts[it].first() in vowelSounds }
        if (vowels.isEmpty()) return w.mapNotNull { letterNames[it] }.joinToString("")
        val stressed = if (vowels.size > 2 && vowels.last() == parts.size - 1) vowels[vowels.size - 2] else vowels[0]
        parts[stressed] = "ˈ" + parts[stressed]
        return parts.joinToString("").let { if (british) inBritish(it) else it }
    }

    /** A whole line as sound symbols, keeping its punctuation. `report` hears about each word not in the list. */
    fun line(text: String, report: (String, String, Source) -> Unit = { _, _, _ -> }): String {
        var clean = sayNumbers(text.replace("’", "'")).replace(Regex("(\\w)-(\\w)"), "$1 $2")
        for ((from, to) in listOf("..." to "…", "--" to "—", " - " to "—", "–" to "—", "&" to " and ", "%" to " percent", "/" to " ")) clean = clean.replace(from, to)
        clean = clean.replace(Regex("(\\p{Lu}\\p{L}+ )St\\."), "$1street")   // Baker St., but St. Mary
        for ((from, to) in listOf("Mr." to "mister", "Mrs." to "missus", "Ms." to "miz", "Dr." to "doctor", "St." to "saint")) clean = clean.replace(from, to)
        val pieces = Regex("[\\p{L}']+|[;:,.!?—…\"“”() ]").findAll(clean).map { it.value }.toList()
        val out = StringBuilder()
        for ((i, piece) in pieces.withIndex()) {
            if (piece.none { it.isLetter() }) { if (piece != "'") out.append(piece); continue }
            var (sounds, source) = word(piece)
            val next = pieces.drop(i + 1).firstOrNull { it != " " }?.takeIf { p -> p.any { it.isLetter() } }?.let { word(it).first }
            val beforeVowel = next?.firstOrNull { it != 'ˈ' && it != 'ˌ' }?.let { it in vowelSounds } ?: false
            when (piece.lowercase()) {
                "a" -> if (piece == "a" || next != null) sounds = "ɐ"   // but "Plan A."
                "the" -> sounds = if (beforeVowel) "ði" else "ðə"
                "to" -> if (next != null) sounds = if (beforeVowel) "tʊ" else "tə"
            }
            if (source != Source.List) report(piece, sounds, source)
            out.append(sounds)
        }
        return out.toString().trim()
    }

    companion object {
        private val letterNames = mapOf('a' to "ˈA", 'b' to "bˈi", 'c' to "sˈi", 'd' to "dˈi", 'e' to "ˈi", 'f' to "ˈɛf", 'g' to "ʤˈi", 'h' to "ˈAʧ", 'i' to "ˈI", 'j' to "ʤˈA",
            'k' to "kˈA", 'l' to "ˈɛl", 'm' to "ˈɛm", 'n' to "ˈɛn", 'o' to "ˈO", 'p' to "pˈi", 'q' to "kjˈu", 'r' to "ˈɑɹ", 's' to "ˈɛs", 't' to "tˈi",
            'u' to "jˈu", 'v' to "vˈi", 'w' to "dˈʌbᵊlju", 'x' to "ˈɛks", 'y' to "wˈI", 'z' to "zˈi")
        private val spelled = ("tion ʃən sion ʒən igh I air ɛɹ tch ʧ sch sk dge ʤ eau O ch ʧ sh ʃ th θ ph f gh ɡ wh w wr ɹ kn n ck k ng ŋ qu kw " +
            "ee i ea i oo u ou W ow O ai A ay A ei A ey i ie i oa O oi Y oy Y au ɔ aw ɔ ew u ue u ar ɑɹ er əɹ ir əɹ or ɔɹ ur əɹ " +
            "bb b dd d ff f gg ɡ ll l mm m nn n pp p rr ɹ ss s tt t zz z cc k ce s ci sɪ cy si ge ʤ " +
            "b b c k d d f f g ɡ h h j ʤ k k l l m m n n p p q k r ɹ s s t t v v w w x ks z z").split(" ").chunked(2).map { it[0] to it[1] }
        private val short = mapOf('a' to "æ", 'e' to "ɛ", 'i' to "ɪ", 'o' to "ɑ", 'u' to "ʌ", 'y' to "ɪ")
        private val long = mapOf('a' to "A", 'e' to "i", 'i' to "I", 'o' to "O", 'u' to "u", 'y' to "I")
        private val last = mapOf('a' to "ə", 'i' to "i", 'o' to "O", 'u' to "u", 'y' to "i")
        private const val vowelSounds = "AIOQWYaæɑɒɔəɛɜɪiuʊʌɐᵻ"

        /** Turns the American symbols used by `guess` into the British ones. */
        private fun inBritish(s: String) = buildString {
            for ((i, ch) in s.withIndex()) {
                val next = s.drop(i + 1).firstOrNull { it != 'ˈ' && it != 'ˌ' }
                when {
                    ch == 'O' -> append("Q")
                    ch == 'æ' -> append("a")
                    ch == 'ɑ' && next != 'ɹ' -> append("ɒ")
                    ch in "ɑɔiu" -> append("${ch}ː")
                    ch == 'ɛ' && next == 'ɹ' -> append("ɛː")
                    ch == 'ɹ' && i > 0 && (next == null || next !in vowelSounds) -> {}   // "Clare" has no r at the end
                    else -> append(ch)
                }
            }
        }

        private val ones = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(" ")
        private val tens = "x x twenty thirty forty fifty sixty seventy eighty ninety".split(" ")
        fun spell(n: Long): String = when {
            n < 20 -> ones[n.toInt()]
            n < 100 -> tens[(n / 10).toInt()] + if (n % 10 > 0) "-" + ones[(n % 10).toInt()] else ""
            n < 1000 -> ones[(n / 100).toInt()] + " hundred" + if (n % 100 > 0) " " + spell(n % 100) else ""
            else -> listOf(1_000_000_000_000L to "trillion", 1_000_000_000L to "billion", 1_000_000L to "million", 1000L to "thousand").first { n >= it.first }.let { (size, name) -> spell(n / size) + " " + name + if (n % size > 0) " " + spell(n % size) else "" }
        }
        private fun say(digits: String): String = digits.filter { it.isDigit() }.toLongOrNull()?.takeIf { it < 1_000_000_000_000_000 }?.let(::spell) ?: digits.filter { it.isDigit() }.map { ones[it - '0'] }.joinToString(" ")
        private fun ordinal(digits: String): String {
            val words = say(digits)
            val cut = words.lastIndexOfAny(charArrayOf(' ', '-')) + 1
            val end = words.substring(cut)
            val odd = mapOf("one" to "first", "two" to "second", "three" to "third", "five" to "fifth", "eight" to "eighth", "nine" to "ninth", "twelve" to "twelfth")
            return words.substring(0, cut) + (odd[end] ?: if (end.endsWith("y")) end.dropLast(1) + "ieth" else end + "th")
        }

        /** Writes out numbers the way people say them: years, times, money, decimals, "1st". */
        fun sayNumbers(text: String): String {
            fun String.swap(rule: String, with: (List<String>) -> String) = Regex(rule).replace(this) { with(it.groupValues) }
            // "$5 million" is five million dollars, "$1.50" is one dollar and fifty cents.
            return text.swap("\\$(\\d[\\d,]*(?:\\.\\d+)?) (hundred|thousand|million|billion|trillion)\\b") { "${it[1]} ${it[2]} dollars" }
                .swap("\\$(\\d[\\d,]*(?:\\.\\d+)?)([kKmM])\\b") { "${it[1]} ${if (it[2].lowercase() == "k") "thousand" else "million"} dollars" }
                .swap("\\$(\\d[\\d,]*\\.(?:\\d|\\d{3,}))(?!\\d)") { "${it[1]} dollars" }
                .swap("\\$(\\d[\\d,]*)\\.(\\d\\d)(?!\\d)") { (_, whole, part) ->
                    val dollars = "$whole dollar${if (whole == "1") "" else "s"}"
                    val cents = "${say(part)} cent${if (part == "01") "" else "s"}"
                    if (part == "00") dollars else if (whole == "0") cents else "$dollars and $cents"
                }
                .swap("\\b(\\d\\d)?(\\d)0s\\b") { (_, first, ten) ->   // the 1980s, the 80s
                    val century = if (first.isEmpty()) "" else say(first) + " "
                    val word = say(ten + "0")
                    if (ten == "0") (if (first == "20") "two thousands" else century + "hundreds") else century + if (word.endsWith("y")) word.dropLast(1) + "ies" else word + "s"
                }
                .swap("\\$(\\d[\\d,]*\\d|\\d)(?!\\.?\\d)") { "${it[1]} dollar${if (it[1] == "1") "" else "s"}" }
                .swap("\\b(\\d{1,2}):(\\d)(\\d)\\b") { (_, hour, ten, one) -> say(hour) + " " + if (ten == "0") (if (one == "0") "o'clock" else "oh " + say(one)) else say(ten + one) }
                .swap("\\b(\\d+)(?:st|nd|rd|th)\\b") { ordinal(it[1]) }
                .swap("(\\d+)\\.(\\d+)") { m -> say(m[1]) + " point " + m[2].map { say(it.toString()) }.joinToString(" ") }
                .swap("\\d{1,3}(?:,\\d{3})+") { say(it[0]) }
                .swap("\\b1[1-9]\\d\\d\\b") { m ->   // a year, or said like one
                    val rest = m[0].takeLast(2)
                    say(m[0].take(2)) + " " + if (rest == "00") "hundred" else if (rest.startsWith("0")) "oh " + say(rest.takeLast(1)) else say(rest)
                }
                .swap("\\b0\\d+\\b") { m -> m[0].map { if (it == '0') "oh" else say(it.toString()) }.joinToString(" ") }   // 007
                .swap("\\d+") { say(it[0]) }
        }
    }
}

/** Cuts long writing into pieces short enough for Kokoro to say in one breath. */
object Reading {
    fun pieces(text: String, limit: Int = 220): List<String> {
        val out = mutableListOf<String>()
        for (sentence in Wire.sentences(text)) {
            var rest = sentence.split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ")
            if (out.lastOrNull()?.substringAfterLast(' ') in setOf("Dr.", "Mr.", "Mrs.", "Ms.", "St.")) rest = out.removeAt(out.size - 1) + " " + rest   // not the end of a sentence
            while (rest.length > limit) {
                val room = rest.take(limit)
                // After a comma if there is one in the second half, or else between words.
                val comma = room.indices.lastOrNull { room[it] in ",;:" && rest.getOrNull(it + 1) == ' ' } ?: -1   // not the one in 1,250
                val cut = if (comma > limit / 2) comma + 1 else room.lastIndexOf(' ').let { if (it > 0) it else limit }
                out += rest.take(cut).trim()
                rest = rest.drop(cut).trim()
            }
            if (rest.any { it.isLetterOrDigit() }) out += rest
        }
        return out
    }
}
