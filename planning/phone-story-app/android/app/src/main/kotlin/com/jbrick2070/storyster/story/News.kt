// News for the banks whose source is a feed: gets it, and takes the plain words out of the web page inside each item.
// Same rules as writer-test/ios/Feeds.swift.
package com.jbrick2070.storyster.story

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import org.w3c.dom.Element
import org.w3c.dom.Node
import java.net.HttpURLConnection
import java.net.URL
import java.text.BreakIterator
import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.util.Locale
import javax.xml.parsers.DocumentBuilderFactory

/** One real news item. `text` is as published; `fact` is one whole sentence of it, for the announcer. */
@Serializable data class News(val title: String, val text: String, val fact: String, val outlet: String, val date: String, val link: String) {
    val key get() = "$link $title"   // some feeds give every item the same link
    val words get() = listOf(title, text, fact, outlet).joinToString("\n")
    val allowed get() = Safety.shared.held(words) == null
}
@Serializable data class Feed(val name: String, val url: String, val keep: Boolean? = null, val skip: List<String>? = null)
@Serializable data class FeedList(val shapes: List<String> = emptyList(), val feeds: List<Feed>)

object Wire {
    private val sad = Regex("\\b(in memoriam|in memory of|remembering|obituary|tribute to|death of|dies|died|passed away|passes away|mourn\\w*)\\b", RegexOption.IGNORE_CASE)   // a real death is not made into a play
    private const val MOST = 12
    private const val WORDS = 1300
    private const val LIMIT = 8_000_000

    /** The newest items from every feed that answers, taking turns so no one feed fills the list. */
    suspend fun latest(feeds: List<Feed>): List<News> = coroutineScope {
        val lists = feeds.map { async { runCatching { fetch(it) }.getOrDefault(emptyList()) } }.awaitAll()
        (0 until (lists.maxOfOrNull { it.size } ?: 0)).flatMap { turn -> lists.mapNotNull { it.getOrNull(turn) } }.distinctBy { it.key }.take(MOST)
    }

    suspend fun fetch(feed: Feed): List<News> = withContext(Dispatchers.IO) {
        val url = URL(feed.url)
        if (url.protocol != "https") throw Trouble("That address does not work.")
        val line = url.openConnection() as HttpURLConnection
        try {
            line.connectTimeout = 15_000; line.readTimeout = 15_000; line.useCaches = false
            if (line.responseCode != 200) throw Trouble("That website did not send any news.")
            val data = line.inputStream.use { from ->   // readNBytes came with Android 13
                val all = java.io.ByteArrayOutputStream(); val block = ByteArray(1 shl 16)
                while (all.size() <= LIMIT) { val n = from.read(block); if (n < 0) break; all.write(block, 0, n) }
                all.toByteArray()
            }
            if (data.size > LIMIT) throw Trouble("That website did not send any news.")
            read(data, feed)
        } finally { line.disconnect() }
    }

    /** Reads RSS and Atom. */
    fun read(data: ByteArray, feed: Feed): List<News> {
        val factory = DocumentBuilderFactory.newInstance().apply { isNamespaceAware = false; isExpandEntityReferences = false }
        val root = factory.newDocumentBuilder().apply { setEntityResolver { _, _ -> org.xml.sax.InputSource(java.io.StringReader("")) } }.parse(data.inputStream()).documentElement
        val items = listOf("item", "entry").flatMap { tag -> root.getElementsByTagName(tag).let { l -> (0 until l.length).map { l.item(it) as Element } } }
        return items.mapNotNull { node ->
            val item = mutableMapOf<String, String>()
            for (child in node.kids()) {
                if (child.tagName.startsWith("media:") || child.tagName.startsWith("itunes:")) continue
                val tag = child.tagName.substringAfter(':')
                val words = child.inner()
                if (tag == "link" && child.hasAttribute("href")) { if (child.getAttribute("rel").let { it.isEmpty() || it == "alternate" }) item["link"] = child.getAttribute("href") }
                else if (words.isNotBlank() && tag !in item) item[tag] = words
            }
            val title = plain(item["title"] ?: "")
            val link = (item["link"] ?: "").trim()
            val summary = plain(item["description"] ?: item["summary"] ?: "")
            val page = item["encoded"] ?: item["content"] ?: item["description"] ?: item["summary"] ?: ""
            val parts = paragraphs(page)
            val body = if (parts.isEmpty()) plain(page) else parts.joinToString(" ")
            if (title.isEmpty() || !(link.startsWith("https://") || link.startsWith("http://")) || body.length < 80 || (feed.skip ?: emptyList()).any { title.contains(it, true) } || sad.containsMatchIn(title)) null
            else News(title, cutTo(body, WORDS), fact(listOf(summary) + parts.ifEmpty { listOf(body) }), feed.name, day(item["pubDate"] ?: item["published"] ?: item["updated"] ?: item["date"] ?: ""), link)
        }.filter { it.allowed }.distinctBy { it.key }
    }
    private fun Element.kids() = (0 until childNodes.length).mapNotNull { childNodes.item(it) as? Element }
    private fun Node.inner(): String = (0 until childNodes.length).joinToString("") { i -> childNodes.item(i).let { if (it is Element) "<${it.tagName}>${it.inner()}</${it.tagName}>" else it.nodeValue ?: "" } }

    private val short = Regex("(\\b\\p{L}|\\b(Dr|Mr|Mrs|Ms|St|Jr|Sr|Inc|Co|No|vs|Gen|Lt|Col|Sen|Rep|Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec))\\.$")
    private val us = Regex("\\b(we|our|you|your|i|just like)\\b")
    private val chatter = listOf("guest post", "appeared first on", "editor’s note", "advisory", "this entry", "this week", "blog", "written by", "posted this", "this post", "archive submissions", "click ")

    /** The first whole sentence that tells something, or "". */
    fun fact(texts: List<String>): String {
        for (text in texts) {
            var broken = false   // "the U.S." is not the end of a sentence, and what comes after it is not the start of one
            for (line in sentences(text)) {
                val lower = line.lowercase()
                val inside = broken
                broken = short.containsMatchIn(line)
                if (inside || broken || line.length !in 50..280) continue
                if ((line.first().isUpperCase() || line.first() in "“\"") && !us.containsMatchIn(lower) && line.last() in ".!" && '…' !in line && chatter.none { it in lower }) return line
            }
        }
        return ""
    }

    fun sentences(text: String): List<String> {
        val cut = BreakIterator.getSentenceInstance(Locale.US).apply { setText(text) }
        val out = mutableListOf<String>()
        var from = cut.first()
        var to = cut.next()
        while (to != BreakIterator.DONE) { text.substring(from, to).trim().let { if (it.isNotEmpty()) out += it }; from = to; to = cut.next() }
        return out
    }

    private fun cutTo(text: String, most: Int): String {
        if (text.length <= most) return text
        val short = text.take(most)
        return short.take(short.indexOfLast { it in ".!?" }.let { if (it < 0) most else it + 1 })
    }

    /** The page's own paragraphs. Menus, captions and buttons are not in <p>, or are short. */
    fun paragraphs(page: String) = Regex("<p\\b[^>]*>(.*?)</p>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE)).findAll(page).map { plain(it.groupValues[1]) }
        .filter { it.length > 60 && "appeared first on" !in it.lowercase() }.toList()

    /** Words without tags. Feeds often wrap a page twice, so what comes out is unwrapped once more. */
    fun plain(text: String): String {
        var out = text
        repeat(2) { out = unescaped(out.replace(Regex("(?is)<(script|style)\\b.*?</\\1>|<!--.*?-->"), " ").replace(Regex("<[A-Za-z/][^>]*>"), " ")) }
        return out.replace(Regex("\\s+"), " ").replace(Regex(" ([,.;:!?])"), "$1").trim()
    }

    private val marks = mapOf("amp" to "&", "lt" to "<", "gt" to ">", "quot" to "\"", "apos" to "'", "nbsp" to " ", "rsquo" to "’", "lsquo" to "‘", "rdquo" to "”", "ldquo" to "“", "mdash" to "—", "ndash" to "–", "hellip" to "…", "eacute" to "é", "copy" to "©", "deg" to "°")
    private fun unescaped(text: String) = Regex("&(#[xX][0-9a-fA-F]{1,6}|#\\d{1,7}|\\w{1,8});").replace(text) { m ->
        val name = m.groupValues[1]
        val code = if (name.startsWith("#x", true)) name.drop(2).toIntOrNull(16) else if (name.startsWith("#")) name.drop(1).toIntOrNull() else null
        marks[name] ?: code?.takeIf { Character.isValidCodePoint(it) }?.let { String(Character.toChars(it)) } ?: m.value
    }

    /** "Thu, 24 Dec 2026 10:00:00 +0000" or "2026-12-24T10:00:00Z", as the announcer says it. */
    fun day(text: String): String {
        val clean = text.trim()
        val date = runCatching { LocalDate.parse(clean.split(" ").filter { it.isNotEmpty() }.take(4).joinToString(" "), DateTimeFormatter.ofPattern("EEE, d MMM yyyy", Locale.US)) }.getOrNull()
            ?: runCatching { LocalDate.parse(clean.take(10)) }.getOrNull() ?: return ""
        return date.format(DateTimeFormatter.ofPattern("MMMM d, yyyy", Locale.US))
    }
}
