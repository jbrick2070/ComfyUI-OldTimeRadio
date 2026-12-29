// Where stories come from. Each bank is a row in banks/banks.json naming a source, which gets the material, and a writer,
// which turns it into a script. Same data and rules as the iPhone (writer-test/ios/Banks.swift).
package com.jbrick2070.storyster.story

import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.decodeFromJsonElement
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File

/** Something to tell the person, already in plain words. */
open class Trouble(val words: String) : Exception(words)

@Suppress("EnumEntryName") @Serializable enum class Source { typed, dealt, library, plays, feed }
@Suppress("EnumEntryName") @Serializable enum class Hand { drama, verbatim }

@Serializable data class Bank(
    val id: String, val name: String, val line: String, val icon: String, val source: Source, val writer: Hand,
    val makes: Set<String>, val prompt: String, val credit: String, val rules: String? = null) {
    val usesAI get() = writer != Hand.verbatim
}

/** Something a source offers to start from: an idea, a card, a story or a scene. */
data class Offer(val id: String, val title: String, val line: String)

sealed interface Material {
    data class Idea(val text: String) : Material
    data class Tale(val story: Story) : Material
    data class Passage(val play: Play, val run: Int) : Material
    data class Real(val news: News, val shape: String) : Material

    /** Everything in it, for the safety rules. A play is always one of ours. */
    val words get() = when (this) { is Idea -> text; is Tale -> story.words; is Real -> news.words; is Passage -> "" }
}

/** A classic, cut into scenes once on a computer, or a script someone wrote. bridge: what happened since the last scene. */
@Serializable data class StoryScene(val place: String, val picture: String = "", val `object`: String = "", val bridge: String = "", val text: String = "", val rows: List<ScriptRow>)
@Serializable data class Story(val id: String, val title: String, val author: String, val year: String, val logline: String, val music: String, val cast: List<CastMember>, val scenes: List<StoryScene>, val own: Boolean? = null) {
    val words get() = (listOf(title, author, logline) + cast.flatMap { listOf(it.name, it.card, it.look ?: "") } + scenes.flatMap { s -> listOf(s.place, s.picture, s.`object`, s.bridge) + s.rows.flatMap { listOf(it.speaker, it.text) } }).filter { it.isNotEmpty() }.joinToString("\n")
}
@Serializable data class Speech(val who: String, val lines: List<String>)
@Serializable data class Play(val id: String, val title: String, val where: String, val place: String, val picture: String, val `object`: String, val music: String, val announce: String, val cast: List<CastMember>, val speeches: List<Speech>, val runs: List<List<Int>>)
@Serializable private data class StoryIdea(val id: String, val idea: String)
@Serializable private data class Deck(val who: List<String>, val does: List<String>, val what: List<String>, val where: List<String>)

/** `built` reads a file that comes with the app; `own` is where added banks live; `cache` keeps the latest news. */
class Banks(private val built: (String) -> String, private val own: File? = null, private val cache: File? = null) {
    val all: List<Bank>
    val faults: List<String>   // banks that could not be used, and why; the rest still work

    init {
        val good = mutableListOf<Bank>()
        val bad = mutableListOf<String>()
        val rows: List<Pair<String, () -> JsonElement>> = try {
            json.parseToJsonElement(built("banks.json")).jsonObject.getValue("banks").jsonArray.map { row -> (row.jsonObject["id"]?.jsonPrimitive?.content ?: "a bank with no id") to { row } }
        } catch (e: Exception) { bad += "banks.json could not be read"; emptyList() }
        val mine = own?.listFiles()?.filter { File(it, "bank.json").exists() }?.sortedBy { File(it, "bank.json").lastModified() } ?: emptyList()
        for ((id, row) in rows + mine.map { it.name to { json.parseToJsonElement(File(it, "bank.json").readText()) } }) {
            try {
                val bank = json.decodeFromJsonElement<Bank>(row()).copy(id = id).let { b ->   // the folder is the name an added one is found by
                    if (!isOwn(b)) b else b.copy(name = if (Safety.shared.held(b.name) == null) b.name else "Held back", credit = if (Safety.shared.held(b.credit) == null) b.credit else "")   // it can still be deleted
                }
                if (good.any { it.id == bank.id }) throw Trouble("there are two")
                if (bank.usesAI && rules(bank)["plan"] == null) throw Trouble("it has no plan rules")
                if (bank.source != Source.typed && !isOwn(bank) && offers(bank).isEmpty()) throw Trouble("it has nothing to offer")
                good += bank
            } catch (e: Exception) { bad += "$id: ${e.message}" }
        }
        all = good; faults = bad
    }

    fun bank(id: String) = all.firstOrNull { it.id == id }
    fun isOwn(bank: Bank) = bank.id.startsWith("own_")
    /** The classics and Shakespeare that come with the app, performed as their authors wrote them. Everything else goes through the safety rules. */
    fun famous(bank: Bank?) = bank != null && !isOwn(bank) && !bank.usesAI
    private fun read(path: String) = if (path.startsWith("own_") && own != null) File(own, path).readText() else built(path)

    /** A bank's instructions for the AI, each under its own name. The form of a plan, and how an act is written, are shared. */
    fun rules(bank: Bank): Map<String, String> {
        val common = shared()
        val mine = sheet(bank.rules ?: bank.id)
        val out = (common + mine).toMutableMap()
        if (mine["plan"] != null && common["form"] != null) out["plan"] = mine["plan"] + "\n" + common["form"]
        return out
    }
    fun shared() = sheet("shared")
    private fun sheet(id: String) = json.decodeFromString<Map<String, List<String>>>(read("$id/rules.json")).mapValues { it.value.joinToString("\n") }

    /** The latest news this phone has for a bank, or what came with it. */
    fun news(bank: Bank): List<News> {
        cache?.let { File(it, "${bank.id}.json") }?.takeIf { it.exists() }?.let { file ->
            runCatching { json.decodeFromString<List<News>>(file.readText()) }.getOrNull()?.filter { it.allowed }?.takeIf { it.isNotEmpty() }?.let { return it }
        }
        return saved(bank)
    }
    private fun saved(bank: Bank) = json.decodeFromString<List<News>>(read("${bank.id}/saved.json")).filter { it.allowed }
    fun feeds(bank: Bank): FeedList = json.decodeFromString(read("${bank.id}/feeds.json"))
    /** Keeps today's news. */
    fun keep(bank: Bank, items: List<News>) {
        val home = cache ?: return
        home.mkdirs()
        val part = File(home, "${bank.id}.part")
        part.writeText(json.encodeToString(ListSerializer(News.serializer()), items))
        part.renameTo(File(home, "${bank.id}.json"))
    }
    /** One's own ideas or script as they were written, also what the rules hold back now, so changing the rest loses nothing. */
    fun written(bank: Bank): Pair<List<String>, Story?> = when {
        !isOwn(bank) -> emptyList<String>() to null
        bank.source == Source.typed -> json.decodeFromString<List<StoryIdea>>(read("${bank.id}/ideas.json")).map { it.idea } to null
        bank.source == Source.library -> emptyList<String>() to json.decodeFromString<List<Story>>(read("${bank.id}/stories.json")).firstOrNull()
        else -> emptyList<String>() to null
    }
    fun stories(bank: Bank): List<Story> = json.decodeFromString<List<Story>>(read("${bank.id}/stories.json")).filter { !isOwn(bank) || Safety.shared.held(it.words) == null }
    private fun plays(bank: Bank): List<Play> = json.decodeFromString(read("${bank.id}/plays.json"))
    private fun ideas(bank: Bank): List<StoryIdea> = json.decodeFromString<List<StoryIdea>>(read("${bank.id}/ideas.json")).filter { !isOwn(bank) || Safety.shared.held(it.idea) == null }

    /** What there is to choose from. Cards are dealt fresh each time. */
    fun offers(bank: Bank): List<Offer> = when (bank.source) {
        Source.typed -> ideas(bank).map { Offer(it.id, it.idea, "") }
        Source.library -> stories(bank).map { Offer(it.id, it.title, if (it.own == true) it.author else "${it.author}, ${it.year}. ${it.logline}") }
        Source.feed -> news(bank).map { Offer(it.key, it.title, listOf(it.outlet.replaceFirstChar(Char::uppercase), it.date).filter(String::isNotEmpty).joinToString(", ")) }
        Source.plays -> plays(bank).map { Offer(it.id, it.title, "${it.where}. ${it.announce}") }
        Source.dealt -> {
            val deck = json.decodeFromString<Deck>(read("${bank.id}/deck.json"))
            val hands = listOf(deck.who, deck.does, deck.what, deck.where).map { it.shuffled() }
            (0 until 3).filter { n -> hands.all { it.size > n } }.map { n ->
                Offer(hands.joinToString("|") { it[n] }, "${hands[0][n]} ${hands[1][n]} ${hands[2][n]}.".replaceFirstChar(Char::uppercase), "The place: ${hands[3][n]}.")
            }
        }
    }

    /** The material behind a choice: an offer's id, or the words someone typed. `run` picks a play's passage; null is luck. */
    fun material(bank: Bank, choice: String, run: Int? = null): Material = when (bank.source) {
        Source.typed -> {
            val idea = ideas(bank).firstOrNull { it.id == choice }?.idea ?: choice
            Safety.shared.check(idea)
            Material.Idea(idea)
        }
        Source.dealt -> {
            val card = choice.split("|")
            if (card.size != 4) throw Trouble("That card is not in the deck.")
            Material.Idea("The person: ${card[0]}. What they do: this person ${card[1]} ${card[2]}. The place: ${card[3]}.")
        }
        Source.library -> Material.Tale(stories(bank).firstOrNull { it.id == choice } ?: throw Trouble("That story is not on this phone."))
        Source.feed -> {   // the list may have been replaced by newer news since it was shown
            val item = (news(bank) + saved(bank)).firstOrNull { it.key == choice || it.link == choice } ?: throw Trouble("That headline is gone. Pick another.")
            Material.Real(item, feeds(bank).shapes.randomOrNull() ?: "")
        }
        Source.plays -> {
            val play = plays(bank).firstOrNull { it.id == choice } ?: throw Trouble("That scene is not on this phone.")
            Material.Passage(play, run ?: play.runs.indices.random())
        }
    }
}
