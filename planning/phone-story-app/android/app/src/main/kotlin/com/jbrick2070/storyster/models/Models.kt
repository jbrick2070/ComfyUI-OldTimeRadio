// Every AI in the app is a card in assets/models.json. A card names its engine; an engine does one job and nothing else.
// Adding a model whose engine exists needs a new card and no code.
package com.jbrick2070.storyster.models

import com.jbrick2070.storyster.sound.Take
import com.jbrick2070.storyster.story.Judge
import com.jbrick2070.storyster.story.KokoroVoice
import com.jbrick2070.storyster.story.json
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import java.io.File
import java.nio.ByteBuffer

@Serializable data class ModelFile(val path: String, val bytes: Long, val sha256: String)
@Suppress("EnumEntryName") @Serializable enum class ModelJob { writer, voice, painter, lips, depth, band, guard }

/** address: one exact version, so it can never change under us; "" when the model comes inside the app. extra: room it makes for itself later. */
@Serializable data class ModelCard(
    val id: String, val engine: String, val name: String, val maker: String, val job: ModelJob, val does: String, val story: String,
    val license: String, val page: String, val memory: Long = 0, val extra: Long = 0, val address: String = "", val files: List<ModelFile> = emptyList()) {
    val builtIn get() = address.isEmpty()
    val bytes get() = files.sumOf { it.bytes }
}
@Serializable private data class CardList(val models: List<ModelCard>)

/** Something that takes a lot of memory while it is open. `close` is always called, also after a cancel, and waits until the work has stopped. */
interface Engine {
    suspend fun open()
    suspend fun close()
}

/** Writes, and answers questions about what was written. Every request starts fresh, so nothing said before can leak into the next act. `heard` gets the whole reply so far; false stops it there. */
interface WriterEngine : Engine, Judge { suspend fun reply(rules: String, request: String, heard: (String) -> Boolean): String }

/** Speaks one line at 24 kHz. */
interface VoiceEngine : Engine { suspend fun record(text: String, voice: KokoroVoice): Take }

/** Draws one small sprite as ARGB dots, `size` on a side. */
interface PainterEngine : Engine { val size: Int; suspend fun paint(words: String, seed: Long): IntArray }

/** Looks at a square picture of ARGB dots and says how likely it is that it shows nudity, 0 to 1. */
interface GuardEngine : Engine { suspend fun chance(dots: IntArray): Float }

/** Says how far a mouth is open for one line at 24 kHz, 0 to 1, 30 times a second. */
interface LipsEngine : Engine { suspend fun mouths(voice: FloatArray): FloatArray }

/** Where a model's files are: a folder on the phone, or inside the app. */
interface ModelPlace {
    fun file(name: String): File                 // only for models that were downloaded
    val scratch: File                            // where an engine may keep what it works out once; goes away with the model
    fun map(name: String): ByteBuffer            // read straight from storage, not copied into memory
    fun text(name: String): Sequence<String>
}

/** The cards, and the engines that can run them. A card with an engine nobody knows is left out and named in `faults`; the rest still work. */
class Models(text: String, private val engines: Map<String, (ModelCard, ModelPlace) -> Engine>) {
    val all: List<ModelCard>
    val faults: List<String>
    init {
        val cards = json.decodeFromString<CardList>(text).models
        val bad = mutableListOf<String>()
        all = cards.filterIndexed { i, card ->
            val why = when {
                card.engine !in engines -> "nothing here can run ${card.engine}"
                cards.take(i).any { it.id == card.id } -> "there are two"
                !card.builtIn && (card.files.isEmpty() || !card.address.startsWith("https://") || card.files.any { it.sha256.length != 64 || it.bytes <= 0 || ".." in it.path }) -> "its files are not named fully"
                else -> null
            }
            why?.let { bad += "${card.id}: $it" }
            why == null
        }
        faults = bad
    }
    fun first(job: ModelJob, ready: (ModelCard) -> Boolean = { true }) = all.firstOrNull { it.job == job && ready(it) }
    fun engine(card: ModelCard, place: ModelPlace) = engines.getValue(card.engine)(card, place)
}

/** Lends out the phone's memory: one engine at a time. The next one opens only after the last one is really gone. */
class Stage {
    private val turn = Mutex()
    suspend fun <E : Engine, R> use(engine: E, work: suspend (E) -> R): R = turn.withLock {
        try { engine.open(); work(engine) } finally { withContext(NonCancellable) { engine.close() } }
    }
}
