// Where the app starts, and the few things there is only one of.
package com.jbrick2070.storyster

import android.app.Application
import android.content.SharedPreferences
import android.graphics.BitmapFactory
import android.util.Log
import androidx.compose.runtime.mutableStateOf
import com.jbrick2070.storyster.look.LipSync
import com.jbrick2070.storyster.look.PictureGuard
import com.jbrick2070.storyster.look.PixelPainter
import com.jbrick2070.storyster.models.GemmaWriter
import com.jbrick2070.storyster.models.GuardEngine
import com.jbrick2070.storyster.models.ModelCard
import com.jbrick2070.storyster.models.ModelJob
import com.jbrick2070.storyster.models.ModelStore
import com.jbrick2070.storyster.models.Models
import com.jbrick2070.storyster.models.Stage
import com.jbrick2070.storyster.models.WriterEngine
import com.jbrick2070.storyster.share.Reports
import com.jbrick2070.storyster.sound.KokoroVoices
import com.jbrick2070.storyster.story.Banks
import com.jbrick2070.storyster.story.Judge
import com.jbrick2070.storyster.story.OwnBanks
import com.jbrick2070.storyster.story.Safety
import com.jbrick2070.storyster.story.Shelf
import com.jbrick2070.storyster.story.Show
import com.jbrick2070.storyster.story.Studio
import com.jbrick2070.storyster.ui.Nav
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import com.jbrick2070.storyster.story.json

class App : Application() {
    override fun onCreate() { super.onCreate(); Safety.shared = Safety(text("banks/shared/safety.json")) }   // first of all: nothing is made or shown without the rules
    val stage = Stage()
    val store by lazy { ModelStore(this) }
    val models by lazy {
        Models(text("models.json"), mapOf("litertlm" to { card, place -> GemmaWriter(card, place) }, "kokoro" to { _, place -> KokoroVoices(place, extra = json.decodeFromString(text("banks/shared/say.json"))) }, "minipixel" to { _, place -> PixelPainter(place) }, "guard" to { _, place -> PictureGuard(place) }, "lipsync2d" to { _, place -> LipSync(place) }))
            .also { store.look(it.all); if (it.faults.isNotEmpty()) Log.w("Storyster", "MODELS_LEFT_OUT ${it.faults}") }
    }
    val own by lazy { OwnBanks(File(filesDir, "banks")) }
    private fun read() = Banks({ text("banks/$it") }, File(filesDir, "banks"), File(cacheDir, "news"))
    private val shelfOfBanks by lazy { mutableStateOf(read()) }
    val banks get() = shelfOfBanks.value
    fun reload() { shelfOfBanks.value = read() }
    val shelf by lazy { Shelf(File(filesDir, "shelf"), { banks.famous(banks.bank(it.script.bank)) }, { show -> File(cacheDir, "share").listFiles()?.filter { it.name.startsWith(show.id) }?.forEach { it.deleteRecursively() } }) { models.first(ModelJob.writer) { store.ready(it) } != null } }
    val studio by lazy { Studio(this) }
    val reports by lazy { Reports(File(filesDir, "reports.json")) }
    val nav = Nav()
    val choices: SharedPreferences by lazy { getSharedPreferences("choices", MODE_PRIVATE) }

    // A download goes on while other pages are open.
    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val coming = mutableMapOf<String, Job>()
    fun fetch(card: ModelCard, anyNetwork: Boolean) { if (coming[card.id]?.isActive != true) coming[card.id] = scope.launch { store.download(card, anyNetwork) } }
    fun stopFetching(card: ModelCard) { coming[card.id]?.cancel() }

    private var rechecking: Job? = null
    /** Shows made with older safety rules stay off the shelf until they were looked at again. A new show goes first. */
    fun recheck() {
        if (rechecking?.isActive == true || shelf.checking.isEmpty()) return
        rechecking = scope.launch {
            try {
                val eye = models.first(ModelJob.guard)!!
                val writer = models.first(ModelJob.writer) { store.ready(it) }
                suspend fun look(show: Show, judge: Judge?) = shelf.check(show, judge) { file ->
                    val guard = models.engine(eye, store.place(eye)) as GuardEngine
                    try { guard.open(); withContext(Dispatchers.IO) { BitmapFactory.decodeFile(file.path, BitmapFactory.Options().apply { inScaled = false }) }?.let { b -> guard.chance(IntArray(b.width * b.height).also { b.getPixels(it, 0, b.width, 0, 0, b.width, b.height) }) < PictureGuard.MOST } ?: false }
                    finally { withContext(NonCancellable) { guard.close() } }
                }
                val later = mutableSetOf<String>()   // could not be looked at now, so they wait for the next time
                suspend fun tried(show: Show, judge: Judge?) { try { look(show, judge) } catch (e: CancellationException) { throw e } catch (e: Exception) { Log.w("Storyster", "SHOW_NOT_CHECKED", e); later += show.id } }
                fun next() = shelf.checking.firstOrNull { it.id !in later }
                for (show in shelf.checking) if (writer == null || shelf.quick(show)) tried(show, null)
                while (writer != null && next() != null) {
                    while (studio.making) delay(2000)
                    stage.use(models.engine(writer, store.place(writer)) as WriterEngine) { while (!studio.making) tried(next() ?: break, it) }
                }
            } catch (e: CancellationException) { throw e } catch (e: Exception) { Log.w("Storyster", "SHELF_NOT_CHECKED", e) }
        }
    }

    fun text(name: String) = assets.open(name).bufferedReader().use { it.readText() }
}
