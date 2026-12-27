// Where the app starts, and the few things there is only one of.
package com.jbrick2070.storyster

import android.app.Application
import android.content.SharedPreferences
import android.util.Log
import androidx.compose.runtime.mutableStateOf
import com.jbrick2070.storyster.look.LipSync
import com.jbrick2070.storyster.look.PixelPainter
import com.jbrick2070.storyster.models.GemmaWriter
import com.jbrick2070.storyster.models.ModelCard
import com.jbrick2070.storyster.models.ModelStore
import com.jbrick2070.storyster.models.Models
import com.jbrick2070.storyster.models.Stage
import com.jbrick2070.storyster.share.Reports
import com.jbrick2070.storyster.sound.KokoroVoices
import com.jbrick2070.storyster.story.Banks
import com.jbrick2070.storyster.story.OwnBanks
import com.jbrick2070.storyster.story.Shelf
import com.jbrick2070.storyster.story.Studio
import com.jbrick2070.storyster.ui.Nav
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import java.io.File
import com.jbrick2070.storyster.story.json

class App : Application() {
    val stage = Stage()
    val store by lazy { ModelStore(this) }
    val models by lazy {
        Models(text("models.json"), mapOf("litertlm" to { card, place -> GemmaWriter(card, place) }, "kokoro" to { _, place -> KokoroVoices(place, extra = json.decodeFromString(text("banks/shared/say.json"))) }, "minipixel" to { _, place -> PixelPainter(place) }, "lipsync2d" to { _, place -> LipSync(place) }))
            .also { store.look(it.all); if (it.faults.isNotEmpty()) Log.w("Storyster", "MODELS_LEFT_OUT ${it.faults}") }
    }
    val own by lazy { OwnBanks(File(filesDir, "banks")) }
    private fun read() = Banks({ text("banks/$it") }, File(filesDir, "banks"), File(cacheDir, "news"))
    private val shelfOfBanks by lazy { mutableStateOf(read()) }
    val banks get() = shelfOfBanks.value
    fun reload() { shelfOfBanks.value = read() }
    val shelf by lazy { Shelf(File(filesDir, "shelf")) }
    val studio by lazy { Studio(this) }
    val reports by lazy { Reports(File(filesDir, "reports.json")) }
    val nav = Nav()
    val choices: SharedPreferences by lazy { getSharedPreferences("choices", MODE_PRIVATE) }

    // A download goes on while other pages are open.
    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val coming = mutableMapOf<String, Job>()
    fun fetch(card: ModelCard, anyNetwork: Boolean) { if (coming[card.id]?.isActive != true) coming[card.id] = scope.launch { store.download(card, anyNetwork) } }
    fun stopFetching(card: ModelCard) { coming[card.id]?.cancel() }

    fun text(name: String) = assets.open(name).bufferedReader().use { it.readText() }
}
