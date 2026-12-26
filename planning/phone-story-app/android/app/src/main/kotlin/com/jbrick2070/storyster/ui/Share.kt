// Taking a show out of the app, and bringing your own words in.
package com.jbrick2070.storyster.ui

import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import com.jbrick2070.storyster.App
import com.jbrick2070.storyster.look.Reels
import com.jbrick2070.storyster.look.Shape
import com.jbrick2070.storyster.share.Movie
import com.jbrick2070.storyster.share.fileName
import com.jbrick2070.storyster.share.subtitles
import com.jbrick2070.storyster.story.Feed
import com.jbrick2070.storyster.story.OwnBanks
import com.jbrick2070.storyster.story.Script
import com.jbrick2070.storyster.story.Show
import com.jbrick2070.storyster.story.Source
import com.jbrick2070.storyster.story.Trouble
import com.jbrick2070.storyster.story.Wire
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException

private enum class Kind(val title: String, val ending: String, val mime: String) { Movie("Movie", "mp4", "video/mp4"), Sound("Sound only", "m4a", "audio/mp4"), Paper("Script", "txt", "text/plain"), Words("Captions", "srt", "application/x-subrip") }

@Composable fun SharePage(app: App, show: Show) = Page {
    val at = LocalContext.current
    val scope = rememberCoroutineScope()
    var kind by rememberSaveable { mutableStateOf(Kind.Movie) }
    var shape by rememberSaveable { mutableStateOf(Shape.Wide) }
    var captions by rememberSaveable { mutableStateOf(true) }
    var share by remember { mutableStateOf<Float?>(null) }
    var state by remember { mutableStateOf("") }
    var work by remember { mutableStateOf<Job?>(null) }
    KeepAwake(share != null)

    fun run(done: suspend (File) -> Unit) {
        if (work?.isActive == true) return
        state = ""; share = 0f
        work = scope.launch {
            try { done(withContext(Dispatchers.IO) { file(app, show, kind, shape, captions) { share = it } }) }
            catch (e: CancellationException) { throw e } catch (e: Trouble) { state = e.words } catch (e: Exception) { android.util.Log.w("Storyster", "NO_FILE", e); state = "That did not work. The phone may be full." }
            finally { share = null }
        }
    }
    Top(app, "Share")
    Words(show.title, bold = true)
    for (row in Kind.entries.chunked(2)) Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { for (one in row) Choice(one.title, kind == one, Modifier.weight(1f), share == null) { kind = one } }
    if (kind == Kind.Movie) {
        Heading("Shape")
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { for ((one, name) in listOf(Shape.Wide to "Wide", Shape.Tall to "Tall", Shape.Square to "Square")) Choice(name, shape == one, Modifier.weight(1f), share == null) { shape = one } }
        Choice(if (captions) "Captions are on" else "Captions are off", captions, Modifier.fillMaxWidth(), share == null) { captions = !captions }
    }
    val now = share
    if (now != null) {
        Words(if (kind == Kind.Movie) "Drawing the movie, ${(now * 100).toInt()}%" else "Getting it ready…"); Bar(now)
        Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) { Small("Keep the app open while it works."); Link("Stop") { work?.cancel() } }
    } else {
        Big("Share", Modifier.fillMaxWidth(), Icon.Share) { run { at.hand(it, kind.mime) } }
        Big("Save to this phone", Modifier.fillMaxWidth(), quiet = true) { run { withContext(Dispatchers.IO) { at.keep(it, kind) }; state = "Saved. ${when (kind) { Kind.Movie -> "It is in your gallery."; Kind.Sound -> "It is with your music."; else -> "It is in Downloads." }}" } }
    }
    if (state.isNotEmpty()) Words(state, color = if (state.startsWith("Saved")) Ink.gold else Ink.red)
    Small("The people, voices and pictures were made by AI. Say so when you post it.")
}

/** The file to send. A movie that was already made with the same choices is used again. */
private suspend fun file(app: App, show: Show, kind: Kind, shape: Shape, captions: Boolean, told: (Float) -> Unit): File {
    val home = File(app.cacheDir, "share")
    val reels = Reels(show, app.shelf.home(show))
    val out = File(File(home, if (kind == Kind.Movie) "${show.id}-${show.look}-$shape-$captions" else show.id), fileName(show.title, kind.ending))
    if (kind == Kind.Movie && out.exists()) return out
    home.listFiles()?.forEach { it.deleteRecursively() }   // only the latest is kept
    if (app.store.free() < 300_000_000 + (show.seconds * 700_000).toLong()) throw Trouble("There is not enough room on this phone.")
    out.parentFile!!.mkdirs()
    when (kind) {
        Kind.Movie -> { val began = System.currentTimeMillis(); Movie.make(app.shelf.sound(show), out, shape, captions, { reels.projector(show.look, shape) }, told); android.util.Log.i("Storyster", "MOVIE $shape ${out.length() / 1_000_000} MB, ${show.seconds.toInt()} s of show in ${(System.currentTimeMillis() - began) / 1000} s") }
        Kind.Sound -> app.shelf.sound(show).copyTo(out, true)
        Kind.Paper -> out.writeText(show.script.paper + "\nMade with AI by ${Release.line}\n")
        Kind.Words -> out.writeText(subtitles(reels.projector(show.look).reel))
    }
    return out
}
private fun Context.hand(file: File, mime: String) {
    val link = FileProvider.getUriForFile(this, "$packageName.files", file)
    startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply { type = mime; putExtra(Intent.EXTRA_STREAM, link); clipData = ClipData.newRawUri(null, link); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION) }, null))
}
private fun Context.keep(file: File, kind: Kind) {
    val (table, folder) = when (kind) {
        Kind.Movie -> MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY) to Environment.DIRECTORY_MOVIES
        Kind.Sound -> MediaStore.Audio.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY) to Environment.DIRECTORY_MUSIC
        else -> MediaStore.Downloads.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY) to Environment.DIRECTORY_DOWNLOADS
    }
    val row = ContentValues().apply { put(MediaStore.MediaColumns.DISPLAY_NAME, file.name); put(MediaStore.MediaColumns.MIME_TYPE, kind.mime); put(MediaStore.MediaColumns.RELATIVE_PATH, "$folder/Storyster"); put(MediaStore.MediaColumns.IS_PENDING, 1) }
    val link: Uri = contentResolver.insert(table, row) ?: throw IOException("no place for it")
    try { contentResolver.openOutputStream(link)!!.use { out -> file.inputStream().use { it.copyTo(out) } }; contentResolver.update(link, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null) }
    catch (e: IOException) { contentResolver.delete(link, null, null); throw e }
}

private enum class Own(val title: String) { Ideas("Ideas"), Site("A website"), Paper("A script") }

/** Adds a bank: a list of ideas, a website's news, or a whole script. */
@Composable fun AddBankPage(app: App, replacing: String?) = Page {
    val scope = rememberCoroutineScope()
    val old = remember(replacing) { replacing?.let { app.banks.bank(it) } }
    val story = remember(old) { old?.takeIf { it.source == Source.library }?.let { runCatching { app.banks.stories(it).first() }.getOrNull() } }
    var kind by rememberSaveable { mutableStateOf(if (story != null) Own.Paper else Own.Ideas) }
    var name by rememberSaveable { mutableStateOf(old?.name ?: "") }
    var author by rememberSaveable { mutableStateOf(story?.author ?: "") }
    var text by rememberSaveable { mutableStateOf(when { story != null -> Script.text(story.scenes.map { s -> com.jbrick2070.storyster.story.Scene(s.place, rows = s.rows) }); old != null -> app.banks.offers(old).joinToString("\n") { it.title }; else -> "" }) }
    var trouble by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    fun done(add: () -> String) { try { add(); old?.let { app.own.delete(it.id) }; app.reload(); app.nav.back() } catch (e: Trouble) { trouble = e.words } }

    Top(app, if (old == null) "Add your own" else "Change it")
    if (old == null) Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { for (one in Own.entries) Choice(one.title, kind == one, Modifier.weight(1f)) { kind = one; trouble = "" } }
    Field(name, { name = it }, if (kind == Own.Paper) "The title" else "A name for it", "Name", most = 60)
    when (kind) {
        Own.Ideas -> { Words("One idea on each line. The AI writes a new show from whichever you pick."); Field(text, { text = it }, "A lighthouse keeper hears knocking from inside the lamp.", "Ideas", lines = 6, most = 6000) }
        Own.Site -> { Words("The address of a website’s news feed, often called RSS. Each headline becomes a made-up story."); Field(text, { text = it }, "example.com/feed", "Web address", most = 300) }
        Own.Paper -> {
            Words("Performed word for word, with no AI writing. Start each line with a name and a colon.")
            Field(author, { author = it }, "Who wrote it (you can leave this out)", "Author", most = 60)
            Field(text, { text = it }, "SCENE: A quiet kitchen\nMARA: Who left the door open?\n[SOUND: a door closes]\nFINN: Not me.", "Script", lines = 10, most = 20_000)
            Small("${text.split(Regex("\\s+")).count { it.isNotEmpty() }} words. A show can have about ${OwnBanks.WORDS}, in up to ${Script.MOST} scenes.", color = Ink.cream)
        }
    }
    if (trouble.isNotEmpty()) Words(trouble, color = Ink.red)
    Big(if (busy) "Asking the website…" else if (old == null) "Add it" else "Keep the changes", Modifier.fillMaxWidth(), enabled = !busy && name.isNotBlank() && text.isNotBlank()) {
        trouble = ""
        when (kind) {
            Own.Ideas -> done { app.own.add(text.lines().map { it.trim() }.filter { it.isNotEmpty() }, name.trim()) }
            Own.Paper -> done { app.own.add(OwnBanks.story(name.trim(), author.trim(), text)) }
            Own.Site -> {
                val link = OwnBanks.address(text)
                if (link == null) trouble = "That does not look like a web address."
                else { busy = true; scope.launch { 
                    try { val news = Wire.fetch(Feed(name.trim(), link)); done { app.own.add(link, name.trim(), news) } }
                    catch (e: CancellationException) { throw e } catch (_: IOException) { trouble = "The website did not answer. Check the connection and the address." }
                    catch (e: Trouble) { trouble = e.words } catch (_: Exception) { trouble = "That address sent no news. Look for the website’s RSS link." } finally { busy = false }
                } }
            }
        }
    }
    Column { Small("It stays on this phone.") }
}
