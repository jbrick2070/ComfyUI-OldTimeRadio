// Which page is on, and the plain pages: home, where a story starts, the AI models, and what this app is.
package com.jbrick2070.storyster.ui

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jbrick2070.storyster.App
import com.jbrick2070.storyster.BuildConfig
import com.jbrick2070.storyster.look.Poster
import com.jbrick2070.storyster.models.ModelCard
import com.jbrick2070.storyster.models.ModelJob
import com.jbrick2070.storyster.models.ModelStore
import com.jbrick2070.storyster.models.Shelved
import com.jbrick2070.storyster.share.Report
import com.jbrick2070.storyster.sound.Style
import com.jbrick2070.storyster.story.At
import com.jbrick2070.storyster.story.Bank
import com.jbrick2070.storyster.story.Draft
import com.jbrick2070.storyster.story.Safety
import com.jbrick2070.storyster.story.Show
import com.jbrick2070.storyster.story.Source
import com.jbrick2070.storyster.story.Wire
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.DateFormat
import java.util.Date

sealed interface Place {
    data object Home : Place
    data object Create : Place
    data class AddBank(val replacing: String? = null) : Place
    data object Models : Place
    data object About : Place
    data class License(val name: String, val file: String) : Place
    data class Theater(val show: String) : Place
    data class Paper(val show: String) : Place
    data class Share(val show: String) : Place
    data class Reporting(val show: String?, val from: String) : Place
}

/** The pages on top of each other; the last one is seen. */
class Nav {
    val pages = mutableStateListOf<Place>(Place.Home)
    val places = mutableMapOf<String, Double>()   // where each show was left while another page is over it
    fun go(place: Place) { if (pages.last() != place) pages += place }
    fun back() { if (pages.size > 1) pages.removeAt(pages.size - 1) }
    fun home() { pages.clear(); pages += Place.Home }
}

@Composable fun Storyster(app: App) {
    val nav = app.nav
    val studio = app.studio
    val kept = rememberSaveableStateHolder()   // what was typed on a page waits while another is on top
    val open = nav.pages.toList()
    val before = remember { mutableSetOf<Place>() }
    LaunchedEffect(open) { (before - open.toSet()).forEach { kept.removeState(it.toString()) }; before.clear(); before += open }
    if (studio.at != At.Home) return Making(app)
    BackHandler(nav.pages.size > 1) { nav.back() }
    val page = open.last()
    kept.SaveableStateProvider(page.toString()) { when (page) {
        Place.Home -> HomePage(app)
        Place.Create -> CreatePage(app)
        is Place.AddBank -> AddBankPage(app, page.replacing)
        Place.Models -> ModelsPage(app)
        Place.About -> AboutPage(app)
        is Place.License -> LicensePage(app, page)
        is Place.Theater -> app.shelf.show(page.show)?.let { TheaterPage(app, it) } ?: LaunchedEffect(page) { nav.home() }
        is Place.Paper -> app.shelf.show(page.show)?.let { PaperPage(app, it) } ?: LaunchedEffect(page) { nav.home() }
        is Place.Share -> app.shelf.show(page.show)?.let { SharePage(app, it) } ?: LaunchedEffect(page) { nav.home() }
        is Place.Reporting -> ReportPage(app, app.shelf.show(page.show), page.from)
    } }
}

@Composable fun Top(app: App, title: String) = Column { Press(Icon.Back, "Back") { app.nav.back() }; Title(title) }

@Composable private fun HomePage(app: App) = Page {
    var dropping by remember { mutableStateOf<Draft?>(null) }
    dropping?.let { d -> Sure("Delete “${d.script.title}”? The script goes with it.", "Delete", close = { dropping = null }) { app.studio.drop(d) } }
    Title("Storyster", Modifier.padding(top = 8.dp))
    Words("Radio plays with pictures, made on your phone.")
    Big("Make a show", Modifier.fillMaxWidth(), Icon.Plus) { app.nav.go(Place.Create) }
    for (draft in app.studio.drafts) Panel {
        Column(Modifier.weight(1f)) { Words(draft.script.title, bold = true); Small("This story is written. Its recording was cut short.", color = Ink.cream) }
        Big("Finish") { app.studio.finish(draft) }
        Press(Icon.Bin, "Delete ${draft.script.title}", color = Ink.red) { dropping = draft }
    }
    if (app.shelf.trouble.isNotEmpty()) Words(app.shelf.trouble, color = Ink.red)
    Heading("Your shows")
    val waiting = app.shelf.checking
    if (waiting.isNotEmpty()) Words(if (waiting.size == 1) "An older show is being checked with the new safety rules. It comes back here by itself when it passes." else "${waiting.size} older shows are being checked with the new safety rules. What passes comes back here by itself.")
    var throwing by remember { mutableStateOf<Show?>(null) }
    throwing?.let { s -> Sure("Delete this show? It cannot be brought back.", "Delete", close = { throwing = null }) { app.shelf.delete(s) } }
    for (show in app.shelf.held + waiting) Panel {   // without its name, which may be the reason
        val held = show !in waiting
        Words(if (held) "Held back by the safety rules" else "Waiting for the safety check", Modifier.weight(1f))
        Press(Icon.Bin, if (held) "Delete the show that was held back" else "Delete the show that waits", color = Ink.red) { throwing = show }
    }
    if (app.shelf.shows.isEmpty() && waiting.isEmpty()) Words("Nothing here yet. Start with a classic: it needs no download.", color = Ink.hint)
    for (show in app.shelf.shows) Panel(press = { app.nav.go(Place.Theater(show.id)) }) {
        val poster by produceState<ImageBitmap?>(null, show.id) { value = withContext(Dispatchers.Default) { runCatching { Poster.of(app, show).asImageBitmap() }.getOrNull() } }
        Box(Modifier.width(112.dp).aspectRatio(16f / 9).clip(round).background(Ink.velvet)) { poster?.let { Image(it, null, Modifier.fillMaxWidth()) } }
        Column(Modifier.weight(1f)) {
            Words(show.title, bold = true, lines = 2)
            Small("${clock(show.seconds)}, ${DateFormat.getDateInstance(DateFormat.MEDIUM).format(Date(show.made))}")
            if (show.reported != null) Small("Reported", color = Ink.red)
        }
        Sign(Icon.Play)
    }
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Big("AI models", Modifier.weight(1f), quiet = true) { app.nav.go(Place.Models) }
        Big("About", Modifier.weight(1f), quiet = true) { app.nav.go(Place.About) }
    }
    Small("Version ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})")
}

@Composable private fun Tile(icon: Icon, name: String, line: String, chosen: Boolean, modifier: Modifier, press: () -> Unit) =
    Panel(modifier.fillMaxHeight(), chosen, press) { Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(4.dp)) { Sign(icon, 26.dp); Words(name, bold = true); Words(line, size = 15.sp) } }

private enum class Fresh { None, Asking, Today, Saved }

@Composable private fun CreatePage(app: App) = Page {
    val focus = LocalFocusManager.current
    val scope = rememberCoroutineScope()
    val box = remember { BringIntoViewRequester() }   // an idea that was tapped shows up in the box, with the button under it
    val banks = app.banks.all.filter { "radio" in it.makes }
    var chosen by rememberSaveable { mutableStateOf(banks.first().id) }
    var idea by rememberSaveable { mutableStateOf("") }
    var music by rememberSaveable { mutableStateOf<String?>(null) }
    val bank = banks.firstOrNull { it.id == chosen } ?: banks.first()
    var deal by remember { mutableStateOf(0) }
    var fresh by remember { mutableStateOf(Fresh.None) }
    var deleting by remember { mutableStateOf<Bank?>(null) }
    val offers = remember(bank.id, deal, app.banks) { runCatching { app.banks.offers(bank) }.getOrDefault(emptyList()) }
    val states by app.store.states.collectAsState()
    val writer = app.models.first(ModelJob.writer)
    val ready = !bank.usesAI || writer != null && states[writer.id]?.at == Shelved.Ready

    LaunchedEffect(bank.id) {   // what the phone already has is shown first, then today's news when it comes
        fresh = Fresh.None
        if (bank.source != Source.feed) return@LaunchedEffect
        fresh = Fresh.Asking
        val items = runCatching { Wire.latest(app.banks.feeds(bank).feeds) }.onFailure { if (it is CancellationException) throw it }.getOrDefault(emptyList())
        if (items.isEmpty()) { fresh = Fresh.Saved; return@LaunchedEffect }
        withContext(Dispatchers.IO) { runCatching { app.banks.keep(bank, items) } }; deal++; fresh = Fresh.Today
    }
    fun start(choice: String) { focus.clearFocus(); app.studio.start(bank, choice, music?.let { Style.valueOf(it) }) }

    Top(app, "Make a show")
    Heading("Where does the story come from?")
    val tiles = banks.map { b -> Triple(Icon.of(b.icon), b.name to b.line) { chosen = b.id; focus.clearFocus() } to (b.id == bank.id) } + (Triple(Icon.Plus, "Add your own" to "Your ideas, a website’s news, or a script.") { app.nav.go(Place.AddBank()) } to false)
    for (row in tiles.chunked(2)) Row(Modifier.height(IntrinsicSize.Max), Arrangement.spacedBy(12.dp)) {
        for ((tile, on) in row) Tile(tile.first, tile.second.first, tile.second.second, on, Modifier.weight(1f), tile.third)
        if (row.size == 1) Box(Modifier.weight(1f))
    }
    if (!ready && writer != null) Panel(chosen = true) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Words("New stories need a writer: ${writer.name}, ${ModelStore.size(writer.bytes)}, once. Classics work without it.")
            ModelButton(app, writer)
        }
    }
    MusicChoice(music) { music = it }
    if (bank.source == Source.typed) {
        val why = remember(idea) { Safety.shared.held(idea)?.words }
        Field(idea, { idea = it }, bank.prompt, "Story idea", Modifier.bringIntoViewRequester(box), lines = 3)
        Small(why ?: "Say who is in it and what goes wrong. NAMES in capitals are kept.", color = if (why == null) Ink.cream else Ink.red)
        Big("Make the show", Modifier.fillMaxWidth(), enabled = ready && why == null && idea.trim().length >= 8) { start(idea) }
    }
    Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) {
        Heading(when (bank.source) {
            Source.typed -> "Or start from one of these"
            Source.dealt -> "Tap a card to start"
            Source.feed -> if (fresh == Fresh.Asking) "Getting today’s headlines" else if (fresh == Fresh.Saved) "No news came in. These were saved earlier." else "Tap a headline to start"
            else -> "Tap one to start"
        }, Modifier.weight(1f))
        if (bank.source == Source.dealt) Link("Deal again", Icon.Dice) { deal++ }
    }
    for (offer in offers) Panel(press = { if (bank.source == Source.typed) { idea = offer.title; scope.launch { box.bringIntoView() } } else if (ready) start(offer.id) }) {
        Column(Modifier.weight(1f), Arrangement.spacedBy(4.dp)) { Words(offer.title, bold = offer.line.isNotEmpty(), color = if (ready || bank.source == Source.typed) Ink.cream else Ink.hint); if (offer.line.isNotEmpty()) Words(offer.line, size = 15.sp) }
        Sign(if (bank.source == Source.typed) Icon.Pencil else Icon.Next)
    }
    if (app.banks.isOwn(bank)) {
        if (bank.source != Source.feed) Link("Change ${bank.name}", Icon.Pencil) { app.nav.go(Place.AddBank(bank.id)) }
        Link("Delete ${bank.name}", Icon.Bin, Ink.red) { deleting = bank }
    }
    Small(bank.credit)
    Small("Story by ${if (bank.usesAI) writer?.name else "its author"}. Voices by ${app.models.first(ModelJob.voice)?.name}. Made by AI on this phone.")
    if (bank.usesAI) Link("Report a problem with AI words", Icon.Flag) { app.nav.go(Place.Reporting(null, "the new show page")) }
    deleting?.let { b -> Sure("Delete ${b.name}? Shows you made from it stay on your shelf.", "Delete", close = { deleting = null }) { app.own.delete(b.id); app.reload() } }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable private fun MusicChoice(chosen: String?, pick: (String?) -> Unit) = Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
    Heading("Music")
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Choice("Suits the story", chosen == null) { pick(null) }
        for (style in Style.entries) Choice(style.title, chosen == style.name) { pick(style.name) }
    }
}

/** Get it, watch it arrive, or give its room back. */
@Composable fun ModelButton(app: App, card: ModelCard) {
    val states by app.store.states.collectAsState()
    val state = states[card.id] ?: return
    var asking by remember { mutableStateOf(false) }
    var removing by remember { mutableStateOf(false) }
    when (state.at) {
        Shelved.Missing -> {
            if (!app.store.suits(card)) return Words("This phone does not have the memory for it.", color = Ink.red)
            Big(if (state.arrived > 0) "Go on, ${ModelStore.size(card.bytes - state.arrived)} to go" else "Get it, ${ModelStore.size(card.bytes)}", Modifier.fillMaxWidth()) { app.fetch(card, false) }
            if (state.trouble.isNotEmpty()) { Words(state.trouble, color = Ink.red); if ("Wi-Fi" in state.trouble) Link("Use mobile data") { asking = true } }
        }
        Shelved.Loading -> { Bar(state.arrived.toFloat() / card.bytes); Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) { Words("${ModelStore.size(state.arrived)} of ${ModelStore.size(card.bytes)}"); Link("Pause") { app.stopFetching(card) } }; Small("Keep the app open. If it stops, it picks up where it left off.", color = Ink.cream) }
        Shelved.Checking -> Words("Checking every byte…")
        Shelved.Ready -> if (card.builtIn) Small("Comes with the app", color = Ink.gold) else Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) { Small("On this phone, ${ModelStore.size(card.bytes)}", color = Ink.gold); Link("Remove", Icon.Bin, Ink.red) { removing = true } }
    }
    if (asking) Sure("Use mobile data for ${ModelStore.size(card.bytes - state.arrived)}? Your phone company may charge for it.", "Use mobile data", "Wait for Wi-Fi", { asking = false }) { app.fetch(card, true) }
    if (removing) Sure("Remove ${card.name}? You can get it again any time.", "Remove", close = { removing = false }) { app.store.remove(card) }
}

@Composable private fun ModelsPage(app: App) = Page {
    val at = LocalContext.current
    Top(app, "AI models")
    Words("Everything is made by these, on this phone, one at a time. Nothing you make is sent anywhere.")
    for (card in app.models.all) Panel { Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(8.dp)) {
        Heading(card.name); Words("${card.does}. By ${card.maker}. ${card.license}.", size = 15.sp, color = Ink.gold); Words(card.story)
        ModelButton(app, card)
        Link("Its web page", Icon.Page) { at.open(card.page) }
    } }
    Small("${ModelStore.size(remember { app.store.free() })} free on this phone")
}

private class Thanks(val name: String, val by: String, val license: String, val file: String, val change: String = "")
private val thanks = listOf(
    Thanks("Gemma 4 E2B", "Google", "Apache 2.0", "Apache-2.0", "Only if you download it."), Thanks("LiteRT-LM", "Google", "Apache 2.0", "Apache-2.0"),
    Thanks("Kokoro-82M", "hexgrad", "Apache 2.0", "Apache-2.0", "Made smaller, with fewer digits in each number."), Thanks("sherpa-onnx word lists", "the k2-fsa project", "Apache 2.0", "Apache-2.0"),
    Thanks("LipSync-2D", "Lumonopolis", "Apache 2.0", "Apache-2.0", "Learned from LibriSpeech, FLEURS and Zeroth-Korean, CC BY 4.0, and Common Voice, CC0."), Thanks("Mini Pixel Art", "AnticPan", "MIT", "MIT"), Thanks("NSFW Image Detection 384", "Marqo", "Apache 2.0", "Apache-2.0", "Saved in another file format."),
    Thanks("ONNX Runtime", "Microsoft", "MIT", "MIT"), Thanks("Kotlin, AndroidX, Jetpack Compose and Material Icons", "JetBrains and Google", "Apache 2.0", "Apache-2.0"))

object Release {
    const val NAME = "Storyster"
    val number = "${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})"
    val line = "$NAME $number ${BuildConfig.MARK}, Android ${android.os.Build.VERSION.RELEASE}"
    const val PRIVACY = "https://jbrick2070.github.io/ComfyUI-OldTimeRadio/storyster/privacy.html"
    const val MAKER = "Jeffrey Brick"
    const val CONTACT = "jbrick2070@gmail.com"
}

fun Context.open(link: String) { try { startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(link))) } catch (_: ActivityNotFoundException) {} }
fun Context.write(subject: String, body: String): Boolean = try { startActivity(Intent(Intent.ACTION_SENDTO, Uri.parse("mailto:${Release.CONTACT}?subject=${Uri.encode(subject)}&body=${Uri.encode(body)}"))); true } catch (_: ActivityNotFoundException) { false }

@Composable private fun AboutPage(app: App) = Page {
    val at = LocalContext.current
    @Composable fun part(title: String, words: String) = Column(verticalArrangement = Arrangement.spacedBy(6.dp)) { Heading(title); Words(words) }
    Top(app, "About")
    Words("Storyster is a little studio for radio plays with pictures. AI writes, speaks and draws them, right here on your phone.")
    Panel { Column { Words("Version ${Release.number}", bold = true); Small("Source ${BuildConfig.MARK}") } }
    part("Yours, and only yours", "Your ideas, scripts, shows and pictures are made on this phone and stay on it until you share them. There is no account, no ads and no tracking, and we never see any of it, unless you send us a report.")
    part("When it uses the internet", "Only to download an extra AI you ask for, to read the headlines when you choose a news show or add a website, or to send a report you wrote. Everything else works in airplane mode.")
    part("What it won’t make", "Stories can have crime, ghosts and romance. Explicit sex, nudity, gore, hate, and harm to children or real people are kept out. Every idea, script, headline and picture is checked on this phone, by a list of rules and by the AI writer when you have it. No check is perfect, so please report what gets through.")
    part("Made by AI", "The people, voices and pictures are invented. Any likeness to a real person is chance. AI gets facts wrong, so do not take a story as news.")
    Column {
        Heading("Something wrong?")
        Link("Report a problem", Icon.Flag) { app.nav.go(Place.Reporting(null, "the About page")) }
        Link(Release.CONTACT, Icon.Letter) { at.write(Release.line, "") }
        Link("Privacy policy", Icon.Page) { at.open(Release.PRIVACY) }
        Small("Storyster is made by ${Release.MAKER}. Write any time.", color = Ink.cream)
    }
    Heading("With thanks to")
    for (one in thanks) Row(Modifier.fillMaxWidth().clip(round).clickable { app.nav.go(Place.License(one.name, one.file)) }.padding(vertical = 6.dp), Arrangement.spacedBy(12.dp), Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) { Words(one.name, bold = true); Words("${one.by}. ${one.license}.", size = 15.sp); if (one.change.isNotEmpty()) Small(one.change) }
        Sign(Icon.Next)
    }
    Small("The classics are public-domain texts from Project Gutenberg, and Shakespeare’s are from Standard Ebooks.")
}

@Composable private fun LicensePage(app: App, page: Place.License) = Page {
    Top(app, page.name)
    for (part in remember(page.file) { app.text("licenses/${page.file}.txt").split("\n\n") }) Small(part, color = Ink.cream)
}

@Composable private fun PaperPage(app: App, show: Show) = Page {
    Top(app, show.title)
    for (part in show.script.paper.split("\n\n").drop(1)) Words(part)
    Link("Report a problem with this script", Icon.Flag) { app.nav.go(Place.Reporting(show.id, "the script")) }
}

/** Tells the maker about something wrong, without leaving the app. Everything that will be sent is on the page. */
@OptIn(ExperimentalLayoutApi::class)
@Composable private fun ReportPage(app: App, show: Show?, from: String) = Page {
    val at = LocalContext.current
    var kind by rememberSaveable { mutableStateOf("") }
    var words by rememberSaveable { mutableStateOf("") }
    var with by rememberSaveable { mutableStateOf(show != null) }
    var state by remember { mutableStateOf("") }
    var sent by rememberSaveable { mutableStateOf(false) }
    var deleting by remember { mutableStateOf(false) }
    val stopped = rememberSaveable { if (show == null) app.studio.justHeld else "" }   // read once, so what is sent stays what the page shows
    val report = Report(kind, words.trim(), show?.title ?: "", if (with) show?.script?.paper ?: "" else "", Release.line + if (show == null) "" else ". Made by ${show.writer.ifEmpty { "no AI writer" }}, ${show.voice}", from, stopped)
    Top(app, "Report")
    if (sent) {
        Words("Thank you. ${if (Report.online) "Your report is on its way to the person who makes this app." else "Press Send in your email to finish."}")
        if (show != null) Big("Delete this show", Modifier.fillMaxWidth(), Icon.Bin, quiet = true) { deleting = true }
        Big("Done", Modifier.fillMaxWidth()) { app.nav.back() }
    } else {
        Words(if (show == null) "What did the AI make that it should not have?" else "What is wrong with “${show.title}”?")
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) { for (one in Report.kinds) Choice(one, kind == one) { kind = one } }
        Field(words, { words = it }, if (kind == Report.CHILD) "What happened, in a few words" else "Anything else that helps (you can leave this out)", "More about it", lines = 3)
        if (report.asks.isNotEmpty()) Words(report.asks, Modifier.semantics { liveRegion = LiveRegionMode.Polite }, color = Ink.gold)
        if (show != null) Choice(if (with) "The script goes along" else "Send without the script", with, Modifier.fillMaxWidth()) { with = !with }
        if (state.isNotEmpty()) Words(state, color = Ink.red)
        Big("Send the report", Modifier.fillMaxWidth(), Icon.Flag, enabled = kind.isNotEmpty()) {
            if (Report.online) { app.scope.launch { app.reports.send(report) }; sent = true }
            else if (at.write(report.subject, report.text)) sent = true
            else state = "No email app was found. You can write to ${Release.CONTACT}."
            if (sent) show?.let { app.shelf.update(it.copy(reported = System.currentTimeMillis())) }
        }
        Small("Only what you see below is sent: no name, no account and no location.")
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) { Heading("What is sent"); Small(report.text, color = Ink.cream) }
    }
    if (deleting && show != null) Sure("Delete “${show.title}”? It cannot be brought back.", "Delete", close = { deleting = false }) { app.shelf.delete(show); app.nav.home() }
}
