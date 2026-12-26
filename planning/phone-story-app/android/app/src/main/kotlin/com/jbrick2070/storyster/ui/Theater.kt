// The theater: a kept show plays with its cast on screen, drawn live by the same projector that makes the movie.
package com.jbrick2070.storyster.ui

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.MediaPlayer
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import androidx.activity.compose.LocalActivity
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.setProgress
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.jbrick2070.storyster.App
import com.jbrick2070.storyster.look.Projector
import com.jbrick2070.storyster.look.Reels
import com.jbrick2070.storyster.sound.Effects
import com.jbrick2070.storyster.story.Show
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.min

/** Someone who turned animations off gets no shaking, flashes or camera moves. */
@Composable fun calm(): Boolean { val at = LocalContext.current; return remember { Settings.Global.getFloat(at.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f } }

@Composable fun KeepAwake(on: Boolean) {
    val window = LocalActivity.current?.window ?: return
    DisposableEffect(on) { if (on) window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON); onDispose { window.clearFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) } }
}

/** Seconds, going up so many times each second. Never faster than it has to be: drawing makes heat, and heat slows the AI down. */
@Composable fun frames(on: Boolean, rate: Int = 60): State<Double> {
    val time = remember { mutableDoubleStateOf(0.0) }
    LaunchedEffect(on) {
        val from = withFrameNanos { it } - (time.doubleValue * 1e9).toLong()
        while (on) withFrameNanos { val t = (it - from) / 1e9; if (t - time.doubleValue > 0.7 / rate) time.doubleValue = t }
    }
    return time
}

/** Plays a show's sound. The sound is the clock; after it ends, a plain clock runs on until the credits are over. */
private class Player(context: Context, app: App, show: Show, private val seconds: Double) {
    private val audio = context.getSystemService(AudioManager::class.java)
    private val how = AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_MOVIE).build()
    private val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN).setAudioAttributes(how).setOnAudioFocusChangeListener { if (it == AudioManager.AUDIOFOCUS_LOSS || it == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) pause() }.build()
    private var player: MediaPlayer? = null
    var playing by mutableStateOf(false); private set
    var trouble by mutableStateOf(""); private set
    private var from = 0.0               // where the clock was at `since`
    private var since = 0L
    private var checked = 0L
    private var sound = 0.0
    private var placed by mutableStateOf(0)   // a place chosen while paused has to be drawn too

    init {
        try { player = MediaPlayer().apply { setAudioAttributes(how); setDataSource(app.shelf.sound(show).path); prepare(); sound = duration / 1000.0 } } catch (e: Exception) { Log.w("Storyster", "NO_SOUND", e); trouble = "This show would not play." }
    }

    /** Smooth between looks at the player, which only knows its place now and then. */
    fun time(): Double {
        placed
        if (!playing) return from
        val now = SystemClock.elapsedRealtimeNanos()
        var t = from + (now - since) / 1e9
        val p = player
        if (p != null && t < sound - 0.3 && now - checked > 500_000_000) {
            checked = now
            val real = p.currentPosition / 1000.0
            if (abs(real - t) > 0.12) { from = real; since = now; t = real } else { from = t + (real - t) * 0.2; since = now }
        }
        if (t >= seconds) { pause(); from = seconds; return seconds }
        return t
    }
    fun play() {
        val p = player ?: return
        if (audio.requestAudioFocus(focus) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) return
        if (from >= seconds - 0.05) from = 0.0
        if (from < sound - 0.05) { p.seekTo((from * 1000).toLong(), MediaPlayer.SEEK_CLOSEST); p.start() }
        since = SystemClock.elapsedRealtimeNanos(); checked = since; playing = true
    }
    fun pause() {
        if (!playing) return
        from = min(seconds, from + (SystemClock.elapsedRealtimeNanos() - since) / 1e9); playing = false
        player?.let { if (it.isPlaying) it.pause() }
        audio.abandonAudioFocusRequest(focus)
    }
    fun seek(to: Double) { val was = playing; pause(); from = to.coerceIn(0.0, seconds); placed++; if (was) play() }
    fun close() { pause(); player?.release(); player = null }
}

@Composable fun TheaterPage(app: App, show: Show) {
    val context = LocalContext.current
    val calm = calm()
    val reels = remember(show.id) { Reels(show, app.shelf.home(show)) }
    var look by remember(show.id) { mutableStateOf(show.look) }
    val projector = remember(show.id, look) { reels.projector(look) }
    val player = remember(show.id) { Player(context, app, show, projector.reel.seconds) }
    var captions by remember { mutableStateOf(app.choices.getBoolean("captions", true)) }
    var deleting by remember { mutableStateOf(false) }
    var controls by remember { mutableStateOf(true) }
    KeepAwake(player.playing)
    val life = LocalLifecycleOwner.current
    DisposableEffect(show.id) {
        val leave = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_STOP) player.pause() }
        val unplugged = object : BroadcastReceiver() { override fun onReceive(c: Context, i: Intent) = player.pause() }
        life.lifecycle.addObserver(leave)
        context.registerReceiver(unplugged, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY))
        // Coming back from the script or the share page, it waits where it was.
        app.nav.places[show.id]?.let { player.seek(it) } ?: player.play()
        onDispose {
            if (Place.Theater(show.id) in app.nav.pages) app.nav.places[show.id] = player.time() else app.nav.places.remove(show.id)
            life.lifecycle.removeObserver(leave); context.unregisterReceiver(unplugged); player.close() }
    }
    val tick = frames(player.playing)
    LaunchedEffect(projector) { while (true) { val now = player.time(); withContext(Dispatchers.Default) { projector.ahead(now) }; delay(400) } }

    BoxWithConstraints(Modifier.fillMaxSize().background(Ink.night)) {
        val side = maxWidth > maxHeight && maxHeight < 600.dp   // a phone on its side
        val wide = maxWidth > 840.dp && !side
        val tall = maxHeight
        val broad = minOf(maxWidth, tall * 16 / 9)
        Immersed(side)
        LaunchedEffect(side, controls, player.playing) { if (side && controls && player.playing && !context.getSystemService(android.view.accessibility.AccessibilityManager::class.java).isTouchExplorationEnabled) { delay(3500); controls = false } }
        @Composable fun stage(modifier: Modifier) = Stage(projector, player, tick, captions, calm, if (side && controls) 0.2 else 0.0, modifier)
        @Composable fun top() = Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Press(Icon.Back, "Back") { app.nav.back() }
            Words(show.title, Modifier.weight(1f), 18.sp, true, lines = 1)
            Press(Icon.Captions, if (captions) "Captions are on" else "Captions are off", color = if (captions) Ink.gold else Ink.hint) { captions = !captions; app.choices.edit().putBoolean("captions", captions).apply() }
        }
        @Composable fun foot() = Column(Modifier.fillMaxWidth()) {
            Track(player, tick, projector.reel.seconds)
            Row(Modifier.fillMaxWidth(), Arrangement.SpaceEvenly, Alignment.CenterVertically) {
                Press(Icon.Page, "Read the script") { player.pause(); app.nav.go(Place.Paper(show.id)) }
                Press(Icon.Share, "Share or save") { player.pause(); app.nav.go(Place.Share(show.id)) }
                Big(if (player.playing) "Pause" else "Play", icon = if (player.playing) Icon.Pause else Icon.Play) { if (player.playing) player.pause() else player.play() }
                Press(Icon.Flag, "Report a problem", color = if (show.reported == null) Ink.gold else Ink.red) { player.pause(); app.nav.go(Place.Reporting(show.id)) }
                Press(Icon.Bin, "Delete this show") { player.pause(); deleting = true }
            }
            if (player.trouble.isNotEmpty()) Words(player.trouble, color = Ink.red)
            if (reels.dotted && !side) Row(Modifier.fillMaxWidth().padding(top = 8.dp), Arrangement.spacedBy(8.dp)) {
                for ((id, name) in listOf("shadow" to "Shadow theater", "pixel" to "Pixel stage")) Choice(name, look == id, Modifier.weight(1f)) { look = id; app.shelf.update(show.copy(look = id)) }
            }
            show.script.origin?.takeIf { it.link.startsWith("http") && !side }?.let { o -> Link("The real news, from ${o.outlet}", Icon.Page) { context.open(o.link) } }
        }
        when {
            side -> Box(Modifier.fillMaxSize().pointerInput(Unit) { detectTapGestures { controls = !controls } }) {
                stage(Modifier.align(Alignment.Center).height(tall).width(broad))
                if (controls) { Box(Modifier.align(Alignment.TopCenter).background(Ink.night.copy(alpha = 0.8f)).safeDrawingPadding()) { top() }; Box(Modifier.align(Alignment.BottomCenter).background(Ink.night.copy(alpha = 0.85f)).padding(horizontal = 48.dp, vertical = 4.dp)) { foot() } }
            }
            wide -> Row(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp), Arrangement.spacedBy(20.dp)) {
                Column(Modifier.weight(1.6f)) { top(); stage(Modifier.weight(1f).fillMaxWidth()); foot() }
                Lines(show, player, tick, Modifier.weight(1f))
            }
            else -> Column(Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 8.dp)) { top(); stage(Modifier.weight(1f).fillMaxWidth()); foot() }
        }
    }
    if (deleting) Sure("Delete “${show.title}”? It cannot be brought back.", "Delete", close = { deleting = false }) { app.nav.home(); player.close(); app.shelf.delete(show) }
}

@Composable private fun Immersed(on: Boolean) {
    val window = LocalActivity.current?.window ?: return
    DisposableEffect(on) {
        val bars = WindowCompat.getInsetsController(window, window.decorView)
        if (on) { bars.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE; bars.hide(WindowInsetsCompat.Type.systemBars()) }
        onDispose { bars.show(WindowInsetsCompat.Type.systemBars()) }
    }
}

@Composable private fun Stage(projector: Projector, player: Player, tick: State<Double>, captions: Boolean, calm: Boolean, lift: Double, modifier: Modifier) {
    val said by remember(projector) { derivedStateOf { tick.value; projector.reel.caption(player.time())?.let { (if (it.who.isEmpty()) "" else it.who + ": ") + it.lines.joinToString(" ") } ?: "" } }
    Canvas(modifier.clipToBounds().semantics { contentDescription = said.ifEmpty { "The stage" } }) {
        tick.value
        drawIntoCanvas { projector.draw(it.nativeCanvas, size.width.toInt(), size.height.toInt(), player.time(), captions, calm, lift) }
    }
}

@Composable private fun Track(player: Player, tick: State<Double>, whole: Double) = Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp), Arrangement.spacedBy(10.dp), Alignment.CenterVertically) {
    var held by remember { mutableStateOf<Float?>(null) }
    val at = run { tick.value; held?.let { it * whole } ?: player.time() }
    Words(clock(at), size = 14.sp, font = mono)
    Canvas(Modifier.weight(1f).height(48.dp)
        .semantics { contentDescription = "Place in the show"; stateDescription = clock(at); progressBarRangeInfo = ProgressBarRangeInfo((at / whole).toFloat(), 0f..1f); setProgress { player.seek(it * whole); true } }
        .pointerInput(whole) { detectTapGestures { player.seek((it.x / size.width).coerceIn(0f, 1f) * whole) } }
        .pointerInput(whole) { detectHorizontalDragGestures(onDragStart = { held = it.x / size.width }, onDragEnd = { held?.let { player.seek(it.coerceIn(0f, 1f) * whole) }; held = null }, onDragCancel = { held = null }) { change, _ -> held = (change.position.x / size.width).coerceIn(0f, 1f) } }) {
        val y = size.height / 2
        val r = 3.dp.toPx()
        drawRoundRect(Ink.velvet, Offset(0f, y - r), Size(size.width, r * 2), CornerRadius(r))
        drawRoundRect(Ink.gold, Offset(0f, y - r), Size(size.width * (at / whole).toFloat(), r * 2), CornerRadius(r))
        drawCircle(Ink.gold, 9.dp.toPx(), Offset(size.width * (at / whole).toFloat(), y))
    }
    Words(clock(whole), size = 14.sp, font = mono)
}

/** The whole script beside the picture, when there is room. Tapping a line goes there. */
@Composable private fun Lines(show: Show, player: Player, tick: State<Double>, modifier: Modifier) {
    val lines = remember(show.id) { show.cues.filter { it.end > it.start && (it.who.isNotEmpty() || it.effect != null && it.effect != Effects.OFF && it.effect != Effects.NONE) } }
    val now by remember(show.id) { derivedStateOf { tick.value; lines.indexOfLast { it.start <= player.time() } } }
    val list = rememberLazyListState()
    LaunchedEffect(now) { if (now >= 0) list.animateScrollToItem(maxOf(0, now - 2)) }
    LazyColumn(modifier, list, verticalArrangement = Arrangement.spacedBy(6.dp)) {
        itemsIndexed(lines) { i, cue ->
            Column(Modifier.fillMaxWidth().clip(round).background(if (i == now) Ink.velvet else Ink.night).clickable { player.seek(cue.start) }.padding(10.dp)) {
                if (cue.who.isNotEmpty()) Words(cue.who, size = 13.sp, bold = true, color = Ink.gold)
                Words(if (cue.who.isEmpty()) "[${cue.text}]" else cue.text, color = if (cue.who.isEmpty()) Ink.gold else Ink.cream)
            }
        }
    }
}
