// The wait is part of the show: the story lands line by line, big then shrinking away, and then the voices step up to the microphone.
// Everything on it really happened. After writer-test/ios/StudioView.swift.
package com.jbrick2070.storyster.ui

import android.graphics.Paint
import androidx.activity.compose.BackHandler
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.wrapContentHeight
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.semantics
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jbrick2070.storyster.App
import com.jbrick2070.storyster.story.At
import com.jbrick2070.storyster.story.LineKind
import com.jbrick2070.storyster.story.LogLine
import com.jbrick2070.storyster.story.Studio
import kotlinx.coroutines.delay
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

@Composable fun Making(app: App) {
    val studio = app.studio
    val calm = calm()
    val little = LocalConfiguration.current.screenHeightDp < 500   // the outside of a closed flip phone
    KeepAwake(studio.making)
    var stopping by remember { mutableStateOf(false) }
    BackHandler { if (studio.making) stopping = true else studio.home() }
    LaunchedEffect(studio.at) {   // straight to the show it made
        if (studio.at == At.Ready) { delay(900); val id = studio.made; studio.home(); app.nav.home(); id?.let { app.nav.go(Place.Theater(it)) } }
    }
    Box(Modifier.fillMaxSize().background(Ink.night)) {
        if (!calm) Rain(studio.sounds)
        Column(Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 20.dp, vertical = 12.dp), Arrangement.spacedBy(12.dp)) {
            Words(studio.title.ifEmpty { "New show" }.uppercase(), size = if (studio.title.length > 16) 22.sp else 28.sp, bold = true, color = Ink.gold, font = mono)
            Blocks(studio)
            val spoken = when (studio.at) {
                At.Failed -> studio.failure
                At.Voices -> "Recording line ${studio.takes + 1} of ${studio.lines}. ${studio.onMic?.first ?: ""}"
                At.Mixing -> "Adding music, mouths and pictures."
                else -> "Writing, ${(studio.share * 200).toInt().coerceAtMost(100) / 10 * 10} percent."
            }
            Box(Modifier.weight(1f).fillMaxWidth().clipToBounds().semantics { liveRegion = LiveRegionMode.Polite }.clearAndSetSemantics { contentDescription = spoken }) { Cascade(studio.log, calm) }
            if (studio.opening.isNotEmpty()) Words("Waking up ${studio.opening}…", color = Ink.gold)
            else if (studio.reading) Words("Reading it over…", color = Ink.gold)
            if (studio.at == At.Voices || studio.at == At.Mixing) Booth(studio, calm)
            if (studio.at == At.Failed) {
                Words(studio.failure, Modifier.heightIn(max = if (little) 96.dp else 240.dp).verticalScroll(rememberScrollState()), color = Ink.red)
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) { if (!studio.heldBack) Big("Try again", Modifier.weight(1f)) { studio.again() }; Big("Go back", Modifier.weight(1f), quiet = !studio.heldBack) { studio.home() } }
                if (studio.heldBack) Link("Report a problem", Icon.Flag) { studio.home(); app.nav.go(Place.Reporting(null, "the page where the filter stopped a show")) }
            } else {
                Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) { Clock(studio); if (studio.making) Link("Stop") { stopping = true } }
                if (!little) Small("Keep the app open while it works.")
            }
        }
    }
    if (stopping && studio.making) Sure("Stop making this show?", "Stop", "Keep going", { stopping = false }) { studio.cancel() }
}

@Composable private fun Clock(studio: Studio) {
    var now by remember { mutableLongStateOf(android.os.SystemClock.elapsedRealtime()) }
    LaunchedEffect(studio.making) { while (studio.making) { now = android.os.SystemClock.elapsedRealtime(); delay(1000) } }
    Words(clock(max(0, now - studio.began) / 1000.0), bold = true, font = mono)
}

/** One block for every step, so the bar says what is being made. */
@Composable private fun Blocks(studio: Studio) {
    val writing = studio.steps.ifEmpty { null }
    val names = (writing?.map { it.name } ?: listOf("SCRIPT")) + listOf("VOICES", "MUSIC")
    val now = when (studio.at) { At.Voices -> names.size - 2; At.Mixing -> names.size - 1; At.Ready -> names.size; else -> studio.step }
    val part = when (studio.at) { At.Voices -> studio.takes.toFloat() / max(1, studio.lines); At.Mixing -> 0.5f; else -> ((studio.share * 2 * max(1, studio.steps.size)) - studio.step).toFloat().coerceIn(0f, 1f) }
    Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(5.dp)) {
        names.forEachIndexed { i, name ->
            Column(Modifier.weight(1f), Arrangement.spacedBy(4.dp)) { Bar(if (i < now) 1f else if (i == now) part else 0f); Words(name, size = 10.sp, bold = i == now, color = if (i == now) Ink.cream else Ink.hint, font = mono, lines = 1) }
        }
    }
}

/** The newest line is big at the bottom; every new one pushes the others up and away. */
@Composable private fun Cascade(log: List<LogLine>, calm: Boolean) = Column(Modifier.fillMaxSize().wrapContentHeight(Alignment.Bottom, unbounded = true), Arrangement.spacedBy(6.dp)) {
    val seen = log.takeLast(9)
    seen.forEachIndexed { i, line ->
        key(line.id) {
            val depth by animateFloatAsState((seen.size - 1 - i).toFloat(), if (calm) snap() else tween(220), label = "depth")
            val size = 0.80f.pow(depth)
            val n = line.text.length
            val base = when { line.kind == LineKind.Step -> 34f; n > 130 -> 18f; n > 80 -> 22f; n > 40 -> 27f; else -> 32f }
            val ink = when { line.kind == LineKind.Fault -> Ink.red; line.kind == LineKind.Step || line.kind == LineKind.Sound -> Ink.gold; '█' in line.text -> Ink.sealed; else -> Ink.cream }
            Column(Modifier.fillMaxWidth().alpha(max(0.12f, size))) {
                if (line.who.isNotEmpty()) Words(line.who, size = ((if (line.kind == LineKind.Person) 30f else 15f) * max(0.5f, size)).sp, bold = true, color = Ink.gold, font = mono)
                Words(line.text, size = ((if (line.kind == LineKind.Person) 19f else base) * max(0.35f, size)).sp, bold = line.kind == LineKind.Step || line.kind == LineKind.Fault, color = ink, font = mono)
            }
        }
    }
}

/** Who is at the microphone, and the shape of the take just recorded. */
@Composable private fun Booth(studio: Studio, calm: Boolean) = Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
    Box(Modifier.fillMaxWidth().height(2.dp).background(Ink.gold))
    val mic = studio.onMic
    Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) {
        Words(mic?.first ?: if (studio.at == At.Mixing) "MIXING DESK" else "VOICE BOOTH", Modifier.weight(1f), 22.sp, true, Ink.gold, mono, lines = 1)
        if (mic != null) Words("TAKE ${min(studio.takes + 1, studio.lines)} OF ${studio.lines}, ${mic.second.uppercase()}", size = 13.sp, bold = true, font = mono)
    }
    val wave = studio.wave
    val shown by animateFloatAsState(if (wave.isEmpty()) 0f else studio.takes.toFloat(), if (calm) snap() else tween(500), label = "wave")
    Canvas(Modifier.fillMaxWidth().height(if (LocalConfiguration.current.screenHeightDp < 500) 40.dp else 72.dp)) {
        val through = 1 - (studio.takes - shown).coerceIn(0f, 1f)
        val each = this.size.width / max(1, wave.size)
        wave.forEachIndexed { i, v -> if (i <= through * wave.size) { val h = max(3f, min(1f, v * 1.7f) * this.size.height); drawRect(Ink.gold, Offset(i * each, (this.size.height - h) / 2), Size(max(1f, each - 2), h)) } }
        if (wave.isEmpty()) drawRect(Ink.gold.copy(alpha = 0.5f), Offset(0f, this.size.height / 2 - 1), Size(this.size.width, 3f))
    }
}

/** The very sounds the voice was just given, falling behind everything. */
@Composable private fun Rain(sounds: String) {
    val symbols = sounds.filter { it != ' ' }
    if (symbols.isEmpty()) return
    val time = frames(true, 12)
    val paint = remember { Paint(Paint.ANTI_ALIAS_FLAG).apply { typeface = android.graphics.Typeface.MONOSPACE; textAlign = Paint.Align.CENTER } }
    Canvas(Modifier.fillMaxSize()) {
        val t = time.value
        paint.textSize = 18.sp.toPx()
        drawIntoCanvas { c ->
            for (column in 0 until 11) for (k in 0 until 7) {
                val y = ((t * (46 + column * 37 % 50) + column * 173) % (size.height / density + 260) - k * 26) * density
                paint.color = Ink.gold.copy(alpha = 0.15f - k * 0.02f).let { android.graphics.Color.argb(it.alpha, it.red, it.green, it.blue) }
                c.nativeCanvas.drawText(symbols[(column * 5 + k) % symbols.length].toString(), (column + 0.5f) * size.width / 11, y.toFloat(), paint)
            }
        }
    }
}
