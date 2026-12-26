// The house look: deep purple with a worn, brassy gold. Colors, letters, icons and the few controls every page is built from.
package com.jbrick2070.storyster.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsFocusedAsState
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.vector.PathParser
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

object Ink {
    val night = Color(0xFF170A2B); val panel = Color(0xFF2A1649); val velvet = Color(0xFF4B2A85); val mat = Color(0xFF5A4389)   // from the back forward
    val gold = Color(0xFFDDB65C); val cream = Color(0xFFF1E7D3); val hint = Color(0xFFB5A6CC); val red = Color(0xFFFF9A8A); val sealed = Color(0xFF7A6594)
}
val round = RoundedCornerShape(14.dp)
val mono = FontFamily.Monospace

@Composable fun Words(text: String, modifier: Modifier = Modifier, size: TextUnit = 17.sp, bold: Boolean = false, color: Color = Ink.cream, font: FontFamily = FontFamily.Default, center: Boolean = false, lines: Int = Int.MAX_VALUE) =
    BasicText(text, modifier, TextStyle(color = color, fontSize = size, lineHeight = size * 1.35, fontWeight = if (bold) FontWeight.Bold else FontWeight.Normal, fontFamily = font, textAlign = if (center) TextAlign.Center else TextAlign.Unspecified), maxLines = lines, overflow = TextOverflow.Ellipsis)
@Composable fun Title(text: String, modifier: Modifier = Modifier) = Words(text.uppercase(), modifier.semantics { heading() }, 32.sp, true, Ink.gold, mono)
@Composable fun Heading(text: String, modifier: Modifier = Modifier) = Words(text, modifier.semantics { heading() }, 20.sp, true)
@Composable fun Small(text: String, modifier: Modifier = Modifier, color: Color = Ink.hint) = Words(text, modifier, 14.sp, color = color)

/** Shapes from Google's Material Icons, Apache 2.0, on a 24 by 24 sheet. */
enum class Icon(private val shape: String) {
    Play("M8 5v14l11-7z"), Pause("M6 19h4V5H6v14zm8-14v14h4V5h-4z"), Back("M20 11H7.83l5.59-5.59L12 4l-8 8 8 8 1.41-1.41L7.83 13H20v-2z"), Next("M10 6L8.59 7.41 13.17 12l-4.58 4.59L10 18l6-6z"),
    Close("M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"),
    Share("M18 16.08c-.76 0-1.44.3-1.96.77L8.91 12.7c.05-.23.09-.46.09-.7s-.04-.47-.09-.7l7.05-4.11c.54.5 1.25.81 2.04.81 1.66 0 3-1.34 3-3s-1.34-3-3-3-3 1.34-3 3c0 .24.04.47.09.7L8.04 9.81C7.5 9.31 6.79 9 6 9c-1.66 0-3 1.34-3 3s1.34 3 3 3c.79 0 1.5-.31 2.04-.81l7.12 4.16c-.05.21-.08.43-.08.65 0 1.61 1.31 2.92 2.92 2.92s2.92-1.31 2.92-2.92-1.31-2.92-2.92-2.92z"),
    Flag("M14.4 6L14 4H5v17h2v-7h5.6l.4 2h7V6z"), Bin("M6 19c0 1.1.9 2 2 2h8c1.1 0 2-.9 2-2V7H6v12zM19 4h-3.5l-1-1h-5l-1 1H5v2h14V4z"), Plus("M19 13h-6v6h-2v-6H5v-2h6V5h2v6h6v2z"),
    Pencil("M3 17.25V21h3.75L17.81 9.94l-3.75-3.75L3 17.25zM20.71 7.04c.39-.39.39-1.02 0-1.41l-2.34-2.34c-.39-.39-1.02-.39-1.41 0l-1.83 1.83 3.75 3.75 1.83-1.83z"),
    Book("M18 2H6c-1.1 0-2 .9-2 2v16c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2zM6 4h5v8l-2.5-1.5L6 12V4z"),
    Dice("M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zM7.5 18c-.83 0-1.5-.67-1.5-1.5S6.67 15 7.5 15s1.5.67 1.5 1.5S8.33 18 7.5 18zm0-9C6.67 9 6 8.33 6 7.5S6.67 6 7.5 6 9 6.67 9 7.5 8.33 9 7.5 9zm4.5 4.5c-.83 0-1.5-.67-1.5-1.5s.67-1.5 1.5-1.5 1.5.67 1.5 1.5-.67 1.5-1.5 1.5zm4.5 4.5c-.83 0-1.5-.67-1.5-1.5s.67-1.5 1.5-1.5 1.5.67 1.5 1.5-.67 1.5-1.5 1.5zm0-9c-.83 0-1.5-.67-1.5-1.5S15.67 6 16.5 6s1.5.67 1.5 1.5S17.33 9 16.5 9z"),
    Film("M18 4l2 4h-3l-2-4h-2l2 4h-3l-2-4H8l2 4H7L5 4H4c-1.1 0-1.99.9-1.99 2L2 18c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V4h-4z"), Lab("M7 2v2h1v14c0 2.21 1.79 4 4 4s4-1.79 4-4V4h1V2H7zm6 10h-2V4h2v8z"),
    Page("M14 2H6c-1.1 0-1.99.9-1.99 2L4 20c0 1.1.89 2 1.99 2H18c1.1 0 2-.9 2-2V8l-6-6zm2 16H8v-2h8v2zm0-4H8v-2h8v2zm-3-5V3.5L18.5 9H13z"),
    Letter("M20 4H4c-1.1 0-1.99.9-1.99 2L2 18c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V6c0-1.1-.9-2-2-2zm0 4l-8 5-8-5V6l8 5 8-5v2z"), Tick("M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"),
    Captions("M19 4H5c-1.11 0-2 .9-2 2v12c0 1.1.89 2 2 2h14c1.1 0 2-.9 2-2V6c0-1.1-.9-2-2-2zm-8 7H9.5v-.5h-2v3h2V13H11v1c0 .55-.45 1-1 1H7c-.55 0-1-.45-1-1v-4c0-.55.45-1 1-1h3c.55 0 1 .45 1 1v1zm7 0h-1.5v-.5h-2v3h2V13H18v1c0 .55-.45 1-1 1h-3c-.55 0-1-.45-1-1v-4c0-.55.45-1 1-1h3c.55 0 1 .45 1 1v1z");
    val path by lazy { PathParser().parsePathString(shape).toPath() }
    companion object { fun of(name: String) = when (name) { "dice" -> Dice; "book.closed", "scroll" -> Book; "atom" -> Lab; "film" -> Film; "newspaper" -> Page; "plus" -> Plus; else -> Pencil } }
}
@Composable fun Sign(icon: Icon, size: Dp = 24.dp, color: Color = Ink.gold, modifier: Modifier = Modifier) = Canvas(modifier.size(size)) { scale(this.size.width / 24f, androidx.compose.ui.geometry.Offset.Zero) { drawPath(icon.path, color) } }

/** A page that scrolls, never wider than is easy to read. */
@Composable fun Page(content: @Composable ColumnScope.() -> Unit) = Box(Modifier.fillMaxSize().background(Ink.night).safeDrawingPadding().imePadding(), Alignment.TopCenter) {
    Column(Modifier.widthIn(max = 720.dp).fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 12.dp), Arrangement.spacedBy(16.dp), content = content)
}

@Composable fun Big(text: String, modifier: Modifier = Modifier, icon: Icon? = null, quiet: Boolean = false, enabled: Boolean = true, press: () -> Unit) {
    val touch = remember { MutableInteractionSource() }
    val down by touch.collectIsPressedAsState()
    val focus by touch.collectIsFocusedAsState()
    val ink = if (!enabled) Ink.cream.copy(alpha = 0.75f) else if (quiet) Ink.gold else Ink.night
    Row(modifier.alpha(if (down) 0.7f else 1f).heightIn(min = 52.dp).clip(round).background(if (!enabled) Ink.velvet.copy(alpha = 0.6f) else if (quiet) Ink.panel else Ink.gold)
        .border(2.dp, if (focus) Ink.cream else Color.Transparent, round).clickable(touch, null, enabled, role = Role.Button, onClick = press).padding(horizontal = 16.dp, vertical = 8.dp), Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally), Alignment.CenterVertically) {
        if (icon != null) Sign(icon, 22.dp, ink)
        Words(text, bold = true, color = ink, center = true, lines = 2)
    }
}

/** A round place to press with only a picture on it. */
@Composable fun Press(icon: Icon, says: String, modifier: Modifier = Modifier, color: Color = Ink.gold, enabled: Boolean = true, press: () -> Unit) =
    Box(modifier.size(48.dp).clip(RoundedCornerShape(24.dp)).clickable(enabled = enabled, role = Role.Button, onClick = press).semantics { contentDescription = says }, Alignment.Center) { Sign(icon, 24.dp, if (enabled) color else Ink.sealed) }

/** Words to press. */
@Composable fun Link(text: String, icon: Icon? = null, color: Color = Ink.gold, press: () -> Unit) =
    Row(Modifier.heightIn(min = 48.dp).clip(round).clickable(role = Role.Button, onClick = press).padding(horizontal = 4.dp), Arrangement.spacedBy(8.dp), Alignment.CenterVertically) { if (icon != null) Sign(icon, 20.dp, color); Words(text, size = 16.sp, bold = true, color = color) }

@Composable fun Panel(modifier: Modifier = Modifier, chosen: Boolean = false, press: (() -> Unit)? = null, content: @Composable RowScope.() -> Unit) =
    Row(modifier.fillMaxWidth().clip(round).background(if (chosen) Ink.velvet else Ink.panel).border(2.dp, if (chosen) Ink.gold else Color.Transparent, round).let { if (press == null) it else it.clickable(role = Role.Button, onClick = press) }.padding(14.dp), Arrangement.spacedBy(12.dp), Alignment.CenterVertically, content)

/** One of a few answers. */
@Composable fun Choice(text: String, chosen: Boolean, modifier: Modifier = Modifier, enabled: Boolean = true, press: () -> Unit) =
    Box(modifier.heightIn(min = 48.dp).clip(round).background(if (chosen) Ink.velvet else Ink.panel).border(2.dp, if (chosen) Ink.gold else Color.Transparent, round).clickable(enabled = enabled, role = Role.RadioButton, onClick = press).semantics { selected(chosen) }.padding(horizontal = 14.dp, vertical = 10.dp), Alignment.Center) { Words(text, size = 15.sp, bold = true, center = true, color = if (enabled) Ink.cream else Ink.sealed) }
private fun androidx.compose.ui.semantics.SemanticsPropertyReceiver.selected(on: Boolean) = set(androidx.compose.ui.semantics.SemanticsProperties.Selected, on)

@Composable fun Field(value: String, change: (String) -> Unit, prompt: String, says: String, modifier: Modifier = Modifier, lines: Int = 1, most: Int = 2000) {
    val touch = remember { MutableInteractionSource() }
    val focus by touch.collectIsFocusedAsState()
    Column(modifier, Arrangement.spacedBy(6.dp)) { Small(says, color = Ink.cream); BasicTextField(value, { change(it.take(most)) }, Modifier.fillMaxWidth(), textStyle = TextStyle(color = Ink.cream, fontSize = 17.sp, lineHeight = 23.sp), singleLine = lines == 1, minLines = lines, maxLines = if (lines == 1) 1 else lines * 3, cursorBrush = SolidColor(Ink.gold), interactionSource = touch) { inner ->
        Box(Modifier.clip(round).background(Ink.panel).border(2.dp, if (focus) Ink.gold else Ink.velvet, round).padding(14.dp)) { if (value.isEmpty()) Words(prompt, color = Ink.hint); inner() }
    } }
}

/** Asks before something that cannot be taken back. */
@Composable fun Sure(words: String, yes: String, no: String = "Keep it", close: () -> Unit, act: () -> Unit) = androidx.compose.ui.window.Dialog(close) {
    Column(Modifier.widthIn(max = 420.dp).clip(round).background(Ink.velvet).padding(20.dp), Arrangement.spacedBy(16.dp)) {
        Words(words)
        Big(yes, Modifier.fillMaxWidth()) { close(); act() }
        Big(no, Modifier.fillMaxWidth(), quiet = true, press = close)
    }
}

@Composable fun Bar(share: Float, modifier: Modifier = Modifier) = Box(modifier.fillMaxWidth().heightIn(min = 8.dp).clip(RoundedCornerShape(4.dp)).background(Ink.velvet)) { Box(Modifier.fillMaxWidth(share.coerceIn(0f, 1f)).heightIn(min = 8.dp).background(Ink.gold)) }

fun clock(t: Double) = "%d:%02d".format(t.toInt() / 60, t.toInt() % 60)
