// Draws any moment of a show: the phone's screen, a movie file and the poster all come from here, so they cannot differ.
// Shadow theater draws the picture; the title, the captions and the credits go over it, last. From writer-test/ios/Projector.swift and Shadow.swift.
package com.jbrick2070.storyster.look

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import com.jbrick2070.storyster.sound.Dice
import com.jbrick2070.storyster.story.Script
import com.jbrick2070.storyster.story.Show
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/** time: in the show; into: in the shot; share: how far through the shot, 0 to 1. calm: no flicker, flashes or camera moves. */
class Moment(val time: Double, val into: Double, val share: Double, val speaker: String, val loud: Double, val open: Double, val calm: Boolean)

/** One sheet of the picture, on a stage 1600 wide and 900 tall. A still one is drawn once for its shot and kept. */
class Layer(val still: Boolean = false, val draw: (Paper, Moment) -> Unit)

/** Paper people in front of a lit room, drawn from the show's own words with no picture model, so it works for every show on every phone. */
class Shadow(private val script: Script, private val reel: Reel, private val sprites: Map<String, Bitmap>) {
    private val troupe = Figure.troupe(script.cast)
    private val order = script.cast.withIndex().associate { it.value.name to it.index }

    fun layers(shot: Shot): List<Layer>? {
        val scene = shot.scene?.let { script.scenes.getOrNull(it) }
        val place = scene?.let { PaperSet(Director.placeWords(it), shot.weather) }
        val light = place?.light ?: Tint.lamp
        fun backdrop(zoom: Double, x: Double, dim: Double): List<Layer> = if (place == null) listOf(curtain) else
            listOf(Layer(true) { c, _ ->
                c.save(); c.move(800, 430); c.scale(zoom, zoom); c.move(-min(max(x, 800 / zoom), 1600 - 800 / zoom), -min(max(430.0, 430 / zoom), 900 - 470 / zoom)); place.draw(c); c.restore()
                c.flood(Tint.plum, dim)
                c.shade(listOf(Stop(0, Tint.ink, 0.42), Stop(0.16, Tint.ink, 0), Stop(0.84, Tint.ink, 0), Stop(1, Tint.ink, 0.42)), p(0, 0), p(1600, 0))   // darker toward the sides, like a little theater
            }) + (if (place.outdoors && shot.weather.isNotEmpty()) listOf(weather(shot.weather)) else emptyList()) + (if (place.storm) listOf(lightning) else if (place.fire) listOf(flicker) else emptyList())
        return when (shot.kind) {
            ShotKind.Title -> listOf(curtain, radio(585.0, 0.5, Tint.lamp))
            ShotKind.Credits -> listOf(curtain, radio(560.0, 0.9, Tint.lamp, reel.roll))
            ShotKind.Radio -> backdrop(1.25, 800.0, 0.5) + radio(480.0, 1.25, light)
            ShotKind.Object -> { val shape = scene?.let { PaperThing.shape(it.`object`) } ?: return null; backdrop(2.1, 640.0, 0.45) + thing(shape, light) }
            ShotKind.Wide -> {
                val who = shot.seen.filter { it in troupe }.take(3)
                val spots = listOf(emptyList(), listOf(600), listOf(500, 1100), listOf(350, 800, 1250))[who.size]
                backdrop(1.0, 800.0, 0.08) + who.mapIndexed { i, name -> actor(name, spots[i].toDouble(), i == 0, 1.14, light) }
            }
            ShotKind.Two -> backdrop(1.45, 800.0, 0.2) + shot.seen.filter { it in troupe }.take(2).mapIndexed { i, name -> actor(name, if (i == 0) 500.0 else 1100.0, i == 0, 1.85, light) }
            ShotKind.Close -> {
                val name = shot.seen.firstOrNull { it in troupe } ?: return null
                val left = (order[name] ?: 0) % 2 == 0
                backdrop(1.9, if (left) 980.0 else 620.0, 0.28) + actor(name, if (left) 690.0 else 910.0, left, 2.75, light)
            }
        }
    }

    /** Heads are kept at the same height whatever the person's size, except when all of them can be seen. */
    private fun actor(name: String, x: Double, right: Boolean, size: Double, light: Tint): Layer {
        sprites[name]?.let { return dots(it, name, x, right, size, light) }
        val figure = troupe.getValue(name)
        val floor = if (size < 1.5) 726.0 else (if (size < 2.3) 176 else 150) + (if (figure.body == Figure.Body.person) 505 * figure.height else 430.0) * size
        val phase = (order[name] ?: 0) * 1.7
        return Layer { c, now ->
            val talking = now.speaker == name
            val lit = if (talking) 1.0 else if (now.speaker.isEmpty()) 0.6 else 0.12
            val breath = sin(now.time * 1.6 + phase)
            if (talking) c.glow(p(x, floor - 330 * size * figure.height), 300 * size, light, 0.62 + 0.2 * now.loud)
            val lift = if (talking && !now.calm) 0.35 + 0.35 * sin(now.time * 2.1 + phase) * min(1.0, now.loud * 2 + 0.2) else if (talking) 0.4 else 0.0
            c.at(x, floor, if (right) size else -size, size * (1 + 0.004 * breath)) { figure.draw(c, Pose(if (talking) now.open else 0.0, lift, if (now.calm) 0.0 else breath * (if (talking) 1.4 else 0.6), lit, light)) }
        }
    }

    /** A pixel actor hops on the words, because sixteen dots have no jaw. */
    private fun dots(image: Bitmap, name: String, x: Double, right: Boolean, size: Double, light: Tint): Layer {
        val side = 300 * size
        val floor = if (size < 1.5) 716.0 else if (size < 2.3) 740.0 else 800.0
        val phase = (order[name] ?: 0) * 1.7
        val paint = Paint().apply { isFilterBitmap = false }   // no smoothing: every dot stays square
        return Layer { c, now ->
            val talking = now.speaker == name
            val hop = if (now.calm) 0.0 else if (talking) now.loud * 0.07 * side else sin(now.time * 1.6 + phase) * 0.008 * side
            c.fill(Cut.oval(x, floor, side * 0.36, side * 0.05), Tint.ink, 0.5)
            if (talking) c.glow(p(x, floor - side / 2), side * 0.75, light, 0.5 + 0.2 * now.loud)
            paint.alpha = if (talking || now.speaker.isEmpty()) 255 else 150
            c.save(); c.move(x, floor - hop); c.scale(if (right) 1 else -1, 1)
            c.canvas.drawBitmap(image, null, RectF((-side / 2).toFloat(), (-side).toFloat(), (side / 2).toFloat(), 0f), paint)
            c.restore()
        }
    }

    private val curtain = Layer(true) { c, _ ->
        c.shade(listOf(Stop(0, Tint(0x2A1649), 1), Stop(1, Tint.ink, 1)), p(0, 0), p(0, 900)); c.glow(p(800, 380), 900, Tint(0x7A4BB5), 0.65)
        for (i in 0 until 20) { val x = i * 84.0 - 20; c.inside(Cut.box(x, 0, 84, 812)) { c.shade(listOf(Stop(0, Tint.ink, 0.34), Stop(0.45, Tint(0x9C82C9), 0.1), Stop(1, Tint.ink, 0.34)), p(x, 0), p(x + 84, 0)) } }
        for (s in ds(-1, 1)) { val e = if (s < 0) 0.0 else 1600.0
            for (k in 0 until 4) { val a = e - s * k * 62; c.sheet(Cut.blob(listOf(p(e + s * 60, -30), p(a - s * 120, -30), p(a - s * 86, 330), p(a - s * 20, 620), p(a - s * 74, 940), p(e + s * 60, 940))), Tint(0x6E2C5A).mix(Tint.plum, 0.25 + (3 - k) * 0.12), Tint.lamp, V(-s * 5, 0), 0.35) } }
        c.sheet(Cut.blob(listOf(p(-60, -60), p(1660, -60), p(1660, 70), p(1400, 128), p(1200, 78), p(1000, 134), p(800, 84), p(600, 134), p(400, 78), p(200, 128), p(-60, 70))), Tint(0x6E2C5A).mix(Tint.plum, 0.3), Tint.gold, V(0, 7), 0.8)
        c.fill(Cut.box(0, 812, 1600, 90), Tint.ink); c.fill(Cut.box(0, 806, 1600, 7), Tint.gold, 0.7)
    }

    /** The announcer has no body, only a set that glows with the voice. */
    private fun radio(y: Double, size: Double, light: Tint, until: Double = Double.MAX_VALUE) = Layer { c, now ->
        if (now.time >= until) return@Layer
        val on = if (now.speaker == Script.ANNOUNCER) now.loud else 0.0
        c.glow(p(800, y - 30 * size), 520 * size, light, 0.35 + 0.55 * on)
        if (!now.calm) for (i in 0 until 3) { val r = (now.time * 0.45 + i / 3.0) % 1; c.line(Cut.oval(800, y - 30 * size, (190 + 260 * r) * size, (190 + 260 * r) * size), light, 5, on * (1 - r) * 0.7) }
        c.fill(Cut.box(800 - 330 * size, y + 178 * size, 660 * size, 26 * size, 6), Tint(0x1F1138))
        c.at(800, y, size) { PaperThing.draw(c, "radio", light); c.fill(Cut.blob(listOf(p(-120, 20), p(-116, -70), p(0, -150), p(116, -70), p(120, 20))), Tint(0xFFF2CC), 0.65 * on) }
    }

    private fun thing(shape: String, light: Tint) = Layer { c, now ->
        c.inside(Cut.poly(listOf(p(690, -20), p(910, -20), p(1250, 900), p(350, 900)))) { c.shade(listOf(Stop(0, light, 0.42), Stop(1, light, 0.04)), p(0, 0), p(0, 800)) }
        c.glow(p(800, 390), 480, light, 0.65)
        c.at(800, 390, 1.25 + if (now.calm) 0.0 else 0.08 * now.share, turn = if (now.calm) 0.0 else sin(now.time * 0.7) * 0.05) { PaperThing.draw(c, shape, light) }
    }

    private fun weather(kind: String) = Layer { c, now ->
        val t = if (now.calm) 0.0 else now.time
        val dice = Dice(kind)
        fun part(n: Double) = (n % 1 + 1) % 1
        when (kind) {
            "rain" -> { val path = Path(); repeat(130) { val x = dice.pick(1800) - 100.0; val y = part(dice.pick(1000) / 1000.0 + t * (1.3 + dice.pick(40) / 100.0)) * 980 - 60; path.moveTo((x - y * 0.12).toFloat(), y.toFloat()); path.lineTo((x - y * 0.12 - 6).toFloat(), (y + 46).toFloat()) }; c.line(path, Tint.cream, 2.5, 0.36) }
            "snow" -> { val path = Path(); repeat(110) { val s = 3f + dice.pick(5); val x = dice.pick(1600).toDouble(); val y = part(dice.pick(1000) / 1000.0 + t * (0.05 + dice.pick(50) / 1000.0)) * 960 - 30; path.addCircle((x + sin(t + x) * 22).toFloat(), y.toFloat(), s, Path.Direction.CW) }; c.fill(path, Tint.cream, 0.8) }
            else -> for (i in 0 until 5) { c.save(); c.move(part(i * 0.23 + t * 0.012) * 2400 - 400, 560 + i % 3 * 60); c.scale(3.2, 0.6); c.glow(p(0, 0), 240, Tint(0xCFC3E6), 0.42); c.restore() }
        }
    }
    private val lightning = Layer { c, now -> val t = now.time % 9.7; if (!now.calm && t < 0.35) c.flood(Tint(0xE4DAF5), 0.38 * (1 - t / 0.35)) }   // one soft flash, never a strobe
    private val flicker = Layer { c, now -> c.glow(p(300, 640), 760, Tint(0xFFB45C), if (now.calm) 0.14 else 0.14 + 0.04 * sin(now.time * 5.1) + 0.03 * sin(now.time * 8.3)) }
}

/** Not for two threads at once. */
class Projector(private val show: Show, private val mouths: Mouths?, sprites: Map<String, Bitmap>, private val bold: Typeface, private val narrow: Typeface, shape: Shape = Shape.Wide) {
    val reel = Reel(show, shape)
    private val shadow = Shadow(show.script, reel, sprites)
    private class Drawn(val shot: Shot, val still: Bitmap?, val size: Int, val moving: List<Layer>)
    private val kept = java.util.concurrent.ConcurrentHashMap<Int, Drawn>()
    private val soft = Paint(Paint.FILTER_BITMAP_FLAG)
    private val ink = Paint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG)
    private val stage = RectF(0f, 0f, WIDE, TALL)

    /** An object nobody can draw: whoever is speaking, or the room, is shown instead. */
    private fun settled(shot: Shot): Pair<Shot, List<Layer>> {
        shadow.layers(shot)?.let { return shot to it }
        val who = show.cues[shot.first].who
        val other = if (show.script.cast.any { it.name == who && !it.look.isNullOrEmpty() }) shot.copy(kind = ShotKind.Close, seen = listOf(who)) else shot.copy(kind = ShotKind.Wide, seen = emptyList())
        return other to (shadow.layers(other) ?: emptyList())
    }

    /** lift: how far captions over the picture are moved up, by a share of its height, out of the way of buttons. */
    fun draw(canvas: Canvas, width: Int, height: Int, time: Double, captions: Boolean = true, calm: Boolean = false, lift: Double = 0.0) {
        val c = Paper(canvas)
        canvas.drawColor(Tint.night.argb())
        // A wide frame is all picture. Any other shape has the picture on top, closer in, and the words under it. Nothing that matters is
        // ever in the 200 at either side, so a narrow frame can leave those off and have a bigger picture.
        val w = width.toDouble(); val h = height.toDouble()
        val full = w / h > 1.6
        val high = if (full) h else min(w * 3 / 4, h * 0.66)
        val top = if (h > w * 1.1) (h - high) * 0.2 else 0.0
        val words = if (full) Box(w * 0.1, h * (0.775 - lift), w * 0.8, h * 0.19) else Box(w * 0.05, top + high + w * 0.03, w * 0.9, h - top - high - w * 0.06)
        val part = reel.part(time)
        val n = reel.parts.indexOf(part)
        val into = max(0.0, time - part.start)
        val length = max(0.01, part.end - part.start)
        val cue = show.cues.lastOrNull { it.start <= time }?.takeIf { time < it.end && it.who.isNotEmpty() }
        val now = Moment(time, into, min(1.0, into / length), cue?.who ?: "", if (cue == null) 0.0 else mouths?.loud(time) ?: 0.5, if (cue == null) 0.0 else mouths?.open(time) ?: (0.5 + 0.5 * sin(time * 17)), calm)
        canvas.save()
        canvas.clipRect(0f, top.toFloat(), width.toFloat(), (top + high).toFloat())
        c.move(w / 2 - WIDE / 2 * high / TALL, top); c.scale(high / TALL, high / TALL)
        val one = kept[n]?.takeIf { it.size == high.toInt() } ?: bake(n, part.shot, high.toInt(), now)
        canvas.save()
        if (!calm) camera(c, one.shot, now, min(1.0, length / 6))   // a short shot moves less
        one.still?.let { canvas.drawBitmap(it, null, stage, soft) }
        one.moving.forEach { it.draw(c, now) }
        canvas.restore()
        if (one.shot.kind == ShotKind.Title) title(c, now)
        if (one.shot.kind == ShotKind.Credits && time > reel.roll) credits(c, time - reel.roll)
        // Each cut to another place comes up from dark; cuts inside a scene are plain.
        if (into < 0.5 && (n == 0 || reel.parts[n - 1].shot.scene != part.shot.scene || part.shot.kind == ShotKind.Credits)) c.flood(Tint.ink, 1 - into / 0.5)
        canvas.restore()
        if (captions) reel.caption(time)?.let { write(c, it, words, full) }
    }

    /** Draws the next shot's room ahead of time, so the cut to it is smooth. Safe beside `draw`, from another thread. */
    fun ahead(time: Double) {
        val high = kept.values.firstOrNull()?.size ?: return
        val n = reel.parts.indexOf(reel.part(time)) + 1
        reel.parts.getOrNull(n)?.let { if (kept[n]?.size != high) bake(n, it.shot, high, Moment(it.start, 0.0, 0.0, "", 0.0, 0.0, false)) }
    }

    private fun bake(n: Int, asked: Shot, high: Int, now: Moment): Drawn {
        val (shot, layers) = settled(asked)
        val still = layers.takeWhile { it.still }
        val image = if (still.isEmpty()) null else Bitmap.createBitmap((high * 16 / 9 * 1.07).toInt().coerceAtLeast(1), (high * 1.07).toInt().coerceAtLeast(1), Bitmap.Config.ARGB_8888).also { map ->   // a little larger, for when the camera moves in
            val c = Paper(Canvas(map))
            c.scale(map.width / WIDE, map.height / TALL)
            still.forEach { it.draw(c, now) }
        }
        kept.keys.removeAll { abs(it - n) > 1 }   // no more than this one and its neighbors
        return Drawn(shot, image, high, layers.drop(still.size)).also { kept[n] = it }
    }

    private fun camera(c: Paper, shot: Shot, now: Moment, pace: Double) {
        val s = now.share
        val ease = s * s * (3 - 2 * s)
        val zoom = when (shot.move) { Move.Hold -> 1.0; Move.Closer -> 1 + 0.07 * ease * pace; Move.Back -> 1.07 - 0.07 * ease * pace; else -> 1.06 }
        val slide = when (shot.move) { Move.Left -> 34 * (1 - 2 * ease) * pace; Move.Right -> -34 * (1 - 2 * ease) * pace; else -> 0.0 }
        c.move(800 + slide, 420); c.scale(zoom, zoom); c.move(-800, -420)
    }

    // Words

    private fun width(text: String, face: Typeface, size: Double): Double { ink.typeface = face; ink.textSize = size.toFloat(); return ink.measureText(text).toDouble() }
    /** One line whose letters stand on `y`, centered on `x` or starting there. */
    private fun put(c: Paper, text: String, face: Typeface, size: Double, tint: Tint, x: Double, y: Double, left: Boolean = false, alpha: Double = 1.0) {
        val from = if (left) x else x - width(text, face, size) / 2
        ink.typeface = face; ink.textSize = size.toFloat(); ink.color = tint.argb(alpha)
        c.canvas.drawText(text, from.toFloat(), y.toFloat(), ink)
    }
    /** The biggest size up to `size` at which every line fits. */
    private fun fit(lines: List<String>, face: Typeface, size: Double, room: Double) = min(size, lines.minOfOrNull { size * room / max(1.0, width(it, face, size)) } ?: size)

    private fun write(c: Paper, caption: Caption, box: Box, plate: Boolean) {
        val size = fit(caption.lines, bold, if (plate) box.h * 0.27 else min(box.h * 0.2, box.w * 0.074), box.w * 0.94)
        val step = size * 1.24
        val name = size * 0.62
        val sound = caption.who.isEmpty()
        val tall = step * caption.lines.size + if (sound) 0.0 else name * 1.5
        val top = if (plate) box.bottom - tall else box.y + size * 0.3
        val middle = box.x + box.w / 2
        if (plate) {
            val wide = max(caption.lines.maxOf { width(it, bold, size) }, width(caption.who, narrow, name)) + size * 1.3
            c.fill(Cut.box(middle - wide / 2, top - size * 0.34, wide, tall + size * 0.62, size * 0.3), Tint.ink, 0.78)
        }
        if (!sound) put(c, caption.who, narrow, name, Tint.gold, middle, top + name)
        caption.lines.forEachIndexed { i, line -> put(c, line, bold, size, if (sound) Tint.gold else Tint.cream, middle, top + (if (sound) 0.0 else name * 1.5) + step * i + size * 0.86) }
    }

    private fun title(c: Paper, now: Moment) {
        val lines = Reel.wrap(show.title.uppercase(), (show.title.length / 2 + 3).coerceIn(12, 20))
        val size = fit(lines, narrow, if (lines.size > 2) 104.0 else 138.0, 1060.0)
        val step = size * 1.02
        val top = 330 - step * lines.size / 2
        val shown = min(1.0, now.into / 1.2)
        lines.forEachIndexed { i, line -> put(c, line, narrow, size, Tint.lamp, 800.0, top + step * i + size * 0.86, alpha = shown) }
        c.fill(Cut.box(800 - 190 * shown, top + step * lines.size + 26, 380 * shown, 5, 2), Tint.gold, shown)
    }

    /** Everybody's name, all at once, at a size that fits. */
    private fun credits(c: Paper, into: Double) {
        val shown = min(1.0, into / 0.6)
        c.flood(Tint.ink, 0.5 * shown)
        val rows = reel.credits.map { it.job.uppercase() to Reel.wrap(it.name, 46) }
        val count = rows.sumOf { it.second.size }
        if (count == 0) return
        val step = min(66.0, 720.0 / count)
        val size = min(step * 0.72, rows.flatMap { it.second }.minOf { step * 0.72 * 800 / max(800.0, width(it, bold, step * 0.72)) })
        var y = 450 - step * count / 2 + step * 0.72
        for ((job, names) in rows) {
            put(c, job, narrow, size * 0.86, Tint.gold, 510 - width(job, narrow, size * 0.86), y, true, shown)
            for (name in names) { put(c, name, bold, size, Tint.cream, 550.0, y, true, shown); y += step }
        }
    }

    companion object { const val WIDE = 1600f; const val TALL = 900f }
}
