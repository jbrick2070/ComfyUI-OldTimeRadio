// The places and the things, cut from paper. A place is worked out from its words, so every story gets a room that fits, with no AI.
// The same shapes as writer-test/ios/Sets.swift.
@file:Suppress("NAME_SHADOWING", "EnumEntryName")
package com.jbrick2070.storyster.look

import android.graphics.Path
import com.jbrick2070.storyster.sound.Dice
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

class PaperSet(private val seed: String, weather: String = "") {
    enum class Kind { parlor, bedroom, kitchen, office, hall, cellar, attic, shop, space, engine, train, platform, street, sea, heath, forest, plain }
    enum class Hour { night, dawn, day, dusk }
    private fun has(any: String) = Regex("\b($any)\b", RegexOption.IGNORE_CASE).containsMatchIn(seed)
    val kind = rows.firstOrNull { has(it.second) }?.first ?: Kind.plain
    val hour = when {
        has("night|midnight|moon|moonlit|moonlight|stars|past three") -> Hour.night
        has("dawn|sunrise|morning") -> Hour.dawn
        has("dusk|sunset|evening|twilight|fading") -> Hour.dusk
        has("day|daylight|noon|sunlight|sunny|sun|afternoon|bright|green") -> Hour.day
        has("dark|gloomy|candle") -> Hour.night
        else -> Hour.dusk
    }
    val fire = has("fire|fireplace|hearth|candle|lantern|torch")
    val storm = has("storm|lightning|thunder") && weather != "snow"
    val outdoors get() = kind in setOf(Kind.platform, Kind.street, Kind.sea, Kind.heath, Kind.forest)
    private val sky = when (hour) {
        Hour.night -> Sky(Tint(0x1A1038), Tint(0x5B3E93))
        Hour.dawn -> Sky(Tint(0x53398A), Tint(0xF0B98A))
        Hour.day -> Sky(Tint(0x8E7CC4), Tint(0xF6E3B4))
        Hour.dusk -> Sky(Tint(0x35206A), Tint(0xD98F62))
    }
    private class Sky(val top: Tint, val low: Tint)
    /** What catches the edge of every figure. */
    val light = if (hour == Hour.night && !fire) Tint(0xE4DAF5) else Tint(0xF6D88F)

    /** 1600 by 900, with the floor at 712. The bottom fifth is left plain for captions. */
    fun draw(c: Paper) {
        var dice = Dice(seed)
        val far = sky.low.mix(Tint.velvet, 0.55); val wall = Tint(0x5A3E94).mix(sky.low, if (hour == Hour.day) 0.34 else if (hour == Hour.night) 0.04 else 0.18); val mid = Tint(0x3A2468); val near = Tint(0x1F1138); val f = floor
        fun heaven(box: Box, dice: Dice) {
            c.inside(Cut.rect(box)) {
                c.shade(listOf(Stop(0, sky.top, 1), Stop(0.62, sky.top.mix(sky.low, 0.6), 1), Stop(1, sky.low, 1)), from = p(box.x, box.y), to = p(box.x, box.bottom))
                if (hour == Hour.night) { for (i0 in 0 until (box.w / 14).toInt()) { val s = 1 + (dice.pick(3)).toDouble() * 0.7; c.fill(Cut.oval(box.x + (dice.pick(1000)).toDouble() / 1000 * box.w, box.y + (dice.pick(1000)).toDouble() / 1000 * box.h * 0.75, s, s), Tint.cream, 0.75) } }
                val round = p(box.x + box.w * 0.72, box.y + box.h * (if (hour == Hour.dawn || hour == Hour.dusk) 0.62 else 0.3)); val r = min(box.w, box.h) * 0.12
                c.glow(round, r * 5, light, 0.55); c.fill(Cut.oval(round.x, round.y, r, r), if (hour == Hour.night) Tint(0xF3EBFA) else Tint(0xFFEFC4))
            }
        }
        fun ground(t: Tint) { c.inside(Cut.box(0, f, 1600, 188)) { c.shade(listOf(Stop(0, t, 1), Stop(1, Tint.ink, 1)), from = p(0, f), to = p(0, 900)) } }
        fun floorBoards(t: Tint) { c.inside(Cut.box(0, f, 1600, 188)) { ground(t); for (i in -8..8) { c.line(Cut.poly(listOf(p(800 + (i).toDouble() * 105, f), p(800 + (i).toDouble() * 210, 900))), Tint.ink, 3, 0.35) } }; c.fill(Cut.box(0, f - 4, 1600, 8), near) }
        fun walls(t: Tint, stripes: Boolean = false) {
            c.shade(listOf(Stop(0, t.mix(Tint.ink, 0.35), 1), Stop(0.55, t, 1), Stop(1, t.mix(Tint.ink, 0.25), 1)), from = p(0, 0), to = p(0, f))
            if (stripes) { for (i in 0 until 27) { c.fill(Cut.box((i).toDouble() * 62, 0, 22, f), Tint.cream, 0.045) } }
        }
        fun skyline(b: Box) {
            val base = b.bottom; var x = b.x - 10
            while (x < b.right) { val w = 26 + (dice.pick(44)).toDouble(); val h = b.h * (0.12 + (dice.pick(20)).toDouble() / 100); c.fill(Cut.poly(listOf(p(x, base), p(x, base - h), p(x + w / 2, base - h - (dice.pick(2)).toDouble() * 20), p(x + w, base - h), p(x + w, base))), far.mix(Tint.ink, 0.3)); x += w - 2 }
        }
        fun window(x: Number, y: Number, w: Number, h: Number, panes: Pair<Int, Int> = Pair(2, 3), curtains: Boolean = false, arch: Boolean = false) { val x = x.toDouble(); val y = y.toDouble(); val w = w.toDouble(); val h = h.toDouble();
            c.glow(p(x + w / 2, y + h / 2), max(w, h) * 1.15, light, if (hour == Hour.night) 0.28 else 0.5)
            c.fill(Cut.box(x - 16, y - 16, w + 32, h + 32, round = if (arch) w / 2 else 4.0), near)
            c.inside(Cut.box(x, y, w, h, round = if (arch) w / 2 else 0.0)) { heaven(Box(x, y, w, h), dice); skyline(Box(x, y, w, h)) }
            for (i in 1 until max(2, panes.first)) { c.fill(Cut.box(x + w * (i).toDouble() / (panes.first).toDouble() - 5, y, 10, h), near) }
            for (i in 1 until max(2, panes.second)) { c.fill(Cut.box(x, y + h * (i).toDouble() / (panes.second).toDouble() - 5, w, 10), near) }
            c.fill(Cut.box(x - 30, y + h + 12, w + 60, 18, round = 3), mid)
            if (curtains) {
                val red = Tint(0x7A2F5C).mix(Tint.plum, 0.35)
                for (s in ds(-1.0, 1)) { val e = if (s < 0) x else x + w; c.sheet(Cut.blob(listOf(p(e + s * 70, y - 44), p(e - s * 62, y - 44), p(e - s * 36, y + h * 0.42), p(e + s * 18, y + h * 0.6), p(e - s * 4, y + h + 70), p(e + s * 76, y + h + 70))), red, rim = light, from = V(-s * 4, 0), 0.4) }
                c.fill(Cut.box(x - 86, y - 60, w + 172, 20, round = 10), Tint.gold.mix(Tint.plum, 0.35))
            }
        }
        fun hills(y: Number, t: Tint, rough: Number) { val y = y.toDouble(); val rough = rough.toDouble(); val points = mutableListOf(p(-40, 900)); for (i in 0..8) { points.add(p((i).toDouble() * 210 - 40, y + ((dice.pick(100)).toDouble() / 100 - 0.5) * rough)) }; points.add(p(1680, 900)); c.fill(Cut.blob(points), t) }
        fun tree(x: Number, h: Number, t: Tint, bare: Boolean) { val x = x.toDouble(); val h = h.toDouble();
            c.fill(Cut.poly(listOf(p(x - h * 0.035, f + 20), p(x - h * 0.018, f - h * 0.6), p(x + h * 0.018, f - h * 0.6), p(x + h * 0.04, f + 20))), t)
            if (bare) { for ((dx, dy, w) in listOf(T(-0.22, 0.86, 9.0), T(0.2, 0.9, 9), T(-0.1, 1.0, 6), T(0.32, 0.72, 6), T(-0.32, 0.68, 6))) { c.line(Cut.blob(listOf(p(x, f - h * 0.45), p(x + h * dx * 0.4, f - h * (dy - 0.2)), p(x + h * dx, f - h * dy)), closed = false), t, w * h / 500) } }
            else { for ((dx, dy, r) in listOf(T(0.0, 0.86, 0.2), T(-0.15, 0.7, 0.17), T(0.16, 0.72, 0.18), T(0.02, 0.62, 0.18))) { c.fill(Cut.oval(x + h * dx, f - h * dy, h * r, h * r * 0.86), t) } }
        }
        fun lamp(x: Number, y: Number, drop: Number) { val x = x.toDouble(); val y = y.toDouble(); val drop = drop.toDouble(); c.line(Cut.poly(listOf(p(x, 0), p(x, y - 40))), near, 5); c.glow(p(x, y + 20), 330, Tint.lamp, 0.55); c.fill(Cut.poly(listOf(p(x - 20, y - 42), p(x + 20, y - 42), p(x + 74, y + 12), p(x - 74, y + 12))), near); c.fill(Cut.oval(x, y + 14, 26, 12), Tint(0xFFF2CC)) }
        fun table(x: Number, w: Number, y: Number = 566) { val x = x.toDouble(); val w = w.toDouble(); val y = y.toDouble(); c.sheet(Cut.box(x, y, w, 24, round = 5), near, rim = light, from = V(0, -4), 0.5); for (e in listOf(x + 22, x + w - 44)) { c.fill(Cut.box(e, y + 20, 22, f - y - 16), near) } }
        fun shelves(x: Number, y: Number, w: Number, h: Number, rows: Int, jars: Boolean) { val x = x.toDouble(); val y = y.toDouble(); val w = w.toDouble(); val h = h.toDouble();
            c.fill(Cut.box(x, y, w, h), mid)
            for (r in 0 until rows) { val low = y + h * (r + 1).toDouble() / (rows).toDouble(); val high = h / (rows).toDouble(); var at = x + 14
                while (at < x + w - 34) { val b = 14 + (dice.pick(16)).toDouble(); val t = high * (0.5 + (dice.pick(28)).toDouble() / 100); val tint = listOf(near, far, Tint(0x7A2F5C).mix(Tint.plum, 0.3), Tint.gold.mix(Tint.plum, 0.5), Tint.velvet)[dice.pick(5)]
                    if (dice.pick(6) > 0) { c.fill(if (jars) Cut.box(at, low - t, b + 10, t, round = 8) else Cut.box(at, low - t, b, t), tint) }; at += b + (if (jars) 18.0 else 3.0) }
                c.fill(Cut.box(x, low - 6, w, 12), near) }
            c.line(Cut.rect(Box(x, y, w, h)), near, 14)
        }
        fun fireplace(x: Number) { val x = x.toDouble();
            c.sheet(Cut.box(x - 150, 398, 300, f - 398), near, rim = light, from = V(0, -4), 0.4); c.fill(Cut.box(x - 176, 378, 352, 28, round = 4), mid)
            c.inside(Cut.box(x - 100, 470, 200, f - 470, round = 60)) { c.fill(Cut.box(x - 100, 470, 200, 250), Tint(0x3A1420)); c.glow(p(x, 700), 190, Tint(0xFFB45C), 1)
                for ((dx, h, t) in listOf(T(-46.0, 90.0, 0xE98A3C), T(0, 140, 0xF2A94A), T(44, 100, 0xE98A3C), T(4, 80, 0xFFE3A0))) { c.fill(Cut.blob(listOf(p(x + dx - 26, f), p(x + dx - 20, f - h * 0.45), p(x + dx + 4, f - h), p(x + dx + 24, f - h * 0.4), p(x + dx + 26, f))), Tint(t)) } }
            c.glow(p(x, 660), 520, Tint(0xFFB45C), 0.3)
        }

        when (kind) {
        Kind.parlor, Kind.plain -> { 
            walls(wall, stripes = kind == Kind.parlor); window(610, 120, 380, 430, curtains = true)
            if (kind == Kind.parlor) { if (fire) { fireplace(260) } else { shelves(90, 190, 300, f - 190, 4, jars = false) }
                for ((x, w, h) in listOf(T(1140.0, 120.0, 150.0), T(1310, 150, 110))) { c.fill(Cut.box(x, 200, w, h), Tint.gold.mix(Tint.plum, 0.45)); c.fill(Cut.box(x + 12, 212, w - 24, h - 24), far); c.fill(Cut.oval(x + w / 2, 200 + h * 0.62, w * 0.2, h * 0.24), near) }
                c.sheet(Cut.blob(listOf(p(1210, f), p(1200, 560), p(1226, 440), p(1330, 420), p(1420, 450), p(1436, 566), p(1424, f))), near, rim = light, from = V(-4, -3), 0.4) }
            floorBoards(mid)
        }
        Kind.bedroom -> { 
            walls(wall, stripes = true); window(930, 130, 280, 390, curtains = true)
            c.sheet(Cut.box(90, 400, 40, f - 400, round = 10), near, rim = light, from = V(4, -3), 0.4); c.fill(Cut.box(110, 556, 520, 116, round = 14), Tint(0x8D79B8)); c.fill(Cut.blob(listOf(p(140, 560), p(170, 512), p(262, 516), p(284, 566))), Tint.cream.mix(Tint.velvet, 0.25)); c.fill(Cut.blob(listOf(p(270, 566), p(400, 528), p(560, 548), p(646, 590), p(640, 690), p(280, 690))), Tint(0x7A2F5C).mix(Tint.plum, 0.25)); c.fill(Cut.box(624, 500, 30, f - 500, round = 8), near)
            table(1330, 160, 580); c.glow(p(1410, 510), 240, Tint.lamp, 0.7); c.fill(Cut.box(1402, 530, 16, 52), Tint.cream); c.fill(Cut.blob(listOf(p(1402, 530), p(1410, 496), p(1418, 530))), Tint(0xFFE3A0)); floorBoards(mid)
        }
        Kind.kitchen -> { 
            walls(wall.mix(Tint.lilac, 0.15)); c.inside(Cut.box(0, 430, 1600, 170)) { for (r in 0 until 4) { for (k in 0 until 27) if ((r + k) % 2 == 0) { c.fill(Cut.box((k).toDouble() * 60, 430 + (r).toDouble() * 44, 58, 42), Tint.cream, 0.09) } } }
            window(620, 130, 330, 260, panes = Pair(2, 2)); shelves(130, 130, 330, 220, 2, jars = true); lamp(1190, 210, 0)
            c.sheet(Cut.box(60, 580, 760, f - 580), near, rim = light, from = V(0, -4), 0.5); c.sheet(Cut.box(1080, 540, 330, f - 540, round = 8), mid, rim = light, from = V(0, -4), 0.4); c.fill(Cut.box(1120, 600, 250, 80, round = 6), near); c.fill(Cut.blob(listOf(p(1180, 540), p(1176, 494), p(1250, 490), p(1290, 505), p(1262, 540))), near); c.fill(Cut.box(200, 536, 80, 46, round = 8), mid); c.fill(Cut.blob(listOf(p(420, 580), p(400, 540), p(480, 540), p(462, 580))), Tint.gold.mix(Tint.plum, 0.4)); floorBoards(mid)
        }
        Kind.office -> { 
            walls(wall); window(560, 130, 480, 330, panes = Pair(4, 2)); shelves(80, 230, 270, f - 230, 4, jars = false); lamp(800, 80, 0)
            c.fill(Cut.box(1180, 190, 280, 180), near); c.fill(Cut.box(1194, 204, 252, 152), Tint(0x5C9088).mix(Tint.plum, 0.5)); c.line(Cut.blob(listOf(p(1210, 320), p(1270, 250), p(1320, 300), p(1420, 226)), closed = false), light, 4)
            table(1080, 440); c.fill(Cut.box(1180, 480, 120, 86, round = 6), near); c.fill(Cut.box(1190, 490, 100, 64), light, 0.6); floorBoards(mid)
        }
        Kind.hall -> { 
            walls(wall.mix(Tint.ink, 0.12), stripes = true); window(700, 90, 200, 180, panes = Pair(3, 1), arch = false)
            c.fill(Cut.box(676, 290, 248, f - 290), near); c.sheet(Cut.box(694, 308, 212, f - 308), Tint(0x5E3550), rim = light, from = V(3, -3), 0.5); for (y in ds(340.0, 520)) { c.line(Cut.rect(Box(722, y, 156, 150)), near, 6) }; c.fill(Cut.oval(886, 520, 9, 9), Tint.gold)
            for (i in 0 until 9) { val x = 1010 + (i).toDouble() * 66; val y = f - (i + 1).toDouble() * 56; c.sheet(Cut.box(x, y, 700, f - y), mid.mix(near, (i).toDouble() / 12), rim = light, from = V(0, -4), 0.35); c.fill(Cut.box(x + 28, y - 130, 9, 130), near) }
            c.line(Cut.poly(listOf(p(1040, f - 190), p(1600, f - 665))), near, 16); lamp(330, 260, 0); floorBoards(mid)
        }
        Kind.cellar -> { 
            walls(Tint(0x3E2A6B).mix(sky.low, 0.08)); for (r in 0 until 12) { for (k in 0 until 13) { val x = (k).toDouble() * 130 - (if (r % 2 == 0) 0.0 else 64.0); c.line(Cut.rect(Box(x, (r).toDouble() * 60, 130, 60)), Tint.ink, 4, 0.28) } }
            window(720, 90, 230, 110, panes = Pair(4, 1)); c.inside(Cut.poly(listOf(p(720, 110), p(950, 110), p(1180, f), p(560, f)))) { c.shade(listOf(Stop(0, light, 0.26), Stop(1, light, 0.02)), from = p(0, 110), to = p(0, f)) }
            for ((x, s) in listOf(T(190.0, 1.0), T(360, 0.8), T(1330, 1.1))) { c.sheet(Cut.blob(listOf(p(x - 70 * s, f), p(x - 86 * s, f - 90 * s), p(x - 66 * s, f - 180 * s), p(x + 66 * s, f - 180 * s), p(x + 86 * s, f - 90 * s), p(x + 70 * s, f))), near, rim = light, from = V(3, -4), 0.4); for (y in ds(40.0, 140)) { c.fill(Cut.box(x - 80 * s, f - y * s - 8, 160 * s, 10), mid) } }
            lamp(1130, 250, 0); ground(near); c.fill(Cut.box(0, f, 1600, 188), near)
        }
        Kind.attic -> { 
            c.fill(Cut.box(0, 0, 1600, 900), near); c.fill(Cut.poly(listOf(p(800, -80), p(1560, f), p(40, f))), wall); for (i in 1 until 9) { val y = (i).toDouble() * 88; c.line(Cut.poly(listOf(p(800 - y * 0.98, y), p(800 + y * 0.98, y))), Tint.ink, 3, 0.25) }
            window(700, 190, 200, 230, panes = Pair(2, 2), arch = true); for (s in ds(-1.0, 1)) { c.line(Cut.poly(listOf(p(800, -70), p(800 + s * 770, f))), mid, 34); c.line(Cut.poly(listOf(p(800 + s * 300, 300), p(800 + s * 300, f))), mid, 22) }
            for ((x, y, w, h) in listOf(T(210.0, 590.0, 190.0, 122.0), T(330, 500, 130, 92), T(1130, 600, 230, 112), T(1190, 510, 120, 92))) { c.sheet(Cut.box(x, y, w, h, round = 3), Tint(0x4A2F6E), rim = light, from = V(0, -4), 0.45); c.fill(Cut.box(x + w * 0.42, y, w * 0.14, h), near) }
            floorBoards(mid)
        }
        Kind.shop -> { 
            walls(wall); shelves(60, 130, 420, f - 130, 5, jars = dice.pick(2) == 0); shelves(1120, 130, 420, f - 130, 5, jars = false); window(600, 130, 400, 350, panes = Pair(3, 2)); lamp(800, 90, 0); floorBoards(mid)
        }
        Kind.space -> { 
            c.fill(Cut.box(0, 0, 1600, 900), Tint(0x2B1B52))
            c.fill(Cut.box(130, 90, 1340, 430, round = 120), near); c.inside(Cut.box(156, 116, 1288, 378, round = 100)) { c.shade(listOf(Stop(0, Tint(0x120A2C), 1), Stop(1, Tint(0x4A2F86), 1)), from = p(0, 116), to = p(0, 494)); for (i0 in 0 until 130) { val s = 1 + (dice.pick(3)).toDouble() * 0.8; c.fill(Cut.oval(156 + (dice.pick(1288)).toDouble(), 116 + (dice.pick(378)).toDouble(), s, s), Tint.cream, 0.85) }
                c.glow(p(1130, 330), 330, light, 0.4); c.fill(Cut.oval(1130, 330, 120, 120), Tint(0xC98A5E)); c.fill(Cut.blob(listOf(p(1016, 300), p(1130, 330), p(1246, 296), p(1240, 350), p(1130, 372), p(1020, 350))), Tint(0x8E5570)); c.line(Cut.oval(1130, 336, 200, 34), light, 7, 0.75) }
            for (x in ds(560.0, 1000)) { c.fill(Cut.box(x, 100, 22, 410), near) }
            c.sheet(Cut.poly(listOf(p(0, 590), p(1600, 590), p(1600, f + 10), p(0, f + 10))), Tint(0x3A2468), rim = light, from = V(0, -5), 0.5)
            for (i in 0 until 44) { val x = 30 + (i).toDouble() * 36; c.fill(Cut.box(x, 616 + (i % 3).toDouble() * 26, 18, 10, round = 3), listOf(light, Tint(0xE9785C), Tint(0x8FD0C0), Tint.lilac)[dice.pick(4)], 0.35 + (dice.pick(60)).toDouble() / 100) }
            c.fill(Cut.box(0, f, 1600, 188), near)
        }
        Kind.engine -> { 
            walls(Tint(0x4A3379)); for ((y, r) in listOf(T(110.0, 26.0), T(190, 16), T(250, 34))) { c.sheet(Cut.box(-20, y, 1640, r * 2), mid, rim = light, from = V(0, -4), 0.4); for (k in 0 until 7) { c.fill(Cut.box(120 + (k).toDouble() * 230, y - 8, 22, r * 2 + 16, round = 4), near) } }
            for ((x, r, n) in listOf(T(330.0, 130.0, 14), T(520, 84, 10), T(1240, 150, 16))) { val teeth = (0 until n.toInt()).map { k -> val a = (k).toDouble() / (n).toDouble() * Math.PI * 2; Cut.oval(x + cos(a) * r, 500 + sin(a) * r, r * 0.13, r * 0.13) }; c.glow(p(x, 500), r * 1.9, light, 0.35); c.fill(Cut.join(listOf(Cut.oval(x, 500, r, r)) + teeth), near); c.fill(Cut.oval(x, 500, r * 0.62, r * 0.62), mid); c.fill(Cut.oval(x, 500, r * 0.2, r * 0.2), Tint.gold.mix(Tint.plum, 0.3)) }
            for (x in ds(780.0, 900)) { c.fill(Cut.oval(x, 420, 46, 46), near); c.fill(Cut.oval(x, 420, 36, 36), Tint.cream.mix(Tint.lilac, 0.3)); c.line(Cut.poly(listOf(p(x, 420), p(x + 18, 398))), Tint(0xA83A45), 5) }
            lamp(840, 250, 0); ground(near); c.fill(Cut.box(0, f, 1600, 188), near); for (i in 0 until 40) { c.fill(Cut.box((i).toDouble() * 42, f + 8, 26, 8, round = 4), mid) }
        }
        Kind.train -> { 
            walls(Tint(0x5E3550).mix(wall, 0.4)); for (x in ds(90.0, 610, 1130)) { window(x, 130, 380, 300, panes = Pair(1, 1)) }
            for (x in ds(0.0, 520, 1040)) { c.sheet(Cut.blob(listOf(p(x + 20, f), p(x + 10, 560), p(x + 40, 480), p(x + 200, 470), p(x + 250, 500), p(x + 262, 612), p(x + 380, 618), p(x + 384, f))), Tint(0x7A2F5C).mix(Tint.plum, 0.4), rim = light, from = V(0, -4), 0.4) }
            c.fill(Cut.box(0, 50, 1600, 14), Tint.gold.mix(Tint.plum, 0.4)); for (i in 0 until 14) { c.line(Cut.poly(listOf(p((i).toDouble() * 120, 64), p((i).toDouble() * 120 + 60, 92), p((i).toDouble() * 120 + 120, 64))), near, 3) }; floorBoards(mid)
        }
        Kind.platform -> { 
            heaven(Box(0, 0, 1600, f), dice); skyline(Box(0, 200, 1600, f - 200))
            c.sheet(Cut.poly(listOf(p(0, 60), p(1600, 60), p(1600, 118), p(0, 118))), near, rim = light, from = V(0, 5), 0.4); for (i in 0 until 32) { c.fill(Cut.poly(listOf(p((i).toDouble() * 50, 116), p((i).toDouble() * 50 + 50, 116), p((i).toDouble() * 50 + 25, 146))), near) }
            for (x in ds(230.0, 800, 1370)) { c.fill(Cut.box(x - 13, 110, 26, f - 110), near); for (s in ds(-1.0, 1)) { c.line(Cut.blob(listOf(p(x, 260), p(x + s * 40, 200), p(x + s * 100, 122)), closed = false), near, 11) } }
            c.fill(Cut.box(420, 170, 210, 70, round = 5), near); c.fill(Cut.box(430, 180, 190, 50), Tint.cream.mix(Tint.lilac, 0.25)); for (y in ds(194.0, 212)) { c.fill(Cut.box(446, y, 150, 7), near) }
            c.glow(p(1090, 220), 170, Tint.lamp, 0.8); c.line(Cut.poly(listOf(p(1090, 118), p(1090, 176))), near, 6); c.fill(Cut.oval(1090, 218, 46, 46), near); c.fill(Cut.oval(1090, 218, 37, 37), Tint(0xFFF2CC)); c.line(Cut.poly(listOf(p(1090, 218), p(1090, 192))), near, 5); c.line(Cut.poly(listOf(p(1090, 218), p(1108, 226))), near, 5)
            c.sheet(Cut.box(960, 610, 300, 18, round = 5), near, rim = light, from = V(0, -4), 0.5); c.fill(Cut.box(960, 540, 300, 34, round = 5), near); for (x in ds(984.0, 1220)) { c.fill(Cut.box(x, 540, 14, f - 540), near) }
            ground(mid); c.fill(Cut.box(0, f + 22, 1600, 9), Tint.gold, 0.6)
        }
        Kind.street -> { 
            heaven(Box(0, 0, 1600, f), dice); var x = -30.0
            while (x < 1640) { val w = 150 + (dice.pick(130)).toDouble(); val h = 300 + (dice.pick(260)).toDouble(); val t = near.mix(mid, (dice.pick(80)).toDouble() / 100); c.fill(Cut.poly(listOf(p(x, f), p(x, f - h), p(x + w * 0.5, f - h - (dice.pick(2)).toDouble() * 60), p(x + w, f - h), p(x + w, f))), t)
                for (r in 0 until (h / 74).toInt()) { for (k in 0 until (w / 52).toInt()) if (dice.pick(5) > 1) { c.fill(Cut.box(x + 20 + (k).toDouble() * 50, f - h + 26 + (r).toDouble() * 72, 24, 36), if (dice.pick(3) > 0 && hour != Hour.day) Tint.lamp else far, 0.85) } }; x += w + (dice.pick(2)).toDouble() * 34 }
            for (lx in ds(330.0, 1290)) { c.glow(p(lx, 300), 250, Tint.lamp, 0.7); c.fill(Cut.box(lx - 7, 320, 14, f - 320), Tint.ink); c.fill(Cut.poly(listOf(p(lx - 26, 270), p(lx + 26, 270), p(lx + 18, 326), p(lx - 18, 326))), Tint(0xFFF2CC)); c.fill(Cut.poly(listOf(p(lx - 34, 272), p(lx, 240), p(lx + 34, 272))), Tint.ink) }
            ground(mid); for (i in 0 until 24) { c.line(Cut.blob(listOf(p((i).toDouble() * 70 - 20, f + 40), p((i).toDouble() * 70 + 15, f + 26), p((i).toDouble() * 70 + 50, f + 40)), closed = false), Tint.ink, 4, 0.4) }
        }
        Kind.sea -> { 
            c.shade(listOf(Stop(0, sky.low.mix(Tint.velvet, 0.35), 1), Stop(1, near, 1)), from = p(0, 530), to = p(0, 760))
            heaven(Box(0, 0, 1600, 530), dice)
            for (r in 0 until 6) { val y = 540 + (r).toDouble() * 28; for (k in 0 until 12) { val wx = (k).toDouble() * 150 + (dice.pick(90)).toDouble() - 60; c.line(Cut.blob(listOf(p(wx, y), p(wx + 40, y - 7), p(wx + 84, y)), closed = false), light, 4, 0.5 - (r).toDouble() * 0.06) } }
            c.glow(p(236, 190), 280, Tint.lamp, 0.8); c.fill(Cut.poly(listOf(p(196, 520), p(212, 220), p(260, 220), p(278, 520))), near); for (y in ds(280.0, 380, 470)) { c.fill(Cut.poly(listOf(p(208 - (y - 280) * 0.05, y), p(264 + (y - 280) * 0.06, y), p(268 + (y - 280) * 0.06, y + 34), p(204 - (y - 280) * 0.05, y + 34))), Tint.cream.mix(Tint.lilac, 0.3)) }; c.fill(Cut.box(214, 170, 44, 48), Tint(0xFFF2CC)); c.fill(Cut.poly(listOf(p(200, 172), p(236, 128), p(272, 172))), near); c.fill(Cut.blob(listOf(p(60, 560), p(140, 506), p(330, 500), p(430, 560))), near)
            c.fill(Cut.box(0, f - 6, 1600, 200), near); for (i in 0 until 20) { c.line(Cut.poly(listOf(p((i).toDouble() * 84, f), p((i).toDouble() * 84 - 30, 900))), Tint.ink, 4, 0.5) }; for (x in ds(560.0, 1010, 1440)) { c.sheet(Cut.box(x, 580, 40, f - 560, round = 8), near, rim = light, from = V(3, -4), 0.4); c.line(Cut.blob(listOf(p(x + 20, 610), p(x + 240, 672), p(x + 460, 610)), closed = false), near, 9) }
        }
        Kind.heath -> { 
            heaven(Box(0, 0, 1600, f), dice); hills(470, far.mix(Tint.velvet, 0.4), 130); hills(570, mid, 110); if (dice.pick(2) == 0) { tree(1300, 480, near, bare = true) } else { tree(260, 520, near, bare = true) }; hills(690, near, 40); c.shade(listOf(Stop(0, near, 0), Stop(1, Tint.ink, 0.8)), from = p(0, 740), to = p(0, 900))
            for (i in 0 until 90) { val x = (i).toDouble() * 18; val h = 16 + (dice.pick(34)).toDouble(); c.line(Cut.blob(listOf(p(x, 720), p(x + 5, 720 - h * 0.6), p(x + 15, 720 - h)), closed = false), Tint.ink, 4) }
        }
        Kind.forest -> { 
            heaven(Box(0, 0, 1600, f), dice); for ((n, t, h) in listOf(Triple(11, far.mix(Tint.velvet, 0.5), 480.0), Triple(8, mid, 600.0), Triple(4, near, 760.0))) { for (i in 0 until n) { val x = ((i).toDouble() + 0.5 + (dice.pick(40)).toDouble() / 100 - 0.2) / (n).toDouble() * 1600; if (t == near && abs(x - 800) < 330) { continue }; tree(x, h + (dice.pick(90)).toDouble(), t, bare = false) } }
            c.shade(listOf(Stop(0, light, 0), Stop(1, light, 0.16)), from = p(0, 300), to = p(0, f)); c.fill(Cut.box(0, f - 8, 1600, 200), near); for (i in 0 until 60) { val x = (i).toDouble() * 28; c.line(Cut.blob(listOf(p(x, f), p(x - 6, f - 22), p(x - 14, f - 36)), closed = false), near, 6) }
        }
        }
    }

    private companion object {
        const val floor = 712.0
        // The surest words come first: a "train station" is a platform, and a "ship’s kitchen" is a kitchen.
        val rows = listOf(Kind.platform to "platform|train station|railway station|station platform", Kind.train to "train|railway|carriage|compartment", Kind.bedroom to "bedroom|bed|hospital|ward", Kind.kitchen to "kitchen|diner|cafe|mess hall|galley|bakery",
            Kind.engine to "engine room|engine bay|engine|boiler|machinery|factory|workshop|garage|reactor", Kind.space to "bridge of|bridge|cockpit|space|orbit|airlock|spaceship|starship|capsule|moon base|observatory|control room|dome", Kind.attic to "attic|loft|rafters", Kind.cellar to "cellar|basement|cave|tunnel|crypt|dungeon|vault|mine",
            Kind.hall to "hall|hallway|corridor|stairs|staircase|front door|lobby|entrance", Kind.shop to "shop|store|market|museum|library|archive|shelves", Kind.office to "office|laboratory|lab|studio|station|newsroom|boardroom|courtroom|classroom|school|control", Kind.parlor to "parlor|parlour|sitting room|living room|study|drawing room|villa|mansion|inn|tavern|theater|theatre|palace|castle|dining",
            Kind.sea to "sea|ocean|dock|harbor|harbour|beach|shore|causeway|lighthouse|cliff|island|boat|ship|deck|river|tide|pier", Kind.forest to "forest|woods|jungle|trees|orchard|garden|park", Kind.street to "street|alley|city|town|square|rooftop|village|road|porch", Kind.heath to "heath|moor|field|hill|hills|mountain|desert|farm|meadow|graveyard|cemetery|battlefield|plain")
    }
}

/** Things worth a close-up. null when there is no shape for the word: showing nothing is better than showing the wrong thing. */
object PaperThing {
    private val shapes = listOf("key" to setOf("key"), "paper" to setOf("letter", "note", "paper", "sheet", "will", "page", "document", "newspaper", "telegram", "envelope", "script", "contract"), "map" to setOf("map", "chart", "blueprint"), "photo" to setOf("photo", "photograph", "picture", "painting", "portrait"), "book" to setOf("book", "diary", "journal", "ledger", "notebook", "logbook"),
        "lantern" to setOf("lantern", "lamp", "light", "torch"), "candle" to setOf("candle", "candlestick"), "clock" to setOf("clock", "watch", "timer"), "bell" to setOf("bell"), "bottle" to setOf("bottle", "vial", "flask", "potion", "poison"), "jar" to setOf("jar", "honey"), "cup" to setOf("cup", "mug", "teacup", "goblet"), "box" to setOf("box", "chest", "crate", "suitcase", "case", "safe", "trunk", "matchbox"),
        "reel" to setOf("reel", "film", "tape", "spool"), "phone" to setOf("phone", "telephone", "receiver"), "knife" to setOf("knife", "dagger", "blade", "sword"), "ring" to setOf("ring"), "rope" to setOf("rope", "cord", "string"), "wrench" to setOf("wrench", "tool", "spanner"), "gear" to setOf("gear", "spring", "cog", "wheel"), "lock" to setOf("lock", "padlock", "bolt"),
        "plate" to setOf("plate", "saucer", "dish", "bowl"), "spoon" to setOf("spoon"), "coin" to setOf("coin", "medal", "badge"), "hat" to setOf("hat"), "radio" to setOf("radio", "transmitter", "speaker", "microphone"), "flower" to setOf("flower", "rose"), "screen" to setOf("screen", "monitor", "panel", "computer", "console"))
    fun shape(thing: String): String? { val word = Director.forms(Director.thing(thing)); return shapes.firstOrNull { row -> word.any { it in row.second } }?.first }

    // Centered on 0,0 and about 400 across.
    fun draw(c: Paper, shape: String, light: Tint) {
        val dark = Tint(0x2A1649); val brass = Tint(0xDDB65C).mix(Tint.plum, 0.12); val pale = Tint(0xF1E7D3).mix(Tint.lilac, 0.14); val wine = Tint(0x8C3656); val steel = Tint(0x9A90B8)
        fun cut(path: Path, t: Tint) { c.sheet(path, t, rim = light, from = V(5, -5), 0.75) }
        fun lines(n: Int, x: Number, y: Number, w: Number, gap: Number) { val x = x.toDouble(); val y = y.toDouble(); val w = w.toDouble(); val gap = gap.toDouble(); for (i in 0 until n) { c.fill(Cut.box(x, y + (i).toDouble() * gap, w * (if (i == n - 1) 0.55 else if (i % 2 == 0) 1.0 else 0.88), 9, round = 4), dark, 0.75) } }
        when (shape) {
        "key" -> { c.at(0, 0, turn = -0.5) { cut(Cut.join(listOf(Cut.box(-40, -16, 240, 32, round = 8), Cut.box(150, 8, 24, 62), Cut.box(110, 8, 22, 44))), brass); cut(Cut.oval(-110, 0, 86, 86), brass); c.fill(Cut.oval(-110, 0, 48, 48), Tint(0x4B2A85)) }
        }
        "paper" -> { c.at(0, 0, turn = -0.08) { cut(Cut.box(-150, -200, 300, 400, round = 4), pale); lines(9, -112, -150, 224, 34); c.fill(Cut.oval(80, 150, 30, 30), wine) }
        }
        "map" -> { cut(Cut.poly(listOf(p(-230, -140), p(-80, -170), p(80, -140), p(230, -170), p(230, 140), p(80, 170), p(-80, 140), p(-230, 170))), pale); for (x in ds(-80.0, 80)) { c.line(Cut.poly(listOf(p(x, -160), p(x, 160))), dark, 3, 0.4) }; c.line(Cut.blob(listOf(p(-180, 90), p(-100, 20), p(-10, 60), p(70, -40), p(150, -70)), closed = false), wine, 9); c.fill(Cut.oval(150, -70, 16, 16), wine)
        }
        "photo" -> { c.at(0, 0, turn = 0.06) { cut(Cut.box(-170, -190, 340, 380, round = 6), pale); c.fill(Cut.box(-142, -162, 284, 268), Tint(0x6B4FA6)); c.fill(Cut.oval(0, -50, 52, 62), dark); c.fill(Cut.blob(listOf(p(-110, 106), p(-86, 40), p(0, 14), p(86, 40), p(110, 106))), dark) }
        }
        "book" -> { cut(Cut.box(-150, -190, 310, 380, round = 12), wine); c.fill(Cut.box(-150, -190, 44, 380, round = 8), dark, 0.5); c.line(Cut.rect(Box(-82, -158, 216, 316)), brass, 6); c.fill(Cut.oval(26, 0, 46, 46), brass)
        }
        "lantern" -> { c.glow(p(0, 20), 420, light, 0.7); c.line(Cut.blob(listOf(p(-70, -120), p(0, -230), p(70, -120)), closed = false), dark, 14); cut(Cut.poly(listOf(p(-80, -90), p(-50, -140), p(50, -140), p(80, -90))), dark); c.fill(Cut.box(-74, -90, 148, 210, round = 10), light); c.fill(Cut.blob(listOf(p(-24, 90), p(-28, 30), p(0, -40), p(28, 30), p(24, 90))), Tint(0xF2A94A)); for (x in ds(-78.0, -6, 66)) { c.fill(Cut.box(x, -92, 12, 214), dark) }; cut(Cut.box(-100, 116, 200, 40, round = 8), dark)
        }
        "candle" -> { c.glow(p(0, -150), 360, light, 0.8); cut(Cut.box(-32, -90, 64, 210, round = 8), pale); c.fill(Cut.blob(listOf(p(-20, -96), p(-22, -136), p(0, -214), p(22, -136), p(20, -96))), Tint(0xF2A94A)); c.fill(Cut.oval(0, -122, 9, 22), Tint(0xFFF2CC)); cut(Cut.blob(listOf(p(-130, 120), p(130, 120), p(80, 172), p(-80, 172))), brass); c.line(Cut.oval(146, 136, 30, 26), brass, 12)
        }
        "clock" -> { cut(Cut.oval(0, 16, 180, 180), brass); c.fill(Cut.oval(0, 16, 150, 150), pale); cut(Cut.box(-22, -214, 44, 40, round = 8), brass); for (i in 0 until 12) { val a = (i).toDouble() / 12 * Math.PI * 2; c.at(0, 16, turn = a) { c.fill(Cut.box(-5, -140, 10, if (i % 3 == 0) 32.0 else 18.0), dark) } }; c.line(Cut.poly(listOf(p(0, 16), p(0, -92))), dark, 11); c.line(Cut.poly(listOf(p(0, 16), p(66, 56))), dark, 14); c.fill(Cut.oval(0, 16, 13, 13), wine)
        }
        "bell" -> { cut(Cut.blob(listOf(p(-160, 110), p(-110, 60), p(-92, -80), p(-40, -160), p(40, -160), p(92, -80), p(110, 60), p(160, 110))), brass); c.fill(Cut.box(-150, 72, 300, 14), dark, 0.4); cut(Cut.oval(0, 138, 34, 34), dark); c.line(Cut.oval(0, -186, 26, 26), brass, 12)
        }
        "bottle" -> { cut(Cut.blob(listOf(p(-30, -200), p(30, -200), p(32, -110), p(98, -40), p(104, 150), p(0, 176), p(-104, 150), p(-98, -40), p(-32, -110))), Tint(0x4C7A55).mix(Tint.plum, 0.25)); cut(Cut.box(-34, -232, 68, 46, round = 8), Tint(0x86603F)); c.fill(Cut.box(-84, 6, 168, 100, round = 6), pale); lines(3, -60, 26, 120, 26)
        }
        "jar" -> { cut(Cut.box(-120, -130, 240, 300, round = 50), Tint(0xD9983C)); c.fill(Cut.box(-100, -110, 40, 240, round = 20), Tint(0xFFE3A0), 0.5); cut(Cut.box(-116, -186, 232, 66, round = 12), dark); c.fill(Cut.box(-90, -30, 180, 110, round = 6), pale); lines(3, -64, -8, 128, 28)
        }
        "cup" -> { c.line(Cut.oval(120, 6, 56, 62), pale, 24); cut(Cut.blob(listOf(p(-140, -110), p(130, -110), p(116, 60), p(60, 120), p(-70, 120), p(-126, 60))), pale); cut(Cut.blob(listOf(p(-190, 126), p(180, 126), p(120, 160), p(-130, 160))), pale); for (x in ds(-60.0, 0, 60)) { c.line(Cut.blob(listOf(p(x, -130), p(x + 16, -166), p(x - 12, -200), p(x + 6, -236)), closed = false), light, 8, 0.45) }
        }
        "box" -> { cut(Cut.box(-190, -60, 380, 230, round = 8), Tint(0x86603F).mix(Tint.plum, 0.2)); cut(Cut.blob(listOf(p(-196, -56), p(-186, -140), p(0, -166), p(186, -140), p(196, -56))), Tint(0x86603F)); for (x in ds(-140.0, 112)) { c.fill(Cut.box(x, -150, 28, 320), dark, 0.7) }; cut(Cut.box(-32, -80, 64, 74, round = 8), brass); c.fill(Cut.oval(0, -50, 9, 12), dark)
        }
        "reel" -> { cut(Cut.blob(listOf(p(120, 130), p(250, 100), p(270, 180), p(140, 190))), dark); cut(Cut.oval(0, 0, 190, 190), steel); for (i in 0 until 5) { val a = (i).toDouble() / 5 * Math.PI * 2; c.fill(Cut.oval(cos(a) * 108, sin(a) * 108, 46, 46), Tint(0x4B2A85)) }; c.fill(Cut.oval(0, 0, 26, 26), dark)
        }
        "phone" -> { cut(Cut.blob(listOf(p(-150, 170), p(-110, 0), p(-60, -50), p(60, -50), p(110, 0), p(150, 170))), dark); c.fill(Cut.oval(0, 66, 70, 70), brass); for (i in 0 until 9) { val a = (i).toDouble() / 11 * Math.PI * 2 - 1.2; c.fill(Cut.oval(cos(a) * 48, 66 + sin(a) * 48, 10, 10), dark) }; cut(Cut.blob(listOf(p(-200, -70), p(-190, -140), p(0, -176), p(190, -140), p(200, -70), p(130, -62), p(110, -106), p(-110, -106), p(-130, -62))), dark)
        }
        "knife" -> { c.at(0, 0, turn = -0.6) { cut(Cut.blob(listOf(p(-20, -26), p(140, -30), p(250, 10), p(120, 30), p(-20, 28))), steel); cut(Cut.box(-38, -48, 26, 96, round = 8), brass); cut(Cut.box(-210, -24, 176, 48, round = 20), wine) }
        }
        "ring" -> { c.line(Cut.oval(0, 50, 118, 118), brass, 32); cut(Cut.poly(listOf(p(-62, -110), p(-34, -156), p(34, -156), p(62, -110), p(0, -50))), Tint(0xB9A4E8)); c.line(Cut.poly(listOf(p(-62, -110), p(62, -110))), Tint.cream, 4)
        }
        "rope" -> { for ((i, r) in ds(150.0, 112, 74).withIndex()) { c.line(Cut.oval(-20, 20 - (i).toDouble() * 6, r, r * 0.62), dark, 34); c.line(Cut.oval(-20, 20 - (i).toDouble() * 6, r, r * 0.62), Tint(0xC79A6B), 24) }; c.line(Cut.blob(listOf(p(120, 60), p(190, 110), p(230, 60)), closed = false), Tint(0xC79A6B), 24)
        }
        "wrench" -> { c.at(0, 0, turn = -0.7) { cut(Cut.box(-170, -26, 300, 52, round = 22), steel); cut(Cut.blob(listOf(p(110, -70), p(180, -84), p(196, -30), p(150, -20), p(150, 20), p(196, 30), p(180, 84), p(110, 70))), steel) }
        }
        "gear" -> { cut(Cut.join(listOf(Cut.oval(0, 0, 140, 140)) + (0 until 12).map { val a = it.toDouble() / 12 * Math.PI * 2; Cut.oval(cos(a) * 146, sin(a) * 146, 26, 26) }), brass); c.fill(Cut.oval(0, 0, 92, 92), dark, 0.45); c.fill(Cut.oval(0, 0, 40, 40), Tint(0x4B2A85))
        }
        "lock" -> { c.line(Cut.blob(listOf(p(-78, 0), p(-80, -110), p(0, -186), p(80, -110), p(78, 0)), closed = false), steel, 34); cut(Cut.box(-130, -30, 260, 210, round = 26), brass); c.fill(Cut.oval(0, 56, 24, 24), dark); c.fill(Cut.poly(listOf(p(-11, 64), p(11, 64), p(18, 128), p(-18, 128))), dark)
        }
        "plate" -> { cut(Cut.oval(0, 0, 200, 150), pale); c.line(Cut.oval(0, 0, 134, 96), dark, 5, 0.4)
        }
        "spoon" -> { c.at(0, 0, turn = -0.6) { cut(Cut.box(-60, -13, 270, 26, round = 13), steel); cut(Cut.oval(-120, 0, 86, 58), steel); c.fill(Cut.oval(-124, 4, 62, 38), dark, 0.25) }
        }
        "coin" -> { cut(Cut.oval(0, 0, 160, 160), brass); c.line(Cut.oval(0, 0, 130, 130), dark, 6, 0.5); val star = (0 until 10).map { i -> val a = (i).toDouble() / 10 * Math.PI * 2 - Math.PI / 2; val r = if (i % 2 == 0) 90.0 else 40.0; p(cos(a) * r, sin(a) * r) }; c.fill(Cut.poly(star), dark, 0.6)
        }
        "hat" -> { cut(Cut.poly(listOf(p(-110, 80), p(-124, -150), p(124, -150), p(110, 80))), dark); c.fill(Cut.poly(listOf(p(-108, 40), p(108, 40), p(110, 84), p(-110, 84))), brass); cut(Cut.blob(listOf(p(-220, 84), p(-110, 74), p(110, 74), p(220, 84), p(120, 122), p(-120, 122))), dark)
        }
        "radio" -> { cut(Cut.blob(listOf(p(-170, 180), p(-170, -60), p(-120, -160), p(0, -196), p(120, -160), p(170, -60), p(170, 180))), Tint(0x86603F).mix(Tint.plum, 0.2)); c.fill(Cut.blob(listOf(p(-120, 20), p(-116, -70), p(0, -150), p(116, -70), p(120, 20))), light); for (x in ds(-80.0, -40, 0, 40, 80)) { c.fill(Cut.box(x - 6, -150, 12, 172), dark) }; c.fill(Cut.box(-110, 50, 220, 40, round = 6), pale); c.fill(Cut.box(24, 46, 6, 48), wine); for (x in ds(-80.0, 80)) { c.fill(Cut.oval(x, 134, 24, 24), brass) }
        }
        "flower" -> { c.line(Cut.blob(listOf(p(0, 210), p(-14, 90), p(0, -10)), closed = false), Tint(0x4C7A55), 16); c.fill(Cut.blob(listOf(p(-8, 120), p(-90, 60), p(-112, 100), p(-50, 140))), Tint(0x4C7A55)); for (i in 0 until 6) { val a = (i).toDouble() / 6 * Math.PI * 2; cut(Cut.oval(cos(a) * 58, -80 + sin(a) * 58, 56, 56), wine) }; c.fill(Cut.oval(0, -80, 40, 40), brass)
        }
        else -> { cut(Cut.box(-210, -160, 420, 280, round = 18), dark); c.fill(Cut.box(-184, -134, 368, 228, round = 10), Tint(0x5C9088).mix(Tint.plum, 0.35)); c.line(Cut.blob(listOf(p(-160, 20), p(-90, 10), p(-60, -80), p(-10, 60), p(40, -20), p(160, -10)), closed = false), light, 8); cut(Cut.box(-60, 120, 120, 54), dark)
        }
        }
    }

}
