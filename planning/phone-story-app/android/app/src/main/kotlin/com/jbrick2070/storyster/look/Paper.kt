// Cut paper, drawn on any Android canvas, so that the phone's screen, a movie file and a poster all get the same thing.
// Every y goes down. Nothing here knows about shows; Shadow.kt decides what is cut out. The twin of writer-test/ios/Paper.swift.
package com.jbrick2070.storyster.look

import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class Tint(val r: Double, val g: Double, val b: Double) {
    fun mix(other: Tint, share: Number): Tint { val s = share.toDouble(); return Tint(r + (other.r - r) * s, g + (other.g - g) * s, b + (other.b - b) * s) }
    fun argb(alpha: Number = 1) = (byte(alpha.toDouble()) shl 24) or (byte(r) shl 16) or (byte(g) shl 8) or byte(b)
    private fun byte(v: Double) = (v.coerceIn(0.0, 1.0) * 255 + 0.5).toInt()
    companion object {
        val ink = Tint(0x120823); val night = Tint(0x170A2B); val plum = Tint(0x2A1649); val velvet = Tint(0x4B2A85); val lilac = Tint(0x9C82C9)
        val gold = Tint(0xDDB65C); val lamp = Tint(0xF6D88F); val cream = Tint(0xF1E7D3)
    }
}
fun Tint(hex: Number): Tint { val v = hex.toInt(); return Tint((v shr 16 and 255) / 255.0, (v shr 8 and 255) / 255.0, (v and 255) / 255.0) }

class P(val x: Double, val y: Double)
fun p(x: Number, y: Number) = P(x.toDouble(), y.toDouble())
class V(x: Number, y: Number) { val x = x.toFloat(); val y = y.toFloat() }
class Box(x: Number, y: Number, w: Number, h: Number) { val x = x.toDouble(); val y = y.toDouble(); val w = w.toDouble(); val h = h.toDouble(); val right get() = x + w; val bottom get() = y + h }
class Stop(at: Number, val tint: Tint, alpha: Number) { val at = at.toFloat(); val alpha = alpha.toDouble() }
/** A few numbers that belong together. */
class T(vararg n: Number) { private val n = DoubleArray(n.size) { n[it].toDouble() }; operator fun component1() = n[0]; operator fun component2() = n[1]; operator fun component3() = n[2]; operator fun component4() = n[3]; operator fun component5() = n[4] }
fun ds(vararg n: Number) = n.map { it.toDouble() }

object Cut {
    fun poly(points: List<P>) = Path().apply { points.forEachIndexed { i, q -> if (i == 0) moveTo(q.x.toFloat(), q.y.toFloat()) else lineTo(q.x.toFloat(), q.y.toFloat()) }; if (points.size > 2) close() }
    fun box(x: Number, y: Number, w: Number, h: Number, round: Number = 0): Path {
        val r = min(round.toFloat(), min(w.toFloat(), h.toFloat()) / 2).coerceAtLeast(0f)
        return Path().apply { addRoundRect(x.toFloat(), y.toFloat(), x.toFloat() + w.toFloat(), y.toFloat() + h.toFloat(), r, r, Path.Direction.CW) }
    }
    fun rect(b: Box) = box(b.x, b.y, b.w, b.h)
    fun oval(x: Number, y: Number, rx: Number, ry: Number) = Path().apply { addOval(x.toFloat() - rx.toFloat(), y.toFloat() - ry.toFloat(), x.toFloat() + rx.toFloat(), y.toFloat() + ry.toFloat(), Path.Direction.CW) }
    /** A smooth outline through every point. */
    fun blob(points: List<P>, closed: Boolean = true): Path {
        val path = Path()
        val n = points.size
        if (n < 3) return path
        path.moveTo(points[0].x.toFloat(), points[0].y.toFloat())
        for (i in 0 until if (closed) n else n - 1) {
            val a = points[if (closed) (i + n - 1) % n else max(0, i - 1)]; val b = points[i]; val c = points[(i + 1) % n]; val d = points[if (closed) (i + 2) % n else min(n - 1, i + 2)]
            path.cubicTo((b.x + (c.x - a.x) / 6).toFloat(), (b.y + (c.y - a.y) / 6).toFloat(), (c.x - (d.x - b.x) / 6).toFloat(), (c.y - (d.y - b.y) / 6).toFloat(), c.x.toFloat(), c.y.toFloat())
        }
        if (closed) path.close()
        return path
    }
    fun join(paths: List<Path>) = Path().apply { paths.forEach { addPath(it) } }
}

class Paper(val canvas: Canvas) {
    private val solid = Paint(Paint.ANTI_ALIAS_FLAG)
    private val pen = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND; strokeJoin = Paint.Join.ROUND }
    private val wash = Paint(Paint.ANTI_ALIAS_FLAG or Paint.DITHER_FLAG)
    private val all = RectF()

    fun save() { canvas.save() }
    fun restore() { canvas.restore() }
    fun scale(x: Number, y: Number) = canvas.scale(x.toFloat(), y.toFloat())
    fun move(x: Number, y: Number) = canvas.translate(x.toFloat(), y.toFloat())
    fun rotate(turn: Number) = canvas.rotate(Math.toDegrees(turn.toDouble()).toFloat())

    fun fill(path: Path, tint: Tint, alpha: Number = 1) { solid.color = tint.argb(alpha); canvas.drawPath(path, solid) }
    fun line(path: Path, tint: Tint, width: Number, alpha: Number = 1) { pen.color = tint.argb(alpha); pen.strokeWidth = width.toFloat(); canvas.drawPath(path, pen) }
    fun flood(tint: Tint, alpha: Number = 1) { solid.color = tint.argb(alpha); canvas.drawRect(-200f, -200f, 1800f, 1100f, solid) }
    /** A sheet of paper with light catching the edge that faces it. */
    fun sheet(path: Path, tint: Tint, rim: Tint, from: V, glow: Number) {
        if (glow.toDouble() > 0.01) { canvas.save(); canvas.translate(from.x, from.y); fill(path, tint.mix(rim, glow)); canvas.restore() }
        fill(path, tint)
    }
    fun shade(stops: List<Stop>, from: P, to: P) {
        wash.shader = LinearGradient(from.x.toFloat(), from.y.toFloat(), to.x.toFloat(), to.y.toFloat(), IntArray(stops.size) { stops[it].tint.argb(stops[it].alpha) }, FloatArray(stops.size) { stops[it].at }, Shader.TileMode.CLAMP)
        canvas.drawPaint(wash)
    }
    fun glow(at: P, radius: Number, tint: Tint, alpha: Number) {
        val r = radius.toFloat()
        val x = at.x.toFloat()
        val y = at.y.toFloat()
        if (r <= 0) return
        wash.shader = RadialGradient(x, y, r, intArrayOf(tint.argb(alpha), tint.argb(alpha.toDouble() * 0.35), tint.argb(0)), floatArrayOf(0f, 0.45f, 1f), Shader.TileMode.CLAMP)
        all.set(x - r, y - r, x + r, y + r)
        canvas.drawRect(all, wash)
    }
    inline fun inside(path: Path, draw: () -> Unit) { canvas.save(); canvas.clipPath(path); draw(); canvas.restore() }
    inline fun at(x: Number, y: Number, scale: Number = 1, tall: Number? = null, turn: Number = 0, draw: () -> Unit) { save(); move(x, y); rotate(turn); scale(scale, tall ?: abs(scale.toDouble())); draw(); restore() }
}
