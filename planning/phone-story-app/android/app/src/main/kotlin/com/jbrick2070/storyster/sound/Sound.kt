// Takes 24 kHz sound to 48 kHz, readies voices for the mix, and sets every finished show to one loudness (ITU-R BS.1770).
// Same numbers as writer-test/ios/Sound.swift and Loudness.swift, written so a long show does not fill the phone's memory.
package com.jbrick2070.storyster.sound

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.tan

class Clip(val left: FloatArray, val right: FloatArray)

object Sound {
    private const val HALF = 63
    private val between = FloatArray(HALF + 1) { j ->   // the filter's odd places; the even ones are 0, and 1 in the middle
        val t = (2 * j - HALF).toDouble()
        val wave = sin(PI * t / 2) / (PI * t / 2)
        (wave * (0.42 + 0.5 * cos(PI * t / HALF) + 0.08 * cos(2 * PI * t / HALF))).toFloat()
    }

    /** Twice the sample rate, with nothing added: a smooth curve through the same points. */
    fun double(x: FloatArray): FloatArray = FloatArray(2 * x.size) { at(x, it) }

    /** One point of `x` at twice its rate. */
    fun at(x: FloatArray, n: Int): Float {
        val i = n / 2
        if (n % 2 == 0) return x[i]
        val first = i - HALF / 2   // 31 points before, 32 after
        var sum = 0f
        for (j in max(0, -first)..min(HALF, x.size - 1 - first)) sum += x[first + j] * between[j]
        return sum
    }

    /** Kokoro leaves a faint whine at exactly 4800 and 9600 Hz; two very narrow cuts take it out. Changes `x`. */
    fun clean(x: FloatArray): FloatArray { cut(4800.0, x); cut(9600.0, x); return x }

    private fun cut(hz: Double, x: FloatArray) {
        val c = cos(2 * PI * hz / 24000)
        val r = 1 - PI * 40 / 24000   // 40 Hz wide
        val gain = (1 - 2 * r * c + r * r) / (2 - 2 * c)
        var x1 = 0.0; var x2 = 0.0; var y1 = 0.0; var y2 = 0.0
        for (i in x.indices) {
            val v = x[i].toDouble()
            val y = gain * (v - 2 * c * x1 + x2) + 2 * r * c * y1 - r * r * y2
            x2 = x1; x1 = v; y2 = y1; y1 = y
            x[i] = y.toFloat()
        }
    }

    /** A plain 16-bit WAV file, one or two channels. */
    fun save(file: File, rate: Int, vararg sides: FloatArray) {
        val part = File(file.path + ".part")
        val n = sides[0].size
        val bytes = n * 2 * sides.size
        RandomAccessFile(part, "rw").use { out ->
            out.setLength(0)
            val head = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            head.put("RIFF".toByteArray()).putInt(36 + bytes).put("WAVEfmt ".toByteArray()).putInt(16).putShort(1).putShort(sides.size.toShort()).putInt(rate).putInt(rate * 2 * sides.size)
                .putShort((2 * sides.size).toShort()).putShort(16).put("data".toByteArray()).putInt(bytes)
            out.write(head.array())
            val step = 32768
            val block = ByteBuffer.allocate(step * 2 * sides.size).order(ByteOrder.LITTLE_ENDIAN)
            for (from in 0 until n step step) {
                block.clear()
                for (i in from until min(n, from + step)) for (side in sides) block.putShort((side[i].coerceIn(-1f, 1f) * 32767).toInt().toShort())
                out.write(block.array(), 0, block.position())
            }
        }
        check(part.renameTo(file)) { "The sound could not be kept." }
    }

    /** Reads back a WAV file `save` made, as mono. */
    fun read(file: File): FloatArray {
        val data = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        val sides = data.getShort(22).toInt()
        val n = (data.limit() - 44) / 2 / sides
        return FloatArray(n) { i -> var v = 0f; for (s in 0 until sides) v += data.getShort(44 + 2 * (i * sides + s)); v / sides / 32767 }
    }
}

object Loudness {
    /** Podcasts aim for -16 LUFS in stereo. */
    const val TARGET = -16.0
    const val CEILING = 0.84f   // -1.5 dB, leaving room for peaks between samples

    fun measure(x: Clip, rate: Double = 48000.0, gain: Float = 1f, turn: FloatArray? = null): Double {
        val a = tenths(x.left, rate, gain, turn)
        val b = tenths(x.right, rate, gain, turn)
        return gated(DoubleArray(a.size) { a[it] + b[it] })
    }

    /** The power in each tenth of a second of one channel, as the ear hears it. */
    private fun tenths(x: FloatArray, rate: Double, gain: Float, turn: FloatArray?): DoubleArray {
        // The standard's two filters, worked out for this sample rate: a treble lift, then a bass cut.
        fun pass(f: Double, q: Double, lift: Double?): DoubleArray {
            val k = tan(PI * f / rate)
            val a0 = 1 + k / q + k * k
            if (lift == null) return doubleArrayOf(1.0, -2.0, 1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0)
            val high = 10.0.pow(lift / 20)
            val band = high.pow(0.4996667741545416)
            return doubleArrayOf((high + band * k / q + k * k) / a0, 2 * (k * k - high) / a0, (high - band * k / q + k * k) / a0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0)
        }
        val a = pass(1681.974450955533, 0.7071752369554196, 3.999843853973347)
        val b = pass(38.13547087602444, 0.5003270373238773, null)
        val tenth = (rate / 10).toInt()
        val out = DoubleArray(x.size / tenth)
        var sum = 0.0; var a1 = 0.0; var a2 = 0.0; var b1 = 0.0; var b2 = 0.0
        for (i in 0 until out.size * tenth) {
            val v = (x[i] * gain * (turn?.get(i) ?: 1f)).toDouble()
            val y = a[0] * v + a1
            a1 = a[1] * v - a[3] * y + a2; a2 = a[2] * v - a[4] * y
            val z = b[0] * y + b1
            b1 = b[1] * y - b[3] * z + b2; b2 = b[2] * y - b[4] * z
            sum += z * z
            if ((i + 1) % tenth == 0) { out[i / tenth] = sum / tenth; sum = 0.0 }
        }
        return out
    }

    private fun gated(tenths: DoubleArray): Double {
        if (tenths.size <= 3) return -70.0
        val blocks = (0..tenths.size - 4).map { (tenths[it] + tenths[it + 1] + tenths[it + 2] + tenths[it + 3]) / 4 }
        fun lufs(power: Double) = -0.691 + 10 * log10(max(power, 1e-12))
        fun mean(p: List<Double>) = if (p.isEmpty()) 0.0 else p.average()
        val heard = blocks.filter { lufs(it) > -70 }
        val floor = lufs(mean(heard)) - 10
        return lufs(mean(heard.filter { lufs(it) > floor }))
    }

    /** Turns a show up or down to the target, in place. Loud moments are eased down just before they arrive, so nothing clips. */
    fun set(x: Clip, rate: Int): Clip {
        var now = measure(x, rate.toDouble())
        if (now <= -60) return x
        var up = 0.0
        var gain = 1f
        var turn: FloatArray? = null
        for (pass in 0 until 3) if (pass == 0 || abs(TARGET - now) > 0.2) {   // always once, for the peaks; easing them costs a little loudness, so look again
            up = min(20.0, up + TARGET - now)
            gain = 10.0.pow(up / 20).toFloat()
            turn = ease(x, gain, turn, rate)
            now = measure(x, rate.toDouble(), gain, turn = turn)
        }
        for (side in listOf(x.left, x.right)) for (i in side.indices) side[i] *= gain * turn!![i]
        return x
    }

    private fun ease(x: Clip, gain: Float, reuse: FloatArray?, rate: Int): FloatArray {
        val turn = reuse ?: FloatArray(x.left.size)
        for (i in turn.indices) turn[i] = min(1f, CEILING / max(max(abs(x.left[i]), abs(x.right[i])) * gain, 1e-9f))
        val down = 10.0.pow(6.0 / 20 / (0.004 * rate)).toFloat()   // 6 dB in 4 ms, and back in 120 ms
        val back = 10.0.pow(6.0 / 20 / (0.12 * rate)).toFloat()
        for (i in turn.size - 2 downTo 0) turn[i] = min(turn[i], turn[i + 1] * down)
        for (i in 1 until turn.size) turn[i] = min(turn[i], turn[i - 1] * back)
        return turn
    }
}
