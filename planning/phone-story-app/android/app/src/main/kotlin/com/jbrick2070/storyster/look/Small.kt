// The small models that come inside the app: Mini Pixel Art draws the cast in dots, Marqo’s classifier looks at what it drew, and LipSync-2D hears what a mouth should do.
// The same numbers as writer-test/ios/Painter.swift, Lips.swift and Mouths.swift.
package com.jbrick2070.storyster.look

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.jbrick2070.storyster.models.GuardEngine
import com.jbrick2070.storyster.models.LipsEngine
import com.jbrick2070.storyster.models.ModelPlace
import com.jbrick2070.storyster.models.PainterEngine
import com.jbrick2070.storyster.sound.Score
import com.jbrick2070.storyster.story.Cue
import com.jbrick2070.storyster.story.Trouble
import com.jbrick2070.storyster.story.json
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

private fun session(place: ModelPlace, name: String): OrtSession = OrtSession.SessionOptions().use { it.setIntraOpNumThreads(4); OrtEnvironment.getEnvironment().createSession(place.map(name), it) }

/**
 * Looks at every finished picture before anybody sees it: Marqo's small classifier for nudity, 22 MB, on this phone and with no switch.
 * The same model and limit as on iPhone (writer-test/ios/Painter.swift). When it cannot say, the picture counts as held back.
 */
class PictureGuard(private val place: ModelPlace) : GuardEngine {
    private var model: OrtSession? = null
    override suspend fun open() = withContext(Dispatchers.Default) { model = session(place, "guard.onnx") }
    override suspend fun close() = withContext(Dispatchers.Default) { model?.close(); model = null }

    override suspend fun chance(dots: IntArray): Float = withContext(Dispatchers.Default) {
        val out = OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), FloatBuffer.wrap(numbers(dots)), longArrayOf(1, 3, SIDE.toLong(), SIDE.toLong())).use { t ->
            model!!.run(mapOf("picture" to t)).use { r -> (r[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } } }
        }
        if (out.size != 2 || out.any { it !in 0f..1f } || kotlin.math.abs(out[0] + out[1] - 1) >= 0.01f) throw Trouble("The picture could not be checked.")
        out[0]
    }
    companion object {
        const val MOST = 0.3f
        private const val SIDE = 384
        /** The picture made large and smooth, with gray where it is see-through: all red, then all green, then all blue, from -1 to 1. */
        fun numbers(dots: IntArray): FloatArray {
            val n = sqrt(dots.size.toDouble()).toInt()
            val flat = Array(3) { c -> FloatArray(n * n) { i -> val a = (dots[i] ushr 24) / 255f; ((dots[i] shr (16 - 8 * c) and 255) * a + 127.5f * (1 - a)) / 127.5f - 1 } }
            val out = FloatArray(3 * SIDE * SIDE)
            for (y in 0 until SIDE) for (x in 0 until SIDE) {
                val u = ((x + 0.5f) * n / SIDE - 0.5f).coerceIn(0f, n - 1f); val v = ((y + 0.5f) * n / SIDE - 0.5f).coerceIn(0f, n - 1f)
                val i = u.toInt(); val j = v.toInt(); val r = min(i + 1, n - 1); val d = min(j + 1, n - 1); val p = u - i; val q = v - j
                for (c in 0 until 3) { val f = flat[c]; out[c * SIDE * SIDE + y * SIDE + x] = (f[j * n + i] * (1 - p) + f[j * n + r] * p) * (1 - q) + (f[d * n + i] * (1 - p) + f[d * n + r] * p) * q }
            }
            return out
        }
    }
}

class PixelPainter(private val place: ModelPlace) : PainterEngine {
    override val size = 16
    private var model: OrtSession? = null
    private var vocab = emptyMap<String, Long>()
    private var palette = ByteArray(0)

    override suspend fun open() = withContext(Dispatchers.Default) {
        vocab = json.decodeFromString(place.text("vocab.json").joinToString("\n"))
        palette = place.map("palette.bin").let { b -> ByteArray(b.remaining()).also { b.get(it) } }
        model = session(place, "model.onnx")
    }
    override suspend fun close() = withContext(Dispatchers.Default) { model?.close(); model = null; vocab = emptyMap() }

    /** Up to twelve words it knows. Empty dots are 0. */
    override suspend fun paint(words: String, seed: Long): IntArray = withContext(Dispatchers.Default) {
        val known = Regex("[a-z0-9]+(?:[-'][a-z0-9]+)*").findAll(words.lowercase()).mapNotNull { vocab[it.value] }.filter { it > 1 }.distinct().take(12).toList()
        if (known.isEmpty()) return@withContext IntArray(256)
        val ids = LongArray(24).also { for ((i, id) in known.withIndex()) it[i] = id; it[12] = 2 }   // the second row draws from no words at all
        val env = OrtEnvironment.getEnvironment()
        var z = noise(1024, seed)
        for (step in 0 until STEPS) {
            ensureActive()
            val time = 1 - 0.95f * step / (STEPS - 1)
            val next = if (step == STEPS - 1) 0f else 1 - 0.95f * (step + 1) / (STEPS - 1)
            val guess = OnnxTensor.createTensor(env, FloatBuffer.wrap(z + z), longArrayOf(2, 4, 16, 16)).use { a ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(time, time)), longArrayOf(2)).use { t ->
                    OnnxTensor.createTensor(env, LongBuffer.wrap(ids), longArrayOf(2, 12)).use { w -> model!!.run(mapOf("z" to a, "t" to t, "cap_ids" to w)).use { out -> (out[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } } } }
                }
            }
            val keep = next / time
            z = FloatArray(1024) { keep * z[it] + (1 - keep) * (guess[1024 + it] + 1.5f * (guess[it] - guess[1024 + it])) }
        }
        IntArray(256) { p -> if (z[768 + p] < 0) 0 else nearest((z[p] + 1) * 127.5f, (z[256 + p] + 1) * 127.5f, (z[512 + p] + 1) * 127.5f) }
    }

    private fun nearest(r: Float, g: Float, b: Float): Int {
        var best = 0
        var least = Float.MAX_VALUE
        for (i in 1 until palette.size / 3) {
            val x = (palette[i * 3].toInt() and 255) - r; val y = (palette[i * 3 + 1].toInt() and 255) - g; val w = (palette[i * 3 + 2].toInt() and 255) - b
            val far = x * x + y * y + w * w
            if (far < least) { least = far; best = i }
        }
        return (255 shl 24) or ((palette[best * 3].toInt() and 255) shl 16) or ((palette[best * 3 + 1].toInt() and 255) shl 8) or (palette[best * 3 + 2].toInt() and 255)
    }

    companion object {
        private const val STEPS = 16
        /** The same seed always gives the same noise, so a picture can be made again. */
        fun noise(count: Int, seed: Long): FloatArray {
            var state = seed * -0x2ecbd2bca17d016bL + 1
            fun uniform(): Float {
                state += -0x61c8864680b583ebL
                var z = state
                z = (z xor (z ushr 30)) * -0x40a7b892e31b1a47L; z = (z xor (z ushr 27)) * -0x6b2fb644ecceee15L
                return (((z xor (z ushr 31)) ushr 40).toFloat() + 0.5f) / (1 shl 24)
            }
            return FloatArray(count) { val r = uniform(); sqrt(-2 * ln(r)) * cos(2 * PI.toFloat() * uniform()) }
        }
    }
}

class LipSync(private val place: ModelPlace) : LipsEngine {
    private var model: OrtSession? = null
    private var ear: Ear? = null
    override suspend fun open() = withContext(Dispatchers.Default) {
        ear = Ear(place.map("slaney_mel_fb.bin").order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().let { b -> FloatArray(b.remaining()).also { b.get(it) } })
        model = session(place, "lipsync_student_offline_int8.onnx")
    }
    override suspend fun close() = withContext(Dispatchers.Default) { model?.close(); model = null; ear = null }

    override suspend fun mouths(voice: FloatArray): FloatArray = withContext(Dispatchers.Default) {
        val quiet = 3200   // a little on both sides, so the first and last sounds are heard whole
        val low = slower(voice)
        val mel = ear!!.hear(FloatArray(low.size + quiet * 2).also { low.copyInto(it, quiet) })
        val frames = mel.size / 80
        if (frames < 8) return@withContext FloatArray(0)
        val env = OrtEnvironment.getEnvironment()
        val c = OnnxTensor.createTensor(env, FloatBuffer.wrap(mel), longArrayOf(1, frames.toLong(), 80)).use { m -> model!!.run(mapOf("mel" to m)).use { out -> (out["mouth_curves"].get() as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } } } }
        FloatArray(voice.size * Mouths.BEATS / Score.RATE) { i ->
            val a = min(c.size / 3 - 1, ((i.toDouble() / Mouths.BEATS + 0.2) * 50).toInt())
            val b = min(c.size / 3 - 1, a + 1)
            shape((c[a * 3] + c[b * 3]) / 2, max(c[a * 3 + 2], c[b * 3 + 2]))   // closed lips are never averaged away
        }
    }

    /** 24 kHz to 16: soft at the top first, then two sounds out of every three. */
    private fun slower(x: FloatArray): FloatArray {
        fun at(k: Int) = if (k in x.indices) x[k] else 0f
        fun soft(i: Int) = 0.56f * at(i) + 0.27f * (at(i - 1) + at(i + 1)) - 0.05f * (at(i - 2) + at(i + 2))
        return FloatArray(x.size * 2 / 3) { i -> val n = i / 2 * 3; if (i % 2 == 0) soft(n) else (soft(n + 1) + soft(n + 2)) / 2 }
    }

    /** Sound as the model wants it: how strong each of 80 pitches is, 100 times a second. */
    private class Ear(private val bank: FloatArray) {
        private val hann = FloatArray(400) { 0.5f * (1 - cos(2 * PI * it / 400)).toFloat() }
        fun hear(x: FloatArray): FloatArray {
            var sum = 0.0
            for (v in x) sum += v * v
            val rms = sqrt(sum / x.size).toFloat()
            val gain = if (rms > 0.005f) min(10f, 0.1259f / rms) else 1f
            val frames = max(0, (x.size - 400) / 160)
            val out = FloatArray(frames * 80)
            val re = FloatArray(512)
            val im = FloatArray(512)
            val power = FloatArray(257)
            for (f in 0 until frames) {
                for (i in 0 until 512) { re[i] = if (i < 400) x[f * 160 + i] * gain * hann[i] else 0f; im[i] = 0f }
                turn(re, im)
                for (k in 0..256) power[k] = re[k] * re[k] + im[k] * im[k]
                for (m in 0 until 80) { var e = 0f; for (k in 0..256) e += bank[m * 257 + k] * power[k]; out[f * 80 + m] = (ln(max(e, 1e-10f)) + 6) / 4 }
            }
            return out
        }
        /** A plain fast Fourier transform, in place. */
        private fun turn(re: FloatArray, im: FloatArray) {
            val n = re.size
            var j = 0
            for (i in 1 until n) { var bit = n shr 1; while (j and bit != 0) { j = j xor bit; bit = bit shr 1 }; j = j or bit; if (i < j) { val a = re[i]; re[i] = re[j]; re[j] = a } }
            var size = 2
            while (size <= n) {
                val angle = -2 * PI / size
                for (k in 0 until size / 2) {
                    val c = cos(angle * k).toFloat(); val s = sin(angle * k).toFloat()
                    for (i in k until n step size) { val o = i + size / 2; val a = re[o] * c - im[o] * s; val b = re[o] * s + im[o] * c; re[o] = re[i] - a; im[o] = im[i] - b; re[i] += a; im[i] += b }
                }
                size *= 2
            }
        }
    }

    companion object {
        /** The model has real people in mind, whose mouths move very little. A drawn one has to do more to be seen, and lips that are together leave no gap. */
        fun shape(open: Float, shut: Float): Float { val k = ((shut - 0.5f) / 0.3f).coerceIn(0f, 1f); return (open * 1.7f).coerceIn(0f, 1f) * (1 - k * k * (3 - 2 * k)) }
    }
}

/** Loudness and mouth openings, 30 of each a second. */
class Mouths(val loud: FloatArray, val open: FloatArray) {
    fun loud(time: Double) = loud.getOrElse((time * BEATS).toInt()) { 0f }.toDouble()
    fun open(time: Double) = open.getOrElse((time * BEATS).toInt()) { 0f }.toDouble()
    /** One byte a number, loudness first. */
    fun packed() = ByteArray(loud.size * 2) { ((if (it < loud.size) loud[it] else open[it - loud.size]).coerceIn(0f, 1f) * 255).toInt().toByte() }

    companion object {
        const val BEATS = 30
        fun read(b: ByteArray): Mouths {
            val n = b.size / 2
            fun part(from: Int) = FloatArray(n) { (b[from + it].toInt() and 255) / 255f }
            return Mouths(part(0), part(n))
        }

        /** From the voices alone, where each row starts at its own `take`, to where the row is heard. A quiet voice opens its mouth as wide as a loud one. */
        suspend fun follow(voices: FloatArray, cues: List<Cue>, lips: (suspend (FloatArray) -> FloatArray)?): Mouths {
            val loud = FloatArray(((cues.maxOfOrNull { it.end } ?: 0.0) * BEATS).toInt() + 1)
            val open = FloatArray(loud.size)
            val step = Score.RATE / BEATS
            for (cue in cues) {
                val from = ((cue.take ?: continue) * Score.RATE).toInt().coerceIn(0, voices.size)
                val line = voices.copyOfRange(from, min(voices.size, from + ((cue.end - cue.start) * Score.RATE).toInt()))
                if (cue.who.isEmpty() || cue.missed == true && line.all { it == 0f }) continue
                val row = FloatArray(line.size / step) { i -> var s = 0f; for (k in i * step until (i + 1) * step) s += line[k] * line[k]; sqrt(s / step) }
                val top = row.sorted().getOrNull(row.size * 9 / 10) ?: continue
                if (top <= 0.002f) continue   // nothing was said, so the mouth stays shut
                val floor = top * 0.12f
                val first = (cue.start * BEATS).toInt()
                var now = 0f
                for (i in row.indices) { val want = ((row[i] - floor) / max(0.001f, top - floor)).coerceIn(0f, 1f); now += (want - now) * if (want > now) 0.75f else 0.5f; if (first + i < loud.size) { loud[first + i] = now; open[first + i] = now } }
                lips?.invoke(line)?.forEachIndexed { i, v -> if (first + i < open.size) open[first + i] = v }
            }
            return Mouths(loud, open)
        }
    }
}
