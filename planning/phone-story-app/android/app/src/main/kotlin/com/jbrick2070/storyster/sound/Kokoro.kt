// Kokoro on ONNX Runtime. Our own Pronounce supplies the sounds, so nothing here depends on espeak or sherpa-onnx.
package com.jbrick2070.storyster.sound

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.jbrick2070.storyster.models.ModelPlace
import com.jbrick2070.storyster.models.VoiceEngine
import com.jbrick2070.storyster.story.KokoroVoice
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.abs

/** missed: some of the words, or all of them, could not be spoken. */
class Take(val samples: FloatArray, val sounds: String, val missed: Boolean)

class KokoroVoices(private val place: ModelPlace, private val model: String = "model.int8.onnx", private val threads: Int = 4, private val extra: Map<String, String> = emptyMap()) : VoiceEngine {
    private var session: OrtSession? = null
    private var styles: FloatBuffer? = null
    private var tokens = emptyMap<Char, Long>()
    private var us: Pronounce? = null
    private var gb: Pronounce? = null

    override suspend fun open() = withContext(Dispatchers.Default) {
        val options = OrtSession.SessionOptions().apply { setIntraOpNumThreads(threads); setCPUArenaAllocator(false); setMemoryPatternOptimization(false) }
        session = options.use { OrtEnvironment.getEnvironment().createSession(place.map(model), it) }
        styles = place.map("voices.bin").order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        tokens = readTokens(place.text("tokens.txt"))
    }

    override suspend fun close() = withContext(Dispatchers.Default) { session?.close(); session = null; styles = null; us = null; gb = null }

    /** One line. A long speech is read a piece at a time, because Kokoro loses its place after about 500 sounds. */
    override suspend fun record(text: String, voice: KokoroVoice): Take = withContext(Dispatchers.Default) {
        val takes = mutableListOf<FloatArray>()
        val sounds = mutableListOf<String>()
        var missed = false
        fun say(piece: String): Boolean {
            ensureActive()
            val symbols = words(voice).line(piece)
            val made = speak(symbols, voice)
            if (made.none { abs(it) > 0.003f }) return false
            if (takes.isNotEmpty()) takes += FloatArray(Score.RATE / 5)
            takes += made; sounds += symbols
            return true
        }
        for (piece in if (text.length > 300) Reading.pieces(text, 280) else listOf(text)) if (!say(piece))
            for (part in Reading.pieces(piece, 90)) if (!say(part)) missed = true   // once more, in shorter pieces; what is said is kept
        val all = FloatArray(takes.sumOf { it.size })
        var at = 0
        for (take in takes) { take.copyInto(all, at); at += take.size }
        Take(all, sounds.joinToString(" "), missed || takes.isEmpty())
    }

    private fun words(voice: KokoroVoice) =
        if (voice.british) gb ?: Pronounce(place.text("lexicon-gb-en.txt"), true, extra).also { gb = it } else us ?: Pronounce(place.text("lexicon-us-en.txt"), false, extra).also { us = it }

    private fun speak(symbols: String, voice: KokoroVoice): FloatArray {
        val codes = symbols.mapNotNull { tokens[it] }
        if (codes.isEmpty() || codes.size > LONGEST) return FloatArray(0)
        val env = OrtEnvironment.getEnvironment()
        val style = FloatArray(STYLE)
        styles!!.duplicate().apply { position((voice.id * LENGTHS + codes.size) * STYLE) }.get(style)   // a voice sounds a little different in long lines
        val padded = LongArray(codes.size + 2).also { for (i in codes.indices) it[i + 1] = codes[i] }
        OnnxTensor.createTensor(env, LongBuffer.wrap(padded), longArrayOf(1, padded.size.toLong())).use { t ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(style), longArrayOf(1, STYLE.toLong())).use { s ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(1f)), longArrayOf(1)).use { speed ->
                    session!!.run(mapOf("tokens" to t, "style" to s, "speed" to speed)).use { out -> val b = (out[0] as OnnxTensor).floatBuffer; return FloatArray(b.remaining()).also { b.get(it) } }
                }
            }
        }
    }

    companion object {
        private const val LENGTHS = 510
        private const val STYLE = 256
        private const val LONGEST = 509
        /** "ʃ 131" on each line; the line that starts with a space is the space itself. */
        fun readTokens(lines: Sequence<String>) = lines.filter { it.length > 2 }.associate { it[0] to it.substringAfterLast(' ').toLong() }
    }
}
