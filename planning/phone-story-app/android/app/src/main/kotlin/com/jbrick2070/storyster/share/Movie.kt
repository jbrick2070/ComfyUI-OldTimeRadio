// Turns a kept show into an ordinary movie file: the theater's own projector draws every picture, a few at a time, and the phone's video
// chip packs them as H.264. The sound goes in exactly as it was saved.
package com.jbrick2070.storyster.share

import android.graphics.Bitmap
import android.graphics.Canvas
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.opengl.GLUtils
import android.view.Surface
import com.jbrick2070.storyster.look.Projector
import com.jbrick2070.storyster.look.Shape
import com.jbrick2070.storyster.story.Trouble
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import kotlin.math.ceil

object Movie {
    private const val RATE = 30
    private const val HANDS = 4   // pictures drawn at the same time

    suspend fun make(sound: File, out: File, shape: Shape, captions: Boolean, projector: () -> Projector, told: (Float) -> Unit) {
        val part = File(out.path + ".part")
        out.parentFile?.mkdirs()
        val desk = Executors.newSingleThreadExecutor().asCoroutineDispatcher()   // the video chip's pen belongs to one thread
        try {
            coroutineScope {
                val drawers = List(HANDS) { projector() }
                val total = ceil(drawers[0].reel.seconds * RATE).toInt()
                val blank = List(HANDS) { Channel<Bitmap>(2).also { c -> repeat(2) { c.trySend(Bitmap.createBitmap(shape.width, shape.height, Bitmap.Config.ARGB_8888)) } } }
                val drawn = List(HANDS) { Channel<Bitmap>(2) }
                val hands = List(HANDS) { h -> launch(Dispatchers.Default) {
                    for (i in h until total step HANDS) { val page = blank[h].receive(); drawers[h].draw(Canvas(page), shape.width, shape.height, i.toDouble() / RATE, captions); drawn[h].send(page) }
                } }
                withContext(desk) { pack(sound, part, shape, total, told) { i -> val page = drawn[i % HANDS].receive(); page to { blank[i % HANDS].trySend(page); Unit } } }
                hands.forEach { it.cancel() }
            }
            if (!part.renameTo(out)) throw Trouble("The movie could not be kept.")
        } finally { desk.close(); part.delete() }
    }

    private suspend fun pack(sound: File, file: File, shape: Shape, total: Int, told: (Float) -> Unit, page: suspend (Int) -> Pair<Bitmap, () -> Unit>) = coroutineScope {
        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, shape.width, shape.height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface); setInteger(MediaFormat.KEY_BIT_RATE, shape.width * shape.height * 2); setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR)
            setInteger(MediaFormat.KEY_FRAME_RATE, RATE); setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2); setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
            setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT709); setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED); setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_SDR_VIDEO)
        }
        val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        val muxer = MediaMuxer(file.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        val ear = MediaExtractor()
        var pen: Pen? = null
        try {
            ear.setDataSource(sound.path); ear.selectTrack(0)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            pen = Pen(codec.createInputSurface(), shape.width, shape.height)
            codec.start()
            val info = MediaCodec.BufferInfo()
            val heard = MediaCodec.BufferInfo()
            val room = ByteBuffer.allocateDirect(1 shl 17)
            var picture = -1
            var voice = -1
            fun listen(until: Long) {   // the sound goes in beside the pictures it belongs to
                while (ear.sampleTime in 0..until) { val n = ear.readSampleData(room, 0); if (n < 0) break; heard.set(0, n, ear.sampleTime, MediaCodec.BUFFER_FLAG_KEY_FRAME); muxer.writeSampleData(voice, room, heard); ear.advance() }
            }
            fun drain(last: Boolean): Boolean {
                while (true) {
                    val slot = codec.dequeueOutputBuffer(info, if (last) 10_000 else 0)
                    if (slot == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) { picture = muxer.addTrack(codec.outputFormat); voice = muxer.addTrack(ear.getTrackFormat(0)); muxer.start(); continue }
                    if (slot < 0) { if (last) { ensureActive(); continue } else return false }
                    if (info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0) { muxer.writeSampleData(picture, codec.getOutputBuffer(slot)!!, info); listen(info.presentationTimeUs) }
                    codec.releaseOutputBuffer(slot, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return true
                }
            }
            for (i in 0 until total) {
                ensureActive()
                val (map, done) = page(i)
                pen.draw(map, i * 1_000_000_000L / RATE); done()
                drain(false)
                if (i % 15 == 0) told(i.toFloat() / total)
            }
            codec.signalEndOfInputStream()
            drain(true); listen(Long.MAX_VALUE)
            muxer.stop()
        } finally { pen?.close(); runCatching { codec.release() }; runCatching { muxer.release() }; ear.release() }
    }

    /** Puts one picture at a time on the video chip's surface, each with its own moment. */
    private class Pen(private val surface: Surface, private val width: Int, private val height: Int) {
        private val screen = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        private var context = EGL14.EGL_NO_CONTEXT
        private var sheet: EGLSurface = EGL14.EGL_NO_SURFACE
        private var sized = false

        init {
            fun must(ok: Boolean) { if (!ok) throw Trouble("The movie could not be started on this phone.") }
            must(EGL14.eglInitialize(screen, IntArray(1), 0, IntArray(1), 0))
            val kinds = arrayOfNulls<EGLConfig>(1)
            val found = IntArray(1)
            must(EGL14.eglChooseConfig(screen, intArrayOf(EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8, EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT, EGLExt.EGL_RECORDABLE_ANDROID, 1, EGL14.EGL_NONE), 0, kinds, 0, 1, found, 0) && found[0] > 0)
            context = EGL14.eglCreateContext(screen, kinds[0], EGL14.EGL_NO_CONTEXT, intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE), 0)
            sheet = EGL14.eglCreateWindowSurface(screen, kinds[0], surface, intArrayOf(EGL14.EGL_NONE), 0)
            must(EGL14.eglMakeCurrent(screen, sheet, sheet, context))
            fun shader(kind: Int, text: String) = GLES20.glCreateShader(kind).also { GLES20.glShaderSource(it, text); GLES20.glCompileShader(it) }
            val program = GLES20.glCreateProgram()
            GLES20.glAttachShader(program, shader(GLES20.GL_VERTEX_SHADER, "attribute vec2 p; varying vec2 t; void main() { gl_Position = vec4(p, 0.0, 1.0); t = vec2(p.x + 1.0, 1.0 - p.y) / 2.0; }"))
            GLES20.glAttachShader(program, shader(GLES20.GL_FRAGMENT_SHADER, "precision mediump float; varying vec2 t; uniform sampler2D s; void main() { gl_FragColor = vec4(texture2D(s, t).rgb, 1.0); }"))
            GLES20.glLinkProgram(program); GLES20.glUseProgram(program)
            val corners = ByteBuffer.allocateDirect(32).order(ByteOrder.nativeOrder()).asFloatBuffer().put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)).also { it.position(0) }
            val p = GLES20.glGetAttribLocation(program, "p")
            GLES20.glEnableVertexAttribArray(p); GLES20.glVertexAttribPointer(p, 2, GLES20.GL_FLOAT, false, 0, corners)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, IntArray(1).also { GLES20.glGenTextures(1, it, 0) }[0])
            for (side in listOf(GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_TEXTURE_MAG_FILTER)) GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, side, GLES20.GL_NEAREST)
            for (side in listOf(GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_TEXTURE_WRAP_T)) GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, side, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glViewport(0, 0, width, height)
        }
        fun draw(map: Bitmap, nanos: Long) {
            if (sized) GLUtils.texSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, map) else { GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, map, 0); sized = true }
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            EGLExt.eglPresentationTimeANDROID(screen, sheet, nanos)
            if (!EGL14.eglSwapBuffers(screen, sheet)) throw Trouble("The movie stopped partway.")
        }
        fun close() { EGL14.eglMakeCurrent(screen, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT); EGL14.eglDestroySurface(screen, sheet); EGL14.eglDestroyContext(screen, context); EGL14.eglReleaseThread(); surface.release() }
    }
}

/** The captions as a file other apps can read. A name is written whenever someone new speaks. */
fun subtitles(reel: com.jbrick2070.storyster.look.Reel): String {
    fun stamp(t: Double): String { val ms = (t * 1000 + 0.5).toLong(); return "%02d:%02d:%02d,%03d".format(java.util.Locale.US, ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000) }
    var last = ""
    return reel.captions.mapIndexed { n, one -> val named = one.who.isNotEmpty() && one.who != last; last = one.who; "${n + 1}\n${stamp(one.start)} --> ${stamp(one.end)}\n${if (named) one.who + ": " else ""}${one.lines.joinToString("\n")}\n" }.joinToString("\n")
}

/** The name people see in Files and in a message. */
fun fileName(title: String, kind: String) = title.map { if (it.isLetterOrDigit() || it in " -'’,!&") it else ' ' }.joinToString("").split(" ").filter { it.isNotEmpty() }.joinToString(" ").take(60).trim().ifEmpty { "My show" } + ".$kind"
