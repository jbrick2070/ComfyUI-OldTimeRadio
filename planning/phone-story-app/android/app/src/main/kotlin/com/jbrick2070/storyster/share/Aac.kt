// Turns a show's sound into AAC in an .m4a file, about a tenth of the size, a small piece at a time.
package com.jbrick2070.storyster.share

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import com.jbrick2070.storyster.sound.Clip
import com.jbrick2070.storyster.sound.Sound
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.File
import java.nio.ByteOrder
import kotlin.math.min

object Aac {
    /** `sound` is at 24 kHz; the file is at 48. */
    suspend fun save(sound: Clip, file: File) {
        val rate = 48000
        val total = sound.left.size * 2
        val format = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, rate, 2).apply {
            setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC); setInteger(MediaFormat.KEY_BIT_RATE, 160_000); setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16384)
        }
        val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
        val muxer = MediaMuxer(file.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        try {
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()
            val info = MediaCodec.BufferInfo()
            val block = ShortArray(8192)
            var at = 0
            var fed = false
            var ended = false
            var track = -1
            while (true) {
                currentCoroutineContext().ensureActive()
                if (!fed) codec.dequeueInputBuffer(10_000).let { slot ->
                    if (slot < 0) return@let
                    val room = codec.getInputBuffer(slot)!!.order(ByteOrder.LITTLE_ENDIAN).apply { clear() }.asShortBuffer()
                    val n = min(min(room.remaining() / 2, block.size / 2), total - at)
                    for (i in 0 until n) { block[i * 2] = (Sound.at(sound.left, at + i).coerceIn(-1f, 1f) * 32767).toInt().toShort(); block[i * 2 + 1] = (Sound.at(sound.right, at + i).coerceIn(-1f, 1f) * 32767).toInt().toShort() }
                    room.put(block, 0, n * 2)
                    fed = at + n >= total
                    codec.queueInputBuffer(slot, 0, n * 4, at * 1_000_000L / rate, if (fed) MediaCodec.BUFFER_FLAG_END_OF_STREAM else 0)
                    at += n
                }
                while (true) {   // everything that is done; waiting only when there is nothing left to feed
                    val out = codec.dequeueOutputBuffer(info, if (fed) 10_000 else 0)
                    if (out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) { track = muxer.addTrack(codec.outputFormat); muxer.start(); continue }
                    if (out < 0) break
                    if (info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0) muxer.writeSampleData(track, codec.getOutputBuffer(out)!!, info)
                    codec.releaseOutputBuffer(out, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) { ended = true; break }
                }
                if (ended) break
            }
            muxer.stop()
        } finally { runCatching { codec.release() }; runCatching { muxer.release() } }
    }
}
