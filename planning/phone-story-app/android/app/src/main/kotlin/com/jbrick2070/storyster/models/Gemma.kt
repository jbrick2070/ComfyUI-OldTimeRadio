// Gemma, or any other model in a .litertlm file, run by Google's LiteRT-LM on the graphics chip, or on the processor when that fails.
package com.jbrick2070.storyster.models

import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext
import com.google.ai.edge.litertlm.Engine as LiteRt

class GemmaWriter(private val card: ModelCard, private val place: ModelPlace) : WriterEngine {
    private var engine: LiteRt? = null

    override suspend fun open() = withContext(Dispatchers.IO) {
        val file = place.file(card.files[0].path)
        for (backend in listOf(Backend.GPU(), Backend.CPU())) {
            val made = LiteRt(EngineConfig(modelPath = file.path, backend = backend, maxNumTokens = 4096, cacheDir = place.scratch.path))
            try { made.initialize(); engine = made; Log.i("Storyster", "GEMMA open on ${backend::class.simpleName}"); return@withContext } catch (e: Exception) { Log.w("Storyster", "GEMMA ${backend::class.simpleName} failed", e); runCatching { made.close() } }
        }
        throw com.jbrick2070.storyster.story.Trouble("${card.name} would not start. Close other apps and try again.")
    }

    override suspend fun reply(rules: String, request: String, heard: (String) -> Boolean): String = withContext(Dispatchers.IO) {
        val talk = engine!!.createConversation(ConversationConfig(systemInstruction = Contents.of(rules), samplerConfig = SamplerConfig(topK = 64, topP = 0.95, temperature = 1.0), maxOutputToken = 900))
        val text = StringBuffer()
        val end = CompletableDeferred<Throwable?>()   // set only once the model has really stopped
        var enough = false
        var started = false
        try {
            talk.sendMessageStream(request, object : MessageCallback {
                override fun onMessage(message: Message) {
                    if (enough) return
                    text.append(message.toString())
                    if (!heard(text.toString())) { enough = true; talk.cancelProcess() }
                }
                override fun onDone() { end.complete(null) }
                override fun onError(throwable: Throwable) { end.complete(throwable) }
            })
            started = true
            val fault = end.await()
            if (fault != null && !enough) throw java.io.IOException(fault.message, fault)
            text.toString()
        } finally {
            withContext(NonCancellable) {   // closing while it still writes would crash the app
                if (started && !end.isCompleted) { runCatching { talk.cancelProcess() }; end.await() }
                talk.close()
            }
        }
    }

    override suspend fun close() = withContext(Dispatchers.IO) { engine?.close(); engine = null }
}
