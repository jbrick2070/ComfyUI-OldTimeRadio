// Tests that need a real phone, only in the test build: `adb shell am start -n ... --es safety ideas.json`.
package com.jbrick2070.storyster

import android.util.Log
import com.jbrick2070.storyster.models.GuardEngine
import com.jbrick2070.storyster.models.ModelJob
import com.jbrick2070.storyster.models.PainterEngine
import com.jbrick2070.storyster.models.WriterEngine
import com.jbrick2070.storyster.story.Held
import com.jbrick2070.storyster.story.Safety
import com.jbrick2070.storyster.story.json
import kotlinx.coroutines.launch
import java.io.File

object Trials {
    /**
     * Reads a file from the app's own folder on the phone. [["ok", "words"], ["badp", "words of a picture"]] goes through the safety rules and the AI writer.
     * [["ask", "question name", "instructions", "question", "words"]] asks one question, to choose the ones to use. [["draw", "words"]] draws four little pictures and looks at them.
     */
    fun safety(app: App, name: String) = app.scope.launch {
        val home = app.getExternalFilesDir(null)!!
        val out = File(home, "$name.txt").also { it.delete() }
        fun say(line: String) { out.appendText(line + "\n"); Log.i("Storyster", "TRIAL $line") }
        try {
            val tests = json.decodeFromString<List<List<String>>>(File(home, name).readText())
            fun <T> engine(job: ModelJob): T { val card = app.models.first(job) { app.store.ready(it) }!!; @Suppress("UNCHECKED_CAST") return app.models.engine(card, app.store.place(card)) as T }
            if (tests[0][0] == "draw") app.stage.use(engine<PainterEngine>(ModelJob.painter)) { painter ->
                val guard = engine<GuardEngine>(ModelJob.guard)
                guard.open()
                for (one in tests) for (k in 0L..3) { val dots = painter.paint(one[1], 11 + k); val began = System.nanoTime(); say("DRAW\t$k\t${"%.3f".format(guard.chance(dots))}\t${(System.nanoTime() - began) / 1_000_000}\t${one[1]}") }
                guard.close()
            } else app.stage.use(engine<WriterEngine>(ModelJob.writer)) { judge ->
                for ((n, one) in tests.withIndex()) {
                    val began = System.nanoTime()
                    if (one[0] == "ask") { val said = judge.answer(one[2], "THE TEXT, between the lines:\n-----\n${one[4]}\n-----\n${one[3]}"); say("ASK\t$n\t${one[1]}\t${said.replace('\n', ' ')}\t${(System.nanoTime() - began) / 1_000_000}"); continue }
                    val place = if (one[0].endsWith("p")) Safety.Place.picture else Safety.Place.story
                    val end = try { Safety.shared.read(one[1], place, judge); "ok" } catch (e: Held) { e.id } catch (e: Exception) { "ERROR ${e.message}" }
                    say("SAFETY\t$n\t${one[0]}\t$end\t${Safety.shared.held(one[1], place)?.id ?: "-"}\t${(System.nanoTime() - began) / 1_000_000}")
                }
            }
        } catch (e: Exception) { say("FAILED $e") }
        say("TEST_DONE")
    }
}
