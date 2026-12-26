// What a show needs before it can be drawn: its letters, its mouths and its pixel actors. The screen, the movie and the poster all start here.
package com.jbrick2070.storyster.look

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Typeface
import com.jbrick2070.storyster.App
import com.jbrick2070.storyster.story.Show
import java.io.File

object Faces {
    val bold: Typeface = Typeface.create("sans-serif", Typeface.BOLD)
    val narrow: Typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)
}

/** Everything read from a show's folder, once, so many projectors can share it. */
class Reels(private val show: Show, private val home: File) {
    private val mouths = File(home, "mouths.bin").takeIf { it.exists() }?.let { Mouths.read(it.readBytes()) }
    val dotted = show.script.cast.indices.any { File(home, "actor-$it.png").exists() }   // whether this show can be seen in pixels
    private val actors by lazy { show.script.cast.mapIndexedNotNull { n, one -> File(home, "actor-$n.png").takeIf { it.exists() }?.let { one.name to BitmapFactory.decodeFile(it.path, BitmapFactory.Options().apply { inScaled = false }) } }.toMap() }
    fun projector(look: String, shape: Shape = Shape.Wide) = Projector(show, mouths, if (look == "pixel") actors else emptyMap(), Faces.bold, Faces.narrow, shape)
}

object Poster {
    /** A picture for the shelf: the first shot with somebody in it. Drawn once and kept. */
    fun of(app: App, show: Show): Bitmap {
        val file = File(app.shelf.home(show), "poster.png")
        BitmapFactory.decodeFile(file.path)?.let { return it }
        val projector = Reels(show, app.shelf.home(show)).projector("shadow")
        val shot = projector.reel.parts.firstOrNull { it.shot.kind == ShotKind.Wide && it.shot.seen.isNotEmpty() } ?: projector.reel.parts.first()
        val map = Bitmap.createBitmap(480, 270, Bitmap.Config.ARGB_8888)
        projector.draw(Canvas(map), 480, 270, shot.start + minOf(1.0, (shot.end - shot.start) * 0.6), captions = false, calm = true)
        runCatching { val part = File(file.path + ".part"); part.outputStream().use { map.compress(Bitmap.CompressFormat.PNG, 100, it) }; part.renameTo(file) }
        return map
    }
}
