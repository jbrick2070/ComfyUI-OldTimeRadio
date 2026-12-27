// Where the Watch screen puts things: one plan for each way a foldable phone can be held, and for every other screen. The plan is only numbers, so the checks on the Mac can test it.
package com.jbrick2070.storyster.ui

import androidx.activity.compose.LocalActivity
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.platform.LocalDensity
import androidx.window.layout.FoldingFeature
import androidx.window.layout.WindowInfoTracker
import com.jbrick2070.storyster.BuildConfig
import kotlinx.coroutines.delay

/** The part of the window the fold takes, in dp from the left or from the top. */
data class Crease(val upright: Boolean, val from: Float, val to: Float) {
    /** Most phones report a fold with no width. Nothing to press should sit on the bend, so it gets some. */
    fun roomy(): Crease { val middle = (from + to) / 2; return if (to - from >= LEAST) this else copy(from = middle - LEAST / 2, to = middle + LEAST / 2) }
    private companion object { const val LEAST = 24f }
}

sealed interface Fold {
    data object Phone : Fold                                    // the picture with its buttons above and below
    data object Turned : Fold                                   // a phone on its side: the picture fills it, and the buttons come and go
    data object Pocket : Fold                                   // the little screen outside a closed flip phone: a radio
    data class Laptop(val top: Float, val gap: Float) : Fold    // half open and standing: the picture above the fold, everything to touch below it
    data class Book(val left: Float, val gap: Float) : Fold     // half open like a book: the picture on one page, the script on the other
    data object Spread : Fold                                   // flat, wide and big: the picture with the script beside it
    data object Tower : Fold                                    // flat and big: the picture with the script under it

    companion object {
        /** `shared` is a window that has only part of the screen. It keeps its buttons, and it is never a pocket radio. */
        fun plan(w: Float, h: Float, crease: Crease? = null, shared: Boolean = false): Fold {
            crease?.roomy()?.let { if (it.upright) { if (it.from >= 240 && w - it.to >= 240) return Book(it.from, it.to - it.from) } else if (it.from >= 160 && h - it.to >= 220) return Laptop(it.from, it.to - it.from) }
            val long = maxOf(w, h); val short = minOf(w, h)
            return when {
                !shared && long < 500 && long < short * 1.4f -> Pocket
                !shared && w > h && h < 500 -> Turned
                w >= 720 && w > h -> Spread
                short >= 600 -> Tower
                else -> Phone
            }
        }
    }
}

/** The fold, while the phone is bent or when a real gap parts the screen. Flat phones and phones without one have none. */
@Composable fun crease(): Crease? {
    val activity = LocalActivity.current ?: return null
    val density = LocalDensity.current.density
    if (BuildConfig.APPLICATION_ID.endsWith(".test")) {   // for tests: `crease` is `down` or `across`, and where the fold is in dp
        val asked by produceState<String?>(null) { while (true) { value = activity.intent.getStringExtra("crease"); delay(300) } }
        asked?.split(" ")?.let { (way, at) -> return Crease(way == "down", at.toFloat(), at.toFloat()) }
    }
    val windows = remember(activity) { WindowInfoTracker.getOrCreate(activity).windowLayoutInfo(activity) }
    val fold by produceState<FoldingFeature?>(null, windows) { windows.collect { all -> value = all.displayFeatures.filterIsInstance<FoldingFeature>().firstOrNull { it.isSeparating } } }
    return fold?.let { val upright = it.orientation == FoldingFeature.Orientation.VERTICAL; val b = it.bounds; if (upright) Crease(true, b.left / density, b.right / density) else Crease(false, b.top / density, b.bottom / density) }
}
