// What is on the phone, what is on its way, and how much room is left. Downloads pick up where they left off, and a file
// only gets its real name after every byte of it was checked.
package com.jbrick2070.storyster.models

import android.app.ActivityManager
import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.storage.StorageManager
import com.jbrick2070.storyster.story.Trouble
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest

enum class Shelved { Missing, Loading, Checking, Ready }
data class ModelState(val at: Shelved, val arrived: Long = 0, val trouble: String = "")

class ModelStore(private val context: Context) {
    private val root = File(context.noBackupFilesDir, "models")   // it can always be downloaded again
    private val _states = MutableStateFlow<Map<String, ModelState>>(emptyMap())
    val states: StateFlow<Map<String, ModelState>> = _states
    private fun set(card: ModelCard, state: ModelState) = _states.update { it + (card.id to state) }

    fun look(cards: List<ModelCard>) = cards.forEach { card ->
        if (card.builtIn || folder(card) != null) set(card, ModelState(Shelved.Ready, card.bytes))
        else set(card, ModelState(Shelved.Missing, card.files.sumOf { f -> maxOf(File(own(card), f.path).length(), File(own(card), f.path + ".part").length()).coerceAtMost(f.bytes) }))
    }
    fun ready(card: ModelCard) = _states.value[card.id]?.at == Shelved.Ready

    /** Whether this phone has the memory a model asks for. */
    fun suits(card: ModelCard) = ActivityManager.MemoryInfo().also { context.getSystemService(ActivityManager::class.java).getMemoryInfo(it) }.totalMem >= card.memory

    private fun own(card: ModelCard) = File(root, card.id)
    private fun folder(card: ModelCard) = own(card).takeIf { home -> runCatching { File(home, "ready").readText() }.getOrNull() == card.address && card.files.all { File(home, it.path).length() == it.bytes } }

    fun place(card: ModelCard): ModelPlace = if (card.builtIn) Inside(card.id) else object : ModelPlace {
        override val scratch get() = File(own(card), "made").apply { mkdirs() }
        override fun file(name: String) = File(folder(card) ?: throw Trouble("${card.name} is not on this phone."), name)
        override fun map(name: String): ByteBuffer = FileInputStream(file(name)).use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, it.channel.size()) }
        override fun text(name: String) = file(name).readLines().asSequence()
    }
    private inner class Inside(private val id: String) : ModelPlace {
        override val scratch get() = File(root, "$id/made").apply { mkdirs() }
        override fun file(name: String) = throw Trouble("$name comes inside the app.")
        override fun map(name: String): ByteBuffer = context.assets.openFd("$id/$name").use { fd -> fd.createInputStream().use { it.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.length) } }
        override fun text(name: String) = sequence { context.assets.open("$id/$name").bufferedReader().use { r -> while (true) yield(r.readLine() ?: break) } }
    }

    fun free(): Long = context.getSystemService(StorageManager::class.java).let { it.getAllocatableBytes(it.getUuidForPath(context.noBackupFilesDir)) }
    /** Room it still needs: the rest of the download, what it makes for itself later, and some to spare. */
    fun needs(card: ModelCard) = (card.bytes - (_states.value[card.id]?.arrived ?: 0)).coerceAtLeast(0) + card.extra + 300_000_000

    private fun onWifi(): Boolean {
        val net = context.getSystemService(ConnectivityManager::class.java)
        return net.getNetworkCapabilities(net.activeNetwork)?.let { it.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) && it.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) } == true
    }

    suspend fun download(card: ModelCard, anyNetwork: Boolean = false) = withContext(Dispatchers.IO) {
        if (card.builtIn || ready(card) || _states.value[card.id]?.at in setOf(Shelved.Loading, Shelved.Checking)) return@withContext
        val had = _states.value[card.id]?.arrived ?: 0
        if (!anyNetwork && !onWifi()) return@withContext set(card, ModelState(Shelved.Missing, had, NO_WIFI))
        if (needs(card) > free()) return@withContext set(card, ModelState(Shelved.Missing, had, "Not enough room. It needs ${size(needs(card))} free."))
        var trouble = ""
        try {
            val home = own(card)
            if (home.exists() && runCatching { File(home, "version").readText() }.getOrNull() != card.address) home.deleteRecursively()   // files from another version are never mixed with this one's
            home.mkdirs()
            File(home, "version").writeText(card.address)
            var before = 0L
            for (file in card.files) { fetch(card, file, home, before, anyNetwork); before += file.bytes }
            File(home, "ready").writeText(card.address)
        } catch (e: Trouble) { trouble = e.words } catch (e: IOException) { trouble = "The connection dropped. What arrived so far is kept." } finally { look(listOf(card)) }
        if (trouble.isNotEmpty()) set(card, _states.value.getValue(card.id).copy(trouble = trouble))
    }

    private suspend fun fetch(card: ModelCard, file: ModelFile, home: File, before: Long, anyNetwork: Boolean) {
        val done = File(home, file.path)
        val part = File(home, file.path + ".part")
        if (done.length() == file.bytes) return   // only a checked file gets its real name
        done.parentFile?.mkdirs()
        var tries = 0
        while (part.length() < file.bytes) {
            val had = part.length()
            if (!anyNetwork && !onWifi()) throw Trouble(NO_WIFI)
            try { more(card, file, part, before, anyNetwork) } catch (e: IOException) { if (tries >= 5) throw e; kotlinx.coroutines.delay(2000) }
            if (part.length() > had) tries = 0 else if (++tries > 5) throw Trouble("The download site sent something else. Some Wi-Fi asks you to sign in on a web page first.")
        }
        set(card, ModelState(Shelved.Checking, card.bytes))
        if (part.length() != file.bytes || fingerprint(part) != file.sha256) { part.delete(); throw Trouble("${card.name} arrived damaged. Try again.") }
        if (!part.renameTo(done)) throw Trouble("${card.name} could not be kept.")
    }

    private suspend fun more(card: ModelCard, file: ModelFile, part: File, before: Long, anyNetwork: Boolean) {
        val line = URL(card.address + file.path).openConnection() as HttpURLConnection
        try {
            line.connectTimeout = 20_000; line.readTimeout = 30_000
            line.setRequestProperty("Accept-Encoding", "identity")
            if (part.length() > 0) line.setRequestProperty("Range", "bytes=${part.length()}-")
            val code = line.responseCode
            if (code != 200 && code != 206) throw Trouble("The download site answered $code.")
            RandomAccessFile(part, "rw").use { out ->
                if (code == 200) out.setLength(0)   // it is sending the whole file
                out.seek(out.length())
                val block = ByteArray(1 shl 18)
                var here = out.length()
                var told = 0L
                line.inputStream.use { from ->
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val n = from.read(block)
                        if (n < 0) break
                        if (here + n > file.bytes) { out.setLength(0); throw Trouble("The download site sent something else.") }
                        out.write(block, 0, n); here += n
                        if (here - told > 4_000_000) { told = here; if (!anyNetwork && !onWifi()) throw Trouble(NO_WIFI); set(card, ModelState(Shelved.Loading, before + here)) }
                    }
                }
            }
        } finally { line.disconnect() }
    }

    fun remove(card: ModelCard) { if (!card.builtIn) { own(card).deleteRecursively(); look(listOf(card)) } }

    companion object {
        private const val NO_WIFI = "It needs Wi-Fi. What arrived so far is kept."
        suspend fun fingerprint(file: File): String {
            val sum = MessageDigest.getInstance("SHA-256")
            val block = ByteArray(1 shl 20)
            file.inputStream().use { while (true) { currentCoroutineContext().ensureActive(); val n = it.read(block); if (n < 0) break; sum.update(block, 0, n) } }
            return sum.digest().joinToString("") { "%02x".format(it) }
        }
        fun size(bytes: Long) = if (bytes >= 1_000_000_000) "%.1f GB".format(bytes / 1e9) else "${(bytes + 500_000) / 1_000_000} MB"
    }
}
