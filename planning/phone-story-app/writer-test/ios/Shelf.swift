// Everything made in the app, kept until it is deleted. Each thing is a folder in Documents/shelf holding
// item.json and its sound or picture, so any maker can add to it and a later maker can build on what is there.
import AVFoundation
import Observation

struct ShelfItem: Codable, Identifiable, Sendable {
    let id: UUID, kind: Make, title: String, seconds: Double, made: Date
    var cues: [Cue]   // who says what and when, for makers that add pictures
    var model: String? = nil   // the AI that drew it
    var script: Script? = nil  // what it was made from: the people, places and words. Older shows have none.
}

@MainActor @Observable final class Shelf {
    static let shared = Shelf()
    private static let root = URL.documentsDirectory.appending(path: "shelf")

    private(set) var items: [ShelfItem] = []
    private(set) var trouble = ""
    private(set) var onAir: UUID?          // what the player holds
    private(set) var playing = false
    private var player: AVAudioPlayer?
    private var stale = false              // the player holds a recording that has since been replaced
    private var gone: Set<UUID> = []
    private(set) var shrinking: Set<UUID> = []   // sharing waits for these, since the full file is about to go
    private var version: [UUID: Int] = [:]   // so a slow shrink never replaces newer sound

    private init() {
        let folders = (try? FileManager.default.contentsOfDirectory(at: Self.root, includingPropertiesForKeys: nil)) ?? []
        items = folders.compactMap { try? JSONDecoder().decode(ShelfItem.self, from: Data(contentsOf: $0.appending(path: "item.json"))) }
            .filter { file($0.id) != nil }.sorted { $0.made > $1.made }
        for item in items where FileManager.default.fileExists(atPath: full(item.id).path) { shrink(item.id) }
    }

    private func folder(_ id: UUID) -> URL { Self.root.appending(path: id.uuidString) }
    private func full(_ id: UUID) -> URL { folder(id).appending(path: "sound.wav") }
    private func small(_ id: UUID) -> URL { folder(id).appending(path: "sound.m4a") }
    private func picture(_ id: UUID) -> URL { folder(id).appending(path: "picture.png") }
    /// The sound to play or the picture to show. The full sound is newer whenever it is there.
    func file(_ id: UUID) -> URL? { [full(id), small(id), picture(id)].first { FileManager.default.fileExists(atPath: $0.path) } }

    /// Puts a finished sound on the shelf. The same id again replaces it, as when a show gets new music.
    /// False when it could not be kept; `trouble` says why. Something deleted meanwhile stays deleted.
    @discardableResult func keep(_ item: ShelfItem, sound: URL) -> Bool {
        guard !gone.contains(item.id) else { return true }
        let next = folder(item.id).appending(path: "next.wav"), card = folder(item.id).appending(path: "item.json")
        let before = try? Data(contentsOf: card)
        do {   // everything that needs room is written first, so a full phone leaves the old one whole
            try FileManager.default.createDirectory(at: folder(item.id), withIntermediateDirectories: true)
            try? FileManager.default.removeItem(at: next)
            try FileManager.default.copyItem(at: sound, to: next)
            try JSONEncoder().encode(item).write(to: card, options: .atomic)
            _ = try FileManager.default.replaceItemAt(full(item.id), withItemAt: next)
        } catch {   // leave no half-kept item behind
            if let before { try? FileManager.default.removeItem(at: next); try? before.write(to: card, options: .atomic) } else { try? FileManager.default.removeItem(at: folder(item.id)) }
            trouble = "Could not keep \(item.title). \(error.localizedDescription)"
            return false
        }
        trouble = ""
        if onAir == item.id { stale = true }
        if let at = items.firstIndex(where: { $0.id == item.id }) { items[at] = item } else { items.insert(item, at: 0) }
        print("SHELF kept \(item.kind.rawValue) '\(item.title)' \(item.seconds) s, \(items.count) on the shelf")
        shrink(item.id)
        return true
    }

    /// Puts a picture on the shelf. False when it could not be kept.
    func keep(_ item: ShelfItem, picture data: Data) -> Bool {
        do {
            try FileManager.default.createDirectory(at: folder(item.id), withIntermediateDirectories: true)
            try data.write(to: picture(item.id), options: .atomic)
            try JSONEncoder().encode(item).write(to: folder(item.id).appending(path: "item.json"), options: .atomic)
        } catch {
            try? FileManager.default.removeItem(at: folder(item.id))
            trouble = "Could not keep \(item.title). \(error.localizedDescription)"
            return false
        }
        trouble = ""; items.insert(item, at: 0)
        return true
    }

    /// Swaps the full recording for one about a tenth the size. Anything left over is tried again at the next launch.
    private func shrink(_ id: UUID) {
        let mine = version[id, default: 0] + 1
        version[id] = mine; shrinking.insert(id)
        let from = full(id), next = folder(id).appending(path: "next\(mine).m4a")
        Task {
            defer { try? FileManager.default.removeItem(at: next); if version[id] == mine { shrinking.remove(id) } }
            try? FileManager.default.removeItem(at: next)
            guard let job = AVAssetExportSession(asset: AVURLAsset(url: from), presetName: AVAssetExportPresetAppleM4A) else { return }
            do {
                try await job.export(to: next, as: .m4a)
                guard version[id] == mine else { return }
                _ = try FileManager.default.replaceItemAt(small(id), withItemAt: next)
                try FileManager.default.removeItem(at: from)
                print("SHELF shrunk to \((try? small(id).resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? -1) bytes")
            } catch { print("SHELF_SHRINK_FAILED \(error)") }
        }
    }

    func delete(_ id: UUID) {
        if onAir == id { stop() }
        do { try FileManager.default.removeItem(at: folder(id)) } catch { trouble = "Could not delete that. \(error.localizedDescription)"; return }
        version[id, default: 0] += 1; gone.insert(id); shrinking.remove(id)
        items.removeAll { $0.id == id }
    }

    func toggle(_ id: UUID) {
        if onAir == id, let player, playing || !stale {
            if playing { player.pause(); playing = false } else { playing = player.play() }
            return
        }
        stop()
        guard let file = file(id) else { return }
        do {
            try AVAudioSession.sharedInstance().setCategory(.playback)
            try AVAudioSession.sharedInstance().setActive(true)
            let made = try AVAudioPlayer(contentsOf: file)
            player = made; onAir = id; playing = made.play(); trouble = playing ? "" : "That would not play."
        } catch { trouble = "That would not play. \(error.localizedDescription)" }
    }
    func stop() { player?.stop(); player = nil; onAir = nil; playing = false; stale = false }
    func noticeEnd() { if playing, let player, !player.isPlaying { playing = false } }
    /// How far through its sound this item is, 0 to 1.
    func share(_ id: UUID) -> Double { onAir == id ? (player.map { $0.currentTime / max($0.duration, 0.1) } ?? 0) : 0 }
}
