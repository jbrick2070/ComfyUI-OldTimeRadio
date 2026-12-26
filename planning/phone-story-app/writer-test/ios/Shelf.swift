// Everything made in the app, kept until it is deleted. Each thing is a folder in Documents/shelf holding
// item.json and its sound, so any maker can add to it and a later maker can build on what is there.
import AVFoundation
import Observation

struct ShelfItem: Codable, Identifiable, Sendable {
    let id: UUID, kind: Make, title: String, seconds: Double, made: Date
    var cues: [Cue]   // who says what and when, for makers that add pictures
}

@MainActor @Observable final class Shelf {
    static let shared = Shelf()
    private static let root = URL.documentsDirectory.appending(path: "shelf")

    private(set) var items: [ShelfItem] = []
    private(set) var trouble = ""
    private(set) var onAir: UUID?          // what the player holds
    private(set) var playing = false
    private var player: AVAudioPlayer?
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
    /// The sound to play or share. The full one is newer whenever it is there.
    func file(_ id: UUID) -> URL? { [full(id), small(id)].first { FileManager.default.fileExists(atPath: $0.path) } }

    /// Puts a finished sound on the shelf. The same id again replaces it, as when a show gets new music.
    func keep(_ item: ShelfItem, sound: URL) {
        do {
            try FileManager.default.createDirectory(at: folder(item.id), withIntermediateDirectories: true)
            let next = folder(item.id).appending(path: "next.wav")
            try? FileManager.default.removeItem(at: next)
            try FileManager.default.copyItem(at: sound, to: next)
            _ = try FileManager.default.replaceItemAt(full(item.id), withItemAt: next)
            try JSONEncoder().encode(item).write(to: folder(item.id).appending(path: "item.json"), options: .atomic)
        } catch { trouble = "Could not keep \(item.title). \(error.localizedDescription)"; return }
        trouble = ""
        if let at = items.firstIndex(where: { $0.id == item.id }) { items[at] = item } else { items.insert(item, at: 0) }
        print("SHELF kept \(item.kind.rawValue) '\(item.title)' \(item.seconds) s, \(items.count) on the shelf")
        shrink(item.id)
    }

    /// Swaps the full recording for one about a tenth the size. Anything left over is tried again at the next launch.
    private func shrink(_ id: UUID) {
        let mine = version[id, default: 0] + 1
        version[id] = mine
        let from = full(id), next = folder(id).appending(path: "next\(mine).m4a")
        Task {
            defer { try? FileManager.default.removeItem(at: next) }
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
        version[id, default: 0] += 1
        items.removeAll { $0.id == id }
    }

    func toggle(_ id: UUID) {
        if onAir == id, let player {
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
    func stop() { player?.stop(); player = nil; onAir = nil; playing = false }
    func noticeEnd() { if playing, let player, !player.isPlaying { playing = false } }
    /// How far through its sound this item is, 0 to 1.
    func share(_ id: UUID) -> Double { onAir == id ? (player.map { $0.currentTime / max($0.duration, 0.1) } ?? 0) : 0 }
}
