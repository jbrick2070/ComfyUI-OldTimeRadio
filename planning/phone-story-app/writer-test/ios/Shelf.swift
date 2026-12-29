// Everything made in the app, kept until it is deleted. Each thing is a folder in Documents/shelf holding
// item.json and its sound or picture, so any maker can add to it and a later maker can build on what is there.
import AVFoundation
import UIKit
import FoundationModels
import Observation

struct ShelfItem: Codable, Identifiable, Sendable {
    let id: UUID, kind: Make, title: String, seconds: Double, made: Date
    var cues: [Cue]   // who says what and when, for makers that add pictures
    var model: String? = nil   // the AI that drew it
    var script: Script? = nil  // what it was made from: the people, places and words. Older shows have none.
    var sheet: SoundSheet? = nil   // what the voices, sound effects and music did with it
    var app: String? = Release.line   // the version that made it. Older ones have none.
    var safety: String? = Safety.shared.stamp   // the rules it was checked with. Older ones have none, and are checked again before they are shown.
    var classic: Bool? = nil   // a page of a book that comes with the app, read out word for word
    var reported: Date? = nil   // when somebody told the maker that something is wrong with it
}

@MainActor @Observable final class Shelf {
    static let shared = Shelf()
    private static let root = URL.documentsDirectory.appending(path: "shelf")

    private(set) var items: [ShelfItem] = []
    private(set) var held: [ShelfItem] = []       // from before today's rules, which stop them. They can only be deleted.
    private(set) var checking: [ShelfItem] = []   // from before today's rules, and not looked at yet
    private(set) var trouble = ""
    private(set) var onAir: UUID?          // what the player holds
    private(set) var playing = false
    private(set) var posters: [UUID: Int] = [:]   // goes up when a poster changes, so whoever shows it looks again
    @ObservationIgnored private var staging: [UUID: Task<Void, Never>] = [:]
    private var player: AVAudioPlayer?
    private var stale = false              // the player holds a recording that has since been replaced
    private var gone: Set<UUID> = []
    private(set) var shrinking: Set<UUID> = []   // sharing waits for these, since the full file is about to go
    private var version: [UUID: Int] = [:]   // so a slow shrink never replaces newer sound
    private var readers: [UUID: Int] = [:]   // who is reading a show's sound files, so a smaller copy does not take them away meanwhile
    func hold(_ id: UUID) { readers[id, default: 0] += 1 }
    func letGo(_ id: UUID) { readers[id, default: 1] -= 1 }
    private func quiet(_ id: UUID) async { while readers[id, default: 0] > 0 { try? await Task.sleep(for: .seconds(1)) } }

    private init() {
        let folders = (try? FileManager.default.contentsOfDirectory(at: Self.root, includingPropertiesForKeys: nil)) ?? []
        folders.forEach(Self.settle)
        items = folders.compactMap { try? JSONDecoder().decode(ShelfItem.self, from: Data(contentsOf: $0.appending(path: "item.json"))) }
            .filter { file($0.id) != nil }.sorted { $0.made > $1.made }
        let now = Safety.shared.version
        held = items.filter { $0.safety == now + " held" }   // once held back they stay so, also when Apple Intelligence is turned off
        let fine: Set<String?> = [now, Safety.shared.stamp]   // what only the word rules saw has to wait as soon as Apple Intelligence is on
        checking = items.filter { !fine.contains($0.safety) && $0.safety != now + " held" }
        items.removeAll { !fine.contains($0.safety) }
        if !checking.isEmpty { Task { await recheck(checking) } }
        for item in items where FileManager.default.fileExists(atPath: full(item.id).path) { shrink(item.id) }
        for item in items where FileManager.default.fileExists(atPath: spoken(item.id, "wav").path) { shrinkVoices(item.id) }
    }
    /// Things made with older rules stay off the shelf until their words and pictures were looked at again. When that cannot be done now, they wait for the next time.
    private func recheck(_ older: [ShelfItem]) async {
        let smart = SystemLanguageModel.default.availability == .available
        for var item in older {
            let famous = item.classic == true || item.script.flatMap { Banks.shared.bank($0.bank) }.map(Banks.shared.famous) == true, home = folder(item.id)
            let line = posterPlan(item.id)?.line ?? "", words = famous ? line : ([item.title] + item.cues.map(\.text) + [item.script?.words ?? "", line]).joined(separator: "\n")
            let files = (FileManager.default.enumerator(at: home, includingPropertiesForKeys: nil)?.allObjects as? [URL] ?? []).filter { ["png", "jpg"].contains($0.pathExtension) }
            var bad = false
            do {
                let whole = try await Safety.shared.read(words, item.kind == .pictures ? .picture : .story)
                if smart, !whole { continue }   // Apple Intelligence was turned off meanwhile, so the rest waits for the next time
                item.safety = whole ? Safety.shared.version : Safety.shared.version + " words"
                bad = try await Task.detached {
                    if files.isEmpty { return false }
                    let eye = try PictureGuard()
                    return try files.contains { file in try autoreleasepool { try UIImage(contentsOfFile: file.path)?.cgImage.map(eye.chance) ?? 0 } >= PictureGuard.most }
                }.value
            } catch { guard Safety.held(error) != nil else { print("SHELF not checked \(error)"); continue }; bad = true }
            guard !gone.contains(item.id), let old = checking.first(where: { $0.id == item.id }) else { continue }
            checking.removeAll { $0.id == item.id }
            if bad { print("SHELF held back \(item.title)") }
            var fresh = old; fresh.safety = bad ? Safety.shared.version + " held" : item.safety   // it may have been changed meanwhile
            let note = home.appending(path: "item.json"), text = try? JSONEncoder().encode(fresh)
            if bad { try? FileManager.default.removeItem(at: MovieShop.folder(item.id)) }   // first, for the room it gives
            do { try text?.write(to: note, options: .atomic) } catch where bad {   // on a full device, over the old one
                do { try text?.write(to: note) } catch { try? FileManager.default.removeItem(at: note) }   // without its note a show is gone, and this one could only be deleted
            } catch {}   // it passed, so its old note will do, and it is read again next time
            if bad { held.append(fresh); continue }
            items.append(fresh); items.sort { $0.made > $1.made }
            if FileManager.default.fileExists(atPath: full(item.id).path) { shrink(item.id) }
        }
        print("SHELF checked \(older.count) older things, \(held.count) held back, \(checking.count) wait")
    }
    /// If the app was closed in the middle of new music, the record says which sound is its own, so the change is finished or forgotten.
    private static func settle(_ folder: URL) {
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        for next in files where next.lastPathComponent.hasPrefix("next") && next.pathExtension == "wav" {
            let mix = (try? JSONDecoder().decode(ShelfItem.self, from: Data(contentsOf: folder.appending(path: "item.json"))))?.sheet?.mix
            if let mix, next.lastPathComponent == "next \(mix).wav" { _ = try? FileManager.default.replaceItemAt(folder.appending(path: "sound.wav"), withItemAt: next) }
            else { try? FileManager.default.removeItem(at: next) }
        }
    }

    private func folder(_ id: UUID) -> URL { Self.root.appending(path: id.uuidString) }
    private func full(_ id: UUID) -> URL { folder(id).appending(path: "sound.wav") }
    private func small(_ id: UUID) -> URL { folder(id).appending(path: "sound.m4a") }
    private func spoken(_ id: UUID, _ kind: String) -> URL { folder(id).appending(path: "voices.\(kind)") }
    /// The voices by themselves, for mouths that move and for new music. Each cue's `take` says where its row starts.
    func voices(_ id: UUID) -> URL? { ["wav", "m4a"].map { spoken(id, $0) }.first { FileManager.default.fileExists(atPath: $0.path) } }
    private func plan(_ id: UUID) -> URL { folder(id).appending(path: "visuals.json") }
    /// The plan as it is kept: the shots, the pictures they need, and which look was chosen. Finished pictures are kept apart from it, for each look.
    private func planned(_ id: UUID) -> VisualSheet? { try? JSONDecoder().decode(VisualSheet.self, from: Data(contentsOf: plan(id))) }
    /// What this show looks like in its own look, or in another: its shots, and the pictures they need with whichever are done.
    func visuals(_ id: UUID, look: String? = nil) -> VisualSheet? {
        planned(id).map { sheet in let name = look ?? sheet.look; return sheet.with(art(id, name), look: name) { FileManager.default.fileExists(atPath: folder(id).appending(path: $0).path) } }
    }
    private func art(_ id: UUID, _ look: String) -> [Picture] { look.isEmpty ? [] : (try? JSONDecoder().decode([Picture].self, from: Data(contentsOf: folder(id).appending(path: "art/\(look)/pictures.json")))) ?? [] }
    /// The painted rooms of a show, in every look it has been painted in.
    func rooms(_ id: UUID) -> [URL] { Looks.shared.all.flatMap { look in visuals(id, look: look.id).map { Depth.rooms($0, folder(id)) } ?? [] } }
    /// The show's own folder, where the files its pictures name are.
    func home(_ id: UUID) -> URL { folder(id) }
    private func poster(_ id: UUID) -> URL { folder(id).appending(path: "poster.jpg") }
    /// The show's poster, if one was made.
    func posterFile(_ id: UUID) -> URL? { _ = posters[id]; return FileManager.default.fileExists(atPath: poster(id).path) ? poster(id) : nil }
    /// Whether an AI designed the poster there is.
    func designed(_ id: UUID) -> Bool { _ = posters[id]; return posterPlan(id)?.by != nil }
    private func posterPlan(_ id: UUID) -> PosterPlan? { (try? Data(contentsOf: folder(id).appending(path: "poster.json"))).flatMap { try? JSONDecoder().decode(PosterPlan.self, from: $0) } }
    /// Designs and draws a poster, or draws the one there was again, in the look the show has now. `another`: a new design. False when the old one stays.
    @discardableResult func makePoster(_ id: UUID, another: Bool = false) async -> Bool {
        guard let item = items.first(where: { $0.id == id }), let script = item.script, direct(id) != nil, let sheet = visuals(id), let reel = reel(id) else { return false }
        let note = folder(id).appending(path: "poster.json"), kept = another ? nil : posterPlan(id)
        var plan = kept ?? PosterPlan(script, sheet)
        if kept == nil, Pen.why == nil { do { plan = try await PosterPlan.ask(script, sheet, again: another) } catch { print("POSTER_NOT_DESIGNED \(error)") } }
        if another, plan.by == nil { return false }   // a plain one never takes the place of a designed one
        let show = Showing(title: item.title, script: script, cues: item.cues, visuals: sheet, reel: reel, folder: folder(id)), chosen = plan, to = poster(id)
        guard let data = await Task.detached(priority: .userInitiated, operation: { Poster.draw(chosen, show).flatMap { (try? PictureGuard())?.fine($0) == true ? UIImage(cgImage: $0).jpegData(compressionQuality: 0.88) : nil } }).value, !gone.contains(id) else { return false }
        do { try JSONEncoder().encode(plan).write(to: note, options: .atomic); try data.write(to: to, options: .atomic); posters[id, default: 0] += 1 } catch { print("POSTER_NOT_KEPT \(error)"); return false }
        print("POSTER '\(item.title)' \(plan.line) \(plan.stars)")
        return true
    }
    /// Remembers which look a show is seen in. False when it could not be written.
    @discardableResult func wear(_ id: UUID, look: String) -> Bool {
        guard var sheet = planned(id) else { return false }
        sheet.look = look
        do { try JSONEncoder().encode(sheet).write(to: plan(id), options: .atomic); return true } catch { print("LOOK_NOT_KEPT \(error)"); return false }
    }
    /// Keeps one finished picture: first its file, then the list that names it, so a full phone or a crash leaves everything before it whole.
    /// Says what went wrong, or nil.
    func keepArt(_ id: UUID, look: String, _ picture: Picture, _ image: CGImage) async -> String? {
        let place = "art/\(look)", file = "\(place)/\(UUID().uuidString).png", to = folder(id).appending(path: file), list = folder(id).appending(path: "\(place)/pictures.json")
        guard let data = await Task.detached(priority: .userInitiated, operation: { PaintRoom.png(image) }).value else { return "A picture could not be kept." }
        guard !gone.contains(id), items.contains(where: { $0.id == id }) else { return "That show was deleted." }
        do {
            try FileManager.default.createDirectory(at: to.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: to, options: .atomic)
            var all = art(id, look), one = picture; one.file = file
            let old = all.filter { $0.id == one.id }.map(\.file)
            all.removeAll { $0.id == one.id }; all.append(one)
            try JSONEncoder().encode(all).write(to: list, options: .atomic)
            for name in old { let at = folder(id).appending(path: name); try? FileManager.default.removeItem(at: at); try? FileManager.default.removeItem(at: Depth.file(at)) }
            return nil
        } catch { try? FileManager.default.removeItem(at: to); return "A picture could not be kept. \(error.localizedDescription)" }
    }
    /// Plans the shots of a finished show, once. New music moves the rows but never changes them, so the plan and its pictures stay.
    @discardableResult func direct(_ id: UUID) -> VisualSheet? {
        guard let item = items.first(where: { $0.id == id }), item.kind == .radio else { return nil }
        if let old = planned(id), old.version == VisualSheet.now || !old.look.isEmpty, old.hole(item.script, item.cues, has: { _ in true }) == nil { return old }   // a lost file is redrawn, not replanned
        let sheet = Director.sheet(item.script, item.cues)
        do { try JSONEncoder().encode(sheet).write(to: plan(id), options: .atomic) } catch { print("VISUALS_NOT_KEPT \(error)") }   // it can always be planned again
        print("SHOTS '\(item.title)' \(sheet.fault.isEmpty ? "whole" : "FAULT: \(sheet.fault)"): \(sheet.shots.count) shots, \(sheet.pictures.count) pictures to make")
        return sheet
    }
    /// Whether an AI could still direct this show, or is doing it now.
    func undirected(_ id: UUID) -> Bool { staging[id] != nil || Pen.why == nil && planned(id).map { $0.by == nil } == true && items.first { $0.id == id }?.script != nil }
    /// Lets the writer’s AI read the finished show and choose its light and its strongest moments, once. It takes a few seconds, and without it the plain plan stays.
    func stage(_ id: UUID) async {
        if let going = staging[id] { return await going.value }
        guard Pen.why == nil, let item = items.first(where: { $0.id == id }), let script = item.script, let plain = planned(id), plain.by == nil else { return }
        let work = Task {
            let began = Date(), made = await AIDirector.direct(script, item.cues, plain, ask: AIDirector.beats)
            guard !gone.contains(id), var now = planned(id), now.shots == plain.shots else { return }
            if made.answered == 0, made.later { return print("NOT_DIRECTED_YET \(made.trouble)") }   // busy or cut short, so it is asked again another time
            let good = made.answered > 0 && made.sheet.hole(script, item.cues, has: { _ in true }) == nil
            if good { now.shots = made.sheet.shots }
            now.by = good ? AIModel.writer.id : "rules"   // one that would not, is not asked again
            do { try JSONEncoder().encode(now).write(to: plan(id), options: .atomic) } catch { return print("VISUALS_NOT_KEPT \(error)") }
            print("DIRECTED '\(item.title)' \(made.answered) of \(made.asked) shots in \(Date().timeIntervalSince(began)) s \(made.trouble)")
        }
        staging[id] = work
        await work.value
        staging[id] = nil
    }
    /// The whole show laid out in time: shots, captions and credits, for the screen and for a movie.
    func reel(_ id: UUID, _ shape: Shape = .wide) -> Reel? {
        guard let item = items.first(where: { $0.id == id }), direct(id) != nil, let plan = visuals(id) else { return nil }
        var makers = [Credit(job: "Voices by", name: AIModel.voices.name)]
        if let script = item.script {
            if Banks.shared.bank(script.bank)?.writer.usesAI == true { makers.insert(Credit(job: "Written by", name: AIModel.writer.name), at: 0) }
            if let music = item.sheet?.music, Score.Style(rawValue: music)?.seat != nil { makers.append(Credit(job: "Music by", name: AIModel.band.credit)) }
        }
        if plan.by == AIModel.writer.id { makers.append(Credit(job: "Directed by", name: AIModel.writer.name)) }
        for model in AIModel.pictures where plan.pictures.contains(where: { $0.maker == model.id && !$0.file.isEmpty }) { makers.append(Credit(job: "Pictures by", name: model.credit)) }
        return Reel(title: item.title, script: item.script, cues: item.cues, sheet: item.sheet, visuals: plan, seconds: item.seconds, makers: makers, shape: shape)
    }
    private func picture(_ id: UUID) -> URL { folder(id).appending(path: "picture.png") }
    /// The sound to play or the picture to show. The full sound is newer whenever it is there.
    func file(_ id: UUID) -> URL? { [full(id), small(id), picture(id)].first { FileManager.default.fileExists(atPath: $0.path) } }

    /// Puts a finished sound on the shelf. The same id again replaces it, as when a show gets new music.
    /// False when it could not be kept; `trouble` says why. Something deleted meanwhile stays deleted.
    @discardableResult func keep(_ item: ShelfItem, sound: URL, voices: URL? = nil) -> Bool {
        guard !gone.contains(item.id) else { return true }
        var item = item; item.reported = item.reported ?? items.first { $0.id == item.id }?.reported   // new music does not undo a report
        let next = folder(item.id).appending(path: "next \(item.sheet?.mix.uuidString ?? "").wav"), card = folder(item.id).appending(path: "item.json")
        let before = try? Data(contentsOf: card)
        do {   // everything that needs room is written first, so a full phone leaves the old one whole
            try FileManager.default.createDirectory(at: folder(item.id), withIntermediateDirectories: true)
            try? FileManager.default.removeItem(at: next)
            try FileManager.default.copyItem(at: sound, to: next)
            if let voices, self.voices(item.id) == nil { try FileManager.default.copyItem(at: voices, to: spoken(item.id, "wav")) }   // new music never changes them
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
        if FileManager.default.fileExists(atPath: spoken(item.id, "wav").path) { shrinkVoices(item.id) }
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
                await quiet(id)
                guard version[id] == mine else { return }
                _ = try FileManager.default.replaceItemAt(small(id), withItemAt: next)
                try FileManager.default.removeItem(at: from)
                print("SHELF shrunk to \((try? small(id).resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? -1) bytes")
            } catch { print("SHELF_SHRINK_FAILED \(error)") }
        }
    }

    private func shrinkVoices(_ id: UUID) {
        let from = spoken(id, "wav"), next = folder(id).appending(path: "voices \(UUID()).m4a"), to = spoken(id, "m4a")
        if FileManager.default.fileExists(atPath: to.path) { try? FileManager.default.removeItem(at: from); return }   // the app was closed between the two
        Task {
            defer { try? FileManager.default.removeItem(at: next) }
            guard let job = AVAssetExportSession(asset: AVURLAsset(url: from), presetName: AVAssetExportPresetAppleM4A) else { return }
            do {
                try await job.export(to: next, as: .m4a)
                await quiet(id)
                guard FileManager.default.fileExists(atPath: from.path), !FileManager.default.fileExists(atPath: to.path) else { return }
                try FileManager.default.moveItem(at: next, to: to)
                try FileManager.default.removeItem(at: from)
                print("SHELF voices kept, \((try? to.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? -1) bytes")
            } catch { print("SHELF_VOICES_FAILED \(error)") }
        }
    }

    /// Marks that it was reported. Only its card is written, so its sound and pictures are never at risk.
    func report(_ id: UUID) {
        guard let at = items.firstIndex(where: { $0.id == id }) else { return }
        items[at].reported = .now
        do { try JSONEncoder().encode(items[at]).write(to: folder(id).appending(path: "item.json"), options: .atomic) } catch { print("REPORT_NOT_MARKED \(error)") }
    }
    func delete(_ id: UUID) {
        if onAir == id { stop() }
        do { try FileManager.default.removeItem(at: folder(id)) } catch { trouble = "Could not delete that. \(error.localizedDescription)"; return }
        try? FileManager.default.removeItem(at: MovieShop.folder(id))
        version[id, default: 0] += 1; gone.insert(id); shrinking.remove(id)
        items.removeAll { $0.id == id }; held.removeAll { $0.id == id }; checking.removeAll { $0.id == id }
    }

    func toggle(_ id: UUID) {
        if onAir == id, let player, playing || !stale {
            if playing { pause() } else { do { try Air.take(self) { [weak self] in self?.pause() }; playing = player.play() } catch { trouble = "That would not play. \(error.localizedDescription)" } }
            return
        }
        stop()
        guard let file = file(id) else { return }
        do {
            try Air.take(self) { [weak self] in self?.pause() }
            let made = try AVAudioPlayer(contentsOf: file)
            player = made; onAir = id; playing = made.play(); trouble = playing ? "" : "That would not play."
        } catch { trouble = "That would not play. \(error.localizedDescription)" }
    }
    private func pause() { player?.pause(); playing = false }
    func stop() { player?.stop(); player = nil; onAir = nil; playing = false; stale = false; Air.leave(self) }
    func noticeEnd() { if playing, let player, !player.isPlaying { playing = false; Air.leave(self) } }
    /// How far through its sound this item is, 0 to 1.
    func share(_ id: UUID) -> Double { onAir == id ? (player.map { $0.currentTime / max($0.duration, 0.1) } ?? 0) : 0 }
}
