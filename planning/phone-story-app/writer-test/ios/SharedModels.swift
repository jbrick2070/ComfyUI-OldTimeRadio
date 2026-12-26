// One copy of a model for every app that wants it. iOS keeps each app's files apart, so this is a folder the person picks once, such as "On My iPhone",
// and an "AI Models" folder inside it. Any app can join in: the layout is in SHARED_MODELS.md. Nothing in there is trusted until every byte has been
// checked against the fingerprints this app came with, and downloads are finished in our own storage before a whole model is put there.
import CryptoKit
import Foundation

/// The note beside every shared model, so an app can tell what it is without guessing from names.
struct SharedNote: Codable, Equatable, Sendable {
    struct Piece: Codable, Equatable, Sendable { let path: String, bytes: Int64, sha256: String }
    var format = 1
    let name: String, publisher: String, source: String, license: String, files: [Piece], addedBy: String
}

enum SharedModels {
    static let folderName = "AI Models", noteName = "model.json", savedAs = "sharedModelsFolder"
    struct Trouble: LocalizedError { let errorDescription: String? }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var home: URL?                    // the "AI Models" folder, while we may use it
    nonisolated(unsafe) private static var picked: URL?
    nonisolated(unsafe) private static var trusted: [String: URL] = [:]   // models checked byte by byte since the app was opened
    static var root: URL? { lock.withLock { home } }
    static func place(_ id: String) -> URL? { lock.withLock { trusted[id] } }
    static func distrust(_ id: String) { lock.withLock { trusted[id] = nil } }

    /// Opens the folder picked on an earlier day. False when there is none, or it was moved away or deleted.
    static func reopen() -> Bool {
        guard root == nil, let data = UserDefaults.standard.data(forKey: savedAs) else { return root != nil }
        var old = false
        guard let url = try? URL(resolvingBookmarkData: data, bookmarkDataIsStale: &old), (try? open(url)) != nil else { return false }
        if old { try? remember(url) }
        return true
    }
    /// Starts using a folder the person just picked.
    static func begin(_ url: URL) throws { try open(url); try remember(url) }
    /// Stops using it. What is in the folder stays, since other apps may need it.
    static func end() {
        UserDefaults.standard.removeObject(forKey: savedAs)
        lock.withLock { picked?.stopAccessingSecurityScopedResource(); picked = nil; home = nil; trusted = [:] }
    }
    private static func remember(_ url: URL) throws { UserDefaults.standard.set(try url.bookmarkData(), forKey: savedAs) }
    private static func open(_ url: URL) throws {
        let scoped = url.startAccessingSecurityScopedResource(), at = url.lastPathComponent == folderName ? url : url.appending(path: folderName)
        do {
            try FileManager.default.createDirectory(at: at, withIntermediateDirectories: true)
            let about = at.appending(path: "README.txt")
            if !FileManager.default.fileExists(atPath: about.path) { try Data(readme.utf8).write(to: about, options: .atomic) }
        } catch { if scoped { url.stopAccessingSecurityScopedResource() }; throw Trouble(errorDescription: "That folder can’t be written to. Pick one that is on this device, not in the cloud.") }
        var kept = at, values = URLResourceValues(); values.isExcludedFromBackup = true
        try? kept.setResourceValues(values)
        lock.withLock { if let was = picked { was.stopAccessingSecurityScopedResource() }; picked = scoped ? url : nil; home = at; trusted = [:] }
    }

    /// A folder in there that says it holds every one of these files, at their right sizes. It goes by content, so any app may have put it there under any name.
    static func find(_ files: [SharedNote.Piece]) -> URL? {
        guard let root, let walk = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles, .skipsPackageDescendants]) else { return nil }
        for case let at as URL in walk {
            if walk.level > 5 { walk.skipDescendants(); continue }
            guard at.lastPathComponent == noteName, let data = try? Data(contentsOf: at), data.count < 4_000_000, let note = try? JSONDecoder().decode(SharedNote.self, from: data) else { continue }
            let folder = at.deletingLastPathComponent()
            if files.allSatisfy({ note.files.contains($0) && size(folder.appending(path: $0.path)) == $0.bytes }) { return folder }
        }
        return nil
    }
    /// Reads every byte. Only then may the app use what somebody else could have changed.
    static func check(_ id: String, _ files: [SharedNote.Piece], in folder: URL) -> Bool {
        let good = files.allSatisfy { (try? fingerprint(folder.appending(path: $0.path))) == $0.sha256 }
        if good { lock.withLock { trusted[id] = folder } }
        return good
    }
    /// Looks through a folder, or at one file, for these exact files, whatever they are called there. Size first, then every byte.
    static func match(_ files: [SharedNote.Piece], in place: URL) -> [String: URL] {
        let keys: [URLResourceKey] = [.isRegularFileKey, .fileSizeKey]
        var seen = 0, sums: [URL: String] = [:], out: [String: URL] = [:]
        let walk = FileManager.default.enumerator(at: place, includingPropertiesForKeys: keys, options: [.skipsHiddenFiles])
        var next: URL? = (try? place.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true ? place : walk?.nextObject() as? URL
        while let at = next, seen < 5000, out.count < files.count {
            seen += 1; next = walk?.nextObject() as? URL
            guard let facts = try? at.resourceValues(forKeys: Set(keys)), facts.isRegularFile == true, let size = facts.fileSize else { continue }
            for file in files where out[file.path] == nil && file.bytes == Int64(size) {
                if sums[at] == nil { sums[at] = (try? fingerprint(at)) ?? "" }
                if sums[at] == file.sha256 { out[file.path] = at }
            }
        }
        return out
    }
    /// Puts a whole, checked model in the shared folder. It is copied beside its place first, so another app never sees half of one.
    static func add(_ note: SharedNote, from ours: URL) throws -> URL {
        guard let root else { throw Trouble(errorDescription: "The shared folder is not there anymore.") }
        let version = SHA256.hash(data: Data(note.source.utf8)).prefix(4).map { String(format: "%02x", $0) }.joined()
        let place = root.appending(path: plain(note.publisher)).appending(path: plain(note.name)).appending(path: version), near = place.deletingLastPathComponent().appending(path: ".new-\(UUID().uuidString)"), disk = FileManager.default
        try disk.createDirectory(at: near, withIntermediateDirectories: true)
        defer { try? disk.removeItem(at: near) }
        for file in note.files {
            let to = near.appending(path: file.path)
            try disk.createDirectory(at: to.deletingLastPathComponent(), withIntermediateDirectories: true)
            try disk.copyItem(at: ours.appending(path: file.path), to: to)   // on the same phone this takes no time and no extra room
        }
        let coder = JSONEncoder(); coder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try coder.encode(note).write(to: near.appending(path: noteName))
        try coordinate(place) { at in if disk.fileExists(atPath: at.path) { try disk.removeItem(at: at) }; try disk.moveItem(at: near, to: at) }
        return place
    }
    static func remove(_ folder: URL) throws { try coordinate(folder, .forDeleting) { try FileManager.default.removeItem(at: $0) } }

    /// Takes turns with other apps that follow the same rules.
    private static func coordinate(_ url: URL, _ how: NSFileCoordinator.WritingOptions = .forReplacing, _ work: (URL) throws -> Void) throws {
        var refused: NSError?, failed: Error?
        NSFileCoordinator().coordinate(writingItemAt: url, options: how, error: &refused) { at in do { try work(at) } catch { failed = error } }
        if let problem = refused ?? failed { throw problem }
    }
    private static func plain(_ words: String) -> String { let kept = words.map { $0.isLetter || $0.isNumber || "-_. ".contains($0) ? $0 : "-" }; return String(kept).trimmingCharacters(in: CharacterSet(charactersIn: ". ")) }
    private static func size(_ url: URL) -> Int64 { ((try? FileManager.default.attributesOfItem(atPath: url.path)[.size]) as? Int64) ?? -1 }
    static func fingerprint(_ url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while try autoreleasepool(invoking: { guard let d = try handle.read(upToCount: 4 << 20), !d.isEmpty else { return false }; hash.update(data: d); return true }) {}
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
    private static let readme = """
    AI Models: one copy for every app

    Apps on this device can keep AI models here, so that each one is downloaded only once.
    Every model has a folder of its own, with a file named model.json that says what it is, where it came from, its license, and the size and
    SHA-256 of every file. An app should check those before it uses a model, and put in only whole models.

    You can delete any folder here. An app that needs it will ask to download it again.
    """
}
