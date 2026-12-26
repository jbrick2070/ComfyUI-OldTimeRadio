// Every AI in the app by its real name, and the downloads for the ones that are too big to build in.
import CoreML
import CryptoKit
import Observation
import SwiftUI

struct ModelFile: Sendable { let path: String, bytes: Int64, sha256: String }

/// Where a model that is not built in comes from. The address names one exact version, so it can never change under us.
struct ModelSource: Sendable {
    let address: URL, files: [ModelFile]
    var compiles = false   // its Core ML packages are prepared for this phone after they arrive
    var bytes: Int64 { files.reduce(0) { $0 + $1.bytes } }
}

struct AIModel: Identifiable, Sendable {
    let id: String, name: String, maker: String, icon: String
    let job: String       // what it does here, in a few words
    let story: String     // what it is, for the curious
    let license: String, page: URL
    let bytes: Int64?     // nil: it is part of iOS
    var source: ModelSource? = nil   // nil: built in
    var notice = ""       // what its license asks us to say in the credits
    var credit: String { notice.isEmpty ? name : "\(name), \(notice)" }
}

extension AIModel {
    static let writer = AIModel(id: "apple", name: "Apple Foundation Model", maker: "Apple", icon: "text.quote", job: "Writes the story",
        story: "The language model behind Apple Intelligence. It writes each show in steps: a plan, then one act at a time, with the app checking its work and asking again when something is off.",
        license: "Part of iOS", page: URL(string: "https://developer.apple.com/documentation/foundationmodels")!, bytes: nil)
    static let voices = AIModel(id: "kokoro", name: "Kokoro-82M", maker: "hexgrad", icon: "waveform", job: "Speaks every line",
        story: "A small voice model. The 82M is its size: 82 million numbers, tiny for an AI. It turns the sounds of each word into speech, in American and British voices.",
        license: "Apache 2.0", page: URL(string: "https://huggingface.co/hexgrad/Kokoro-82M")!, bytes: 204_000_000)
    static let band = AIModel(id: "magenta", name: "Magenta RealTime 2", maker: "Google", icon: "pianokeys", job: "Plays the music",
        story: "A music model that plays live instead of picking from recordings. The app tells it what the scene feels like, and it improvises from there.",
        license: "CC BY 4.0", page: URL(string: "https://huggingface.co/google/magenta-realtime-2")!, bytes: 524_000_000, notice: "by Google, CC BY 4.0")
    static let mini = AIModel(id: "mini", name: "Mini Pixel Art", maker: "AnticPan", icon: "square.grid.3x3.fill", job: "Little pixel characters",
        story: "One of the smallest picture models anywhere: 4 million numbers. It draws 16 by 16 dots and leaves the background empty, so its characters can stand on a stage. It learned from 1.4 million AI-made sprites.",
        license: "MIT", page: URL(string: "https://github.com/AnticPan/mini-pixel-art")!, bytes: 17_900_000)
    static let nano = AIModel(id: "nano", name: "NanoDiffuser", maker: "utkucoban, from SDXS by IDKiro", icon: "paintbrush.pointed.fill", job: "Painted people and places",
        story: "A slimmed-down Stable Diffusion. Most picture models clean up noise in many small steps. This one was trained to do it in a single step, which is why a phone can keep up. Best at rooms and scenery.",
        license: "OpenRAIL++-M, which has rules about harmful use", page: URL(string: "https://huggingface.co/utkucoban/NanoDiffuser-iOS")!, bytes: 474_881_139,
        source: ModelSource(address: URL(string: "https://huggingface.co/utkucoban/NanoDiffuser-iOS/resolve/42471f77abd40315335fd3f0f5b8cd8d126313c4/int8/")!, files: [
        ModelFile(path: "MODEL_LICENSE.md", bytes: 14109, sha256: "19b6998b569b53ac1fc2158a8a3202c8699a9a4605b47075715d9c96be7fb6d0"),
        ModelFile(path: "decoder.onnx", bytes: 33595, sha256: "58e7d457b3cecab008f79539b561042b91900c794f1a8527b55a3084b6cb7984"),
        ModelFile(path: "decoder.onnx.data", bytes: 4882176, sha256: "6a6929e931d6f97e69bb182379b0cfe652d4effdefe505e9946730954f908e6d"),
        ModelFile(path: "text_encoder.onnx", bytes: 190959, sha256: "6a2011fecdf764be22cad01d4c44ec2d21ca990e1f713878731510d659dbb4ab"),
        ModelFile(path: "text_encoder.onnx.data", bytes: 134312100, sha256: "84d3e70df44eb03b7d8c146e96bd3c7eb2a507c1ec7ed9ac736904d9e77e4880"),
        ModelFile(path: "tokenizer.json", bytes: 3642073, sha256: "6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35"),
        ModelFile(path: "unet.onnx", bytes: 364207, sha256: "7a3e5a3127973e12513b73a3a120d242d932fda1ca4916a7e25fbfeca27d05b6"),
        ModelFile(path: "unet.onnx.data", bytes: 331441920, sha256: "d18d3b3cbc2547f4e4025778ef0886c79d2597a1c2216e5cd5a6bc39657b45ae"),
        ]))
    static let nitro = AIModel(id: "nitro", name: "Nitro-E", maker: "AMD, prepared for iPhone by mlboydaisuke", icon: "bolt.fill", job: "Bold comic characters",
        story: "AMD trained this in a day and a half to show that good picture models can be small. It takes four steps from noise to picture, on the iPhone’s Neural Engine. A second model, Meta’s Llama 3.2, reads your words for it. Built with Llama.",
        license: "MIT, and the Llama 3.2 Community License", page: URL(string: "https://huggingface.co/amd/Nitro-E")!, bytes: 1_101_119_851,
        source: ModelSource(address: URL(string: "https://huggingface.co/mlboydaisuke/Nitro-E-CoreML/resolve/31c17bd082d5ae9c2f36ee55d668c867e90c62e3/")!, files: [
        ModelFile(path: "LLAMA_LICENSE", bytes: 7669, sha256: "8cc15535a8a34b41888f644b339a1a9eb428af793a4f5e24df58a3e5b1487d74"),
        ModelFile(path: "Llama3Merges.txt", bytes: 3243735, sha256: "0cd100e0ab7dbd83c3b668a7cfb2aed1f63f2aec66dae6ec4b63de2c552bb82d"),
        ModelFile(path: "Llama3Vocab.json", bytes: 2492868, sha256: "f8f40517934d6f5d14842ade2af0161d0c26e0403e277fcf6ef66c113f215466"),
        ModelFile(path: "NOTICE", bytes: 116, sha256: "3bc2d1a6b360a03d172058198631b931c9aadf01650892fb0d25b93c6b8f0025"),
        ModelFile(path: "NitroE_EMMDiT.mlpackage/Manifest.json", bytes: 617, sha256: "a5175b3f527dc22afe080cafc788251fa8f970fb7586c386d93b3d713c0fa413"),
        ModelFile(path: "NitroE_EMMDiT.mlpackage/Data/com.apple.CoreML/model.mlmodel", bytes: 877272, sha256: "617c907a26c8d9c4dfe50bf102fabe631f40a98fcc7668184853e6b3c6e3e768"),
        ModelFile(path: "NitroE_EMMDiT.mlpackage/Data/com.apple.CoreML/weights/weight.bin", bytes: 308639552, sha256: "48a743376f8024dd692c6ac311e0f71b478df8d6c85a9e368e810f1f6dc86c33"),
        ModelFile(path: "NitroE_TextEncoder.mlpackage/Manifest.json", bytes: 617, sha256: "04a640b861d52bfbb4716ad94203ebbae546c85bb52749e13a211d85d5b66119"),
        ModelFile(path: "NitroE_TextEncoder.mlpackage/Data/com.apple.CoreML/model.mlmodel", bytes: 306709, sha256: "c9f9607ec1a28328308021434a213ab6bb215e8e8fe923feccd63f8209726c63"),
        ModelFile(path: "NitroE_TextEncoder.mlpackage/Data/com.apple.CoreML/weights/weight.bin", bytes: 618617728, sha256: "2e6cc222d39a6e35cd16a12326978cf3d5cb718c48435796054989beaa088bae"),
        ModelFile(path: "NitroE_VAEDecoder.mlpackage/Manifest.json", bytes: 617, sha256: "16e6f3d1b23fc4b9f2f771abad359742d845e29217b4440c67207e762a573627"),
        ModelFile(path: "NitroE_VAEDecoder.mlpackage/Data/com.apple.CoreML/model.mlmodel", bytes: 249407, sha256: "af08f60424c7cbf23a5af44d24887b0d72afc48f23f1ecb9c81f9358da55cb5c"),
        ModelFile(path: "NitroE_VAEDecoder.mlpackage/Data/com.apple.CoreML/weights/weight.bin", bytes: 166682944, sha256: "0449fb7f2091b4a719f69dbc6c423259999d535bdc5af9c18b0004f47d8d4809"),
        ], compiles: true), notice: "by AMD. Built with Llama")
    static let all = [writer, voices, band, mini, nano, nitro]
    static let pictures = [mini, nano, nitro]
}

/// Keeps the phone from locking while anything is working. Whoever finishes last lets it sleep.
@MainActor enum Awake {
    private static var busy = 0
    static func begin() { busy += 1; UIApplication.shared.isIdleTimerDisabled = true }
    static func end() { busy -= 1; UIApplication.shared.isIdleTimerDisabled = busy > 0 }
}

/// What is on the phone, what is on its way, and how much room is left.
@MainActor @Observable final class ModelStore {
    static let shared = ModelStore()
    enum State: Equatable { case missing, loading, finishing, ready }

    private(set) var states: [String: State] = [:]
    private(set) var arrived: [String: Int64] = [:]   // bytes so far
    private(set) var trouble: [String: String] = [:]
    private(set) var free: Int64 = 0
    private(set) var total: Int64 = 1
    private var work: [String: Task<Void, Never>] = [:]
    private nonisolated static let root = URL.applicationSupportDirectory.appending(path: "models")

    private init() {
        for model in AIModel.all { look(model) }
        measure()
    }

    func state(_ model: AIModel) -> State { model.source == nil ? .ready : states[model.id] ?? .missing }
    func share(_ model: AIModel) -> Double { state(model) == .ready ? 1 : Double(arrived[model.id] ?? 0) / Double(max(1, model.source?.bytes ?? 1)) }
    nonisolated static func folder(_ model: AIModel) -> URL {
        model.source == nil ? Bundle.main.bundleURL.appending(path: "models/\(model.id)") : root.appending(path: model.id)
    }
    private nonisolated static func done(_ model: AIModel) -> URL { folder(model).appending(path: "ready") }

    func measure() {
        let keys: Set<URLResourceKey> = [.volumeAvailableCapacityForImportantUsageKey, .volumeTotalCapacityKey]
        guard let v = try? URL.homeDirectory.resourceValues(forKeys: keys) else { return }
        free = v.volumeAvailableCapacityForImportantUsage ?? 0; total = Int64(v.volumeTotalCapacity ?? 1)
    }
    /// Room it still needs: the rest of the download, a second copy while Core ML prepares it, and some to spare.
    func needs(_ model: AIModel) -> Int64 {
        guard let source = model.source, state(model) != .ready else { return 0 }
        return max(0, source.bytes - (arrived[model.id] ?? 0)) + (source.compiles ? source.bytes : 0) + 300_000_000
    }
    func fits(_ model: AIModel) -> Bool { needs(model) <= free }

    private func look(_ model: AIModel) {
        guard let source = model.source else { return }
        let version = try? String(contentsOf: Self.done(model), encoding: .utf8)
        states[model.id] = version == source.address.absoluteString ? .ready : .missing
        arrived[model.id] = states[model.id] == .ready ? source.bytes : source.files.reduce(0) { $0 + min($1.bytes, Fetch.size(Self.folder(model).appending(path: $1.path))) }
    }

    func download(_ model: AIModel) {
        guard let source = model.source, state(model) == .missing, work[model.id] == nil else { return }
        measure()
        guard fits(model) else { trouble[model.id] = "Not enough room. It needs \(Self.size(needs(model))) free to install."; return }
        states[model.id] = .loading; trouble[model.id] = nil
        Awake.begin()
        work[model.id] = Task {
            do {
                try Self.clearOldVersion(model, source)
                var before: Int64 = 0
                for file in source.files {
                    let start = before
                    try await Fetch.file(file, from: source.address, into: Self.folder(model)) { here in Task { @MainActor in if self.states[model.id] == .loading { self.arrived[model.id] = start + here } } }
                    before += file.bytes
                }
                try Task.checkCancellation()
                states[model.id] = .finishing; arrived[model.id] = source.bytes
                try await Self.finish(model, source)
            } catch is CancellationError {
            } catch let error as URLError where error.code == .cancelled {
            } catch { trouble[model.id] = Self.words(error); print("DOWNLOAD_FAILED \(model.id) \(error)") }
            work[model.id] = nil
            look(model); measure()
            Awake.end()
            print("DOWNLOAD \(model.id) \(state(model)) \(arrived[model.id] ?? 0) bytes")
        }
    }
    func pause(_ model: AIModel) { if states[model.id] == .loading { work[model.id]?.cancel() } }
    /// Which model is drawing right now, so it is not taken away in the middle.
    var drawing: String?
    func canRemove(_ model: AIModel) -> Bool { model.source != nil && work[model.id] == nil && drawing != model.id && (arrived[model.id] ?? 0) > 0 }
    func remove(_ model: AIModel) {
        guard canRemove(model) else { return }
        do { try FileManager.default.removeItem(at: Self.folder(model)); trouble[model.id] = nil } catch { trouble[model.id] = "Could not remove it. \(error.localizedDescription)" }
        look(model); measure()
    }

    /// Files from another version of the model are never mixed with this one's.
    private nonisolated static func clearOldVersion(_ model: AIModel, _ source: ModelSource) throws {
        let folder = folder(model), note = folder.appending(path: "version"), disk = FileManager.default
        if (try? String(contentsOf: note, encoding: .utf8)) == source.address.absoluteString { return }
        if disk.fileExists(atPath: folder.path) { try disk.removeItem(at: folder) }
        try disk.createDirectory(at: folder, withIntermediateDirectories: true)
        try source.address.absoluteString.write(to: note, atomically: true, encoding: .utf8)
    }

    private nonisolated static func finish(_ model: AIModel, _ source: ModelSource) async throws {
        let folder = folder(model)
        if source.compiles {
            for package in Set(source.files.compactMap { $0.path.split(separator: "/").first }.filter { $0.hasSuffix(".mlpackage") }) {
                let made = try await MLModel.compileModel(at: folder.appending(path: String(package)))
                let home = folder.appending(path: package.replacing(".mlpackage", with: ".mlmodelc"))
                try? FileManager.default.removeItem(at: home)
                try FileManager.default.moveItem(at: made, to: home)
            }
            for package in try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil) where package.pathExtension == "mlpackage" { try FileManager.default.removeItem(at: package) }
        }
        var kept = folder, values = URLResourceValues()
        values.isExcludedFromBackup = true   // it can always be downloaded again
        try kept.setResourceValues(values)
        try source.address.absoluteString.write(to: done(model), atomically: true, encoding: .utf8)
    }

    private static func words(_ error: Error) -> String {
        switch (error as? URLError)?.code {
        case .notConnectedToInternet, .dataNotAllowed, .internationalRoamingOff: "It needs Wi-Fi. What arrived so far is kept."
        case .some: "The connection dropped. What arrived so far is kept."
        default: "That did not work. \(error.localizedDescription)"
        }
    }
    static func size(_ bytes: Int64) -> String {
        let gb = Double(bytes) / 1e9
        return gb >= 10 ? "\(Int(gb)) GB" : gb >= 1 ? String(format: "%.1f GB", gb) : "\(Int((gb * 1000).rounded())) MB"
    }
}

/// Downloads one file, picking up where it left off, and checks that every byte is right.
private final class Fetch: NSObject, URLSessionDataDelegate, @unchecked Sendable {   // the session calls it one call at a time
    struct Wrong: LocalizedError { let errorDescription: String? }
    private let part: FileHandle, moved: @Sendable (Int64) -> Void
    private var here: Int64, told: Int64 = 0, problem: Error?
    private let turn = NSLock()
    private var end: CheckedContinuation<Void, Error>?, outcome: Result<Void, Error>?   // whichever comes first waits for the other

    private init(part: FileHandle, here: Int64, moved: @escaping @Sendable (Int64) -> Void) { self.part = part; self.here = here; self.moved = moved }

    static func size(_ url: URL) -> Int64 { ((try? FileManager.default.attributesOfItem(atPath: url.path)[.size]) as? Int64) ?? (try? FileManager.default.attributesOfItem(atPath: url.path + ".part")[.size]) as? Int64 ?? 0 }

    static func file(_ file: ModelFile, from address: URL, into folder: URL, moved: @escaping @Sendable (Int64) -> Void) async throws {
        let home = folder.appending(path: file.path), part = URL(filePath: home.path + ".part"), disk = FileManager.default
        if disk.fileExists(atPath: home.path) { return moved(file.bytes) }   // only a checked file gets its real name
        try disk.createDirectory(at: home.deletingLastPathComponent(), withIntermediateDirectories: true)
        var tries = 0
        while size(home) < file.bytes {
            let before = size(home)
            do {
                try await more(file, address.appending(path: file.path), part, moved)
                if size(home) <= before { tries += 1; if tries > 2 { try? disk.removeItem(at: part); throw Wrong(errorDescription: "The download site sent something else. Some Wi-Fi asks you to sign in on a web page first.") } }
            } catch let error as URLError where [.networkConnectionLost, .timedOut].contains(error.code) && tries < 5 {
                tries += 1   // such as when the app was in the background for a while
                try await Task.sleep(for: .seconds(2))
            }
        }
        try Task.checkCancellation()
        let good = try await Task.detached { try fingerprint(part) == file.sha256 }.value
        try Task.checkCancellation()
        guard size(home) == file.bytes, good else { try? disk.removeItem(at: part); throw Wrong(errorDescription: "\(home.lastPathComponent) arrived damaged. Try again.") }
        try disk.moveItem(at: part, to: home)
    }

    private static func more(_ file: ModelFile, _ url: URL, _ part: URL, _ moved: @escaping @Sendable (Int64) -> Void) async throws {
        if !FileManager.default.fileExists(atPath: part.path) { FileManager.default.createFile(atPath: part.path, contents: nil) }
        let handle = try FileHandle(forWritingTo: part)
        defer { try? handle.close() }
        let here = Int64(try handle.seekToEnd())
        var ask = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
        ask.allowsCellularAccess = false
        ask.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        if here > 0 { ask.setValue("bytes=\(here)-", forHTTPHeaderField: "Range") }
        let fetch = Fetch(part: handle, here: here, moved: moved)
        let session = URLSession(configuration: .ephemeral, delegate: fetch, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        let task = session.dataTask(with: ask)
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { fetch.wait($0); task.resume() }
        } onCancel: { task.cancel() }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse) async -> URLSession.ResponseDisposition {
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        if code == 206 { return .allow }
        guard code == 200 else { problem = Wrong(errorDescription: "The download site answered \(code)."); return .cancel }
        do { try part.truncate(atOffset: 0); here = 0; return .allow } catch { problem = error; return .cancel }   // it is sending the whole file
    }
    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        do { try part.write(contentsOf: data) } catch { problem = error; dataTask.cancel(); return }
        here += Int64(data.count)
        if here - told > 2_000_000 { told = here; moved(here) }
    }
    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let result: Result<Void, Error> = (problem ?? error).map { .failure($0) } ?? .success(())
        turn.withLock { () -> CheckedContinuation<Void, Error>? in outcome = result; defer { end = nil }; return end }?.resume(with: result)
    }
    private func wait(_ c: CheckedContinuation<Void, Error>) {
        if let early = turn.withLock({ () -> Result<Void, Error>? in if outcome == nil { end = c }; return outcome }) { c.resume(with: early) }
    }

    private static func fingerprint(_ url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while try autoreleasepool(invoking: { guard let d = try handle.read(upToCount: 4 << 20), !d.isEmpty else { return false }; hash.update(data: d); return true }) {}
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
