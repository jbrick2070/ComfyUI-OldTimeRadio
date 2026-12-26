// The test bench for small AIs, left out of the store build. A round gives every contender the same finished show, straight from the ledger: its
// script, cast, cues, voices and pictures. Each one runs alone in a fresh app, so its time and memory are its own, and what it made is kept next
// to its numbers. The Mac runs it with bench/bench.sh, the phone with "bench <round> <contender>". To add a model, add one Contender.
import Accelerate
import AVFoundation
import CoreML
import Foundation
import ImageIO
import Vision

/// What a contender gets: a show from the shelf, and where the models are.
struct BenchShow {
    struct Kept: Decodable { let title: String, seconds: Double, cues: [Cue], script: Script?, sheet: SoundSheet? }
    let item: Kept, folder: URL, models: URL, out: URL
    init(_ folder: URL, models: URL, out: URL) throws {
        item = try JSONDecoder().decode(Kept.self, from: Data(contentsOf: folder.appending(path: "item.json"))); self.folder = folder; self.models = models; self.out = out
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    }
    var sound: URL { folder.appending(path: "sound.m4a") }
    var voices: URL? { ["voices.m4a", "voices.wav"].map { folder.appending(path: $0) }.first { FileManager.default.fileExists(atPath: $0.path) } }
    /// The show's plan with its finished paintings.
    var sheet: VisualSheet {
        let art = (try? JSONDecoder().decode([Picture].self, from: Data(contentsOf: folder.appending(path: "art/painted/pictures.json")))) ?? []
        return Director.sheet(item.script, item.cues).with(art, look: "painted") { FileManager.default.fileExists(atPath: folder.appending(path: $0).path) }
    }
    func paintings(_ kind: Picture.Kind, most: Int) -> [(name: String, image: CGImage)] {
        sheet.pictures.filter { $0.kind == kind && !$0.file.isEmpty }.prefix(most).compactMap { one in Self.load(folder.appending(path: one.file)).map { (one.id, $0) } }
    }
    static func load(_ file: URL) -> CGImage? { CGImageSourceCreateWithURL(file as CFURL, nil).flatMap { CGImageSourceCreateImageAtIndex($0, 0, nil) } }
    func save(_ image: CGImage, _ name: String) throws -> String { let file = name.replacing(" ", with: "_") + ".png"; try PaintRoom.png(image)?.write(to: out.appending(path: file)); return file }
    /// The first seconds of the show as a movie, with one thing about it changed.
    func film(_ name: String, seconds: Double, sheet: VisualSheet? = nil, _ change: (inout Showing) -> Void) async throws -> String {
        let sheet = sheet ?? self.sheet, reel = Reel(title: item.title, script: item.script, cues: item.cues, sheet: item.sheet, visuals: sheet, seconds: item.seconds)
        var show = Showing(title: item.title, script: item.script, cues: item.cues, visuals: sheet, reel: reel, folder: folder)
        change(&show)
        try await MovieMaker.make(show, looks: Looks(Data(contentsOf: models.appending(path: "looks.json"))), sound: sound, to: out.appending(path: name + ".mp4"), length: seconds, captions: true, height: 540)
        return name + ".mp4"
    }
}

struct BenchScore: Codable {
    var round = "", id = "", name = "", license = "", ships = true   // ships: its license allows it in a paid app
    var bytes: Int64 = 0, load = 0.0, run = 0.0, per = "", peak = 0, before = 0, heat = 0, machine = ""
    var marks: [String: Double] = [:], notes = "", files: [String] = [], trouble = "", app = Release.line
}

/// One model, or the plain code it has to beat.
protocol Contender {
    static var round: String { get }
    var id: String { get }
    var name: String { get }
    var license: String { get }
    var ships: Bool { get }
    var files: [String] { get }   // under the models folder, for its size; none for plain code
    /// Does the round's work, noting how long loading and one piece of work took.
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws
}

enum Bench {
    static let all: [any Contender] = [LoudMouth(), LipMouth(id: "lipsync-int8", file: "lipsync_student_offline_int8.onnx"), LipMouth(id: "lipsync-fp16", file: "lipsync_student_offline_fp16.onnx"),
                                       PlainBigger(), RealBigger(), FlatRoom(), DeepRoom(), DeepShow(), InkLines(), Draws(id: "mini"), Draws(id: "nano"),
                                       PlainDirector(), AppleDirector(id: "director-lines"), AppleDirector(id: "director-form"), AppleDirector(id: "director-beats"),
                                       Living(id: "flames"), Living(id: "smoke_plume_1"), Living(id: "sea_3"), ApplePoster()]
    static func run(_ id: String, _ show: BenchShow) async -> BenchScore {
        var score = BenchScore()
        guard let one = all.first(where: { $0.id == id }) else { score.trouble = "No contender named \(id)."; return score }
        score.round = type(of: one).round; score.id = id; score.name = one.name; score.license = one.license; score.ships = one.ships; score.before = memoryMB()
        score.bytes = one.files.reduce(0) { $0 + weigh(show.models.appending(path: $1)) }
        #if targetEnvironment(macCatalyst)
        score.machine = "Mac mini"
        #else
        score.machine = "iPhone"
        #endif
        do { try await one.run(show, &score) } catch { score.trouble = error.localizedDescription }
        score.peak = max(score.peak, memoryMB(peak: true)); score.heat = ProcessInfo.processInfo.thermalState.rawValue
        try? JSONEncoder().encode(score).write(to: show.out.appending(path: "score.json"))
        return score
    }
    private static func weigh(_ at: URL) -> Int64 {
        let files = (FileManager.default.enumerator(at: at, includingPropertiesForKeys: [.fileSizeKey])?.allObjects as? [URL]) ?? []
        return (files.isEmpty ? [at] : files).reduce(0) { $0 + Int64((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
    }
    /// How long it takes, in milliseconds.
    static func time<T>(_ into: inout Double, _ work: () throws -> T) rethrows -> T { let from = Date(); defer { into = Date().timeIntervalSince(from) * 1000 }; return try work() }
}

// MARK: Round "mouths": whose lips fit the words? The voice AI wrote down every sound it made, so nobody has to judge by eye alone.

private enum MouthMarks {
    /// Nobody wrote down when each sound is made, only which ones are in a line, so these compare lines. `closed`: do the lips shut more often in lines with more M, B and P?
    /// `round`: are they rounder in lines with more O, U and W? Both run from -1 to 1, and 0 is a guess. `shuts` is how often the lips shut for every M, B or P there is.
    static func mark(_ mouths: [Mouth], _ show: BenchShow) -> [String: Double] {
        var shuts = 0, wants = 0, closed: [(Double, Double)] = [], rounds: [(Double, Double)] = []
        for cue in show.item.cues where !cue.who.isEmpty && !cue.sounds.isEmpty {
            let row = mouths[min(mouths.count, Int(cue.start * Showing.beats))..<min(mouths.count, Int(cue.end * Showing.beats))]
            let want = cue.sounds.replacing(#/[mbp][ˈˌ ]*[mbp]/#, with: "m").count { "mbp".contains($0) }
            var made = 0, was = true   // a line starts with the lips together, and that does not count
            for one in row { let now = one.shut > 0.5 || one.open < 0.06; if now, !was { made += 1 }; was = now }
            if was, made > 0 { made -= 1 }   // nor does the end
            shuts += made; wants += want
            let letters = Double(cue.sounds.count { !" ˈˌ.,!?".contains($0) })
            guard letters > 12, !row.isEmpty else { continue }
            closed.append((Double(want) / letters, Double(made) / letters))
            rounds.append((Double(cue.sounds.count { "oOuʊwɔ".contains($0) }) / letters, Double(row.reduce(0) { $0 + $1.round }) / Double(row.count)))
        }
        return ["closed": link(closed), "round": link(rounds), "shuts": Double(shuts) / Double(max(1, wants))]
    }
    /// How closely two lists rise and fall together, -1 to 1.
    private static func link(_ v: [(Double, Double)]) -> Double {
        guard v.count > 2 else { return 0 }
        let n = Double(v.count), a = v.reduce(0) { $0 + $1.0 } / n, b = v.reduce(0) { $0 + $1.1 } / n
        let top = v.reduce(0) { $0 + ($1.0 - a) * ($1.1 - b) }, x = v.reduce(0) { $0 + ($1.0 - a) * ($1.0 - a) }, y = v.reduce(0) { $0 + ($1.1 - b) * ($1.1 - b) }
        return x * y > 0 ? top / (x * y).squareRoot() : 0
    }
}

struct LoudMouth: Contender {
    static let round = "mouths"
    let id = "loudness", name = "Loudness (plain code)", license = "ours", ships = true, files: [String] = []
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        let loud = Bench.time(&score.run) { Mouths.read(voices: show.voices, sound: show.sound, cues: show.item.cues) }
        score.per = "the whole show"; score.marks = MouthMarks.mark(loud.map { Mouth(open: $0) }, show)
        score.files = [try await show.film(id, seconds: 32) { $0.loud = loud }]
    }
}

struct LipMouth: Contender {
    static let round = "mouths"
    let id: String, file: String
    var name: String { "LipSync-2D \(id.hasSuffix("int8") ? "INT8" : "FP16")" }
    let license = "Apache-2.0", ships = true
    var files: [String] { ["lipsync-2d/" + file, "lipsync-2d/slaney_mel_fb.bin"] }
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        let home = show.models.appending(path: "lipsync-2d")
        _ = try Bench.time(&score.load) { try Onnx(path: home.appending(path: file).path) }
        guard let mouths = try Bench.time(&score.run, { try Lips.read(voices: show.voices, cues: show.item.cues, folder: home, model: file) }) else { throw PainterTrouble(errorDescription: "This show did not keep its voices.") }
        score.per = "the whole show"; score.marks = MouthMarks.mark(mouths, show)
        let talk = mouths.filter { $0 != Mouth() }, ranked = { (part: KeyPath<Mouth, Float>) in let v = talk.map { $0[keyPath: part] }.sorted(); return [0.1, 0.5, 0.9].map { String(format: "%.2f", v[Int(Double(v.count - 1) * $0)]) }.joined(separator: " ") }
        score.notes = "open \(ranked(\.open)), round \(ranked(\.round)), shut \(ranked(\.shut))"
        let loud = Mouths.read(voices: show.voices, sound: show.sound, cues: show.item.cues)
        score.files = [try await show.film(id, seconds: 32) { $0.loud = loud; $0.mouths = mouths }]
    }
}

// MARK: Round "sharpen": the show's own paintings, twice as big, for large screens and movies.

struct PlainBigger: Contender {
    static let round = "sharpen"
    let id = "lanczos", name = "Smooth resize (plain code)", license = "ours", ships = true, files: [String] = []
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        for (n, one) in (show.paintings(.person, most: 2) + show.paintings(.place, most: 1)).enumerated() {
            guard let big = Bench.time(&score.run, { Dots(one.image, side: 1024)?.image }) else { continue }
            score.files.append(try show.save(Self.middle(big), "\(id) \(one.name) \(n)"))
        }
        score.per = "a picture"
    }
    /// The part worth looking at closely.
    static func middle(_ image: CGImage) -> CGImage { let w = CGFloat(image.width); return image.cropping(to: CGRect(x: w * 0.25, y: w * 0.1, width: w * 0.5, height: w * 0.5)) ?? image }
}

struct RealBigger: Contender {
    static let round = "sharpen"
    let id = "realesrgan", name = "Real-ESRGAN x4v3", license = "BSD-3-Clause", ships = true, files = ["realesrgan-x4v3"]
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        let model = try Bench.time(&score.load) { try Onnx(path: show.models.appending(path: "realesrgan-x4v3/realesr-general-x4v3.onnx").path) }
        for (n, one) in (show.paintings(.person, most: 2) + show.paintings(.place, most: 1)).enumerated() {
            guard let small = Dots(one.image, side: 512) else { continue }
            let big = try Bench.time(&score.run) { try Self.bigger(small, model) }
            if let image = big.image, let half = Dots(image, side: 1024)?.image { score.files.append(try show.save(PlainBigger.middle(half), "\(id) \(one.name) \(n)")) }
        }
        score.per = "a picture"
    }
    /// Four times as big, a tile at a time. Tiles share an edge, and only the middle of each is used, so no seam shows.
    static func bigger(_ dots: Dots, _ model: Onnx) throws -> Dots {
        let tile = 128, edge = 8, step = tile - 2 * edge, side = dots.side
        var out = Dots(side: side * 4)
        for top in stride(from: 0, to: side, by: step) { for left in stride(from: 0, to: side, by: step) {
            var input = [Float](repeating: 0, count: 3 * tile * tile)
            for y in 0..<tile { for x in 0..<tile {
                let i = (min(max(top + y - edge, 0), side - 1) * side + min(max(left + x - edge, 0), side - 1)) * 4
                for c in 0..<3 { input[c * tile * tile + y * tile + x] = Float(dots.v[i + 2 - c]) / 255 }
            } }
            let made = try model.run(["image"], data: [input.withUnsafeBytes { Data($0) }], shapes: [[1, 3, 128, 128]]).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let wide = tile * 4
            for y in 0..<(step * 4) where top * 4 + y < side * 4 { for x in 0..<(step * 4) where left * 4 + x < side * 4 {
                let i = ((top * 4 + y) * side * 4 + left * 4 + x) * 4, from = (y + edge * 4) * wide + x + edge * 4
                for c in 0..<3 { out.v[i + 2 - c] = UInt8(min(255, max(0, made[c * wide * wide + from] * 255))) }
                out.v[i + 3] = dots.v[((top + y / 4) * side + left + x / 4) * 4 + 3]
            } }
        } }
        for i in stride(from: 0, to: out.v.count, by: 4) where out.v[i + 3] < 255 { for c in 0..<3 { out.v[i + c] = min(out.v[i + c], out.v[i + 3]) } }
        return out
    }
}

// MARK: Round "rooms": a painted place with the camera moving through it.

struct FlatRoom: Contender {
    static let round = "rooms"
    let id = "flat", name = "Flat zoom (plain code)", license = "ours", ships = true, files: [String] = []
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws { try await RoomFilm.make(show, id, &score) { _ in nil } }
}
struct DeepRoom: Contender {
    static let round = "rooms"
    let id = "depth", name = "Depth Anything V2 Small", license = "Apache-2.0", ships = true, files = ["depth-anything-v2-small/DepthAnythingV2SmallF16P6.mlmodelc"]
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        let model = try Bench.time(&score.load) { try VNCoreMLModel(for: MLModel(contentsOf: show.models.appending(path: files[0]))) }
        try await RoomFilm.make(show, id, &score) { image in
            let ask = VNCoreMLRequest(model: model); ask.imageCropAndScaleOption = .scaleFill
            try VNImageRequestHandler(cgImage: image).perform([ask])
            guard let page = (ask.results?.first as? VNPixelBufferObservation)?.pixelBuffer else { return nil }
            CVPixelBufferLockBaseAddress(page, .readOnly); defer { CVPixelBufferUnlockBaseAddress(page, .readOnly) }
            let w = CVPixelBufferGetWidth(page), h = CVPixelBufferGetHeight(page), row = CVPixelBufferGetBytesPerRow(page) / 2, at = CVPixelBufferGetBaseAddress(page)!.assumingMemoryBound(to: Float16.self)
            var v = (0..<(w * h)).map { Float(at[$0 / w * row + $0 % w]) }
            let low = v.min()!, high = v.max()!
            for i in v.indices { v[i] = (v[i] - low) / max(1e-4, high - low) }
            return RoomFilm.Depth(w: w, h: h, v: v)
        }
    }
}
/// The same, as the app does it: the show itself, with the camera moving through its rooms.
struct DeepShow: Contender {
    static let round = "rooms"
    let id = "depth-show", name = "Depth Anything V2 Small, in the show", license = "Apache-2.0", ships = true, files = ["depth-anything-v2-small/DepthAnythingV2SmallF16P6.mlmodelc"]
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        Bench.time(&score.run) { Depth.read(Depth.rooms(show.sheet, show.folder), model: show.models.appending(path: files[0])) }
        score.per = "all rooms"; let from = Date()
        score.files = [try await show.film(id, seconds: 60) { _ in }]; score.marks["film"] = Date().timeIntervalSince(from)
    }
}
/// Four seconds of a slow walk to the side, 960 by 540.
private enum RoomFilm {
    struct Depth { let w: Int, h: Int, v: [Float]   // 1 is near
        func at(_ x: Double, _ y: Double) -> Double {
            let a = min(max(x, 0), 1) * Double(w - 1), b = min(max(y, 0), 1) * Double(h - 1), i = min(Int(a), w - 2), j = min(Int(b), h - 2), u = Float(a - Double(i)), t = Float(b - Double(j))
            return Double((v[j * w + i] * (1 - u) + v[j * w + i + 1] * u) * (1 - t) + (v[(j + 1) * w + i] * (1 - u) + v[(j + 1) * w + i + 1] * u) * t)
        }
    }
    static func make(_ show: BenchShow, _ id: String, _ score: inout BenchScore, _ look: (CGImage) throws -> Depth?) async throws {
        for (n, one) in show.paintings(.place, most: 2).enumerated() {
            let depth = try Bench.time(&score.run) { try look(one.image) }
            if let depth { var map = Dots(side: 256); for i in 0..<(256 * 256) { let v = UInt8(255 * depth.at(Double(i % 256) / 255, Double(i / 256) / 255)); for c in 0..<3 { map.v[i * 4 + c] = v }; map.v[i * 4 + 3] = 255 }; if let image = map.image { score.files.append(try show.save(image, "\(id) map \(n)")) } }
            guard let dots = Dots(one.image, side: 1024) else { continue }
            let file = show.out.appending(path: "\(id)_\(n).mp4")
            try await Film.write(file, 960, 540, 120) { frame, into, row in
                nonisolated(unsafe) let into = into
                let slide = sin(Double(frame) / 120 * 2 * .pi) * 0.022
                DispatchQueue.concurrentPerform(iterations: 540) { y in
                    for x in 0..<960 {
                        let u = 0.06 + Double(x) / 960 * 0.88, t = 0.25 + Double(y) / 540 * 0.5
                        var from = u + slide * 0.5
                        // Near things move most. Looking the depth up again where the dot came from keeps edges in place.
                        if let depth { from = u; for _ in 0..<4 { from = u + slide * (depth.at(from, t) * 2 - 0.6) } }
                        let sx = min(max(from, 0), 0.9985) * 1023, sy = t * 1023, i = Int(sx), j = Int(sy), a = Int((sx - Double(i)) * 256), b = Int((sy - Double(j)) * 256), k = (j * 1024 + i) * 4
                        for c in 0..<4 { let top = Int(dots.v[k + c]) * (256 - a) + Int(dots.v[k + 4 + c]) * a, low = Int(dots.v[k + 4096 + c]) * (256 - a) + Int(dots.v[k + 4100 + c]) * a; into[y * row + x * 4 + c] = UInt8((top * (256 - b) + low * b) >> 16) }
                    }
                }
            }
            score.files.append(file.lastPathComponent)
        }
        score.per = "a room"
    }
}
private enum Film {
    static func write(_ file: URL, _ w: Int, _ h: Int, _ frames: Int, _ draw: (Int, UnsafeMutablePointer<UInt8>, Int) -> Void) async throws {
        try? FileManager.default.removeItem(at: file)
        let writer = try AVAssetWriter(outputURL: file, fileType: .mp4), input = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h])
        let pages = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
        writer.add(input); writer.startWriting(); writer.startSession(atSourceTime: .zero)
        for n in 0..<frames {
            while !input.isReadyForMoreMediaData { try await Task.sleep(for: .milliseconds(3)) }
            var page: CVPixelBuffer?
            guard let pool = pages.pixelBufferPool, CVPixelBufferPoolCreatePixelBuffer(nil, pool, &page) == kCVReturnSuccess, let page else { throw PainterTrouble(errorDescription: "No room for a frame.") }
            CVPixelBufferLockBaseAddress(page, []); draw(n, CVPixelBufferGetBaseAddress(page)!.assumingMemoryBound(to: UInt8.self), CVPixelBufferGetBytesPerRow(page)); CVPixelBufferUnlockBaseAddress(page, [])
            pages.append(page, withPresentationTime: CMTime(value: CMTimeValue(n), timescale: 30))
        }
        input.markAsFinished(); await writer.finishWriting()
    }
}

// MARK: Round "ink": the paintings as pen drawings, a look of its own.

struct InkLines: Contender {
    static let round = "ink"
    let id = "lineart", name = "Informative Drawings", license = "none given", ships = false, files = ["informative-drawings/model.onnx"]
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        let model = try Bench.time(&score.load) { try Onnx(path: show.models.appending(path: files[0]).path) }, side = 512
        for (n, one) in (show.paintings(.person, most: 2) + show.paintings(.place, most: 2)).enumerated() {
            guard let dots = Dots(one.image, side: side) else { continue }
            var input = [Float](repeating: 0, count: 3 * side * side)
            for i in 0..<(side * side) { let gap = 255 - Float(dots.v[i * 4 + 3]); for c in 0..<3 { input[c * side * side + i] = (Float(dots.v[i * 4 + 2 - c]) + gap) / 255 } }   // cutouts stand on white paper
            let made = try Bench.time(&score.run) { try model.run(["input"], data: [input.withUnsafeBytes { Data($0) }], shapes: [[1, 3, 512, 512]]).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
            var ink = Dots(side: side)
            for i in 0..<(side * side) { let k = min(1, max(0, made[i])); for (c, (paper, pen)) in [(214, 43), (232, 10), (241, 23)].map({ (Float($0.0), Float($0.1)) }).enumerated() { ink.v[i * 4 + c] = UInt8(pen + (paper - pen) * k) }; ink.v[i * 4 + 3] = 255 }
            if let image = ink.image { score.files.append(try show.save(image, "\(id) \(one.name) \(n)")) }
        }
        score.per = "a picture"
    }
}

// MARK: Round "painters": the same person, place and prop from the show's own words.

struct Draws: Contender {
    static let round = "painters"
    let id: String
    var name: String { id == "mini" ? "Mini Pixel Art" : "NanoDiffuser" }
    var license: String { id == "mini" ? "MIT" : "OpenRAIL++-M" }
    let ships = true
    var files: [String] { [id == "mini" ? "mini" : "nano"] }
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        let home = show.models.appending(path: files[0]), painter: any Painter = id == "mini" ? MiniPainter(folder: home) : NanoPainter(folder: home), asks = show.sheet.pictures.reduce(into: [Picture]()) { all, one in if !all.contains(where: { $0.kind == one.kind }) { all.append(one) } }
        for one in asks {
            let landed = Landed()
            try Bench.time(&score.run) { try painter.draw(one.words, seed: 11) { n, image in landed.add(n, image) } }
            for (n, image) in landed.all.sorted(by: { $0.0 < $1.0 }).prefix(2) { score.files.append(try show.save(image, "\(id) \(one.kind.rawValue) \(n)")) }
        }
        score.per = "four pictures, opening it each time"; score.notes = asks.map(\.words).joined(separator: " | ")
    }
    private final class Landed: @unchecked Sendable { private let lock = NSLock(); private var kept: [(Int, CGImage)] = []; func add(_ n: Int, _ image: CGImage) { lock.withLock { kept.append((n, image)) } }; var all: [(Int, CGImage)] { lock.withLock { kept } } }
}

// MARK: Round "director": who puts the show together best, from the ledger and what the other AIs made?

private enum DirectorMarks {
    /// `answered`: the share of shots that got a direction. `plain`: the share left alone. `lights`: how many different ones it used. `turns`: how often the light changes, for every ten shots.
    static func mark(_ sheet: VisualSheet) -> [String: Double] {
        let shots = sheet.shots.filter { $0.scene != nil && $0.kind != .radio }, count = Double(max(1, shots.count))
        return ["plain": Double(shots.count { $0.light == nil && $0.effect == nil }) / count, "lights": Double(Set(shots.compactMap(\.light)).count), "moves": Double(Set(shots.map(\.move)).count),
                "effects": Double(shots.count { $0.effect != nil }), "turns": Double(zip(shots, shots.dropFirst()).count { $0.light != $1.light }) / count * 10]
    }
    static func finish(_ show: BenchShow, _ sheet: VisualSheet, _ id: String, _ score: inout BenchScore) async throws {
        score.per = "the whole show"; score.marks.merge(mark(sheet)) { a, _ in a }
        if let hole = sheet.hole(show.item.script, show.item.cues, has: { _ in true }) { score.trouble = hole }
        let list = sheet.shots.map { shot in "\(shot.kind) \(shot.seen.joined(separator: "+")) \(shot.move) \(shot.light?.rawValue ?? "plain") \(shot.effect?.rawValue ?? "none") | " + show.item.cues[shot.first...shot.last].map { ($0.who.isEmpty ? "SOUND" : $0.who) + ": " + $0.text }.joined(separator: " ") }
        try list.joined(separator: "\n").write(to: show.out.appending(path: "shots.txt"), atomically: true, encoding: .utf8); score.files.append("shots.txt")
        let loud = Mouths.read(voices: show.voices, sound: show.sound, cues: show.item.cues)
        score.files.append(try await show.film(id, seconds: 90, sheet: sheet) { $0.loud = loud })
    }
}
struct PlainDirector: Contender {
    static let round = "director"
    let id = "director-rules", name = "Our own rules (plain code)", license = "ours", ships = true, files: [String] = []
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws { let sheet = Bench.time(&score.run) { show.sheet }; try await DirectorMarks.finish(show, sheet, id, &score) }
}
struct AppleDirector: Contender {
    static let round = "director"
    let id: String
    var name: String { "Apple Foundation Model, \(["director-form": "every shot, in a form", "director-beats": "a few big choices for each scene"][id] ?? "every shot, in plain lines")" }
    let license = "part of iOS", ships = true, files: [String] = []
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        guard let script = show.item.script else { throw PainterTrouble(errorDescription: "This show has no script.") }
        let from = Date(), made = await AIDirector.direct(script, show.item.cues, show.sheet, ask: id == "director-beats" ? AIDirector.beats : id == "director-form" ? AIDirector.form : AIDirector.plain)
        score.run = Date().timeIntervalSince(from) * 1000
        score.marks["answered"] = Double(made.answered) / Double(max(1, made.asked)); score.notes = made.trouble.joined(separator: " ")
        try await DirectorMarks.finish(show, made.sheet, id, &score)
    }
}

// MARK: Round "effects": fire, smoke and sea that are never the same twice, for when the ledger says there is one.

struct Living: Contender {
    static let round = "effects"
    let id: String
    var name: String { "DyNCA-S \(id)" }
    let license = "weights unclear, training code CC BY-NC-SA 4.0", ships = false
    var files: [String] { ["dynca-s/\(id).json"] }
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        let small = try Bench.time(&score.load) { try Cells(show.models.appending(path: files[0])) }, w = 960, h = 540, n = Cells.side
        for _ in 0..<200 { small.step() }   // it grows out of nothing first
        var times: [Double] = []
        let room = show.paintings(.place, most: 1).first.flatMap { Dots($0.image, side: 1024) }, file = show.out.appending(path: id + ".mp4")
        nonisolated(unsafe) var took: [Double] = []
        try await Film.write(file, w, h, 120) { _, into, row in
            var ms = 0.0; Bench.time(&ms) { small.step(); small.step() }; took.append(ms)
            nonisolated(unsafe) let into = into; let s = small.state
            // The left half is the effect alone, the right half is laid over the show's own room, where light only adds.
            DispatchQueue.concurrentPerform(iterations: h) { y in for x in 0..<w {
                let half = w / 2, a = Double(x % half) / Double(half) * Double(n - 1), b = Double(y) / Double(h) * Double(n - 1), i = min(Int(a), n - 2), j = min(Int(b), n - 2), u = Float(a - Double(i)), t = Float(b - Double(j)), o = y * row + x * 4
                for c in 0..<3 {
                    func at(_ i: Int, _ j: Int) -> Float { s[(j * n + i) * 12 + c] }
                    let v = min(1, max(0, (at(i, j) * (1 - u) + at(i + 1, j) * u) * (1 - t) + (at(i, j + 1) * (1 - u) + at(i + 1, j + 1) * u) * t + 0.5))
                    var under: Float = 0
                    if x >= half, let room { let k = (240 + y) * 1024 + 270 + x - half; under = Float(room.v[k * 4 + 2 - c]) / 255 }
                    let fade = x < half ? 1 : max(0, Float(y) / Float(h) * 1.6 - 0.6)
                    into[o + 2 - c] = UInt8(255 * (1 - (1 - v * fade) * (1 - under)))
                }
                into[o + 3] = 255
            } }
        }
        times = took.sorted(); score.run = times[times.count / 2]; score.per = "a picture"; score.files = [file.lastPathComponent]
    }
}
/// A tiny network that every dot of a small picture runs for itself, looking only at its neighbors.
private final class Cells {
    static let side = 128
    private struct File: Decodable { struct Layer: Decodable { let scale: Float, center: Float, data_flatten: [Float], shape: [Int] }; let layers: [Layer] }
    private(set) var state = [Float](repeating: 0, count: side * side * 12)
    private let first: [Float], second: [Float]
    init(_ file: URL) throws {
        let kept = try JSONDecoder().decode(File.self, from: Data(contentsOf: file))
        func weights(_ l: File.Layer) -> [Float] { let top = (l.data_flatten.max() ?? 0) > 1.5 ? Float(255) : 1; return l.data_flatten.map { ($0 / top - l.center) * l.scale } }
        first = weights(kept.layers[0]); second = weights(kept.layers[1])
    }
    /// What each dot sees: itself, and how things change to the side, downward and all round.
    private static func see(_ s: [Float], _ n: Int) -> [Float] {
        var out = [Float](repeating: 0, count: n * n * 48)
        out.withUnsafeMutableBufferPointer { into in nonisolated(unsafe) let into = into.baseAddress!
            s.withUnsafeBufferPointer { from in nonisolated(unsafe) let from = from.baseAddress!
                DispatchQueue.concurrentPerform(iterations: n) { y in for x in 0..<n {
                    let l = max(0, x - 1), r = min(n - 1, x + 1), up = max(0, y - 1), dn = min(n - 1, y + 1), o = (y * n + x) * 48
                    for c in 0..<12 {
                        func at(_ i: Int, _ j: Int) -> Float { from[(j * n + i) * 12 + c] }
                        let a = at(l, up), b = at(x, up), d = at(r, up), e = at(l, y), m = at(x, y), f = at(r, y), g = at(l, dn), h = at(x, dn), k = at(r, dn)
                        into[o + c] = m
                        into[o + 12 + c] = d + 2 * f + k - a - 2 * e - g
                        into[o + 24 + c] = g + 2 * h + k - a - 2 * b - d
                        into[o + 36 + c] = a + d + g + k + 2 * (b + e + f + h) - 12 * m
                    }
                } }
            }
        }
        return out
    }
    func step() {
        let n = Self.side, m = n / 2, near = Self.see(state, n)
        var half = [Float](repeating: 0, count: m * m * 12)
        for y in 0..<m { for x in 0..<m { for c in 0..<12 { half[(y * m + x) * 12 + c] = 0.25 * (state[(2 * y * n + 2 * x) * 12 + c] + state[(2 * y * n + 2 * x + 1) * 12 + c] + state[((2 * y + 1) * n + 2 * x) * 12 + c] + state[((2 * y + 1) * n + 2 * x + 1) * 12 + c]) } } }
        let far = Self.see(half, m)
        var input = [Float](repeating: 1, count: n * n * 51)
        for y in 0..<n { for x in 0..<n {
            let o = (y * n + x) * 51, p = (y * n + x) * 48
            let fy = (Float(y) + 0.5) / 2 - 0.5, fx = (Float(x) + 0.5) / 2 - 0.5, j = Int(fy.rounded(.down)), i = Int(fx.rounded(.down)), t = fy - Float(j), u = fx - Float(i)
            let j0 = max(0, j), j1 = min(m - 1, j + 1), i0 = max(0, i), i1 = min(m - 1, i + 1), a = (j0 * m + i0) * 48, b = (j0 * m + i1) * 48, c = (j1 * m + i0) * 48, d = (j1 * m + i1) * 48
            for k in 0..<48 { input[o + k] = 0.5 * (near[p + k] + (far[a + k] * (1 - u) + far[b + k] * u) * (1 - t) + (far[c + k] * (1 - u) + far[d + k] * u) * t) }
            input[o + 48] = 2 * (Float(y) + 0.5) / Float(n) - 1; input[o + 49] = 2 * (Float(x) + 0.5) / Float(n) - 1
        } }
        let count = n * n
        var hidden = [Float](repeating: 1, count: count * 96), wide = [Float](repeating: 1, count: count * 97), change = [Float](repeating: 0, count: count * 12)
        vDSP_mmul(input, 1, first, 1, &hidden, 1, vDSP_Length(count), 96, 51)
        var zero: Float = 0; vDSP_vthres(hidden, 1, &zero, &hidden, 1, vDSP_Length(hidden.count))
        for i in 0..<count { for k in 0..<96 { wide[i * 97 + k] = hidden[i * 96 + k] } }
        vDSP_mmul(wide, 1, second, 1, &change, 1, vDSP_Length(count), 12, 97)
        for i in 0..<count where Bool.random() { for c in 0..<12 { state[i * 12 + c] += change[i * 12 + c] } }
    }
}

// MARK: Round "poster": the AI picks from what the others made, and writes the line under the title.

struct ApplePoster: Contender {
    static let round = "poster"
    let id = "poster", name = "Apple Foundation Model", license = "part of iOS", ships = true, files: [String] = []
    func run(_ show: BenchShow, _ score: inout BenchScore) async throws {
        guard let script = show.item.script else { throw PainterTrouble(errorDescription: "This show has no script.") }
        let sheet = show.sheet, all = Showing(title: show.item.title, script: script, cues: show.item.cues, visuals: sheet, reel: Reel(title: show.item.title, script: script, cues: show.item.cues, sheet: show.item.sheet, visuals: sheet, seconds: show.item.seconds), folder: show.folder)
        for n in 0..<3 {
            let from = Date(), plan = try await PosterPlan.ask(script, sheet, again: n > 0)
            if n == 0 { score.run = Date().timeIntervalSince(from) * 1000 }
            score.notes += "[\(plan.line) | \(plan.stars.joined(separator: "+")) | scene \(plan.scene + 1) | \(plan.light)] "
            if let image = Poster.draw(plan, all) { score.files.append(try show.save(image, "poster \(n)")) }
            if n == 0 { var bare = all; bare.folder = nil; if let image = Poster.draw(plan, bare) { score.files.append(try show.save(image, "poster paper")) } }
        }
        score.per = "a poster"
    }
}
