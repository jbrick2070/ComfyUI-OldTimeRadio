// The three picture models. Each turns words into four pictures, handing over every picture as it lands,
// and leaves memory when it is done.
import CoreGraphics
import CoreML
import Foundation

struct PainterTrouble: LocalizedError { let errorDescription: String? }

protocol Painter: Sendable {
    /// Four pictures of `words`. `landed` gets each one with its place, 0 to 3. Stops early when the task is canceled.
    func draw(_ words: String, seed: UInt64, landed: @escaping @Sendable (Int, CGImage) -> Void) throws
}

/// Looks at every finished picture before anybody sees it: Marqo's small classifier for nudity, 22 MB, on this phone and with no switch.
/// Most harmless pictures by our painters score below 0.15. At 0.3 it also stops some bare-chested wrestlers, peaches and pigs, which is the side to err on.
/// When it cannot say, the picture counts as held back.
final class PictureGuard: @unchecked Sendable {
    static let most: Float = 0.3, side = 384
    static let held = Safety.Held(id: "picture", words: Safety.shared.says("picture"))
    private let model: Onnx, one = NSLock()
    init() throws { model = try Onnx(path: Bundle.main.bundleURL.appending(path: "models/guard/guard.onnx").path) }

    /// How likely it is that the picture shows nudity, 0 to 1. See-through parts are gray, as on the page.
    func chance(_ picture: CGImage) throws -> Float {
        let side = Self.side
        var dots = [UInt8](repeating: 0, count: side * side * 4)
        let drawn = dots.withUnsafeMutableBytes { room -> Bool in
            guard let page = CGContext(data: room.baseAddress, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            page.setFillColor(CGColor(srgbRed: 0.5, green: 0.5, blue: 0.5, alpha: 1)); page.fill(CGRect(x: 0, y: 0, width: side, height: side))
            page.interpolationQuality = .high; page.draw(picture, in: CGRect(x: 0, y: 0, width: side, height: side))
            return true
        }
        guard drawn else { throw PainterTrouble(errorDescription: "The picture could not be checked.") }
        var numbers = [Float](repeating: 0, count: 3 * side * side)
        for n in 0..<side * side { for c in 0..<3 { numbers[c * side * side + n] = Float(dots[n * 4 + c]) / 127.5 - 1 } }
        let out = try one.withLock { floats(try model.run(["picture"], data: [raw(numbers)], shapes: [[1, 3, NSNumber(value: side), NSNumber(value: side)]])) }
        guard out.count == 2, out.allSatisfy({ (0...1).contains($0) }), abs(out[0] + out[1] - 1) < 0.01 else { throw PainterTrouble(errorDescription: "The picture could not be checked.") }
        return out[0]
    }
    func fine(_ picture: CGImage) -> Bool { ((try? chance(picture)) ?? 1) < Self.most }
}

/// The only way the app paints. The words are checked before, and every picture after, so nothing gets past by coming in through another page.
struct Atelier: Sendable {
    let painter: any Painter, eye: PictureGuard
    /// Throws when the pictures could not be checked, and then nothing is painted.
    init(_ id: String, folder: URL) throws {
        painter = switch id { case "nano": NanoPainter(folder: folder); case "nitro": NitroPainter(folder: folder); default: MiniPainter(folder: folder) }
        eye = try PictureGuard()
    }
    /// Four pictures of `words`. `landed` gets the ones that are fine, and `held` the places of the others.
    func draw(_ words: String, seed: UInt64, landed: @escaping @Sendable (Int, CGImage) -> Void, held: @escaping @Sendable (Int) -> Void) throws {
        try Safety.shared.check(words, .picture)
        try painter.draw(words, seed: seed) { n, picture in if eye.fine(picture) { landed(n, picture) } else { held(n) } }
    }
    /// One picture for each of these, all by NanoDiffuser. `landed` answers whether a picture will do, or nil when it has to be held back. One that is held back
    /// is painted again from other noise, like any that came out wrong. After the last try, or when the rules hold its words back, something plain is
    /// painted in its place, so a show can always be finished. Returns how many have to stay empty.
    func paint(_ jobs: [(words: String, plain: String, seed: UInt64)], tries: Int, go: () -> Bool, landed: (Int, CGImage, UInt64, Int) throws -> Bool?) throws -> Int {
        guard let nano = painter as? NanoPainter else { return 0 }
        var left = Set(jobs.indices)
        for plain in [false, true] {
            let now = left.sorted().filter { let say = plain ? jobs[$0].plain : jobs[$0].words; return !say.isEmpty && Safety.shared.held(say, .picture) == nil }   // no words: they were held back before
            var held = left.subtracting(now)
            try nano.paint(now.map { (plain ? jobs[$0].plain : jobs[$0].words, jobs[$0].seed) }, tries: tries, go: go) { n, picture, seed, turn in
                if eye.fine(picture), let good = try landed(now[n], picture, seed, turn) { return good }
                if turn >= tries { held.insert(now[n]) }
                return turn >= tries
            }
            left = held
            if left.isEmpty || !go() { break }
        }
        return left.count
    }
}

/// NanoDiffuser: one step from noise to a 512 by 512 picture.
struct NanoPainter: Painter {
    let folder: URL
    /// The house look. Saying "magazine" brings made-up lettering and page edges, so it does not.
    static func prompt(_ words: String) -> String { "\(words), 1940s pulp art style, deep purple and gold light" }

    func draw(_ words: String, seed: UInt64, landed: @escaping @Sendable (Int, CGImage) -> Void) throws {
        let meaning = try read([Self.prompt(words)])[0], picture = try open("unet"), pixels = try open("decoder")
        for n in 0..<4 {
            if Task.isCancelled { return }
            landed(n, try one(meaning, seed &+ UInt64(n), picture, pixels))
        }
    }

    /// One picture for each of these, with the model opened once for all of them. `landed` gets the picture and which try it is, counting from 1,
    /// and answers whether it will do. If not, it is painted again from other noise. `go` is asked before every picture.
    func paint(_ jobs: [(words: String, seed: UInt64)], tries: Int, go: () -> Bool, landed: (Int, CGImage, UInt64, Int) throws -> Bool) throws {
        guard !jobs.isEmpty, go() else { return }
        let meanings = try read(jobs.map(\.words)), picture = try open("unet"), pixels = try open("decoder")
        for (n, job) in jobs.enumerated() {
            for turn in 1...max(1, tries) {
                guard go() else { return }
                let seed = job.seed &+ UInt64(turn - 1) &* 7919
                if try autoreleasepool(invoking: { try landed(n, one(meanings[n], seed, picture, pixels), seed, turn) }) { break }
            }
        }
    }

    /// What each of these means, as numbers. The reader is closed again before the painter opens.
    private func read(_ words: [String]) throws -> [Data] {
        let clip = try ClipWords(file: folder.appending(path: "tokenizer.json"))
        return try autoreleasepool { let reader = try open("text_encoder"); return try words.map { try reader.run(["input_ids"], data: [raw(clip.ids($0))], shapes: [[1, 77]]) } }
    }
    private func one(_ meaning: Data, _ seed: UInt64, _ picture: Onnx, _ pixels: Onnx) throws -> CGImage {
        try autoreleasepool {
            // The two numbers come from the model's own manifest.
            let noise = Noise.gaussian(4 * 64 * 64, seed: seed)
            let guess = floats(try picture.run(["sample", "timestep", "encoder_hidden_states"], data: [raw(noise), raw([Float(999)]), meaning], shapes: [[1, 4, 64, 64], [1], [1, 77, 768]]))
            let clean = zip(noise, guess).map { 14.642590522766113 * $0 - 14.579278945922852 * $1 }
            return try photo(floats(try pixels.run(["latent"], data: [raw(clean)], shapes: [[1, 4, 64, 64]])))
        }
    }
    private func open(_ name: String) throws -> Onnx { try Onnx(path: folder.appending(path: name + ".onnx").path) }
}

/// Nitro-E: Llama reads the words, a small transformer takes four steps from noise, and a decoder makes the pixels.
/// Only one of the three is in memory at a time.
struct NitroPainter: Painter {
    let folder: URL
    static func prompt(_ words: String) -> String { "\(words), 1940s pulp art style, plain deep purple background, gold light" }

    func draw(_ words: String, seed: UInt64, landed: @escaping @Sendable (Int, CGImage) -> Void) throws {
        let (ids, mask) = try LlamaWords(folder: folder).ids(Self.prompt(words))
        let maskArray = array(mask, [1, 128]), shape = [1, 32, 16, 16]
        let meaning = try autoreleasepool { try run(open("NitroE_TextEncoder"), ["input_ids": array(ids, [1, 128]), "attention_mask": maskArray], "last_hidden_state") }
        if Task.isCancelled { return }
        let sketches = try autoreleasepool {
            let model = try open("NitroE_EMMDiT"), sigmas = (0..<4).map { 1 - Float($0) / 3 * 0.999 } + [0]
            return try (0..<4).map { n in
                var x = Noise.gaussian(32 * 16 * 16, seed: seed &+ UInt64(n))
                for i in 0..<4 where !Task.isCancelled {
                    let flow = floats(try run(model, ["latent": array(x, shape), "encoder_hidden_states": meaning, "encoder_attention_mask": maskArray, "timestep": array([Int32((sigmas[i] * 1000).rounded())], [1])], "noise_pred"))
                    for k in x.indices { x[k] += (sigmas[i + 1] - sigmas[i]) * flow[k] }
                }
                return x
            }
        }
        if Task.isCancelled { return }
        let pixels = try open("NitroE_VAEDecoder")
        for (n, sketch) in sketches.enumerated() where !Task.isCancelled {
            try autoreleasepool { landed(n, try photo(floats(try run(pixels, ["latent": array(sketch, shape)], "image")).map { ($0 + 1) / 2 })) }
        }
    }

    private func open(_ name: String) throws -> MLModel {
        let setup = MLModelConfiguration()
        setup.computeUnits = .cpuAndNeuralEngine   // the only setting this copy was checked with
        return try MLModel(contentsOf: folder.appending(path: name + ".mlmodelc"), configuration: setup)
    }
    private func run(_ model: MLModel, _ inputs: [String: MLMultiArray], _ output: String) throws -> MLMultiArray {
        guard let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs)).featureValue(for: output)?.multiArrayValue else { throw PainterTrouble(errorDescription: "The picture model gave no \(output).") }
        return out
    }
    private func array<T: MLShapedArrayScalar>(_ v: [T], _ shape: [Int]) -> MLMultiArray { MLMultiArray(MLShapedArray(scalars: v, shape: shape)) }
    private func floats(_ a: MLMultiArray) -> [Float] {   // in order, whatever padding the chip left between rows
        a.dataType == .float16 ? MLShapedArray<Float16>(a).scalars.map(Float.init) : MLShapedArray<Float>(a).scalars
    }
}

/// Mini Pixel Art: sixteen steps to four 16 by 16 characters with see-through backgrounds, all drawn together.
struct MiniPainter: Painter {
    let folder: URL

    func draw(_ words: String, seed: UInt64, landed: @escaping @Sendable (Int, CGImage) -> Void) throws {
        guard let vocab = try JSONSerialization.jsonObject(with: Data(contentsOf: folder.appending(path: "vocab.json"))) as? [String: Int] else { throw noWords }
        let palette = [UInt8](try Data(contentsOf: folder.appending(path: "palette.bin"))), colors = palette.count / 3
        // Up to twelve words: 0 is nothing, 1 is a word it does not know. The second half of the batch draws from no words at all.
        let known = words.lowercased().matches(of: #/[a-z0-9]+(?:[-'][a-z0-9]+)*/#).prefix(12).map { Int64(vocab[String($0.output)] ?? 1) }
        guard known.contains(where: { $0 > 1 }) else { throw PainterTrouble(errorDescription: "It doesn’t know those words. Try something plain, like “a ghost”.") }
        let row = known + [Int64](repeating: 0, count: 12 - known.count), blank = [2] + [Int64](repeating: 0, count: 11)
        let ids = (0..<8).flatMap { $0 < 4 ? row : blank }
        let model = try Onnx(path: folder.appending(path: "model.onnx").path)
        let half = 4 * 4 * 256
        var z = (0..<4).flatMap { Noise.gaussian(4 * 256, seed: seed &+ UInt64($0)) }
        let times = (0..<16).map { 1 - 0.95 * Float($0) / 15 } + [0]
        for step in 0..<16 {
            if Task.isCancelled { return }
            let guess = try autoreleasepool { floats(try model.run(["z", "t", "cap_ids"], data: [raw(z + z), raw([Float](repeating: times[step], count: 8)), raw(ids)], shapes: [[8, 4, 16, 16], [8], [8, 12]])) }
            guard guess.count == half * 2 else { throw PainterTrouble(errorDescription: "The picture came out broken.") }
            let keep = times[step + 1] / times[step]
            for i in 0..<half { z[i] = keep * z[i] + (1 - keep) * (guess[half + i] + 1.5 * (guess[i] - guess[half + i])) }
        }
        for n in 0..<4 {
            var bytes = [UInt8](repeating: 0, count: 256 * 4)
            for p in 0..<256 where z[(n * 4 + 3) * 256 + p] >= 0 {
                let c = (0..<3).map { (z[(n * 4 + $0) * 256 + p] + 1) * 127.5 }
                let near = (1..<colors).min { a, b in distance(a, c, palette) < distance(b, c, palette) } ?? 1
                for k in 0..<3 { bytes[p * 4 + k] = palette[near * 3 + k] }
                bytes[p * 4 + 3] = 255
            }
            landed(n, try image(bytes, side: 16))
        }
    }
    private func distance(_ i: Int, _ c: [Float], _ palette: [UInt8]) -> Float {
        (0..<3).reduce(Float(0)) { let d = Float(palette[i * 3 + $1]) - c[$1]; return $0 + d * d }
    }
}

/// A 512 by 512 picture from three layers of numbers, 0 to 1: all the red, then green, then blue.
private func photo(_ v: [Float]) throws -> CGImage {
    let size = 512 * 512
    guard v.count == size * 3, v.allSatisfy(\.isFinite) else { throw PainterTrouble(errorDescription: "The picture came out broken.") }
    var bytes = [UInt8](repeating: 255, count: size * 4)
    for i in 0..<size { for c in 0..<3 { bytes[i * 4 + c] = UInt8(min(1, max(0, v[c * size + i])) * 255) } }
    return try image(bytes, side: 512)
}
private func raw<T>(_ v: [T]) -> Data { v.withUnsafeBytes { Data($0) } }
private func floats(_ d: Data) -> [Float] { d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
private func image(_ bytes: [UInt8], side: Int) throws -> CGImage {
    guard let source = CGDataProvider(data: Data(bytes) as CFData),
          let made = CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: side * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue), provider: source, decode: nil, shouldInterpolate: side > 16, intent: .defaultIntent)
    else { throw PainterTrouble(errorDescription: "The picture could not be made.") }
    return made
}

enum Noise {
    /// The same seed always gives the same noise, so a picture can be made again.
    static func gaussian(_ count: Int, seed: UInt64) -> [Float] {
        var state = seed &* 0xD1342543DE82EF95 &+ 1
        func uniform() -> Float {
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return (Float((z ^ (z >> 31)) >> 40) + 0.5) / Float(1 << 24)
        }
        return (0..<count).map { _ in let r = uniform(); return sqrt(-2 * log(r)) * cos(2 * .pi * uniform()) }
    }
}

/// The way both CLIP and Llama cut words up: start from single letters, then join the pairs they know best.
private struct Pieces {
    let vocab: [String: Int], ranks: [String: Int]
    /// Every byte gets a visible letter: itself when it has one, or else the next free one from 256 up.
    private static let letters: [String] = {
        var free = 256
        return (0..<256).map { b in
            if (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b) { return String(Unicode.Scalar(UInt8(b))) }
            defer { free += 1 }
            return String(Unicode.Scalar(free)!)
        }
    }()
    func cut(_ word: some StringProtocol, ending: String = "") -> [Int] {
        var parts = word.utf8.map { Self.letters[Int($0)] }
        guard !parts.isEmpty else { return [] }
        parts[parts.count - 1] += ending
        while parts.count > 1, let best = (0..<parts.count - 1).min(by: { rank(parts, $0) < rank(parts, $1) }), rank(parts, best) < .max {
            parts[best] += parts.remove(at: best + 1)
        }
        return parts.compactMap { vocab[$0] }
    }
    private func rank(_ p: [String], _ i: Int) -> Int { ranks[p[i] + " " + p[i + 1]] ?? .max }
}
private let noWords = PainterTrouble(errorDescription: "The word list did not load.")

/// Turns words into the 77 numbers CLIP reads.
struct ClipWords {
    private let pieces: Pieces
    init(file: URL) throws {
        guard let all = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any], let model = all["model"] as? [String: Any],
              let vocab = model["vocab"] as? [String: Int], let merges = model["merges"] as? [[String]] else { throw noWords }
        pieces = Pieces(vocab: vocab, ranks: Dictionary(merges.enumerated().map { ($1.joined(separator: " "), $0) }, uniquingKeysWith: { a, _ in a }))
    }
    func ids(_ text: String) -> [Int32] {
        let words = text.precomposedStringWithCanonicalMapping.lowercased().matches(of: #/'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+/#)
        let ids = Array(([49406] + words.flatMap { pieces.cut($0.output, ending: "</w>") }).prefix(76))
        return (ids + [Int](repeating: 49407, count: 77 - ids.count)).map(Int32.init)
    }
}

/// Turns words into the 128 numbers Llama 3 reads, and a mask saying which of them are real.
struct LlamaWords {
    private let pieces: Pieces
    init(folder: URL) throws {
        guard let vocab = try JSONSerialization.jsonObject(with: Data(contentsOf: folder.appending(path: "Llama3Vocab.json"))) as? [String: Int] else { throw noWords }
        let merges = try String(contentsOf: folder.appending(path: "Llama3Merges.txt"), encoding: .utf8).split(separator: "\n")
        pieces = Pieces(vocab: vocab, ranks: Dictionary(merges.enumerated().map { (String($1), $0) }, uniquingKeysWith: { a, _ in a }))
    }
    func ids(_ text: String) -> (ids: [Int32], mask: [Int32]) {
        let words = text.lowercased().matches(of: #/'s|'t|'re|'ve|'m|'ll|'d|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/#)
        let ids = Array(([128000] + words.flatMap { pieces.cut($0.output) }).prefix(128)), rest = 128 - ids.count
        return ((ids + [Int](repeating: 128001, count: rest)).map(Int32.init), [Int32](repeating: 1, count: ids.count) + [Int32](repeating: 0, count: rest))
    }
}
