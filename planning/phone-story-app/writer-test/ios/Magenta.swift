// Plays Magenta RealTime 2 (small, Core ML copy) on the phone: three models and the glue between them.
// Order for each 40 ms of music: the "temporal" model decides what comes next, the "depth" model turns that into
// 12 codes, and every 12 frames the "decoder" model turns codes into sound.
// Model: Google Magenta RealTime 2, Core ML copy by mattmireles (weights CC-BY 4.0). This follows the steps in their
// reference runtime (Apache 2.0).
import Accelerate
import CoreML
import Foundation

final class Magenta {
    struct Timing { var load = 0.0, first = 0.0, temporal = 0.0, depth = 0.0, decoder = 0.0, total = 0.0 }
    enum Trouble: Error { case missing(String), badRequest(String) }

    static let rate = 48_000.0
    private static let window = 41, heads = 8, width = 128, model = 1024, code = 256, levels = 12, book = 1024
    private static let decoderFrames = 25, history = 12
    private static let frame = heads * width
    /// The first moment can hold a huge click, as the decoder starts from nothing. It is made but never played.
    private static let warmUp = 9600, fadeIn = 480

    private(set) var timing = Timing()
    private let temporal: MLModel, depth: MLModel, decoder: MLModel
    private let books: [Float]
    /// What the model expects to have just heard when nothing has played yet. Zeros if the file is absent.
    private let opening: [Float]
    private let names: [String]
    private let caches: [MLMultiArray]
    private let input, style, bias, depthIn, noise, coolness, codes: MLMultiArray

    /// `folder` holds the three compiled models and the codebook file.
    init(folder: URL, temporalUnits: MLComputeUnits = .cpuAndNeuralEngine,
         decoderUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        let start = Date()
        func load(_ name: String, _ units: MLComputeUnits) throws -> MLModel {
            let setup = MLModelConfiguration()
            setup.computeUnits = units
            return try MLModel(contentsOf: folder.appendingPathComponent(name + ".mlmodelc"), configuration: setup)
        }
        temporal = try load("MRT2TemporalBodyStreamingCarry", temporalUnits)
        depth = try load("MRT2DepthBodyRollout.f16", .cpuOnly)
        decoder = try load("SpectroStreamDecoder.f16", decoderUnits)
        let data = try Data(contentsOf: folder.appendingPathComponent("SpectroStreamRVQCodebooks.f32.bin"))
        guard data.count == Self.levels * Self.book * Self.code * 4 else { throw Trouble.missing("codebooks") }
        books = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let first = (try? Data(contentsOf: folder.appendingPathComponent("start.bin"))) ?? Data()
        opening = first.count == Self.model * 4 ? first.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            : [Float](repeating: 0, count: Self.model)
        names = (0..<12).flatMap { layer in
            ["self", "cross"].flatMap { kind in
                ["key", "value"].map { String(format: "temporal_layer_%02d_%@_%@_cache", layer, kind, $0) }
            }
        }
        func array(_ shape: [Int], _ type: MLMultiArrayDataType = .float32) throws -> MLMultiArray {
            let made = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type)
            memset(made.dataPointer, 0, made.count * (type == .float16 ? 2 : 4))
            return made
        }
        caches = try names.map { _ in try array([1, Self.window, Self.heads, Self.width], .float16) }
        input = try array([1, 1, Self.model])
        style = try array([1, 1, Self.code])
        bias = try array([1, 1, 1, Self.window + 2], .float16)
        depthIn = try array([1, 1, Self.model])
        noise = try array([Self.levels, Self.book])
        coolness = try array([1])
        codes = try array([1, Self.decoderFrames, Self.code])
        timing.load = Date().timeIntervalSince(start)
    }

    /// Makes `seconds` of stereo music. `refresh` clears the model's memory every so many seconds; 0 never does.
    func play(seconds: Double, style vector: [Float], seed: UInt64, heat: Float = 1.3, refresh: Double = 10,
              progress: ((Double) -> Void)? = nil) throws -> (left: [Float], right: [Float]) {
        try play(seconds: seconds, seed: seed, heat: heat, refresh: refresh, progress: progress) { _ in vector }
    }

    /// The same, with a style that may change as it plays: `steer` is asked for one at each 1/25 second.
    func play(seconds: Double, seed: UInt64, heat: Float = 1.3, refresh: Double = 10, progress: ((Double) -> Void)? = nil,
              steer: (Double) -> [Float]) throws -> (left: [Float], right: [Float]) {
        guard (0.1...3600).contains(seconds) else { throw Trouble.badRequest("seconds must be 0.1 to 3600") }
        guard refresh == 0 || (1...3600).contains(refresh) else { throw Trouble.badRequest("refresh must be 0, or 1 to 3600") }
        let start = Date()
        let load = timing.load
        timing = Timing(load: load)
        var random = Random(state: seed)
        var pending: [Float] = [], past = 0, decoded = false
        var sound = Rebuild()
        let wanted = Int(seconds * Self.rate) + Self.warmUp
        for cache in caches { memset(cache.dataPointer, 0, cache.count * 2) }
        let inputAt = input.dataPointer.bindMemory(to: Float.self, capacity: Self.model)
        for i in 0..<Self.model { inputAt[i] = opening[i] }
        let styleAt = style.dataPointer.bindMemory(to: Float.self, capacity: Self.code)
        coolness.dataPointer.bindMemory(to: Float.self, capacity: 1)[0] = 1 / max(0.05, heat)

        var packet = ["temporal_inputs": MLFeatureValue(multiArray: input),
                      "source_encoded": MLFeatureValue(multiArray: style),
                      "cache_valid_bias": MLFeatureValue(multiArray: bias)]
        for (name, cache) in zip(names, caches) { packet[name + "_in"] = MLFeatureValue(multiArray: cache) }
        let temporalIn = try MLDictionaryFeatureProvider(dictionary: packet)
        let depthPacket = try MLDictionaryFeatureProvider(dictionary: [
            "temporal_frame": MLFeatureValue(multiArray: depthIn), "gumbel_noise": MLFeatureValue(multiArray: noise),
            "inverse_temperature": MLFeatureValue(multiArray: coolness)])
        let decoderIn = try MLDictionaryFeatureProvider(
            dictionary: ["decoder_embeddings": MLFeatureValue(multiArray: codes)])

        var step = 0
        while sound.left.count < wanted {
            // Let go of each step's results at once: Core ML runs out of room for them within seconds.
            try autoreleasepool {
                try Task.checkCancellation()
                if refresh > 0, step > 0, step % Int(refresh * 25) == 0 { past = 0 }
                let now = steer(Double(step) / 25 - Double(Self.warmUp) / Self.rate)
                guard now.count == Self.code else { throw Trouble.badRequest("a style is \(Self.code) numbers") }
                for i in 0..<Self.code { styleAt[i] = now[i] }
                setBias(past)
                var clock = Date()
                let next = try temporal.prediction(from: temporalIn)
                timing.temporal += Date().timeIntervalSince(clock)
                for (index, name) in names.enumerated() {
                    guard let update = next.featureValue(for: name + "_updates")?.multiArrayValue else {
                        throw Trouble.missing(name)
                    }
                    guard update.dataType == .float16 else { throw Trouble.badRequest("unexpected number type in \(name)") }
                    remember(update, in: caches[index], past: past)
                }
                past = min(past + 1, Self.window)
                guard let thought = next.featureValue(for: "temporal_outputs")?.multiArrayValue else {
                    throw Trouble.missing("temporal_outputs")
                }
                Self.copy(thought, to: depthIn)
                let noiseAt = noise.dataPointer.bindMemory(to: Float.self, capacity: noise.count)
                for i in 0..<noise.count { noiseAt[i] = -logf(-logf(max(random.next(), 1e-7))) }
                clock = Date()
                let picked = try depth.prediction(from: depthPacket)
                timing.depth += Date().timeIntervalSince(clock)
                guard let chosen = picked.featureValue(for: "sampled_codes")?.multiArrayValue,
                      let feedback = picked.featureValue(for: "temporal_feedback")?.multiArrayValue else {
                    throw Trouble.missing("sampled_codes")
                }
                Self.copy(feedback, to: input)
                var sum = [Float](repeating: 0, count: Self.code)
                for level in 0..<Self.levels {
                    let row = (level * Self.book + min(max(chosen[level].intValue, 0), Self.book - 1)) * Self.code
                    for i in 0..<Self.code { sum[i] += books[row + i] }
                }
                pending += sum
                if pending.count >= Self.decoderFrames * Self.code {
                    let at = codes.dataPointer.bindMemory(to: Float.self, capacity: codes.count)
                    for i in 0..<codes.count { at[i] = pending[i] }
                    clock = Date()
                    let made = try decoder.prediction(from: decoderIn)
                    timing.decoder += Date().timeIntervalSince(clock)
                    guard let spectrum = made.featureValue(for: "decoder_stft")?.multiArrayValue else {
                        throw Trouble.missing("decoder_stft")
                    }
                    sound.add(Self.dense(spectrum), from: decoded ? Self.history * 4 : 0)
                    decoded = true
                    pending.removeFirst((Self.decoderFrames - 1 - Self.history) * Self.code)
                    if timing.first == 0 { timing.first = Date().timeIntervalSince(start) }
                    progress?(min(1, Double(sound.left.count) / Double(wanted)))
                }
            }
            step += 1
        }
        timing.total = Date().timeIntervalSince(start)
        func trim(_ side: [Float]) -> [Float] {
            var kept = Array(side[Self.warmUp..<wanted])
            for i in 0..<min(Self.fadeIn, kept.count) { kept[i] *= Float(i) / Float(Self.fadeIn) }
            return kept
        }
        return (trim(sound.left), trim(sound.right))
    }

    /// Marks which remembered frames are real, so the empty ones are ignored.
    private func setBias(_ past: Int) {
        let at = bias.dataPointer.bindMemory(to: Float16.self, capacity: bias.count)
        for i in 0..<bias.count { at[i] = i <= past || i == bias.count - 1 ? 0 : -10_000 }
    }

    private func remember(_ update: MLMultiArray, in cache: MLMultiArray, past: Int) {
        let at = cache.dataPointer.bindMemory(to: Float16.self, capacity: cache.count)
        if past >= Self.window { memmove(at, at + Self.frame, (Self.window - 1) * Self.frame * 2) }
        let row = at + min(past, Self.window - 1) * Self.frame
        let steps = update.strides.map(\.intValue)
        let from = update.dataPointer.assumingMemoryBound(to: Float16.self)
        for head in 0..<Self.heads {
            for i in 0..<Self.width { row[head * Self.width + i] = from[head * steps[2] + i * steps[3]] }
        }
    }

    private static func copy(_ from: MLMultiArray, to: MLMultiArray) {
        let values = dense(from)
        let at = to.dataPointer.bindMemory(to: Float.self, capacity: to.count)
        for i in 0..<min(values.count, to.count) { at[i] = values[i] }
    }

    /// Core ML may pad its rows, so read by stride rather than straight through.
    static func dense(_ array: MLMultiArray) -> [Float] {
        let shape = array.shape.map(\.intValue), steps = array.strides.map(\.intValue)
        let half = array.dataType == .float16
        let small = array.dataPointer.assumingMemoryBound(to: Float16.self)
        let big = array.dataPointer.assumingMemoryBound(to: Float.self)
        let last = shape.count - 1
        var out = [Float](), place = [Int](repeating: 0, count: shape.count)
        out.reserveCapacity(array.count)
        while out.count < array.count {
            var offset = 0
            for d in 0..<last { offset += place[d] * steps[d] }
            for i in 0..<shape[last] {
                out.append(half ? Float(small[offset + i * steps[last]]) : big[offset + i * steps[last]])
            }
            var d = last - 1
            while d >= 0 {
                place[d] += 1
                if place[d] < shape[d] { break }
                place[d] = 0
                d -= 1
            }
        }
        return out
    }

    struct Random {
        var state: UInt64
        mutating func next() -> Float {
            state &+= 0x9E37_79B9_7F4A_7C15
            var v = state
            v = (v ^ (v >> 30)) &* 0xBF58_476D_1CE4_E5B9
            v = (v ^ (v >> 27)) &* 0x94D0_49BB_1331_11EB
            v ^= v >> 31
            return Float(v >> 40) / Float(1 << 24)
        }
    }

    /// Turns the decoder's frequency frames back into sound, overlapping each with the last.
    struct Rebuild {
        private static let size = 960, hop = 480
        private static let setup = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(size), .INVERSE)!
        private static let shape = (0..<size).map { 0.5 - 0.5 * cosf(2 * .pi * Float($0) / Float(size)) }
        private(set) var left: [Float] = [], right: [Float] = []
        private var tails = [[Float]](repeating: [Float](repeating: 0, count: hop), count: 2)

        mutating func add(_ spectrum: [Float], from first: Int) {
            let size = Self.size, hop = Self.hop
            for row in first..<(spectrum.count / (hop * 4)) {
                for side in 0..<2 {
                    var real = [Float](repeating: 0, count: size), imaginary = real, out = real, spare = real
                    for bin in 0..<hop {
                        let at = (row * hop + bin) * 4 + side * 2
                        real[bin] = spectrum[at]
                        imaginary[bin] = spectrum[at + 1]
                        if bin > 0 {
                            real[size - bin] = spectrum[at]
                            imaginary[size - bin] = -spectrum[at + 1]
                        }
                    }
                    vDSP_DFT_Execute(Self.setup, real, imaginary, &out, &spare)
                    for i in 0..<size { out[i] *= Self.shape[i] / Float(size) }
                    let piece = (0..<hop).map { tails[side][$0] + out[$0] }
                    if side == 0 { left += piece } else { right += piece }
                    tails[side] = Array(out[hop...])
                }
            }
        }
    }
}

#if canImport(SherpaOnnxC)
import AVFoundation

/// Phone test: "magenta <style> <seconds>" makes music from the files in Documents/magenta and reports speed, memory and heat.
@MainActor func runMagenta() async -> String {
    defer { print("TEST_DONE") }
    let folder = URL.documentsDirectory.appending(path: "magenta")
    let words = Array(CommandLine.arguments.drop { $0 != "magenta" }.dropFirst())
    let name = words.first ?? "style", length = words.dropFirst().first ?? "60"
    guard let seconds = Double(length) else { print("MAGENTA_FAILED \(length) is not a number of seconds"); return "Give a number of seconds" }
    return await Task.detached(priority: .userInitiated) { () -> String in
        do {
            let style = try Data(contentsOf: folder.appending(path: name + ".bin")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            print("MAGENTA_START memory \(memoryMB()) MB, heat \(ProcessInfo.processInfo.thermalState.rawValue)")
            let engine = try Magenta(folder: folder)
            print("MAGENTA_LOADED \(engine.timing.load) s, memory \(memoryMB()) MB")
            let start = Date()
            var peak = 0, mark = 0
            let sound = try engine.play(seconds: seconds, style: style, seed: 7, heat: 1, refresh: 0) { done in
                peak = max(peak, memoryMB())
                if Int(done * seconds) / 30 > mark {
                    mark += 1
                    print("MAGENTA_AT \(Int(done * seconds)) s of music after \(Date().timeIntervalSince(start)) s, heat \(ProcessInfo.processInfo.thermalState.rawValue)")
                }
            }
            let time = engine.timing, all = sound.left + sound.right
            let bad = all.filter { !$0.isFinite }.count, loudest = all.reduce(0) { max($0, abs($1)) }
            print("MAGENTA_MADE \(seconds) s in \(time.total) s; first sound \(time.first) s; temporal \(time.temporal) depth \(time.depth) decoder \(time.decoder); memory \(peak) MB; heat \(ProcessInfo.processInfo.thermalState.rawValue); bad \(bad); peak \(loudest)")
            let format = AVAudioFormat(standardFormatWithSampleRate: Magenta.rate, channels: 2)!
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(sound.left.count))!
            buffer.frameLength = buffer.frameCapacity
            for (side, samples) in [sound.left, sound.right].enumerated() {
                samples.withUnsafeBufferPointer { buffer.floatChannelData![side].update(from: $0.baseAddress!, count: samples.count) }
            }
            try AVAudioFile(forWriting: URL.documentsDirectory.appending(path: "magenta.wav"), settings: format.settings).write(from: buffer)
            return "Made \(Int(seconds)) s of music in \(Int(time.total)) s"
        } catch { print("MAGENTA_FAILED \(error)"); return "Music failed: \(error)" }
    }.value
}
#endif
