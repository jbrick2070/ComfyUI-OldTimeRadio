// Real mouth shapes from speech, by LipSync-2D: 3.7 MB that hears which sound is being made, so lips close on M, B and P and round on O, where
// loudness alone (Mouths.swift) only flaps the jaw. One row of the show at a time, from the voices-only recording.
import Accelerate
import AVFoundation

enum Lips {
    static let rate = 16_000.0, beats = 50.0

    /// Where the app keeps the model. Without it, or for a show whose voices were not kept, mouths go by loudness.
    static let home = Bundle.main.bundleURL.appending(path: "models/lipsync")
    static func read(voices: URL?, cues: [Cue]) -> [Mouth] { (try? read(voices: voices, cues: cues, folder: home)) ?? [] }

    /// Mouths for the whole show, `Showing.beats` a second, or nil when the voices were not kept or the model is not here.
    static func read(voices: URL?, cues: [Cue], folder: URL, model: String = "lipsync.onnx") throws -> [Mouth]? {
        guard let voices, let sound = samples(voices) else { return nil }
        let bank = try Data(contentsOf: folder.appending(path: "slaney_mel_fb.bin")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        guard bank.count == 80 * 257 else { return nil }
        let engine = try Onnx(path: folder.appending(path: model).path), ear = Ear(bank)
        var out = [Mouth](repeating: Mouth(), count: Int(max(0, cues.map(\.end).max() ?? 0) * Showing.beats) + 1)
        for cue in cues where !cue.who.isEmpty {   // a line that lost some words still has the rest
            guard let take = cue.take else { if cue.missed == true { continue }; return nil }
            let from = min(sound.count, max(0, Int(take * rate))), to = min(sound.count, from + Int((cue.end - cue.start) * rate))
            guard to - from > 800 else { continue }
            // A little quiet on both sides, so the first and last sounds are heard whole.
            let quiet = [Float](repeating: 0, count: Int(rate * 0.2)), mel = ear.hear(quiet + sound[from..<to] + quiet), frames = mel.count / 80
            let curves = try engine.run(["mel"], data: [mel.withUnsafeBytes { Data($0) }], shapes: [[1, NSNumber(value: frames), 80]], output: "mouth_curves").withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let first = Int(cue.start * Showing.beats), count = min(Int((cue.end - cue.start) * Showing.beats), out.count - first)
            for i in 0..<max(0, count) {
                let a = Int((Double(i) / Showing.beats + 0.2) * beats), b = min(curves.count / 3 - 1, a + 1)   // two readings make one picture; closed lips are never averaged away
                guard a <= b else { break }
                out[first + i] = shape(open: (curves[a * 3] + curves[b * 3]) / 2, round: (curves[a * 3 + 1] + curves[b * 3 + 1]) / 2, shut: max(curves[a * 3 + 2], curves[b * 3 + 2]))
            }
        }
        return out
    }

    /// The model has real people in mind, whose mouths move very little. A drawn one has to do more to be seen, and lips that are together leave no gap at all.
    static func shape(open: Float, round: Float, shut: Float) -> Mouth {
        let k = min(1, max(0, (shut - 0.5) / 0.3)), press = k * k * (3 - 2 * k)
        return Mouth(open: min(1, max(0, open * 1.7)) * (1 - press), round: min(1, max(0, round * 2.2)), shut: min(1, max(0, shut)))
    }

    /// A recording as one channel at the rate the model listens in.
    static func samples(_ url: URL) -> [Float]? {
        guard let file = try? AVAudioFile(forReading: url), file.length > 0, let to = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false),
              let tool = AVAudioConverter(from: file.processingFormat, to: to), let block = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 48_000), let made = AVAudioPCMBuffer(pcmFormat: to, frameCapacity: 48_000) else { return nil }
        var out: [Float] = []
        while true {
            var problem: NSError?
            let state = tool.convert(to: made, error: &problem) { _, status in
                guard file.framePosition < file.length, (try? file.read(into: block)) != nil, block.frameLength > 0 else { status.pointee = .endOfStream; return nil }
                status.pointee = .haveData; return block
            }
            if made.frameLength > 0 { out += UnsafeBufferPointer(start: made.floatChannelData![0], count: Int(made.frameLength)) }
            if state == .endOfStream || state == .error || made.frameLength == 0 { return problem == nil && !out.isEmpty ? out : nil }
        }
    }

    /// Sound as the model wants it: how strong each of 80 pitches is, 100 times a second.
    private final class Ear {
        private let bank: [Float], hann: [Float], setup = vDSP_create_fftsetup(9, FFTRadix(FFT_RADIX2))!
        init(_ bank: [Float]) { self.bank = bank; hann = (0..<400).map { 0.5 * (1 - cos(2 * .pi * Float($0) / 400)) } }
        deinit { vDSP_destroy_fftsetup(setup) }

        func hear(_ x: [Float]) -> [Float] {
            var sum: Float = 0; vDSP_rmsqv(x, 1, &sum, vDSP_Length(x.count))
            let gain = sum > 0.005 ? min(10, 0.1259 / sum) : 1, frames = max(0, (x.count - 400) / 160)
            var out = [Float](repeating: 0, count: frames * 80), page = [Float](repeating: 0, count: 512), real = [Float](repeating: 0, count: 256), other = real, power = [Float](repeating: 0, count: 257)
            for f in 0..<frames {
                for i in 0..<400 { page[i] = x[f * 160 + i] * gain * hann[i] }
                for i in 400..<512 { page[i] = 0 }
                real.withUnsafeMutableBufferPointer { r in other.withUnsafeMutableBufferPointer { o in
                    var split = DSPSplitComplex(realp: r.baseAddress!, imagp: o.baseAddress!)
                    page.withUnsafeBytes { vDSP_ctoz($0.bindMemory(to: DSPComplex.self).baseAddress!, 2, &split, 1, 256) }
                    vDSP_fft_zrip(setup, &split, 1, 9, FFTDirection(FFT_FORWARD))
                    power[0] = r[0] * r[0] / 4; power[256] = o[0] * o[0] / 4   // Apple's transform comes out twice as big
                    for k in 1..<256 { power[k] = (r[k] * r[k] + o[k] * o[k]) / 4 }
                } }
                for m in 0..<80 {
                    var e: Float = 0
                    bank.withUnsafeBufferPointer { vDSP_dotpr($0.baseAddress! + m * 257, 1, power, 1, &e, 257) }
                    out[f * 80 + m] = (log(max(e, 1e-10)) + 6) / 4
                }
            }
            return out
        }
    }
}
