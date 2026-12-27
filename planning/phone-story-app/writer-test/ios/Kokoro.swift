// Reads voice_script.json with Kokoro on the iPhone into Documents/kokoro.wav.
// Our own Pronounce supplies the sounds, so nothing here depends on espeak.
import AVFoundation
import SherpaOnnxC

final class Kokoro: @unchecked Sendable {
    private let engine: OpaquePointer
    private let us: Pronounce, gb: Pronounce

    init?(folder: URL, threads: Int32) {
        func path(_ name: String) -> UnsafeMutablePointer<CChar> { strdup(folder.appending(path: name).path) }
        let strings = ["model.half.onnx", "voices.bin", "tokens.txt", "lexicon-us-en.txt"].map(path) + [strdup("cpu")   /* "coreml" crashed with the int8 model; not tried with this one */, strdup("en-us")]
        defer { strings.forEach { free($0) } }
        var config = SherpaOnnxOfflineTtsConfig()
        config.model.kokoro.model = UnsafePointer(strings[0])
        config.model.kokoro.voices = UnsafePointer(strings[1])
        config.model.kokoro.tokens = UnsafePointer(strings[2])
        config.model.kokoro.lexicon = UnsafePointer(strings[3])
        config.model.kokoro.length_scale = 1
        config.model.kokoro.lang = UnsafePointer(strings[5])
        config.model.provider = UnsafePointer(strings[4])
        config.model.num_threads = threads
        config.max_num_sentences = 1
        config.silence_scale = 1
        guard let made = SherpaOnnxCreateOfflineTts(&config) else { return nil }
        engine = made
        let extra = (try? JSONDecoder().decode([String: String].self, from: Data(contentsOf: folder.deletingLastPathComponent().appending(path: "banks/shared/say.json")))) ?? [:]
        func words(_ name: String, british: Bool) -> Pronounce? {
            (try? String(contentsOf: folder.appending(path: name), encoding: .utf8)).map { Pronounce(lexicon: $0, british: british, extra: extra) }
        }
        guard let us = words("lexicon-us-en.txt", british: false), let gb = words("lexicon-gb-en.txt", british: true) else {
            SherpaOnnxDestroyOfflineTts(made); return nil
        }
        self.us = us; self.gb = gb
    }

    deinit { SherpaOnnxDestroyOfflineTts(engine) }

    /// One line as mono samples; empty if Kokoro could not speak it.
    func speak(_ text: String, _ voice: KokoroVoice, report: (String, String, Pronounce.Source) -> Void = { _, _, _ in }) -> (samples: [Float], rate: Double, sounds: String) {
        let symbols = (voice.british ? gb : us).line(text, report: report)
        let sounds = symbols.unicodeScalars.map { Int32($0.value) }
        guard !sounds.isEmpty else { return ([], 0, "") }
        var length = Int32(sounds.count)
        return sounds.withUnsafeBufferPointer { codes in
            withUnsafePointer(to: &length) { lengths in
                var config = SherpaOnnxGenerationConfig()
                config.silence_scale = 1
                config.speed = 1
                config.sid = voice.id
                config.phoneme_codepoints = codes.baseAddress
                config.phoneme_codepoints_lens = lengths
                config.phoneme_codepoints_num_sentences = 1
                guard let audio = SherpaOnnxOfflineTtsGenerateWithConfig(engine, "", &config, nil, nil) else { return ([], 0, symbols) }
                defer { SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio) }
                guard audio.pointee.n > 0, let samples = audio.pointee.samples else { return ([], 0, symbols) }
                return (Array(UnsafeBufferPointer(start: samples, count: Int(audio.pointee.n))), Double(audio.pointee.sample_rate), symbols)
            }
        }
    }
}
