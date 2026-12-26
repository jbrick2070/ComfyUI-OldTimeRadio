// Reads voice_script.json with Kokoro on the iPhone into Documents/kokoro.wav.
// Our own Pronounce supplies the sounds, so nothing here depends on espeak.
import AVFoundation
import SherpaOnnxC

/// One of Kokoro's 28 English voices, by its number in voices.bin.
struct KokoroVoice: Hashable, Sendable {
    let id: Int32
    var british: Bool { id >= 20 }
    var name: String { Self.names[Int(id)] }
    private static let names = ["Alloy", "Aoede", "Bella", "Heart", "Jessica", "Kore", "Nicole", "Nova", "River", "Sarah", "Sky",
                                "Adam", "Echo", "Eric", "Fenrir", "Liam", "Michael", "Onyx", "Puck", "Santa",
                                "Alice", "Emma", "Isabella", "Lily", "Daniel", "Fable", "George", "Lewis"]
    static let heart = Self(id: 3), fenrir = Self(id: 14), michael = Self(id: 16), george = Self(id: 26)

    /// A different voice for each character, by gender. George is kept for the announcer.
    static func cast(_ members: [CastMember]) -> [String: KokoroVoice] {
        var pools: [String: [Int32]] = ["female": [3, 21, 2, 9, 22, 5], "male": [14, 16, 24, 18, 27, 11], "": [17, 8, 25, 0]]
        var out: [String: KokoroVoice] = [:]
        for member in members {
            let key = pools[member.gender] == nil ? "" : member.gender
            let id = pools[key]!.removeFirst()
            pools[key]!.append(id)   // a very big cast starts sharing
            out[member.name] = Self(id: id)
        }
        return out
    }
}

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
        func words(_ name: String, british: Bool) -> Pronounce? {
            (try? String(contentsOf: folder.appending(path: name), encoding: .utf8)).map { Pronounce(lexicon: $0, british: british) }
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

/// How much memory the app is using now, in MB, the way iOS counts it.
func memoryMB(peak: Bool = false) -> Int {
    var info = task_vm_info_data_t(), count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let ok = withUnsafeMutablePointer(to: &info) { p in
        p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return ok == KERN_SUCCESS ? Int((peak ? UInt64(max(0, info.ledger_phys_footprint_peak)) : info.phys_footprint) / 1_048_576) : -1
}

@MainActor func runKokoro() async -> String {
    defer { print("TEST_DONE") }
    guard let url = Bundle.main.url(forResource: "voice_script", withExtension: "json"), let data = try? Data(contentsOf: url),
          let lines = try? JSONDecoder().decode([VoiceLine].self, from: data), !lines.isEmpty else { print("NO_SCRIPT"); return "No script" }
    let cast: [String: KokoroVoice] = ["ANNOUNCER": .george, "CAPTAIN IVES": .fenrir, "ENGINEER SOTO": .michael, "YOUNG PILOT WREN": .heart]
    let folder = Bundle.main.bundleURL.appending(path: "kokoro"), threads = CommandLine.arguments.last.flatMap(Int32.init) ?? 2
    return await Task.detached(priority: .userInitiated) { () -> String in
        let begin = Date()
        guard let kokoro = Kokoro(folder: folder, threads: threads) else { print("KOKORO_FAILED to load"); return "Kokoro did not load" }
        print("KOKORO_LOADED \(Date().timeIntervalSince(begin)) s, threads \(threads), memory \(memoryMB()) MB")
        let start = Date()
        var show: [Float] = [], silent = 0, peak = 0, slowest = 0.0, first = 0.0
        for line in lines {
            let lineStart = Date()
            let (samples, rate, _) = kokoro.speak(line.text, cast[line.speaker] ?? .heart) { word, sounds, source in print("SAID \(word) \(sounds) \(source.rawValue)") }
            let took = Date().timeIntervalSince(lineStart)
            if first == 0 { first = took }
            if samples.isEmpty || rate != PhoneVoices.rate { silent += 1; print("SILENT \(line.speaker) rate \(rate): \(line.text)") } else { slowest = max(slowest, took / (Double(samples.count) / rate)) }
            peak = max(peak, memoryMB())
            show += samples + [Float](repeating: 0, count: Int(PhoneVoices.rate * 0.35))
        }
        let took = Date().timeIntervalSince(start), length = Double(show.count) / PhoneVoices.rate
        do { try saveShow(show, as: "kokoro.wav") } catch { print("SAVE_FAILED \(error)"); return "Could not save the audio" }
        print("KOKORO_SAVED lines \(lines.count) silent \(silent) audio \(length) s made in \(took) s; first line \(first) s; slowest line \(slowest) of its length; memory \(peak) MB; heat \(ProcessInfo.processInfo.thermalState.rawValue)")
        return "Kokoro read \(lines.count) lines, \(Int(length)) s of audio, in \(Int(took)) s"
    }.value
}
