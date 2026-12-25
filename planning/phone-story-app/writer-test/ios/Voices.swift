// Reads voice_script.json with the voices already on the iPhone, one per character,
// into Documents/voices.wav. Nothing is downloaded and nothing plays out loud.
import AVFoundation

struct VoiceLine: Codable { let speaker: String; let gender: String; let text: String }

enum PhoneVoices {
    static let rate = 24_000.0

    /// Natural English voices, best quality first. Leaves out the joke voices and the old robotic ones.
    static func usable() -> [AVSpeechSynthesisVoice] {
        AVSpeechSynthesisVoice.speechVoices()
            .filter { $0.language.hasPrefix("en") && !$0.voiceTraits.contains(.isNoveltyVoice) && !$0.identifier.contains("eloquence")
                && !$0.identifier.hasPrefix("com.apple.speech.synthesis.voice") }
            .sorted { ($0.quality.rawValue, $0.language == "en-US" ? 1 : 0, $1.name) > ($1.quality.rawValue, $1.language == "en-US" ? 1 : 0, $0.name) }
    }

    /// One voice per speaker, matching gender while voices last.
    static func cast(_ lines: [VoiceLine], from voices: [AVSpeechSynthesisVoice]) -> [String: AVSpeechSynthesisVoice] {
        var free = voices, out: [String: AVSpeechSynthesisVoice] = [:]
        for line in lines where out[line.speaker] == nil {
            let wanted: AVSpeechSynthesisVoiceGender = line.gender == "female" ? .female : line.gender == "male" ? .male : .unspecified
            guard let i = free.firstIndex(where: { $0.gender == wanted }) ?? free.indices.first else { continue }
            out[line.speaker] = free.remove(at: i)
        }
        return out
    }

    /// Collects one line. Some voices never send the closing empty buffer, so the delegate and a
    /// time limit can end it too.
    private final class Take: NSObject, AVSpeechSynthesizerDelegate, @unchecked Sendable {
        private let lock = NSLock()
        private var done: CheckedContinuation<String, Never>?
        private(set) var parts: [AVAudioPCMBuffer] = []
        init(_ done: CheckedContinuation<String, Never>? = nil) { self.done = done }
        func wait(_ next: CheckedContinuation<String, Never>) { lock.withLock { done = next } }
        func add(_ part: AVAudioPCMBuffer) { lock.withLock { parts.append(part) } }
        func end(_ how: String) { lock.withLock { let d = done; done = nil; return d }?.resume(returning: how) }
        func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) { end("finished") }
        func speechSynthesizer(_ s: AVSpeechSynthesizer, didCancel u: AVSpeechUtterance) { end("cancelled") }
    }

    /// One spoken line as mono samples at `rate`; empty if the voice would not speak.
    @MainActor static func speak(_ text: String, _ voice: AVSpeechSynthesisVoice?, limit: Double = 15) async -> [Float] {
        let utterance = AVSpeechUtterance(string: text), synth = AVSpeechSynthesizer(), take = Take()
        utterance.voice = voice
        synth.delegate = take
        let clock = Task { try await Task.sleep(for: .seconds(limit)); take.end("timed out") }
        let how = await withCheckedContinuation { done in
            take.wait(done)
            synth.write(utterance) { buffer in
                if let pcm = buffer as? AVAudioPCMBuffer, pcm.frameLength > 0 { take.add(pcm) } else { take.end("ended") }
            }
        }
        clock.cancel()
        if how == "timed out" || how == "cancelled" { print("VOICE_STOPPED \(voice?.name ?? "none") \(how) parts \(take.parts.count)"); return [] }
        guard let from = take.parts.first?.format,
              let to = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: from, to: to) else { return [] }
        let frames = take.parts.reduce(0.0) { $0 + Double($1.frameLength) } * rate / from.sampleRate
        guard let out = AVAudioPCMBuffer(pcmFormat: to, frameCapacity: AVAudioFrameCount(frames) + 4096) else { return [] }
        var next = 0
        converter.convert(to: out, error: nil) { _, status in
            guard next < take.parts.count else { status.pointee = .endOfStream; return nil }
            status.pointee = .haveData
            next += 1
            return take.parts[next - 1]
        }
        return Array(UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength)))
    }
}

@MainActor func runVoices() async -> String {
    defer { print("TEST_DONE") }
    var working: [AVSpeechSynthesisVoice] = []
    for v in PhoneVoices.usable() {
        let try1 = await PhoneVoices.speak("The controls are mine now.", v, limit: 4)
        let level = try1.map { abs($0) }.max() ?? 0
        if level > 0.01 { working.append(v) }
        print("VOICE \(v.name) | \(v.language) | quality \(v.quality.rawValue) | gender \(v.gender.rawValue) | \(v.identifier) | \(level > 0.01 ? "works" : "no sound")")
    }
    guard let url = Bundle.main.url(forResource: "voice_script", withExtension: "json"),
          let data = try? Data(contentsOf: url),
          let lines = try? JSONDecoder().decode([VoiceLine].self, from: data) else { print("NO_SCRIPT"); return "No script" }
    let cast = PhoneVoices.cast(lines, from: working), start = Date()
    for (who, voice) in cast { print("CAST \(who): \(voice.name) \(voice.language)") }
    var show: [Float] = [], silent = 0
    for line in lines {
        let samples = await PhoneVoices.speak(line.text, cast[line.speaker])
        if samples.isEmpty { silent += 1; print("SILENT \(line.speaker): \(line.text)") }
        show += samples + [Float](repeating: 0, count: Int(PhoneVoices.rate * 0.35))
    }
    let took = Date().timeIntervalSince(start), length = Double(show.count) / PhoneVoices.rate
    do {
        let out = URL.documentsDirectory.appending(path: "voices.wav")
        try? FileManager.default.removeItem(at: out)
        let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: PhoneVoices.rate, AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false]
        let file = try AVAudioFile(forWriting: out, settings: settings)
        let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(show.count))!
        buffer.frameLength = buffer.frameCapacity
        show.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: show.count) }
        try file.write(from: buffer)
        print("VOICES_SAVED lines \(lines.count) silent \(silent) audio \(length) s made in \(took) s")
    } catch { print("SAVE_FAILED \(error)") }
    return "Read \(lines.count) lines, \(Int(length)) s of audio, made in \(Int(took)) s"
}
