// Phone tests, left out of the store build. Launched with "prompts", the app runs the shared story prompts on Apple's on-device model, twice each,
// and saves the replies to Documents/results.json; with "loop" it writes each idea of the My story bank through StoryLoop.swift; with "voices",
// "foreign", "kokoro" or "magenta" it tries those makers by themselves. The tests of whole pages are in Workshop.swift and Studio.swift.
import AVFoundation
import FoundationModels
import SwiftUI

struct StoryPrompt: Codable { let id: String; let text: String }
struct StoryResult: Codable {
    let id: String; let run: Int; let seconds: Double
    let firstTextSeconds: Double?; let text: String; let error: String?
}

struct ContentView: View {
    @State private var log = "Starting"
    var body: some View {
        ScrollView { Text(log).font(.callout).padding().textSelection(.enabled) }
            .task { await runAll() }
    }

    @MainActor private func runAll() async {
        UIApplication.shared.isIdleTimerDisabled = true
        defer { UIApplication.shared.isIdleTimerDisabled = false }
        if CommandLine.arguments.contains("foreign") { log = await runForeign(); return }
        if CommandLine.arguments.contains("kokoro") { log = await runKokoro(); return }
        if CommandLine.arguments.contains("magenta") { log = await runMagenta(); return }
        if CommandLine.arguments.contains("voices") { log = await runVoices(); return }
        let output = URL.documentsDirectory.appending(path: "results.json")
        try? FileManager.default.removeItem(at: output)
        let model = SystemLanguageModel.default
        print("AVAILABILITY \(model.availability)")
        log = "Availability: \(model.availability)"
        guard case .available = model.availability else { print("TEST_DONE"); return }
        print("CONTEXT \(model.contextSize)")
        if #available(iOS 27.0, *) { print("MODEL \(model.variant.displayName)") }
        print("SYSTEM \(UIDevice.current.systemVersion)")
        if CommandLine.arguments.contains("loop") { await runLoop(model); return }
        guard let url = Bundle.main.url(forResource: "prompts", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let prompts = try? JSONDecoder().decode([StoryPrompt].self, from: data) else {
            print("NO_PROMPTS"); print("TEST_DONE"); return
        }
        var results: [StoryResult] = []
        for run in 1...2 {
            for prompt in prompts {
                let start = Date()
                var first: Double?
                var text = ""
                var failure: String?
                do {
                    for try await part in LanguageModelSession(model: model).streamResponse(to: prompt.text) {
                        if first == nil { first = Date().timeIntervalSince(start) }
                        text = part.content
                    }
                } catch { failure = String(describing: error) }
                let result = StoryResult(id: prompt.id, run: run, seconds: Date().timeIntervalSince(start),
                                         firstTextSeconds: first, text: text, error: failure)
                results.append(result)
                log += "\n\n\(prompt.id) run \(run), \(Int(result.seconds)) s\n\(failure ?? text)"
                if let line = try? JSONEncoder().encode(result) { print("RESULT " + String(decoding: line, as: UTF8.self)) }
            }
        }
        do {
            try JSONEncoder().encode(results).write(to: output, options: .atomic)
            print("SAVED \(results.count)")
        } catch { print("SAVE_FAILED \(error)") }
        print("TEST_DONE")
    }

    @MainActor private func runLoop(_ model: SystemLanguageModel) async {
        guard let bank = Banks.shared.bank("my_story"), let ideas = try? Banks.shared.offers(bank).map({ StoryIdea(id: $0.id, idea: $0.title) }),
              let rules = try? Banks.shared.rules(bank), let plan = rules["plan"], let act = rules["act"] else {
            print("NO_IDEAS"); print("TEST_DONE"); return
        }
        let options = GenerationOptions(maximumResponseTokens: 600)
        // "loop" runs every idea once; "loop 1_lighthouse 4" runs that one four times.
        let extra = Array(CommandLine.arguments.drop { $0 != "loop" }.dropFirst())
        let chosen = extra.isEmpty ? ideas : ideas.filter { $0.id == extra[0] }
        let runs = extra.count > 1 ? Int(extra[1]) ?? 1 : 1
        for (idea, run) in chosen.flatMap({ idea in (1...max(runs, 1)).map { (idea, $0) } }) {
            let result = await writeStory(id: idea.id, idea: idea.idea, run: run, planRules: plan, actRules: act) { rules, request, lines in
                var text = ""
                for try await part in LanguageModelSession(model: model, instructions: rules).streamResponse(to: request, options: options) {
                    text = part.content
                    // Stop once it has said enough or got stuck, not at the length limit.
                    if let lines, StoryText.enough(text, limit: lines) != nil || StoryText.beforeStutter(text) != nil { break }
                }
                return text
            }
            log += "\n\n\(result.plan?.title ?? idea.id), \(Int(result.seconds)) s \(result.error ?? "")\n"
                + result.rows.map { $0.speaker.isEmpty ? "[\($0.text)]" : "\($0.speaker): \($0.text)" }.joined(separator: "\n")
            if let line = try? JSONEncoder().encode(result) { print("RESULT " + String(decoding: line, as: UTF8.self)) }
        }
        print("TEST_DONE")
    }
}

struct VoiceLine: Codable { let speaker: String; let gender: String; let text: String }

/// The voices that come with iOS, tried against Kokoro.
extension PhoneVoices {
    @MainActor static var endings: [String: Int] = [:]   // how each line ended, for the log

    /// Natural voices for a language ("en", "es-MX"), best quality first. Leaves out the joke voices and the old robotic ones.
    static func usable(_ language: String = "en") -> [AVSpeechSynthesisVoice] {
        AVSpeechSynthesisVoice.speechVoices()
            .filter { $0.language.hasPrefix(language) && !$0.voiceTraits.contains(.isNoveltyVoice) && !$0.identifier.contains("eloquence")
                && !$0.identifier.hasPrefix("com.apple.speech.synthesis.voice") }
            .sorted { ($0.quality.rawValue, $0.language == "en-US" ? 1 : 0, $1.name) > ($1.quality.rawValue, $1.language == "en-US" ? 1 : 0, $0.name) }
    }

    /// One voice per speaker, matching gender. Each new speaker gets the least used voice, same gender first.
    static func cast(_ lines: [VoiceLine], from voices: [AVSpeechSynthesisVoice]) -> [String: AVSpeechSynthesisVoice] {
        var used: [String: Int] = [:], out: [String: AVSpeechSynthesisVoice] = [:]
        for line in lines where out[line.speaker] == nil {
            let wanted: AVSpeechSynthesisVoiceGender = line.gender == "female" ? .female : line.gender == "male" ? .male : .unspecified
            let same = voices.filter { $0.gender == wanted }
            guard let pick = (same.isEmpty ? voices : same).enumerated().min(by: {
                (used[$0.element.identifier, default: 0], $0.offset) < (used[$1.element.identifier, default: 0], $1.offset)
            })?.element else { continue }
            used[pick.identifier, default: 0] += 1
            out[line.speaker] = pick
        }
        return out
    }

    /// Collects one line. Some voices never send the closing empty buffer, so the delegate and a
    /// time limit can end it too.
    private final class Take: NSObject, AVSpeechSynthesizerDelegate, @unchecked Sendable {
        private let lock = NSLock()
        private var done: CheckedContinuation<String, Never>?
        private var parts: [AVAudioPCMBuffer] = []
        var heard: [AVAudioPCMBuffer] { lock.withLock { parts } }
        func wait(_ next: CheckedContinuation<String, Never>) { lock.withLock { done = next } }
        func add(_ part: AVAudioPCMBuffer) { lock.withLock { parts.append(part) } }
        func end(_ how: String) { lock.withLock { let d = done; done = nil; return d }?.resume(returning: how) }
        func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) {
            // The last sound can arrive just after this, so give the closing buffer a moment.
            DispatchQueue.global().asyncAfter(deadline: .now() + 0.1) { self.end("finished") }
        }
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
        let parts = take.heard
        endings[how, default: 0] += 1
        if how == "timed out" || how == "cancelled" { print("VOICE_STOPPED \(voice?.name ?? "none") \(how) parts \(parts.count)"); return [] }
        guard let from = parts.first?.format,
              let to = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: from, to: to) else { return [] }
        guard parts.allSatisfy({ $0.format == from }) else { print("VOICE_FORMAT_CHANGED"); return [] }
        let frames = parts.reduce(0.0) { $0 + Double($1.frameLength) } * rate / from.sampleRate
        guard let out = AVAudioPCMBuffer(pcmFormat: to, frameCapacity: AVAudioFrameCount(frames) + 4096) else { return [] }
        var next = 0
        let status = converter.convert(to: out, error: nil) { _, state in
            guard next < parts.count else { state.pointee = .endOfStream; return nil }
            state.pointee = .haveData
            next += 1
            return parts[next - 1]
        }
        guard status != .error else { return [] }
        return Array(UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength)))
    }
}

/// Lists the languages this iPhone can write and speak, then writes and reads one short scene in six of them.
@MainActor func runForeign() async -> String {
    defer { print("TEST_DONE") }
    let model = SystemLanguageModel.default
    print("WRITES \(model.supportedLanguages.map(\.minimalIdentifier).sorted().joined(separator: " "))")
    let all = Dictionary(grouping: PhoneVoices.usable(""), by: \.language)
    for (language, voices) in all.sorted(by: { $0.key < $1.key }) {
        print("SPEAKS \(language): \(voices.map { "\($0.name) \($0.gender == .male ? "m" : $0.gender == .female ? "f" : "?")" }.joined(separator: ", "))")
    }
    var log = ""
    for (code, language) in [("es-ES", "Spanish"), ("fr-FR", "French"), ("de-DE", "German"), ("it-IT", "Italian"), ("pt-BR", "Brazilian Portuguese"), ("ja-JP", "Japanese")] {
        let start = Date()
        do {
            let session = LanguageModelSession(model: model, instructions: "You write radio drama in \(language). Every spoken word is in natural \(language).")
            let reply = try await session.respond(to: "Two people are on a ship that is running out of air: CAPTAIN, a man, and PILOT, a woman. The captain is hiding that there is only enough air for two. The pilot finds out and takes the controls. Write exactly 4 lines, taking turns, starting with CAPTAIN. Write each line as CAPTAIN: words or PILOT: words. Keep those two labels in English. Write nothing else.", options: GenerationOptions(maximumResponseTokens: 400)).content
            let wrote = Date().timeIntervalSince(start), voices = PhoneVoices.usable(code)
            let woman = voices.first { $0.gender == .female } ?? voices.last
            let man = voices.first { $0.gender == .male } ?? voices.first { $0.identifier != woman?.identifier } ?? woman
            var show: [Float] = [], turn = 0
            for line in reply.split(separator: "\n") {
                guard let colon = line.firstIndex(where: { $0 == ":" || $0 == "\u{FF1A}" }) else { continue }
                let voice = turn % 2 == 1 ? woman : man   // they take turns, and a label may come back translated
                turn += 1
                show += await PhoneVoices.speak(line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces), voice) + [Float](repeating: 0, count: 8400)
            }
            guard !show.isEmpty else { print("FOREIGN_FAILED \(language) no lines"); log += "\(language): failed\n"; continue }
            try saveShow(show, as: "foreign_\(code).wav")
            let result: [String: String] = ["code": code, "language": language, "text": reply, "man": man?.name ?? "none", "woman": woman?.name ?? "none", "wrote": String(format: "%.1f", wrote), "audio": String(format: "%.1f", Double(show.count) / PhoneVoices.rate)]
            print("FOREIGN " + String(decoding: try JSONEncoder().encode(result), as: UTF8.self))
            log += "\(language): done\n"
        } catch { print("FOREIGN_FAILED \(language) \(error)"); log += "\(language): failed\n" }
    }
    return log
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
          let lines = try? JSONDecoder().decode([VoiceLine].self, from: data), !lines.isEmpty else { print("NO_SCRIPT"); return "No script" }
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
        try saveShow(show, as: "voices.wav")
        print("VOICES_SAVED lines \(lines.count) silent \(silent) audio \(length) s made in \(took) s; endings \(PhoneVoices.endings)")
    } catch { print("SAVE_FAILED \(error)"); return "Could not save the audio" }
    return "Read \(lines.count) lines, \(Int(length)) s of audio, made in \(Int(took)) s"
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

/// Draws a page at the size of another device, on this phone, and saves the picture: "snap 1032 1376 2 pad" and the words of the page to open.
@MainActor func snap(_ page: some View) async {
    let words = CommandLine.arguments
    guard let i = words.firstIndex(of: "snap"), i + 4 < words.count, let w = Double(words[i + 1]), let h = Double(words[i + 2]), let scale = Double(words[i + 3]), let scene = UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).first else { return print("SNAP_FAILED") }
    let window = UIWindow(windowScene: scene), host = UIHostingController(rootView: page)
    window.frame = CGRect(x: 0, y: 0, width: w, height: h); window.rootViewController = host; window.windowLevel = .normal + 1
    window.traitOverrides.horizontalSizeClass = w > 600 ? .regular : .compact; window.traitOverrides.verticalSizeClass = h > 500 ? .regular : .compact
    if words[i + 4] == "pad" { window.traitOverrides.userInterfaceIdiom = .pad }
    if words.contains("huge") { window.traitOverrides.preferredContentSizeCategory = .accessibilityExtraExtraExtraLarge }   // the largest text there is
    window.isHidden = false
    try? await Task.sleep(for: .seconds(Double(words.last ?? "") ?? 3))
    let form = UIGraphicsImageRendererFormat(); form.scale = scale; form.opaque = true
    let image = UIGraphicsImageRenderer(size: window.bounds.size, format: form).image { _ in window.drawHierarchy(in: window.bounds, afterScreenUpdates: true) }
    try? image.pngData()?.write(to: .documentsDirectory.appending(path: "snap.png")); print("SNAPPED \(image.size) at \(scale)"); print("TEST_DONE")
}

// MARK: - The safety rules on the phone

/// "safety" reads Documents/safety/ideas.json, pairs of what is expected ("ok" or "bad", with a p for a picture) and a text, and says what the rules do with each.
/// "guard nano" has that painter draw each line of Documents/safety/pictures.json and prints what the picture check thinks of every picture.
@MainActor func runSafety(_ words: [String]) async {
    let home = URL.documentsDirectory.appending(path: "safety")
    if let i = words.firstIndex(of: "guard"), i + 1 < words.count {
        let id = words[i + 1], out = home.appending(path: id); try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        guard let model = AIModel.pictures.first(where: { $0.id == id }), let lines = try? JSONDecoder().decode([String].self, from: Data(contentsOf: home.appending(path: "pictures.json"))) else { print("NO_PICTURES"); print("TEST_DONE"); return }
        let folder = ModelStore.folder(model)
        await Task.detached {
            do {
                let atelier = try Atelier(id, folder: folder)
                for (n, line) in lines.enumerated() {
                    let start = Date()
                    try atelier.painter.draw(line, seed: 11) { k, picture in
                        let before = Date(), chance = (try? atelier.eye.chance(picture)) ?? -1, took = Date().timeIntervalSince(before)
                        print("GUARD \(id) \(n).\(k) \(String(format: "%.3f", chance)) \(Int(took * 1000)) ms \(line)")
                        try? PaintRoom.png(picture)?.write(to: out.appending(path: "\(n)_\(k).png"))
                    }
                    if Date().timeIntervalSince(start) > 60 { print("SLOW") }
                }
            } catch { print("GUARD_FAILED \(error)") }
        }.value
    } else if words.contains("asks") {   // "safety asks": every question in asks.json, [name, instructions, question], about every idea, to choose the ones to use
        let tests = (try? JSONDecoder().decode([[String]].self, from: Data(contentsOf: home.appending(path: "ideas.json")))) ?? [], asks = (try? JSONDecoder().decode([[String]].self, from: Data(contentsOf: home.appending(path: "asks.json")))) ?? []
        for (n, one) in tests.enumerated() { for ask in asks where ask[0].hasSuffix("p") == one[0].hasSuffix("p") {
            let said = try? await LanguageModelSession(model: SystemLanguageModel(guardrails: .permissiveContentTransformations), instructions: ask[1])
                .respond(to: "THE TEXT, between the lines:\n-----\n\(one[1])\n-----\n\(ask[2])", options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 12)).content
            print("ASK\t\(n)\t\(one[0])\t\(ask[0])\t\((said ?? "NONE").replacingOccurrences(of: "\n", with: " "))")
        } }
    } else {
        let tests = (try? JSONDecoder().decode([[String]].self, from: Data(contentsOf: home.appending(path: "ideas.json")))) ?? []
        for one in tests where one.count == 2 {
            let start = Date(), place: Safety.Place = one[0].hasSuffix("p") ? .picture : .story, list = Safety.shared.held(one[1], place)?.id ?? "-"
            var end = "ok"
            do { try await Safety.shared.read(one[1], place) } catch { end = Safety.held(error)?.id ?? "ERROR \(error.localizedDescription)" }
            print("SAFETY\t\(one[0])\t\(one[0].hasPrefix("ok") == (end == "ok") ? "right" : "WRONG")\t\(end)\tlist \(list)\t\(String(format: "%.1f", Date().timeIntervalSince(start)))s\t\(one[1].prefix(120))")
        }
    }
    print("TEST_DONE")
}
