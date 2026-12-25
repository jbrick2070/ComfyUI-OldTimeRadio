// Runs one whole show: Apple's model writes it, Kokoro voices each act as soon as it is final,
// and every step is published as it really happens so StudioView can put on a show.
import AVFoundation
import FoundationModels
import Observation
import SwiftUI

struct LogLine: Identifiable {
    enum Kind { case script, sound, step, plan, person, fault, booth }
    let id: Int
    var kind: Kind, who: String, text: String
    let born: Date
}

struct Take: Sendable { let samples: [Float]; let sounds: String; let seconds: Double }

/// One line of the finished show and where it sits in the audio.
struct Cue { let who: String, text: String, sounds: String; let start: Double; var end: Double }

/// Kokoro, off the main thread, one line at a time.
actor Booth {
    private var kokoro: Kokoro?
    func open() -> Bool {
        if kokoro == nil { kokoro = Kokoro(folder: Bundle.main.bundleURL.appending(path: "kokoro"), threads: 2) }
        return kokoro != nil
    }
    func record(_ text: String, _ voice: KokoroVoice) -> Take {
        let start = Date()
        guard let made = kokoro?.speak(text, voice), made.rate == PhoneVoices.rate else { return Take(samples: [], sounds: "", seconds: 0) }
        return Take(samples: made.samples, sounds: made.sounds, seconds: Date().timeIntervalSince(start))
    }
}

@MainActor @Observable final class Studio {
    enum Stage { case home, making, ready, failed }
    static let stepNames = ["PLAN", "ACT 1", "ACT 2", "ACT 3", "ENDING"]

    private(set) var stage = Stage.home
    private(set) var log: [LogLine] = []
    private(set) var title = ""
    private(set) var failure = ""
    private(set) var flagged = ""
    private(set) var step = 0
    private(set) var stepPart = 0.0
    private(set) var writing = false
    private(set) var writtenAt = Date.distantFuture   // when the script was done and the voices took over
    private(set) var takes = 0
    private(set) var linesKnown = 0
    private(set) var onMic = ""
    private(set) var micVoice = ""
    private(set) var micText = ""
    private(set) var sounds = ""
    private(set) var wave: [Float] = []
    private(set) var waveAt = Date.distantPast
    private(set) var hitAt = Date.distantPast
    private(set) var hitSize = 1.0
    private(set) var stopping = false
    private var work: Task<Void, Never>?
    private(set) var began = Date.distantPast
    private(set) var ended = Date.distantPast
    private(set) var audioSeconds = 0.0
    private(set) var workSeconds = 0.0
    private(set) var memory = 0
    private(set) var heat = 0
    private(set) var cues: [Cue] = []
    private(set) var show: [Float] = []
    private(set) var strip: [Float] = []   // the loudest point in every 1/20 s of the show so far
    private(set) var playing = false
    private var player: AVAudioPlayer?
    private var nextID = 0
    private var silent = 0
    private let booth = Booth()

    /// Share of the writing that is done: five steps, moved along by lines as they arrive.
    var writeShare: Double { writing ? min(1, (Double(step) + stepPart) / 5) : stage == .home ? 0 : 1 }
    /// Lines that will need a voice: known ones, plus the most that the steps still to come may add.
    var linesExpected: Int {
        guard writing else { return max(linesKnown, 1) }
        let coming = StoryText.parts.indices.filter { $0 + 1 >= step }.reduce(0) { $0 + StoryText.parts[$1].lines }
        return max(linesKnown + coming + (step == 0 ? 2 : 1), 1)
    }
    var voiceShare: Double { Double(takes) / Double(linesExpected) }
    var speed: Double { workSeconds > 0 ? audioSeconds / workSeconds : 0 }
    var playTime: Double { player?.currentTime ?? 0 }

    private func add(_ kind: LogLine.Kind, _ text: String, who: String = "") {
        nextID += 1
        log.append(LogLine(id: nextID, kind: kind, who: who, text: text, born: Date()))
        if log.count > 40 { log.removeFirst(log.count - 40) }
        print("LOG \(String(format: "%.1f", Date().timeIntervalSince(began))) \(kind) \(who): \(text)")
    }
    private func hit(_ size: Double = 1) { hitAt = Date(); hitSize = size }

    /// Hides words that would give the ending away while people watch.
    static func sealed(_ text: String) -> String { String(text.map { $0.isLetter || $0.isNumber ? "█" : $0 }) }

    func home() { stop(); stage = .home; log = [] }

    func start(_ idea: String) { if stage != .making { work = Task { await make(idea) } } }
    func cancel() { stopping = true; work?.cancel() }

    func make(_ idea: String) async {
        guard stage != .making else { return }
        stopping = false
        stop()
        log = []; title = ""; failure = ""; flagged = ""; step = 0; stepPart = 0; takes = 0; linesKnown = 0; silent = 0
        onMic = ""; micText = ""; sounds = ""; wave = []; cues = []; show = []; strip = []; writtenAt = .distantFuture; audioSeconds = 0; workSeconds = 0
        began = Date(); stage = .making; writing = true
        UIApplication.shared.isIdleTimerDisabled = true
        defer { UIApplication.shared.isIdleTimerDisabled = false }
        add(.step, "NEW SHOW")
        hit()
        let model = SystemLanguageModel(guardrails: .permissiveContentTransformations)
        guard case .available = model.availability else { return fail("Apple Intelligence is not ready on this iPhone.") }
        let pulse = Task { while !Task.isCancelled { memory = memoryMB(); heat = ProcessInfo.processInfo.thermalState.rawValue; try? await Task.sleep(for: .seconds(1)) } }
        defer { pulse.cancel() }

        let (jobs, line) = AsyncStream.makeStream(of: (row: ScriptRow, voice: KokoroVoice, hidden: Bool).self)
        let recording = Task { await record(jobs) }
        var cast: [String: KokoroVoice] = [:]
        func send(_ row: ScriptRow, hidden: Bool = false) {
            linesKnown += row.speaker.isEmpty ? 0 : 1
            line.yield((row, cast[row.speaker] ?? .george, hidden))
        }
        let options = GenerationOptions(maximumResponseTokens: 600)
        let result = await writeStory(id: "show", idea: idea, run: 1, tell: { event in
            switch event {
            case .step(let n, let name):
                step = n; stepPart = 0
                add(.step, n == 0 ? "PLANNING THE STORY" : n == 4 ? "WRITING THE ENDING. SEALED." : "WRITING \(name.uppercased())")
                hit()
            case .planned(let plan):
                title = plan.title
                cast = KokoroVoice.cast(plan.cast)
                add(.step, plan.title.uppercased())
                for member in plan.cast { add(.person, "VOICED BY \(cast[member.name]?.name.uppercased() ?? "")", who: member.name) }
                send(ScriptRow(speaker: "ANNOUNCER", text: "Tonight's story: \(plan.title). \(plan.logline)"))
            case .redo(let name, let fault):
                add(.fault, "\(name.uppercased()) REJECTED. \(fault.split(separator: ".").first.map(String.init) ?? fault). REWRITING.")
                stepPart = 0; hit()
            case .kept(let part, let rows):
                rows.forEach { send($0, hidden: part == 3) }
                if part == 3 { add(.step, "SCRIPT DONE") ; hit() }
            }
        }) { rules, request, lines in
            var text = "", seen = 0
            for try await part in LanguageModelSession(model: model, instructions: rules).streamResponse(to: request, options: options) {
                try Task.checkCancellation()
                text = part.content
                seen = typed(text, after: seen, limit: lines)
                if let lines, StoryText.enough(text, limit: lines) != nil || StoryText.beforeStutter(text) != nil { break }
            }
            _ = typed(text + "\n", after: seen, limit: lines)
            return text
        }
        if Task.isCancelled {
            recording.cancel(); line.finish(); await recording.value
            writing = false
            return home()
        }
        writing = false; writtenAt = Date()
        flagged = result.error ?? ""
        if result.rows.isEmpty {
            recording.cancel(); line.finish(); await recording.value
            return fail("The writer got stuck. \(result.error ?? "")")
        }
        if !flagged.isEmpty { add(.fault, "FLAGGED: \(flagged)") }
        send(ScriptRow(speaker: "ANNOUNCER", text: "You have been listening to \(result.plan?.title ?? "our story"). Good night."))
        line.finish()
        await withTaskCancellationHandler { await recording.value } onCancel: { recording.cancel() }
        if Task.isCancelled { return home() }
        ended = Date()
        guard !cues.isEmpty else { return fail("Kokoro could not read the script.") }
        do { try saveShow(show, as: "show.wav") } catch { return fail("Could not save the show. \(error.localizedDescription)") }
        onMic = ""; micText = ""
        add(.step, "SHOW READY")
        hit()
        stage = .ready
        print("SHOW_READY \(title): \(takes) takes, \(silent) silent, \(audioSeconds) s of voices, show \(Double(show.count) / PhoneVoices.rate) s, made in \(ended.timeIntervalSince(began)) s, voice work \(workSeconds) s, memory \(memory) MB, heat \(heat), flagged '\(flagged)'")
    }

    private func fail(_ why: String) { failure = why; writing = false; stage = .failed; add(.fault, why); hit(); print("SHOW_FAILED \(why)") }

    /// Shows the writer's words as they arrive: whole lines land in the log, the last one types itself out.
    private func typed(_ text: String, after seen: Int, limit: Int?) -> Int {
        let parts = text.split(separator: "\n", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
        let live = parts.last ?? ""
        let whole = parts.dropLast().filter { !$0.isEmpty }
        for (i, raw) in whole.enumerated() where i >= seen {
            let line = described(raw, planning: limit == nil)
            if i == seen, let last = log.last, last.id == liveID { log[log.count - 1].text = line.text; log[log.count - 1].who = line.who; log[log.count - 1].kind = line.kind }
            else { add(line.kind, line.text, who: line.who) }
            liveID = -1
        }
        if !live.isEmpty, limit != nil || live.contains(":") {   // a plan line means nothing until its label is whole
            let line = described(live, planning: limit == nil)
            if let last = log.last, last.id == liveID { log[log.count - 1].text = line.text; log[log.count - 1].who = line.who; log[log.count - 1].kind = line.kind }
            else { nextID += 1; liveID = nextID; log.append(LogLine(id: nextID, kind: line.kind, who: line.who, text: line.text, born: Date())) }
        }
        stepPart = min(0.98, Double(whole.count) / Double(limit ?? 18))
        return max(seen, whole.count)
    }
    private var liveID = -1

    private func described(_ raw: String, planning: Bool) -> (kind: LogLine.Kind, who: String, text: String) {
        let clean = raw.replacingOccurrences(of: "*", with: "")
        let colon = clean.firstIndex(of: ":")
        let who = colon.map { clean[..<$0].trimmingCharacters(in: .whitespaces).uppercased() } ?? ""
        let words = colon.map { clean[clean.index(after: $0)...].trimmingCharacters(in: .whitespaces) } ?? clean
        if planning {
            if who.hasPrefix("PERSON") {
                let parts = words.split(separator: "|").map { $0.trimmingCharacters(in: .whitespaces) }
                return (.person, parts.first?.uppercased() ?? "", parts.count > 2 ? parts[2] : "")
            }
            let secret = ["SECRET", "PROOF", "ENDING", "ACT 3"].contains { who.hasPrefix($0) }
            return (.plan, secret ? who + ", SEALED" : who, secret ? Self.sealed(words) : words)
        }
        if clean.hasPrefix("[") || who.hasPrefix("SOUND") { return (.sound, "", clean) }
        return (.script, who, step == 4 ? Self.sealed(words) : words)
    }

    private func record(_ jobs: AsyncStream<(row: ScriptRow, voice: KokoroVoice, hidden: Bool)>) async {
        let start = Date()
        guard await booth.open() else { add(.fault, "KOKORO DID NOT LOAD"); return }
        add(.booth, String(format: "WARMED UP IN %.1f SECONDS", Date().timeIntervalSince(start)), who: "VOICE BOOTH")
        for await job in jobs where !Task.isCancelled {
            let at = Double(show.count) / PhoneVoices.rate
            guard !job.row.speaker.isEmpty else {
                extend([Float](repeating: 0, count: Int(PhoneVoices.rate * 0.9)))
                cues.append(Cue(who: "", text: job.row.text, sounds: "", start: at, end: at + 0.9))
                continue
            }
            onMic = job.row.speaker; micVoice = job.voice.name; micText = job.hidden ? Self.sealed(job.row.text) : job.row.text
            let take = await booth.record(job.row.text, job.voice)
            takes += 1
            if take.samples.isEmpty { silent += 1; add(.fault, "NO SOUND ON TAKE \(takes)"); continue }
            let length = Double(take.samples.count) / PhoneVoices.rate
            audioSeconds += length; workSeconds += take.seconds
            extend(take.samples + [Float](repeating: 0, count: Int(PhoneVoices.rate * 0.35)))
            cues.append(Cue(who: job.row.speaker, text: job.row.text, sounds: take.sounds, start: at, end: at + length))
            wave = Self.outline(take.samples); waveAt = Date(); sounds = job.hidden ? "" : take.sounds
            if !writing {   // the script was already shown while it was written, so log the take, not the words
                add(.booth, String(format: "TAKE %d ✓ %.1f SECONDS", takes, length), who: job.row.speaker)
                hit(0.35)
            }
        }
    }

    private func extend(_ samples: [Float]) {
        show += samples
        let size = Int(PhoneVoices.rate / 20)
        while (strip.count + 1) * size <= show.count { strip.append(show[(strip.count * size)..<((strip.count + 1) * size)].reduce(0) { max($0, abs($1)) }) }
    }

    /// The shape of a recording in 160 steps, loudest point in each.
    static func outline(_ samples: [Float]) -> [Float] {
        let size = max(1, samples.count / 160)
        return stride(from: 0, to: samples.count - size + 1, by: size).map { i in samples[i..<(i + size)].reduce(0) { max($0, abs($1)) } }
    }

    func play() {
        do {
            try AVAudioSession.sharedInstance().setCategory(.playback)
            try AVAudioSession.sharedInstance().setActive(true)
            if player == nil { player = try AVAudioPlayer(contentsOf: URL.documentsDirectory.appending(path: "show.wav")) }
            playing = player?.play() ?? false
            if !playing { failure = "The show would not play." }
        } catch { failure = "The show would not play. \(error.localizedDescription)" }
    }
    func seek(_ time: Double) { player?.currentTime = time }
    var length: Double { Double(show.count) / PhoneVoices.rate }
    /// How loud the show is right now, 0 to about 1.
    var level: Double { let i = Int(playTime * 20); return playing && strip.indices.contains(i) ? Double(strip[i]) : 0 }
    func pause() { player?.pause(); playing = false }
    private func stop() { player?.stop(); player = nil; playing = false; failure = "" }
    func noticeEnd() { if playing, let player, !player.isPlaying { playing = false; player.currentTime = 0 } }
    func cue(at time: Double) -> Cue? { cues.last { $0.start <= time } }
    func soundNow(at time: Double, count: Int) -> [Float] {
        let first = Int(time * PhoneVoices.rate)
        guard first >= 0, first < show.count else { return [] }
        return (0..<count).map { let i = first + $0 * 6; return i < show.count ? show[i] : 0 }
    }
}
