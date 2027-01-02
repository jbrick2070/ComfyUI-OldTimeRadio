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

struct Take: Sendable { let samples: [Float], sounds: String, seconds: Double, missed: Bool }   // missed: some of the words, or all of them, could not be spoken

/// Whether Apple's writer can work here, in words when it cannot.
enum Pen {
    static var why: String? {
        let rest = " The classics and your own scripts work without it."
        return switch SystemLanguageModel.default.availability {
        case .available: nil
        case .unavailable(.deviceNotEligible): "New stories need Apple Intelligence, which this device does not have." + rest
        case .unavailable(.appleIntelligenceNotEnabled): "New stories need Apple Intelligence. Turn it on in Settings, under Apple Intelligence & Siri." + rest
        case .unavailable(.modelNotReady): "Apple Intelligence is still getting ready. Try again in a while." + rest
        case .unavailable: "Apple Intelligence is not ready on this device." + rest
        }
    }
}

/// Kokoro, off the main thread, one line at a time.
actor Booth {
    private var kokoro: Kokoro?
    func open() -> Bool {
        if kokoro == nil { kokoro = Kokoro(folder: Bundle.main.bundleURL.appending(path: "kokoro"), threads: 2) }
        return kokoro != nil
    }
    /// Lets the voices out of memory, so the pictures have room. The next show opens them again.
    func close() { kokoro = nil }
    /// One line. A long speech is read a piece at a time, because Kokoro loses its place after about 500 sounds.
    func record(_ text: String, _ voice: KokoroVoice) -> Take {
        let start = Date()
        var samples: [Float] = [], sounds: [String] = [], missed = false
        func say(_ piece: String) -> Bool {
            guard let made = kokoro?.speak(piece, voice), made.rate == PhoneVoices.rate, made.samples.contains(where: { abs($0) > 0.003 }) else { return false }
            samples += (samples.isEmpty ? [] : [Float](repeating: 0, count: Int(PhoneVoices.rate * 0.2))) + made.samples
            sounds.append(made.sounds)
            return true
        }
        for piece in text.count > 300 ? Reading.pieces(text, limit: 280) : [text] where !say(piece) {
            for part in Reading.pieces(piece, limit: 90) where !say(part) { missed = true }   // once more, in shorter pieces; what is said is kept
        }
        return Take(samples: samples, sounds: sounds.joined(separator: " "), seconds: Date().timeIntervalSince(start), missed: missed)
    }
}

/// The AI band, off the main thread, one show at a time. It leaves memory again when it has finished playing.
actor Bandstand {
    static let folder = Bundle.main.bundleURL.appending(path: "music")
    static let ready = FileManager.default.fileExists(atPath: folder.appending(path: "band.bin").path)

    func play(_ style: Score.Style, title: String, scenes: Int, share: @escaping @Sendable (Double) -> Void) throws -> [Part: Clip] {
        guard let seat = style.seat, let book = Band.Book(Self.folder.appending(path: "band.bin")) else { throw Magenta.Trouble.missing("band.bin") }
        var dice = Score.Dice(title)
        let band = Band(book: book, style: seat, tune: Score.Player(style: style, dice: &dice))
        let engine = try Magenta(folder: Self.folder), parts = Band.parts(scenes: scenes), all = parts.reduce(0) { $0 + $1.seconds }
        var clips: [Part: Clip] = [:], done = 0.0
        for (i, part) in parts.enumerated() {
            while Heat.critical { try Task.checkCancellation(); Thread.sleep(forTimeInterval: 1) }   // this thread is the band's own
            try Task.checkCancellation()
            let before = done
            clips[part.part] = try autoreleasepool { try band.play(part.part, seconds: part.seconds, seed: dice.next() &+ UInt64(i), on: engine) { share((before + $0 * part.seconds) / all) } }
            done += part.seconds
        }
        return clips
    }
}

/// One line for the booth. Music counts acts: 0 opens the show, 1 to 4 are its scenes, 5 closes it.
struct Job: Sendable { let row: ScriptRow, voice: KokoroVoice, act: Int, hidden: Bool }

@MainActor @Observable final class Studio {
    enum Stage { case home, making, ready, failed }
    private(set) var steps: [WriteStep] = []   // what the writer said it would do
    private(set) var script: Script?           // the show on the desk; its scenes fill up as they are written

    private(set) var stage = Stage.home
    private(set) var log: [LogLine] = []
    private(set) var title = ""
    private(set) var failure = ""
    private(set) var unkept = ""   // why this show is not on the shelf; stays up until it is, or a new show starts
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
    private var voiceCues: [Cue] = []      // the show before music: every mix starts again from these
    private var voices: [Float] = []
    private(set) var music = Score.Style.none
    /// What the music menu offers. The code organ joins in only when it had to stand in for the band.
    var styles: [Score.Style] { Bandstand.ready ? Score.Style.band + (music == .organ || stoodIn ? [.organ] : []) + [.none] : [.organ, .piano, .none] }
    private var stoodIn = false
    private(set) var bandShare = 0.0                        // how much of the music is made
    private(set) var learning: Score.Style?                 // the music being made for a finished show
    private var played: [Score.Style: [Part: Clip]] = [:]   // music already made for this show
    private var bandWork: Task<Void, Never>?
    private var rehearsal = 0
    private let band = Bandstand()
    private(set) var mixing = false
    private(set) var strip: [Float] = []   // the loudest point in every 1/20 s of the show so far
    private(set) var playing = false
    private var player: AVAudioPlayer?
    private var nextID = 0
    private var silent = 0
    private let booth = Booth()
    private var starting = false
    private var sheet = SoundSheet()       // what the makers did, kept with the show
    private(set) var shelfID = UUID()           // one place on the shelf per show, whatever its music
    var onStage = true                     // false while another page is open, so nothing starts playing behind it

    /// Whether what is being written now stays hidden from people watching.
    private var hiding: Bool { steps.indices.contains(step) && steps[step].sealed }
    private var planning: Bool { steps.indices.contains(step) && steps[step].lines == 0 }
    /// Share of the writing that is done: its steps, moved along by lines as they arrive.
    var writeShare: Double { writing ? min(1, (Double(step) + stepPart) / Double(max(1, steps.count))) : stage == .home ? 0 : 1 }
    /// Lines that will need a voice: known ones, plus the most that the steps still to come may add.
    var linesExpected: Int {
        guard writing else { return max(linesKnown, 1) }
        return max(linesKnown + steps.dropFirst(step).reduce(0) { $0 + $1.lines } + (script == nil ? 2 : 1), 1)   // and the announcer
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

    func home() { guard !mixing else { return }; stopBand(); stop(); stage = .home; log = []; played = [:]; show = []; voices = [] }

    /// A story the AI finished whose recording was cut short, by a crash or by closing the app. It can still be performed.
    struct Draft: Codable, Identifiable { var id = UUID(); let script: Script, flag: String }
    private static let draftFile = URL.applicationSupportDirectory.appending(path: "drafts.json")
    private(set) var drafts: [Draft] = (try? Data(contentsOf: draftFile)).flatMap { try? JSONDecoder().decode([Draft].self, from: $0) }?.filter { draft in Banks.shared.bank(draft.script.bank).map(Banks.shared.famous) == true || Safety.shared.held(draft.script.words) == nil } ?? []
    private(set) var heldBack = false   // the safety rules stopped this one, so the same request is not worth another try
    @ObservationIgnored private var mine: UUID?   // the draft of the show being made now
    private func saveDrafts() {
        guard !drafts.isEmpty else { try? FileManager.default.removeItem(at: Self.draftFile); return }
        try? FileManager.default.createDirectory(at: .applicationSupportDirectory, withIntermediateDirectories: true)
        do { try JSONEncoder().encode(drafts).write(to: Self.draftFile, options: .atomic) } catch { print("DRAFT_NOT_KEPT \(error)") }
    }
    private func forget(_ id: UUID?) { if let id { drafts.removeAll { $0.id == id }; saveDrafts() } }
    func dropDraft(_ draft: Draft) { if stage != .making { forget(draft.id) } }
    /// Performs a story that was cut short.
    func finishDraft(_ draft: Draft) {
        guard let bank = Banks.shared.bank(draft.script.bank) ?? Banks.shared.all.first(where: \.writer.usesAI), stage != .making, !starting else { return }
        starting = true
        work = Task { await make(bank, "", again: draft) }
    }
    /// Tells a written story the way its writer did, scene by scene.
    private static func retell(_ script: Script, _ tell: (StoryEvent) -> Void) {
        tell(.steps(script.scenes.indices.map { WriteStep(name: "SCENE \($0 + 1)", lines: script.scenes[$0].rows.count + 1, sealed: $0 == script.scenes.count - 1) }))
        var header = script
        for n in header.scenes.indices { header.scenes[n].rows = [] }
        tell(.opened(header))
        for n in script.scenes.indices { tell(.step(n)); tell(.kept(n, script.scenes[n].rows)) }
    }
    /// The show on the desk was deleted from the shelf, so it goes from here too.
    func forget(_ kept: Set<UUID>) { if stage == .ready, unkept.isEmpty, !mixing, !kept.contains(shelfID) { home() } }

    /// Makes a show from a bank and what was chosen in it: an offer's id, or typed words.
    func start(_ bank: Bank, _ choice: String) {
        guard stage != .making, !starting else { return }
        starting = true; asked = (bank, choice)
        work = Task { await make(bank, choice) }
    }
    @ObservationIgnored private var asked: (bank: Bank, choice: String)?
    /// The same request once more, after it went wrong. A written story is only performed again.
    func again() { if let written = drafts.first(where: { $0.id == mine }) { finishDraft(written) } else if let asked { start(asked.bank, asked.choice) } else { home() } }

    #if BENCH
    /// For tests: "studio my_story 4_continue" starts that idea by itself ("studio surprise" takes the first card),
    /// "play" also plays it, and "stop 5" presses Stop after 5 seconds.
    func test() async {
        let extra = Array(Trial.words.drop { $0 != "studio" }.dropFirst())
        if extra.first == "mine" {   // adds a script bank the way the Add your own page does, performs it, and takes it away again
            // A test cut short leaves its script behind. Only a script with this test's own nonsense in it is taken away.
            for home in (try? FileManager.default.contentsOfDirectory(at: OwnBanks.folder, includingPropertiesForKeys: nil)) ?? [] where (try? String(contentsOf: home.appending(path: "stories.json"), encoding: .utf8)).map({ text in ["The Last Train", "a purple idea", "Ω Ω Ω"].allSatisfy { text.contains($0) } }) == true { try? OwnBanks.delete(home.lastPathComponent); print("SWEPT \(home.lastPathComponent)") }
            Banks.reload()
            if extra.contains("sweep") { print("TEST_DONE"); return }
            do {
                let id = try OwnBanks.add(script: OwnBanks.story(title: "The Last Train", author: "", text: "SCENE: A train station at night\nMARA: Is this the last train?\n[SOUND: train whistle]\nFINN: It left an hour ago. You will have to wait for morning.\nMARA: Then I will wait. I have waited longer for less.\n[SOUND: a purple idea]\n[SOUND: soft clunk]\nFINN: Ω Ω Ω\nSCENE: The same platform at dawn\nFINN: Good morning. You kept your word.\nMARA: And here comes the train."))
                Banks.reload()
                if let bank = Banks.shared.bank(id) { await make(bank, "mine") } else { print("OWN_BANK_MISSING \(Banks.shared.faults)") }
                try OwnBanks.delete(id); Banks.reload()
                print("OWN_BANK gone \(Banks.shared.bank(id) == nil), origin none \(script?.origin == nil)")
                if stage == .ready { let show = shelfID; try? await Task.sleep(for: .seconds(8)); Shelf.shared.delete(show); print("SHOW gone \(!Shelf.shared.items.contains { $0.id == show })") }   // time for a look, then its show goes too
            } catch { print("OWN_BANK_FAILED \(error)") }
            print("TEST_DONE"); return
        }
        if extra.first == "shots" {   // plans the shots of every show on the shelf, old ones too
            print("LOOKS ready \(Looks.shared.all.map(\.id)), left out \(Looks.shared.faults)")
            for item in Shelf.shared.items where item.kind == .radio {
                guard let sheet = Shelf.shared.direct(item.id), let reel = Shelf.shared.reel(item.id) else { print("NO_SHOTS \(item.title)"); continue }
                print("PLAN '\(item.title)' script \(item.script != nil), \(sheet.fault.isEmpty ? "whole" : "FAULT: \(sheet.fault)"), \(sheet.shots.map { "\($0.kind.rawValue)\($0.last - $0.first + 1)" }.joined(separator: " "))")
                print("REEL \(reel.fault ?? "whole"), \(reel.captions.count) captions, credits \(reel.credits.map { "\($0.job): \($0.name)" }), file '\(Delivery.name(item.title))'")
            }
            print("TEST_DONE"); return
        }
        guard let id = extra.first, let bank = Banks.shared.bank(id), await (extra.contains("live") ? Banks.shared.refresh(bank) : true), let offers = try? Banks.shared.offers(bank),
              let choice = extra.firstIndex(of: "say").flatMap({ $0 + 1 < extra.count ? extra[$0 + 1] : nil }) ?? (offers.first { extra.contains($0.id) } ?? offers.first)?.id else { return }   // "studio my_story say <idea>"
        if let i = extra.firstIndex(of: "stop"), i + 1 < extra.count, let wait = Double(extra[i + 1]) {
            start(bank, choice)
            try? await Task.sleep(for: .seconds(wait))
            cancel()
            let pressed = Date()
            while stage == .making { try? await Task.sleep(for: .milliseconds(50)) }
            print("STOPPED in \(Date().timeIntervalSince(pressed)) s, now \(stage)"); print("TEST_DONE")
            return
        }
        await make(bank, choice)
        if let style = Score.Style.allCases.first(where: { extra.contains($0.rawValue) }) { change(to: style); while mixing || learning != nil { try? await Task.sleep(for: .milliseconds(50)) } }
        if extra.contains("play"), stage == .ready { play() }
        print("TEST_DONE")
    }
    #endif
    func cancel() { stopping = true; work?.cancel() }

    func make(_ bank: Bank, _ choice: String, again: Draft? = nil) async {
        starting = false
        guard stage != .making else { return }
        clearDesk(); mine = again?.id
        began = Date(); stage = .making; writing = true
        Awake.begin()
        defer { Awake.end() }
        add(.step, "NEW SHOW")
        hit()
        // Apple's guardrails for writing stop most murder mysteries, so the writer has the ones meant for creative text, and Safety reads all that goes in and comes out.
        let model = SystemLanguageModel(guardrails: .permissiveContentTransformations)
        let ai = bank.writer.usesAI && again == nil
        if ai, let why = Pen.why { return fail(why) }
        let pulse = Task { while !Task.isCancelled { memory = memoryMB(); heat = ProcessInfo.processInfo.thermalState.rawValue; try? await Task.sleep(for: .seconds(1)) } }
        defer { pulse.cancel() }

        let (jobs, line) = AsyncStream.makeStream(of: Job.self)
        let recording = Task { await record(jobs) }
        var cast: [String: KokoroVoice] = [:], playing: Task<Bool, Never>?
        defer { playing?.cancel() }
        func send(_ row: ScriptRow, act: Int, hidden: Bool = false) {   // act: 0 to open, then each scene, 5 to close
            linesKnown += row.speaker.isEmpty ? 0 : 1
            line.yield(Job(row: row, voice: cast[row.speaker] ?? .george, act: act, hidden: hidden))
        }
        var watching = true   // the painter's notes are not part of the performance
        let room = WriterRoom(banks: .shared) { rules, request, lines in
            var text = ""
            let options = GenerationOptions(maximumResponseTokens: 900)
            for try await part in LanguageModelSession(model: model, instructions: rules).streamResponse(to: request, options: options) {
                try Task.checkCancellation()
                text = part.content
                if watching { self.stepPart = min(0.98, Double(text.count { $0 == "\n" }) / Double(lines ?? 18)) }   // how far it is; the words wait until they are checked
                if let lines, StoryText.enough(text, limit: lines) != nil || StoryText.beforeStutter(text) != nil { break }
            }
            try await Safety.shared.read(text)
            if watching { await self.type(text, limit: lines) }
            return text
        }
        do {
            if let again, !Banks.shared.famous(bank) { try await Safety.shared.read(again.script.words) }   // it may be older than the rules
            let hear: (StoryEvent) -> Void = { [self] event in
                switch event {
                case .steps(let all): steps = all
                case .step(let n):
                    step = n; stepPart = 0; liveID = -1
                    if ai || n == 0 { add(.step, again != nil ? "PICKING UP WHERE IT STOPPED" : !ai ? "WORD FOR WORD" : planning ? "PLANNING THE STORY" : hiding ? "WRITING THE \(steps[n].name). SEALED." : "WRITING \(steps[n].name)") }
                    hit()
                case .opened(let header):
                    script = header; title = header.title
                    people = header.cast.map { $0.name.uppercased() } + [Script.announcer]
                    cast = KokoroVoice.cast(header.cast)
                    sheet.voices = cast.mapValues(\.name)
                    add(.step, title.uppercased())
                    music = !Bandstand.ready ? .organ : Score.Style(rawValue: header.music) ?? Score.Style.suits(([title, header.logline] + header.scenes.map(\.place)).joined(separator: " "))
                    // The band starts now, so it is about done when the voices are.
                    let tune = music
                    if tune.seat != nil { add(.booth, "TUNING UP: \(tune.rawValue.uppercased())", who: "THE BAND"); playing = Task { await rehearse(tune) } }
                    for member in header.cast { add(.person, "VOICED BY \(cast[member.name]?.name.uppercased() ?? "")", who: member.name) }
                    send(ScriptRow(speaker: Script.announcer, text: header.opening), act: 0)
                case .redo(let n, let fault):
                    let why = hiding ? "" : " \(fault.split(separator: ".").first.map(String.init) ?? fault)."   // the ending's fault would give it away
                    add(.fault, "\(steps[n].name) REJECTED.\(why) REWRITING.")
                    liveID = -1
                    stepPart = 0; hit()
                case .kept(let n, let rows): rows.forEach { send($0, act: n + 1, hidden: hiding) }
                }
            }
            if let again { Self.retell(again.script, hear); script = again.script; flagged = again.flag }
            else { (script, flagged) = try await room.write(bank, Banks.shared.material(bank, choice), tell: hear) }
            sheet.note = flagged
        } catch {
            recording.cancel(); line.finish(); await recording.value
            writing = false
            if let held = Safety.held(error) {   // nothing of it stays, on the screen or on the phone
                forget(again?.id); log = []; script = nil; title = ""; people = []; show = []; cues = []; onMic = ""; micText = ""; heldBack = true; Stopped.note(held.words)
                return Task.isCancelled ? home() : fail(held.words)
            }
            return Task.isCancelled ? home() : fail((error as? Banks.Trouble).map(\.words) ?? "The writer got stuck. \(error.localizedDescription)")
        }
        if Task.isCancelled {
            recording.cancel(); line.finish(); await recording.value
            writing = false
            return home()
        }
        writing = false; writtenAt = Date(); watching = false
        add(.step, "SCRIPT DONE"); hit()
        if ai, let script { let new = Draft(script: script, flag: flagged); drafts.append(new); mine = new.id; saveDrafts() }   // written work outlives a crash while the voices record
        if !flagged.isEmpty { add(.fault, "NOT PERFECT. KEEPING THE BEST TRY.") }
        send(ScriptRow(speaker: Script.announcer, text: script!.closing), act: 5)
        let painting = Task { [script] in await room.paint(script!) }   // how it all looks, while the voices work
        defer { painting.cancel() }
        line.finish()
        await withTaskCancellationHandler { await recording.value } onCancel: { recording.cancel() }
        if Task.isCancelled { if again == nil { forget(mine) }; return home() }
        var good = true
        if let playing {
            if bandShare < 1 { onMic = ""; micText = ""; add(.step, "THE BAND IS PLAYING") }
            good = await withTaskCancellationHandler { await playing.value } onCancel: { playing.cancel() }
        }
        if Task.isCancelled { if again == nil { forget(mine) }; return home() }
        if !good { add(.fault, "THE BAND DID NOT SHOW. USING THE ORGAN."); music = .organ; stoodIn = true }
        ended = Date()
        guard takes > silent else { return fail("Kokoro could not read the script.") }
        script = await withTaskCancellationHandler { await painting.value } onCancel: { painting.cancel() }
        if Task.isCancelled { if again == nil { forget(mine) }; return home() }
        onMic = ""; micText = ""
        add(.step, "SCORING THE SHOW")
        hit()
        voices = show; voiceCues = cues
        #if BENCH
        try? JSONEncoder().encode(cues).write(to: .documentsDirectory.appending(path: "show.json"))
        #endif
        try? saveShow(show, as: "voices.wav")
        if let why = await mix() { return fail(why) }
        if Task.isCancelled { if again == nil { forget(mine) }; return home() }
        ended = Date()
        add(.step, "SHOW READY")
        hit()
        stage = .ready
        keep()
        print("SHOW_READY \(title): \(takes) takes, \(silent) silent, \(audioSeconds) s of voices, show \(Double(show.count) / PhoneVoices.rate) s, made in \(ended.timeIntervalSince(began)) s, voice work \(workSeconds) s, memory \(memoryMB()) MB, most \(memoryMB(peak: true)) MB, heat \(heat), flagged '\(flagged)'")
    }

    /// Puts the finished show on the shelf, in the place it already has if it was there.
    private func keep() {
        if let script { sheet.fault = Ledger.fault(script, cues, sheet, seconds: length) ?? "" }
        print("LEDGER \(sheet.fault.isEmpty ? "whole" : "FAULT: \(sheet.fault)"): \(cues.count) rows, voices \(sheet.voices), music \(sheet.music), rooms \(sheet.rooms), sounds \(cues.compactMap(\.effect)), missed \(cues.filter { $0.missed == true }.count), note '\(sheet.note)'")
        let kept = Shelf.shared.keep(ShelfItem(id: shelfID, kind: .radio, title: title, seconds: length, made: began, cues: cues, script: script, sheet: sheet),
                                     sound: .desk.appending(path: "show.wav"), voices: .desk.appending(path: "voices.wav"))
        unkept = kept ? "" : Shelf.shared.trouble
        if kept { Shelf.shared.direct(shelfID); let id = shelfID; Task { await Shelf.shared.stage(id); await Shelf.shared.makePoster(id) }; forget(mine); mine = nil }
    }

    private func clearDesk() {
        heldBack = false; Stopped.clear()
        stop(); stopBand(); stopping = false; shelfID = UUID(); failure = ""; unkept = ""
        // the writing
        log = []; title = ""; flagged = ""; step = 0; stepPart = 0; steps = []; script = nil; people = []; liveID = -1; writtenAt = .distantFuture
        // the voices
        takes = 0; linesKnown = 0; silent = 0; onMic = ""; micText = ""; sounds = ""; wave = []; strip = []; audioSeconds = 0; workSeconds = 0
        // the sound
        cues = []; show = []; voices = []; voiceCues = []; sheet = SoundSheet(); played = [:]; bandShare = 0; stoodIn = false
    }

    private func fail(_ why: String) { failure = why; writing = false; ended = Date(); stage = .failed; add(.fault, why); hit(); print("SHOW_FAILED \(why)") }

    /// The writer's words, once they are checked, as if they were being typed.
    private func type(_ text: String, limit: Int?) async {
        var seen = 0, at = text.startIndex
        while at < text.endIndex, !Task.isCancelled {
            at = text.index(at, offsetBy: 24, limitedBy: text.endIndex) ?? text.endIndex
            seen = typed(String(text[..<at]), after: seen, limit: limit)
            try? await Task.sleep(for: .milliseconds(16))
        }
        _ = typed(text + "\n", after: seen, limit: limit)
    }

    /// Shows the writer's words as they arrive: whole lines land in the log, the last one types itself out.
    private func typed(_ text: String, after seen: Int, limit: Int?) -> Int {
        let parts = text.split(separator: "\n", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
        let live = parts.last ?? ""
        let whole = parts.dropLast().filter { !$0.isEmpty }
        for (i, raw) in whole.enumerated() where i >= seen {
            let line = described(raw, planning: planning)
            if i == seen, let at = log.lastIndex(where: { $0.id == liveID }) { log[at].text = line.text; log[at].who = line.who; log[at].kind = line.kind }
            else { add(line.kind, line.text, who: line.who) }
            liveID = -1
        }
        if !live.isEmpty, !planning || live.contains(":") {   // a plan line means nothing until its label is whole
            let line = described(live, planning: planning)
            if let at = log.lastIndex(where: { $0.id == liveID }) { log[at].text = line.text; log[at].who = line.who; log[at].kind = line.kind }
            else { nextID += 1; liveID = nextID; log.append(LogLine(id: nextID, kind: line.kind, who: line.who, text: line.text, born: Date())) }
        }
        stepPart = min(0.98, Double(whole.count) / Double(limit ?? 18))
        return max(seen, whole.count)
    }
    private var liveID = -1
    private var people: [String] = []

    private func described(_ raw: String, planning: Bool) -> (kind: LogLine.Kind, who: String, text: String) {
        let clean = raw.replacingOccurrences(of: "*", with: "").trimmingCharacters(in: CharacterSet(charactersIn: " -#\t"))
        let colon = clean.firstIndex(of: ":")
        let who = colon.map { clean[..<$0].trimmingCharacters(in: .whitespaces).uppercased() } ?? ""
        let words = colon.map { clean[clean.index(after: $0)...].trimmingCharacters(in: .whitespaces) } ?? clean
        if planning {
            if who.hasPrefix("PERSON") {
                let parts = words.split(separator: "|").map { $0.trimmingCharacters(in: .whitespaces) }
                return (.person, parts.first?.uppercased() ?? "", parts.count > 2 ? parts[2] : "")
            }
            let secret = ["", "SECRET", "PROOF", "ENDING", "ACT 3"].contains { $0.isEmpty ? who.isEmpty : who.hasPrefix($0) }   // no label may be the secret running on
            return (.plan, who.isEmpty ? "SEALED" : secret ? who + ", SEALED" : who, secret ? Self.sealed(words) : words)
        }
        if clean.hasPrefix("[") || who.hasPrefix("SOUND") { return (.sound, "", hiding ? Self.sealed(clean) : clean) }
        if hiding, !people.contains(who) { return (.script, "", Self.sealed(clean)) }
        return (.script, who, hiding ? Self.sealed(words) : words)
    }

    private func record(_ jobs: AsyncStream<Job>) async {
        let start = Date()
        guard await booth.open() else { add(.fault, "KOKORO DID NOT LOAD"); return }
        add(.booth, String(format: "WARMED UP IN %.1f SECONDS", Date().timeIntervalSince(start)), who: "VOICE BOOTH")
        for await job in jobs where !Task.isCancelled {
            if Heat.critical { onMic = ""; micText = ""; add(.booth, "TOO HOT. RESTING UNTIL THE PHONE COOLS", who: "VOICE BOOTH"); await Heat.cool() }
            let hidden = job.hidden
            let at = Double(show.count) / PhoneVoices.rate
            guard !job.row.speaker.isEmpty else {
                extend([Float](repeating: 0, count: Int(PhoneVoices.rate * 0.9)))
                cues.append(Cue(who: "", text: job.row.text, sounds: "", start: at, end: at + 0.9, act: job.act, take: at))
                continue
            }
            onMic = job.row.speaker; micVoice = job.voice.name; micText = hidden ? Self.sealed(job.row.text) : job.row.text
            let take = await booth.record(job.row.text, job.voice)
            takes += 1
            if take.missed { add(.fault, take.samples.isEmpty ? "NO SOUND ON TAKE \(takes)" : "WORDS MISSING ON TAKE \(takes)") }
            if take.samples.isEmpty {   // the words stay in the show, with time to read them
                silent += 1
                let pause = max(1, Double(job.row.text.split(separator: " ").count) * 0.35)
                extend([Float](repeating: 0, count: Int(PhoneVoices.rate * pause)))
                cues.append(Cue(who: job.row.speaker, text: job.row.text, sounds: "", start: at, end: at + pause, act: job.act, take: at, missed: true))
                continue
            }
            let length = Double(take.samples.count) / PhoneVoices.rate
            audioSeconds += length; workSeconds += take.seconds
            extend(take.samples + [Float](repeating: 0, count: Int(PhoneVoices.rate * 0.35)))
            cues.append(Cue(who: job.row.speaker, text: job.row.text, sounds: take.sounds, start: at, end: at + length, act: job.act, take: at, missed: take.missed ? true : nil))
            wave = Self.outline(take.samples); waveAt = Date(); sounds = hidden ? "" : take.sounds
            if !writing {   // the script was already shown while it was written, so log the take, not the words
                add(.booth, String(format: "TAKE %d ✓ %.1f SECONDS", takes, length), who: job.row.speaker)
                hit(0.35)
            }
        }
        let full = memoryMB()
        await booth.close()   // waited for, so it can never close on the next show's voices
        print("BOOTH closed, memory \(full) MB, then \(memoryMB()) MB")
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

    /// Lays music and sound effects around the voices and saves the result. Returns what went wrong, if anything.
    private func mix() async -> String? {
        let (from, lines, scenes, style, name, clips) = (voices, voiceCues, script?.scenes.map(\.place) ?? [], music, title, played[music] ?? [:]), clock = Date()
        let (made, loudness, both) = await Task.detached {
            let made = Score.produce(voices: from, cues: lines, style: style, title: name, places: scenes, band: clips), sound = made.sound
            // The screen draws one channel at half the rate.
            return (made, Loudness.measure(sound), stride(from: 0, to: sound.left.count, by: 2).map { (sound.left[$0] + sound.right[$0]) / 2 })
        }.value
        if Task.isCancelled { return nil }
        do {   // the old mix stays whole until the new one is safely saved
            let next = URL.desk.appending(path: "next.wav"), file = URL.desk.appending(path: "show.wav")
            try saveStereo(made.sound, as: "next.wav")
            let ready = try AVAudioPlayer(contentsOf: next)
            ready.prepareToPlay()
            _ = try FileManager.default.replaceItemAt(file, withItemAt: next)
            player = ready
        } catch { return "Could not save the show. \(error.localizedDescription)" }
        show = []; strip = []
        extend(both)
        cues = made.cues
        sheet.music = style.rawValue; sheet.rooms = made.rooms; sheet.mix = UUID()
        #if BENCH
        try? JSONEncoder().encode(cues).write(to: .documentsDirectory.appending(path: "final.json"))
        #endif
        print("MIXED \(style.rawValue) in \(Date().timeIntervalSince(clock)) s, effects \(made.effects), no effect for \(made.unknown), rooms \(made.rooms) for \(scenes), loudness \(loudness)")
        return nil
    }

    /// Has the band play every piece in one style. False when it could not.
    private func rehearse(_ style: Score.Style) async -> Bool {
        let start = Date()
        rehearsal += 1
        let mine = rehearsal   // late news from a cancelled run is not this one's progress
        bandShare = 0
        do {
            let clips = try await band.play(style, title: title, scenes: script?.scenes.count ?? Script.most) { done in Task { @MainActor in if self.rehearsal == mine { self.bandShare = max(self.bandShare, done) } } }
            try Task.checkCancellation()
            played[style] = clips; bandShare = 1
            print("BAND \(style.rawValue) played \(clips.values.reduce(0.0) { $0 + Double($1.left.count) / Magenta.rate }) s in \(Date().timeIntervalSince(start)) s, memory \(memoryMB()) MB, heat \(ProcessInfo.processInfo.thermalState.rawValue)")
            return true
        } catch { print("BAND_STOPPED \(style.rawValue) \(error)"); return false }
    }

    private func stopBand() { bandWork?.cancel(); bandWork = nil; learning = nil }

    /// Swaps the music on a finished show. New music takes the band a while, and the show can keep playing until it is done.
    func change(to style: Score.Style) {
        guard stage == .ready, !mixing else { return }
        stopBand()
        guard style != music else { return }
        guard style.seat != nil, played[style] == nil else { return swap(to: style) }
        learning = style; bandShare = 0; failure = ""
        bandWork = Task {
            let good = await rehearse(style)
            guard !Task.isCancelled, stage == .ready else { return }
            learning = nil
            if good { swap(to: style) } else { failure = "The band could not play that one. Try again." }
        }
    }

    private func swap(to style: Score.Style) {
        guard stage == .ready, !mixing, style != music else { return }
        mixing = true; failure = ""
        let was = playing, before = music, at = playTime, spot = cues.lastIndex { $0.start <= at }, into = spot.map { at - cues[$0].start } ?? 0
        stop()
        music = style
        Task {
            let why = await mix()
            if let why { failure = why; music = before; player = try? AVAudioPlayer(contentsOf: URL.desk.appending(path: "show.wav"))}
            if at > 0, let spot, cues.indices.contains(spot) { seek(cues[spot].start + min(into, cues[spot].end - cues[spot].start)) }
            mixing = false
            if was, why == nil, onStage { play() }
            if why == nil { keep() }
        }
    }

    func play() {
        do {
            try Air.take(self) { [weak self] in self?.pause() }
            if player == nil { player = try AVAudioPlayer(contentsOf: URL.desk.appending(path: "show.wav")) }
            playing = player?.play() ?? false
            failure = playing ? "" : "The show would not play."
        } catch { failure = "The show would not play. \(error.localizedDescription)" }
    }
    func seek(_ time: Double) { player?.currentTime = time }
    var length: Double { Double(show.count) / PhoneVoices.rate }
    /// How loud the show is right now, 0 to about 1.
    var level: Double { let i = Int(playTime * 20); return playing && strip.indices.contains(i) ? Double(strip[i]) : 0 }
    func pause() { player?.pause(); playing = false }
    private func stop() { player?.stop(); player = nil; playing = false; failure = ""; Air.leave(self) }
    func noticeEnd() { if playing, let player, !player.isPlaying { playing = false; Air.leave(self) } }   // keeps its place when a call interrupts
    func cue(at time: Double) -> Cue? { cues.last { $0.start <= time } }
    func soundNow(at time: Double, count: Int) -> [Float] {
        let first = Int(time * PhoneVoices.rate)
        guard first >= 0, first < show.count else { return [] }
        return (0..<count).map { let i = first + $0 * 6; return i < show.count ? show[i] : 0 }
    }
}
