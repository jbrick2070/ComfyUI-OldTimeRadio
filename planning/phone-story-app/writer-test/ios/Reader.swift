// The smallest maker: your words in, one of Kokoro's voices out, kept on the shelf.
import SwiftUI

@MainActor @Observable final class Reader {
    private(set) var working = false
    private(set) var done = 0
    private(set) var total = 0
    private(set) var last: UUID?
    private(set) var trouble = ""
    private var work: Task<Void, Never>?

    func start(_ text: String, voice: KokoroVoice, title: String? = nil, classic: Bool = false) {
        guard !working else { return }
        working = true   // at once, so a second tap finds it busy
        work = Task { working = false; await read(text, voice: voice, title: title, classic: classic) }
    }
    func cancel() { work?.cancel() }
    static let mostWords = 2000   // about 13 minutes; the sound is put together in memory
    static func tooLong(_ text: String) -> Bool { count(text) > mostWords }
    static func count(_ text: String) -> Int { text.split(whereSeparator: \.isWhitespace).count }

    func read(_ text: String, voice: KokoroVoice, title given: String? = nil, classic: Bool = false) async {   // classic: a page of a book that comes with the app, word for word
        let pieces = Reading.pieces(text)
        guard !working, !pieces.isEmpty, !Self.tooLong(text) else { return }
        if !classic, let held = Safety.shared.held([given ?? "", text].joined(separator: "\n")) { trouble = held.words; Stopped.note(held.words); return }
        Stopped.clear()
        working = true; done = 0; total = pieces.count; trouble = ""; last = nil
        Shelf.shared.stop()
        Awake.begin()
        defer { working = false; Awake.end() }
        if !classic { do { try await Safety.shared.read([given ?? "", text].joined(separator: "\n")) } catch { if !Task.isCancelled { trouble = error.localizedDescription; if let held = Safety.held(error) { Stopped.note(held.words) } }; return } }
        let booth = Booth()   // leaves memory when the reading is done
        guard await booth.open() else { trouble = "The voices did not load. Try again."; return }
        var sound: [Float] = [], cues: [Cue] = []
        for piece in pieces {
            await Heat.cool()
            let take = await booth.record(piece, voice)
            if Task.isCancelled { return }
            guard !take.missed else { trouble = "Could not read “\(piece.prefix(40))”. Try other words."; return }
            let start = Double(sound.count) / PhoneVoices.rate
            sound += take.samples
            cues.append(Cue(who: voice.name, text: piece, sounds: take.sounds, start: start, end: Double(sound.count) / PhoneVoices.rate, act: 0))
            sound += [Float](repeating: 0, count: Int(PhoneVoices.rate * 0.3))
            done += 1
        }
        let voices = sound
        let clip = await Task.detached { let v = Sound.voice(voices); return Loudness.set(Clip(left: v, right: v)) }.value
        if Task.isCancelled { return }
        let id = UUID(), words = text.split(whereSeparator: \.isWhitespace)
        do { try saveStereo(clip, as: "read.wav") } catch { trouble = "Could not save it. \(error.localizedDescription)"; return }
        let title = given ?? words.prefix(6).joined(separator: " ") + (words.count > 6 ? "…" : "")
        let kept = Shelf.shared.keep(ShelfItem(id: id, kind: .audio, title: title, seconds: Double(clip.left.count) / 48000, made: Date(), cues: cues, classic: classic ? true : nil), sound: .desk.appending(path: "read.wav"))
        guard kept else { trouble = Shelf.shared.trouble; return }
        last = id
        print("READ \(pieces.count) pieces, \(Double(clip.left.count) / 48000) s, memory \(memoryMB()) MB")
    }
}

struct ReadView: View {
    let reader: Reader
    let held: String?   // why it has to wait, when something else needs the phone
    @SceneStorage("words") private var words = ""
    @SceneStorage("voice") private var voice = 26
    @State private var page: (title: String, text: String)?   // the classic in the box, until its words are changed
    @State private var wrong: Reported?
    @FocusState private var typing: Bool
    private let shelf = Shelf.shared
    private let shelves = Banks.shared.all.filter { $0.makes.contains(Make.audio.rawValue) && $0.source == .library && Banks.shared.famous($0) }.compactMap { bank in (try? Banks.shared.stories(bank)).map { (bank: bank, stories: $0) } }
    private static let voices: [KokoroVoice] = [26, 3, 14, 21, 16, 2, 27, 9].map { KokoroVoice(id: $0) }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text(Make.audio.name).textCase(.uppercase).font(Face.head(.largeTitle)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                TextField("Words to read", text: $words, prompt: Text("Type or paste what you want to hear").foregroundStyle(Ink.hint), axis: .vertical)
                    .lineLimit(5...12).focused($typing).padding(14)
                    .background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
                    .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(typing ? Ink.gold : Ink.velvet, lineWidth: 2))
                ForEach(shelves, id: \.bank.id) { shelf in
                    Menu {
                        ForEach(shelf.stories, id: \.id) { story in
                            Menu(story.title) { ForEach(story.scenes.indices, id: \.self) { n in Button("Part \(n + 1): \(story.scenes[n].place)") { page = ("\(story.title), part \(n + 1), by \(story.author)", story.scenes[n].text); words = story.scenes[n].text } } }
                        }
                    } label: { Label("Or read one of the \(shelf.bank.name.lowercased())", systemImage: shelf.bank.icon).font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minHeight: 44) }.disabled(reader.working)
                }
                Text("Voice").font(Face.text(.headline))
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 10) { ForEach(Self.voices, id: \.self) { chip($0) } }.padding(.horizontal, 20)
                }.padding(.horizontal, -20)
                if reader.working {
                    HStack(spacing: 14) {
                        ProgressView(value: Double(reader.done), total: Double(max(1, reader.total))).tint(Ink.gold)
                        Text("\(reader.done) of \(reader.total)").monospacedDigit()
                        Button("Stop") { reader.cancel() }.font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minWidth: 52, minHeight: 52)
                    }
                } else {
                    Button { typing = false; reader.start(words, voice: KokoroVoice(id: Int32(voice)), title: page?.text == words ? page?.title : nil, classic: page?.text == words) } label: { Text("Read it").frame(maxWidth: .infinity) }
                        .buttonStyle(Big()).disabled(held != nil || Reading.pieces(words).isEmpty || Reader.tooLong(words))
                    if Reader.tooLong(words) { Text("That is \(Reader.count(words).formatted()) words. It can read \(Reader.mostWords.formatted()) at a time.").font(Face.text(.callout)).foregroundStyle(Ink.red) }
                }
                if let held { Text(held).font(Face.text(.callout)) }
                if !reader.trouble.isEmpty { Text(reader.trouble).font(Face.text(.callout)).foregroundStyle(Ink.red) }
                if let item = shelf.items.first(where: { $0.id == reader.last }) { ShelfRow(item: item) { wrong = $0 } }
                ModelCredits(models: [.voices]).padding(.top, 10)
            }.page()
        }
        .scrollDismissesKeyboard(.interactively).background(Ink.night.ignoresSafeArea())
        .sheet(item: $wrong) { ReportPage(about: $0) }
        .sensoryFeedback(.success, trigger: reader.last) { _, new in new != nil }
    }

    private func chip(_ v: KokoroVoice) -> some View {
        let on = Int(v.id) == voice
        return Button { voice = Int(v.id) } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(v.name).font(Face.text(.headline))
                Text(v.british ? "British" : "American").font(Face.text(.footnote))
            }.foregroundStyle(Ink.cream).padding(.horizontal, 16).frame(minHeight: 56)
                .background(RoundedRectangle(cornerRadius: 14).fill(on ? Ink.velvet : Ink.panel))
                .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Ink.gold.opacity(on ? 1 : 0), lineWidth: 2))
        }.buttonStyle(.plain).disabled(reader.working).accessibilityAddTraits(on ? .isSelected : [])
    }
}
