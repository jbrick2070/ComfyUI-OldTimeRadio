// The smallest maker: your words in, one of Kokoro's voices out, kept on the shelf.
import SwiftUI

@MainActor @Observable final class Reader {
    private(set) var working = false
    private(set) var done = 0
    private(set) var total = 0
    private(set) var last: UUID?
    private(set) var trouble = ""
    private var work: Task<Void, Never>?

    func start(_ text: String, voice: KokoroVoice) {
        guard !working else { return }
        working = true   // at once, so a second tap finds it busy
        work = Task { working = false; await read(text, voice: voice) }
    }
    func cancel() { work?.cancel() }

    func read(_ text: String, voice: KokoroVoice) async {
        let pieces = Reading.pieces(text)
        guard !working, !pieces.isEmpty else { return }
        working = true; done = 0; total = pieces.count; trouble = ""; last = nil
        Shelf.shared.stop()
        UIApplication.shared.isIdleTimerDisabled = true
        defer { working = false; UIApplication.shared.isIdleTimerDisabled = false }
        let booth = Booth()   // leaves memory when the reading is done
        guard await booth.open() else { trouble = "The voices did not load. Try again."; return }
        var sound: [Float] = [], cues: [Cue] = []
        for piece in pieces {
            let take = await booth.record(piece, voice)
            if Task.isCancelled { return }
            guard !take.samples.isEmpty else { trouble = "Could not read “\(piece.prefix(40))”. Try other words."; return }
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
        let title = words.prefix(6).joined(separator: " ") + (words.count > 6 ? "…" : "")
        let kept = Shelf.shared.keep(ShelfItem(id: id, kind: .audio, title: title, seconds: Double(clip.left.count) / 48000, made: Date(), cues: cues), sound: .documentsDirectory.appending(path: "read.wav"))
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
    @FocusState private var typing: Bool
    private let shelf = Shelf.shared
    private static let voices: [KokoroVoice] = [26, 3, 14, 21, 16, 2, 27, 9].map { KokoroVoice(id: $0) }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text(Make.audio.name).textCase(.uppercase).font(.system(.largeTitle, design: .monospaced, weight: .black)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                TextField("Words to read", text: $words, prompt: Text("Type or paste what you want to hear").foregroundStyle(Ink.hint), axis: .vertical)
                    .lineLimit(5...12).focused($typing).padding(14)
                    .background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
                    .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(typing ? Ink.gold : Ink.velvet, lineWidth: 2))
                Text("Voice").font(.headline)
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 10) { ForEach(Self.voices, id: \.self) { chip($0) } }.padding(.horizontal, 20)
                }.padding(.horizontal, -20)
                if reader.working {
                    HStack(spacing: 14) {
                        ProgressView(value: Double(reader.done), total: Double(max(1, reader.total))).tint(Ink.gold)
                        Text("\(reader.done) of \(reader.total)").monospacedDigit()
                        Button("Stop") { reader.cancel() }.font(.headline).foregroundStyle(Ink.gold).frame(minWidth: 52, minHeight: 52)
                    }
                } else {
                    Button { typing = false; reader.start(words, voice: KokoroVoice(id: Int32(voice))) } label: { Text("Read it").frame(maxWidth: .infinity) }
                        .buttonStyle(Big()).disabled(held != nil || Reading.pieces(words).isEmpty)
                }
                if let held { Text(held).font(.callout) }
                if !reader.trouble.isEmpty { Text(reader.trouble).font(.callout).foregroundStyle(Ink.red) }
                if let item = shelf.items.first(where: { $0.id == reader.last }) { ShelfRow(item: item) }
                ModelCredits(models: [.voices]).padding(.top, 10)
            }.padding(.horizontal, 20).padding(.bottom, 40)
        }
        .scrollDismissesKeyboard(.interactively).background(Ink.night.ignoresSafeArea())
        .sensoryFeedback(.success, trigger: reader.last) { _, new in new != nil }
    }

    private func chip(_ v: KokoroVoice) -> some View {
        let on = Int(v.id) == voice
        return Button { voice = Int(v.id) } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(v.name).font(.headline)
                Text(v.british ? "British" : "American").font(.footnote)
            }.foregroundStyle(Ink.cream).padding(.horizontal, 16).frame(minHeight: 56)
                .background(RoundedRectangle(cornerRadius: 14).fill(on ? Ink.velvet : Ink.panel))
                .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Ink.gold.opacity(on ? 1 : 0), lineWidth: 2))
        }.buttonStyle(.plain).disabled(reader.working).accessibilityAddTraits(on ? .isSelected : [])
    }
}
