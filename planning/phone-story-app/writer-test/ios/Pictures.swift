// The picture maker: your words, four pictures, and the one you like goes on the shelf.
import FoundationModels
import SwiftUI

@MainActor @Observable final class Easel {
    private(set) var working = false
    private(set) var pictures: [UIImage?] = []
    private(set) var trouble = ""
    private(set) var words = ""
    private(set) var model = AIModel.mini
    private(set) var kept: Set<Int> = []
    private(set) var stopping = false
    private(set) var began = Date.now
    private(set) var seconds = 0.0       // how long the four took
    private var work: Task<Void, Never>?
    var done: Int { pictures.count { $0 != nil } }

    func start(_ words: String, with model: AIModel) {
        guard !working else { return }
        working = true   // at once, so a second tap finds it busy
        work = Task { working = false; await draw(words, with: model) }
    }
    func cancel() { stopping = true; work?.cancel() }

    func draw(_ words: String, with model: AIModel, seed: UInt64 = .random(in: 0..<1_000_000)) async {
        let words = words.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !working, !words.isEmpty, ModelStore.shared.state(model) == .ready else { return }
        if let held = Safety.shared.held(words, .picture) { trouble = held.words; Stopped.note(held.words); return }
        Stopped.clear()
        working = true; stopping = false; ModelStore.shared.drawing = model.id; pictures = [nil, nil, nil, nil]; kept = []; trouble = ""; self.words = words; self.model = model; began = .now; seconds = 0
        Shelf.shared.stop()
        Awake.begin()
        defer { working = false; stopping = false; ModelStore.shared.drawing = nil; Awake.end() }
        let folder = ModelStore.folder(model), id = model.id
        do { try await Safety.shared.read(words, .picture) } catch { if !Task.isCancelled { trouble = error.localizedDescription; if let held = Safety.held(error) { Stopped.note(held.words) } }; pictures = []; return }
        let (landings, tell) = AsyncStream.makeStream(of: (Int, CGImage?).self)
        let job = Task.detached(priority: .userInitiated) { defer { tell.finish() }; try Atelier(id, folder: folder).draw(words, seed: seed) { tell.yield(($0, $1)) } held: { tell.yield(($0, nil)) } }
        var held = 0
        await withTaskCancellationHandler {
            for await (n, picture) in landings { if let picture { pictures[n] = UIImage(cgImage: picture) } else { held += 1 } }
        } onCancel: { job.cancel() }
        do { try await job.value } catch { let held = Safety.held(error)?.words; if let held { Stopped.note(held) }; trouble = held ?? "The drawing stopped. \(error.localizedDescription)" }
        if held > 0, trouble.isEmpty { trouble = held == 1 && done > 0 ? "One picture was held back because it may show nudity." : done > 0 ? "\(held) pictures were held back because they may show nudity." : PictureGuard.held.words; Stopped.note(trouble) }
        seconds = Date.now.timeIntervalSince(began)
        if Task.isCancelled || !trouble.isEmpty { pictures = done == 0 ? [] : pictures }
        print("DREW \(done) with \(model.id) in \(seconds) s, memory \(memoryMB()) MB, heat \(ProcessInfo.processInfo.thermalState.rawValue) \(trouble)")
    }

    /// Puts one on the shelf.
    func keep(_ n: Int) {
        guard !kept.contains(n), pictures.indices.contains(n), let picture = pictures[n]?.cgImage, let file = Self.png(picture) else { return }
        if Shelf.shared.keep(ShelfItem(id: UUID(), kind: .pictures, title: words, seconds: 0, made: .now, cues: [], model: model.name), picture: file) { kept.insert(n) } else { trouble = Shelf.shared.trouble }
    }

    /// Sprites grow to 512 dots with their hard edges, so they stay sharp wherever they are shared.
    private static func png(_ picture: CGImage) -> Data? {
        guard picture.width < 512 else { return UIImage(cgImage: picture).pngData() }
        let format = UIGraphicsImageRendererFormat(); format.scale = 1
        return UIGraphicsImageRenderer(size: CGSize(width: 512, height: 512), format: format).pngData {
            $0.cgContext.interpolationQuality = .none
            UIImage(cgImage: picture).draw(in: CGRect(x: 0, y: 0, width: 512, height: 512))
        }
    }
}

struct PicturesView: View {
    let easel: Easel
    let held: String?
    @SceneStorage("picture") private var words = ""
    @SceneStorage("painter") private var painter = AIModel.mini.id
    @FocusState private var typing: Bool
    @Environment(\.accessibilityReduceMotion) private var calm
    @State private var helping = false
    @State private var helpless = ""
    @State private var wrong: Reported?
    @State private var before: (words: String, after: String)?
    private let store = ModelStore.shared

    /// The people and places of the last few shows, in the words their writers gave a painter.
    private var casting: [(id: String, title: String, show: String, line: String)] {
        Shelf.shared.items.filter { $0.script != nil }.prefix(4).flatMap { item in
            let script = item.script!, places = script.scenes.reduce(into: [Script.Scene]()) { all, scene in if !all.contains(where: { $0.picture == scene.picture }) { all.append(scene) } }
            return script.cast.filter { !($0.look ?? "").isEmpty }.map { (id: "\(item.id) \($0.name)", title: $0.name.capitalized, show: item.title, line: $0.look!) }
                + places.enumerated().map { (id: "\(item.id) place \($0.offset)", title: $0.element.place, show: item.title, line: $0.element.picture) }
        }
    }

    private func help() {
        typing = false; helping = true; helpless = ""
        let asked = words
        Task {
            defer { helping = false }
            if let why = Pen.why { helpless = why; return }
            Stopped.clear()
            do {
                try await Safety.shared.read(asked, .picture)
                let more = try await WriterRoom(banks: .shared) { rules, request, _ in try await LanguageModelSession(model: .default, instructions: rules).respond(to: request).content }.detail(asked)
                try await Safety.shared.read(more, .picture)
                if words == asked { words = more; before = (asked, more) }
                print("DETAIL '\(asked)' became '\(more)'")
            } catch { let held = Safety.held(error)?.words; if let held { Stopped.note(held) }; helpless = held ?? "Could not add detail. \(error.localizedDescription)" }
        }
    }
    private var model: AIModel { AIModel.pictures.first { $0.id == painter } ?? .mini }
    private var ready: Bool { store.state(model) == .ready }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text(Make.pictures.name).textCase(.uppercase).font(Face.head(.largeTitle)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                TextField("What to draw", text: $words, prompt: Text("A stormy lighthouse").foregroundStyle(Ink.hint), axis: .vertical)
                    .lineLimit(2...4).focused($typing).padding(14)
                    .background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
                    .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(typing ? Ink.gold : Ink.velvet, lineWidth: 2))
                HStack {
                    Button(helping ? "Adding detail…" : "Add detail", systemImage: "wand.and.stars") { help() }.disabled(helping || easel.working || held != nil || words.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    if let before, before.after == words { Spacer(); Button("Undo") { words = before.words; self.before = nil } }
                }.onAppear { if Trial.words.contains("detail") { words = "a robot in a garden"; help() } }.font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minHeight: 44)
                if !helpless.isEmpty { Text(helpless).font(Face.text(.callout)).foregroundStyle(Ink.red) }
                if !casting.isEmpty {
                    Text("From your shows").font(Face.text(.headline))
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 10) {
                            ForEach(casting, id: \.id) { one in
                                Button { typing = false; words = one.line } label: {
                                    VStack(alignment: .leading, spacing: 2) { Text(one.title).font(Face.text(.headline)); Text(one.show).font(Face.text(.footnote)) }.lineLimit(1).foregroundStyle(Ink.cream)
                                        .padding(.horizontal, 16).frame(minHeight: 56).background(RoundedRectangle(cornerRadius: 14).fill(words == one.line ? Ink.velvet : Ink.panel))
                                }.buttonStyle(.plain).disabled(easel.working)
                            }
                        }.padding(.horizontal, 20)
                    }.padding(.horizontal, -20)
                }
                if easel.working {
                    HStack(spacing: 14) {
                        TimelineView(.periodic(from: .now, by: 1)) { clock in
                            Text(easel.done == 0 ? "\(easel.model.name) is drawing, \(Int(clock.date.timeIntervalSince(easel.began))) s" : "\(easel.model.name): \(easel.done) of 4").monospacedDigit()
                        }
                        Spacer()
                        Button(easel.stopping ? "Stopping…" : "Stop") { easel.cancel() }.disabled(easel.stopping).font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minWidth: 52, minHeight: 52)
                    }
                } else {
                    Button { typing = false; easel.start(words, with: model) } label: { Text(ready ? "Draw four" : "\(model.name) needs its download").frame(maxWidth: .infinity) }
                        .buttonStyle(Big()).disabled(!ready || helping || held != nil || words.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
                if easel.working, easel.model.id == "nitro", easel.done == 0 { Text("Its first drawing takes about a minute while the \(Device.name) gets it ready.").font(Face.text(.callout)) }
                if let held { Text(held).font(Face.text(.callout)) }
                if !easel.trouble.isEmpty { Text(easel.trouble).font(Face.text(.callout)).foregroundStyle(Ink.red) }
                if !easel.pictures.isEmpty { results }
                Text("Who draws it?").font(Face.head(.title2)).foregroundStyle(Ink.gold).padding(.top, 6).accessibilityAddTraits(.isHeader)
                ForEach(AIModel.pictures) { one in ModelCard(model: one, chosen: one.id == painter) { painter = one.id } }
                RoomLeft()
                ReportButton {
                    var one = easel.done > 0 ? Reported(thing: "Picture", title: easel.words, by: "Drawn by \(easel.model.name)", from: "the picture page") : .app("the picture page")
                    one.stopped = Stopped.words; wrong = one   // the last try may have been refused while older pictures are still here
                }.sheet(item: $wrong) { ReportPage(about: $0) }
            }.page()
        }
        .scrollDismissesKeyboard(.interactively).background(Ink.night.ignoresSafeArea())
        .sensoryFeedback(.success, trigger: easel.kept) { old, new in new.count > old.count }
    }

    private var results: some View {
        VStack(alignment: .leading, spacing: 10) {
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible())], spacing: 12) {
                ForEach(easel.pictures.indices, id: \.self) { n in
                    Button { easel.keep(n) } label: {
                        ZStack {
                            RoundedRectangle(cornerRadius: 14).fill(Ink.mat)
                            if let art = easel.pictures[n] {
                                Image(uiImage: art).interpolation(art.size.width < 100 ? .none : .high).resizable().scaledToFit().padding(art.size.width < 100 ? 18 : 0).transition(.opacity)
                            } else if easel.working { ProgressView().tint(Ink.gold) }
                        }
                        .aspectRatio(1, contentMode: .fit).clipShape(RoundedRectangle(cornerRadius: 14))
                        .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Ink.gold.opacity(easel.kept.contains(n) ? 1 : 0), lineWidth: 4))
                        .overlay(alignment: .bottomTrailing) { if easel.kept.contains(n) { Image(systemName: "checkmark.circle.fill").font(Face.text(.title)).foregroundStyle(Ink.night, Ink.gold).padding(8) } }
                    }.buttonStyle(.plain).disabled(easel.pictures[n] == nil).accessibilityLabel("Picture \(n + 1) of \(easel.words)").accessibilityAddTraits(easel.kept.contains(n) ? .isSelected : [])
                }
            }.animation(calm ? nil : .easeOut(duration: 0.3), value: easel.done)
            if easel.done > 0 { Text(easel.kept.isEmpty ? "Tap the one you like. It goes on your shelf." : "Kept on your shelf.").font(Face.text(.callout)) }
        }
    }
}

/// A kept picture, full size.
struct PictureSheet: View {
    let item: ShelfItem, file: URL
    @State private var copy: URL?
    @State private var wrong: Reported?
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        VStack(spacing: 18) {
            ScrollView { VStack(spacing: 18) {   // so very large words never push the buttons away
            if let art = UIImage(contentsOfFile: file.path) { Image(uiImage: art).resizable().scaledToFit().clipShape(RoundedRectangle(cornerRadius: 14)).accessibilityLabel(item.title) }
            Text(item.title).font(Face.text(.title3, bold: true)).multilineTextAlignment(.center)
            if let model = item.model { Text("Drawn by \(model)").font(Face.text(.callout)) }
            ReportButton { wrong = Reported(item, from: "the picture") }.sheet(item: $wrong) { ReportPage(about: $0) }
            }.frame(maxWidth: .infinity) }.scrollBounceBehavior(.basedOnSize).defaultScrollAnchor(.center, for: .alignment)
            HStack(spacing: 12) {
                ShareLink(item: copy ?? file) { Label("Share", systemImage: "square.and.arrow.up").frame(maxWidth: .infinity) }.buttonStyle(Big(quiet: true))
                Button { dismiss() } label: { Text("Done").frame(maxWidth: .infinity) }.buttonStyle(Big())
            }
        }.padding(20).frame(maxWidth: .infinity).foregroundStyle(Ink.cream).background(Ink.night.ignoresSafeArea()).preferredColorScheme(.dark)
        .onAppear { copy = Delivery.copy(file, item.title) }
    }
}
