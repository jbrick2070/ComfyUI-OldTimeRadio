// Takes a show out of the app: a movie in three shapes, the sound, the script on paper, and the captions as a file.
// Everything handed over has the show's own title for a name.
import SwiftUI

/// Makes one movie at a time from a kept show. A finished one waits in Caches under a name made from everything in it (see `Reel.movie`),
/// so asking for the same movie again takes no time, and iOS may clear it when the phone is full.
@MainActor @Observable final class MovieShop {
    static let shared = MovieShop()
    private(set) var show: UUID?        // whose movie is being made
    private(set) var share = 0.0        // how much of it is done
    private(set) var began = Date.now
    private(set) var stopping = false
    private(set) var trouble = ""
    private(set) var troubled: UUID?
    @ObservationIgnored private var work: Task<Void, Error>?
    @ObservationIgnored private var left = false
    var working: Bool { show != nil }

    nonisolated private static let root = URL.cachesDirectory.appending(path: "movies")
    nonisolated static func folder(_ id: UUID) -> URL { root.appending(path: id.uuidString) }
    private init() {   // half-made movies from a time the app was closed
        for file in (FileManager.default.enumerator(at: Self.root, includingPropertiesForKeys: nil)?.allObjects as? [URL]) ?? [] where file.lastPathComponent.hasPrefix("next ") { try? FileManager.default.removeItem(at: file) }
    }

    /// The finished movie, when there is one for exactly this shape and choice of captions.
    func ready(_ id: UUID, _ shape: Shape, captions: Bool) -> URL? {
        guard let reel = Shelf.shared.reel(id, shape) else { return nil }
        let file = Self.folder(id).appending(path: reel.movie(captions: captions))
        return FileManager.default.fileExists(atPath: file.path) ? file : nil
    }
    /// About how big it will be. The picture is written at three bits a dot each second.
    static func bytes(_ shape: Shape, _ seconds: Double) -> Int64 { Int64((Double(shape.size.width * shape.size.height * 3) + 160_000) / 8 * seconds) }

    func stop() { if working { stopping = true; work?.cancel() } }
    /// iOS does not let an app write movies while another one is in front.
    func leave() { if working { left = true; work?.cancel() } }

    func make(_ id: UUID, _ shape: Shape, captions: Bool) async -> URL? {
        guard !working else { return nil }
        trouble = ""; troubled = id
        let shelf = Shelf.shared
        if let done = ready(id, shape, captions: captions) { return done }
        if let why = PaintShop.shared.busy() { trouble = why; return nil }
        guard let item = shelf.items.first(where: { $0.id == id }), let reel = shelf.reel(id, shape), let visuals = shelf.visuals(id), let sound = shelf.file(id) else { trouble = "That show could not be opened."; return nil }
        ModelStore.shared.measure()
        let size = Self.bytes(shape, reel.seconds)
        guard ModelStore.shared.free > size * 2 + 200_000_000 else { trouble = "This movie needs about \(ModelStore.size(size * 2 + 200_000_000)) free to make."; return nil }   // the movie, and a copy for whoever gets it
        show = id; share = 0; stopping = false; left = false; began = .now
        shelf.stop(); shelf.hold(id); Awake.begin()
        defer { show = nil; stopping = false; work = nil; shelf.letGo(id); Awake.end() }
        let file = Self.folder(id).appending(path: reel.movie(captions: captions)), voices = shelf.voices(id), cues = item.cues
        let base = Showing(title: item.title, script: item.script, cues: cues, visuals: visuals, reel: reel, folder: shelf.home(id))
        let rooms = shelf.rooms(id)
        let task = Task.detached(priority: .userInitiated) {
            Depth.read(rooms)
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            var show = base
            show.loud = Mouths.read(voices: voices, sound: sound, cues: cues); show.mouths = Lips.read(voices: voices, cues: cues)
            try await MovieMaker.make(show, sound: sound, to: file, captions: captions) { done in Task { @MainActor in MovieShop.shared.moved(done) } }
        }
        work = task
        do {
            try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
            print("MOVIE '\(item.title)' \(shape.rawValue), \(reel.seconds) s in \(Date.now.timeIntervalSince(began)) s, \((try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? -1) bytes, peak \(memoryMB(peak: true)) MB, heat \(ProcessInfo.processInfo.thermalState.rawValue)")
            return file
        } catch {
            trouble = left ? "It stopped because the app was left. Keep it open while the movie is made." : stopping || error is CancellationError ? "" : "The movie could not be made. \(error.localizedDescription)"
            print("MOVIE_STOPPED \(error)")
            return nil
        }
    }
    private func moved(_ done: Double) { if working { share = max(share, done) } }
}

extension Delivery {
    /// The same file under the show's own name, for Files, Messages and Photos. It takes no extra room.
    static func copy(_ file: URL, _ title: String) -> URL? {
        let home = URL.desk.appending(path: "share/\(UUID().uuidString)"), to = home.appending(path: name(title, file.pathExtension))
        do {
            try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
            do { try FileManager.default.linkItem(at: file, to: to) } catch { try FileManager.default.copyItem(at: file, to: to) }
            return to
        } catch { print("NOT_SHARED \(error)"); return nil }
    }
    static func write(_ text: String, _ title: String, _ kind: String) -> URL? {
        let home = URL.desk.appending(path: "share/\(UUID().uuidString)"), to = home.appending(path: name(title, kind))
        do { try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true); try text.write(to: to, atomically: true, encoding: .utf8); return to } catch { print("NOT_SHARED \(error)"); return nil }
    }
    /// Old copies go when a new share begins, long after anyone needed them.
    static func sweep() { try? FileManager.default.removeItem(at: .desk.appending(path: "share")) }
}

/// Everything a show can leave the app as.
struct ShareSheet: View {
    let id: UUID
    @AppStorage("captions") private var captions = true
    @AppStorage("shape") private var shape = Shape.wide
    @State private var movie: URL?
    @State private var sound: URL?
    @State private var words: URL?
    @State private var titles: URL?
    @State private var wrong: Reported?
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    private let shelf = Shelf.shared, shop = MovieShop.shared
    private var item: ShelfItem? { shelf.items.first { $0.id == id } }
    private var asked: String { "\(shape.rawValue) \(captions)" }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    Text("Share").font(Face.head(.title2)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                    Spacer()
                    if !shop.working { Button("Done") { dismiss() }.font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minWidth: 52, minHeight: 44) }
                }
                if let item { Text(item.title).font(Face.text(.title3, bold: true)) }
                film
                if item?.script != nil { poster }
                VStack(alignment: .leading, spacing: 4) {
                    Text("Just the parts").font(Face.text(.headline)).padding(.bottom, 4)
                    part("Sound", "waveform", sound, waiting: shelf.shrinking.contains(id))
                    if item?.script != nil { part("Script", "doc.text", words); part("Captions file", "captions.bubble", titles) }
                }.disabled(shop.working)
                if let item { ReportButton { wrong = Reported(item, from: "the share page") }.disabled(shop.working) }
            }.padding(20).fixedSize(horizontal: false, vertical: true)
        }
        .foregroundStyle(Ink.cream).tint(Ink.gold).background(Ink.night.ignoresSafeArea()).presentationDetents([.large]).presentationSizing(.page).preferredColorScheme(.dark)
        .interactiveDismissDisabled(shop.working)
        .sheet(item: $wrong) { ReportPage(about: $0) }
        .task(id: asked) { found() }
        .task(id: shelf.shrinking.contains(id)) { if !shelf.shrinking.contains(id), let item, let file = shelf.file(id) { sound = Delivery.copy(file, item.title) } }
        .onAppear { if let item, let script = item.script { words = Delivery.write(script.paper + "\nMade with AI in \(Release.line)\n", item.title, "txt"); titles = shelf.reel(id).flatMap { Delivery.write($0.srt, item.title, "srt") } } }
        .onChange(of: phase) { if phase == .background { shop.leave() } }
        .onDisappear { shop.stop() }
    }
    @State private var designing = false
    @State private var same = ""      // why the poster did not change
    @State private var printed: URL?
    private var poster: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Poster").font(Face.text(.headline))
            Row(spacing: 14) {
                PosterPicture(id: id).frame(width: 128, height: 192).clipShape(RoundedRectangle(cornerRadius: 8)).overlay { if designing { ProgressView().tint(Ink.gold).padding(12).background(Circle().fill(Ink.night.opacity(0.7))) } }
                VStack(alignment: .leading, spacing: 10) {
                    Text(!same.isEmpty ? same : shelf.designed(id) ? "The AI read the show, picked the cast and wrote the line." : "The app drew this one from the show’s first scene.").font(Face.text(.callout))
                    if let file = printed { ShareLink(item: file) { Text("Share it").frame(maxWidth: .infinity) }.buttonStyle(Big()).disabled(designing) }
                    if Pen.why == nil { Button { design(true) } label: { Text("Try another").frame(maxWidth: .infinity) }.buttonStyle(Big(quiet: true)).disabled(designing) }
                }
            }
        }.padding(14).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel)).disabled(shop.working)
        .onAppear { if shelf.posterFile(id) == nil { design(false) } }
        .task(id: shelf.posters[id]) { if let item { printed = shelf.posterFile(id).flatMap { Delivery.copy($0, item.title + " poster") } } }
    }
    private func design(_ another: Bool) { guard !designing else { return }; designing = true; same = ""; Task { if await !shelf.makePoster(id, another: another), another { same = "The AI could not design another one just now. This one stays." }; designing = false } }
    private func found() { movie = item.flatMap { item in shop.ready(id, shape, captions: captions).flatMap { Delivery.copy($0, item.title) } } }

    private var film: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Movie").font(Face.text(.headline))
            HStack(alignment: .bottom, spacing: 10) { ForEach(Shape.allCases, id: \.self) { frame($0) } }.disabled(shop.working)
            Toggle("Captions on the picture", isOn: $captions).font(Face.text(.callout)).frame(minHeight: 44).disabled(shop.working)
            if shop.show == id {
                ProgressView(value: shop.share).tint(Ink.gold).accessibilityLabel("Movie").accessibilityValue("\(Int(shop.share * 100)) percent")
                HStack {
                    TimelineView(.periodic(from: .now, by: 1)) { clock in Text(progress(clock.date)).font(Face.text(.callout)).monospacedDigit() }
                    Spacer()
                    Button(shop.stopping ? "Stopping…" : "Stop") { shop.stop() }.disabled(shop.stopping).font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minWidth: 52, minHeight: 44)
                }
                Text("Keep the app open. The phone stays awake until it is done.").font(Face.text(.footnote))
            } else if let movie {
                ShareLink(item: movie) { Label("Save or share the movie", systemImage: "square.and.arrow.up").frame(maxWidth: .infinity) }.buttonStyle(Big())
            } else {
                Button { Task { if await shop.make(id, shape, captions: captions) != nil { found() } } } label: { Text("Make the movie").frame(maxWidth: .infinity) }.buttonStyle(Big()).disabled(shop.working)
                if let item { Text("\(Shape.words(shape)), about \(ModelStore.size(MovieShop.bytes(shape, item.seconds))). It is made on this \(Device.name).").font(Face.text(.footnote)) }
            }
            if !shop.trouble.isEmpty, shop.troubled == id { Text(shop.trouble).font(Face.text(.callout)).foregroundStyle(Ink.red) }
        }.padding(14).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
        .sensoryFeedback(.success, trigger: movie) { old, new in old == nil && new != nil }
    }
    private func progress(_ now: Date) -> String {
        let spent = now.timeIntervalSince(shop.began), left = shop.share > 0.03 ? spent / shop.share - spent : 0
        return "\(Int(shop.share * 100))%" + (left > 60 ? ", about \(Int((left / 60).rounded(.up))) minutes left" : left > 0 ? ", less than a minute left" : "")
    }
    private func frame(_ one: Shape) -> some View {
        let on = one == shape, w = Double(one.size.width), h = Double(one.size.height), k = 58 / max(w, h)
        return Button { shape = one } label: {
            VStack(spacing: 8) {
                RoundedRectangle(cornerRadius: 5).strokeBorder(on ? Ink.gold : Ink.hint, lineWidth: 3).frame(width: w * k, height: h * k).frame(height: 58)
                Text(one.rawValue.capitalized).font(Face.text(.callout, bold: on)).lineLimit(1).minimumScaleFactor(0.4)
            }.frame(maxWidth: .infinity, minHeight: 104).background(RoundedRectangle(cornerRadius: 12).fill(on ? Ink.velvet : .clear)).contentShape(Rectangle())
        }.buttonStyle(.plain).accessibilityLabel(Shape.words(one)).accessibilityAddTraits(on ? .isSelected : [])
    }
    @ViewBuilder private func part(_ name: String, _ icon: String, _ file: URL?, waiting: Bool = false) -> some View {
        if let file, !waiting { ShareLink(item: file) { row(name, icon) }.accessibilityLabel("Share the \(name.lowercased())") }
        else { HStack { row(name, icon); if waiting { ProgressView().tint(Ink.gold) } }.opacity(0.6) }
    }
    private func row(_ name: String, _ icon: String) -> some View {
        HStack(spacing: 12) { Image(systemName: icon).font(Face.text(.title3)).foregroundStyle(Ink.gold).frame(minWidth: 32); Text(name).font(Face.text(.callout, bold: true)).multilineTextAlignment(.leading); Spacer(); Image(systemName: "square.and.arrow.up").foregroundStyle(Ink.gold) }
            .frame(minHeight: 48).contentShape(Rectangle())
    }
}

/// A show's poster, or nothing while there is none.
struct PosterPicture: View {
    let id: UUID
    @State private var image: UIImage?
    private var file: URL? { Shelf.shared.posterFile(id) }
    var body: some View {
        Ink.mat.overlay { if let image { Image(uiImage: image).resizable().scaledToFill() } }.clipped()
            .task(id: "\(Shelf.shared.posters[id] ?? 0)") { guard let file else { return }; image = await UIImage(contentsOfFile: file.path)?.byPreparingThumbnail(ofSize: CGSize(width: 400, height: 600)) }
            .accessibilityHidden(true)
    }
}

extension Shape {
    static func words(_ shape: Shape) -> String { switch shape { case .wide: "Wide, for TVs and YouTube"; case .tall: "Tall, for phones and stories"; case .square: "Square, for feeds" } }
}

/// The words of a finished show, to read, share or turn into a script of one's own.
struct ScriptSheet: View {
    let script: Script, item: ShelfItem?, change: (Pages) -> Void   // no item when it could not be kept
    @State private var wrong: Reported?
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    Text(script.title).textCase(.uppercase).font(Face.head(.title)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                    say(Script.announcer, script.opening)
                    ForEach(script.scenes.indices, id: \.self) { n in
                        Text(script.scenes[n].place).font(Face.text(.headline)).foregroundStyle(Ink.gold).padding(.top, 10).accessibilityAddTraits(.isHeader)
                        ForEach(Array(script.scenes[n].rows.enumerated()), id: \.offset) { say($0.element.speaker, $0.element.text) }
                    }
                    say(Script.announcer, script.closing)
                    Text(script.credit).font(Face.text(.footnote)).padding(.top, 10)
                    ReportButton(words: "Report a problem with this script") { wrong = item.map { Reported($0, from: "the script") } ?? Reported(script, title: script.title, from: "the script") }
                }.padding(20).frame(maxWidth: 640, alignment: .leading).frame(maxWidth: .infinity)
            }
            .background(Ink.night.ignoresSafeArea()).toolbarBackground(.hidden, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) { Button("Change a copy") { let pages = Pages(script); dismiss(); change(pages) }.foregroundStyle(Ink.gold) }
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() }.foregroundStyle(Ink.gold) }
            }
        }.foregroundStyle(Ink.cream).tint(Ink.gold).preferredColorScheme(.dark)
        .sheet(item: $wrong) { ReportPage(about: $0) }
    }
    @ViewBuilder private func say(_ who: String, _ text: String) -> some View {
        if who.isEmpty { Label(text, systemImage: "speaker.wave.2").font(Face.text(.callout)).foregroundStyle(Ink.hint) }
        else { VStack(alignment: .leading, spacing: 2) { Text(who).font(Face.text(.footnote)).foregroundStyle(Ink.hint); Text(text).font(Face.text(.body)).textSelection(.enabled) }.accessibilityElement(children: .combine) }
    }
}
