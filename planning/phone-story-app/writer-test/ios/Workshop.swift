// The front door: what do you want to make? Every maker is one case of Make and one route from here,
// and whatever it finishes goes on the Shelf.
import SwiftUI

enum Make: String, Codable, CaseIterable, Hashable, Sendable {
    case radio, pictures, audio, video
    var name: String { switch self { case .radio: "Radio drama"; case .pictures: "Pictures"; case .audio: "Just audio"; case .video: "Radio with video" } }
    var line: String {
        switch self {
        case .radio: "Your idea, today’s news, or a classic."
        case .pictures: "People, places and props."
        case .audio: "Your words, out loud."
        case .video: "The same show, with the cast on screen."
        }
    }
}

struct Workshop: View {
    @Environment(\.scenePhase) private var phase
    @State private var path: [Make] = []
    @State private var studio = Studio()
    @State private var reader = Reader()
    @State private var easel = Easel()
    @State private var models = false
    @State private var about = Trial.words.contains("about")
    @State private var screening: Screening?   // for tests
    @State private var sharing: ShelfItem?     // for tests
    @State private var wrong: Reported?        // for tests
    private let shelf = Shelf.shared

    var body: some View {
        NavigationStack(path: $path) {
            FrontDoor(studio: studio, reader: reader, easel: easel, models: $models, about: $about, path: $path)
                .navigationDestination(for: Make.self) { make in
                    Group {
                        switch make {
                        case .radio, .video: StudioView(studio: studio, make: make, drawing: easel.working, held: easel.working ? "A picture is being drawn. This opens up when it is done." : reader.working ? "The voices are busy reading. This opens up when they are done." : nil)
                        case .audio: ReadView(reader: reader, held: easel.working ? "A picture is being drawn. This opens up when it is done." : studio.stage == .making ? "Your show is using the voices. This opens up when it is done." : nil)
                        case .pictures: PicturesView(easel: easel, held: studio.stage == .making || studio.learning != nil || studio.mixing ? "Your show needs the whole phone. This opens up when it is done." : reader.working ? "The voices are busy reading. This opens up when they are done." : nil)
                        }
                    }
                    .toolbarBackground(.hidden, for: .navigationBar)
                }
        }
        .tint(Ink.gold).foregroundStyle(Ink.cream).preferredColorScheme(.dark)
        .onChange(of: path) { shelf.stop(); studio.onStage = path.last == .radio || path.last == .video; if !studio.onStage { studio.pause() } }
        .onChange(of: Set(shelf.items.map(\.id))) { _, kept in studio.forget(kept) }
        .sheet(isPresented: $models) { ModelsPage().presentationSizing(.page) }
        .sheet(isPresented: $about) { AboutPage().presentationSizing(.page) }
        .fullScreenCover(item: $screening) { TheaterView($0) }
        .sheet(item: $sharing) { ShareSheet(id: $0.id) }
        .sheet(item: $wrong) { ReportPage(about: $0) }
        .onAppear { Release.log(); Delivery.sweep() }
        .task { await Reports.shared.sendWaiting() }
        .onChange(of: phase) { if phase == .active { ModelStore.shared.refresh(); Task { await Reports.shared.sendWaiting() } } }
        .onAppear {
            PaintShop.shared.busy = { [studio, reader, easel] in
                studio.stage == .making || studio.learning != nil || studio.mixing ? "A show is being made. Painting opens up when it is done." : reader.working ? "The voices are busy reading. Painting opens up when they are done." : easel.working ? "A picture is being drawn. Painting opens up when it is done." : nil
            }
        }
        #if BENCH
        .task { await test() }
        #endif
    }

    #if BENCH
    /// For tests: "open pictures" opens that page, "read" reads a line aloud into the shelf ("clear" removes those),
    /// and "studio my_story 4_continue" makes that show; see Studio.test. Add "leave" to walk out and back in meanwhile.
    private func test() async {
        let words = Trial.words
        if let i = words.firstIndex(of: "open"), i + 1 < words.count, let make = Make(rawValue: words[i + 1]) { path = [make] }
        if words.contains("clear") {
            for item in shelf.items where item.title.hasPrefix("Good evening. This is the front") { shelf.delete(item.id) }
            print("CLEARED, \(shelf.items.count) left: \(shelf.items.map(\.title))"); print("TEST_DONE")
        }
        if words.contains("models") { models = true }
        // "paint Macbeth painted" paints that show for that look and keeps it on; add "fresh" to forget what was painted before, "halt" to stop partway and go on.
        // "wear Macbeth shadow" only changes the look.
        if let i = words.firstIndex(where: { $0 == "paint" || $0 == "wear" }), i + 2 < words.count, let item = shelf.items.first(where: { $0.kind == .radio && $0.title.hasPrefix(words[i + 1]) }), let look = Looks.shared.look(words[i + 2]) {
            shelf.direct(item.id)
            if words[i] == "paint" {
                if words.contains("fresh") { try? FileManager.default.removeItem(at: shelf.home(item.id).appending(path: "art/\(look.id)")) }
                if words.contains("halt") {
                    Task { while PaintShop.shared.done < 2 { try? await Task.sleep(for: .milliseconds(20)) }; PaintShop.shared.stop() }
                    print("HALTED, whole \(await PaintShop.shared.paint(item.id, look)), \(PaintShop.shared.done) of \(PaintShop.shared.total)")
                }
                print("PAINT whole \(await PaintShop.shared.paint(item.id, look)) \(PaintShop.shared.trouble)")
            }
            print("WEARS \(look.id) \(shelf.wear(item.id, look: look.id)), \(shelf.visuals(item.id)?.pictures.count { !$0.file.isEmpty } ?? -1) paintings")
            if !words.contains("watch"), !words.contains("film") { print("TEST_DONE") }
        }
        if let i = words.firstIndex(of: "watch"), i + 1 < words.count, let item = shelf.items.first(where: { $0.kind == .radio && $0.title.hasPrefix(words[i + 1]) }), let show = Screening(item.id) {   // "watch Macbeth 40 20": from second 40, for 20 seconds
            screening = show
            let from = i + 2 < words.count ? Double(words[i + 2]) ?? 0 : 0, span = i + 3 < words.count ? Double(words[i + 3]) ?? 20 : 20
            while !show.open, show.trouble.isEmpty { try? await Task.sleep(for: .milliseconds(50)) }
            let empty = memoryMB(); show.seek(from); try? await Task.sleep(for: .seconds(span))
            let took = await show.drawer?.took.sorted() ?? []
            if let mid = took.dropFirst(took.count / 2).first { print("DRAWN \(took.count) pictures in \(span) s, middle \(mid) ms, 95 in 100 under \(took[took.count * 95 / 100]) ms, worst \(took.last!) ms") }
            print("WATCHED '\(item.title)' to \(show.time) of \(show.reel.seconds), \(show.playing ? "playing" : "stopped") \(show.trouble), memory \(empty) then \(memoryMB()), peak \(memoryMB(peak: true)) MB, heat \(ProcessInfo.processInfo.thermalState.rawValue)"); print("TEST_DONE")
        }
        if let i = words.firstIndex(of: "film"), i + 1 < words.count, let item = shelf.items.first(where: { $0.kind == .radio && $0.title.hasPrefix(words[i + 1]) }), let reel = shelf.reel(item.id), let look = shelf.visuals(item.id), let sound = shelf.file(item.id) {   // the first 20 seconds as a movie, or all of it with "whole"
            let file = URL.documentsDirectory.appending(path: "film_test.mp4"), voices = shelf.voices(item.id), cues = item.cues, began = Date()
            let show = Showing(title: item.title, script: item.script, cues: cues, visuals: look, reel: reel, folder: shelf.home(item.id), loud: await Task.detached { Mouths.read(voices: voices, sound: sound, cues: cues) }.value)
            do { try await Task.detached { try await MovieMaker.make(show, sound: sound, to: file, length: words.contains("whole") ? nil : 20, captions: true) }.value
                print("FILMED '\(item.title)' in \(Date().timeIntervalSince(began)) s, \((try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? -1) bytes, peak \(memoryMB(peak: true)) MB")
            } catch { print("FILM_FAILED \(error)") }
            print("TEST_DONE")
        }
        if words.contains("heldback") { Stopped.note(Safety.shared.says("gore")) }   // as if the filter had just stopped a show
        if let i = words.firstIndex(of: "report"), i + 1 < words.count { wrong = shelf.items.first { $0.title.hasPrefix(words[i + 1]) }.map { Reported($0, from: "a test") } ?? .app("a test") }   // "report Macbeth", or "report app"
        if let i = words.firstIndex(of: "share"), i + 1 < words.count, let item = shelf.items.first(where: { $0.title.hasPrefix(words[i + 1]) }) {   // "share Macbeth tall": opens its Share sheet, and makes that movie when a shape is named
            sharing = item
            if let shape = Shape.allCases.first(where: { words.contains($0.rawValue) }) {
                if words.contains("cut") { Task { while MovieShop.shared.share < 0.1 { try? await Task.sleep(for: .milliseconds(20)) }; MovieShop.shared.stop() } }
                print("MOVIE_FILE \(await MovieShop.shared.make(item.id, shape, captions: true)?.lastPathComponent ?? "none") \(MovieShop.shared.trouble)")
            }
            print("TEST_DONE")
        }
        if words.contains("posters") { for item in shelf.items where item.script != nil && shelf.posterFile(item.id) == nil { await shelf.makePoster(item.id) }; print("TEST_DONE") }
        if words.contains("sharefolder") {   // the shared folder, with one of ours standing in for the one a person picks
            let store = ModelStore.shared, place = URL.documentsDirectory.appending(path: "pretend"), pieces = AIModel.nano.pieces
            func settle() async { while store.state(.nano) == .finishing { try? await Task.sleep(for: .milliseconds(20)) } }
            try? FileManager.default.removeItem(at: place); try? FileManager.default.createDirectory(at: place, withIntermediateDirectories: true)
            print("BEFORE \(store.state(.nano)) shared \(store.shared(.nano)) free \(store.free)")
            var began = Date(); await store.share(in: place); await settle(); print("SHARED \(store.state(.nano)) shared \(store.shared(.nano)) in \(Date().timeIntervalSince(began)) s, free \(store.free), at \(ModelStore.folder(.nano).path.components(separatedBy: "Documents/").last ?? "") \(store.shareTrouble)")
            await easel.draw("a lighthouse in a storm", with: .nano, seed: 3); print("DREW \(easel.pictures.compactMap { $0 }.count) of 4 from the shared folder \(easel.trouble)")
            began = Date(); await store.stopSharing(); print("HOME \(store.state(.nano)) shared \(store.shared(.nano)) in \(Date().timeIntervalSince(began)) s \(store.shareTrouble)")
            if let left = try? FileManager.default.subpathsOfDirectory(atPath: place.path) { print("LEFT \(left.count) \(left.filter { $0.hasSuffix(".json") || $0.hasSuffix(".txt") })") }
            // Found again by its content alone, after ours is gone. Then a folder with nothing we know in it.
            store.remove(.nano); began = Date(); print("ADOPT \(await store.adopt(from: place)) \(store.state(.nano)) in \(Date().timeIntervalSince(began)) s")
            // Another app's copy with one wrong byte must never be used.
            try? SharedModels.begin(place)
            if let found = SharedModels.find(pieces) {
                let file = found.appending(path: "decoder.onnx"); if var data = try? Data(contentsOf: file) { data[100] ^= 1; try? data.write(to: file) }
                print("DAMAGED found \(SharedModels.find(pieces) != nil), trusted \(SharedModels.check("nano", pieces, in: found))")
            }
            store.remove(.nano); SharedModels.end(); print("ADOPT_DAMAGED \(await store.adopt(from: place)) \(store.state(.nano))")
            if let found = try? FileManager.default.subpathsOfDirectory(atPath: place.path).first(where: { $0.hasSuffix("decoder.onnx") }), var data = try? Data(contentsOf: place.appending(path: found)) { data[100] ^= 1; try? data.write(to: place.appending(path: found)); print("MENDED \(await store.adopt(from: place)) \(store.state(.nano))") }
            SharedModels.end(); try? FileManager.default.removeItem(at: place); store.measure(); print("AFTER \(store.state(.nano)) free \(store.free)"); print("TEST_DONE")
        }
        if let i = words.firstIndex(of: "bench"), i + 2 < words.count, let item = shelf.items.first(where: { $0.title.hasPrefix(words[i + 2]) }) {   // "bench depth Macbeth": one contender from Bench.swift, with the models copied to Documents/bench/models
            let id = words[i + 1], home = URL.documentsDirectory.appending(path: "bench"), models = home.appending(path: "models"), folder = shelf.home(item.id)
            for (name, from) in [("looks.json", Bundle.main.url(forResource: "looks", withExtension: "json")), ("mini", Optional(ModelStore.folder(.mini))), ("nano", Optional(ModelStore.folder(.nano)))] {
                let link = models.appending(path: name); try? FileManager.default.removeItem(at: link)
                if let from { try? FileManager.default.createSymbolicLink(at: link, withDestinationURL: from) }
            }
            let score = await Task.detached { do { return await Bench.run(id, try BenchShow(folder, models: models, out: home.appending(path: "out/\(id)"))) } catch { var bad = BenchScore(); bad.trouble = "\(error)"; return bad } }.value
            print("BENCH \(score)"); print("TEST_DONE")
        }
        if let i = words.firstIndex(of: "fetch"), i + 1 < words.count, let model = AIModel.all.first(where: { $0.id == words[i + 1] }) {   // "fetch nano pause" stops partway once
            path = [.pictures]
            let store = ModelStore.shared
            if words.contains("again") { store.remove(model); print("REMOVED, \(store.state(model)) \(store.arrived[model.id] ?? -1) bytes") }
            store.download(model)
            if words.contains("pause") { while store.share(model) < 0.1, store.state(model) == .loading { try? await Task.sleep(for: .milliseconds(50)) }; store.pause(model); try? await Task.sleep(for: .seconds(2)); print("PAUSED at \(store.share(model)), \(store.state(model))"); store.download(model) }
            while store.state(model) == .loading || store.state(model) == .finishing { try? await Task.sleep(for: .milliseconds(100)) }
            print("FETCHED \(model.id) \(store.state(model)) \(store.trouble[model.id] ?? "") free \(store.free)"); print("TEST_DONE")
        }
        if let i = words.firstIndex(of: "draw"), i + 2 < words.count, let model = AIModel.pictures.first(where: { $0.id == words[i + 1] }) {   // the same drawing each time
            path = [.pictures]
            await easel.draw(words[i + 2], with: model, seed: 11)
            for (n, art) in easel.pictures.enumerated() { try? art?.pngData()?.write(to: .documentsDirectory.appending(path: "drawn_\(model.id)_\(n).png")) }
            if words.contains("keep") { easel.keep(0); print("KEPT \(easel.kept), \(shelf.items.count) on the shelf") }
            print("PEAK \(memoryMB(peak: true)) MB"); print("TEST_DONE")
        }
        if words.contains("safety") || words.contains("guard") { await runSafety(words) }
        if words.contains("read") {
            path = [.audio]
            await reader.read("Good evening. This is the front door of the workshop. Dr. Holt has 3 keys, and none of them fit!", voice: .george)
            print("TEST_DONE")
        }
        if words.contains("leave") {   // goes back to the front door for a while in the middle of the show
            Task { try? await Task.sleep(for: .seconds(30)); path = []; try? await Task.sleep(for: .seconds(12)); path = [.radio] }
        }
        if words.contains("studio") { path = [.radio]; await studio.test() }
    }
    #endif
}

private struct FrontDoor: View {
    let studio: Studio, reader: Reader, easel: Easel
    @Binding var models: Bool
    @Binding var about: Bool
    @Binding var path: [Make]
    private let shelf = Shelf.shared
    @ScaledMetric(relativeTo: .largeTitle) private var big = 43
    @State private var wide: CGFloat = 0
    @Environment(\.dynamicTypeSize) private var type

    var body: some View {
        ScrollViewReader { page in ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text(wide > 640 && !type.isAccessibilitySize ? "What do you want to make?" : "What do you\nwant to make?").textCase(.uppercase).font(mono(min(big, 60), .black)).lineSpacing(-6)
                    .lineLimit(type.isAccessibilitySize ? nil : 2).minimumScaleFactor(0.5).foregroundStyle(Ink.gold).padding(.top, 8).padding(.bottom, 6)
                    .accessibilityAddTraits(.isHeader)
                if studio.stage != .making { ForEach(studio.drafts) { draft in Unfinished(title: draft.script.title, busy: reader.working || easel.working || studio.mixing, finish: { studio.finishDraft(draft); path.append(.radio) }, drop: { studio.dropDraft(draft) }) } }
                let pair = type.isAccessibilitySize ? AnyLayout(VStackLayout(spacing: 12)) : AnyLayout(HStackLayout(spacing: 12)), across = wide > 640 && !type.isAccessibilitySize
                door(.radio)
                if across { HStack(spacing: 12) { door(.pictures); door(.video); door(.audio, stacked: true) }.fixedSize(horizontal: false, vertical: true) }   // an iPad, or an iPhone Duo that is open
                else { door(.audio); pair { door(.pictures); door(.video) }.fixedSize(horizontal: false, vertical: true) }
                row("cpu", "The AI inside", "See which models do the work, and add more.") { models = true }
                ShelfList { path.append(.radio) }.padding(.top, 12).id("shelf")
                row("info.circle", "About", "Version \(Release.number), privacy and thanks.") { about = true }.padding(.top, 12)
            }.page(1100)
        }.onGeometryChange(for: CGFloat.self) { $0.size.width } action: { wide = $0 }
        .onAppear { if Trial.words.contains("shelf") { page.scrollTo("shelf", anchor: .top) } }   // for tests
        }
        .background(Ink.night.ignoresSafeArea())
        .toolbar(.hidden, for: .navigationBar)
    }

    private func row(_ icon: String, _ name: String, _ line: String, _ act: @escaping () -> Void) -> some View {
        Button(action: act) {
            HStack(spacing: 12) {
                Image(systemName: icon).font(Face.text(.title2)).foregroundStyle(Ink.gold).frame(minWidth: 30).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) { Text(name).font(Face.text(.headline)); Text(line).font(Face.text(.subheadline)) }
                Spacer(minLength: 0)
                Image(systemName: "chevron.right").font(Face.text(.callout, bold: true)).foregroundStyle(Ink.gold).accessibilityHidden(true)
            }.multilineTextAlignment(.leading).padding(14).contentShape(Rectangle())
        }.buttonStyle(Press())
    }
    private func door(_ make: Make, stacked: Bool = false) -> some View {
        NavigationLink(value: make) { Door(make: make, news: news(make), stacked: stacked) }.buttonStyle(Press())
    }

    /// What a maker is up to while you are out here.
    private func news(_ make: Make) -> String? {
        switch make {
        case .radio where studio.stage == .making: "Making it now: \(Int(studio.writeShare * 30 + studio.voiceShare * 70))%"
        case .radio where studio.stage == .ready: "\(studio.title) is ready"
        case .audio where reader.working: "Reading: \(reader.done) of \(reader.total)"
        case .pictures where easel.working: "Drawing: \(easel.done) of 4"
        default: nil
        }
    }
}

/// A story that was written but never recorded, because the app was closed in the middle.
private struct Unfinished: View {
    let title: String, busy: Bool, finish: () -> Void, drop: () -> Void
    @State private var asking = false
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("“\(title)” is written, but the voices never finished.").font(Face.text(.headline))
            HStack(spacing: 10) {
                Button(action: finish) { Text("Finish it").frame(maxWidth: .infinity) }.buttonStyle(Big()).disabled(busy).accessibilityLabel("Finish it: \(title)")
                Button { asking = true } label: { Text("Throw away") }.buttonStyle(Big(quiet: true)).accessibilityLabel("Throw away \(title)")
            }
        }.padding(14).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
        .confirmationDialog("Throw away “\(title)”? This can’t be undone.", isPresented: $asking, titleVisibility: .visible) { Button("Throw away", role: .destructive, action: drop) }
    }
}

private struct Press: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var calm
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.scaleEffect(configuration.isPressed && !calm ? 0.97 : 1).opacity(configuration.isPressed ? 0.85 : 1)
            .animation(.snappy(duration: 0.18), value: configuration.isPressed)
            .sensoryFeedback(.impact(weight: .light), trigger: configuration.isPressed) { _, down in down }
    }
}

/// One choice. Radio drama is the main event, and the rest come after it.
private struct Door: View {
    let make: Make, news: String?, stacked: Bool   // stacked: a narrow card in a row of them
    @Environment(\.dynamicTypeSize) private var type
    private var lead: Bool { make == .radio }

    var body: some View {
        let big = type.isAccessibilitySize
        Group {
            if lead {
                // Like a film poster: the words sit on the dark foot of the picture. Very large words go under it instead.
                if big { VStack(alignment: .leading, spacing: 0) { FrontScene().frame(height: 190); words.padding(16) } } else {
                    FrontScene().frame(height: 300).overlay(alignment: .bottomLeading) {
                        words.padding(16).padding(.top, 70).frame(maxWidth: .infinity, alignment: .leading)
                            .background(LinearGradient(stops: [.init(color: Ink.night.opacity(0), location: 0), .init(color: Ink.night.opacity(0.88), location: 0.5), .init(color: Ink.night, location: 1)], startPoint: .top, endPoint: .bottom))
                    }
                }
            } else {
                let plan = make == .audio && !big && !stacked ? AnyLayout(HStackLayout(spacing: 16)) : AnyLayout(VStackLayout(alignment: .leading, spacing: 10))
                plan {
                    switch make {
                    case .audio: Scope(ink: Ink.gold).frame(width: big || stacked ? nil : 96, height: stacked ? 76 : 44).frame(maxHeight: stacked ? .infinity : nil).accessibilityHidden(true)
                    case .pictures: FrontPictures()
                    default: FrontLooks()
                    }
                    words
                }.padding(14)
            }
        }
        .multilineTextAlignment(.leading)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(lead ? Ink.velvet : Ink.panel).clipShape(RoundedRectangle(cornerRadius: 14))
        .contentShape(RoundedRectangle(cornerRadius: 14))
        .accessibilityElement(children: .combine)
    }
    private var words: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(make.name).font(Face.head(lead ? .title : .title3)).lineLimit(3).fixedSize(horizontal: false, vertical: true).foregroundStyle(Ink.gold)
            Text(news ?? make.line).font(Face.text(lead ? .body : .subheadline)).fontWeight(news == nil ? .regular : .bold)
                .foregroundStyle(Ink.cream).fixedSize(horizontal: false, vertical: true)
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// A voice, as a line that never stops moving.
private struct Scope: View {
    let ink: Color
    @Environment(\.accessibilityReduceMotion) private var calm
    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 24, paused: calm)) { clock in
            let t = calm ? 1.3 : clock.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 3600)
            Canvas { c, size in
                var line = Path()
                for i in 0...80 {
                    let u = Double(i) / 80, y = sin(u * 19 - t * 5) * sin(u * .pi) * (0.55 + 0.4 * sin(t * 1.3 + u * 4)), p = CGPoint(x: u * size.width, y: size.height * (0.5 - 0.46 * y))
                    if i == 0 { line.move(to: p) } else { line.addLine(to: p) }
                }
                c.stroke(line, with: .color(ink), style: StrokeStyle(lineWidth: 3.5, lineCap: .round, lineJoin: .round))
            }
        }
    }
}

/// Pictures Mini Pixel Art drew on an iPhone 16 Pro, 16 by 16.
@MainActor enum Sprite {
    private static var seen: [String: UIImage] = [:]
    static func image(_ name: String) -> UIImage? {
        if let hit = seen[name] { return hit }
        let made = UIImage(contentsOfFile: Bundle.main.bundleURL.appending(path: "art/" + (name.contains(".") ? name : name + ".png")).path)
        seen[name] = made
        return made
    }
}

struct ShelfList: View {
    var added: () -> Void = {}
    @State private var wrong: Reported?
    private let shelf = Shelf.shared
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Your shelf").font(Face.head(.title2)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
            if !shelf.trouble.isEmpty { Text(shelf.trouble).font(Face.text(.callout)).foregroundStyle(Ink.red) }
            if shelf.items.isEmpty, shelf.held.isEmpty, shelf.checking.isEmpty { Text("Everything you finish is kept here.").font(Face.text(.body)) }
            if !shelf.checking.isEmpty { Text("\(shelf.checking.count) older \(shelf.checking.count == 1 ? "one is" : "ones are") being checked with the new safety rules. What passes comes back here by itself.").font(Face.text(.callout)) }
            ForEach(shelf.held + shelf.checking) { item in   // without its name, which may be the reason
                let waits = shelf.checking.contains { $0.id == item.id }
                HStack {
                    Label(waits ? "Waiting for the safety check" : "Held back by the safety rules", systemImage: waits ? "hourglass" : "hand.raised").font(Face.text(.callout)).frame(maxWidth: .infinity, alignment: .leading)
                    Button("Delete", role: .destructive) { withAnimation(.snappy) { shelf.delete(item.id) } }.font(Face.text(.callout, bold: true)).foregroundStyle(Ink.red).frame(minWidth: 52, minHeight: 44)
                }.padding(12).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
            }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 320), spacing: 10, alignment: .top)], spacing: 10) { ForEach(shelf.items) { ShelfRow(item: $0, added: added) { wrong = $0 } } }
        }.sheet(item: $wrong) { ReportPage(about: $0) }   // not in a row, which goes away when its show is deleted
    }
}

struct ShelfRow: View {
    let item: ShelfItem
    var added: () -> Void = {}   // a script changed from this one is ready to be performed
    var report: (Reported) -> Void
    private let shelf = Shelf.shared
    @State private var asking = false
    @State private var looking = false
    @State private var watching: Screening?
    @State private var sharing = false
    @State private var reading = false
    @State private var changing: Pages?
    @State private var file: URL?       // a copy under its own title, to hand to other apps
    @SceneStorage("bank") private var bankID = ""
    private var about: String {
        let length = Duration.seconds(item.seconds).formatted(.time(pattern: .minuteSecond))
        return switch item.kind {
        case .pictures: "Drawn by \(item.model ?? "AI")"
        case .audio: "Read by \(item.cues.first?.who ?? "a voice"), \(length)"
        default: "\(item.kind.name), \(length)"
        }
    }
    private var live: Bool { shelf.onAir == item.id && shelf.playing }
    @Environment(\.dynamicTypeSize) private var type
    private var postered: Bool { item.kind == .radio && !type.isAccessibilitySize && shelf.posterFile(item.id) != nil }   // very large words need the room
    private func watch() { shelf.stop(); watching = Screening(item.id) }
    private func playing(_ size: CGFloat) -> some View {
        Button { shelf.toggle(item.id) } label: {
            Image(systemName: live ? "pause.fill" : "play.fill").font(.system(size: 20)).foregroundStyle(Ink.night)
                .contentTransition(.symbolEffect(.replace)).frame(width: size, height: size).background(Circle().fill(Ink.gold))
        }.buttonStyle(Press()).accessibilityLabel(live ? "Pause \(item.title)" : "Play \(item.title)")
    }

    var body: some View {
        HStack(spacing: 12) {
            if item.kind == .pictures, let file = shelf.file(item.id) {
                Button { looking = true } label: {
                    AsyncImage(url: file) { $0.resizable().scaledToFill() } placeholder: { Ink.mat }.frame(width: 48, height: 48).background(Ink.mat).clipShape(RoundedRectangle(cornerRadius: 10))
                }.buttonStyle(Press()).accessibilityLabel("Show \(item.title)").sheet(isPresented: $looking) { PictureSheet(item: item, file: file) }.onAppear { if Trial.words.contains("bigpicture"), item.id == shelf.items.first?.id { looking = true } }   // for tests
            } else if postered {
                Button { watch() } label: { PosterPicture(id: item.id).frame(width: 74, height: 111).clipShape(RoundedRectangle(cornerRadius: 8)) }.buttonStyle(Press()).accessibilityHidden(true)   // the Watch button beside it does the same
            } else { playing(48) }
            VStack(alignment: .leading, spacing: 4) {
                Text(item.title).font(Face.text(.headline)).lineLimit(type.isAccessibilitySize ? nil : 3).minimumScaleFactor(0.6)
                Text(about).fixedSize(horizontal: false, vertical: true).font(Face.text(.subheadline)).foregroundStyle(Ink.cream.opacity(0.8))
                if item.reported != nil { Label("Reported", systemImage: "flag.fill").font(Face.text(.footnote, bold: true)).foregroundStyle(Ink.red) }
                if item.kind == .radio {   // under the title, where it always has room for its whole name
                    HStack(spacing: 10) {
                        if postered { playing(44) }
                        Button { watch() } label: { Group { if type.isAccessibilitySize { Text("Watch") } else { Label("Watch", systemImage: "play.tv") } }.font(Face.text(.callout, bold: true)).lineLimit(1).minimumScaleFactor(0.5).foregroundStyle(Ink.gold).padding(.horizontal, 14).frame(minHeight: 44).background(RoundedRectangle(cornerRadius: 12).fill(Ink.velvet)) }
                            .buttonStyle(Press()).accessibilityLabel("Watch \(item.title)").fullScreenCover(item: $watching) { TheaterView($0) }
                    }.padding(.top, 4)
                }
                if shelf.onAir == item.id {
                    TimelineView(.periodic(from: .now, by: 0.2)) { clock in
                        ProgressView(value: min(1, shelf.share(item.id))).tint(Ink.gold).accessibilityHidden(true)
                            .onChange(of: clock.date) { shelf.noticeEnd() }
                    }
                }
            }.frame(maxWidth: .infinity, alignment: .leading)
            Menu {
                if item.kind == .radio { Button("Share", systemImage: "square.and.arrow.up") { shelf.stop(); sharing = true } }
                else if shelf.shrinking.contains(item.id) { Text("Getting ready to share") }
                else if let file { ShareLink(item: file) { Label("Share", systemImage: "square.and.arrow.up") } }
                if item.script != nil { Button("Read the script", systemImage: "doc.text") { reading = true } }
                Button("Report a problem", systemImage: "flag") { shelf.stop(); report(Reported(item, from: "the shelf") { withAnimation(.snappy) { shelf.delete(item.id) } }) }
                Button("Delete", systemImage: "trash", role: .destructive) { asking = true }
            } label: { Image(systemName: "ellipsis").font(.system(size: 20)).foregroundStyle(Ink.gold).frame(width: 44, height: 44).contentShape(Rectangle()) }
                .accessibilityLabel("More for \(item.title)")
        }
        .padding(12).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
        .task(id: shelf.shrinking.contains(item.id)) { if item.kind != .radio, !shelf.shrinking.contains(item.id) { file = shelf.file(item.id).flatMap { Delivery.copy($0, item.title) } } }
        .sheet(isPresented: $sharing) { ShareSheet(id: item.id) }
        .sheet(isPresented: $reading) { if let script = item.script { ScriptSheet(script: script, item: item) { pages in Task { try? await Task.sleep(for: .seconds(0.7)); changing = pages } } } }
        .sheet(item: $changing) { AddBank($0) { bankID = $0; added() } }
        .confirmationDialog("Delete “\(item.title)”? This can’t be undone.", isPresented: $asking, titleVisibility: .visible) {
            Button("Delete", role: .destructive) { withAnimation(.snappy) { shelf.delete(item.id) } }
        }
    }
}
