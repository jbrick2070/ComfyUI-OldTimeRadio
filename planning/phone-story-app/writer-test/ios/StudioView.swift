// The screen: pick an idea, watch the work log perform, then hear the show.
// Purple and gold, one giant live line that shrinks away as new ones land, after LogBlaster.
import SwiftUI

/// Deep purple with a worn, brassy gold.
enum Ink {
    private static func hex(_ v: UInt32) -> Color { Color(red: Double(v >> 16) / 255, green: Double(v >> 8 & 255) / 255, blue: Double(v & 255) / 255) }
    static let night = hex(0x170A2B), panel = hex(0x2A1649), velvet = hex(0x4B2A85), mat = hex(0x5A4389)   // from the back forward; mat goes behind sprites
    static let gold = hex(0xDDB65C), cream = hex(0xF1E7D3), hint = hex(0xB5A6CC), red = hex(0xFF9A8A)
    static let sealed = hex(0x7A6594)
}

struct StudioView: View {
    let studio: Studio
    var make = Make.radio   // .video puts Watch first
    let drawing: Bool   // the picture AI has the phone, so the band waits
    let held: String?   // why it has to wait, when something else needs the phone
    @SceneStorage("idea") private var idea = ""
    @SceneStorage("bank") private var bankID = ""
    @State private var offers: [Offer] = []
    @State private var library = Banks.shared
    @State private var adding = Trial.words.contains("addbank")
    @State private var deleting = false
    @State private var changing: Change?
    @State private var reading = false
    @State private var wrong: Reported?
    @State private var sharing = false
    @State private var before = ""        // what was in the box before a sample took its place
    struct Change: Identifiable { let id = UUID(); let pages: Pages, replacing: String? }
    @State private var watching: Screening?
    @State private var news = News.none
    @State private var settling = false   // the list just changed, so a tap may have been meant for the old one
    private enum News { case none, asking, today, saved }
    @Environment(\.dynamicTypeSize) private var type
    @FocusState private var typing: Bool
    @Environment(\.accessibilityReduceMotion) private var calm

    var body: some View {
        ZStack {
            Ink.night.ignoresSafeArea()
            if studio.stage == .home { home } else { stage }
        }
        .statusBarHidden(studio.stage != .home)
        .sheet(item: $wrong) { ReportPage(about: $0) }   // out here, so deleting the show does not pull the page away from under it
    }

    private var home: some View {
        ScrollViewReader { page in ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text(make.name).textCase(.uppercase).font(Face.head(.largeTitle)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                Text("Where does the story come from?").font(Face.text(.title3, bold: true))
                LazyVGrid(columns: type.isAccessibilitySize ? [GridItem(.flexible())] : [GridItem(.adaptive(minimum: 158), spacing: 12, alignment: .top)], spacing: 12) {
                    ForEach(banks) { bank in BankTile(bank: bank, chosen: bank.id == self.bank?.id) { typing = false; bankID = bank.id; show(page) } }
                    Tile(icon: "plus", name: "Add your own", line: "Your ideas, a website’s news, or a script.", chosen: false) { typing = false; adding = true }
                }
                if let held { Text(held).font(Face.text(.callout)) }
                Color.clear.frame(height: 0).id("choices").accessibilityHidden(true)
                if let bank { choices(bank) }
            }.page()
        }.scrollDismissesKeyboard(.interactively)
        .onChange(of: bankID, initial: true) { deal() }
        .task(id: bankID) { await catchUp() }
        .sheet(isPresented: $adding) { AddBank { library = Banks.shared; bankID = $0; show(page) } }
        .sheet(item: $changing) { AddBank($0.pages, replacing: $0.replacing) { library = Banks.shared; bankID = $0; show(page) } }
        .onAppear { if Trial.words.contains("open"), let asked = banks.first(where: { Trial.words.contains($0.id) }) { bankID = asked.id; show(page) } }   // "open radio classics", for tests
        .sensoryFeedback(.selection, trigger: bankID)
        }
    }
    /// Brings what the chosen bank has into sight, with the tiles still showing above it.
    private func show(_ page: ScrollViewProxy) {
        Task {
            try? await Task.sleep(for: .seconds(0.1))   // the new list has to be on the page first
            withAnimation(calm ? nil : .snappy) { page.scrollTo("choices", anchor: UnitPoint(x: 0, y: 0.35)) }
        }
    }

    private var banks: [Bank] { library.all.filter { $0.makes.contains(Make.radio.rawValue) } }
    private var bank: Bank? { banks.first { $0.id == bankID } ?? banks.first }
    private func deal() { offers = bank.flatMap { try? library.offers($0) } ?? [] }
    /// Shows what the phone already has, then swaps in today's news when it comes.
    private func catchUp() async {
        guard let bank, bank.source == .feed else { news = .none; return }
        news = .asking
        let came = await library.refresh(bank)
        guard !Task.isCancelled else { return }
        news = came ? .today : .saved
        let old = offers.map(\.id)
        guard came else { return }
        withAnimation(calm ? nil : .snappy) { deal() }
        guard offers.map(\.id) != old else { return }
        settling = true
        try? await Task.sleep(for: .seconds(0.7))
        settling = false
    }
    private func heading(_ bank: Bank) -> String {
        switch bank.source {
        case .typed: "Or start from one of these"
        case .dealt: "Tap a card to start"
        case .feed: news == .asking ? "Getting today’s headlines" : news == .saved ? "No news came in. These were saved earlier." : "Tap a headline to start"
        default: "Tap one to start"
        }
    }

    /// What the chosen bank has. How it looks depends only on the kind of source, so a new bank needs nothing here.
    @ViewBuilder private func choices(_ bank: Bank) -> some View {
        let stuck = held ?? (bank.writer.usesAI ? Pen.why : nil)
        if held == nil, let stuck { Text(stuck).font(Face.text(.callout)).padding(14).frame(maxWidth: .infinity, alignment: .leading).background(RoundedRectangle(cornerRadius: 14).fill(Ink.velvet)) }
        if bank.source == .typed {
            let why = Safety.shared.held(idea)?.words
            TextField("Story idea", text: $idea, prompt: Text(bank.prompt).foregroundStyle(Ink.hint), axis: .vertical)
                .lineLimit(3...6).font(Face.text(.body)).focused($typing).padding(14)
                .background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
                .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(typing ? Ink.gold : Ink.velvet, lineWidth: 2))
            HStack {
                Text(why ?? "Say who is in it and what goes wrong. NAMES in capitals are kept.").font(Face.text(.footnote)).foregroundStyle(why == nil ? Ink.cream : Ink.red)
                Spacer()
                if !before.isEmpty { Button("Undo") { idea = before; before = "" }.font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minWidth: 52, minHeight: 44) }
                else if !idea.isEmpty { Button("Clear") { before = idea; idea = "" }.font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minWidth: 52, minHeight: 44) }
            }
            Button { typing = false; studio.start(bank, idea) } label: { Text("Make the show").frame(maxWidth: .infinity) }
                .buttonStyle(Big()).disabled(stuck != nil || why != nil || idea.trimmingCharacters(in: .whitespacesAndNewlines).count < 8)
        }
        HStack {
            Text(heading(bank)).font(Face.text(.headline))
            Spacer()
            if bank.source == .dealt { Button("Deal again", systemImage: "shuffle") { withAnimation(calm ? nil : .snappy) { deal() } }.font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minHeight: 44) }
            if bank.source == .feed, news == .asking { ProgressView().tint(Ink.gold).accessibilityHidden(true) }
        }
        ForEach(offers) { offer in
            Button { if bank.source == .typed { typing = false; if idea != offer.title { before = idea }; idea = offer.title } else { studio.start(bank, offer.id) } } label: {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(offer.title).font(Face.text(offer.line.isEmpty ? .callout : .headline))
                        if !offer.line.isEmpty { Text(offer.line).font(Face.text(.subheadline)) }
                    }.multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading)
                    Image(systemName: bank.source == .typed ? "arrow.up.left" : "chevron.right").font(Face.text(.callout, bold: true)).foregroundStyle(Ink.gold).accessibilityHidden(true)
                }.padding(14).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel)).contentShape(Rectangle())
            }.buttonStyle(.plain).disabled(stuck != nil).allowsHitTesting(!settling)
        }
        if library.isOwn(bank) {
            if let pages = OwnBanks.pages(bank) { Button("Change \(bank.name)", systemImage: "pencil") { changing = Change(pages: pages, replacing: bank.id) }.font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minHeight: 44) }
            Button("Delete \(bank.name)", systemImage: "trash", role: .destructive) { deleting = true }.font(Face.text(.headline)).foregroundStyle(Ink.red).frame(minHeight: 44)
                .confirmationDialog("Delete \(bank.name)? Shows you made from it stay on your shelf.", isPresented: $deleting, titleVisibility: .visible) {
                    Button("Delete", role: .destructive) { try? OwnBanks.delete(bank.id); Banks.reload(); library = Banks.shared; bankID = "" }
                }
        }
        Text(bank.credit).font(Face.text(.footnote))
        ModelCredits(models: bank.writer.usesAI ? [.writer, .voices, .band] : [.voices, .band]).padding(.top, 10)
    }

    private var stage: some View {
        VStack(spacing: 0) {
            TimelineView(.animation(minimumInterval: 1 / 30)) { clock in
                GeometryReader { box in
                    let now = clock.date, since = max(0, now.timeIntervalSince(studio.hitAt))
                    let hit = calm ? 0 : studio.hitSize * exp(-since * 2.2)
                    Canvas { context, size in Performance(studio: studio, now: now, calm: calm).draw(context, size) }
                        .layerEffect(ShaderLibrary.glass(.float2(box.size), .float(calm ? 0 : now.timeIntervalSince(studio.began)),
                                                         .float(hit), .float(min(since, 2)), .float(calm ? 0 : studio.level)), maxSampleOffset: CGSize(width: 30, height: 30))
                }
                .onChange(of: clock.date) { studio.noticeEnd() }
            }
            .accessibilityElement()
            .accessibilityLabel(spoken)
            controls
        }
    }

    private var spoken: String {
        switch studio.stage {
        case .making: "Making the show. Writing \(Int(studio.writeShare * 100)) percent. \(studio.takes) lines voiced. \(studio.log.last.map { $0.text.contains("█") ? "Writing the sealed ending." : $0.text } ?? "")"
        case .failed: studio.failure
        case _ where studio.playing: "Playing \(studio.title). \(studio.cue(at: studio.playTime).map { $0.who.isEmpty ? $0.text : "\($0.who) speaking." } ?? "")"
        case _ where studio.playTime > 0: "\(studio.title), paused."
        default: "\(studio.title) is ready to play."
        }
    }

    private var watch: some View {
        Button { studio.pause(); watching = Screening(studio.shelfID) } label: { Label("Watch", systemImage: "play.tv").frame(maxWidth: make == .video ? .infinity : nil) }
            .buttonStyle(Big(quiet: make != .video)).disabled(studio.mixing || studio.learning != nil || !studio.unkept.isEmpty)
            .fullScreenCover(item: $watching) { TheaterView($0) }
    }

    private func clock(_ t: Double) -> String { String(format: "%d:%02d", Int(t) / 60, Int(t) % 60) }

    @ViewBuilder private var controls: some View {
        if studio.stage == .making {
            Button(studio.stopping ? "Stopping…" : "Stop") { studio.cancel() }
                .font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minWidth: 120, minHeight: 44).disabled(studio.stopping)
        }
        if studio.stage == .ready {
            TimelineView(.periodic(from: .now, by: 0.25)) { _ in
                HStack(spacing: 12) {
                    Text(clock(studio.playTime))
                    Slider(value: Binding(get: { studio.playTime }, set: { studio.seek($0) }), in: 0...max(1, studio.length)).tint(Ink.gold)
                        .accessibilityLabel("Place in the show").accessibilityValue(clock(studio.playTime))
                    Text(clock(studio.length))
                }.font(Face.clock).dynamicTypeSize(...DynamicTypeSize.accessibility2).padding(.horizontal, 20).frame(minHeight: 44)
            }
            Row(spacing: 10) {
                Text("Music").font(Face.text(.headline)).lineLimit(1).minimumScaleFactor(0.6)
                Picker("Music", selection: Binding(get: { studio.learning ?? studio.music }, set: { studio.change(to: $0) })) {
                    ForEach(studio.styles, id: \.self) { Text($0.rawValue) }
                }.pickerStyle(.menu).tint(Ink.gold).fixedSize().disabled(studio.mixing || drawing)
                Spacer(minLength: 0).frame(maxHeight: 1)
                if studio.learning != nil {
                    Text("\(Int(studio.bandShare * 100))%").font(Face.text(.callout)).monospacedDigit().accessibilityLabel("Making the new music, \(Int(studio.bandShare * 100)) percent")
                    ProgressView(value: studio.bandShare).tint(Ink.gold).frame(width: 60).accessibilityHidden(true)
                }
            }.padding(.horizontal, 20).frame(minHeight: 44).dynamicTypeSize(...DynamicTypeSize.accessibility3)   // twice the usual size and more; any larger and the name of the music is wider than the phone
            if let origin = studio.script?.origin, let link = URL(string: origin.link) {
                Link(destination: link) { Label("The real news, from \(origin.outlet)", systemImage: "arrow.up.right.square").font(Face.text(.callout)).multilineTextAlignment(.leading) }.foregroundStyle(Ink.gold).padding(.horizontal, 20).frame(minHeight: 44)
            }
            ViewThatFits(in: .horizontal) { HStack(spacing: 24) { extras }; VStack(spacing: 8) { extras }}.font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minHeight: 44).dynamicTypeSize(...DynamicTypeSize.accessibility3)
            .sheet(isPresented: $sharing) { ShareSheet(id: studio.shelfID) }
            .sheet(isPresented: $reading) { if let script = studio.script { ScriptSheet(script: script, item: kept) { pages in studio.home(); Task { try? await Task.sleep(for: .seconds(0.7)); changing = Change(pages: pages, replacing: nil) } } } }
            ForEach([studio.failure, studio.unkept].filter { !$0.isEmpty }, id: \.self) { Text($0).font(Face.text(.callout)).foregroundStyle(Ink.red).padding(.horizontal, 16) }
        }
        if studio.stage == .failed, studio.script != nil || studio.heldBack { ReportButton { report() } }
        if studio.stage == .ready || studio.stage == .failed {
            ViewThatFits(in: .horizontal) { HStack(spacing: 12) { choices }; VStack(spacing: 10) { choices } }.padding(.horizontal, 16).padding(.vertical, 10)   // very large text stacks them
        }
    }
    /// This show on the shelf, if it could be kept.
    private var kept: ShelfItem? { Shelf.shared.items.first { $0.id == studio.shelfID } }
    private func report() { wrong = kept.map { item in Reported(item, from: "the show") { Shelf.shared.delete(item.id) } } ?? Reported(studio.script, title: studio.title, from: studio.heldBack ? "the page where the filter stopped a show" : "the show") }
    @ViewBuilder private var extras: some View {
        if studio.script != nil { Button("Script", systemImage: "doc.text") { reading = true } }
        Button("Share", systemImage: "square.and.arrow.up") { studio.pause(); sharing = true }.disabled(studio.mixing || studio.learning != nil || !studio.unkept.isEmpty)
        Button("Report", systemImage: "flag") { studio.pause(); report() }.disabled(studio.mixing || studio.learning != nil).accessibilityLabel("Report a problem")
    }
    @ViewBuilder private var choices: some View {
        if studio.stage == .ready {
            if make == .video { watch }
            Button { studio.playing ? studio.pause() : studio.play() } label: {
                Label(studio.playing ? "Pause" : make == .video ? "Listen" : "Play", systemImage: studio.playing ? "pause.fill" : "play.fill").frame(maxWidth: make == .video ? nil : .infinity)
            }.buttonStyle(Big(quiet: make == .video)).disabled(studio.mixing)
            if make != .video { watch.layoutPriority(1) }   // Play takes whatever room is left
        }
        if studio.stage == .failed, !studio.heldBack { Button { studio.again() } label: { Text("Try again").frame(maxWidth: .infinity) }.buttonStyle(Big()) }
        Button { studio.home() } label: { Text("New show") }.buttonStyle(Big(quiet: true)).disabled(studio.mixing).layoutPriority(1)
    }
}

/// One place stories come from.
private struct BankTile: View {
    let bank: Bank, chosen: Bool, pick: () -> Void
    var body: some View { Tile(icon: bank.icon, name: bank.name, line: bank.line, chosen: chosen, pick: pick) }
}

private struct Tile: View {
    let icon: String, name: String, line: String, chosen: Bool, pick: () -> Void
    var body: some View {
        Button(action: pick) {
            VStack(alignment: .leading, spacing: 6) {
                Image(systemName: icon).font(Face.text(.title2)).foregroundStyle(Ink.gold).frame(height: 28).accessibilityHidden(true)
                Text(name).font(Face.text(.headline))
                Text(line).font(Face.text(.subheadline)).fixedSize(horizontal: false, vertical: true)
            }
            .multilineTextAlignment(.leading).padding(14).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(RoundedRectangle(cornerRadius: 14).fill(chosen ? Ink.velvet : Ink.panel))
            .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Ink.gold.opacity(chosen ? 1 : 0), lineWidth: 2))
            .contentShape(Rectangle())
        }.buttonStyle(.plain).accessibilityAddTraits(chosen ? .isSelected : [])
    }
}

struct Big: ButtonStyle {
    var quiet = false
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.font(Face.text(.headline)).lineLimit(2).minimumScaleFactor(0.7).padding(.horizontal, 14).frame(minHeight: 52)
            .foregroundStyle(!enabled ? Ink.cream.opacity(0.75) : quiet ? Ink.gold : Ink.night)
            .background(RoundedRectangle(cornerRadius: 14).fill(!enabled ? Ink.velvet.opacity(0.6) : quiet ? Ink.panel : Ink.gold))
            .opacity(configuration.isPressed ? 0.7 : 1)
    }
}

/// Draws one frame. Everything on it comes from the Studio: no made-up progress.
@MainActor private struct Performance {
    let studio: Studio, now: Date, calm: Bool

    func draw(_ c: GraphicsContext, _ size: CGSize) {
        c.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Ink.night))
        let edge: CGFloat = 20, wide = size.width - edge * 2
        rain(c, size)
        if studio.playing || (studio.stage == .ready && studio.playTime > 0) { return performance(c, size, edge, wide) }
        let top = header(c, edge, wide)
        let making = studio.stage == .making, open = making ? takeover : 0
        let floor = size.height - (making ? 176 + (min(330, size.height * 0.5) - 120) * open : 60)
        cascade(c, CGRect(x: edge, y: top, width: wide, height: floor - top - 16), size: 1 - 0.42 * open)
        if making { booth(c, CGRect(x: edge, y: floor, width: wide, height: size.height - 56 - floor), open) }
        meters(c, CGPoint(x: edge, y: size.height - 34), wide)
    }

    /// 0 while writing, then 1: the script is done and the voice booth takes the stage.
    private var takeover: Double {
        let t = min(1, max(0, now.timeIntervalSince(studio.writtenAt) / 0.45))
        return calm ? (t > 0 ? 1 : 0) : t * t * (3 - 2 * t)
    }

    /// The very sounds Kokoro was just given, falling behind everything.
    private func rain(_ c: GraphicsContext, _ size: CGSize) {
        let said = studio.stage == .ready ? studio.cue(at: studio.playTime)?.sounds ?? "" : studio.sounds
        let symbols = Array(said.filter { $0 != " " })
        guard !symbols.isEmpty, !calm else { return }
        let t = now.timeIntervalSince(studio.began)
        for column in 0..<11 {
            let speed = 46 + Double((column * 37) % 50), x = (CGFloat(column) + 0.5) * size.width / 11
            for k in 0..<7 {
                let y = (t * speed + Double(column * 173)).truncatingRemainder(dividingBy: Double(size.height) + 260) - Double(k) * 26
                let mark = symbols[(column * 5 + k) % symbols.count]
                c.draw(Text(String(mark)).font(mono(18, .bold)).foregroundStyle(Ink.gold.opacity(0.15 - Double(k) * 0.02)), at: CGPoint(x: x, y: y))
            }
        }
    }

    private func header(_ c: GraphicsContext, _ x: CGFloat, _ wide: CGFloat) -> CGFloat {
        var y: CGFloat = 26
        let name = studio.title.isEmpty ? "NEW SHOW" : studio.title.uppercased()
        let title = c.resolve(Text(name).font(mono(name.count > 16 ? 20 : 27, .black)).foregroundStyle(Ink.gold))
        let box = title.measure(in: CGSize(width: wide, height: 80))
        c.draw(title, in: CGRect(x: x, y: y, width: wide, height: box.height)); y += box.height + 12
        let written = studio.stage == .making ? takeover : 1
        if written < 0.5 {
            // One block per writing step, so the bar says what is being written.
            let count = max(1, studio.steps.count), gap: CGFloat = 5, each = (wide - gap * CGFloat(count - 1)) / CGFloat(count)
            for n in studio.steps.indices {
                let r = CGRect(x: x + CGFloat(n) * (each + gap), y: y, width: each, height: 15)
                let share = min(1, max(0, studio.writeShare * Double(count) - Double(n)))
                let active = studio.writing && studio.step == n
                c.fill(Path(r), with: .color(Ink.gold.opacity(0.16)))
                c.fill(Path(CGRect(x: r.minX, y: r.minY, width: r.width * share, height: r.height)), with: .color(Ink.gold))
                if active { c.stroke(Path(r.insetBy(dx: -2, dy: -2)), with: .color(Ink.cream), lineWidth: 1.5) }
                c.draw(Text(share >= 1 ? "\(studio.steps[n].name)✓" : studio.steps[n].name).font(mono(12, .bold)).foregroundStyle(active || share >= 1 ? Ink.cream : Ink.cream.opacity(0.6)), at: CGPoint(x: r.midX, y: y + 28))
            }
            y += 48
        } else if studio.stage != .failed {
            c.draw(Text("SCRIPT COMPLETE ✓").font(mono(20, .black)).foregroundStyle(Ink.cream), at: CGPoint(x: x, y: y + 12), anchor: .leading)
            y += 36
        }
        // The show itself, growing as each take lands. Its length is the voice progress.
        let share = studio.stage == .ready ? 1 : studio.voiceShare
        track(c, CGRect(x: x, y: y, width: wide, height: 34), share: share, lit: 1)
        c.draw(Text("VOICED \(studio.takes) OF \(studio.linesKnown)\(studio.writing ? " SO FAR" : "")").font(mono(13, .bold)).foregroundStyle(Ink.cream), at: CGPoint(x: x, y: y + 48), anchor: .leading)
        guard studio.stage == .making, written >= 0.5, studio.music.seat != nil else { return y + 66 }
        let bar = CGRect(x: x, y: y + 64, width: wide, height: 8)
        c.fill(Path(bar), with: .color(Ink.gold.opacity(0.16)))
        c.fill(Path(CGRect(x: bar.minX, y: bar.minY, width: bar.width * studio.bandShare, height: bar.height)), with: .color(Ink.gold))
        c.draw(Text("BAND: \(studio.music.rawValue.uppercased()) \(Int(studio.bandShare * 100))%").font(mono(13, .bold)).foregroundStyle(Ink.cream), at: CGPoint(x: x, y: y + 84), anchor: .leading)
        return y + 102
    }

    /// The whole show's waveform in the first `share` of the box; the part after `lit` is dim.
    private func track(_ c: GraphicsContext, _ box: CGRect, share: Double, lit: Double) {
        c.fill(Path(CGRect(x: box.minX, y: box.midY - 1, width: box.width, height: 2)), with: .color(Ink.gold.opacity(0.35)))
        let strip = studio.strip, bars = Int(box.width * share / 3)
        guard bars > 0, !strip.isEmpty else { return }
        var on = Path(), off = Path()
        for i in 0..<bars {
            let a = i * strip.count / bars, b = max(a + 1, (i + 1) * strip.count / bars)
            let h = max(2, CGFloat(min(1, (strip[a..<min(b, strip.count)].max() ?? 0) * 1.7)) * box.height)
            let r = CGRect(x: box.minX + CGFloat(i) * 3, y: box.midY - h / 2, width: 2, height: h)
            if Double(i) / Double(bars) <= lit { on.addRect(r) } else { off.addRect(r) }
        }
        c.fill(off, with: .color(Ink.gold.opacity(0.35)))
        c.fill(on, with: .color(Ink.gold))
    }

    /// Newest line huge at the front, older ones shrinking up and away.
    private func cascade(_ c: GraphicsContext, _ box: CGRect, size: Double) {
        guard let newest = studio.log.last else { return }
        let age = max(0, now.timeIntervalSince(newest.born)), grow = calm ? 1 : 1 - pow(1 - min(1, age / 0.2), 3)
        var inner = c
        inner.clip(to: Path(box))
        var bottom = box.maxY
        for (i, line) in studio.log.suffix(16).reversed().enumerated() {
            let depth = i == 0 ? 0 : Double(i) - 1 + grow
            let scale = max(0.2, pow(0.80, depth)) * size * (i == 0 ? 0.9 + 0.1 * grow : 1), alpha = max(0.10, pow(0.80, depth)) * (i == 0 ? 0.3 + 0.7 * grow : 1)
            let words = c.resolve(styled(line))
            let room = box.width / size   // smaller words get longer lines
            let need = words.measure(in: CGSize(width: room, height: 2000))
            let tall = need.height * scale
            bottom -= tall
            var layer = inner
            layer.opacity = alpha
            layer.translateBy(x: box.midX, y: bottom)
            layer.scaleBy(x: scale, y: scale)
            layer.draw(words, in: CGRect(x: -room / 2, y: 0, width: room, height: need.height))
            bottom -= 12 * scale
            if bottom < box.minY { break }
        }
    }

    private func styled(_ line: LogLine) -> Text {
        let n = line.text.count, size: CGFloat = n > 130 ? 18 : n > 80 ? 23 : n > 40 ? 28 : 34
        let words = Text(line.text)
        let ink = line.text.contains("█") ? Ink.sealed : Ink.cream
        switch line.kind {
        case .step: return words.font(mono(38, .black)).foregroundStyle(Ink.gold)
        case .fault: return words.font(mono(min(size, 26), .black)).foregroundStyle(Ink.red)
        case .sound: return words.font(mono(min(size, 26), .bold)).foregroundStyle(Ink.gold.opacity(0.8))
        case .person: return Text("\(Text(line.who).font(mono(38, .black)).foregroundStyle(Ink.gold))\(Text("\n" + line.text).font(mono(20)).foregroundStyle(Ink.cream))")
        default:
            guard !line.who.isEmpty else { return words.font(mono(size)).foregroundStyle(ink) }
            return Text("\(Text(line.who + "\n").font(mono(15, .black)).foregroundStyle(Ink.gold))\(words.font(mono(size)).foregroundStyle(ink))")
        }
    }

    /// Who is at the microphone now, their line, and the shape of the take just recorded.
    /// `open` 0 is a strip under the writing; 1 is the main event.
    private func booth(_ c: GraphicsContext, _ box: CGRect, _ open: Double) {
        c.fill(Path(CGRect(x: box.minX, y: box.minY, width: box.width, height: 2)), with: .color(Ink.gold))
        let who = studio.onMic.isEmpty ? "VOICE BOOTH" : studio.onMic
        let name = open < 0.5 ? 16.0 : who.count > 16 ? 21 : 28
        c.draw(Text(who).font(mono(name, .black)).foregroundStyle(Ink.gold), at: CGPoint(x: box.minX, y: box.minY + 18 + 6 * open), anchor: .leading)
        let take = studio.onMic.isEmpty ? "WAITING FOR THE FIRST LINE" : open < 0.5 ? "TAKE \(studio.takes + 1)" : "TAKE \(min(studio.takes + 1, studio.linesKnown)), VOICE: \(studio.micVoice.uppercased())"
        if open < 0.5 { c.draw(Text(take).font(mono(13, .bold)).foregroundStyle(Ink.cream), at: CGPoint(x: box.maxX, y: box.minY + 18), anchor: .trailing) }
        else { c.draw(Text(take).font(mono(14, .bold)).foregroundStyle(Ink.cream), at: CGPoint(x: box.minX, y: box.minY + 50), anchor: .leading) }
        let wave = 58 + 42 * open
        let ink = studio.micText.contains("█") ? Ink.sealed : Ink.cream
        if open < 0.5 {
            fit(c, studio.micText, CGRect(x: box.minX, y: box.minY + 31, width: box.width, height: 18), sizes: [12], ink)
        } else {
            fit(c, studio.micText, CGRect(x: box.minX, y: box.minY + 68, width: box.width, height: box.height - wave - 76), sizes: [30, 26, 22, 18, 15], ink)
        }
        let age = now.timeIntervalSince(studio.waveAt)   // a finished take dims while the next is made
        scope(c, CGRect(x: box.minX, y: box.maxY - wave, width: box.width, height: wave), studio.wave, through: calm ? 1 : min(1, age / 0.7), ink: Ink.gold.opacity(age > 1 ? 0.45 : 1))
    }

    /// Draws words at the biggest listed size that fits the box; the smallest one is cut short with dots.
    private func fit(_ c: GraphicsContext, _ text: String, _ box: CGRect, sizes: [CGFloat], _ ink: Color) {
        for size in sizes {
            let words = c.resolve(Text(text).font(mono(size)).foregroundStyle(ink))
            if size == sizes.last || words.measure(in: CGSize(width: box.width, height: 4000)).height <= box.height { return c.draw(words, in: box) }
        }
    }

    private func scope(_ c: GraphicsContext, _ box: CGRect, _ wave: [Float], through: Double, ink: Color) {
        var bars = Path()
        for (i, v) in wave.enumerated() where Double(i) <= through * Double(wave.count) {
            let x = box.minX + CGFloat(i) / CGFloat(wave.count) * box.width, h = max(1.5, CGFloat(min(1, v * 1.7)) * box.height)
            bars.addRect(CGRect(x: x, y: box.midY - h / 2, width: max(1, box.width / CGFloat(wave.count) - 0.8), height: h))
        }
        c.fill(bars, with: .color(ink))
        if wave.isEmpty { c.fill(Path(CGRect(x: box.minX, y: box.midY - 1, width: box.width, height: 1.5)), with: .color(Ink.gold.opacity(0.5))) }
    }

    private func meters(_ c: GraphicsContext, _ at: CGPoint, _ wide: CGFloat) {
        let end = studio.stage == .making ? now : studio.ended, seconds = max(0, Int(end.timeIntervalSince(studio.began)))
        let heat = ["COOL", "WARM", "HOT", "TOO HOT"][min(3, max(0, studio.heat))]
        let items = [String(format: "%d:%02d", seconds / 60, seconds % 60), studio.speed > 0 ? String(format: "%.1f× LIVE", studio.speed) : "", "\(studio.memory) MB", heat].filter { !$0.isEmpty }
        for (i, item) in items.enumerated() {
            let share = items.count > 1 ? CGFloat(i) / CGFloat(items.count - 1) : 0
            c.draw(Text(item).font(mono(14, .bold)).foregroundStyle(Ink.cream), at: CGPoint(x: at.x + share * wide, y: at.y), anchor: UnitPoint(x: share, y: 0.5))
        }
    }

    /// Playback: the line being spoken, and the sound itself.
    private func performance(_ c: GraphicsContext, _ size: CGSize, _ x: CGFloat, _ wide: CGFloat) {
        let t = studio.playTime
        fit(c, studio.title.uppercased(), CGRect(x: x, y: 28, width: wide, height: 46), sizes: [22, 18, 15], Ink.gold)
        if let cue = studio.cue(at: t) {
            let room = CGRect(x: x, y: 92, width: wide, height: size.height * 0.68 - 92)
            if !cue.who.isEmpty { c.draw(Text(cue.who).font(mono(cue.who.count > 16 ? 19 : 25, .black)).foregroundStyle(Ink.gold), at: CGPoint(x: x, y: room.minY), anchor: .leading) }
            fit(c, cue.text, CGRect(x: x, y: room.minY + 24, width: wide, height: room.height - 24), sizes: [36, 31, 26, 22, 18, 15], cue.who.isEmpty ? Ink.gold : Ink.cream)
        }
        let now = studio.playing ? studio.soundNow(at: t, count: 200) : []
        var path = Path()
        for (i, v) in now.enumerated() {
            let p = CGPoint(x: x + CGFloat(i) / 199 * wide, y: size.height * 0.80 - CGFloat(v) * 95)
            if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
        }
        c.stroke(path, with: .color(Ink.gold), lineWidth: 3)
        let whole = max(1, Double(studio.show.count) / PhoneVoices.rate)
        track(c, CGRect(x: x, y: size.height - 50, width: wide, height: 40), share: 1, lit: min(1, t / whole))
    }
}
