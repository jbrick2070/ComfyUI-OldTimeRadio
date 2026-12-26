// The Watch screen: a kept show plays with its cast on screen, drawn live by the same projector that writes the movie.
import AVFoundation
import AVKit
import SwiftUI

/// Draws away from the screen's own thread, one picture at a time.
actor Drawer {
    private let projector: Projector
    private var page: CGContext?
    private(set) var took: [Double] = []   // milliseconds for each picture, for tests
    init(_ show: Showing) { projector = Projector(show) }
    func draw(_ time: Double, _ size: CGSize, captions: Bool, calm: Bool, lift: Double) async -> CGImage? {
        let w = Int(size.width), h = Int(size.height)
        guard w > 0, h > 0 else { return nil }
        projector.ready(at: time)
        if page?.width != w || page?.height != h { page = Projector.context(w, h) }
        guard let page else { return nil }
        let began = CACurrentMediaTime()
        projector.draw(page, size, at: time, captions: captions, calm: calm, lift: lift)
        let image = page.makeImage()
        took.append((CACurrentMediaTime() - began) * 1000)
        return image
    }
}

/// One show being watched. The sound is the clock; after it ends, a plain clock runs on until the credits are over.
@MainActor @Observable final class Screening: Identifiable {
    let item: ShelfItem
    /// What is said and heard, in order: every line, and the sounds that were really played.
    @ObservationIgnored private(set) lazy var lines: [Cue] = item.cues.filter { $0.end > $0.start && (!$0.who.isEmpty || $0.effect != nil && $0.effect != Effects.off && $0.effect != Effects.none) }
    private(set) var reel: Reel
    private(set) var look = "shadow"      // the look it is seen in now
    private(set) var version = 0          // goes up when the picture changes while the time does not
    private(set) var playing = false
    private(set) var trouble = ""
    @ObservationIgnored private(set) var drawer: Drawer?
    private var player: AVAudioPlayer?
    @ObservationIgnored private let finish = Finish()
    @ObservationIgnored private var rest: (from: Double, since: Double)?   // the quiet after the sound, on a plain clock
    private(set) var open = false

    init?(_ id: UUID) {
        guard let item = Shelf.shared.items.first(where: { $0.id == id }), let reel = Shelf.shared.reel(id) else { return nil }
        self.item = item; self.reel = reel; look = Self.worn(id)
    }
    /// The look kept with a show, or Shadow theater when that one is not in the app.
    private static func worn(_ id: UUID) -> String { Shelf.shared.visuals(id).flatMap { Looks.shared.look($0.look)?.id } ?? "shadow" }
    func start() async {
        if !open, Shelf.shared.undirected(item.id) { directing = true; await Shelf.shared.stage(item.id); directing = false; guard !Task.isCancelled else { return }; reel = Shelf.shared.reel(item.id) ?? reel }
        guard !open, let sound = Shelf.shared.file(item.id), let look = Shelf.shared.visuals(item.id) else { if !open { trouble = "That show could not be opened." }; return }
        let voices = Shelf.shared.voices(item.id), cues = item.cues, base = Showing(title: item.title, script: item.script, cues: cues, visuals: look, reel: reel, folder: Shelf.shared.home(item.id))
        do {
            // The player opens the file before anything slow, so the smaller copy replacing it cannot take it away.
            let made = try AVAudioPlayer(contentsOf: sound); made.delegate = finish; made.prepareToPlay(); player = made
            var show = base
            let rooms = Shelf.shared.rooms(item.id)
            Shelf.shared.hold(item.id); defer { Shelf.shared.letGo(item.id) }
            (show.loud, show.mouths) = await Task.detached { Depth.read(rooms); return (Mouths.read(voices: voices, sound: sound, cues: cues), Lips.read(voices: voices, cues: cues)) }.value
            guard !Task.isCancelled else { return }
            loud = show.loud; mouths = show.mouths; drawer = Drawer(show); open = true; if !away { play() }
            if Shelf.shared.posterFile(item.id) == nil { let id = item.id; Task { await Shelf.shared.makePoster(id) } }
        } catch { trouble = "That show would not play. \(error.localizedDescription)" }
    }
    private(set) var directing = false   // the AI is reading the show, the first time it is watched
    @ObservationIgnored private var loud: [Float] = []
    @ObservationIgnored private var mouths: [Mouth] = []

    /// Shows the same moment in another look, without touching the sound.
    func wear(_ look: Look) {
        let shelf = Shelf.shared
        guard open, shelf.wear(item.id, look: look.id), let reel = shelf.reel(item.id), let visuals = shelf.visuals(item.id) else { trouble = "That look could not be used."; return }
        self.reel = reel; self.look = Self.worn(item.id); trouble = ""
        drawer = Drawer(Showing(title: item.title, script: item.script, cues: item.cues, visuals: visuals, reel: reel, folder: shelf.home(item.id), loud: loud, mouths: mouths)); version += 1
        if let rest, rest.from > reel.seconds { self.rest = (reel.seconds, rest.since) }   // the credits can be shorter in this one
    }
    /// How many pictures a look needs for this show, and how many of them are still to be painted.
    func pictures(_ look: Look) -> Int { Shelf.shared.visuals(item.id, look: look.id).map { PaintRoom.jobs($0, item.script, look, all: true).count } ?? 0 }
    func unpainted(_ look: Look) -> Int { Shelf.shared.visuals(item.id, look: look.id).map { PaintRoom.jobs($0, item.script, look).count } ?? 0 }
    /// Paints what a look needs, then puts it on. The show waits, and goes on from the same second.
    func paint(_ look: Look) async {
        let was = playing
        pause(); cutShort = false
        while player != nil {
            if await PaintShop.shared.paint(item.id, look) { if player != nil { wear(look); if was, !away { play() } }; return }
            guard cutShort else { return }
            cutShort = false   // stopped only because the app was left, so it goes on when the app is back
            while away, player != nil { try? await Task.sleep(for: .milliseconds(200)) }
        }
    }
    @ObservationIgnored private var away = false
    @ObservationIgnored private var cutShort = false
    func leave() { away = true; pause(); if PaintShop.shared.show == item.id, !PaintShop.shared.stopping { cutShort = true; PaintShop.shared.stop() } }
    func comeBack() { away = false }
    var time: Double {
        if let rest { return min(reel.seconds, playing ? rest.from + CACurrentMediaTime() - rest.since : rest.from) }
        return player?.currentTime ?? 0
    }
    /// What should be on screen now. Sound sent to a speaker or a TV arrives late, so the picture waits for it.
    var seen: Double { rest == nil && playing ? max(0, time - AVAudioSession.sharedInstance().outputLatency) : time }
    func play() {
        guard let player else { return }
        if time >= reel.seconds - 0.05 { rest = nil; player.currentTime = 0 }
        do { try Air.take(self) { [weak self] in self?.pause() } } catch { trouble = error.localizedDescription; return }
        if let rest { self.rest = (rest.from, CACurrentMediaTime()); playing = true } else { finish.reset(); hushed = 0; playing = player.play() }
        trouble = playing ? "" : "That show would not play."
    }
    func pause() { if let rest { self.rest = (min(reel.seconds, playing ? rest.from + CACurrentMediaTime() - rest.since : rest.from), 0) } else { player?.pause() }; playing = false }
    func seek(_ to: Double) {
        guard let player else { return }
        if to < player.duration - 0.05 { let was = rest != nil; rest = nil; player.currentTime = max(0, to); if was, playing { finish.reset(); playing = player.play() } }
        else { player.pause(); rest = (min(to, reel.seconds), CACurrentMediaTime()) }
    }
    /// Called with every picture: the sound ran out, or something else on the phone took it.
    @ObservationIgnored private var hushed = 0   // pictures drawn since the sound stopped, for whatever reason
    func watch() {
        guard playing, let player else { return }
        if rest == nil {
            if player.isPlaying { hushed = 0 } else if finish.done { rest = (player.duration - AVAudioSession.sharedInstance().outputLatency, CACurrentMediaTime()) } else { hushed += 1; if hushed > 15 { playing = false } }   // less the time a far speaker is still talking
        } else if time >= reel.seconds { rest = (reel.seconds, 0); playing = false; Air.leave(self) }
    }
    func close() { if PaintShop.shared.show == item.id { PaintShop.shared.stop() }; player?.stop(); player = nil; drawer = nil; playing = false; rest = nil; Air.leave(self) }
}

struct TheaterView: View {
    @State private var show: Screening
    @AppStorage("captions") private var captions = true
    @Environment(\.dynamicTypeSize) private var type
    @AppStorage("pocket") private var pocket = true   // a closed Duo shows the poster and the words, not the picture
    @State private var side = false   // a phone on its side
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    @Environment(\.accessibilityReduceMotion) private var calm
    @State private var controls = true
    @State private var lifted = true   // captions stay up until the buttons have faded
    @State private var sharing = false
    @State private var kept = false   // the phone is being kept awake for this
    @State private var picking = Trial.words.contains("looks")   // for tests

    init(_ show: Screening) { _show = State(initialValue: show) }

    var body: some View {
        GeometryReader { space in
            let plan = Fold.plan(space.size, whole: CGSize(width: space.size.width + space.safeAreaInsets.leading + space.safeAreaInsets.trailing, height: space.size.height + space.safeAreaInsets.top + space.safeAreaInsets.bottom), crease: crease(space))
            pages(plan).frame(width: space.size.width, height: space.size.height).onChange(of: plan == .turned, initial: true) { side = $1 }
        }.background(Ink.night.ignoresSafeArea())
        .foregroundStyle(Ink.cream).tint(Ink.gold).preferredColorScheme(.dark).statusBarHidden(side).persistentSystemOverlays(side && !controls ? .hidden : .automatic)
        .task { await show.start() }
        .onAppear { Turning.allow(true); if Trial.words.contains("sideways") { Task { try? await Task.sleep(for: .seconds(1.5)); Turning.lie() } } }
        .onDisappear { show.close(); awake(false); Turning.allow(false) }
        .task(id: controls) { if !controls { try? await Task.sleep(for: .seconds(0.4)) }; if !Task.isCancelled { lifted = controls } }
        .task(id: "\(side) \(controls) \(show.playing)") {   // sideways, the controls would sit on the captions, so the captions move up, and the controls soon leave
            guard side, controls, show.playing, !UIAccessibility.isVoiceOverRunning, (try? await Task.sleep(for: .seconds(3))) != nil else { return }
            withAnimation(.snappy) { controls = false }
        }
        .onChange(of: phase) { if phase == .background { show.leave() } else if phase == .active { show.comeBack() } }
        .sheet(isPresented: $picking) { LooksSheet(show: show) }
        .sheet(isPresented: $sharing) { ShareSheet(id: show.item.id) }
        .onChange(of: show.playing, initial: true) { awake(show.playing) }
    }

    @ViewBuilder private func pages(_ plan: Fold) -> some View {
        switch plan {
        case .phone:   // captions are part of the picture and cannot grow, so very large text gets the script as well
            if type.isAccessibilitySize { VStack(spacing: 0) { bar(); stage.aspectRatio(16 / 9, contentMode: .fit); ScriptRoll(show: show); foot } } else { VStack(spacing: 0) { bar(); stage; foot } }
        case .pocket: VStack(spacing: 0) { bar(small: true); if pocket { ZStack { PocketPage(show: show).opacity(show.open ? 1 : 0.25); waiting } } else { stage }; foot }
        case .laptop(let top, let gap):
            VStack(spacing: 0) {
                stage.frame(height: top)
                Color.clear.frame(height: gap)
                VStack(spacing: 0) { bar(); ScriptRoll(show: show); foot }.frame(maxWidth: 900).frame(maxHeight: .infinity)
            }
        case .book(let left, let gap):
            HStack(spacing: 0) {
                VStack(spacing: 0) { bar(); stage; foot }.frame(width: left)
                Color.clear.frame(width: gap)
                ScriptRoll(show: show).frame(maxWidth: .infinity)
            }
        case .spread(let left):
            HStack(spacing: 0) {
                VStack(spacing: 0) { bar(); stage; foot }.frame(width: left)
                ScriptRoll(show: show).frame(maxWidth: .infinity).background(Ink.panel.opacity(0.35).ignoresSafeArea())
            }
        case .tower: VStack(spacing: 0) { bar(); stage.aspectRatio(16 / 9, contentMode: .fit); foot; ScriptRoll(show: show) }
        case .turned:
            ZStack {
                stage.aspectRatio(16 / 9, contentMode: .fit).frame(maxWidth: .infinity, maxHeight: .infinity).ignoresSafeArea().onTapGesture { withAnimation(.snappy) { controls.toggle() } }
                VStack(spacing: 0) {
                    if controls { bar() }
                    Spacer(minLength: 0)
                    if controls { foot }
                }.background { if controls { LinearGradient(colors: [Ink.night.opacity(0.85), .clear, Ink.night.opacity(0.9)], startPoint: .top, endPoint: .bottom).ignoresSafeArea().allowsHitTesting(false) } }
            }
        }
    }
    /// What went wrong, or that the show is still being opened.
    @ViewBuilder private var waiting: some View {
        if !show.trouble.isEmpty { Text(show.trouble).font(Face.text(.body)).foregroundStyle(Ink.red).padding(24) } else if !show.open { VStack(spacing: 14) { ProgressView().tint(Ink.gold); if show.directing { Text("The AI is reading the show to choose its light and camera.").font(Face.text(.callout)).multilineTextAlignment(.center) } }.padding(24) }
    }

    private func awake(_ on: Bool) { guard on != kept else { return }; kept = on; if on { Awake.begin() } else { Awake.end() } }
    private var stage: some View {
        ZStack {
            StageView(show: show, captions: captions, calm: calm, lift: side && lifted ? 0.21 : 0).accessibilityElement().accessibilityLabel("\(show.item.title), \(show.playing ? "playing" : "paused")").accessibilityAddTraits(.isImage)
            waiting
        }
    }
    private func bar(small: Bool = false) -> some View {
        HStack(spacing: 4) {
            Button { dismiss() } label: { icon("xmark") }.accessibilityLabel("Close").accessibilityShowsLargeContentViewer { Label("Close", systemImage: "xmark") }
            if small && pocket { Spacer(minLength: 0) } else { Text(show.item.title).font(Face.text(.headline)).dynamicTypeSize(...DynamicTypeSize.accessibility1).lineLimit(2).minimumScaleFactor(0.5).multilineTextAlignment(.center).frame(maxWidth: .infinity) }
            if small { Button { pocket.toggle() } label: { icon(pocket ? "play.rectangle" : "radio") }.accessibilityLabel(pocket ? "Show the picture" : "Show the poster and the words").accessibilityShowsLargeContentViewer { Label(pocket ? "Picture" : "Poster", systemImage: pocket ? "play.rectangle" : "radio") } }
            RoutePicker().frame(width: 48, height: 48).accessibilityLabel("Play the sound on a speaker or TV")
            Button { picking = true } label: { icon("paintbrush.fill") }.disabled(!show.open).accessibilityLabel("Pick a look").accessibilityShowsLargeContentViewer { Label("Look", systemImage: "paintbrush.fill") }
            Button { show.pause(); sharing = true } label: { icon("square.and.arrow.up") }.disabled(!show.open).accessibilityLabel("Share").accessibilityShowsLargeContentViewer { Label("Share", systemImage: "square.and.arrow.up") }
            Button { captions.toggle() } label: { icon(captions ? "captions.bubble.fill" : "captions.bubble") }.accessibilityLabel("Captions").accessibilityValue(captions ? "On" : "Off").accessibilityShowsLargeContentViewer { Label(captions ? "Captions on" : "Captions off", systemImage: "captions.bubble") }
        }.padding(.horizontal, 10)
    }
    private func icon(_ name: String) -> some View { Image(systemName: name).font(Face.text(.title3, bold: true)).foregroundStyle(Ink.gold).frame(width: 48, height: 48).contentShape(Rectangle()).dynamicTypeSize(...DynamicTypeSize.xxxLarge) }
    private func clock(_ t: Double) -> String { String(format: "%d:%02d", Int(t) / 60, Int(t) % 60) }
    private var foot: some View {
        TimelineView(.periodic(from: .now, by: 0.25)) { _ in
            HStack(spacing: 12) {
                Button { show.playing ? show.pause() : show.play() } label: {
                    Image(systemName: show.playing ? "pause.fill" : "play.fill").font(Face.text(.title2)).dynamicTypeSize(...DynamicTypeSize.xxxLarge).foregroundStyle(Ink.night).contentTransition(.symbolEffect(.replace)).frame(width: 56, height: 56).background(Circle().fill(Ink.gold))
                }.buttonStyle(.plain).disabled(!show.open).accessibilityLabel(show.playing ? "Pause" : "Play")
                Text(clock(show.time))
                Slider(value: Binding(get: { show.time }, set: { show.seek($0) }), in: 0...max(1, show.reel.seconds)).accessibilityLabel("Place in the show").accessibilityValue(clock(show.time))
                Text(clock(show.reel.seconds))
            }.font(Face.clock).dynamicTypeSize(...DynamicTypeSize.accessibility2).padding(.horizontal, 20).padding(.vertical, 12)
        }
    }
}

/// Apple's own button for sending sound to a speaker or a TV.
private struct RoutePicker: UIViewRepresentable {
    func makeUIView(context: Context) -> AVRoutePickerView { let v = AVRoutePickerView(); v.tintColor = UIColor(Ink.gold); v.activeTintColor = UIColor(Ink.cream); return v }
    func updateUIView(_ v: AVRoutePickerView, context: Context) {}
}

private struct StageView: UIViewRepresentable {
    let show: Screening, captions: Bool, calm: Bool, lift: Double
    func makeUIView(context: Context) -> Canvas { Canvas(show) }
    func updateUIView(_ v: Canvas, context: Context) { v.captions = captions; v.calm = calm; v.lift = lift }
    static func dismantleUIView(_ v: Canvas, coordinator: ()) { v.stop() }

    /// Asks for a picture 30 times a second. A slow one is waited for, and the ones it missed are skipped, so the picture never falls behind.
    final class Canvas: UIView {
        var captions = true, calm = false, lift = 0.0
        private let show: Screening
        private var link: CADisplayLink?, busy = false, drawn = ""
        init(_ show: Screening) {
            self.show = show; super.init(frame: .zero)
            isOpaque = true; layer.contentsGravity = .resizeAspect; layer.backgroundColor = Tint.night.cg()
            let link = CADisplayLink(target: Beat(self), selector: #selector(Beat.tick)); link.preferredFrameRateRange = CAFrameRateRange(minimum: 30, maximum: 30, preferred: 30); link.add(to: .main, forMode: .common); self.link = link
        }
        required init?(coder: NSCoder) { nil }
        func stop() { link?.invalidate(); link = nil }
        func beat() {
            show.watch()
            // A little under the sharpest the screen can show: no eye can tell in a moving picture, and it takes a third less work and heat.
            let scale = min(2.4, max(1, traitCollection.displayScale), 1500 / max(1, bounds.width)), size = CGSize(width: (bounds.width * scale).rounded(), height: (bounds.height * scale).rounded()), time = show.seen
            let want = "\(time) \(size) \(captions) \(calm) \(lift) \(show.version)"
            guard !busy, want != drawn, let drawer = show.drawer, size.width > 1 else { return }
            busy = true; drawn = want
            Task { [captions, calm, lift] in
                let image = await drawer.draw(time, size, captions: captions, calm: calm, lift: lift)
                guard drawer === show.drawer else { busy = false; return }   // it has another look by now
                CATransaction.begin(); CATransaction.setDisableActions(true); layer.contents = image; CATransaction.commit()
                busy = false
            }
        }
    }
    /// Holds the view loosely, since a display link never lets go of what it calls.
    @MainActor private final class Beat: NSObject { weak var view: Canvas?; init(_ view: Canvas) { self.view = view }; @objc func tick() { view?.beat() } }
}

/// The app stands upright; only the Watch screen may be turned on its side.
@MainActor final class Turning: NSObject, UIApplicationDelegate {
    static private(set) var free = false
    /// An iPad, or an iPhone Duo that is open: any way up is fine.
    private static var roomy: Bool { UIDevice.current.userInterfaceIdiom == .pad || UIApplication.shared.connectedScenes.contains { ($0 as? UIWindowScene).map { min($0.screen.bounds.width, $0.screen.bounds.height) > 600 } ?? false } }
    func application(_ application: UIApplication, supportedInterfaceOrientationsFor window: UIWindow?) -> UIInterfaceOrientationMask { Self.roomy ? .all : Self.free ? .allButUpsideDown : .portrait }
    /// For tests: as if the phone had been turned.
    static func lie() { for case let scene as UIWindowScene in UIApplication.shared.connectedScenes { scene.requestGeometryUpdate(.iOS(interfaceOrientations: .landscapeRight)) { print("NOT_TURNED \($0)") } } }
    static func allow(_ on: Bool) {
        free = on
        guard !roomy else { return }
        for case let scene as UIWindowScene in UIApplication.shared.connectedScenes {
            if !on { scene.requestGeometryUpdate(.iOS(interfaceOrientations: .portrait)) }
            for window in scene.windows { var top = window.rootViewController; while let one = top { one.setNeedsUpdateOfSupportedInterfaceOrientations(); top = one.presentedViewController } }
        }
    }
}
