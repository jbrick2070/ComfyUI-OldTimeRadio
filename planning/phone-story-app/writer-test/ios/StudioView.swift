// The screen: pick an idea, watch the work log perform, then hear the show.
// Black and yellow, one giant live line that shrinks away as new ones land, after LogBlaster.
import SwiftUI

private enum Ink {
    static let black = Color(red: 0.02, green: 0.02, blue: 0.016), yellow = Color(red: 1, green: 0.84, blue: 0.04)
    static let gold = Color(red: 1, green: 0.976, blue: 0.77), red = Color(red: 1, green: 0.36, blue: 0.3)
    static let sealed = Color(red: 0.42, green: 0.35, blue: 0)
}
private func mono(_ size: CGFloat, _ weight: Font.Weight = .heavy) -> Font { .system(size: size, weight: weight, design: .monospaced) }

struct StudioView: View {
    @State private var studio = Studio()
    @State private var idea = ""
    @FocusState private var typing: Bool
    @Environment(\.accessibilityReduceMotion) private var calm

    private var ideas: [StoryIdea] {
        Bundle.main.url(forResource: "ideas", withExtension: "json").flatMap { try? Data(contentsOf: $0) }
            .flatMap { try? JSONDecoder().decode([StoryIdea].self, from: $0) } ?? []
    }

    var body: some View {
        ZStack {
            Ink.black.ignoresSafeArea()
            if studio.stage == .home { home } else { stage }
        }
        .foregroundStyle(Ink.gold)
        .preferredColorScheme(.dark)
        .statusBarHidden(studio.stage != .home)
        .task {
            // For tests: "studio 4_continue" starts that idea by itself, "play" also plays it,
            // and "stop 5" presses Stop after 5 seconds.
            let extra = Array(CommandLine.arguments.drop { $0 != "studio" }.dropFirst())
            guard let id = extra.first, let chosen = ideas.first(where: { $0.id == id }) else { return }
            if let i = extra.firstIndex(of: "stop"), i + 1 < extra.count, let wait = Double(extra[i + 1]) {
                studio.start(chosen.idea)
                try? await Task.sleep(for: .seconds(wait))
                studio.cancel()
                let pressed = Date()
                while studio.stage == .making { try? await Task.sleep(for: .milliseconds(50)) }
                print("STOPPED in \(Date().timeIntervalSince(pressed)) s, now \(studio.stage)"); print("TEST_DONE")
                return
            }
            await studio.make(chosen.idea)
            if let style = Score.Style.allCases.first(where: { extra.contains($0.rawValue) }) { studio.change(to: style); while studio.mixing || studio.learning != nil { try? await Task.sleep(for: .milliseconds(50)) } }
            if extra.contains("play"), studio.stage == .ready { studio.play() }
            print("TEST_DONE")
        }
    }

    private var home: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text("MAKE\nA SHOW").font(mono(58, .black)).lineSpacing(-8).foregroundStyle(Ink.yellow).padding(.top, 28)
                Text("Your iPhone writes it and performs it in two to three minutes. Nothing leaves the phone.").font(.body)
                TextField("Story idea", text: $idea, prompt: Text("Who is in it, and what goes wrong?").foregroundStyle(Color(white: 0.67)), axis: .vertical)
                    .lineLimit(3...6).font(.body).focused($typing).padding(14)
                    .background(RoundedRectangle(cornerRadius: 10).fill(.white.opacity(0.08)))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(Ink.yellow.opacity(typing ? 1 : 0.4), lineWidth: 2))
                Button { typing = false; start(idea) } label: { Text("Make the show").frame(maxWidth: .infinity) }
                    .buttonStyle(Big()).disabled(idea.trimmingCharacters(in: .whitespacesAndNewlines).count < 8)
                Text("Or start with one of these").font(.headline).padding(.top, 10)
                ForEach(ideas, id: \.id) { item in
                    Button { start(item.idea) } label: {
                        Text(item.idea).font(.callout).multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading)
                            .padding(14).background(RoundedRectangle(cornerRadius: 10).fill(.white.opacity(0.06)))
                    }.buttonStyle(.plain)
                }
            }.padding(.horizontal, 20).padding(.bottom, 40)
        }.scrollDismissesKeyboard(.interactively)
    }

    private func start(_ text: String) { studio.start(text) }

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

    private func clock(_ t: Double) -> String { String(format: "%d:%02d", Int(t) / 60, Int(t) % 60) }

    @ViewBuilder private var controls: some View {
        if studio.stage == .making {
            Button(studio.stopping ? "Stopping…" : "Stop") { studio.cancel() }
                .font(.headline).foregroundStyle(Ink.yellow).frame(minWidth: 120, minHeight: 44).disabled(studio.stopping)
        }
        if studio.stage == .ready {
            TimelineView(.periodic(from: .now, by: 0.25)) { _ in
                HStack(spacing: 12) {
                    Text(clock(studio.playTime))
                    Slider(value: Binding(get: { studio.playTime }, set: { studio.seek($0) }), in: 0...max(1, studio.length)).tint(Ink.yellow)
                        .accessibilityLabel("Place in the show").accessibilityValue(clock(studio.playTime))
                    Text(clock(studio.length))
                }.font(mono(14, .bold)).padding(.horizontal, 20).frame(minHeight: 44)
            }
            HStack(spacing: 10) {
                Text("Music").font(.headline)
                Picker("Music", selection: Binding(get: { studio.learning ?? studio.music }, set: { studio.change(to: $0) })) {
                    ForEach(studio.styles, id: \.self) { Text($0.rawValue) }
                }.pickerStyle(.menu).tint(Ink.yellow).fixedSize().disabled(studio.mixing)
                Spacer()
                if studio.learning != nil {
                    Text("\(Int(studio.bandShare * 100))%").font(.callout).monospacedDigit().accessibilityLabel("Making the new music, \(Int(studio.bandShare * 100)) percent")
                    ProgressView(value: studio.bandShare).tint(Ink.yellow).frame(width: 60).accessibilityHidden(true)
                }
            }.padding(.horizontal, 20).frame(minHeight: 44)
            if !studio.failure.isEmpty { Text(studio.failure).font(.callout).foregroundStyle(Ink.red).padding(.horizontal, 16) }
        }
        if studio.stage == .ready || studio.stage == .failed {
            HStack(spacing: 12) {
                if studio.stage == .ready {
                    Button { studio.playing ? studio.pause() : studio.play() } label: {
                        Label(studio.playing ? "Pause" : "Play the show", systemImage: studio.playing ? "pause.fill" : "play.fill").frame(maxWidth: .infinity)
                    }.buttonStyle(Big()).disabled(studio.mixing)
                }
                Button { studio.home() } label: { Text("New show").frame(maxWidth: studio.stage == .failed ? .infinity : nil) }.buttonStyle(Big(quiet: true)).disabled(studio.mixing)
            }.padding(.horizontal, 16).padding(.vertical, 10)
        }
    }
}

private struct Big: ButtonStyle {
    var quiet = false
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.font(.headline).padding(.horizontal, 18).frame(minHeight: 52)
            .foregroundStyle(quiet ? Ink.yellow : Ink.black)
            .background(RoundedRectangle(cornerRadius: 10).fill(quiet ? Color.white.opacity(0.08) : Ink.yellow))
            .opacity(enabled ? (configuration.isPressed ? 0.7 : 1) : 0.55)
    }
}

/// Draws one frame. Everything on it comes from the Studio: no made-up progress.
@MainActor private struct Performance {
    let studio: Studio, now: Date, calm: Bool

    func draw(_ c: GraphicsContext, _ size: CGSize) {
        c.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Ink.black))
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
                c.draw(Text(String(mark)).font(mono(18, .bold)).foregroundStyle(Ink.yellow.opacity(0.15 - Double(k) * 0.02)), at: CGPoint(x: x, y: y))
            }
        }
    }

    private func header(_ c: GraphicsContext, _ x: CGFloat, _ wide: CGFloat) -> CGFloat {
        var y: CGFloat = 26
        let name = studio.title.isEmpty ? "NEW SHOW" : studio.title.uppercased()
        let title = c.resolve(Text(name).font(mono(name.count > 16 ? 20 : 27, .black)).foregroundStyle(Ink.yellow))
        let box = title.measure(in: CGSize(width: wide, height: 80))
        c.draw(title, in: CGRect(x: x, y: y, width: wide, height: box.height)); y += box.height + 12
        let written = studio.stage == .making ? takeover : 1
        if written < 0.5 {
            // One block per writing step, so the bar says what is being written.
            let gap: CGFloat = 5, each = (wide - gap * 4) / 5
            for n in 0..<5 {
                let r = CGRect(x: x + CGFloat(n) * (each + gap), y: y, width: each, height: 15)
                let share = min(1, max(0, studio.writeShare * 5 - Double(n)))
                let active = studio.writing && studio.step == n
                c.fill(Path(r), with: .color(Ink.yellow.opacity(0.16)))
                c.fill(Path(CGRect(x: r.minX, y: r.minY, width: r.width * share, height: r.height)), with: .color(Ink.yellow))
                if active { c.stroke(Path(r.insetBy(dx: -2, dy: -2)), with: .color(Ink.gold), lineWidth: 1.5) }
                c.draw(Text(share >= 1 ? "\(Studio.stepNames[n])✓" : Studio.stepNames[n]).font(mono(12, .bold)).foregroundStyle(active || share >= 1 ? Ink.gold : Ink.gold.opacity(0.6)), at: CGPoint(x: r.midX, y: y + 28))
            }
            y += 48
        } else if studio.stage != .failed {
            c.draw(Text("SCRIPT COMPLETE ✓").font(mono(20, .black)).foregroundStyle(Ink.gold), at: CGPoint(x: x, y: y + 12), anchor: .leading)
            y += 36
        }
        // The show itself, growing as each take lands. Its length is the voice progress.
        let share = studio.stage == .ready ? 1 : studio.voiceShare
        track(c, CGRect(x: x, y: y, width: wide, height: 34), share: share, lit: 1)
        c.draw(Text("VOICED \(studio.takes) OF \(studio.linesKnown)\(studio.writing ? " SO FAR" : "")").font(mono(13, .bold)).foregroundStyle(Ink.gold), at: CGPoint(x: x, y: y + 48), anchor: .leading)
        guard studio.stage == .making, written >= 0.5, studio.music.seat != nil else { return y + 66 }
        let bar = CGRect(x: x, y: y + 64, width: wide, height: 8)
        c.fill(Path(bar), with: .color(Ink.yellow.opacity(0.16)))
        c.fill(Path(CGRect(x: bar.minX, y: bar.minY, width: bar.width * studio.bandShare, height: bar.height)), with: .color(Ink.yellow))
        c.draw(Text("BAND: \(studio.music.rawValue.uppercased()) \(Int(studio.bandShare * 100))%").font(mono(13, .bold)).foregroundStyle(Ink.gold), at: CGPoint(x: x, y: y + 84), anchor: .leading)
        return y + 102
    }

    /// The whole show's waveform in the first `share` of the box; the part after `lit` is dim.
    private func track(_ c: GraphicsContext, _ box: CGRect, share: Double, lit: Double) {
        c.fill(Path(CGRect(x: box.minX, y: box.midY - 1, width: box.width, height: 2)), with: .color(Ink.yellow.opacity(0.35)))
        let strip = studio.strip, bars = Int(box.width * share / 3)
        guard bars > 0, !strip.isEmpty else { return }
        var on = Path(), off = Path()
        for i in 0..<bars {
            let a = i * strip.count / bars, b = max(a + 1, (i + 1) * strip.count / bars)
            let h = max(2, CGFloat(min(1, (strip[a..<min(b, strip.count)].max() ?? 0) * 1.7)) * box.height)
            let r = CGRect(x: box.minX + CGFloat(i) * 3, y: box.midY - h / 2, width: 2, height: h)
            if Double(i) / Double(bars) <= lit { on.addRect(r) } else { off.addRect(r) }
        }
        c.fill(off, with: .color(Ink.yellow.opacity(0.35)))
        c.fill(on, with: .color(Ink.yellow))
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
        let ink = line.text.contains("█") ? Ink.sealed : Ink.gold
        switch line.kind {
        case .step: return words.font(mono(38, .black)).foregroundStyle(Ink.yellow)
        case .fault: return words.font(mono(min(size, 26), .black)).foregroundStyle(Ink.red)
        case .sound: return words.font(mono(min(size, 26), .bold)).foregroundStyle(Ink.yellow.opacity(0.8))
        case .person: return Text("\(Text(line.who).font(mono(38, .black)).foregroundStyle(Ink.yellow))\(Text("\n" + line.text).font(mono(20)).foregroundStyle(Ink.gold))")
        default:
            guard !line.who.isEmpty else { return words.font(mono(size)).foregroundStyle(ink) }
            return Text("\(Text(line.who + "\n").font(mono(15, .black)).foregroundStyle(Ink.yellow))\(words.font(mono(size)).foregroundStyle(ink))")
        }
    }

    /// Who is at the microphone now, their line, and the shape of the take just recorded.
    /// `open` 0 is a strip under the writing; 1 is the main event.
    private func booth(_ c: GraphicsContext, _ box: CGRect, _ open: Double) {
        c.fill(Path(CGRect(x: box.minX, y: box.minY, width: box.width, height: 2)), with: .color(Ink.yellow))
        let who = studio.onMic.isEmpty ? "VOICE BOOTH" : studio.onMic
        let name = open < 0.5 ? 16.0 : who.count > 16 ? 21 : 28
        c.draw(Text(who).font(mono(name, .black)).foregroundStyle(Ink.yellow), at: CGPoint(x: box.minX, y: box.minY + 18 + 6 * open), anchor: .leading)
        let take = studio.onMic.isEmpty ? "WAITING FOR ACT 1" : open < 0.5 ? "TAKE \(studio.takes + 1)" : "TAKE \(min(studio.takes + 1, studio.linesKnown)), VOICE: \(studio.micVoice.uppercased())"
        if open < 0.5 { c.draw(Text(take).font(mono(13, .bold)).foregroundStyle(Ink.gold), at: CGPoint(x: box.maxX, y: box.minY + 18), anchor: .trailing) }
        else { c.draw(Text(take).font(mono(14, .bold)).foregroundStyle(Ink.gold), at: CGPoint(x: box.minX, y: box.minY + 50), anchor: .leading) }
        let wave = 58 + 42 * open
        let ink = studio.micText.contains("█") ? Ink.sealed : Ink.gold
        if open < 0.5 {
            fit(c, studio.micText, CGRect(x: box.minX, y: box.minY + 31, width: box.width, height: 18), sizes: [12], ink)
        } else {
            fit(c, studio.micText, CGRect(x: box.minX, y: box.minY + 68, width: box.width, height: box.height - wave - 76), sizes: [30, 26, 22, 18, 15], ink)
        }
        let age = now.timeIntervalSince(studio.waveAt)   // a finished take dims while the next is made
        scope(c, CGRect(x: box.minX, y: box.maxY - wave, width: box.width, height: wave), studio.wave, through: calm ? 1 : min(1, age / 0.7), ink: Ink.yellow.opacity(age > 1 ? 0.45 : 1))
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
        if wave.isEmpty { c.fill(Path(CGRect(x: box.minX, y: box.midY - 1, width: box.width, height: 1.5)), with: .color(Ink.yellow.opacity(0.5))) }
    }

    private func meters(_ c: GraphicsContext, _ at: CGPoint, _ wide: CGFloat) {
        let end = studio.stage == .making ? now : studio.ended, seconds = max(0, Int(end.timeIntervalSince(studio.began)))
        let heat = ["COOL", "WARM", "HOT", "TOO HOT"][min(3, max(0, studio.heat))]
        let items = [String(format: "%d:%02d", seconds / 60, seconds % 60), studio.speed > 0 ? String(format: "%.1f× LIVE", studio.speed) : "", "\(studio.memory) MB", heat].filter { !$0.isEmpty }
        for (i, item) in items.enumerated() {
            let share = items.count > 1 ? CGFloat(i) / CGFloat(items.count - 1) : 0
            c.draw(Text(item).font(mono(14, .bold)).foregroundStyle(Ink.gold), at: CGPoint(x: at.x + share * wide, y: at.y), anchor: UnitPoint(x: share, y: 0.5))
        }
    }

    /// Playback: the line being spoken, and the sound itself.
    private func performance(_ c: GraphicsContext, _ size: CGSize, _ x: CGFloat, _ wide: CGFloat) {
        let t = studio.playTime
        fit(c, studio.title.uppercased(), CGRect(x: x, y: 28, width: wide, height: 46), sizes: [22, 18, 15], Ink.yellow)
        if let cue = studio.cue(at: t) {
            let room = CGRect(x: x, y: 92, width: wide, height: size.height * 0.68 - 92)
            if !cue.who.isEmpty { c.draw(Text(cue.who).font(mono(cue.who.count > 16 ? 19 : 25, .black)).foregroundStyle(Ink.yellow), at: CGPoint(x: x, y: room.minY), anchor: .leading) }
            fit(c, cue.text, CGRect(x: x, y: room.minY + 24, width: wide, height: room.height - 24), sizes: [36, 31, 26, 22, 18, 15], cue.who.isEmpty ? Ink.yellow : Ink.gold)
        }
        let now = studio.playing ? studio.soundNow(at: t, count: 200) : []
        var path = Path()
        for (i, v) in now.enumerated() {
            let p = CGPoint(x: x + CGFloat(i) / 199 * wide, y: size.height * 0.80 - CGFloat(v) * 95)
            if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
        }
        c.stroke(path, with: .color(Ink.yellow), lineWidth: 3)
        let whole = max(1, Double(studio.show.count) / PhoneVoices.rate)
        track(c, CGRect(x: x, y: size.height - 50, width: wide, height: 40), share: 1, lit: min(1, t / whole))
    }
}
