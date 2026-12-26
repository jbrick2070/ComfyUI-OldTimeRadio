// Draws any moment of a show, in any look: the phone's screen, a movie file and the Mac's test pictures all come from here, so they cannot
// differ. A stage draws the picture. The title, the captions and the credits are drawn here, last, over every look alike.
// See planning/phone-story-app/STAGE_PLAN.md.
import CoreGraphics
import CoreText
import Foundation

/// Everything the drawing needs to know about one show. A copy, so drawing never waits for the app.
struct Showing: Sendable {
    let title: String, script: Script?, cues: [Cue], visuals: VisualSheet, reel: Reel
    var folder: URL? = nil        // the show's own folder, where its paintings are
    var loud: [Float] = []        // how loud the speaking voice is, 30 times a second, 0 to 1
    var mouths: [Mouth] = []      // real mouth shapes, as often, when there is a model for them
    static let beats = 30.0
    /// How far the mouth is open and what shape it has. Loudness only knows how far.
    func mouth(at time: Double) -> Mouth { let i = Int(time * Self.beats); return mouths.indices.contains(i) ? mouths[i] : Mouth(open: Float(loudness(at: time))) }
    func loudness(at time: Double) -> Double { let i = Int(time * Self.beats); return loud.indices.contains(i) ? Double(loud[i]) : 0 }
    /// The row being heard at this moment, or nil in the quiet between them.
    func cue(at time: Double) -> Cue? { cues.last { $0.start <= time }.flatMap { time < $0.end ? $0 : nil } }
}

struct Moment: Sendable {
    let time: Double, into: Double, share: Double   // in the show, in the shot, and how far through the shot, 0 to 1
    let cue: Cue?, loud: Double, mouth: Mouth, calm: Bool         // calm: no flicker, flashes or camera moves
    var speaker: String { cue?.who ?? "" }
}

/// One sheet of the picture, on a stage 1600 wide and 900 tall. A still one is drawn once for its shot and kept.
protocol Layer { var still: Bool { get }; func draw(_ c: CGContext, _ now: Moment) }
/// One way to put a show on screen. It can use drawings, painted pictures or film from any number of models, a different one for every shot.
protocol Stage {
    func ready(_ shot: Shot)                // loads what a shot needs before it is drawn: pictures, or a piece of film
    func layers(_ shot: Shot) -> [any Layer]?   // nil: it cannot show this, so the projector shows something it can
}
extension Stage { func ready(_ shot: Shot) {} }

final class Projector {
    let show: Showing
    private var stages: [String: any Stage] = [:]
    private var onScreen: [Shot] = [], drawnBy: [String] = []   // each shot, and the stage that draws it
    private var kept: [Int: (still: CGImage?, size: CGSize, moving: [any Layer])] = [:]
    static let wide = 1600.0, tall = 900.0

    /// `look` names the stage for shots with no look of their own.
    init(_ show: Showing, looks: Looks = .shared) {
        self.show = show
        // What cannot be drawn is settled here, once, so jumping around in a show always finds the same picture.
        for shot in show.visuals.shots {
            // The shot's look, then that look's backup, and so on; Shadow theater can always draw.
            var names: [String] = [], look = looks.look(shot.look ?? show.visuals.look)
            while let one = look, !names.contains(one.stage) { names.append(one.stage); look = one.backup.flatMap(looks.look) }
            if !names.contains("shadow") { names.append("shadow") }
            for name in names where stages[name] == nil { stages[name] = Plugs.stage(name, show) }
            func who(_ shot: Shot) -> String? { names.first { stages[$0]?.layers(shot) != nil } }
            if let name = who(shot) { onScreen.append(shot); drawnBy.append(name); continue }
            var other = shot   // an object nobody can draw: whoever is speaking, or the room, is shown instead
            let cue = show.cues.indices.contains(shot.first) ? show.cues[shot.first].who : ""
            let seen = show.script?.cast.first { $0.name == cue }?.look?.isEmpty == false
            other.kind = seen ? .close : shot.scene == nil ? .radio : .wide; other.seen = seen ? [cue] : []
            onScreen.append(other); drawnBy.append(who(other) ?? "shadow")
        }
    }
    /// The stage that draws each shot, for tests.
    var stagesUsed: [String] { drawnBy }

    /// Call before drawing a moment. The next shot is made ready too. It never waits, so two drawings can never be in here at once.
    func ready(at time: Double) {
        guard let n = show.reel.part(at: time)?.shot else { return }
        for i in [n, n + 1] where onScreen.indices.contains(i) { stages[drawnBy[i]]?.ready(onScreen[i]) }
    }

    /// Draws one moment into a context whose y goes down. Captions over the picture can be lifted, by a share of its height, out of the way of buttons.
    func draw(_ c: CGContext, _ size: CGSize, at time: Double, captions: Bool = true, calm: Bool = false, lift: Double = 0) {
        c.setFillColor(Tint.night.cg()); c.fill(CGRect(origin: .zero, size: size))
        // A wide frame is all picture. Any other shape has the picture on top, closer in, and the words under it. Nothing that matters is
        // ever in the 200 at either side, so a narrow frame can leave those off and have a bigger picture.
        let full = size.width / size.height > 1.6, w = size.width, high = full ? size.height : min(w * 3 / 4, size.height * 0.66)
        let top = size.height > w * 1.1 ? (size.height - high) * 0.2 : 0
        let stageBox = CGRect(x: 0, y: top, width: w, height: high)
        let words = full ? CGRect(x: w * 0.1, y: size.height * (0.775 - lift), width: w * 0.8, height: size.height * 0.19) : CGRect(x: w * 0.05, y: stageBox.maxY + w * 0.03, width: w * 0.9, height: size.height - stageBox.maxY - w * 0.06)
        guard let part = show.reel.part(at: time), onScreen.indices.contains(part.shot) else { return }
        let shot = onScreen[part.shot], into = max(0, time - part.start), length = max(0.01, part.end - part.start), cue = show.cue(at: time)
        let now = Moment(time: time, into: into, share: min(1, into / length), cue: cue, loud: cue?.who.isEmpty == false ? show.loudness(at: time) : 0, mouth: cue?.who.isEmpty == false ? show.mouth(at: time) : Mouth(), calm: calm)
        c.saveGState(); c.clip(to: stageBox); c.translateBy(x: stageBox.midX - Self.wide / 2 * high / Self.tall, y: stageBox.minY); c.scaleBy(x: high / Self.tall, y: high / Self.tall)
        c.saveGState(); camera(c, shot, now); picture(c, part.shot, shot, CGSize(width: high * 16 / 9, height: high), now); c.restoreGState()
        tone(c, shot, now)
        if shot.kind == .title { titleCard(c, now) }
        if shot.kind == .credits, time > show.reel.roll { credits(c, time - show.reel.roll) }
        // Each cut to another place comes up from dark; cuts inside a scene are plain.
        let before = part.shot > 0 ? onScreen[part.shot - 1] : nil
        if before == nil || before?.scene != shot.scene || shot.kind == .credits, into < 0.5 { c.setFillColor(Tint.ink.cg(1 - into / 0.5)); c.fill(CGRect(x: 0, y: 0, width: Self.wide, height: Self.tall)) }
        c.restoreGState()
        if captions, let caption = show.reel.caption(at: time) { write(c, caption, words, plate: full) }
    }

    private func camera(_ c: CGContext, _ shot: Shot, _ now: Moment) {
        guard !now.calm else { return }
        let s = now.share, ease = s * s * (3 - 2 * s), pace = min(1, (show.reel.parts.first { $0.start <= now.time && now.time < $0.end }.map { $0.end - $0.start } ?? 4) / 6)   // a short shot moves less
        let (zoom, slide) = switch shot.move { case .hold: (1.0, 0.0); case .closer: (1 + 0.07 * ease * pace, 0); case .back: (1.07 - 0.07 * ease * pace, 0); case .left: (1.06, 34 * (1 - 2 * ease) * pace); case .right: (1.06, -34 * (1 - 2 * ease) * pace) }
        if shot.effect == .shake, now.into < 0.7 { let left = 1 - now.into / 0.7; c.translateBy(x: sin(now.into * 61) * 15 * left, y: sin(now.into * 47 + 1) * 10 * left) }
        c.translateBy(x: 800 + slide, y: 420); c.scaleBy(x: zoom, y: zoom); c.translateBy(x: -800, y: -420)
    }

    /// The light over everything, and one flash, never two. `calm` leaves the flash out.
    private func tone(_ c: CGContext, _ shot: Shot, _ now: Moment) {
        let all = CGRect(x: 0, y: 0, width: Self.wide, height: Self.tall)
        func wash(_ r: Double, _ g: Double, _ b: Double) { c.setBlendMode(.multiply); c.setFillColor(CGColor(srgbRed: r, green: g, blue: b, alpha: 1)); c.fill(all); c.setBlendMode(.normal) }
        switch shot.light ?? .plain {
        case .plain: break
        case .warm: wash(1, 0.95, 0.83)
        case .cold: wash(0.8, 0.9, 1)
        case .red: wash(1, 0.7, 0.66)
        case .dark: wash(0.8, 0.78, 0.9); c.shade([(0, .ink, 0.55), (0.35, .ink, 0), (0.65, .ink, 0), (1, .ink, 0.55)], from: p(0, 0), to: p(1600, 0))
        }
        if shot.effect == .flash, !now.calm, now.into < 0.5 { c.setFillColor(Tint.cream.cg(0.7 * (1 - now.into / 0.5))); c.fill(all) }
    }

    private func picture(_ c: CGContext, _ n: Int, _ shot: Shot, _ size: CGSize, _ now: Moment) {
        if kept[n]?.size != size {
            let layers = stages[drawnBy[n]]?.layers(shot) ?? [], still = layers.prefix { $0.still }
            var image: CGImage?
            if !still.isEmpty, let bake = Self.context(Int(size.width * 1.07), Int(size.height * 1.07)) {   // a little larger, for when the camera moves in
                bake.scaleBy(x: size.width * 1.07 / Self.wide, y: size.height * 1.07 / Self.tall)
                still.forEach { $0.draw(bake, now) }; image = bake.makeImage()
            }
            kept = kept.filter { abs($0.key - n) <= 1 && $0.value.size == size }   // no more than this one and its neighbors
            kept[n] = (image, size, Array(layers.dropFirst(still.count)))
        }
        guard let one = kept[n] else { return }
        if let image = one.still { c.interpolationQuality = .low; c.at(0, Self.tall, scale: 1, -1) { c.draw(image, in: CGRect(x: 0, y: 0, width: Self.wide, height: Self.tall)) } }
        one.moving.forEach { $0.draw(c, now) }
    }

    /// A drawing surface whose y goes down.
    static func context(_ w: Int, _ h: Int, into data: UnsafeMutableRawPointer? = nil, row: Int = 0) -> CGContext? {
        let c = CGContext(data: data, width: w, height: h, bitsPerComponent: 8, bytesPerRow: row, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        c?.translateBy(x: 0, y: CGFloat(h)); c?.scaleBy(x: 1, y: -1)
        return c
    }

    // MARK: Words

    enum Side { case left, middle }
    private static let bold = "HelveticaNeue-Bold", narrow = "HelveticaNeue-CondensedBlack"
    private static func line(_ text: String, _ font: String, _ size: Double, _ tint: Tint, _ alpha: Double = 1) -> CTLine {
        CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: [NSAttributedString.Key(kCTFontAttributeName as String): CTFontCreateWithName(font as CFString, size, nil), NSAttributedString.Key(kCTForegroundColorAttributeName as String): tint.cg(alpha)]))
    }
    static func width(_ text: String, _ font: String, _ size: Double) -> Double { CTLineGetTypographicBounds(line(text, font, size, .cream), nil, nil, nil) }
    /// One line whose letters stand on `y`.
    private static func put(_ c: CGContext, _ text: String, _ font: String, _ size: Double, _ tint: Tint, x: Double, y: Double, _ side: Side = .middle, alpha: Double = 1) {
        let line = line(text, font, size, tint, alpha), w = side == .middle ? CTLineGetTypographicBounds(line, nil, nil, nil) : 0
        c.saveGState(); c.textMatrix = CGAffineTransform(scaleX: 1, y: -1); c.textPosition = p(x - w / 2, y); CTLineDraw(line, c); c.restoreGState()
    }
    /// The biggest size up to `size` at which every line fits.
    private static func fit(_ lines: [String], _ font: String, _ size: Double, in width: Double) -> Double { min(size, (lines.map { size * width / max(1, Self.width($0, font, size)) }.min() ?? size)) }
    private func write(_ c: CGContext, _ caption: Caption, _ box: CGRect, plate: Bool) {
        let size = Self.fit(caption.lines, Self.bold, plate ? box.height * 0.27 : min(box.height * 0.2, box.width * 0.074), in: box.width * 0.94), step = size * 1.24, name = size * 0.62, sound = caption.who.isEmpty
        let tall = step * Double(caption.lines.count) + (sound ? 0 : name * 1.5), top = plate ? box.maxY - tall : box.minY + size * 0.3
        if plate {
            let wide = max(caption.lines.map { Self.width($0, Self.bold, size) }.max() ?? 0, Self.width(caption.who, Self.narrow, name)) + size * 1.3
            c.fill(Cut.box(box.midX - wide / 2, top - size * 0.34, wide, tall + size * 0.62, round: size * 0.3), .ink, 0.78)
        }
        if !sound { Self.put(c, caption.who, Self.narrow, name, .gold, x: box.midX, y: top + name) }
        for (i, line) in caption.lines.enumerated() { Self.put(c, line, Self.bold, size, sound ? .gold : .cream, x: box.midX, y: top + (sound ? 0 : name * 1.5) + step * Double(i) + size * 0.86) }
    }

    private func titleCard(_ c: CGContext, _ now: Moment) {
        let lines = Reel.wrap(show.title.uppercased(), max(12, min(20, show.title.count / 2 + 3))), size = Self.fit(lines, Self.narrow, lines.count > 2 ? 104 : 138, in: 1060), step = size * 1.02
        let top = 330 - step * Double(lines.count) / 2, shown = min(1, now.into / 1.2)
        for (i, line) in lines.enumerated() { Self.put(c, line, Self.narrow, size, .lamp, x: 800, y: top + step * Double(i) + size * 0.86, alpha: shown) }
        c.fill(Cut.box(800 - 190 * shown, top + step * Double(lines.count) + 26, 380 * shown, 5, round: 2), .gold, shown)
    }

    /// Everybody's name, all at once, at a size that fits.
    private func credits(_ c: CGContext, _ into: Double) {
        let shown = min(1, into / 0.6)
        c.setFillColor(Tint.ink.cg(0.5 * shown)); c.fill(CGRect(x: 0, y: 0, width: Self.wide, height: Self.tall))
        let rows = show.reel.credits.map { ($0.job, Reel.wrap($0.name, 46)) }, count = Double(rows.reduce(0) { $0 + $1.1.count })
        guard count > 0 else { return }
        let step = min(66, 720 / count), size = min(step * 0.72, rows.flatMap(\.1).map { step * 0.72 * 800 / max(800, Self.width($0, Self.bold, step * 0.72)) }.min() ?? 40)
        var y = 450 - step * count / 2 + step * 0.72
        for (job, names) in rows {
            Self.put(c, job.uppercased(), Self.narrow, size * 0.86, .gold, x: 510 - Self.width(job.uppercased(), Self.narrow, size * 0.86), y: y, .left, alpha: shown)
            for name in names { Self.put(c, name, Self.bold, size, .cream, x: 550, y: y, .left, alpha: shown); y += step }
        }
    }
}
