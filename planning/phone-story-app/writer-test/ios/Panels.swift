// Painted panels: people cut out of their paintings, in front of painted rooms, with mouths that open on the words. What it has no painting for is
// left to the look's backup. Only Core Graphics here, so the phone, a movie and the Mac's test pictures get the same thing.
import CoreGraphics
import Foundation
import ImageIO

struct Panels: Stage {
    let show: Showing
    private let shadow: Shadow, album: Album, pictures: [String: Picture], order: [String: Int]
    init(_ show: Showing) {
        self.show = show; shadow = Shadow(show); album = Album(show.folder)
        pictures = Dictionary(show.visuals.pictures.filter { !$0.file.isEmpty }.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        order = Dictionary((show.script?.cast ?? []).enumerated().map { ($1.name, $0) }, uniquingKeysWith: { a, _ in a })
    }
    private func room(_ shot: Shot) -> Picture? {
        guard let script = show.script, let n = shot.scene, script.scenes.indices.contains(n) else { return nil }
        return pictures[Director.placeID(script, n)]
    }

    /// Opens the files a shot needs, before its first picture is due.
    func ready(_ shot: Shot) {
        if let room = room(shot) { album.open(room) }
        for name in shot.seen { if let one = pictures["person \(name)"] { album.open(one) } }
    }

    /// Decided from the record alone, without opening a file. nil: a painting is missing, so the backup draws this shot.
    func layers(_ shot: Shot) -> [any Layer]? {
        guard let script = show.script, let n = shot.scene, let room = room(shot) else { return shot.scene == nil ? shadow.layers(shot) : nil }
        let set = PaperSet(Director.placeWords(script.scenes[n]), weather: shot.weather), light = set.light
        func back(_ zoom: Double, _ x: Double, soft: Bool, dim: Double) -> [any Layer] {
            [soft || !album.isDeep(room) ? Room(album: album, picture: room, zoom: zoom, x: x, soft: soft, dim: dim) as any Layer : Through(album: album, picture: room, move: shot.move, dim: dim)] + (set.outdoors && !shot.weather.isEmpty ? [Shadow.Weather(kind: shot.weather)] : []) + (set.storm ? [Shadow.Lightning()] : set.fire ? [Shadow.Flicker()] : [])
        }
        func people(_ spots: [Double], face: Double, eyes: Double) -> [any Layer]? {
            let cast = shot.seen.compactMap { pictures["person \($0)"] }
            guard cast.count == shot.seen.count, cast.count <= spots.count else { return nil }
            return cast.enumerated().map { i, one in
                let name = shot.seen[i], x = spots[i]
                return Player(show: show, album: album, picture: one, name: name, company: Set(shot.seen), x: x, face: face, eyes: eyes, inward: abs(x - 800) < 40 ? 0 : x < 800 ? 1 : -1, light: light, phase: Double(order[name] ?? 0) * 1.7)
            } + [Foot()]
        }
        switch shot.kind {
        case .title, .credits: return shadow.layers(shot)
        case .radio: return back(1.2, 800, soft: true, dim: 0.42) + [Shadow.Radio(y: 480, size: 1.25, light: light)]
        case .object:
            guard let shape = PaperThing.shape(script.scenes[n].object) else { return nil }   // the painter gets small things wrong, so they stay cut paper
            return back(1.5, 800, soft: true, dim: 0.42) + [Shadow.Thing(shape: shape, light: light)]
        case .wide:
            let spots: [[Double]] = [[], [800], [540, 1060], [380, 800, 1220]]
            guard spots.indices.contains(shot.seen.count) else { return nil }
            let few = shot.seen.count < 3
            return people(spots[shot.seen.count], face: few ? 235 : 210, eyes: few ? 392 : 404).map { back(1, 800, soft: false, dim: 0.06) + $0 }
        case .two: return shot.seen.count == 2 ? people([475, 1125], face: 292, eyes: 352).map { back(1.2, 800, soft: true, dim: 0.08) + $0 } : nil
        case .close:
            guard let name = shot.seen.first else { return nil }
            let left = (order[name] ?? 0) % 2 == 0
            return people([left ? 690 : 910], face: 385, eyes: 350).map { back(1.35, left ? 1000 : 600, soft: true, dim: 0.08) + $0 }
        }
    }

    private struct Room: Layer {
        let still = true, album: Album, picture: Picture, zoom: Double, x: Double, soft: Bool, dim: Double
        func draw(_ c: CGContext, _ now: Moment) {
            let side = 1700 * zoom
            if let image = album.room(picture, soft: soft) {
                c.interpolationQuality = .high
                // The middle of a square painting; its outer edge is left off, because the painter sometimes frames its work.
                c.at(800 - min(max(x - 800, -(side - 1720) / 2), (side - 1720) / 2) * 0.5, 440, scale: 1, -1) { c.draw(image, in: CGRect(x: -side / 2, y: -side / 2, width: side, height: side)) }
            } else { c.setFillColor(Tint.plum.cg()); c.fill(CGRect(x: 0, y: 0, width: 1600, height: 900)) }
            Self.shade(c, dim)
        }
        static func shade(_ c: CGContext, _ dim: Double) {
            c.setFillColor(Tint.plum.cg(dim)); c.fill(CGRect(x: 0, y: 0, width: 1600, height: 900))
            c.shade([(0, .ink, 0.5), (0.2, .ink, 0), (0.8, .ink, 0), (1, .ink, 0.5)], from: p(0, 0), to: p(1600, 0))
            c.shade([(0, .ink, 0.35), (0.25, .ink, 0)], from: p(0, 0), to: p(0, 900))
        }
    }

    /// A room with depth: near things slide past far ones as the camera moves.
    private struct Through: Layer {
        let still = false, album: Album, picture: Picture, move: Shot.Move, dim: Double
        func draw(_ c: CGContext, _ now: Moment) {
            let s = now.share, ease = now.calm ? 0.5 : s * s * (3 - 2 * s)
            let (slide, push) = switch move { case .hold: (0.012 * (2 * ease - 1), 0.0); case .closer: (0, 0.16 * ease); case .back: (0, 0.16 * (1 - ease)); case .left: (0.05 * (1 - 2 * ease), 0.03); case .right: (0.05 * (2 * ease - 1), 0.03) }
            // A little wider than the picture, for when the whole camera moves. The same part of the painting a flat room shows.
            let all = CGRect(x: -60, y: -34, width: 1720, height: 968), side = 1700.0
            if let image = album.deep(picture)?.image(CGRect(x: (all.minX - 800) / side + 0.5, y: (all.minY - 440) / side + 0.5, width: all.width / side, height: all.height / side), slide: slide, push: push, edge: 0.045) {
                c.interpolationQuality = .low
                c.at(0, all.midY, scale: 1, -1) { c.draw(image, in: CGRect(x: all.minX, y: -all.height / 2, width: all.width, height: all.height)) }
            }
            Room.shade(c, dim)
        }
    }

    /// Dark at the foot of the picture, where the captions go and the paintings end.
    private struct Foot: Layer {
        let still = false
        func draw(_ c: CGContext, _ now: Moment) { c.inside(Cut.box(-60, 560, 1720, 400)) { c.shade([(0, .ink, 0), (0.55, .ink, 0.72), (1, .ink, 0.94)], from: p(0, 560), to: p(0, 900)) } }
    }

    private struct Player: Layer {
        let still = false; let show: Showing, album: Album, picture: Picture, name: String, company: Set<String>, x: Double, face: Double, eyes: Double, inward: Double, light: Tint, phase: Double
        func draw(_ c: CGContext, _ now: Moment) {
            let talking = now.speaker == name, breath = now.calm ? 0 : sin(now.time * 1.5 + phase)
            let lit = light(at: now.time)
            guard picture.cut == true else { return framed(c, lit, talking ? now.loud : 0) }
            let map = picture.face
            // Heads match, whoever is painted closer or farther away. A face that is large in its painting leaves little body, so it may grow a little.
            let side = map.map { min(max(face / $0.h, (900 - eyes) / (1.04 - $0.y - $0.h * 0.42)), face * 1.16 / $0.h) } ?? face * 2.3
            let at = map.map { p(($0.x + $0.w / 2) * side, ($0.y + $0.h * 0.42) * side) } ?? p(side / 2, side * 0.42)
            let flip = inward != 0 && (map?.turn ?? 0) * inward < -0.2
            let spot = (lit - 0.55) / 0.45
            if spot > 0 { c.glow(p(x, eyes - face * 0.1), face * 1.75, light, (0.42 + (talking ? 0.22 * now.loud : 0)) * spot) }
            c.at(x, eyes + breath * 2.2, scale: flip ? -1 : 1, 1, turn: breath * (talking ? 0.006 : 0.003)) {
                let box = CGRect(x: -at.x, y: at.y - side, width: side, height: side)   // drawn upside down below, so up is up again
                let shut = !now.calm && blinking(now.time)
                c.scaleBy(x: 1, y: -1); c.interpolationQuality = .medium
                if lit < 1, let image = album.person(picture, mouth: talking ? now.mouth : Mouth(), shut: shut, lit: false) { c.draw(image, in: box) }
                if lit > 0, let image = album.person(picture, mouth: talking ? now.mouth : Mouth(), shut: shut, lit: true) { c.setAlpha(lit); c.draw(image, in: box); c.setAlpha(1) }
            }
        }
        /// Whoever speaks comes up into the light, and the others go back. Quiet, or a voice from somewhere else, leaves everybody in half light. It is the
        /// middle of the last third of a second, so it never jumps, and the short quiet between two lines of one person hardly shows.
        private func light(at time: Double) -> Double {
            let steps = 8
            return (0..<steps).reduce(0) { sum, n in
                let who = show.cue(at: time - 0.35 * Double(n) / Double(steps))?.who ?? ""
                return sum + (who == name ? 1 : company.contains(who) ? 0 : 0.55)
            } / Double(steps)
        }
        /// Eyes close for a moment every few seconds, always at the same times for the same person.
        private func blinking(_ time: Double) -> Bool {
            let every = 3.7 + phase.truncatingRemainder(dividingBy: 1.3), n = (time + phase * 2) / every
            return (n - n.rounded(.down)) * every < 0.14
        }
        /// A painting that could not be cut out hangs in a gold frame, and glows with the voice.
        private func framed(_ c: CGContext, _ lit: Double, _ loud: Double) {
            let side = face * 1.7, box = CGRect(x: x - side / 2, y: eyes - side * 0.46, width: side, height: side)
            c.glow(p(box.midX, box.midY), side * 1.05, light, (0.2 + 0.5 * loud) * lit)
            c.fill(Cut.box(box.minX - 14, box.minY - 14, side + 28, side + 28, round: 8), .gold)
            if let image = album.person(picture, mouth: Mouth(), shut: false, lit: lit > 0.5) { c.at(0, box.maxY, scale: 1, -1) { c.interpolationQuality = .medium; c.draw(image, in: CGRect(x: box.minX, y: 0, width: side, height: side)) } }
        }
    }
}

/// The paintings of one show, opened when first needed. Each projector has its own, and it is only ever used by one drawing at a time.
final class Album {
    private let folder: URL?
    private var plain: [String: Dots] = [:], ready: [String: CGImage] = [:], used: [String] = []
    private var through: (file: String, room: Diorama)?
    private static let steps = 12.0   // how many ways a mouth can be open
    init(_ folder: URL?) { self.folder = folder }

    func open(_ picture: Picture) { if picture.kind == .person { _ = person(picture, mouth: Mouth(), shut: false, lit: false); _ = person(picture, mouth: Mouth(), shut: false, lit: true) } else { _ = dots(picture) } }

    private func dots(_ picture: Picture) -> Dots? {
        if let hit = plain[picture.file] { return hit }
        guard let folder, let source = CGImageSourceCreateWithURL(folder.appending(path: picture.file) as CFURL, nil), let image = CGImageSourceCreateImageAtIndex(source, 0, nil), var dots = Dots(image, side: 512) else { return nil }
        if picture.cut == true { dots.soften() }
        // This shot and the next can need three people and a room each. More would only sit in memory.
        used.append(picture.file)
        if used.count > 8 { let old = used.removeFirst(); plain[old] = nil; ready = ready.filter { !$0.key.hasPrefix(old) } }
        plain[picture.file] = dots
        return dots
    }
    /// Only looks whether the file is there, since it is asked for every shot of a show before anything is drawn.
    func isDeep(_ picture: Picture) -> Bool { folder.map { FileManager.default.fileExists(atPath: Depth.file($0.appending(path: picture.file)).path) } ?? false }
    func deep(_ picture: Picture) -> Diorama? {
        if let through, through.file == picture.file { return through.room }
        guard let folder, let map = DepthMap(Depth.file(folder.appending(path: picture.file))), var dots = dots(picture) else { return nil }
        dots.trim(0.045)
        let room = Diorama(dots, map); through = (picture.file, room); return room
    }
    func room(_ picture: Picture, soft: Bool) -> CGImage? {
        guard var dots = dots(picture) else { return nil }
        dots.trim(0.045)
        if soft { dots.blur(5); dots.blur(5) }
        return dots.image
    }
    /// Somebody at this moment: how far the mouth is open, 0 to 1, eyes open or shut, in the light or out of it.
    func person(_ picture: Picture, mouth: Mouth, shut: Bool, lit: Bool) -> CGImage? {
        func step(_ v: Float, _ count: Double) -> Int { picture.face == nil ? 0 : Int((Double(min(1, max(0, v))) * count).rounded()) }
        let open = step(mouth.open, Self.steps), round = step(mouth.round, 3), shut = shut && picture.face?.eyes.isEmpty == false
        let key = "\(picture.file) \(open) \(round) \(shut) \(lit)"
        if let hit = ready[key] { return hit }
        guard var dots = dots(picture) else { return nil }
        if let face = picture.face {
            if round > 0 { dots.purse(face, Double(round) / 3) }
            if open > 0 { dots.speak(face, Double(open) / Self.steps, narrow: Double(round) / 3) }
            if shut { dots.blink(face) }
        }
        if !lit { dots.dim() }
        let image = dots.image
        if ready.count > 64 { ready = [:] }   // about 1 MB each
        if !shut || open == 0 && round == 0 { ready[key] = image }
        return image
    }
}

extension Dots {
    /// Lets the sides and the foot of a cutout fade away where the painting ended.
    mutating func soften() {
        let n = Double(side), from = v
        for y in 0..<side { for x in 0..<side {
            let i = (y * side + x) * 4
            guard v[i + 3] > 0 else { continue }
            // The dark background shows in the outermost dots, so those go.
            var rim = Int(v[i + 3])
            for (a, b) in [(2, 0), (-2, 0), (0, 2), (0, -2)] { rim = min(rim, Int(from[(min(max(y + b, 0), side - 1) * side + min(max(x + a, 0), side - 1)) * 4 + 3])) }
            if rim < Int(v[i + 3]) { let k = Double(rim) / Double(v[i + 3]); for c in 0..<4 { v[i + c] = UInt8(Double(v[i + c]) * k) } }
            let edge = min(Double(x), n - 1 - Double(x)) / (n * 0.07), foot = (n - 1 - Double(y)) / (n * 0.13), k = min(1, edge) * min(1, foot)
            guard k < 1 else { continue }
            let s = k * k * (3 - 2 * k)
            for c in 0..<4 { v[i + c] = UInt8(Double(v[i + c]) * s) }
        } }
    }
    /// Out of the light: darker, and a little toward purple.
    mutating func dim() {
        let share = [150, 112, 122]   // of 256: blue, green, red
        for i in stride(from: 0, to: v.count, by: 4) where v[i + 3] > 0 { for c in 0..<3 { v[i + c] = UInt8((Int(v[i + c]) * share[c]) >> 8) } }
    }
    /// Leaves off this share of every edge.
    mutating func trim(_ share: Double) {
        guard let whole = image, let part = whole.cropping(to: CGRect(x: 0, y: 0, width: side, height: side).insetBy(dx: Double(side) * share, dy: Double(side) * share)), let made = Dots(part, side: side) else { return }
        self = made
    }
    /// The same all round, so it reads as distance.
    mutating func blur(_ r: Int) {
        for down in [false, true] {
            let from = v, step = down ? side * 4 : 4, line = down ? 4 : side * 4, count = r * 2 + 1
            for a in 0..<side { for c in 0..<3 {
                func at(_ b: Int) -> Int { Int(from[a * line + min(max(b, 0), side - 1) * step + c]) }
                var sum = (-r...r).reduce(0) { $0 + at($1) }
                for b in 0..<side { v[a * line + b * step + c] = UInt8(sum / count); sum += at(b + r + 1) - at(b - r) }
            } }
        }
    }

    /// The dots from here to there that are in the picture. None when a face runs off its edge.
    private func within(_ from: Double, _ to: Double) -> Range<Int> { let a = min(max(0, Int(from)), side); return a..<max(a, min(side, Int(to) + 1)) }
    private func dot(_ x: Int, _ y: Double, _ c: Int, _ from: [UInt8]) -> Double {
        let low = min(max(Int(y), 0), side - 1), high = min(low + 1, side - 1), k = min(1, max(0, y - Double(low)))
        return Double(from[(low * side + x) * 4 + c]) * (1 - k) + Double(from[(high * side + x) * 4 + c]) * k
    }

    /// Rounds the lips, as for O: the mouth and the skin beside it move toward the middle.
    mutating func purse(_ face: FaceMap, _ much: Double) {
        let n = Double(side), from = v, left = face.mouth[0] * n, right = face.mouth[3] * n, middle = (left + right) / 2, half = max(2, (right - left) / 2), reach = half * 2.1
        let line = face.mouth[2] * n, up = (face.mouth[2] - face.y) * n * 0.22, down = max(4, (face.chin - face.mouth[2]) * n * 0.9)
        for y in within(line - up, line + down) {
            let v1 = (Double(y) - line) / (Double(y) < line ? up : down), tall = max(0, 1 - v1 * v1)
            for x in within(middle - reach, middle + reach) {
                let u = (Double(x) - middle) / reach, w = max(0, 1 - u * u), source = middle + (Double(x) - middle) * (1 + 0.42 * much * w * w * tall * tall)
                let low = min(max(Int(source), 0), side - 1), high = min(low + 1, side - 1), k = min(1, max(0, source - Double(low))), i = (y * side + x) * 4
                for c in 0..<4 { v[i + c] = UInt8(Double(from[(y * side + low) * 4 + c]) * (1 - k) + Double(from[(y * side + high) * 4 + c]) * k) }
            }
        }
    }

    /// Opens the mouth: everything below the line between the lips moves down, less and less toward the neck and the cheeks, and the gap is dark.
    mutating func speak(_ face: FaceMap, _ open: Double, narrow: Double = 0) {
        let n = Double(side), from = v, left = face.mouth[0] * n, right = face.mouth[3] * n, middle = (left + right) / 2, half = max(2, (right - left) / 2 * (1 - 0.3 * narrow))
        let drop = open * min(face.h * 0.085, (right - left) / n * 0.42 + 0.008) * n, reach = max((face.chin - face.mouth[2]) * n * 1.5, drop * 3), wide = half
        let slope = (face.mouth[4] - face.mouth[1]) * n / max(1, right - left), corner = (face.mouth[1] + face.mouth[4]) / 2 * n, sag = face.mouth[2] * n - corner
        for x in within(middle - wide, middle + wide) {
            let u = (Double(x) - middle) / half, lips = max(0, 1 - u * u)
            let line = corner + slope * (Double(x) - middle) + sag * lips   // where the lips part here
            let gap = drop * min(1, lips * 1.5)
            guard gap > 0.05 else { continue }
            for y in within(line, line + reach) {
                let d = Double(y) - line, i = (y * side + x) * 4
                let source = line + (d < gap ? 0 : (d - gap) / max(1, reach - gap) * reach)
                let dark = min(1, max(0, gap - d + 0.5)) * min(1, max(0, d + 0.5))
                let deep = min(1, d / max(1, gap)), inside: [Double] = [20 + 22 * deep, 14 + 18 * deep, 34 + 66 * deep]   // blue, green, red: darkest under the upper lip, the tongue below
                let solid = Double(from[i + 3]) / 255
                for c in 0..<3 {
                    let skin = dot(x, source, c, from) * (1 - dark), mouth = inside[c] * dark * solid
                    v[i + c] = UInt8(min(255, max(0, skin + mouth)))
                }
                v[i + 3] = UInt8(min(255, max(0, dot(x, source, 3, from))))
            }
        }
    }

    /// Shuts the eyes: the lid above each one comes down over it, with a dark line where it ends.
    mutating func blink(_ face: FaceMap) {
        let n = Double(side), from = v
        for eye in face.eyes where eye.count == 4 {
            let cx = (eye[0] + eye[2]) / 2 * n, cy = (eye[1] + eye[3]) / 2 * n, rx = max(2, (eye[2] - eye[0]) / 2 * n * 1.22), ry = max(1.5, (eye[3] - eye[1]) / 2 * n * 1.35)
            for x in within(cx - rx, cx + rx) {
                let u = (Double(x) - cx) / rx, tall = ry * max(0, 1 - u * u).squareRoot()
                guard tall > 0.5 else { continue }
                let top = cy - tall, low = cy + tall
                for y in within(top, low) {
                    let k = (Double(y) - top) / (low - top), i = (y * side + x) * 4, soft = min(1, (1 - abs(u)) * 5) * min(1, k * 4), lash = max(0, 1 - abs(k - 0.86) * 9) * 0.6
                    for c in 0..<3 { let lid = dot(x, top - (1 - k) * tall * 0.9 - 1, c, from) * (1 - lash); v[i + c] = UInt8(min(255, max(0, Double(v[i + c]) * (1 - soft) + lid * soft))) }
                }
            }
        }
    }
}
