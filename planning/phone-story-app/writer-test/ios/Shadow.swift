// Shadow theater: paper people in front of a lit room. All of it is drawn from the show's own words, with no picture model, so it works for
// every show on every phone, and stands in when another look cannot make something.
import CoreGraphics
import Foundation

struct Shadow: Stage {
    let show: Showing
    private let troupe: [String: Figure], order: [String: Int]
    init(_ show: Showing) {
        self.show = show
        let cast = show.script?.cast ?? []
        troupe = Figure.troupe(cast); order = Dictionary(cast.enumerated().map { ($1.name, $0) }, uniquingKeysWith: { a, _ in a })
    }

    func layers(_ shot: Shot) -> [any Layer]? {
        let scene = shot.scene.flatMap { n in show.script?.scenes.indices.contains(n) == true ? show.script?.scenes[n] : nil }
        let place = scene.map { PaperSet(Director.placeWords($0), weather: shot.weather) }, light = place?.light ?? .lamp
        func backdrop(_ zoom: Double, _ x: Double, _ dim: Double) -> [any Layer] {
            guard let place else { return [Curtain()] }
            return [Backdrop(place: place, zoom: zoom, x: x, dim: dim)] + (place.outdoors && !shot.weather.isEmpty ? [Weather(kind: shot.weather)] : []) + (place.storm ? [Lightning()] : place.fire ? [Flicker()] : [])
        }
        switch shot.kind {
        case .title: return [Curtain(), Radio(y: 585, size: 0.5, light: .lamp)]
        case .credits: return [Curtain(), Radio(y: 560, size: 0.9, light: .lamp, until: show.reel.roll)]
        case .radio: return backdrop(1.25, 800, 0.5) + [Radio(y: 480, size: 1.25, light: light)]
        case .object:
            guard let scene, let shape = PaperThing.shape(scene.object) else { return nil }
            return backdrop(2.1, 640, 0.45) + [Thing(shape: shape, light: light)]
        case .wide:
            let spots: [[Double]] = [[], [600], [500, 1100], [350, 800, 1250]], who = shot.seen.filter { troupe[$0] != nil }.prefix(3)
            return backdrop(1, 800, 0.08) + actors(who.enumerated().map { ($1, spots[who.count][$0], $0 == 0 || who.count == 3 && $0 == 1 && who.count % 2 == 0) }, size: 1.14, light)
        case .two:
            let who = shot.seen.filter { troupe[$0] != nil }.prefix(2)
            return backdrop(1.45, 800, 0.2) + actors(who.enumerated().map { ($1, $0 == 0 ? 500 : 1100, $0 == 0) }, size: 1.85, light)
        case .close:
            guard let name = shot.seen.first, troupe[name] != nil else { return nil }
            let left = (order[name] ?? 0) % 2 == 0
            return backdrop(1.9, left ? 980 : 620, 0.28) + actors([(name, left ? 690 : 910, left)], size: 2.75, light)
        }
    }

    /// (name, where, facing right). Heads are kept at the same height whatever the person's size, except when all of them can be seen.
    private func actors(_ who: [(String, Double, Bool)], size: Double, _ light: Tint) -> [any Layer] {
        who.compactMap { name, x, right in
            guard let figure = troupe[name] else { return nil }
            let floor = size < 1.5 ? 726.0 : (size < 2.3 ? 176 : 150) + (figure.body == .person ? 505 * figure.height : 430) * size
            return Actor(name: name, figure: figure, x: x, floor: floor, size: size, right: right, light: light, phase: Double(order[name] ?? 0) * 1.7)
        }
    }

    private struct Backdrop: Layer {
        let still = true, place: PaperSet, zoom: Double, x: Double, dim: Double
        func draw(_ c: CGContext, _ now: Moment) {
            c.saveGState(); c.translateBy(x: 800, y: 430); c.scaleBy(x: zoom, y: zoom); c.translateBy(x: -min(max(x, 800 / zoom), 1600 - 800 / zoom), y: -min(max(430, 430 / zoom), 900 - 470 / zoom)); place.draw(c); c.restoreGState()
            c.setFillColor(Tint.plum.cg(dim)); c.fill(CGRect(x: 0, y: 0, width: 1600, height: 900))
            c.shade([(0, .ink, 0.42), (0.16, .ink, 0), (0.84, .ink, 0), (1, .ink, 0.42)], from: p(0, 0), to: p(1600, 0))   // darker toward the sides, like a little theater
        }
    }

    private struct Actor: Layer {
        let still = false, name: String, figure: Figure, x: Double, floor: Double, size: Double, right: Bool, light: Tint, phase: Double
        func draw(_ c: CGContext, _ now: Moment) {
            let talking = now.speaker == name, quiet = now.speaker.isEmpty
            let lit = talking ? 1.0 : quiet ? 0.6 : 0.12, breath = sin(now.time * 1.6 + phase)
            if talking { c.glow(p(x, floor - 330 * size * figure.height), 300 * size, light, 0.62 + 0.2 * now.loud) }
            let lift = talking && !now.calm ? 0.35 + 0.35 * sin(now.time * 2.1 + phase) * min(1, now.loud * 2 + 0.2) : talking ? 0.4 : 0
            c.at(x, floor, scale: right ? size : -size, size * (1 + 0.004 * breath)) {
                figure.draw(c, .init(open: talking ? now.loud : 0, lift: lift, sway: now.calm ? 0 : breath * (talking ? 1.4 : 0.6), lit: lit, light: light))
            }
        }
    }

    private struct Curtain: Layer {
        let still = true
        func draw(_ c: CGContext, _ now: Moment) {
            c.shade([(0, Tint(0x2A1649), 1), (1, .ink, 1)], from: p(0, 0), to: p(0, 900)); c.glow(p(800, 380), 900, Tint(0x7A4BB5), 0.65)
            for i in 0..<20 { let x = Double(i) * 84 - 20; c.shade2(x, 84) }
            for s in [-1.0, 1] { let e = s < 0 ? 0.0 : 1600
                for k in 0..<4 { let a = e - s * Double(k) * 62; c.sheet(Cut.blob([p(e + s * 60, -30), p(a - s * 120, -30), p(a - s * 86, 330), p(a - s * 20, 620), p(a - s * 74, 940), p(e + s * 60, 940)]), Tint(0x6E2C5A).mix(.plum, 0.25 + Double(3 - k) * 0.12), rim: .lamp, from: CGVector(dx: -s * 5, dy: 0), 0.35) } }
            c.sheet(Cut.blob([p(-60, -60), p(1660, -60), p(1660, 70), p(1400, 128), p(1200, 78), p(1000, 134), p(800, 84), p(600, 134), p(400, 78), p(200, 128), p(-60, 70)]), Tint(0x6E2C5A).mix(.plum, 0.3), rim: .gold, from: CGVector(dx: 0, dy: 7), 0.8)
            c.fill(Cut.box(0, 812, 1600, 90), .ink); c.fill(Cut.box(0, 806, 1600, 7), .gold, 0.7)
        }
    }

    /// The announcer has no body, only a set that glows with the voice.
    private struct Radio: Layer {
        let still = false, y: Double, size: Double, light: Tint
        var until = Double.infinity
        func draw(_ c: CGContext, _ now: Moment) {
            guard now.time < until else { return }
            let on = now.speaker == Script.announcer ? now.loud : 0
            c.glow(p(800, y - 30 * size), 520 * size, light, 0.35 + 0.55 * on)
            if !now.calm { for i in 0..<3 { let r = (now.time * 0.45 + Double(i) / 3).truncatingRemainder(dividingBy: 1); c.line(Cut.oval(800, y - 30 * size, (190 + 260 * r) * size, (190 + 260 * r) * size), light, 5, on * (1 - r) * 0.7) } }
            c.fill(Cut.box(800 - 330 * size, y + 178 * size, 660 * size, 26 * size, round: 6), Tint(0x1F1138))
            c.at(800, y, scale: size) { PaperThing.draw(c, "radio", light); c.fill(Cut.blob([p(-120, 20), p(-116, -70), p(0, -150), p(116, -70), p(120, 20)]), Tint(0xFFF2CC), 0.65 * on) }
        }
    }

    private struct Thing: Layer {
        let still = false, shape: String, light: Tint
        func draw(_ c: CGContext, _ now: Moment) {
            c.inside(Cut.poly([p(690, -20), p(910, -20), p(1250, 900), p(350, 900)])) { c.shade([(0, light, 0.42), (1, light, 0.04)], from: p(0, 0), to: p(0, 800)) }
            c.glow(p(800, 390), 480, light, 0.65)
            c.at(800, 390, scale: 1.25 + (now.calm ? 0 : 0.08 * now.share), turn: now.calm ? 0 : sin(now.time * 0.7) * 0.05) { PaperThing.draw(c, shape, light) }
        }
    }

    private struct Weather: Layer {
        let still = false, kind: String
        func draw(_ c: CGContext, _ now: Moment) {
            let t = now.calm ? 0 : now.time
            var dice = Score.Dice(kind)
            func part(_ n: Double) -> Double { (n.truncatingRemainder(dividingBy: 1) + 1).truncatingRemainder(dividingBy: 1) }
            switch kind {
            case "rain": let path = CGMutablePath(); for _ in 0..<130 { let x = Double(dice.pick(1800)) - 100, y = part(Double(dice.pick(1000)) / 1000 + t * (1.3 + Double(dice.pick(40)) / 100)) * 980 - 60; path.move(to: p(x - y * 0.12, y)); path.addLine(to: p(x - y * 0.12 - 6, y + 46)) }; c.line(path, .cream, 2.5, 0.36)
            case "snow": let path = CGMutablePath(); for _ in 0..<110 { let s = 3 + Double(dice.pick(5)), x = Double(dice.pick(1600)), y = part(Double(dice.pick(1000)) / 1000 + t * (0.05 + Double(dice.pick(50)) / 1000)) * 960 - 30; path.addPath(Cut.oval(x + sin(t + x) * 22, y, s, s)) }; c.fill(path, .cream, 0.8)
            default: for i in 0..<5 { let x = part(Double(i) * 0.23 + t * 0.012) * 2400 - 400; c.saveGState(); c.translateBy(x: x, y: 560 + Double(i % 3) * 60); c.scaleBy(x: 3.2, y: 0.6); c.glow(p(0, 0), 240, Tint(0xCFC3E6), 0.42); c.restoreGState() }
            }
        }
    }
    private struct Lightning: Layer {
        let still = false
        func draw(_ c: CGContext, _ now: Moment) {
            guard !now.calm else { return }
            let t = now.time.truncatingRemainder(dividingBy: 9.7), flash = t < 0.35 ? 1 - t / 0.35 : 0   // one soft flash, never a strobe
            guard flash > 0 else { return }
            c.setFillColor(Tint(0xE4DAF5).cg(0.38 * flash)); c.fill(CGRect(x: 0, y: 0, width: 1600, height: 900))
        }
    }
    private struct Flicker: Layer {
        let still = false
        func draw(_ c: CGContext, _ now: Moment) { c.glow(p(300, 640), 760, Tint(0xFFB45C), now.calm ? 0.14 : 0.14 + 0.04 * sin(now.time * 5.1) + 0.03 * sin(now.time * 8.3)) }
    }
}

private extension CGContext {
    /// One fold of a curtain.
    func shade2(_ x: Double, _ w: Double) { saveGState(); clip(to: CGRect(x: x, y: 0, width: w, height: 812)); shade([(0, .ink, 0.34), (0.45, Tint(0x9C82C9), 0.1), (1, .ink, 0.34)], from: p(x, 0), to: p(x + w, 0)); restoreGState() }
}
