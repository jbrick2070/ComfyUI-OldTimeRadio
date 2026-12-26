// The places and the things, cut from paper. A place is worked out from its words, so every story gets a room that fits, with no AI.
import CoreGraphics
import Foundation

struct PaperSet: Equatable, Sendable {
    enum Kind: String, CaseIterable, Sendable { case parlor, bedroom, kitchen, office, hall, cellar, attic, shop, space, engine, train, platform, street, sea, heath, forest, plain }
    enum Hour: Sendable { case night, dawn, day, dusk }
    var kind = Kind.plain, hour = Hour.dusk, fire = false, storm = false
    let seed: String
    var outdoors: Bool { [.platform, .street, .sea, .heath, .forest].contains(kind) }

    init(_ words: String, weather: String = "") {
        seed = words
        func has(_ any: String) -> Bool { words.range(of: "\\b(\(any))\\b", options: [.regularExpression, .caseInsensitive]) != nil }
        // The surest words come first: a "train station" is a platform, and a "ship’s kitchen" is a kitchen.
        let rows: [(Kind, String)] = [(.platform, "platform|train station|railway station|station platform"), (.train, "train|railway|carriage|compartment"), (.bedroom, "bedroom|bed|hospital|ward"), (.kitchen, "kitchen|diner|cafe|mess hall|galley|bakery"),
            (.engine, "engine room|engine bay|engine|boiler|machinery|factory|workshop|garage|reactor"), (.space, "bridge of|bridge|cockpit|space|orbit|airlock|spaceship|starship|capsule|moon base|observatory|control room|dome"), (.attic, "attic|loft|rafters"), (.cellar, "cellar|basement|cave|tunnel|crypt|dungeon|vault|mine"),
            (.hall, "hall|hallway|corridor|stairs|staircase|front door|lobby|entrance"), (.shop, "shop|store|market|museum|library|archive|shelves"), (.office, "office|laboratory|lab|studio|station|newsroom|boardroom|courtroom|classroom|school|control"), (.parlor, "parlor|parlour|sitting room|living room|study|drawing room|villa|mansion|inn|tavern|theater|theatre|palace|castle|dining"),
            (.sea, "sea|ocean|dock|harbor|harbour|beach|shore|causeway|lighthouse|cliff|island|boat|ship|deck|river|tide|pier"), (.forest, "forest|woods|jungle|trees|orchard|garden|park"), (.street, "street|alley|city|town|square|rooftop|village|road|porch"), (.heath, "heath|moor|field|hill|hills|mountain|desert|farm|meadow|graveyard|cemetery|battlefield|plain")]
        kind = rows.first { has($0.1) }?.0 ?? .plain
        hour = has("night|midnight|moon|moonlit|moonlight|stars|past three") ? .night : has("dawn|sunrise|morning") ? .dawn : has("dusk|sunset|evening|twilight|fading") ? .dusk : has("day|daylight|noon|sunlight|sunny|sun|afternoon|bright|green") ? .day : has("dark|gloomy|candle") ? .night : .dusk
        fire = has("fire|fireplace|hearth|candle|lantern|torch"); storm = has("storm|lightning|thunder") && weather != "snow"
    }

    var sky: (top: Tint, low: Tint) {
        switch hour {
        case .night: (Tint(0x1A1038), Tint(0x5B3E93))
        case .dawn: (Tint(0x53398A), Tint(0xF0B98A))
        case .day: (Tint(0x8E7CC4), Tint(0xF6E3B4))
        case .dusk: (Tint(0x35206A), Tint(0xD98F62))
        }
    }
    /// What catches the edge of every figure.
    var light: Tint { hour == .night && !fire ? Tint(0xE4DAF5) : Tint(0xF6D88F) }

    // MARK: Drawing, 1600 by 900, with the floor at 712. The bottom fifth is left plain for captions.
    static let floor = 712.0

    func draw(_ c: CGContext) {
        var dice = Score.Dice(seed)
        let far = sky.low.mix(.velvet, 0.55), wall = Tint(0x5A3E94).mix(sky.low, hour == .day ? 0.34 : hour == .night ? 0.04 : 0.18), mid = Tint(0x3A2468), near = Tint(0x1F1138), f = Self.floor
        func heaven(_ box: CGRect, _ dice: inout Score.Dice) {
            c.inside(CGPath(rect: box, transform: nil)) {
                c.shade([(0, sky.top, 1), (0.62, sky.top.mix(sky.low, 0.6), 1), (1, sky.low, 1)], from: p(box.minX, box.minY), to: p(box.minX, box.maxY))
                if hour == .night { for _ in 0..<Int(box.width / 14) { let s = 1 + Double(dice.pick(3)) * 0.7; c.fill(Cut.oval(box.minX + Double(dice.pick(1000)) / 1000 * box.width, box.minY + Double(dice.pick(1000)) / 1000 * box.height * 0.75, s, s), .cream, 0.75) } }
                let round = p(box.minX + box.width * 0.72, box.minY + box.height * (hour == .dawn || hour == .dusk ? 0.62 : 0.3)), r = min(box.width, box.height) * 0.12
                c.glow(round, r * 5, light, 0.55); c.fill(Cut.oval(round.x, round.y, r, r), hour == .night ? Tint(0xF3EBFA) : Tint(0xFFEFC4))
            }
        }
        func ground(_ t: Tint) { c.inside(Cut.box(0, f, 1600, 188)) { c.shade([(0, t, 1), (1, .ink, 1)], from: p(0, f), to: p(0, 900)) } }
        func floorBoards(_ t: Tint) { c.inside(Cut.box(0, f, 1600, 188)) { ground(t); for i in -8...8 { c.line(Cut.poly([p(800 + Double(i) * 105, f), p(800 + Double(i) * 210, 900)]), .ink, 3, 0.35) } }; c.fill(Cut.box(0, f - 4, 1600, 8), near) }
        func walls(_ t: Tint, stripes: Bool = false) {
            c.shade([(0, t.mix(.ink, 0.35), 1), (0.55, t, 1), (1, t.mix(.ink, 0.25), 1)], from: p(0, 0), to: p(0, f))
            if stripes { for i in 0..<27 { c.fill(Cut.box(Double(i) * 62, 0, 22, f), .cream, 0.045) } }
        }
        func window(_ x: Double, _ y: Double, _ w: Double, _ h: Double, panes: (Int, Int) = (2, 3), curtains: Bool = false, arch: Bool = false) {
            c.glow(p(x + w / 2, y + h / 2), max(w, h) * 1.15, light, hour == .night ? 0.28 : 0.5)
            c.fill(Cut.box(x - 16, y - 16, w + 32, h + 32, round: arch ? w / 2 : 4), near)
            c.inside(Cut.box(x, y, w, h, round: arch ? w / 2 : 0)) { heaven(CGRect(x: x, y: y, width: w, height: h), &dice); skyline(CGRect(x: x, y: y, width: w, height: h)) }
            for i in 1..<max(2, panes.0) { c.fill(Cut.box(x + w * Double(i) / Double(panes.0) - 5, y, 10, h), near) }
            for i in 1..<max(2, panes.1) { c.fill(Cut.box(x, y + h * Double(i) / Double(panes.1) - 5, w, 10), near) }
            c.fill(Cut.box(x - 30, y + h + 12, w + 60, 18, round: 3), mid)
            if curtains {
                let red = Tint(0x7A2F5C).mix(.plum, 0.35)
                for s in [-1.0, 1] { let e = s < 0 ? x : x + w; c.sheet(Cut.blob([p(e + s * 70, y - 44), p(e - s * 62, y - 44), p(e - s * 36, y + h * 0.42), p(e + s * 18, y + h * 0.6), p(e - s * 4, y + h + 70), p(e + s * 76, y + h + 70)]), red, rim: light, from: CGVector(dx: -s * 4, dy: 0), 0.4) }
                c.fill(Cut.box(x - 86, y - 60, w + 172, 20, round: 10), .gold.mix(.plum, 0.35))
            }
        }
        func skyline(_ b: CGRect) {
            let base = b.maxY; var x = b.minX - 10
            while x < b.maxX { let w = 26 + Double(dice.pick(44)), h = b.height * (0.12 + Double(dice.pick(20)) / 100); c.fill(Cut.poly([p(x, base), p(x, base - h), p(x + w / 2, base - h - Double(dice.pick(2)) * 20), p(x + w, base - h), p(x + w, base)]), far.mix(.ink, 0.3)); x += w - 2 }
        }
        func hills(_ y: Double, _ t: Tint, _ rough: Double) { var points = [p(-40, 900)]; for i in 0...8 { points.append(p(Double(i) * 210 - 40, y + (Double(dice.pick(100)) / 100 - 0.5) * rough)) }; points.append(p(1680, 900)); c.fill(Cut.blob(points), t) }
        func tree(_ x: Double, _ h: Double, _ t: Tint, bare: Bool) {
            c.fill(Cut.poly([p(x - h * 0.035, f + 20), p(x - h * 0.018, f - h * 0.6), p(x + h * 0.018, f - h * 0.6), p(x + h * 0.04, f + 20)]), t)
            if bare { for (dx, dy, w) in [(-0.22, 0.86, 9.0), (0.2, 0.9, 9), (-0.1, 1.0, 6), (0.32, 0.72, 6), (-0.32, 0.68, 6)] { c.line(Cut.blob([p(x, f - h * 0.45), p(x + h * dx * 0.4, f - h * (dy - 0.2)), p(x + h * dx, f - h * dy)], closed: false), t, w * h / 500) } }
            else { for (dx, dy, r) in [(0.0, 0.86, 0.2), (-0.15, 0.7, 0.17), (0.16, 0.72, 0.18), (0.02, 0.62, 0.18)] { c.fill(Cut.oval(x + h * dx, f - h * dy, h * r, h * r * 0.86), t) } }
        }
        func lamp(_ x: Double, _ y: Double, _ drop: Double) { c.line(Cut.poly([p(x, 0), p(x, y - 40)]), near, 5); c.glow(p(x, y + 20), 330, .lamp, 0.55); c.fill(Cut.poly([p(x - 20, y - 42), p(x + 20, y - 42), p(x + 74, y + 12), p(x - 74, y + 12)]), near); c.fill(Cut.oval(x, y + 14, 26, 12), Tint(0xFFF2CC)) }
        func table(_ x: Double, _ w: Double, _ y: Double = 566) { c.sheet(Cut.box(x, y, w, 24, round: 5), near, rim: light, from: CGVector(dx: 0, dy: -4), 0.5); for e in [x + 22, x + w - 44] { c.fill(Cut.box(e, y + 20, 22, f - y - 16), near) } }
        func shelves(_ x: Double, _ y: Double, _ w: Double, _ h: Double, _ rows: Int, jars: Bool) {
            c.fill(Cut.box(x, y, w, h), mid)
            for r in 0..<rows { let low = y + h * Double(r + 1) / Double(rows), high = h / Double(rows); var at = x + 14
                while at < x + w - 34 { let b = 14 + Double(dice.pick(16)), t = high * (0.5 + Double(dice.pick(28)) / 100), tint = [near, far, Tint(0x7A2F5C).mix(.plum, 0.3), .gold.mix(.plum, 0.5), .velvet][dice.pick(5)]
                    if dice.pick(6) > 0 { c.fill(jars ? Cut.box(at, low - t, b + 10, t, round: 8) : Cut.box(at, low - t, b, t), tint) }; at += b + (jars ? 18 : 3) }
                c.fill(Cut.box(x, low - 6, w, 12), near) }
            c.line(CGPath(rect: CGRect(x: x, y: y, width: w, height: h), transform: nil), near, 14)
        }
        func fireplace(_ x: Double) {
            c.sheet(Cut.box(x - 150, 398, 300, f - 398), near, rim: light, from: CGVector(dx: 0, dy: -4), 0.4); c.fill(Cut.box(x - 176, 378, 352, 28, round: 4), mid)
            c.inside(Cut.box(x - 100, 470, 200, f - 470, round: 60)) { c.fill(Cut.box(x - 100, 470, 200, 250), Tint(0x3A1420)); c.glow(p(x, 700), 190, Tint(0xFFB45C), 1)
                for (dx, h, t) in [(-46.0, 90.0, 0xE98A3C), (0, 140, 0xF2A94A), (44, 100, 0xE98A3C), (4, 80, 0xFFE3A0)] as [(Double, Double, UInt32)] { c.fill(Cut.blob([p(x + dx - 26, f), p(x + dx - 20, f - h * 0.45), p(x + dx + 4, f - h), p(x + dx + 24, f - h * 0.4), p(x + dx + 26, f)]), Tint(t)) } }
            c.glow(p(x, 660), 520, Tint(0xFFB45C), 0.3)
        }

        switch kind {
        case .parlor, .plain:
            walls(wall, stripes: kind == .parlor); window(610, 120, 380, 430, curtains: true)
            if kind == .parlor { if fire { fireplace(260) } else { shelves(90, 190, 300, f - 190, 4, jars: false) }
                for (x, w, h) in [(1140.0, 120.0, 150.0), (1310, 150, 110)] { c.fill(Cut.box(x, 200, w, h), .gold.mix(.plum, 0.45)); c.fill(Cut.box(x + 12, 212, w - 24, h - 24), far); c.fill(Cut.oval(x + w / 2, 200 + h * 0.62, w * 0.2, h * 0.24), near) }
                c.sheet(Cut.blob([p(1210, f), p(1200, 560), p(1226, 440), p(1330, 420), p(1420, 450), p(1436, 566), p(1424, f)]), near, rim: light, from: CGVector(dx: -4, dy: -3), 0.4) }
            floorBoards(mid)
        case .bedroom:
            walls(wall, stripes: true); window(930, 130, 280, 390, curtains: true)
            c.sheet(Cut.box(90, 400, 40, f - 400, round: 10), near, rim: light, from: CGVector(dx: 4, dy: -3), 0.4); c.fill(Cut.box(110, 556, 520, 116, round: 14), Tint(0x8D79B8)); c.fill(Cut.blob([p(140, 560), p(170, 512), p(262, 516), p(284, 566)]), .cream.mix(.velvet, 0.25)); c.fill(Cut.blob([p(270, 566), p(400, 528), p(560, 548), p(646, 590), p(640, 690), p(280, 690)]), Tint(0x7A2F5C).mix(.plum, 0.25)); c.fill(Cut.box(624, 500, 30, f - 500, round: 8), near)
            table(1330, 160, 580); c.glow(p(1410, 510), 240, .lamp, 0.7); c.fill(Cut.box(1402, 530, 16, 52), .cream); c.fill(Cut.blob([p(1402, 530), p(1410, 496), p(1418, 530)]), Tint(0xFFE3A0)); floorBoards(mid)
        case .kitchen:
            walls(wall.mix(.lilac, 0.15)); c.inside(Cut.box(0, 430, 1600, 170)) { for r in 0..<4 { for k in 0..<27 where (r + k) % 2 == 0 { c.fill(Cut.box(Double(k) * 60, 430 + Double(r) * 44, 58, 42), .cream, 0.09) } } }
            window(620, 130, 330, 260, panes: (2, 2)); shelves(130, 130, 330, 220, 2, jars: true); lamp(1190, 210, 0)
            c.sheet(Cut.box(60, 580, 760, f - 580), near, rim: light, from: CGVector(dx: 0, dy: -4), 0.5); c.sheet(Cut.box(1080, 540, 330, f - 540, round: 8), mid, rim: light, from: CGVector(dx: 0, dy: -4), 0.4); c.fill(Cut.box(1120, 600, 250, 80, round: 6), near); c.fill(Cut.blob([p(1180, 540), p(1176, 494), p(1250, 490), p(1290, 505), p(1262, 540)]), near); c.fill(Cut.box(200, 536, 80, 46, round: 8), mid); c.fill(Cut.blob([p(420, 580), p(400, 540), p(480, 540), p(462, 580)]), .gold.mix(.plum, 0.4)); floorBoards(mid)
        case .office:
            walls(wall); window(560, 130, 480, 330, panes: (4, 2)); shelves(80, 230, 270, f - 230, 4, jars: false); lamp(800, 80, 0)
            c.fill(Cut.box(1180, 190, 280, 180), near); c.fill(Cut.box(1194, 204, 252, 152), Tint(0x5C9088).mix(.plum, 0.5)); c.line(Cut.blob([p(1210, 320), p(1270, 250), p(1320, 300), p(1420, 226)], closed: false), light, 4)
            table(1080, 440); c.fill(Cut.box(1180, 480, 120, 86, round: 6), near); c.fill(Cut.box(1190, 490, 100, 64), light, 0.6); floorBoards(mid)
        case .hall:
            walls(wall.mix(.ink, 0.12), stripes: true); window(700, 90, 200, 180, panes: (3, 1), arch: false)
            c.fill(Cut.box(676, 290, 248, f - 290), near); c.sheet(Cut.box(694, 308, 212, f - 308), Tint(0x5E3550), rim: light, from: CGVector(dx: 3, dy: -3), 0.5); for y in [340.0, 520] { c.line(CGPath(rect: CGRect(x: 722, y: y, width: 156, height: 150), transform: nil), near, 6) }; c.fill(Cut.oval(886, 520, 9, 9), .gold)
            for i in 0..<9 { let x = 1010 + Double(i) * 66, y = f - Double(i + 1) * 56; c.sheet(Cut.box(x, y, 700, f - y), mid.mix(near, Double(i) / 12), rim: light, from: CGVector(dx: 0, dy: -4), 0.35); c.fill(Cut.box(x + 28, y - 130, 9, 130), near) }
            c.line(Cut.poly([p(1040, f - 190), p(1600, f - 665)]), near, 16); lamp(330, 260, 0); floorBoards(mid)
        case .cellar:
            walls(Tint(0x3E2A6B).mix(sky.low, 0.08)); for r in 0..<12 { for k in 0..<13 { let x = Double(k) * 130 - (r % 2 == 0 ? 0 : 64); c.line(CGPath(rect: CGRect(x: x, y: Double(r) * 60, width: 130, height: 60), transform: nil), .ink, 4, 0.28) } }
            window(720, 90, 230, 110, panes: (4, 1)); c.inside(Cut.poly([p(720, 110), p(950, 110), p(1180, f), p(560, f)])) { c.shade([(0, light, 0.26), (1, light, 0.02)], from: p(0, 110), to: p(0, f)) }
            for (x, s) in [(190.0, 1.0), (360, 0.8), (1330, 1.1)] { c.sheet(Cut.blob([p(x - 70 * s, f), p(x - 86 * s, f - 90 * s), p(x - 66 * s, f - 180 * s), p(x + 66 * s, f - 180 * s), p(x + 86 * s, f - 90 * s), p(x + 70 * s, f)]), near, rim: light, from: CGVector(dx: 3, dy: -4), 0.4); for y in [40.0, 140] { c.fill(Cut.box(x - 80 * s, f - y * s - 8, 160 * s, 10), mid) } }
            lamp(1130, 250, 0); ground(near); c.fill(Cut.box(0, f, 1600, 188), near)
        case .attic:
            c.fill(Cut.box(0, 0, 1600, 900), near); c.fill(Cut.poly([p(800, -80), p(1560, f), p(40, f)]), wall); for i in 1..<9 { let y = Double(i) * 88; c.line(Cut.poly([p(800 - y * 0.98, y), p(800 + y * 0.98, y)]), .ink, 3, 0.25) }
            window(700, 190, 200, 230, panes: (2, 2), arch: true); for s in [-1.0, 1] { c.line(Cut.poly([p(800, -70), p(800 + s * 770, f)]), mid, 34); c.line(Cut.poly([p(800 + s * 300, 300), p(800 + s * 300, f)]), mid, 22) }
            for (x, y, w, h) in [(210.0, 590.0, 190.0, 122.0), (330, 500, 130, 92), (1130, 600, 230, 112), (1190, 510, 120, 92)] { c.sheet(Cut.box(x, y, w, h, round: 3), Tint(0x4A2F6E), rim: light, from: CGVector(dx: 0, dy: -4), 0.45); c.fill(Cut.box(x + w * 0.42, y, w * 0.14, h), near) }
            floorBoards(mid)
        case .shop:
            walls(wall); shelves(60, 130, 420, f - 130, 5, jars: dice.pick(2) == 0); shelves(1120, 130, 420, f - 130, 5, jars: false); window(600, 130, 400, 350, panes: (3, 2)); lamp(800, 90, 0); floorBoards(mid)
        case .space:
            c.fill(Cut.box(0, 0, 1600, 900), Tint(0x2B1B52))
            c.fill(Cut.box(130, 90, 1340, 430, round: 120), near); c.inside(Cut.box(156, 116, 1288, 378, round: 100)) { c.shade([(0, Tint(0x120A2C), 1), (1, Tint(0x4A2F86), 1)], from: p(0, 116), to: p(0, 494)); for _ in 0..<130 { let s = 1 + Double(dice.pick(3)) * 0.8; c.fill(Cut.oval(156 + Double(dice.pick(1288)), 116 + Double(dice.pick(378)), s, s), .cream, 0.85) }
                c.glow(p(1130, 330), 330, light, 0.4); c.fill(Cut.oval(1130, 330, 120, 120), Tint(0xC98A5E)); c.fill(Cut.blob([p(1016, 300), p(1130, 330), p(1246, 296), p(1240, 350), p(1130, 372), p(1020, 350)]), Tint(0x8E5570)); c.line(Cut.oval(1130, 336, 200, 34), light, 7, 0.75) }
            for x in [560.0, 1000] { c.fill(Cut.box(x, 100, 22, 410), near) }
            c.sheet(Cut.poly([p(0, 590), p(1600, 590), p(1600, f + 10), p(0, f + 10)]), Tint(0x3A2468), rim: light, from: CGVector(dx: 0, dy: -5), 0.5)
            for i in 0..<44 { let x = 30 + Double(i) * 36; c.fill(Cut.box(x, 616 + Double(i % 3) * 26, 18, 10, round: 3), [light, Tint(0xE9785C), Tint(0x8FD0C0), .lilac][dice.pick(4)], 0.35 + Double(dice.pick(60)) / 100) }
            c.fill(Cut.box(0, f, 1600, 188), near)
        case .engine:
            walls(Tint(0x4A3379)); for (y, r) in [(110.0, 26.0), (190, 16), (250, 34)] { c.sheet(Cut.box(-20, y, 1640, r * 2), mid, rim: light, from: CGVector(dx: 0, dy: -4), 0.4); for k in 0..<7 { c.fill(Cut.box(120 + Double(k) * 230, y - 8, 22, r * 2 + 16, round: 4), near) } }
            for (x, r, n) in [(330.0, 130.0, 14), (520, 84, 10), (1240, 150, 16)] { let teeth = (0..<n).map { k -> CGPath in let a = Double(k) / Double(n) * .pi * 2; return Cut.oval(x + cos(a) * r, 500 + sin(a) * r, r * 0.13, r * 0.13) }; c.glow(p(x, 500), r * 1.9, light, 0.35); c.fill(Cut.join([Cut.oval(x, 500, r, r)] + teeth), near); c.fill(Cut.oval(x, 500, r * 0.62, r * 0.62), mid); c.fill(Cut.oval(x, 500, r * 0.2, r * 0.2), .gold.mix(.plum, 0.3)) }
            for x in [780.0, 900] { c.fill(Cut.oval(x, 420, 46, 46), near); c.fill(Cut.oval(x, 420, 36, 36), .cream.mix(.lilac, 0.3)); c.line(Cut.poly([p(x, 420), p(x + 18, 398)]), Tint(0xA83A45), 5) }
            lamp(840, 250, 0); ground(near); c.fill(Cut.box(0, f, 1600, 188), near); for i in 0..<40 { c.fill(Cut.box(Double(i) * 42, f + 8, 26, 8, round: 4), mid) }
        case .train:
            walls(Tint(0x5E3550).mix(wall, 0.4)); for x in [90.0, 610, 1130] { window(x, 130, 380, 300, panes: (1, 1)) }
            for x in [0.0, 520, 1040] { c.sheet(Cut.blob([p(x + 20, f), p(x + 10, 560), p(x + 40, 480), p(x + 200, 470), p(x + 250, 500), p(x + 262, 612), p(x + 380, 618), p(x + 384, f)]), Tint(0x7A2F5C).mix(.plum, 0.4), rim: light, from: CGVector(dx: 0, dy: -4), 0.4) }
            c.fill(Cut.box(0, 50, 1600, 14), .gold.mix(.plum, 0.4)); for i in 0..<14 { c.line(Cut.poly([p(Double(i) * 120, 64), p(Double(i) * 120 + 60, 92), p(Double(i) * 120 + 120, 64)]), near, 3) }; floorBoards(mid)
        case .platform:
            heaven(CGRect(x: 0, y: 0, width: 1600, height: f), &dice); skyline(CGRect(x: 0, y: 200, width: 1600, height: f - 200))
            c.sheet(Cut.poly([p(0, 60), p(1600, 60), p(1600, 118), p(0, 118)]), near, rim: light, from: CGVector(dx: 0, dy: 5), 0.4); for i in 0..<32 { c.fill(Cut.poly([p(Double(i) * 50, 116), p(Double(i) * 50 + 50, 116), p(Double(i) * 50 + 25, 146)]), near) }
            for x in [230.0, 800, 1370] { c.fill(Cut.box(x - 13, 110, 26, f - 110), near); for s in [-1.0, 1] { c.line(Cut.blob([p(x, 260), p(x + s * 40, 200), p(x + s * 100, 122)], closed: false), near, 11) } }
            c.fill(Cut.box(420, 170, 210, 70, round: 5), near); c.fill(Cut.box(430, 180, 190, 50), .cream.mix(.lilac, 0.25)); for y in [194.0, 212] { c.fill(Cut.box(446, y, 150, 7), near) }
            c.glow(p(1090, 220), 170, .lamp, 0.8); c.line(Cut.poly([p(1090, 118), p(1090, 176)]), near, 6); c.fill(Cut.oval(1090, 218, 46, 46), near); c.fill(Cut.oval(1090, 218, 37, 37), Tint(0xFFF2CC)); c.line(Cut.poly([p(1090, 218), p(1090, 192)]), near, 5); c.line(Cut.poly([p(1090, 218), p(1108, 226)]), near, 5)
            c.sheet(Cut.box(960, 610, 300, 18, round: 5), near, rim: light, from: CGVector(dx: 0, dy: -4), 0.5); c.fill(Cut.box(960, 540, 300, 34, round: 5), near); for x in [984.0, 1220] { c.fill(Cut.box(x, 540, 14, f - 540), near) }
            ground(mid); c.fill(Cut.box(0, f + 22, 1600, 9), .gold, 0.6)
        case .street:
            heaven(CGRect(x: 0, y: 0, width: 1600, height: f), &dice); var x = -30.0
            while x < 1640 { let w = 150 + Double(dice.pick(130)), h = 300 + Double(dice.pick(260)), t = near.mix(mid, Double(dice.pick(80)) / 100); c.fill(Cut.poly([p(x, f), p(x, f - h), p(x + w * 0.5, f - h - Double(dice.pick(2)) * 60), p(x + w, f - h), p(x + w, f)]), t)
                for r in 0..<Int(h / 74) { for k in 0..<Int(w / 52) where dice.pick(5) > 1 { c.fill(Cut.box(x + 20 + Double(k) * 50, f - h + 26 + Double(r) * 72, 24, 36), dice.pick(3) > 0 && hour != .day ? .lamp : far, 0.85) } }; x += w + Double(dice.pick(2)) * 34 }
            for lx in [330.0, 1290] { c.glow(p(lx, 300), 250, .lamp, 0.7); c.fill(Cut.box(lx - 7, 320, 14, f - 320), .ink); c.fill(Cut.poly([p(lx - 26, 270), p(lx + 26, 270), p(lx + 18, 326), p(lx - 18, 326)]), Tint(0xFFF2CC)); c.fill(Cut.poly([p(lx - 34, 272), p(lx, 240), p(lx + 34, 272)]), .ink) }
            ground(mid); for i in 0..<24 { c.line(Cut.blob([p(Double(i) * 70 - 20, f + 40), p(Double(i) * 70 + 15, f + 26), p(Double(i) * 70 + 50, f + 40)], closed: false), .ink, 4, 0.4) }
        case .sea:
            c.shade([(0, sky.low.mix(.velvet, 0.35), 1), (1, near, 1)], from: p(0, 530), to: p(0, 760))
            heaven(CGRect(x: 0, y: 0, width: 1600, height: 530), &dice)
            for r in 0..<6 { let y = 540 + Double(r) * 28; for k in 0..<12 { let wx = Double(k) * 150 + Double(dice.pick(90)) - 60; c.line(Cut.blob([p(wx, y), p(wx + 40, y - 7), p(wx + 84, y)], closed: false), light, 4, 0.5 - Double(r) * 0.06) } }
            c.glow(p(236, 190), 280, .lamp, 0.8); c.fill(Cut.poly([p(196, 520), p(212, 220), p(260, 220), p(278, 520)]), near); for y in [280.0, 380, 470] { c.fill(Cut.poly([p(208 - (y - 280) * 0.05, y), p(264 + (y - 280) * 0.06, y), p(268 + (y - 280) * 0.06, y + 34), p(204 - (y - 280) * 0.05, y + 34)]), .cream.mix(.lilac, 0.3)) }; c.fill(Cut.box(214, 170, 44, 48), Tint(0xFFF2CC)); c.fill(Cut.poly([p(200, 172), p(236, 128), p(272, 172)]), near); c.fill(Cut.blob([p(60, 560), p(140, 506), p(330, 500), p(430, 560)]), near)
            c.fill(Cut.box(0, f - 6, 1600, 200), near); for i in 0..<20 { c.line(Cut.poly([p(Double(i) * 84, f), p(Double(i) * 84 - 30, 900)]), .ink, 4, 0.5) }; for x in [560.0, 1010, 1440] { c.sheet(Cut.box(x, 580, 40, f - 560, round: 8), near, rim: light, from: CGVector(dx: 3, dy: -4), 0.4); c.line(Cut.blob([p(x + 20, 610), p(x + 240, 672), p(x + 460, 610)], closed: false), near, 9) }
        case .heath:
            heaven(CGRect(x: 0, y: 0, width: 1600, height: f), &dice); hills(470, far.mix(.velvet, 0.4), 130); hills(570, mid, 110); if dice.pick(2) == 0 { tree(1300, 480, near, bare: true) } else { tree(260, 520, near, bare: true) }; hills(690, near, 40); c.shade([(0, near, 0), (1, .ink, 0.8)], from: p(0, 740), to: p(0, 900))
            for i in 0..<90 { let x = Double(i) * 18, h = 16 + Double(dice.pick(34)); c.line(Cut.blob([p(x, 720), p(x + 5, 720 - h * 0.6), p(x + 15, 720 - h)], closed: false), .ink, 4) }
        case .forest:
            heaven(CGRect(x: 0, y: 0, width: 1600, height: f), &dice); for (n, t, h) in [(11, far.mix(.velvet, 0.5), 480.0), (8, mid, 600), (4, near, 760)] { for i in 0..<n { let x = (Double(i) + 0.5 + Double(dice.pick(40)) / 100 - 0.2) / Double(n) * 1600; if t == near, abs(x - 800) < 330 { continue }; tree(x, h + Double(dice.pick(90)), t, bare: false) } }
            c.shade([(0, light, 0), (1, light, 0.16)], from: p(0, 300), to: p(0, f)); c.fill(Cut.box(0, f - 8, 1600, 200), near); for i in 0..<60 { let x = Double(i) * 28; c.line(Cut.blob([p(x, f), p(x - 6, f - 22), p(x - 14, f - 36)], closed: false), near, 6) }
        }
    }
}

/// Things worth a close-up. nil when there is no shape for the word: showing nothing is better than showing the wrong thing.
enum PaperThing {
    static let shapes: [(String, [String])] = [("key", ["key"]), ("paper", ["letter", "note", "paper", "sheet", "will", "page", "document", "newspaper", "telegram", "envelope", "script", "contract"]), ("map", ["map", "chart", "blueprint"]), ("photo", ["photo", "photograph", "picture", "painting", "portrait"]), ("book", ["book", "diary", "journal", "ledger", "notebook", "logbook"]),
        ("lantern", ["lantern", "lamp", "light", "torch"]), ("candle", ["candle", "candlestick"]), ("clock", ["clock", "watch", "timer"]), ("bell", ["bell"]), ("bottle", ["bottle", "vial", "flask", "potion", "poison"]), ("jar", ["jar", "honey"]), ("cup", ["cup", "mug", "teacup", "goblet"]), ("box", ["box", "chest", "crate", "suitcase", "case", "safe", "trunk", "matchbox"]),
        ("reel", ["reel", "film", "tape", "spool"]), ("phone", ["phone", "telephone", "receiver"]), ("knife", ["knife", "dagger", "blade", "sword"]), ("ring", ["ring"]), ("rope", ["rope", "cord", "string"]), ("wrench", ["wrench", "tool", "spanner"]), ("gear", ["gear", "spring", "cog", "wheel"]), ("lock", ["lock", "padlock", "bolt"]),
        ("plate", ["plate", "saucer", "dish", "bowl"]), ("spoon", ["spoon"]), ("coin", ["coin", "medal", "badge"]), ("hat", ["hat"]), ("radio", ["radio", "transmitter", "speaker", "microphone"]), ("flower", ["flower", "rose"]), ("screen", ["screen", "monitor", "panel", "computer", "console"])]
    static func shape(_ object: String) -> String? { let word = Director.forms(Director.thing(object)); return shapes.first { !word.isDisjoint(with: $0.1) }?.0 }

    /// Centered on 0,0 and about 400 across.
    static func draw(_ c: CGContext, _ shape: String, _ light: Tint) {
        let dark = Tint(0x2A1649), brass = Tint(0xDDB65C).mix(.plum, 0.12), pale = Tint(0xF1E7D3).mix(.lilac, 0.14), wine = Tint(0x8C3656), steel = Tint(0x9A90B8)
        func cut(_ path: CGPath, _ t: Tint) { c.sheet(path, t, rim: light, from: CGVector(dx: 5, dy: -5), 0.75) }
        func lines(_ n: Int, _ x: Double, _ y: Double, _ w: Double, _ gap: Double) { for i in 0..<n { c.fill(Cut.box(x, y + Double(i) * gap, w * (i == n - 1 ? 0.55 : i % 2 == 0 ? 1 : 0.88), 9, round: 4), dark, 0.75) } }
        switch shape {
        case "key": c.at(0, 0, turn: -0.5) { cut(Cut.join([Cut.box(-40, -16, 240, 32, round: 8), Cut.box(150, 8, 24, 62), Cut.box(110, 8, 22, 44)]), brass); cut(Cut.oval(-110, 0, 86, 86), brass); c.fill(Cut.oval(-110, 0, 48, 48), Tint(0x4B2A85)) }
        case "paper": c.at(0, 0, turn: -0.08) { cut(Cut.box(-150, -200, 300, 400, round: 4), pale); lines(9, -112, -150, 224, 34); c.fill(Cut.oval(80, 150, 30, 30), wine) }
        case "map": cut(Cut.poly([p(-230, -140), p(-80, -170), p(80, -140), p(230, -170), p(230, 140), p(80, 170), p(-80, 140), p(-230, 170)]), pale); for x in [-80.0, 80] { c.line(Cut.poly([p(x, -160), p(x, 160)]), dark, 3, 0.4) }; c.line(Cut.blob([p(-180, 90), p(-100, 20), p(-10, 60), p(70, -40), p(150, -70)], closed: false), wine, 9); c.fill(Cut.oval(150, -70, 16, 16), wine)
        case "photo": c.at(0, 0, turn: 0.06) { cut(Cut.box(-170, -190, 340, 380, round: 6), pale); c.fill(Cut.box(-142, -162, 284, 268), Tint(0x6B4FA6)); c.fill(Cut.oval(0, -50, 52, 62), dark); c.fill(Cut.blob([p(-110, 106), p(-86, 40), p(0, 14), p(86, 40), p(110, 106)]), dark) }
        case "book": cut(Cut.box(-150, -190, 310, 380, round: 12), wine); c.fill(Cut.box(-150, -190, 44, 380, round: 8), dark, 0.5); c.line(CGPath(rect: CGRect(x: -82, y: -158, width: 216, height: 316), transform: nil), brass, 6); c.fill(Cut.oval(26, 0, 46, 46), brass)
        case "lantern": c.glow(p(0, 20), 420, light, 0.7); c.line(Cut.blob([p(-70, -120), p(0, -230), p(70, -120)], closed: false), dark, 14); cut(Cut.poly([p(-80, -90), p(-50, -140), p(50, -140), p(80, -90)]), dark); c.fill(Cut.box(-74, -90, 148, 210, round: 10), light); c.fill(Cut.blob([p(-24, 90), p(-28, 30), p(0, -40), p(28, 30), p(24, 90)]), Tint(0xF2A94A)); for x in [-78.0, -6, 66] { c.fill(Cut.box(x, -92, 12, 214), dark) }; cut(Cut.box(-100, 116, 200, 40, round: 8), dark)
        case "candle": c.glow(p(0, -150), 360, light, 0.8); cut(Cut.box(-32, -90, 64, 210, round: 8), pale); c.fill(Cut.blob([p(-20, -96), p(-22, -136), p(0, -214), p(22, -136), p(20, -96)]), Tint(0xF2A94A)); c.fill(Cut.oval(0, -122, 9, 22), Tint(0xFFF2CC)); cut(Cut.blob([p(-130, 120), p(130, 120), p(80, 172), p(-80, 172)]), brass); c.line(Cut.oval(146, 136, 30, 26), brass, 12)
        case "clock": cut(Cut.oval(0, 16, 180, 180), brass); c.fill(Cut.oval(0, 16, 150, 150), pale); cut(Cut.box(-22, -214, 44, 40, round: 8), brass); for i in 0..<12 { let a = Double(i) / 12 * .pi * 2; c.at(0, 16, turn: a) { c.fill(Cut.box(-5, -140, 10, i % 3 == 0 ? 32 : 18), dark) } }; c.line(Cut.poly([p(0, 16), p(0, -92)]), dark, 11); c.line(Cut.poly([p(0, 16), p(66, 56)]), dark, 14); c.fill(Cut.oval(0, 16, 13, 13), wine)
        case "bell": cut(Cut.blob([p(-160, 110), p(-110, 60), p(-92, -80), p(-40, -160), p(40, -160), p(92, -80), p(110, 60), p(160, 110)]), brass); c.fill(Cut.box(-150, 72, 300, 14), dark, 0.4); cut(Cut.oval(0, 138, 34, 34), dark); c.line(Cut.oval(0, -186, 26, 26), brass, 12)
        case "bottle": cut(Cut.blob([p(-30, -200), p(30, -200), p(32, -110), p(98, -40), p(104, 150), p(0, 176), p(-104, 150), p(-98, -40), p(-32, -110)]), Tint(0x4C7A55).mix(.plum, 0.25)); cut(Cut.box(-34, -232, 68, 46, round: 8), Tint(0x86603F)); c.fill(Cut.box(-84, 6, 168, 100, round: 6), pale); lines(3, -60, 26, 120, 26)
        case "jar": cut(Cut.box(-120, -130, 240, 300, round: 50), Tint(0xD9983C)); c.fill(Cut.box(-100, -110, 40, 240, round: 20), Tint(0xFFE3A0), 0.5); cut(Cut.box(-116, -186, 232, 66, round: 12), dark); c.fill(Cut.box(-90, -30, 180, 110, round: 6), pale); lines(3, -64, -8, 128, 28)
        case "cup": c.line(Cut.oval(120, 6, 56, 62), pale, 24); cut(Cut.blob([p(-140, -110), p(130, -110), p(116, 60), p(60, 120), p(-70, 120), p(-126, 60)]), pale); cut(Cut.blob([p(-190, 126), p(180, 126), p(120, 160), p(-130, 160)]), pale); for x in [-60.0, 0, 60] { c.line(Cut.blob([p(x, -130), p(x + 16, -166), p(x - 12, -200), p(x + 6, -236)], closed: false), light, 8, 0.45) }
        case "box": cut(Cut.box(-190, -60, 380, 230, round: 8), Tint(0x86603F).mix(.plum, 0.2)); cut(Cut.blob([p(-196, -56), p(-186, -140), p(0, -166), p(186, -140), p(196, -56)]), Tint(0x86603F)); for x in [-140.0, 112] { c.fill(Cut.box(x, -150, 28, 320), dark, 0.7) }; cut(Cut.box(-32, -80, 64, 74, round: 8), brass); c.fill(Cut.oval(0, -50, 9, 12), dark)
        case "reel": cut(Cut.blob([p(120, 130), p(250, 100), p(270, 180), p(140, 190)]), dark); cut(Cut.oval(0, 0, 190, 190), steel); for i in 0..<5 { let a = Double(i) / 5 * .pi * 2; c.fill(Cut.oval(cos(a) * 108, sin(a) * 108, 46, 46), Tint(0x4B2A85)) }; c.fill(Cut.oval(0, 0, 26, 26), dark)
        case "phone": cut(Cut.blob([p(-150, 170), p(-110, 0), p(-60, -50), p(60, -50), p(110, 0), p(150, 170)]), dark); c.fill(Cut.oval(0, 66, 70, 70), brass); for i in 0..<9 { let a = Double(i) / 11 * .pi * 2 - 1.2; c.fill(Cut.oval(cos(a) * 48, 66 + sin(a) * 48, 10, 10), dark) }; cut(Cut.blob([p(-200, -70), p(-190, -140), p(0, -176), p(190, -140), p(200, -70), p(130, -62), p(110, -106), p(-110, -106), p(-130, -62)]), dark)
        case "knife": c.at(0, 0, turn: -0.6) { cut(Cut.blob([p(-20, -26), p(140, -30), p(250, 10), p(120, 30), p(-20, 28)]), steel); cut(Cut.box(-38, -48, 26, 96, round: 8), brass); cut(Cut.box(-210, -24, 176, 48, round: 20), wine) }
        case "ring": c.line(Cut.oval(0, 50, 118, 118), brass, 32); cut(Cut.poly([p(-62, -110), p(-34, -156), p(34, -156), p(62, -110), p(0, -50)]), Tint(0xB9A4E8)); c.line(Cut.poly([p(-62, -110), p(62, -110)]), .cream, 4)
        case "rope": for (i, r) in [150.0, 112, 74].enumerated() { c.line(Cut.oval(-20, 20 - Double(i) * 6, r, r * 0.62), dark, 34); c.line(Cut.oval(-20, 20 - Double(i) * 6, r, r * 0.62), Tint(0xC79A6B), 24) }; c.line(Cut.blob([p(120, 60), p(190, 110), p(230, 60)], closed: false), Tint(0xC79A6B), 24)
        case "wrench": c.at(0, 0, turn: -0.7) { cut(Cut.box(-170, -26, 300, 52, round: 22), steel); cut(Cut.blob([p(110, -70), p(180, -84), p(196, -30), p(150, -20), p(150, 20), p(196, 30), p(180, 84), p(110, 70)]), steel) }
        case "gear": cut(Cut.join([Cut.oval(0, 0, 140, 140)] + (0..<12).map { let a = Double($0) / 12 * .pi * 2; return Cut.oval(cos(a) * 146, sin(a) * 146, 26, 26) }), brass); c.fill(Cut.oval(0, 0, 92, 92), dark, 0.45); c.fill(Cut.oval(0, 0, 40, 40), Tint(0x4B2A85))
        case "lock": c.line(Cut.blob([p(-78, 0), p(-80, -110), p(0, -186), p(80, -110), p(78, 0)], closed: false), steel, 34); cut(Cut.box(-130, -30, 260, 210, round: 26), brass); c.fill(Cut.oval(0, 56, 24, 24), dark); c.fill(Cut.poly([p(-11, 64), p(11, 64), p(18, 128), p(-18, 128)]), dark)
        case "plate": cut(Cut.oval(0, 0, 200, 150), pale); c.line(Cut.oval(0, 0, 134, 96), dark, 5, 0.4)
        case "spoon": c.at(0, 0, turn: -0.6) { cut(Cut.box(-60, -13, 270, 26, round: 13), steel); cut(Cut.oval(-120, 0, 86, 58), steel); c.fill(Cut.oval(-124, 4, 62, 38), dark, 0.25) }
        case "coin": cut(Cut.oval(0, 0, 160, 160), brass); c.line(Cut.oval(0, 0, 130, 130), dark, 6, 0.5); let star = (0..<10).map { i -> P in let a = Double(i) / 10 * .pi * 2 - .pi / 2, r = i % 2 == 0 ? 90.0 : 40; return p(cos(a) * r, sin(a) * r) }; c.fill(Cut.poly(star), dark, 0.6)
        case "hat": cut(Cut.poly([p(-110, 80), p(-124, -150), p(124, -150), p(110, 80)]), dark); c.fill(Cut.poly([p(-108, 40), p(108, 40), p(110, 84), p(-110, 84)]), brass); cut(Cut.blob([p(-220, 84), p(-110, 74), p(110, 74), p(220, 84), p(120, 122), p(-120, 122)]), dark)
        case "radio": cut(Cut.blob([p(-170, 180), p(-170, -60), p(-120, -160), p(0, -196), p(120, -160), p(170, -60), p(170, 180)]), Tint(0x86603F).mix(.plum, 0.2)); c.fill(Cut.blob([p(-120, 20), p(-116, -70), p(0, -150), p(116, -70), p(120, 20)]), light); for x in [-80.0, -40, 0, 40, 80] { c.fill(Cut.box(x - 6, -150, 12, 172), dark) }; c.fill(Cut.box(-110, 50, 220, 40, round: 6), pale); c.fill(Cut.box(24, 46, 6, 48), wine); for x in [-80.0, 80] { c.fill(Cut.oval(x, 134, 24, 24), brass) }
        case "flower": c.line(Cut.blob([p(0, 210), p(-14, 90), p(0, -10)], closed: false), Tint(0x4C7A55), 16); c.fill(Cut.blob([p(-8, 120), p(-90, 60), p(-112, 100), p(-50, 140)]), Tint(0x4C7A55)); for i in 0..<6 { let a = Double(i) / 6 * .pi * 2; cut(Cut.oval(cos(a) * 58, -80 + sin(a) * 58, 56, 56), wine) }; c.fill(Cut.oval(0, -80, 40, 40), brass)
        default: cut(Cut.box(-210, -160, 420, 280, round: 18), dark); c.fill(Cut.box(-184, -134, 368, 228, round: 10), Tint(0x5C9088).mix(.plum, 0.35)); c.line(Cut.blob([p(-160, 20), p(-90, 10), p(-60, -80), p(-10, 60), p(40, -20), p(160, -10)], closed: false), light, 8); cut(Cut.box(-60, 120, 120, 54), dark)
        }
    }
}
