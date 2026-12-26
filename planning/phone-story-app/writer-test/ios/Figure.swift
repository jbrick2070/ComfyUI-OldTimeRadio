// One paper person, worked out from the words that describe them. The writer says "old man, thin gray beard, worn house coat"; this picks the cuts.
import CoreGraphics
import Foundation

struct Figure: Equatable, Sendable {
    enum Age: Sendable { case child, young, grown, old }
    enum Body: Sendable { case person, machine, creature, thing }
    enum Hair: CaseIterable, Sendable { case short, slick, curly, long, bun, bob, wild, bald }
    enum Hat: Sendable { case none, fedora, top, cap, helmet, veil, hood, scarf }
    enum Wear: CaseIterable, Sendable { case jacket, coat, dress, uniform, robe, apron }
    var body = Body.person, age = Age.grown, woman = false
    var hair = Hair.short, hat = Hat.none, wear = Wear.jacket
    var beard = false, mustache = false, glasses = false, stooped = false
    var girth = 1.0, height = 1.0, nose = 1.0
    var cloth = Tint(0x4B3A78), crown = Tint(0x1C0F33)   // clothes and hair, already dyed toward purple

    private static let dyes: [(String, UInt32)] = [("red|crimson|scarlet", 0xA83A45), ("green|olive", 0x4C7A55), ("blue|navy", 0x3D61B0), ("brown|tan|tweed|leather", 0x86603F), ("gray|grey|silver|steel", 0x8A8699), ("white|cream|beige|ivory", 0xD6C6A8), ("black|dark", 0x4A3B63), ("yellow|gold|golden", 0xC2963E), ("purple|violet", 0x7A4BB5), ("orange|copper", 0xB96A38), ("pink", 0xB5668A)]
    private static func dye(_ words: String) -> Tint? { dyes.first { has(words, $0.0) }.map { Tint($0.1) } }
    private static func has(_ words: String, _ any: String) -> Bool { words.range(of: "(?<!\\bno )(?<!\\bwithout )\\b(\(any))\\b", options: [.regularExpression, .caseInsensitive]) != nil }

    init(name: String, look: String, gender: String) {
        var dice = Score.Dice(name + look)
        func has(_ any: String) -> Bool { Self.has(look, any) }
        let parts = look.split(separator: ",").map(String.init)
        func part(_ any: String) -> String { parts.first { Self.has($0, any) } ?? "" }
        let human = has("woman|man|girl|boy|child|lady|gentleman|soldier|sailor|hair|beard")
        if !human {
            if has("machine|robot|android|computer|engine|metallic|mechanical|console") || Self.has(name, "machine|robot|computer|engine|gearbox|dispenser|reel|radio|ship|terminal|A\\.?I") { body = .machine }
            else if has("creature|animal|ghost|spirit|monster|beast|fur|feathers|wings|mist") { body = .creature }
            else if Self.has(name, "the will|.s will|letter|note|book|diary|clock|door|house|box|map|painting|mirror") { body = .thing }
        }
        woman = gender == "female" || gender != "male" && (has("woman|girl|lady") || !has("man|boy|gentleman") && dice.pick(2) == 0)
        age = has("child|girl|boy|little") ? .child : has("old|elderly|aged|ancient|white-haired|wrinkled|gaunt") ? .old : has("young|teenage|youth") ? .young : .grown
        height = [.child: 0.72, .old: 0.95][age] ?? (woman ? 0.96 : 1.02)
        height += Double(dice.pick(7)) / 100 - 0.03
        girth = has("sturdy|stout|heavy|broad|large|big|plump|round|burly") ? 1.22 : has("thin|slim|lean|gaunt|slender|frail") ? 0.86 : 0.95 + Double(dice.pick(12)) / 100
        nose = 0.8 + Double(dice.pick(5)) / 10
        stooped = has("stooped|hunched|bent") || age == .old && dice.pick(3) == 0

        let locks = part("hair|haired")
        hair = has("bald") ? .bald : Self.has(locks, "wild|matted|tousled|messy") ? .wild : Self.has(locks, "curly|wavy|curls") ? .curly : Self.has(locks, "slicked|slicked-back|neat") ? .slick
            : Self.has(locks, "bun|tied|pinned") ? .bun : Self.has(locks, "long") ? .long : Self.has(locks, "shoulder|bob") ? .bob : Self.has(locks, "short|cropped|thin|thinning") ? (woman ? .bob : .short)
            : woman ? [.long, .bun, .bob, .curly][dice.pick(4)] : [.short, .slick, .curly, .short][dice.pick(4)]
        let shade = Self.dye(locks) ?? (Self.has(locks, "blond|blonde|fair") ? Tint(0xD8B25A) : age == .old ? Tint(0xB9B2C6) : [Tint(0x2C2140), Tint(0x5A3A2C), Tint(0x86603F)][dice.pick(3)])
        crown = shade.mix(.plum, 0.42)

        hat = has("top hat|silk hat") ? .top : has("helmet") ? .helmet : has("veil") ? .veil : has("hood|hooded|shawl|shroud") ? .hood : has("scarf|headscarf") && woman ? .scarf : has("cap") ? .cap : has("hat|fedora") ? .fedora : .none
        beard = !woman && has("beard|bearded"); mustache = !woman && has("mustache|moustache"); glasses = has("glasses|spectacles")
        let clothes = part("clothes|clothing|coat|jacket|dress|suit|uniform|shirt|robe|robes|cloak|gown|apron|rags|armor|shroud|sweater")
        wear = has("apron") ? .apron : has("uniform|armor") ? .uniform : has("robe|robes|cloak|gown|rags|shroud") ? .robe : has("dress") && !has("well-dressed|dressed") ? .dress : has("coat|overcoat") ? .coat : woman ? [.dress, .jacket, .coat][dice.pick(3)] : [.jacket, .coat, .jacket][dice.pick(3)]
        cloth = (Self.dye(clothes) ?? [Tint(0x3D61B0), Tint(0x86603F), Tint(0x4C7A55), Tint(0xA83A45), Tint(0x8A8699)][dice.pick(5)]).mix(.plum, 0.5)
    }

    /// Everybody in a show, no two alike: a double is given other clothes, another hat or other hair until it can be told apart.
    static func troupe(_ cast: [CastMember]) -> [String: Figure] {
        var out: [String: Figure] = [:], taken: [Figure] = []
        let spare = [Tint(0x3D61B0), Tint(0xA83A45), Tint(0x4C7A55), Tint(0xC2963E), Tint(0x8A8699), Tint(0x86603F)].map { $0.mix(.plum, 0.5) }
        for one in cast where one.look?.isEmpty == false {
            var figure = Figure(name: one.name, look: one.look ?? "", gender: one.gender), n = 0
            let bare = figure.hat == .none && figure.age != .child
            while n < 16, taken.contains(where: { $0.twin(figure) }) {
                figure.cloth = spare[(taken.count + n) % spare.count]
                if n > 0 || figure.body == .person { figure.hair = Hair.allCases[(taken.count * 2 + n) % (figure.woman ? 7 : 4)] }
                if n > 3, bare { figure.hat = n < 8 ? .cap : n < 12 ? .fedora : .none }   // out of hair, so a hat
                if n > 2 { figure.wear = Wear.allCases[(taken.count + n) % Wear.allCases.count] }
                n += 1
            }
            taken.append(figure); out[one.name] = figure
        }
        return out
    }
    /// Too close to tell apart at a glance: the outline has to differ, not only the color.
    func twin(_ other: Figure) -> Bool {
        body == other.body && body == .person && woman == other.woman && age == other.age && hat == other.hat && hair == other.hair && beard == other.beard && mustache == other.mustache
            || body == other.body && body != .person && cloth == other.cloth
    }

    /// How somebody stands right now. `open` is the jaw, `lift` the hand, both 0 to 1. `lit` is 1 for whoever is speaking.
    struct Pose { var open = 0.0, lift = 0.0, sway = 0.0, lit = 1.0; var light = Tint.lamp }

    /// Feet at 0,0, facing right, about 460 tall. Mirror it to face left.
    func draw(_ c: CGContext, _ pose: Pose) {
        let dark = 1 - pose.lit, rim = CGVector(dx: 4, dy: -3), glow = 0.25 + 0.6 * pose.lit
        func tone(_ t: Tint, _ down: Double = 0) -> Tint { t.mix(.ink, 0.18 + dark * 0.34 + down) }
        func paper(_ path: CGPath, _ t: Tint, _ down: Double = 0) { c.sheet(path, tone(t, down), rim: pose.light, from: rim, glow) }
        guard body == .person else { return other(c, pose, paper, tone) }
        let g = girth, lean = stooped ? 0.24 : 0
        c.saveGState(); c.scaleBy(x: height, y: height); c.rotate(by: pose.sway * 0.012)
        // legs or skirt
        let skirt = wear == .dress || wear == .robe || wear == .apron && woman, coat = wear == .coat
        if skirt { paper(Cut.blob([p(-46 * g, -230), p(-70 * g, -110), p(-86 * g, -4), p(0, 4), p(80 * g, -4), p(62 * g, -110), p(40 * g, -230)]), cloth, 0.1) }
        else {
            let leg = tone(cloth, 0.22)
            c.fill(Cut.poly([p(-40 * g, -200), p(-34, -4), p(-6, -4), p(2, -190)]), leg); c.fill(Cut.poly([p(-6, -200), p(10, -4), p(40, -4), p(38 * g, -200)]), leg)
            c.fill(Cut.blob([p(-40, -8), p(-38, 4), p(4, 4), p(-6, -10)]), tone(.ink)); c.fill(Cut.blob([p(8, -8), p(8, 4), p(56, 4), p(38, -11)]), tone(.ink))
        }
        c.at(0, -205, turn: lean) {
            let far = pose.lift * 0.3   // the arm behind
            c.at(20 * g, -122, turn: -0.35 - far) { c.fill(Cut.box(-13, -6, 26, 104, round: 13), tone(cloth, 0.26)) }
            // the body
            let hem = coat ? 92.0 : 14, wide = woman ? 0.9 : 1.04
            paper(Cut.blob([p(-34 * g, -158), p(-58 * g * wide, -128), p(-52 * g, -60), p(-50 * g, hem * 0.5), p(-58 * g, hem), p(0, hem + 6), p(54 * g, hem), p(48 * g, hem * 0.5), p(50 * g, -56), p(50 * g * wide, -124), p(30 * g, -158), p(0, -166)]), cloth)
            details(c, tone, g, hem)
            // the near arm, hinged at the shoulder and the elbow
            c.at(-24 * g, -124, turn: 0.12 - pose.lift * 0.95) {
                paper(Cut.box(-16, -10, 32, 94, round: 16), cloth, 0.08)
                c.at(0, 74, turn: -0.35 - pose.lift * 1.15) {
                    c.fill(Cut.blob([p(-9, 74), p(-11, 92), p(-2, 108), p(10, 104), p(12, 88), p(9, 74)]), tone(Tint(0xC79A6B), 0.12))
                    paper(Cut.box(-14, -12, 28, 92, round: 13), cloth, 0.05)
                }
            }
            c.at(4, -152, scale: age == .child ? 1.12 : 1, turn: -lean * 0.8) { head(c, pose, paper, tone) }
        }
        c.restoreGState()
    }

    private func details(_ c: CGContext, _ tone: (Tint, Double) -> Tint, _ g: Double, _ hem: Double) {
        let light = tone(cloth.mix(.cream, 0.4), 0), deep = tone(cloth, 0.3)
        switch wear {
        case .jacket, .coat:
            c.fill(Cut.poly([p(8, -164), p(34 * g, -160), p(34 * g, -92)]), light)
            c.fill(Cut.poly([p(-2, -166), p(22, -166), p(36 * g, -86), p(26, -80)]), deep)
            if wear == .coat { c.line(Cut.poly([p(34 * g, -84), p(36 * g, hem - 4)]), deep, 3); for y in [-56.0, -24, 8] { c.fill(Cut.oval(26 * g, y, 4.5, 4.5), light) } }
        case .uniform:
            c.fill(Cut.box(-50 * g, -40, 98 * g, 13), deep); c.fill(Cut.box(20, -41, 17, 15, round: 3), tone(.gold, 0))
            for y in [-134.0, -108, -82, -58] { c.fill(Cut.oval(28 * g, y, 4.5, 4.5), tone(.gold, 0)) }
            c.fill(Cut.box(-52 * g, -152, 36, 12, round: 5), tone(.gold, 0))
        case .apron: c.fill(Cut.blob([p(8, -130), p(46 * g, -126), p(56 * g, -40), p(60 * g, 120), p(4, 124), p(6, -40)]), light)
        case .dress: c.fill(Cut.blob([p(4, -166), p(30, -162), p(26, -142), p(8, -150)]), light); c.fill(Cut.box(-46 * g, -34, 92 * g, 10), deep)
        case .robe: c.line(Cut.blob([p(20, -160), p(34 * g, -90), p(26, 0), p(34, 90)], closed: false), light, 5)
        }
    }

    private func head(_ c: CGContext, _ pose: Pose, _ paper: (CGPath, Tint, Double) -> Void, _ tone: (Tint, Double) -> Tint) {
        let skin = Tint(0x6A4A72), old = age == .old, n = nose * (woman ? 0.78 : 1) * (age == .child ? 0.55 : 1) * (old ? 1.2 : 1), chin = woman || age == .child ? 0.86 : 1.0
        // hair and cloth that hang behind the neck
        if hat != .hood {
            switch hair {
            case .long: paper(Cut.blob([p(-24, -132), p(-58, -92), p(-62, -30), p(-56, 42), p(-28, 52), p(-6, 10), p(-4, -80)]), crown, 0.05)
            case .wild: paper(Cut.blob([p(-10, -146), p(-54, -138), p(-60, -104), p(-82, -84), p(-64, -58), p(-78, -24), p(-54, -14), p(-46, 24), p(-20, 8), p(-6, -60)]), crown, 0.05)
            case .bob: paper(Cut.blob([p(-20, -134), p(-56, -96), p(-58, -40), p(-40, -18), p(-8, -26), p(0, -90)]), crown, 0.05)
            case .bun: paper(Cut.oval(-54, -104, 23, 22), crown, 0.05)
            default: break
            }
        }
        paper(Cut.blob([p(-26, -50), p(-24, -14), p(-34, 14), p(26, 14), p(18, -14), p(20, -42)]), skin, 0.14)   // neck
        // the jaw swings from below the ear
        c.at(-4, -50, turn: pose.open * 0.30) {
            paper(Cut.blob([p(-14, -10), p(12, -4), p(43, 3), p(47, 8), p(41, 13), p(48 * chin, 24), p(38 * chin, 37), p(12, 34), p(-18, 18)]), skin, 0)
            if beard { paper(Cut.blob([p(-20, -14), p(4, 4), p(34, 12), p(50, 20), p(54, 44), p(36, old ? 82 : 62), p(6, 48), p(-20, 22)]), crown, 0) }
        }
        paper(Cut.blob([p(-30, -44), p(-50, -72), p(-50, -104), p(-26, -134), p(8, -140), p(33, -126), p(41, -102), p(38, -91), p(43 + 5 * n, -77), p(44 + 13 * n, -67), p(42 + 11 * n, -60), p(42, -56), p(47, -51), p(40, -46), p(10, -44)]), skin, 0)
        c.fill(Cut.blob([p(-12, -84), p(-18, -72), p(-10, -60), p(-2, -68), p(-3, -82)]), tone(skin, 0.18))   // ear
        // the eye is a slit the light shines through
        c.fill(Cut.blob([p(20, -86), p(28, -92), p(36, -86), p(28, -83)]), pose.light, 0.45 + 0.55 * pose.lit)
        c.line(Cut.blob([p(15, old ? -99 : -101), p(27, -105), p(39, -102)], closed: false), tone(crown, 0.1), woman ? 3 : old ? 6 : 5)
        if old { c.line(Cut.blob([p(14, -76), p(24, -72), p(28, -62)], closed: false), tone(skin, 0.25), 2.5) }
        if woman, age != .child { c.fill(Cut.blob([p(38, -52), p(49, -53), p(47, -47), p(36, -47)]), tone(Tint(0xB5445A), 0)) }
        if mustache || beard { paper(Cut.blob([p(22, -56), p(46, -60), p(56, -50), p(40, -45), p(18, -46)]), crown, 0) }
        if glasses { c.line(Cut.oval(29, -87, 13, 11), pose.light, 3, 0.9); c.line(Cut.blob([p(16, -88), p(0, -86), p(-10, -82)], closed: false), pose.light, 2.5, 0.8) }
        if hat != .hood, hat != .helmet { // hair on top
            switch hair {
            case .bald: if old { paper(Cut.blob([p(-30, -48), p(-54, -66), p(-54, -94), p(-38, -92), p(-26, -70)]), crown, 0) }
            case .slick: paper(Cut.blob([p(-32, -48), p(-55, -70), p(-56, -106), p(-30, -141), p(10, -147), p(38, -128), p(10, -124), p(-16, -104), p(-22, -74)]), crown, 0)
            case .curly, .wild:
                paper(Cut.join([p(30, -130), p(12, -143), p(-10, -147), p(-32, -139), p(-49, -122), p(-57, -100), p(-55, -78), p(-42, -62), p(-20, -120), p(4, -124), p(-34, -96)].map { Cut.oval($0.x, $0.y, 18, 17) }), crown, 0)
            default: paper(Cut.blob([p(-28, -52), p(-54, -74), p(-55, -106), p(-32, -138), p(6, -147), p(35, -132), p(42, -106), p(26, -118), p(0, -114), p(-14, -96), p(-18, -70)]), crown, 0)
            }
        }
        let felt = cloth.mix(.ink, 0.35)
        switch hat {
        case .none: break
        case .fedora: paper(Cut.blob([p(-52, -118), p(-46, -166), p(-20, -180), p(4, -170), p(26, -174), p(38, -122)]), felt, 0); c.fill(Cut.poly([p(-51, -134), p(36, -138), p(38, -122), p(-52, -118)]), tone(cloth.mix(.gold, 0.4), 0)); paper(Cut.blob([p(-78, -112), p(-50, -124), p(36, -128), p(76, -108), p(40, -112), p(-40, -108)]), felt, 0)
        case .top: paper(Cut.poly([p(-48, -120), p(-54, -222), p(40, -224), p(34, -124)]), Tint(0x2C2140), 0); c.fill(Cut.poly([p(-49, -138), p(35, -142), p(34, -124), p(-48, -120)]), tone(.gold, 0.1)); paper(Cut.blob([p(-74, -114), p(-46, -122), p(34, -126), p(66, -114), p(30, -112), p(-40, -108)]), Tint(0x2C2140), 0)
        case .cap: paper(Cut.blob([p(-56, -106), p(-54, -138), p(-24, -158), p(14, -156), p(38, -134), p(74, -118), p(66, -110), p(34, -114), p(-20, -110)]), felt, 0)
        case .helmet: paper(Cut.blob([p(-56, -62), p(-62, -112), p(-32, -154), p(12, -156), p(44, -124), p(46, -102), p(4, -102), p(-6, -56)]), Tint(0x8A8699).mix(.plum, 0.4), 0)
        case .veil: c.fill(Cut.blob([p(-46, -140), p(10, -156), p(46, -134), p(66, -70), p(60, -20), p(10, -24), p(-60, 30), p(-72, -60)]), tone(.ink, 0), 0.26); paper(Cut.blob([p(-52, -118), p(-34, -152), p(14, -156), p(42, -126), p(-10, -132)]), felt, 0)
        case .hood: paper(Cut.blob([p(30, -150), p(-20, -162), p(-62, -122), p(-70, -50), p(-58, 24), p(10, 30), p(-8, -14), p(-18, -70), p(-2, -118), p(40, -128)]), cloth, 0.06)
        case .scarf: paper(Cut.blob([p(34, -138), p(-12, -152), p(-56, -118), p(-62, -52), p(-30, -10), p(28, -6), p(2, -26), p(-14, -70), p(0, -116), p(38, -118)]), cloth.mix(.cream, 0.2), 0)
        }
    }

    /// What is not a person: a machine with a lit grille for a mouth, a soft creature, or a thing that glows when it speaks.
    private func other(_ c: CGContext, _ pose: Pose, _ paper: (CGPath, Tint, Double) -> Void, _ tone: (Tint, Double) -> Tint) {
        let shine = 0.25 + 0.75 * pose.open
        switch body {
        case .machine:
            paper(Cut.box(-86, -210, 172, 206, round: 16), cloth, 0.1); paper(Cut.box(-66, -372, 132, 150, round: 22), cloth, 0); c.fill(Cut.box(-20, -228, 40, 24), tone(cloth, 0.3))
            c.line(Cut.poly([p(0, -372), p(0, -410)]), tone(cloth, 0), 6); c.fill(Cut.oval(0, -416, 11, 11), pose.light, 0.4 + 0.6 * pose.lit)
            for x in [-28.0, 32] { c.fill(Cut.oval(x, -326, 15, 15), pose.light, 0.45 + 0.55 * pose.lit) }
            for i in 0..<6 { let h = 6 + 24 * pose.open * (i % 2 == 0 ? 1 : 0.6); c.fill(Cut.box(-40 + Double(i) * 14, -268 - h / 2, 8, h, round: 3), pose.light, shine) }
            for i in 0..<3 { c.fill(Cut.oval(-46 + Double(i) * 46, -156, 15, 15), tone(cloth, 0.35)); c.at(-46 + Double(i) * 46, -156, turn: pose.sway + Double(i)) { c.line(Cut.poly([p(0, 0), p(0, -11)]), pose.light, 3, 0.8) } }
            c.fill(Cut.box(-60, -110, 120, 12, round: 4), tone(cloth, 0.35)); c.fill(Cut.box(-60, -84, 120, 12, round: 4), tone(cloth, 0.35))
        case .creature:
            paper(Cut.blob([p(-20, -380), p(-86, -300), p(-84, -150), p(-110, -10), p(-62, -34), p(-30, 0), p(0, -34), p(34, 0), p(62, -34), p(104, -6), p(80, -150), p(76, -300), p(24, -382)]), cloth, 0)
            for x in [-8.0, 40] { c.fill(Cut.oval(x, -290, 12, 17), pose.light, 0.5 + 0.5 * pose.lit) }
            c.fill(Cut.oval(18, -236, 15 + 6 * pose.open, 4 + 24 * pose.open), pose.light, shine)
        default:
            c.glow(p(0, -210), 230, pose.light, 0.5 * shine)
            paper(Cut.box(-90, -310, 180, 220, round: 6), .cream.mix(cloth, 0.35), 0)
            for i in 0..<6 { c.fill(Cut.box(-64, -274 + Double(i) * 27, [128.0, 110, 122, 90, 118, 60][i], 7, round: 3), tone(cloth, 0.25)) }
            paper(Cut.poly([p(-120, -90), p(120, -90), p(96, -70), p(-96, -70)]), cloth, 0.2); paper(Cut.box(-20, -70, 40, 70), cloth, 0.25)
        }
    }
}
