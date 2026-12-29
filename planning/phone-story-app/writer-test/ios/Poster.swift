// A poster for a show. The writer's AI reads the beginning and picks from what the other AIs made: who is on it, which room is behind them, the light,
// and it writes the line under the title. The app does the drawing, so whatever is picked fits on the page.
import CoreGraphics
import Foundation
import FoundationModels

struct PosterPlan: Codable, Equatable, Sendable {
    var stars: [String], scene: Int, light: Shot.Light, line: String
    var by: String? = nil

    /// Without an AI: whoever is seen first, where it begins, and the show's own summary.
    init(_ script: Script, _ sheet: VisualSheet) {
        let wide = sheet.shots.first { $0.kind == .wide && !$0.seen.isEmpty }
        stars = wide?.seen ?? []; scene = wide?.scene ?? 0; light = .plain; line = Self.allowed(Self.short(script.logline))
    }
    init(stars: [String], scene: Int, light: Shot.Light, line: String, by: String?) { self.stars = stars; self.scene = scene; self.light = light; self.line = line; self.by = by }
    /// The line, or nothing when the safety rules hold it back.
    private static func allowed(_ line: String) -> String { Safety.shared.held(line) == nil ? line : "" }
    /// The first sentence, when that is short enough for a poster.
    static func short(_ text: String) -> String { let one = text.split(separator: ".").first.map(String.init) ?? ""; return one.split(separator: " ").count <= 16 ? one : "" }

    /// `again` gives another one than the last.
    static func ask(_ script: Script, _ sheet: VisualSheet, again: Bool = false) async throws -> PosterPlan {
        let seen = Set(sheet.shots.flatMap(\.seen)), names = script.cast.map(\.name).filter(seen.contains), plain = PosterPlan(script, sheet)
        guard !names.isEmpty else { return plain }
        let schema = try GenerationSchema(root: DynamicGenerationSchema(name: "Poster", properties: [
            .init(name: "line", schema: DynamicGenerationSchema(type: String.self)),
            .init(name: "star", schema: DynamicGenerationSchema(name: "star", anyOf: names)),
            .init(name: "second", schema: DynamicGenerationSchema(name: "second", anyOf: names + ["nobody"])),
            .init(name: "third", schema: DynamicGenerationSchema(name: "third", anyOf: names + ["nobody"])),
            .init(name: "scene", schema: DynamicGenerationSchema(type: Int.self, guides: [.range(1...script.scenes.count)])),
            .init(name: "light", schema: DynamicGenerationSchema(name: "light", anyOf: Shot.Light.allCases.map(\.rawValue)))]), dependencies: [])
        let rules = """
            You design posters for radio plays. Choose who is on the poster, which place is behind them and the light, and write the line under the title.
            line is 4 to 9 words that make people want to know more. It is a hook, never a summary. Do not use the title or anybody's name, and never give away the ending.
            star is the biggest face. second and third stand behind; choose nobody when one face is stronger alone.
            light: plain, warm for love and jokes, cold for night and loss, dark for fear and secrets, red for danger.
            """
        let first = script.scenes[0].rows.prefix(10).map { $0.speaker.isEmpty ? "(\($0.text))" : "\($0.speaker): \($0.text)" }.joined(separator: "\n")
        let request = "\(script.title)\n\(script.logline)\nPeople: " + script.cast.filter { names.contains($0.name) }.map { "\($0.name), \($0.look ?? $0.card)" }.joined(separator: "; ")
            + "\nPlaces: " + script.scenes.enumerated().map { "\($0 + 1). \(Director.placeWords($1))" }.joined(separator: " ") + "\nIt begins:\n" + first.prefix(1500)
        let made = try await LanguageModelSession(model: .default, instructions: rules).respond(to: request, schema: schema, options: again ? GenerationOptions(temperature: 1.1) : GenerationOptions(samplingMode: .greedy)).content
        func word(_ name: String) throws -> String { try made.value(String.self, forProperty: name) }
        var stars: [String] = []
        for one in [try word("star"), try word("second"), try word("third")] where names.contains(one) && !stars.contains(one) { stars.append(one) }
        var line = fix(try word("line"), script)
        if let said = line, (try? await Safety.shared.read(said)) == nil { line = nil }
        return PosterPlan(stars: stars, scene: try made.value(Int.self, forProperty: "scene") - 1, light: Shot.Light(rawValue: try word("light")) ?? .plain, line: line ?? plain.line, by: "apple")
    }
    /// A line that is too long, or only says the title again, is not used.
    static func fix(_ line: String, _ script: Script) -> String? {
        let clean = line.trimmingCharacters(in: CharacterSet(charactersIn: "\"“”' \n")), count = clean.split(separator: " ").count
        return (2...12).contains(count) && !clean.localizedCaseInsensitiveContains(script.title) && !clean.contains("\n") && Safety.shared.held(clean) == nil ? clean : nil
    }
}

enum Poster {
    static let size = CGSize(width: 1200, height: 1800)

    /// Paintings when the show has them, or its paper theater.
    static func draw(_ plan: PosterPlan, _ show: Showing) -> CGImage? {
        guard let script = show.script, let c = Projector.context(Int(size.width), Int(size.height)) else { return nil }
        let w = size.width, h = size.height, scene = min(max(0, plan.scene), script.scenes.count - 1)
        c.setFillColor(Tint.night.cg()); c.fill(CGRect(origin: .zero, size: size))
        let album = Album(show.folder), people = plan.stars.compactMap { name in show.visuals.pictures.first { $0.id == "person \(name)" && $0.cut == true && $0.face != nil && !$0.file.isEmpty } }
        let room = show.visuals.pictures.first { $0.id == Director.placeID(script, scene) && !$0.file.isEmpty }.flatMap { album.room($0, soft: false) }
        if let room, !people.isEmpty {
            c.interpolationQuality = .high
            c.at(w / 2, 640, scale: 1, -1) { c.draw(room, in: CGRect(x: -780, y: -780, width: 1560, height: 1560)) }
            c.setFillColor(Tint.plum.cg(0.22)); c.fill(CGRect(x: 0, y: 0, width: w, height: h))
            // Whoever stands behind is drawn first, smaller and in less light.
            let spots: [(x: Double, y: Double, face: Double)] = people.count == 1 ? [(600, 600, 500)] : people.count == 2 ? [(740, 720, 440), (330, 430, 350)] : [(600, 770, 420), (270, 430, 320), (930, 430, 320)]
            for (n, one) in people.enumerated().reversed() {
                guard let face = one.face, let image = album.person(one, mouth: Mouth(), shut: false, lit: n == 0) else { continue }
                let spot = spots[n], side = min(max(spot.face / face.h, (n == 0 ? 1500 - spot.y : 1250 - spot.y) / (1.04 - face.y - face.h * 0.42)), spot.face * 1.3 / face.h), x = (face.x + face.w / 2) * side, y = (face.y + face.h * 0.42) * side
                if n == 0 { c.glow(p(spot.x, spot.y), spot.face * 1.5, .lamp, 0.35) }
                c.at(spot.x, spot.y, scale: 1, -1) { c.draw(image, in: CGRect(x: -x, y: y - side, width: side, height: side)) }
            }
        } else {
            var shot = Shot(kind: .wide, scene: scene, first: 0, last: 0, seen: Array(plan.stars.prefix(1))); shot.weather = Director.weather(script.scenes[scene])
            let now = Moment(time: 0, into: 1, share: 0.5, cue: nil, loud: 0, mouth: Mouth(), calm: true), zoom = 1.6
            c.at(w / 2 - 600 * zoom, 0, scale: zoom, zoom) { (Shadow(show).layers(shot) ?? []).forEach { $0.draw(c, now) } }
        }
        c.setBlendMode(.multiply)
        let (r, g, b) = switch plan.light { case .plain: (1.0, 1.0, 1.0); case .warm: (1, 0.93, 0.8); case .cold: (0.72, 0.85, 1); case .dark: (0.74, 0.7, 0.86); case .red: (1, 0.62, 0.56) }
        c.setFillColor(CGColor(srgbRed: r, green: g, blue: b, alpha: 1)); c.fill(CGRect(origin: .zero, size: size)); c.setBlendMode(.normal)
        c.shade([(0, .ink, 0.75), (1, .ink, 0)], from: p(0, 0), to: p(0, 330))
        c.saveGState(); c.clip(to: CGRect(x: 0, y: 860, width: w, height: h - 860)); c.shade([(0, .ink, 0), (0.45, .ink, 0.9), (1, .ink, 1)], from: p(0, 860), to: p(0, h)); c.restoreGState()

        // The words, from the bottom up, so a title of any length has its room.
        let foot = ["A radio play", script.credit].filter { !$0.isEmpty }.joined(separator: "  ·  ").uppercased(), makers = show.reel.credits.filter { $0.job.hasSuffix(" by") }.map { "\($0.job) \($0.name)" }
        var y = h - 60.0
        for row in Reel.wrap(makers.joined(separator: "  ·  ").uppercased(), 70).reversed() { Projector.put(c, row, Projector.narrow, Projector.fit([row], Projector.narrow, 24, in: w - 160), .cream, x: w / 2, y: y, alpha: 0.75); y -= 32 }
        Projector.put(c, foot, Projector.narrow, Projector.fit([foot], Projector.narrow, 32, in: w - 160), .gold, x: w / 2, y: y - 8); y -= 76
        for row in Reel.wrap(plan.line, plan.line.count > 34 ? max(24, plan.line.count / 2 + 4) : 34).reversed() where !plan.line.isEmpty { Projector.put(c, row, Projector.bold, Projector.fit([row], Projector.bold, 50, in: w - 160), .cream, x: w / 2, y: y); y -= 62 }
        y -= 14
        let lines = Reel.wrap(show.title.uppercased(), max(9, min(16, show.title.count / 2 + 2))), big = Projector.fit(lines, Projector.narrow, lines.count > 2 ? 150 : 210, in: w - 140)
        for row in lines.reversed() { Projector.put(c, row, Projector.narrow, big, .lamp, x: w / 2, y: y); y -= big * 0.98 }
        return c.makeImage()
    }
}
