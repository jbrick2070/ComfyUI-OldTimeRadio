// An AI that directs. The writer, the voices and the painters have done their work; this one gets the ledger and a list of what there is to use
// (who can be seen, the place, the object, every line in order) and says how each shot should look. It only picks from fixed choices, and every pick
// is checked, so a bad answer costs a pretty shot and never the show.
import Foundation
import FoundationModels

struct Direction: Equatable, Sendable { var move: Shot.Move?, light: Shot.Light?, effect: Shot.Effect? }

enum AIDirector {
    static let rules = """
        You are the director of a radio play that is shown with painted pictures. The shots are already cut. You choose the camera, the light and the effect of every shot.
        camera: hold, closer, back, left or right. closer is for a threat, a secret or a decision. back is for an ending or somebody left alone.
        light: plain, warm, cold, dark or red. warm is home and love, cold is night and loss, dark is fear, red is anger and danger.
        effect: none, shake or flash. shake is for a crash, a blow or a slam. flash is for lightning, a shot or a sudden discovery.
        Good directors hold back. Most shots have effect none, and the light stays the same until the mood changes.
        """
    /// One scene's shots on paper, the way the AI reads them.
    static func paper(_ script: Script, _ cues: [Cue], _ shots: [Shot], _ picks: [Int]) -> String {
        let n = shots[picks[0]].scene ?? 0, scene = script.scenes[n]
        var out = "The play: \(script.title). \(script.logline)\nScene \(n + 1) of \(script.scenes.count): \(Director.placeWords(scene))\n"
        for (i, k) in picks.enumerated() {
            let shot = shots[k], what = switch shot.kind { case .wide: "the whole room" + (shot.seen.isEmpty ? "" : " with \(shot.seen.joined(separator: ", "))"); case .two: shot.seen.joined(separator: " and "); case .close: "the face of \(shot.seen.first ?? "")"; case .object: "the \(Director.thing(scene.object))"; default: "the radio" }
            let said = cues[shot.first...shot.last].map { $0.who.isEmpty ? "(sound: \($0.text))" : "\($0.who): \($0.text)" }.joined(separator: " ")
            out += "\(i + 1). Shows \(what). \(said.split(separator: " ").prefix(45).joined(separator: " "))\n"
        }
        return out
    }

    /// Trouble that goes away by itself, such as a busy model, as opposed to a refusal.
    private static func passing(_ error: any Error) -> Bool {
        if error is CancellationError { return true }
        if #available(iOS 27, macOS 27, *) {   // iOS 27 has its own names for these
            if case .rateLimited? = error as? LanguageModelError { return true }
            if case .timeout? = error as? LanguageModelError { return true }
            if case .assetsUnavailable? = error as? SystemLanguageModel.Error { return true }
            if case .concurrentRequests? = error as? LanguageModelSession.Error { return true }
        }
        return switch error as? LanguageModelSession.GenerationError { case .rateLimited, .assetsUnavailable, .concurrentRequests: true; default: false }
    }
    /// The whole show, a scene at a time. `ask` gets the rules, the request and how many answers it needs, and gives back each shot's direction by number, from 1.
    static func direct(_ script: Script, _ cues: [Cue], _ sheet: VisualSheet, ask: (String, String, Int) async throws -> [Int: Direction]) async -> (sheet: VisualSheet, asked: Int, answered: Int, trouble: [String], later: Bool) {
        var out = sheet, asked = 0, answered = 0, trouble: [String] = [], later = false
        for n in script.scenes.indices {
            let picks = out.shots.indices.filter { out.shots[$0].scene == n && out.shots[$0].kind != .radio }
            guard !picks.isEmpty, !Task.isCancelled else { continue }
            asked += picks.count
            do {
                let made = try await ask(rules, paper(script, cues, sheet.shots, picks), picks.count)
                for (i, k) in picks.enumerated() { if let one = made[i + 1] { answered += 1; put(one, on: &out.shots[k]) } }
            } catch { later = later || passing(error); trouble.append("Scene \(n + 1): \(error.localizedDescription)") }
        }
        settle(&out.shots, cues)
        return (out, asked, answered, trouble, later)
    }
    private static func put(_ one: Direction, on shot: inout Shot) {
        if let move = one.move { shot.move = move }
        shot.light = one.light == .plain ? nil : one.light
        shot.effect = one.effect == Shot.Effect.none ? nil : one.effect
    }
    /// What no director may do, however it was asked: shake or flash all the time, or shake the room when nothing is heard to hit it.
    static func settle(_ shots: inout [Shot], _ cues: [Cue]) {
        for i in shots.indices where shots[i].effect == .shake {
            if !cues[max(0, shots[i].first - 1)...min(cues.count - 1, shots[i].last + 1)].contains(where: { $0.who.isEmpty }) { shots[i].effect = nil }
        }
        var last = -99
        for i in shots.indices where shots[i].effect != nil { if i - last < 5 { shots[i].effect = nil } else { last = i } }
    }

    /// Reads "3. closer, dark, shake" and anything near it. A number it was not asked for, or words that are not on the list, are left out.
    static func read(_ text: String, most: Int) -> [Int: Direction] {
        var out: [Int: Direction] = [:]
        for line in text.lowercased().split(separator: "\n") {
            let words = line.split { !$0.isLetter && !$0.isNumber }.map(String.init)
            guard let n = words.lazy.compactMap({ Int($0) }).first, (1...most).contains(n), out[n] == nil else { continue }
            let one = Direction(move: words.lazy.compactMap(Shot.Move.init).first, light: words.lazy.compactMap(Shot.Light.init).first, effect: words.lazy.compactMap(Shot.Effect.init).first)
            if one != Direction() { out[n] = one }
        }
        return out
    }

    /// Apple's own model, writing plain lines.
    static func plain(_ rules: String, _ request: String, _ count: Int) async throws -> [Int: Direction] {
        let session = LanguageModelSession(model: SystemLanguageModel(guardrails: .permissiveContentTransformations), instructions: rules + "\nAnswer with one short line for every shot, in this form and with nothing else:\n1. hold, plain, none")
        return read(try await session.respond(to: request + "\nDirect all \(count) shots.", options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 40 + count * 14)).content, most: count)
    }
    /// The same model, held to a form it cannot leave.
    static func form(_ rules: String, _ request: String, _ count: Int) async throws -> [Int: Direction] {
        func pick(_ name: String, _ from: [String]) -> DynamicGenerationSchema.Property { .init(name: name, schema: DynamicGenerationSchema(name: name, anyOf: from)) }
        let shot = DynamicGenerationSchema(name: "Shot", properties: [pick("camera", Shot.Move.allCases.map(\.rawValue)), pick("light", Shot.Light.allCases.map(\.rawValue)), pick("effect", Shot.Effect.allCases.map(\.rawValue))])
        let schema = try GenerationSchema(root: DynamicGenerationSchema(arrayOf: shot, minimumElements: count, maximumElements: count), dependencies: [])
        let session = LanguageModelSession(model: .default, instructions: rules)
        let rows = try await session.respond(to: request + "\nDirect all \(count) shots, in order.", schema: schema, options: GenerationOptions(samplingMode: .greedy)).content.value([GeneratedContent].self)
        return Dictionary(uniqueKeysWithValues: try rows.enumerated().map { i, row in
            (i + 1, Direction(move: Shot.Move(rawValue: try row.value(String.self, forProperty: "camera")), light: Shot.Light(rawValue: try row.value(String.self, forProperty: "light")), effect: Shot.Effect(rawValue: try row.value(String.self, forProperty: "effect"))))
        })
    }

    static let beatRules = """
        You are the director of a radio play that is shown with painted pictures. The shots of one scene are already cut. You decide how the scene feels.
        light is the light the scene begins in. Warm is home, love and jokes. Cold is night, loss and distrust. Dark is fear and secrets. Plain is an ordinary day.
        turn is the number of the shot where the feeling changes most, and then is the light from there on.
        peak is the number of the one strongest shot, where the camera moves in.
        effect is what happens at the peak: shake for a crash, a blow or a slam, flash for lightning, a gunshot or a sudden discovery, red for rage or a threat to somebody’s life, and none for everything else.
        """
    /// A few big choices for each scene instead of many small ones: how it begins, where it turns, and its strongest moment. The app does the rest.
    static func beats(_ rules: String, _ request: String, _ count: Int) async throws -> [Int: Direction] {
        func pick(_ name: String, _ from: [String]) -> DynamicGenerationSchema.Property { .init(name: name, schema: DynamicGenerationSchema(name: name, anyOf: from)) }
        func number(_ name: String) -> DynamicGenerationSchema.Property { .init(name: name, schema: DynamicGenerationSchema(type: Int.self, guides: [.range(1...count)])) }
        let lights = Shot.Light.allCases.filter { $0 != .red }.map(\.rawValue)   // red is for one moment, and tires the eye after that
        let schema = try GenerationSchema(root: DynamicGenerationSchema(name: "Beats", properties: [pick("light", lights), number("turn"), pick("then", lights), number("peak"), pick("effect", Shot.Effect.allCases.map(\.rawValue) + ["red"])]), dependencies: [])
        let session = LanguageModelSession(model: .default, instructions: beatRules)
        let made = try await session.respond(to: request + "\nHow does this scene feel?", schema: schema, options: GenerationOptions(samplingMode: .greedy)).content
        func word(_ name: String) throws -> String { try made.value(String.self, forProperty: name) }
        let first = Shot.Light(rawValue: try word("light")), then = Shot.Light(rawValue: try word("then")), effect = try word("effect")
        let turn = try made.value(Int.self, forProperty: "turn"), peak = try made.value(Int.self, forProperty: "peak")
        return Dictionary(uniqueKeysWithValues: (1...count).map { ($0, Direction(move: $0 == peak ? .closer : nil, light: $0 == peak && effect == "red" ? .red : $0 < turn ? first : then, effect: $0 == peak ? Shot.Effect(rawValue: effect) : nil)) })
    }
}
