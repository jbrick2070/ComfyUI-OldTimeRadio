// What the eye sees while a show plays, as data. The Director turns a finished show into shots, and the shots say which pictures
// are needed. Nothing here draws. Code art, stills, video or a mix all start from this record: see planning/phone-story-app/VISUALS_PLAN.md.
import Foundation

/// One picture on screen, for a run of rows. It names rows and never seconds, because new music can move every row.
struct Shot: Codable, Equatable, Sendable {
    enum Kind: String, Codable, Sendable { case title, wide, two, close, object, radio, credits }   // radio: the announcer, who is a voice and has no body
    enum Move: String, Codable, Sendable, CaseIterable { case hold, closer, back, left, right }
    enum Light: String, Codable, Sendable, CaseIterable { case plain, warm, cold, dark, red }
    enum Effect: String, Codable, Sendable, CaseIterable { case none, shake, flash }
    var kind: Kind, scene: Int?          // counts from 0; nil when it is in no scene
    var first: Int, last: Int            // the rows it covers
    var seen: [String] = []              // who is on screen, left to right
    var move = Move.hold, weather = ""   // "", "rain", "snow" or "fog"
    var look: String? = nil              // a look of its own, so one movie can mix them. nil: the show's
    var light: Light? = nil, effect: Effect? = nil   // over the whole picture, in every look. nil: nothing special
}

/// One picture to be made, and later what became of it.
struct Picture: Codable, Equatable, Sendable, Identifiable {
    enum Kind: String, Codable, Sendable { case place, person, object }
    let id: String, kind: Kind, words: String
    var seed: Int                  // the one it was made from, once there is a file
    var maker = "", file = "", standIn = false   // no file: not drawn yet. The file is named from the show's own folder. standIn: another look had to help out
    var cut: Bool? = nil           // somebody cut out of their painting; false when that did not work
    var face: FaceMap? = nil
}

/// Kept as visuals.json beside the show. It never changes the sound, and the same show can be given another one.
struct VisualSheet: Codable, Equatable, Sendable {
    static let now = 2             // goes up when the Director plans differently
    var version = VisualSheet.now
    var look = ""                  // the Look it was drawn in, "" until one is chosen
    var shots: [Shot] = [], pictures: [Picture] = []
    var fault = ""                 // what `hole` found, "" when the record is whole
    var by: String? = nil          // the AI that chose the light and the camera; nil: our own rules
}

enum Director {
    static let most = 3            // people on screen at once

    static func sheet(_ script: Script?, _ cues: [Cue]) -> VisualSheet {
        let shots = shots(script, cues)
        var sheet = VisualSheet(shots: shots, pictures: script.map { pictures($0, shots) } ?? [])
        sheet.fault = sheet.hole(script, cues) { _ in false } ?? ""
        return sheet
    }

    /// Cuts a show into shots. A show with no script, from before they were kept, gets a title, the radio and credits.
    static func shots(_ script: Script?, _ cues: [Cue]) -> [Shot] {
        var out: [Shot] = [], said = 0   // words heard in the last shot
        var shown: Set<Int> = [], due = false, talks = 0, before = ""   // before: who was last seen speaking in this scene
        let visible = Set(script?.cast.filter { $0.look?.isEmpty == false }.map(\.name) ?? [])
        for (i, cue) in cues.enumerated() {
            let words = cue.text.split(separator: " ").count
            func cut(_ kind: Shot.Kind, _ scene: Int?, _ seen: [String] = [], _ move: Shot.Move = .hold) {
                out.append(Shot(kind: kind, scene: scene, first: i, last: i, seen: seen, move: move, weather: scene.flatMap { script?.scenes[$0] }.map(weather) ?? "")); said = words
            }
            func stay() { out[out.count - 1].last = i; said += words }
            let fresh = i == 0 || cues[i - 1].act != cue.act, now = out.last
            if fresh { due = false; talks = 0; before = "" }
            guard cue.act != 0, cue.act != 5 else { if fresh { cut(cue.act == 0 ? .title : .credits, nil, [], cue.act == 0 ? .closer : .back) } else { stay() }; continue }
            guard let script, script.scenes.indices.contains(cue.act - 1) else { if fresh { cut(.radio, nil) } else { stay() }; continue }
            let n = cue.act - 1, scene = script.scenes[n]
            if cue.who == Script.announcer { if !fresh, now?.kind == .radio { stay() } else { cut(.radio, n) }; continue }
            if mentions(cue.text, scene.object), !cue.who.isEmpty, !shown.contains(n) { due = true }
            // Whoever speaks here or in the next few lines may be in the wide picture. Anyone later has not come in yet.
            func wide() {
                var near: [String] = []
                for one in cues[i...].prefix(while: { $0.act == cue.act }).filter({ !$0.who.isEmpty }).prefix(5) where visible.contains(one.who) && !near.contains(one.who) { near.append(one.who) }
                cut(.wide, n, near.prefix(most).sorted { place($0, script) < place($1, script) }, [.closer, .left, .right, .back][n % 4])
            }
            let speaker = visible.contains(cue.who) ? cue.who : ""
            defer { if !speaker.isEmpty { before = speaker } }
            if fresh || now?.kind == .radio { wide(); continue }
            guard let now else { continue }
            if cue.who.isEmpty { stay(); continue }                                     // a sound is heard over whatever is on screen
            if due { due = false; shown.insert(n); cut(.object, n, [], .closer); continue }
            if speaker.isEmpty { if now.kind == .wide, said + words <= 45 { stay() } else { wide() }; continue }   // a voice nobody sees
            if now.kind == .close, now.seen == [speaker], said + words <= 45 { stay(); continue }
            if now.kind == .two, now.seen.contains(speaker), said + words <= 24 { stay(); continue }   // a quick exchange
            talks += 1
            let other = before != speaker ? before : ""
            // Both faces when a talk begins, now and then after that, and for a line too short to cut to.
            if !other.isEmpty, talks % 4 == 1 || words < 4 { cut(.two, n, [other, speaker].sorted { place($0, script) < place($1, script) }) } else { cut(.close, n, [speaker], .closer) }
        }
        return out
    }
    /// People keep their sides: whoever is first in the cast is always on the left.
    private static func place(_ name: String, _ script: Script) -> Int { script.cast.firstIndex { $0.name == name } ?? 0 }

    /// Every picture the shots need, each once.
    static func pictures(_ script: Script, _ shots: [Shot]) -> [Picture] {
        var out: [Picture] = []
        func need(_ id: String, _ kind: Picture.Kind, _ words: String) {
            guard !out.contains(where: { $0.id == id }) else { return }
            var dice = Score.Dice(script.title + id)
            out.append(Picture(id: id, kind: kind, words: words, seed: dice.pick(1_000_000)))
        }
        for shot in shots {
            if let n = shot.scene, shot.kind != .radio, shot.kind != .object { need(placeID(script, n), .place, placeWords(script.scenes[n])) }
            if let n = shot.scene, shot.kind == .object { need("object \(n + 1)", .object, script.scenes[n].object) }
            for name in shot.seen { need("person \(name)", .person, script.cast.first { $0.name == name }?.look ?? "") }
        }
        return out
    }
    /// The place's name and what is in it: "wooden steps, weak light" alone would not say it is a back porch.
    static func placeWords(_ scene: Script.Scene) -> String {
        if scene.place.isEmpty || scene.picture.localizedCaseInsensitiveContains(scene.place) { return scene.picture.isEmpty ? "a quiet room" : scene.picture }
        return scene.picture.isEmpty ? scene.place : "\(scene.place), \(scene.picture)"
    }
    /// Scenes in the same place share one picture of it.
    static func placeID(_ script: Script, _ n: Int) -> String {
        "place \((script.scenes.firstIndex { $0.place == script.scenes[n].place && $0.picture == script.scenes[n].picture } ?? n) + 1)"
    }

    /// Whether these words name the object. "A small bone charm on wet stone" is a charm, so stones do not count. "A note written in red ink" is a note,
    /// and "a pair of glasses" is glasses.
    static func mentions(_ words: String, _ object: String) -> Bool {
        let thing = thing(object)
        guard thing.count > 2 else { return false }
        let names = forms(thing)
        return words.lowercased().split { !$0.isLetter }.contains { !forms(String($0)).isDisjoint(with: names) }
    }
    static func forms(_ word: String) -> Set<String> {   // the word, and what it could be one of
        guard word.count > 3, word.hasSuffix("s"), !word.hasSuffix("ss") else { return [word] }
        return ["xes", "ches", "shes", "sses"].contains(where: word.hasSuffix) ? [word, String(word.dropLast()), String(word.dropLast(2))] : [word, String(word.dropLast())]
    }
    /// The one word an object is called by.
    static func thing(_ object: String) -> String {
        let stops: Set<String> = ["on", "in", "of", "with", "beside", "at", "by", "under", "near", "from", "over", "behind", "inside", "throwing", "holding", "burning", "lying", "that", "which", "against", "for", "to"]
        let done: Set<String> = ["written", "covered", "filled", "shaped", "wrapped", "tied", "marked", "stained", "carved", "engraved", "etched", "hidden", "tucked", "hanging", "sitting", "resting", "made", "sealed", "framed", "pinned", "addressed", "folded", "locked", "painted", "soaked", "stuffed"]
        let vague: Set<String> = ["pair", "piece", "set", "bunch", "pile", "stack", "bit"]
        let name = object.lowercased().split { ",.;(".contains($0) }.first ?? "", all = name.split { !$0.isLetter }.map(String.init)
        func noun(_ words: ArraySlice<String>) -> String {
            let front = words.prefix { !stops.contains($0) }, rest = words[front.endIndex...]
            let thing = (rest.isEmpty ? front.last : front.last { !done.contains($0) }) ?? ""
            return vague.contains(thing) && rest.first == "of" ? noun(rest.dropFirst()) : thing
        }
        return noun(all[...])
    }

    /// From the place, its picture and its sounds, not from what people say about the weather.
    static func weather(_ scene: Script.Scene) -> String {
        let said = Set(([scene.place, scene.picture] + scene.rows.filter { $0.speaker.isEmpty }.map(\.text)).joined(separator: " ").lowercased().split { !$0.isLetter }.map(String.init))
        return [("snow", ["snow", "snowy", "blizzard"]), ("rain", ["rain", "rainy", "raining", "storm", "stormy", "thunder", "thunderstorm"]), ("fog", ["fog", "foggy", "mist", "misty"])]
            .first { !said.isDisjoint(with: $0.1) }?.0 ?? ""
    }

    /// When each shot is on screen, in seconds, for the mix these cues belong to. A shot stays up until the next one starts, so no moment is
    /// without a picture: the title covers the opening music, and the credits run to the end.
    static func times(_ shots: [Shot], _ cues: [Cue], seconds: Double) -> [(start: Double, end: Double)] {
        let starts = shots.enumerated().map { $0 == 0 ? 0 : cues[$1.first].start }
        return starts.enumerated().map { ($1, $0 + 1 < starts.count ? starts[$0 + 1] : max($1, seconds)) }
    }
}

extension VisualSheet {
    /// The plan with a look's finished pictures filled in. `has` says whether a file is really there: one that is lost is painted again.
    func with(_ art: [Picture], look: String, has: (String) -> Bool) -> VisualSheet {
        var out = self
        out.look = look
        for i in out.pictures.indices {
            out.pictures[i].file = ""
            if let done = art.first(where: { $0.id == out.pictures[i].id && $0.kind == out.pictures[i].kind && $0.words == out.pictures[i].words }), !done.file.isEmpty, has(done.file) { out.pictures[i] = done }
        }
        return out
    }
    /// The first thing wrong in the record, in words, or nil. `has` says whether a file is there. A picture with no file yet is work to do, not a fault.
    func hole(_ script: Script?, _ cues: [Cue], has: (String) -> Bool) -> String? {
        var next = 0
        for (n, shot) in shots.enumerated() {
            let which = "Shot \(n + 1)"
            guard shot.first == next, shot.last >= shot.first, shot.last < cues.count else { return "\(which) does not follow the one before it." }
            next = shot.last + 1
            let rows = cues[shot.first...shot.last]
            switch shot.kind {
            case .title: if rows.contains(where: { $0.act != 0 }) { return "\(which) has a title over a scene." }
            case .credits: if rows.contains(where: { $0.act != 5 }) { return "\(which) has credits over a scene." }
            case .radio where script == nil: break
            default:
                guard let script, let scene = shot.scene, script.scenes.indices.contains(scene), rows.allSatisfy({ $0.act == scene + 1 }) else { return "\(which) is in the wrong scene." }
                if shot.kind == .object { if !pictures.contains(where: { $0.id == "object \(scene + 1)" }) { return "\(which) has no object." } }
                else if shot.kind != .radio, !pictures.contains(where: { $0.id == Director.placeID(script, scene) }) { return "\(which) has no place." }
            }
            if shot.seen.count > Director.most || Set(shot.seen).count != shot.seen.count { return "\(which) is too crowded." }
            for name in shot.seen {
                guard let who = script?.cast.first(where: { $0.name == name }), who.look?.isEmpty == false else { return "\(which) shows \(name), who is never seen." }
                if !pictures.contains(where: { $0.id == "person \(name)" }) { return "\(which) has no picture of \(name)." }
            }
            if [.wide, .two, .close].contains(shot.kind), let row = rows.first(where: { row in script?.cast.first { $0.name == row.who }?.look?.isEmpty == false && !shot.seen.contains(row.who) }) { return "\(which) does not show \(row.who), who is speaking." }
        }
        if next != cues.count || cues.isEmpty { return "The shots cover \(next) of \(cues.count) rows." }
        if Set(pictures.map(\.id)).count != pictures.count { return "A picture is listed twice." }
        if let blank = pictures.first(where: { $0.words.isEmpty }) { return "Nothing says what to draw for \(blank.id)." }
        if let lost = pictures.first(where: { !$0.file.isEmpty && !has($0.file) }) { return "The picture of \(lost.id) is gone." }
        return nil
    }
}
