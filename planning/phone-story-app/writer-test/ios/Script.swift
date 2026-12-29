// The one record every show is built around. A writer fills it in; voices, music, pictures and, later, video read it
// and nothing further upstream. Same job as Old Time Radio's ledger, see planning/phone-story-app/ARCHITECTURE.md.
import Foundation

struct CastMember: Codable, Sendable, Equatable { var name: String, gender: String, card: String; var look: String? = nil }   // look: what a camera would see; "" for a voice that is never seen
struct ScriptRow: Codable, Equatable, Sendable { let speaker: String; let text: String }   // speaker "" is a sound cue

/// The real news behind a made-up story.
struct Origin: Codable, Equatable, Sendable { let title: String, outlet: String, date: String, link: String }

struct Script: Codable, Sendable {
    struct Scene: Codable, Sendable { var place = "", picture = "", object = "", rows: [ScriptRow] = [] }   // picture: the empty place in a painter's words; object: one thing to show close up, "" if there is none
    static let announcer = "ANNOUNCER", most = 4   // the music has room for four scenes

    var version = 1
    var bank = "", title = "", logline = "", credit = ""
    var opening = "", closing = ""   // what the announcer says
    var music = ""                   // a Score.Style by name, or "" to choose from the words
    var cast: [CastMember] = [], scenes: [Scene] = []
    var origin: Origin? = nil

    /// Fills what the writer left out, so no maker ever meets a hole.
    mutating func complete() {
        for i in cast.indices where cast[i].look == nil { cast[i].look = [cast[i].gender == "female" ? "woman" : cast[i].gender == "male" ? "man" : cast[i].card.isEmpty ? "a person" : "", cast[i].card].filter { !$0.isEmpty }.joined(separator: ", ") }   // never "", which means unseen
        for i in scenes.indices where scenes[i].picture.isEmpty { scenes[i].picture = scenes[i].place }
    }
    /// Scenes as people write them, which the Add your own page reads back: SCENE: where, NAME: words, [SOUND: what].
    static func text(_ scenes: [(place: String, rows: [ScriptRow])]) -> String {
        scenes.map { scene in
            var lines = ["SCENE: \(scene.place)"], last = ""
            for row in scene.rows {
                if row.speaker.isEmpty { lines.append("[SOUND: \(row.text)]") } else if row.speaker == last { lines[lines.count - 1] += " " + row.text } else { lines.append("\(row.speaker): \(row.text)") }
                last = row.speaker
            }
            return lines.joined(separator: "\n")
        }.joined(separator: "\n\n")
    }
    /// The whole show on paper, with its title and what the announcer says.
    var paper: String {
        [title.uppercased(), credit, "ANNOUNCER: \(opening)", Self.text(scenes.map { ($0.place, $0.rows) }), "ANNOUNCER: \(closing)"].filter { !$0.isEmpty }.joined(separator: "\n\n") + "\n"
    }
    /// Every word of it, seen or heard or given to a painter, for the safety rules.
    var words: String {
        ([title, logline, credit, opening] + cast.flatMap { [$0.name, $0.card, $0.look ?? ""] } + scenes.flatMap { [$0.place, $0.picture, $0.object] + $0.rows.flatMap { [$0.speaker, $0.text] } } + [closing, origin?.title ?? "", origin?.outlet ?? ""]).filter { !$0.isEmpty }.joined(separator: "\n")
    }
    /// What is still missing, in words, or nil.
    var fault: String? {
        if title.isEmpty || opening.isEmpty || closing.isEmpty || credit.isEmpty { return "The title, the credit or the announcer’s words are missing." }
        if !(1...Self.most).contains(scenes.count) { return "It has \(scenes.count) scenes." }
        if let n = scenes.firstIndex(where: { !$0.rows.contains { !$0.speaker.isEmpty } }) { return "Scene \(n + 1) has no words." }
        let known = Set(cast.map(\.name) + [Self.announcer, ""])
        if let row = scenes.flatMap(\.rows).first(where: { !known.contains($0.speaker) }) { return "\(row.speaker) is not in the cast." }
        return nil
    }
}
