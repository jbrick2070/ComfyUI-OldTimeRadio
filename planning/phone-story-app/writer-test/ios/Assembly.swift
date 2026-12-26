// The last bench before a show leaves the workshop. It joins the shots, the captions and the credits into one timed plan, which the
// screen plays and a movie file is made from, so the two can never differ. Nothing here draws. See planning/phone-story-app/VISUALS_PLAN.md.
import CryptoKit
import Foundation

/// Words on screen for a moment. Two short lines at most; a longer speech turns pages.
struct Caption: Equatable, Sendable { let who: String, lines: [String], start: Double, end: Double }
/// One line at the end of the show: "Written by", "Apple Foundation Model".
struct Credit: Equatable, Sendable { let job: String, name: String }

/// The frame it is shown in. Longer speech turns more pages in a narrow one; the stage still measures the words and makes them fit.
enum Shape: String, Sendable, CaseIterable {
    case wide, tall, square
    var size: (width: Int, height: Int) { switch self { case .wide: (1920, 1080); case .tall: (1080, 1920); case .square: (1080, 1080) } }
    var letters: Int { switch self { case .wide: 38; case .tall: 24; case .square: 28 } }   // in one caption line
}

/// A whole show laid out in time. Worked out from the record whenever it is needed, never saved, because new music moves everything.
struct Reel: Sendable {
    struct Part: Equatable, Sendable { let shot: Int, start: Double, end: Double }
    static let rate = 30   // pictures a second in a movie
    let title: String, shape: Shape
    let sound: Double      // how long the recording is
    let seconds: Double    // how long the show is: a silent moment is added when the credits need it
    let roll: Double       // when the credits start, after the last word
    let parts: [Part], captions: [Caption], credits: [Credit]
    private let mix: UUID?, look: String, art: String

    init(title: String, script: Script?, cues: [Cue], sheet: SoundSheet?, visuals: VisualSheet, seconds sound: Double, makers: [Credit] = [], shape: Shape = .wide) {
        self.title = title; self.shape = shape; self.sound = sound
        credits = Self.credits(script, sheet) + makers
        roll = min(sound, cues.last?.end ?? sound)
        let length = max(sound, roll + min(15, max(3, 1 + 0.7 * Double(credits.count))))
        seconds = length
        parts = Director.times(visuals.shots, cues, seconds: length).enumerated().map { Part(shot: $0, start: $1.start, end: $1.end) }
        captions = cues.flatMap { Self.pages($0, letters: shape.letters) }
        mix = sheet?.mix; look = visuals.look
        let plain = JSONEncoder(); plain.outputFormatting = .sortedKeys
        art = [try? plain.encode(visuals.shots), try? plain.encode(visuals.pictures)].map { $0.map { String(decoding: $0, as: UTF8.self) } ?? "" }.joined()   // who is seen, what was drawn, and from what
    }

    func part(at time: Double) -> Part? { parts.last { $0.start <= time } ?? parts.first }
    /// What to print over the picture now: nothing between lines, or when captions are off.
    func caption(at time: Double, on: Bool = true) -> Caption? { on ? captions.last { $0.start <= time && time < $0.end } : nil }

    /// The name its movie is kept under, made from everything that goes into it. New music, a new picture or the other choice of captions
    /// gives another name, so a movie that is there is always the right one, and nothing has to remember which.
    func movie(captions on: Bool) -> String {
        let all = "1|\(shape.rawValue)|\(on)|\(title)|\(mix?.uuidString ?? "")|\(look)|\(sound)|\(seconds)|\(parts)|\(on ? captions : [])|\(credits)|\(art)"   // the 1 goes up when the drawing changes
        return "movie " + SHA256.hash(data: Data(all.utf8)).prefix(8).map { String(format: "%02x", $0) }.joined() + ".mp4"
    }

    /// Breaks words into lines of about this many letters.
    static func wrap(_ text: String, _ letters: Int) -> [String] {
        text.split(whereSeparator: \.isWhitespace).reduce(into: [String]()) { out, word in if let last = out.last, last.count + word.count < letters { out[out.count - 1] += " " + word } else { out.append(String(word)) } }
    }

    /// One row as pages, each up for its share of the letters. A sound is captioned only when the record says it was heard.
    static func pages(_ cue: Cue, letters: Int = Shape.wide.letters) -> [Caption] {
        let heard = cue.effect != nil && cue.effect != Effects.off && cue.effect != Effects.none
        guard cue.end > cue.start, !cue.who.isEmpty || heard else { return [] }
        let text = cue.who.isEmpty ? "[\(cue.text)]" : cue.text
        let lines = wrap(text, letters)
        let pages = stride(from: 0, to: lines.count, by: 2).map { Array(lines[$0..<min($0 + 2, lines.count)]) }
        let all = Double(max(1, lines.reduce(0) { $0 + $1.count })), length = cue.end - cue.start
        var done = 0.0
        return pages.map { page in
            let from = cue.start + length * done / all
            done += Double(page.reduce(0) { $0 + $1.count })
            return Caption(who: cue.who, lines: page, start: from, end: cue.start + length * done / all)
        }
    }

    /// The captions as a file other apps can read. A name is written whenever someone new speaks.
    var srt: String {
        func stamp(_ t: Double) -> String { let ms = Int((max(0, t) * 1000).rounded()); return String(format: "%02d:%02d:%02d,%03d", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000) }
        var last = ""
        return captions.enumerated().map { n, one in
            let named = !one.who.isEmpty && one.who != last
            last = one.who
            return "\(n + 1)\n\(stamp(one.start)) --> \(stamp(one.end))\n\(named ? one.who + ": " : "")\(one.lines.joined(separator: "\n"))\n"
        }.joined(separator: "\n")
    }

    /// Who is in it, what played, and where the story came from. `makers` adds the real names of the AI models that worked on it.
    static func credits(_ script: Script?, _ sheet: SoundSheet?) -> [Credit] {
        guard let script else { return [] }
        let heard = Set(script.scenes.flatMap(\.rows).map(\.speaker))
        return (sheet?.voices[Script.announcer].map { [Credit(job: "Announcer", name: $0)] } ?? []) + script.cast.filter { heard.contains($0.name) }.map { Credit(job: $0.name.capitalized, name: sheet?.voices[$0.name] ?? "") }.filter { !$0.name.isEmpty }
            + (sheet.map { $0.music.isEmpty || $0.music == Score.Style.none.rawValue ? [] : [Credit(job: "Music", name: $0.music)] } ?? [])
            + (script.origin.map { [Credit(job: "From the news", name: [$0.title, $0.outlet, $0.date].filter { !$0.isEmpty }.joined(separator: ", "))] } ?? [])
            + (script.credit.isEmpty ? [] : [Credit(job: "Story", name: script.credit)])
    }

    /// The first thing wrong with the plan, in words, or nil when a movie can be made from it.
    var fault: String? {
        guard let first = parts.first, let last = parts.last, seconds > 0 else { return "There is nothing to show." }
        if first.start != 0 || abs(last.end - seconds) > 0.01 || zip(parts, parts.dropFirst()).contains(where: { $0.end != $1.start }) { return "A moment has no picture." }
        if let n = parts.firstIndex(where: { $0.end <= $0.start }) { return "Shot \(n + 1) has no time." }
        if let one = captions.first(where: { $0.lines.count > 2 || $0.start < 0 || $0.end > seconds + 0.1 || $0.end <= $0.start }) { return "A caption does not fit: \(one.lines.joined(separator: " "))" }
        if zip(captions, captions.dropFirst()).contains(where: { $0.end > $1.start + 0.01 }) { return "Two captions are up at once." }
        return nil
    }
}

enum Delivery {
    /// The name people see in Files and in a message. The kept file has a name of its own, from `Reel.movie`.
    static func name(_ title: String, _ kind: String = "mp4") -> String {
        let clean = title.map { $0.isLetter || $0.isNumber || " -'’,!&".contains($0) ? $0 : " " }
        let words = String(clean).split(separator: " ").joined(separator: " ").prefix(60).trimmingCharacters(in: .whitespaces)
        return (words.isEmpty ? "My show" : words) + ".\(kind)"
    }
}
