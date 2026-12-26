// The AI band: decides what Magenta plays at each point of a show, so the music follows the story.
// Every show has its own four-note tune. It opens the show, comes back changed at each act, and ends happy.
// Between those, the band plays calmly as an act begins, turns tense as it ends, and hits a scare chord on the last line.
import Foundation

/// A stretch of stereo sound at 48 kHz.
struct Clip: Sendable { var left: [Float], right: [Float] }

/// One piece of a show's music. An act's own number goes with `start` and `turn`.
enum Part: Hashable, Sendable {
    case open, start(Int), turn(Int), ending, close
    static let run = 7.0        // how long a turn plays before the act's last word
    static let hit = 0.15       // and how soon after it the scare chord lands
    static let finale = 26.0    // how long the ending is
    static let lead = 3.2       // from the start of a piece to the first word it plays under
}

struct Band: Sendable {
    static let model = 256
    private static let styles = 7, moods = 4
    enum Mood: Int { case theme, calm, tense, close }

    /// band.bin: how to even out a sum, a row for each style and mood, and what each held or struck note adds. Made by bake_moods.py.
    struct Book: Sendable {
        let scale: [Float], bias: [Float], rows: [Float], notes: [Float]
        init?(_ url: URL) {
            let m = Band.model, floats = 2 * m + Band.styles * Band.moods * m, halves = 128 * 3 * m
            guard let data = try? Data(contentsOf: url), data.count == floats * 4 + halves * 2 else { return nil }
            let front = data.withUnsafeBytes { raw in (0..<floats).map { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) } }
            scale = Array(front[0..<m]); bias = Array(front[m..<(2 * m)]); rows = Array(front[(2 * m)...])
            notes = data.withUnsafeBytes { raw in (0..<halves).map { Float(raw.loadUnaligned(fromByteOffset: floats * 4 + $0 * 2, as: Float16.self)) } }
        }
    }
    private enum Key: Int { case off, held, struck }
    private struct Note { let pitch: Int, from: Double, to: Double }

    let book: Book, style: Int, tune: Score.Player

    /// Everything the band has to play for a show of one to four scenes. The lengths are fixed, so it can start before the script is finished.
    static func parts(scenes: Int) -> [(part: Part, seconds: Double)] {
        [(.open, 8.6)] + (1...min(3, max(1, scenes))).flatMap { [(.start($0), 11.6), (.turn($0), Part.run + 2.4)] } + (scenes > 3 ? [(.ending, Part.finale)] : []) + [(.close, 10.2)]
    }

    /// Plays one part. A take that came out silent or broken is played again with other luck.
    func play(_ part: Part, seconds: Double, seed: UInt64, on engine: Magenta, progress: @escaping (Double) -> Void) throws -> Clip {
        let score = notes(for: part, seconds: seconds)
        for go in 0..<3 {
            let made = try engine.play(seconds: seconds, seed: seed &+ UInt64(go) &* 7919, heat: 1.1, refresh: 0, progress: progress) { sound(part, at: $0, of: seconds, score) }
            let whole = made.left.allSatisfy(\.isFinite) && made.right.allSatisfy(\.isFinite)
            let loudest = zip(made.left, made.right).reduce(Float(0)) { max($0, abs($1.0), abs($1.1)) }
            // The mix sets the level, so on the last try a loud take is still better than losing the band.
            if whole, loudest >= 0.05, loudest <= 4 || go == 2 { return Clip(left: made.left, right: made.right) }
            print("BAND_AGAIN \(part) whole \(whole) loudest \(loudest)")
        }
        throw Magenta.Trouble.badRequest("the band made no usable sound")
    }

    private func notes(for part: Part, seconds: Double) -> [Note] {
        let root = Int(tune.root)
        func sing(_ start: Double, _ beat: Double, lift: Int, last: Int? = nil, major: Bool = false) -> [Note] {
            var at = start
            return (0..<4).map { i in
                var step = Int(tune.tune[i])
                if i == 3, let last { step = last }
                if major { step = [3: 4, 8: 9][step] ?? step }
                defer { at += tune.beats[i] * beat }
                return Note(pitch: root + lift + step, from: at, to: at + tune.beats[i] * beat * 0.95)
            }
        }
        func chord(_ steps: [Int], _ from: Double, _ length: Double) -> [Note] { steps.map { Note(pitch: root + $0, from: from, to: from + length) } }
        switch part {
        case .open: return sing(0.1, 0.72, lift: 12) + sing(0.1 + 4 * 0.72, 0.72, lift: 12, last: 2) + chord([-24, -12, 0, 3, 7, 12], 0.1 + 8 * 0.72, 1.6)
        case .start(1): return sing(0.15, 0.62, lift: 12)
        case .start(2): return sing(0.15, 0.66, lift: -12)
        case .start: return sing(0.15, 0.60, lift: 0, last: 6)                     // the last note is wrong
        case .turn: let at = Part.run + Part.hit; return [(0.0, 0.16), (0.24, 0.16), (0.48, 1.7)].flatMap { chord([-24, -12, 0, 3, 6, 9], at + $0.0, $0.1) }
        case .ending: return sing(0.15, 0.66, lift: -12, last: 6)
        case .close: return sing(0.3, 0.86, lift: 12, major: true) + sing(0.3 + 4 * 0.86, 0.86, lift: 12, last: 2, major: true) + chord([-24, -12, 0, 4, 7, 12], 0.3 + 8 * 0.86, 2.2)
        }
    }

    /// What Magenta should play at one moment: a mood, which notes sound, and which it may choose for itself.
    private func sound(_ part: Part, at t: Double, of seconds: Double, _ score: [Note]) -> [Float] {
        func slide(_ from: Double, _ to: Double) -> Float { Float(min(1, max(0, (t - from) / (to - from)))) }
        let blend: (Mood, Mood, Float)
        switch part {
        case .open: blend = (.theme, .theme, 0)
        case .start: blend = (.theme, .calm, slide(2.4, 3.6))
        case .turn: blend = (.calm, .tense, slide(0.5, 4))
        case .ending: blend = t < seconds * 0.5 ? (.tense, .tense, 0) : (.tense, .close, slide(seconds * 0.5, seconds * 0.8))
        case .close: blend = (.close, .close, 0)
        }
        let m = Self.model, a = (style * Self.moods + blend.0.rawValue) * m, b = (style * Self.moods + blend.1.rawValue) * m
        var out = (0..<m).map { book.rows[a + $0] * (1 - blend.2) + book.rows[b + $0] * blend.2 }
        var keys = [Key?](repeating: nil, count: 128)
        // Keep to the show's key, so every piece sounds like one score. Tense music may also lean on the wrong note.
        let happy = part == .close || (part == .ending && t > seconds * 0.8), tense = !happy && blend.1 == .tense
        let scale: Set<Int> = happy ? [0, 2, 4, 5, 7, 9, 11] : tense ? [0, 2, 3, 5, 6, 7, 8, 10, 11] : [0, 2, 3, 5, 7, 8, 10, 11]
        for p in keys.indices where !scale.contains(((p - Int(tune.root)) % 12 + 12) % 12) { keys[p] = .off }
        let now = score.filter { $0.from <= t + 0.001 && t < $0.to }
        if let low = now.map(\.pitch).min(), let high = now.map(\.pitch).max() {
            for p in (now.count > 1 ? low : low - 3)..<128 where now.count == 1 || p > high || !scale.contains(((p - Int(tune.root)) % 12 + 12) % 12) { keys[p] = .off }   // nothing may cover the tune
            for note in now where keys.indices.contains(note.pitch) { keys[note.pitch] = t < note.from + 0.04 ? .struck : .held }
        }
        for (p, key) in keys.enumerated() { if let key { let at = (p * 3 + key.rawValue) * m; for i in 0..<m { out[i] += book.notes[at + i] } } }
        let mean = out.reduce(0, +) / Float(m)
        let size = (out.reduce(Float(0)) { $0 + ($1 - mean) * ($1 - mean) } / Float(m) + 1e-6).squareRoot()
        return (0..<m).map { (out[$0] - mean) / size * book.scale[$0] + book.bias[$0] }
    }
}
