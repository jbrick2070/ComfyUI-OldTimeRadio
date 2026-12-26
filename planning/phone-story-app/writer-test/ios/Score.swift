// Music and sound effects made entirely in code: one four-note tune that returns all show, a sting between
// acts, a quiet bed, the sound of each place, and an effect for each sound the script calls for. Nothing here is a recording or a download.
import Foundation

/// One line of the finished show and where it sits in the audio. Acts: 0 opening, 1 to 3, 4 ending, 5 sign-off.
/// `end` is when the next thing may start; a long effect such as rain rings on under it. The last three are empty in shows made before they were kept.
struct Cue: Codable, Sendable {
    let who: String, text: String, sounds: String; var start: Double, end: Double; let act: Int
    var take: Double? = nil      // where this row starts in the show's voices-only recording
    var effect: String? = nil    // the effect a sound cue became: Effects.none when nothing suits its words, Effects.off when it was left out on purpose
    var missed: Bool? = nil      // true when some or all of the line could not be spoken
}

enum Score {
    /// The first seven are played by the AI band, in the order bake_moods.py wrote them. The next two are made in code, for phones without it.
    enum Style: String, CaseIterable, Sendable {
        case mystery = "Mystery strings", theater = "Theater organ", noir = "Noir jazz", swing = "Big band", adventure = "Adventure brass", space = "Space theremin", ballad = "Quiet piano"
        case organ = "Organ", piano = "Piano", none = "Voices only"
        static let band: [Style] = [.mystery, .theater, .noir, .swing, .adventure, .space, .ballad]
        var seat: Int? { Self.band.firstIndex(of: self) }

        /// The music that suits a story, from the words in it. The most hits win; mystery strings when nothing does.
        static func suits(_ story: String) -> Style {
            let said = story.lowercased().split { !$0.isLetter }.map(String.init)
            let table: [(Style, [String])] = [
                (.swing, ["diner", "chef", "cook", "bakery", "cake", "pie", "wedding", "comedy", "funny", "silly", "prank", "parrot", "cat", "dog", "sandwich", "neighbor", "contest"]),
                (.noir, ["murder", "detective", "judge", "police", "killer", "butler", "poison", "poisoned", "gun", "alley", "bar", "club", "blackmail", "stolen", "thief", "inspector", "lawyer"]),
                (.space, ["space", "spaceship", "ship", "planet", "alien", "robot", "rocket", "moon", "mars", "airlock", "orbit", "scientist", "laboratory", "machine", "oxygen", "pilot", "captain", "engineer"]),
                (.adventure, ["jungle", "treasure", "pirate", "pirates", "desert", "expedition", "mountain", "map", "island", "train", "race", "king", "sword", "dragon"]),
                (.ballad, ["love", "letter", "letters", "mother", "father", "grandmother", "daughter", "son", "memory", "goodbye", "marry", "widow", "farewell"]),
                (.theater, ["organ", "church", "castle", "vampire", "crypt", "haunted", "curse", "cursed", "monster", "coffin", "graveyard"]),
                (.mystery, ["lighthouse", "fog", "ghost", "secret", "missing", "vanished", "voice", "signal", "storm", "cabin", "whisper", "whispers", "radio"])]
            func hits(_ words: [String]) -> Int { said.filter { words.contains($0) || ($0.hasSuffix("s") && words.contains(String($0.dropLast()))) }.count }
            return table.map { ($0.0, hits($0.1)) }.reduce((.mystery, 0)) { $1.1 > $0.1 ? $1 : $0 }.0
        }
    }

    /// A finished show in stereo at 48 kHz.
    struct Mix: Sendable { var sound: Clip, cues: [Cue], effects: [String], unknown: [String], rooms: [String] }
    static let rate = 24000.0

    /// Small repeatable random numbers, so the same show always gets the same music.
    struct Dice {
        var state: UInt64
        init(_ text: String) { state = text.unicodeScalars.reduce(14_695_981_039_346_656_037) { ($0 ^ UInt64($1.value)) &* 1_099_511_628_211 } | 1 }
        mutating func next() -> UInt64 { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state }
        mutating func pick(_ n: Int) -> Int { Int((next() >> 20) % UInt64(n)) }
        mutating func noise() -> Float { Float(next() >> 40) / Float(1 << 23) - 1 }
    }

    // MARK: Putting the show together

    static func produce(voices: [Float], cues: [Cue], style: Style, title: String, places: [String], band: [Part: Clip] = [:]) -> Mix {
        guard style != .none, !cues.isEmpty else { let v = Sound.voice(voices); return Mix(sound: Loudness.set(Clip(left: v, right: v)), cues: cues.map { var c = $0; if c.who.isEmpty { c.effect = Effects.off }; return c }, effects: [], unknown: [], rooms: places.map { _ in Effects.off }) }
        var dice = Dice(title)
        let player = Player(style: style, dice: &dice)
        func at(_ seconds: Double) -> Int { Int(seconds * rate) }
        // Lay the voices out again, with room for music between acts and for each effect.
        var speech = [Float](repeating: 0, count: at(4.6)), placed: [Cue] = [], acts: [Int: (Double, Double)] = [:]
        var effects: [(String, Double)] = [], unknown: [String] = [], stings: [(Int, Double)] = []
        for (i, cue) in cues.enumerated() {
            if i > 0, cue.act != cues[i - 1].act {
                stings.append((cue.act, Double(speech.count) / rate))
                if !band.isEmpty, (2...4).contains(cue.act), let (from, to) = acts[cue.act - 1], to - from > Part.run { speech += [Float](repeating: 0, count: at(1.9)) }   // for the scare chord
                stings[stings.count - 1].1 = Double(speech.count) / rate
                speech += [Float](repeating: 0, count: at(cue.act == 5 ? 2.2 : 3.0))
            }
            var moved = cue
            moved.start = Double(speech.count) / rate
            if cue.who.isEmpty {
                let name = Effects.name(for: cue.text)
                moved.effect = name ?? Effects.none
                if let name { effects.append((name, moved.start)) } else { unknown.append(cue.text) }
                speech += [Float](repeating: 0, count: at(name.map(Effects.hold) ?? 0.9))
                moved.end = Double(speech.count) / rate
            } else {
                let next = i + 1 < cues.count ? cues[i + 1].start : Double(voices.count) / rate
                speech += voices[min(at(cue.start), voices.count)..<min(max(at(next), at(cue.start)), voices.count)]
                moved.end = moved.start + cue.end - cue.start
            }
            acts[cue.act] = (acts[cue.act]?.0 ?? moved.start, moved.end)
            placed.append(moved)
        }
        let last = Double(speech.count) / rate
        speech += [Float](repeating: 0, count: at(8.5))   // the last chord needs all of it

        var music = [Float](repeating: 0, count: speech.count)
        if band.isEmpty {
        player.theme(&music, from: 0, ending: false)
        for (act, start) in stings where act != 5 { player.sting(&music, from: start, act: act) }
        for act in 1...4 {
            guard let (from, to) = acts[act] else { continue }
            if act == 4 || to - from < 22 { player.bed(&music, from: from, to: to, act: act, tense: act > 2) }
            else { player.bed(&music, from: from, to: from + 10, act: act, tense: false); player.bed(&music, from: to - 9, to: to, act: act, tense: true) }
        }
        player.theme(&music, from: last - 1.2, ending: true)
        music = room(music)
        }

        var noises = [Float](repeating: 0, count: speech.count)
        for (name, start) in effects { Effects.add(name, to: &noises, from: at(start), dice: &dice) }

        // Music and long effects dip while anyone speaks, so the words always win.
        let loud = level(speech), musicScale = band.isEmpty ? loud * 0.65 / max(level(music), 1e-5) : 0, step = Int(rate / 100)
        // From a quarter second before each line to its end, pauses included.
        var talking = [Bool](repeating: false, count: speech.count / step + 1)
        for cue in placed where !cue.who.isEmpty {
            for block in max(0, at(cue.start - 0.25) / step)...max(0, at(cue.end) / step) where block < talking.count { talking[block] = true }
        }
        var gain: Float = 1, out = [Float](repeating: 0, count: speech.count), dip = out
        for block in stride(from: 0, to: out.count, by: step) {
            let ahead = talking[block / step]
            let target: Float = ahead ? 0.16 : 1, from = gain
            gain += (target - gain) * (ahead ? 0.18 : 0.025)
            for i in block..<min(out.count, block + step) {
                let g = from + (gain - from) * Float(i - block) / Float(step)
                out[i] += music[i] * musicScale * g + noises[i] * g
                dip[i] = g
            }
        }
        // Each scene's place, from its sting to just past the next one. Two scenes in the same place are one stretch of sound.
        let rooms = places.map(Rooms.name)   // every scene says how its place sounds, also when two run together
        var air = Dice(title + " rooms"), scenes: [(name: String, from: Double, to: Double)] = []
        for act in 1...4 {
            guard let (first, end) = acts[act], places.indices.contains(act - 1) else { continue }
            let name = rooms[act - 1], from = (stings.first { $0.0 == act }?.1 ?? first) + 0.8
            if let before = scenes.last, act > 1, before.name == name, places[act - 1] == places[act - 2] { scenes[scenes.count - 1].to = end + 1.4 } else { scenes.append((name, from, end + 1.4)) }
        }
        var sides = [out, out]   // a place sounds a little different to each ear, which is what makes it feel wide
        for scene in scenes {
            for side in 0...1 { Rooms.add(scene.name, to: &sides[side], from: at(scene.from), to: at(scene.to), level: loud * 0.045, dice: &air) }
        }
        let voice = Sound.voice(speech)
        var show = Clip(left: Sound.double(sides[0]), right: Sound.double(sides[1]))
        for i in voice.indices { show.left[i] += voice[i]; show.right[i] += voice[i] }
        // Where each piece of the band's music goes, and when it has to be out of the way.
        func lay(_ part: Part, from start: Double, until end: Double, rise: Double, fall: Double) {
            guard let clip = band[part], end > start else { return }
            let first = Int(start * 48000), n = min(clip.left.count, Int((end - start) * 48000)), lift = loud * 0.65 / max(level(clip.left), 1e-4)
            for i in max(0, -first)..<max(0, -first, min(n, show.left.count - first)) {
                let edge = min(1, Float(Double(i) / 48000 / rise), Float(Double(n - i) / 48000 / fall)), g = lift * edge * dip[min((first + i) / 2, dip.count - 1)]
                show.left[first + i] += clip.left[i] * g
                show.right[first + i] += clip.right[i] * g
            }
        }
        lay(.open, from: 0, until: 8.6, rise: 0.02, fall: 2)
        for act in 1...3 {
            guard let (from, to) = acts[act] else { continue }
            let turn = to - Part.run, begin = from - Part.lead
            lay(.start(act), from: begin, until: max(from + 2, min(begin + 11.6, turn + 3)), rise: 0.02, fall: 3)
            if turn > from { lay(.turn(act), from: turn, until: to + 2.4, rise: 3, fall: 0.5) }
        }
        if let (from, to) = acts[4] {
            let begin = from - Part.lead, late = to + 1.5 - Part.finale
            if late > begin {   // a long last scene: the first tune comes back to open it, and the ending is saved for its last lines
                lay(.start(1), from: begin, until: min(begin + 11.6, late + 3), rise: 0.02, fall: 3)
                lay(.ending, from: late, until: to + 1.5, rise: 3, fall: 1.8)
            } else { lay(.ending, from: begin, until: to + 1.5, rise: 0.02, fall: 1.8) }
        }
        lay(.close, from: last - 1.2, until: last + 8.4, rise: 0.02, fall: 2.5)
        return Mix(sound: Loudness.set(show), cues: placed, effects: effects.map(\.0), unknown: unknown, rooms: rooms)
    }

    /// How loud something is while it is sounding, leaving out the silences.
    static func level(_ x: [Float]) -> Float {
        var sum: Float = 0, count: Float = 0
        for v in x where abs(v) > 0.003 { sum += v * v; count += 1 }
        return count > 0 ? (sum / count).squareRoot() : 0
    }

    /// A small wooden room around the music.
    static func room(_ dry: [Float]) -> [Float] {
        var wet = [Float](repeating: 0, count: dry.count)
        for (delay, back) in [(797, 0.80), (887, 0.78), (1013, 0.76), (1117, 0.74)] as [(Int, Float)] {
            var line = [Float](repeating: 0, count: delay), k = 0, soft: Float = 0
            for i in dry.indices {
                let y = line[k]
                soft += (y - soft) * 0.55
                line[k] = dry[i] + soft * back
                wet[i] += y * 0.25
                k = k + 1 == delay ? 0 : k + 1
            }
        }
        for delay in [241, 83] {
            var line = [Float](repeating: 0, count: delay), k = 0
            for i in wet.indices {
                let y = line[k], x = wet[i] + y * 0.6
                line[k] = x
                wet[i] = y - x * 0.6
                k = k + 1 == delay ? 0 : k + 1
            }
        }
        return zip(dry, wet).map { $0 * 0.8 + $1 * 0.35 }
    }

    // MARK: The musician

    struct Player {
        let style: Style, root: Double, chords: [[Double]]
        /// The show's own four notes, in steps above the home note, and how many beats each lasts (four in all).
        let tune: [Double], beats: [Double]
        private static let home = [0.0, 3, 7], sixth = [-4.0, 0, 3], fourth = [-7.0, -4, 0], fifth = [-5.0, -1, 2], seventh = [-2.0, 2, 5]

        init(style: Style, dice: inout Dice) {
            self.style = style
            root = 57 + Double(dice.pick(6)) - 2   // a minor key somewhere from G to C
            let ways = [[Self.home, Self.sixth, Self.fourth, Self.fifth], [Self.home, Self.fourth, Self.seventh, Self.fifth], [Self.home, Self.seventh, Self.sixth, Self.fifth]]
            chords = ways[dice.pick(ways.count)]
            let tunes: [[Double]] = [[7, 8, 7, 3], [0, 3, 7, 12], [12, 7, 8, 7], [0, 7, 5, 3], [3, 2, 0, 7], [7, 3, 5, 0], [0, 2, 3, 7], [12, 8, 7, 3]]
            tune = tunes[dice.pick(tunes.count)]
            beats = [[1.5, 0.5, 1, 1], [1, 0.5, 0.5, 2], [0.5, 0.5, 1, 2]][dice.pick(3)]
        }

        private func note(_ out: inout [Float], _ pitch: Double, _ start: Double, _ length: Double, _ volume: Float, swell: Double = 0.03) {
            let hz = 440 * pow(2, (pitch - 69) / 12), first = max(0, Int(start * rate))
            let tail = style == .organ ? 0.3 : 0.5, n = Int((length + tail) * rate)
            // Each partial: how many times the pitch, how loud, how fast it dies away.
            let partials: [(Double, Float, Double)] = style == .organ
                ? [(0.5, 0.45, 0), (1, 1, 0), (1.5, 0.22, 0), (2, 0.55, 0), (3, 0.22, 0), (4, 0.16, 0)]
                : (1...8).map { k in let k = Double(k); return (k * (1 + 0.0004 * k * k).squareRoot(), Float(pow(k, -1.35)), 0.7 + 0.55 * k) }
            for (times, loud, fade) in partials where hz * times < rate * 0.45 {
                let turn = Float(2 * Double.pi * hz * times / rate), drop = Float(exp(-fade / rate))
                var angle: Float = 0, amp = loud * volume
                for i in 0..<n where first + i < out.count {
                    let t = Float(i) / Float(rate)
                    let edge = min(1, t / Float(style == .organ ? max(0.03, swell) : 0.004)) * min(1, Float(n - i) / Float(tail * rate))
                    // The organ's slowly turning speaker.
                    let shake: Float = style == .organ ? 1 + 0.13 * sinf(t * 38) : 1
                    out[first + i] += sinf(angle) * amp * edge * shake
                    angle += style == .organ ? turn * (1 + 0.0025 * sinf(t * 38 + 1)) : turn
                    if angle > 2 * .pi { angle -= 2 * .pi }
                    amp *= drop
                }
            }
        }

        /// Plays the tune once. `last` replaces its final note; `major` turns it from a minor key to a happy one.
        private func sing(_ out: inout [Float], from start: Double, beat: Double, lift: Double, volume: Float, last: Double? = nil, major: Bool = false) {
            var at = start
            for i in 0..<4 {
                let step = i == 3 ? last ?? tune[i] : tune[i]
                note(&out, root + lift + (major ? [3: 4, 8: 9][step] ?? step : step), at, beats[i] * beat * 0.95, volume)
                at += beats[i] * beat
            }
        }

        func theme(_ out: inout [Float], from start: Double, ending: Bool) {
            let beat = ending ? 0.92 : 0.72
            // The tune over the home chord, then again, leaning on the last chord. At the end of the show it comes back happy.
            let happy = [[0.0, 4, 7], [-5.0, -1, 2]], line = [chords[0], chords[0], ending ? happy[0] : chords[1], ending ? happy[1] : chords[3]]
            sing(&out, from: start, beat: beat, lift: 12, volume: 0.30)
            sing(&out, from: start + beat * 4, beat: beat, lift: 12, volume: 0.30, last: 2, major: ending)
            for (i, chord) in line.enumerated() {
                let at = start + Double(i) * beat * 2
                note(&out, root - 24 + chord[0], at, beat * 2, 0.34)
                for (k, step) in chord.enumerated() { note(&out, root - 12 + step + (style == .piano ? 0 : 12), at + (style == .piano ? Double(k) * beat / 3 : 0), beat * 1.9, 0.15) }
            }
            let close = start + beat * 8   // lands home; the last time it turns major, for a goodnight
            for step in [-24.0, -12, 0, ending ? 4 : 3, 7, 12] { note(&out, root + step, close, ending ? 1.6 : 1.2, 0.20) }
        }

        func sting(_ out: inout [Float], from start: Double, act: Int) {
            // The same tune each time: bright, then low and slow, then with a wrong last note that lands on a scare chord.
            switch act {
            case 1:
                sing(&out, from: start + 0.15, beat: 0.42, lift: 12, volume: 0.28)
                for step in [-24.0, -12, 0, 3] { note(&out, root + step, start + 0.15, 1.8, 0.14) }
            case 2:
                sing(&out, from: start + 0.10, beat: 0.52, lift: -12, volume: 0.36)
                for step in [-24.0, -17, -12] { note(&out, root + step, start + 0.10, 2.2, 0.16) }
            default:
                sing(&out, from: start + 0.05, beat: 0.30, lift: act == 3 ? 0 : -12, volume: 0.32, last: 6)
                for step in [-24.0, -12, 0, 3, 6, 9] { note(&out, root + step + Double(act - 3), start + 1.35, 1.2, 0.27) }
            }
        }

        func bed(_ out: inout [Float], from start: Double, to end: Double, act: Int, tense: Bool) {
            var at = start, i = 0
            while at < end - 1 {
                let long = min(4.0, end - at), chord = chords[i % chords.count], singing = i % chords.count == 0 && long == 4
                // Under the talk the tune only shows up over its own chord: high in act 1, lower after that, wrong at the end.
                if singing { sing(&out, from: at + 0.4, beat: 0.85, lift: act == 1 ? 12 : act == 2 ? 0 : -12, volume: act > 2 ? 0.17 : 0.13, last: act > 2 ? 6 : nil) }
                if style == .organ {
                    for step in tense ? [chord[0] - 12, chord[0] - 5, chord[0]] : [chord[0] - 12, chord[1], chord[2]] { note(&out, root + step, at, long, 0.12, swell: 0.9) }
                } else {
                    note(&out, root - 24 + chord[0], at, long, 0.22)
                    for (k, when) in [0.5, 1.5, 2.5, 3.5].enumerated() where when < long && !singing { note(&out, root + chord[(k + i) % 3] + (tense ? 0 : 12), at + when, 0.8, 0.11) }
                }
                at += 4; i += 1
            }
        }
    }
}

/// The sound-effects table: noise, thumps and tones shaped to suggest the real thing.
enum Effects {
    static let none = "none", off = "off"
    private static let table: [(name: String, words: [String])] = [
        ("knock", ["knock"]), ("thunder", ["thunder", "thunderclap", "lightning"]), ("rain", ["rain", "downpour", "storm"]), ("waves", ["wave", "sea", "surf", "ocean", "tide"]),
        ("wind", ["wind", "gust", "breeze", "howl"]), ("bell", ["bell", "doorbell", "chime", "gong", "ding"]), ("phone", ["phone", "telephone", "ring"]), ("glass", ["glass", "shatter", "clink", "coin"]),
        ("whistle", ["whistle"]), ("shot", ["gun", "gunshot", "gunfire", "shot", "bang", "blast", "explosion"]), ("crash", ["crash", "thud", "slam", "bump", "smash", "fall", "falls", "drop"]), ("creak", ["creak", "groan", "hinge", "screech", "scrape", "squeak"]),
        ("steps", ["footstep", "steps", "walk", "stairs"]), ("clock", ["clock", "tick"]),
        ("foghorn", ["foghorn", "horn", "ship"]), ("siren", ["siren", "alarm"]), ("engine", ["engine", "car", "truck", "motor", "train", "boat", "whir"]),
        ("heart", ["heart", "heartbeat", "pulse"]), ("beep", ["beep", "blip", "bleep"]), ("static", ["static", "radio", "crackle", "buzz", "hum"]), ("sizzle", ["sizzle", "sizzling", "fry", "steam", "hiss", "leak"]),
        ("rustle", ["rustle", "paper", "page", "fabric", "leaves", "shuffle"]), ("water", ["splash", "drip", "water", "pour", "bubble", "gurgle"]), ("metal", ["metal", "metallic", "clank", "clang", "clatter", "rattle", "dishes", "chain"]), ("click", ["click", "switch", "lock", "key", "snap", "latch"]), ("door", ["door"]),
        ("thump", ["clunk", "thunk", "thump"]), ("rustle", ["slide", "slid", "drag"])]   // the vaguest words come last

    /// "Rings" and "knocking" count, but "card" is not a car.
    static func same(_ word: String, _ key: String) -> Bool {
        word == key || (word.hasPrefix(key) && (key.count < 4 ? ["s"] : ["s", "es", "ed", "ing", "y"]).contains(String(word.dropFirst(key.count))))
            || (key.last.map { [key + "\($0)ed", key + "\($0)ing"].contains(word) } ?? false)   // slammed, humming
            || (key.hasSuffix("e") && [key.dropLast() + "ing", key.dropLast() + "y"].contains(word[...]))   // crackling, creaky
    }

    static func name(for text: String) -> String? {
        let said = text.lowercased().split { !$0.isLetter }.map(String.init)
        return table.first { row in row.words.contains { key in said.contains { same($0, key) } } }?.name
    }

    static func hold(_ name: String) -> Double {
        ["rain", "waves", "wind", "engine", "static", "sizzle"].contains(name) ? 1.9 : ["whistle", "thunder", "siren", "foghorn", "steps", "phone", "clock"].contains(name) ? 2.0 : 1.3
    }

    static func add(_ name: String, to out: inout [Float], from first: Int, dice: inout Score.Dice) {
        let rate = Float(Score.rate)
        func put(_ start: Float, _ length: Float, _ sound: (Float) -> Float) {
            let n = Int(length * rate), at = first + Int(start * rate)
            for i in 0..<n where at + i < out.count { out[at + i] += sound(Float(i) / rate) * min(1, Float(n - i) / (0.02 * rate)) }
        }
        var low: Float = 0, lower: Float = 0
        /// Noise with the top taken off; `keep` near 0 is a rumble, near 1 a hiss.
        func dull(_ keep: Float) -> Float { low += (dice.noise() - low) * keep; lower += (low - lower) * keep; return lower }
        func bright(_ keep: Float) -> Float { let n = dice.noise(); low += (n - low) * keep; return n - low }
        func tone(_ hz: Float, _ t: Float) -> Float { sinf(2 * .pi * hz * t) }
        func thump(_ at: Float, _ hz: Float, _ size: Float, _ die: Float) { put(at, 0.35) { t in (tone(hz * (1 + 0.6 * expf(-t * 40)), t) + dull(0.25) * 1.5) * expf(-t * die) * size } }
        func swell(_ t: Float, _ whole: Float) -> Float { min(1, t / 0.5) * min(1, (whole - t) / 2) }

        switch name {
        case "knock": for i in 0..<3 { thump(0.05 + Float(i) * 0.24, 175, 0.5, 26) }
        case "thump": thump(0.05, 95, 0.5, 18); thump(0.3, 78, 0.28, 20)
        case "whistle":   // a steam train's chord, with breath in it
            for (at, long) in [(0, 0.45), (0.6, 1.2)] as [(Float, Float)] { put(at, long) { t in ((tone(622, t) + tone(740, t) + tone(932, t) * 0.8) * 0.085 + bright(0.5) * 0.05) * min(1, t * 14) * min(1, (long - t) * 8) } }
        case "beep": for i in 0..<3 { put(0.05 + Float(i) * 0.32, 0.14) { t in tone(1050, t) * 0.16 * min(1, t * 200) } }
        case "door": put(0.05, 0.05) { t in bright(0.4) * 0.3 * expf(-t * 90) }; thump(0.35, 85, 0.6, 16)
        case "crash": thump(0.05, 62, 0.75, 11); put(0.05, 0.5) { t in dull(0.6) * 0.8 * expf(-t * 10) }
        case "shot": put(0.05, 0.9) { t in dull(0.75) * (1.4 * expf(-t * 22) + 0.25 * expf(-t * 4)) }
        case "steps": for i in 0..<4 { thump(0.05 + Float(i) * 0.46, i % 2 == 0 ? 105 : 92, 0.32, 30) }
        case "thunder": put(0, 4) { t in dull(0.035) * 5 * (expf(-t * 1.3) + 0.5 * expf(-powf((t - 0.9) * 3, 2))) }
        case "rain": put(0, 8) { t in (bright(0.35) * 0.10 + dull(0.5) * 0.06) * swell(t, 8) }
        case "wind": put(0, 7) { t in dull(0.05 + 0.03 * sinf(t * 1.7)) * 1.5 * (0.7 + 0.3 * sinf(t * 2.3)) * swell(t, 7) }
        case "waves": put(0, 8) { t in dull(0.22) * 0.8 * powf(0.5 + 0.5 * sinf(t * 1.75 - 1), 2) * swell(t, 8) }
        case "phone": for i in 0..<2 { put(Float(i) * 1.0, 0.62) { t in (tone(1330, t) + tone(1720, t) * 0.8) * 0.14 * abs(tone(11, t)) } }
        case "bell": put(0, 3) { t in (tone(660, t) * expf(-t * 1.6) + tone(1782, t) * 0.5 * expf(-t * 3) + tone(2740, t) * 0.3 * expf(-t * 5)) * 0.25 }
        case "glass": for i in 0..<14 { let hz = 2300 + Float(dice.pick(6200)), at = Float(dice.pick(100)) / 100; put(at * at * 0.6, 0.35) { t in tone(hz, t) * expf(-t * 20) * 0.11 }; _ = i }
        case "clock": for i in 0..<4 { put(0.05 + Float(i) * 0.5, 0.05) { t in (tone(i % 2 == 0 ? 2100 : 1650, t) + bright(0.4)) * expf(-t * 130) * 0.3 } }
        case "click": for at in [0.05, 0.17] as [Float] { put(at, 0.05) { t in (tone(1500, t) + bright(0.4)) * expf(-t * 120) * 0.3 } }
        case "creak":
            var phase: Float = 0
            put(0.05, 1.1) { t in phase += (55 + 70 * sinf(t * 2.6)) / rate; let p = phase - floorf(phase); return expf(-p * 14) * tone(620 + 240 * t, t) * 0.32 * min(1, t * 6) }
        case "foghorn": put(0, 2.4) { t in (tone(98, t) + tone(196, t) * 0.6 + tone(294, t) * 0.35) * 0.22 * min(1, t * 5) * min(1, (2.4 - t) * 2) }
        case "siren":
            var phase: Float = 0
            put(0, 2.6) { t in phase += (720 + 240 * sinf(t * 3.4)) / rate; return (sinf(2 * .pi * phase) + 0.3 * sinf(6 * .pi * phase)) * 0.14 * min(1, t * 3) * min(1, (2.6 - t) * 2) }
        case "engine": put(0, 5) { t in (tone(46, t) + tone(92, t) * 0.7 + tone(138, t) * 0.5) * 0.13 * (1 + 0.4 * tone(11.5, t)) * swell(t, 5) + dull(0.12) * 0.3 * swell(t, 5) }
        case "heart": for i in 0..<2 { thump(0.05 + Float(i) * 0.75, 56, 0.6, 15); thump(0.29 + Float(i) * 0.75, 48, 0.42, 15) }
        case "static": put(0, 2.2) { t in bright(0.3) * (0.09 + (dice.pick(900) == 0 ? 0.6 : 0)) * swell(t, 2.6) }
        case "sizzle": put(0, 5) { t in bright(0.6) * (0.14 + 0.06 * sinf(t * 31)) * swell(t, 5) }
        case "rustle": for i in 0..<3 { put(0.05 + Float(i) * 0.27, 0.25) { t in bright(0.5) * 0.22 * sinf(t / 0.25 * .pi) } }
        case "metal": for i in 0..<3 { let up = 1 + Float(dice.pick(30)) / 100; put(0.05 + Float(i) * 0.23, 0.6) { t in (tone(870 * up, t) + tone(2210 * up, t) * 0.7 + tone(3940 * up, t) * 0.5) * expf(-t * 11) * 0.17 } }
        case "water": for i in 0..<5 { let hz = 500 + Float(dice.pick(700)); put(0.05 + Float(i) * 0.21, 0.15) { t in tone(hz * (1 + t * 5), t) * expf(-t * 28) * 0.28 } }
        default: break
        }
    }
}
