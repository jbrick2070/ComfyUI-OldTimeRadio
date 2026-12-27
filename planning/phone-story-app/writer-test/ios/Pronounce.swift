// Turns English text into Kokoro's sound symbols: a word list first, then word endings,
// then joined words, then a guess from the spelling. No download beyond Kokoro's own list.
import Foundation

struct Pronounce {
    enum Source: String { case list, ending, joined, letters, guess }
    let british: Bool
    private let list: [String: String]

    /// `lexicon` holds one word per line, followed by its sounds with spaces between them. `extra` is our own list, banks/shared/say.json: names and old words, in American sounds.
    init(lexicon: String, british: Bool, extra: [String: String] = [:]) {
        self.british = british
        var list: [String: String] = [:]
        list.reserveCapacity(180_000)
        lexicon.enumerateLines { line, _ in
            guard let gap = line.firstIndex(of: " ") else { return }
            let word = String(line[..<gap])
            if list[word] == nil { list[word] = line[gap...].filter { $0 != " " } }
        }
        for (word, sounds) in extra { list[word] = british ? Self.inBritish(sounds) : sounds }
        self.list = list
    }

    private static let letterNames: [Character: String] = [
        "a": "ˈA", "b": "bˈi", "c": "sˈi", "d": "dˈi", "e": "ˈi", "f": "ˈɛf", "g": "ʤˈi", "h": "ˈAʧ", "i": "ˈI", "j": "ʤˈA",
        "k": "kˈA", "l": "ˈɛl", "m": "ˈɛm", "n": "ˈɛn", "o": "ˈO", "p": "pˈi", "q": "kjˈu", "r": "ˈɑɹ", "s": "ˈɛs", "t": "tˈi",
        "u": "jˈu", "v": "vˈi", "w": "dˈʌbᵊlju", "x": "ˈɛks", "y": "wˈI", "z": "zˈi"]

    /// The sounds for one word, and where they came from.
    func word(_ original: String) -> (sounds: String, source: Source) {
        let whole = original.lowercased().replacingOccurrences(of: "’", with: "'"), w = whole.trimmingCharacters(in: ["'"])
        if whole != w, original != original.uppercased(), let s = list[whole] { return (s, .list) }   // 'tis, and o' in "o' the clock"; a closing quote after I is not i'
        if let s = list[w] { return (s, .list) }
        if let s = ending(w) { return (s, .ending) }
        if w.hasSuffix("'s") { let stem = word(String(original.dropLast(2))); return (plusS(stem.sounds), stem.source) }
        if original.count <= 3, original.count > 1, original == original.uppercased(), original.allSatisfy(\.isLetter) {
            return (w.compactMap { Self.letterNames[$0] }.joined(), .letters)
        }
        if let s = joined(w) { return (s, .joined) }
        if w.count > 3, w.hasSuffix("es") { return (plusS(guess(String(w.dropLast()))), .guess) }   // Ives
        return (guess(w), .guess)
    }

    private func plusS(_ s: String) -> String {
        guard let last = s.last else { return s }
        return s + ("ptkfθ".contains(last) ? "s" : "szʃʒʧʤ".contains(last) ? (british ? "ɪz" : "ᵻz") : "z")
    }

    /// British voices drop the r of "dare", and say it again before a vowel: daring, darest.
    private func linked(_ s: String, _ stem: String) -> String { british && stem.hasSuffix("r") && !s.hasSuffix("ɹ") ? s + "ɹ" : s }

    /// Builds plurals, possessives, -ed and -ing from a word that is in the list.
    private func ending(_ w: String) -> String? {
        func known(_ stems: [String]) -> String? { stems.lazy.filter { $0.count > 1 }.compactMap { list[$0] }.first }
        let n = w.count
        func cut(_ k: Int, _ add: String = "") -> String { String(w.dropLast(k)) + add }
        if w.hasSuffix("s'"), let s = list[cut(1)] ?? ending(cut(1)) { return s }
        if w.hasSuffix("'s"), let s = list[cut(2)] ?? ending(cut(2)) { return plusS(s) }
        if n > 3, w.hasSuffix("s"), !w.hasSuffix("ss") {
            var stems = [cut(1)]
            if w.hasSuffix("ies") { stems.append(cut(3, "y")) } else if w.hasSuffix("es") { stems.append(cut(2)) }
            if let s = known(stems) { return plusS(s) }
        }
        let doubled = { (k: Int) -> [String] in
            let stem = Array(cut(k)); return stem.count > 2 && stem[stem.count - 1] == stem[stem.count - 2] ? [String(stem.dropLast())] : []
        }
        if n > 4, w.hasSuffix("ed") {
            let stems = [cut(1), cut(2)] + doubled(2) + (w.hasSuffix("ied") ? [cut(3, "y")] : [])
            if let s = known(stems), let last = s.last {
                if "td".contains(last) { return s + (british ? "ɪd" : "ᵻd") }
                return s + ("pkfθʃsʧ".contains(last) ? "t" : "d")
            }
        }
        if n > 5, w.hasSuffix("ing") {
            // "hoping" is hope, but "singing" is sing: one vowel then one consonant means a dropped e.
            let stem = Array(cut(3)), v = Set("aeiou")
            let dropped = stem.count > 2 && !v.contains(stem[stem.count - 1]) && v.contains(stem[stem.count - 2]) && !v.contains(stem[stem.count - 3])
            if let s = known(dropped ? [cut(3, "e"), cut(3)] : [cut(3)] + doubled(3) + [cut(3, "e")]) { return linked(s, cut(3)) + "ɪŋ" }
        }
        if n > 5, w.hasSuffix("ly"), let s = known([cut(2)]) { return s + "li" }
        // How Shakespeare's people talk: seem'd, fall'n, think'st, makest, singeth, shouldst, is't.
        if n > 3, w.hasSuffix("'d") || w.hasSuffix("'n") {
            let e = cut(2, "e" + w.suffix(1))
            return list[e] ?? ending(e)
        }
        for (tail, sounds) in [("'st", "st"), ("est", british ? "ɪst" : "əst"), ("eth", british ? "ɪθ" : "əθ")] where n > 4 && w.hasSuffix(tail) {
            let stem = Array(cut(3)), v = Set("aeiou")
            let dropped = stem.count > 1 && (v.contains(stem[stem.count - 1]) || (stem.count > 2 && !v.contains(stem[stem.count - 1]) && v.contains(stem[stem.count - 2]) && !v.contains(stem[stem.count - 3])))
            if let s = known(dropped ? [cut(3, "e"), cut(3)] : [cut(3)] + doubled(3) + [cut(3, "e")]) ?? ending(cut(3)) { return (sounds == "st" ? s : linked(s, cut(3))) + sounds }
        }
        if n > 5, w.hasSuffix("dst") || w.hasSuffix("tst"), let s = list[cut(2)] ?? ending(cut(2)) { return s + "st" }
        if w.hasSuffix("'t"), let s = list[cut(2)] { return (s.hasSuffix("z") ? s.dropLast() + "s" : s) + "t" }
        return nil
    }

    /// "Airshare" becomes "air" and "share".
    private func joined(_ w: String) -> String? {
        guard w.count >= 6 else { return nil }
        for k in 3...(w.count - 3) {
            let first = String(w.prefix(k)), second = String(w.dropFirst(k))
            if let a = list[first], let b = list[second] ?? ending(second) { return a + b.replacingOccurrences(of: "ˈ", with: "ˌ") }
        }
        return nil
    }

    private static let spelled: [(String, String)] = [
        ("tion", "ʃən"), ("sion", "ʒən"), ("igh", "I"), ("air", "ɛɹ"), ("tch", "ʧ"), ("sch", "sk"), ("dge", "ʤ"), ("eau", "O"),
        ("ch", "ʧ"), ("sh", "ʃ"), ("th", "θ"), ("ph", "f"), ("gh", "ɡ"), ("wh", "w"), ("wr", "ɹ"), ("kn", "n"), ("ck", "k"), ("ng", "ŋ"), ("qu", "kw"),
        ("ee", "i"), ("ea", "i"), ("oo", "u"), ("ou", "W"), ("ow", "O"), ("ai", "A"), ("ay", "A"), ("ei", "A"), ("ey", "i"), ("ie", "i"),
        ("oa", "O"), ("oi", "Y"), ("oy", "Y"), ("au", "ɔ"), ("aw", "ɔ"), ("ew", "u"), ("ue", "u"),
        ("ar", "ɑɹ"), ("er", "əɹ"), ("ir", "əɹ"), ("or", "ɔɹ"), ("ur", "əɹ"),
        ("bb", "b"), ("dd", "d"), ("ff", "f"), ("gg", "ɡ"), ("ll", "l"), ("mm", "m"), ("nn", "n"), ("pp", "p"), ("rr", "ɹ"), ("ss", "s"), ("tt", "t"), ("zz", "z"), ("cc", "k"),
        ("ce", "s"), ("ci", "sɪ"), ("cy", "si"), ("ge", "ʤ"),
        ("b", "b"), ("c", "k"), ("d", "d"), ("f", "f"), ("g", "ɡ"), ("h", "h"), ("j", "ʤ"), ("k", "k"), ("l", "l"), ("m", "m"), ("n", "n"),
        ("p", "p"), ("q", "k"), ("r", "ɹ"), ("s", "s"), ("t", "t"), ("v", "v"), ("w", "w"), ("x", "ks"), ("z", "z")]
    private static let short: [Character: String] = ["a": "æ", "e": "ɛ", "i": "ɪ", "o": "ɑ", "u": "ʌ", "y": "ɪ"]
    private static let long: [Character: String] = ["a": "A", "e": "i", "i": "I", "o": "O", "u": "u", "y": "I"]
    private static let last: [Character: String] = ["a": "ə", "i": "i", "o": "O", "u": "u", "y": "i"]
    private static let vowelSounds = Set("AIOQWYaæɑɒɔəɛɜɪiuʊʌɐᵻ")

    /// Turns the American symbols used by `guess` into the British ones.
    private static func inBritish(_ s: String) -> String {
        let c = Array(s)
        var out = ""
        for (i, ch) in c.enumerated() {
            let next = c[(i + 1)...].first { $0 != "ˈ" && $0 != "ˌ" }
            switch ch {
            case "O": out += "Q"
            case "æ": out += "a"
            case "ɑ" where next != "ɹ": out += "ɒ"
            case "ɑ", "ɔ", "i", "u": out += "\(ch)ː"
            case "ɛ" where next == "ɹ": out += "ɛː"
            case "ɹ" where i > 0 && !(next.map(vowelSounds.contains) ?? false): break   // "Clare" has no r at the end
            default: out.append(ch)
            }
        }
        return out
    }

    /// A reading from spelling alone, for names nobody has listed.
    private func guess(_ w: String) -> String {
        let c = Array(w.filter { $0.isLetter }.folding(options: .diacriticInsensitive, locale: nil))
        var parts: [String] = [], i = 0
        func isVowel(_ k: Int) -> Bool { k < c.count && "aeiouy".contains(c[k]) }
        while i < c.count {
            let ch = c[i], rest = String(c[i...])
            if ch == "e", i == c.count - 1, parts.contains(where: { Self.vowelSounds.contains($0.first!) }) { break }   // silent final e
            if ch == "y", i == 0 { parts.append("j"); i += 1; continue }
            // A vowel, one consonant, then another vowel usually makes the first one long.
            if let (spelling, sound) = Self.spelled.first(where: { rest.hasPrefix($0.0) && !($0.0.count == 2 && $0.0.hasSuffix("r") && isVowel(i + 2)) }) {
                parts.append(sound); i += spelling.count
            } else if let s = Self.short[ch] {
                if i == c.count - 1 { parts.append(Self.last[ch] ?? s) }
                else if ch == "a", i + 3 == c.count, !isVowel(i + 1), "aio".contains(c[i + 2]) { parts.append("ɑ") }   // Mara
                else if !isVowel(i + 1), isVowel(i + 2) { parts.append(Self.long[ch] ?? s) }
                else { parts.append(s) }
                i += 1
            } else { i += 1 }
        }
        // Stress the first vowel, or the one before a final open vowel in longer names.
        let vowels = parts.indices.filter { Self.vowelSounds.contains(parts[$0].first!) }
        guard !vowels.isEmpty else { return w.compactMap { Self.letterNames[$0] }.joined() }
        let stressed = vowels.count > 2 && vowels.last == parts.count - 1 ? vowels[vowels.count - 2] : vowels[0]
        parts[stressed] = "ˈ" + parts[stressed]
        return british ? Self.inBritish(parts.joined()) : parts.joined()
    }

    /// Writes out numbers the way people say them: years, times, money, decimals, "1st".
    static func sayNumbers(_ text: String) -> String {
        let formatter = NumberFormatter()
        formatter.numberStyle = .spellOut
        formatter.locale = Locale(identifier: "en_US")
        func say(_ digits: some StringProtocol) -> String {
            Int(String(digits).filter(\.isNumber)).flatMap { formatter.string(from: NSNumber(value: $0)) } ?? String(digits)
        }
        func ordinal(_ digits: some StringProtocol) -> String {
            let words = say(digits), cut = words.lastIndex { $0 == " " || $0 == "-" }.map(words.index(after:)) ?? words.startIndex
            let last = String(words[cut...])
            let odd = ["one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"]
            return String(words[..<cut]) + (odd[last] ?? (last.hasSuffix("y") ? String(last.dropLast()) + "ieth" : last + "th"))
        }
        // "$5 million" is five million dollars, "$1.50" is one dollar and fifty cents.
        var t = text.replacing(#/\$(\d[\d,]*(?:\.\d+)?) (hundred|thousand|million|billion|trillion)\b/#) { "\($0.output.1) \($0.output.2) dollars" }
        t = t.replacing(#/\$(\d[\d,]*(?:\.\d+)?)([kKmM])\b/#) { "\($0.output.1) \($0.output.2.lowercased() == "k" ? "thousand" : "million") dollars" }
        t = t.replacing(#/\$(\d[\d,]*\.(?:\d|\d{3,}))(?!\d)/#) { "\($0.output.1) dollars" }
        t = t.replacing(#/\$(\d[\d,]*)\.(\d\d)(?!\d)/#) { m in
            let (_, whole, part) = m.output
            let dollars = "\(whole) dollar\(whole == "1" ? "" : "s")", cents = "\(say(part)) cent\(part == "01" ? "" : "s")"
            return part == "00" ? dollars : whole == "0" ? cents : dollars + " and " + cents
        }
        t = t.replacing(#/\b(\d\d)?(\d)0s\b/#) { m in   // the 1980s, the 80s
            let century = m.output.1.map { say($0) + " " } ?? "", tens = say("\(m.output.2)0")
            if m.output.2 == "0" { return m.output.1 == "20" ? "two thousands" : century + "hundreds" }
            return century + (tens.hasSuffix("y") ? tens.dropLast() + "ies" : tens + "s")
        }
        t = t.replacing(#/\$(\d[\d,]*\d|\d)(?!\.?\d)/#) { "\($0.output.1) dollar\($0.output.1 == "1" ? "" : "s")" }
        t = t.replacing(#/\b(\d{1,2}):(\d)(\d)\b/#) { m in
            let (_, hour, tens, ones) = m.output
            let minutes = tens == "0" ? (ones == "0" ? "o'clock" : "oh " + say(ones)) : say("\(tens)\(ones)")
            return say(hour) + " " + minutes
        }
        t = t.replacing(#/\b(\d+)(?:st|nd|rd|th)\b/#) { ordinal($0.output.1) }
        t = t.replacing(#/(\d+)\.(\d+)/#) { m in say(m.output.1) + " point " + m.output.2.map { say(String($0)) }.joined(separator: " ") }
        t = t.replacing(#/\d{1,3}(?:,\d{3})+/#) { say($0.output) }
        t = t.replacing(#/\b1[1-9]\d\d\b/#) { m in   // a year, or said like one
            let first = say(m.output.prefix(2)), rest = m.output.suffix(2)
            return first + " " + (rest == "00" ? "hundred" : rest.hasPrefix("0") ? "oh " + say(rest.suffix(1)) : say(rest))
        }
        t = t.replacing(#/\b0\d+\b/#) { $0.output.map { $0 == "0" ? "oh" : say(String($0)) }.joined(separator: " ") }   // 007
        return t.replacing(#/\d+/#) { say($0.output) }
    }

    /// A whole line as sound symbols, keeping its punctuation. `report` hears about each word not in the list.
    func line(_ text: String, report: (String, String, Source) -> Void = { _, _, _ in }) -> String {
        var clean = Self.sayNumbers(text.replacingOccurrences(of: "’", with: "'"))
        clean = clean.replacing(#/(\w)-(\w)/#) { "\($0.output.1) \($0.output.2)" }
        for (from, to) in [("...", "…"), ("--", "—"), (" - ", "—"), ("–", "—"), ("&", " and "), ("%", " percent"), ("/", " ")] {
            clean = clean.replacingOccurrences(of: from, with: to)
        }
        clean = clean.replacing(#/(\p{Lu}\p{L}+ )St\./#) { "\($0.output.1)street" }   // Baker St., but St. Mary
        for (short, full) in ["Mr.": "mister", "Mrs.": "missus", "Ms.": "miz", "Dr.": "doctor", "St.": "saint"] {
            clean = clean.replacingOccurrences(of: short, with: full)
        }
        let pieces = clean.matches(of: #/[\p{L}']+|[;:,.!?—…"“”() ]/#).map { String($0.output) }
        var out = ""
        for (i, piece) in pieces.enumerated() {
            guard piece.contains(where: \.isLetter) else { if piece != "'" { out += piece }; continue }
            var (sounds, source) = word(piece)
            let next = pieces[(i + 1)...].first { $0 != " " }.flatMap { $0.contains(where: \.isLetter) ? word($0).sounds : nil }
            let beforeVowel = next?.first { $0 != "ˈ" && $0 != "ˌ" }.map(Self.vowelSounds.contains) ?? false
            switch piece.lowercased() {
            case "a" where piece == "a" || next != nil: sounds = "ɐ"   // but "Plan A."
            case "the": sounds = beforeVowel ? "ði" : "ðə"
            case "to" where next != nil: sounds = beforeVowel ? "tʊ" : "tə"
            default: break
            }
            if source != .list { report(piece, sounds, source) }
            out += sounds
        }
        return out.trimmingCharacters(in: .whitespaces)
    }
}

/// Cuts long writing into pieces short enough for Kokoro to say in one breath.
enum Reading {
    static func pieces(_ text: String, limit: Int = 220) -> [String] {
        var out: [String] = []
        text.enumerateSubstrings(in: text.startIndex..., options: .bySentences) { sentence, _, _, _ in
            var rest = (sentence ?? "").split(whereSeparator: \.isWhitespace).joined(separator: " ")
            // "Dr." is not the end of a sentence.
            if let last = out.last?.split(separator: " ").last, ["Dr.", "Mr.", "Mrs.", "Ms.", "St."].contains(String(last)) { rest = out.removeLast() + " " + rest }
            while rest.count > limit {
                let room = rest.prefix(limit)
                // After a comma if there is one in the second half, or else between words.
                let comma = room.indices.last { ",;:".contains(room[$0]) && rest[rest.index(after: $0)...].hasPrefix(" ") }   // not the one in 1,250
                    .flatMap { room.distance(from: room.startIndex, to: $0) > limit / 2 ? room.index(after: $0) : nil }
                let cut = comma ?? room.lastIndex(of: " ") ?? room.endIndex
                out.append(rest[..<cut].trimmingCharacters(in: .whitespaces))
                rest = rest[cut...].trimmingCharacters(in: .whitespaces)
            }
            if rest.contains(where: { $0.isLetter || $0.isNumber }) { out.append(rest) }
        }
        return out
    }
}
