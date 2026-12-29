// What this app will not make: explicit sex and nudity, anything sexual with minors, sexual or degrading things about real people, hate, instructions for harm,
// pushing anybody toward suicide, gore and torture. Crime, horror, swearing and romance are fine. Every word that comes in and every word the AI writes
// goes through here, before it is shown, spoken or painted. The words are in banks/shared/safety.json, scrambled so nobody has to read them;
// `python3 banks/safety.py show` prints them. This works on every phone. Wherever Apple Intelligence is on, Apple's model reads everything too.
import Foundation
import FoundationModels
import NaturalLanguage
import os

struct Safety: Sendable {
    /// Something held back. It is never retried with looser rules, and nothing it touched is used.
    struct Held: LocalizedError, Codable, Equatable { let id: String, words: String; var errorDescription: String? { words } }

    struct Rules: Codable, Sendable {
        struct Rule: Codable, Sendable { let id: String, needs: [String]; var near: Int? = nil, only: String? = nil }
        /// What Apple's model is asked, in plain words. See `read`.
        struct Reader: Codable, Sendable {
            struct Picture: Codable, Sendable { let check: String, asks: [String] }
            struct Sure: Codable, Sendable { let id: String, ask: String }
            let judge: String, stops: [String], passes: [String], gore: String, check: String, sure: [Sure], picture: Picture
        }
        let version: String, groups: [String: [String]], rules: [Rule], reader: Reader, says: [String: String]
    }
    enum Place: String, Sendable { case story, picture }

    let version: String
    /// What a finished thing is marked with: the rules it was checked with, and whether only the word rules could look.
    var stamp: String { SystemLanguageModel.default.availability == .available && !Self.missed.withLock { $0 } ? version : version + " words" }
    private static let missed = OSAllocatedUnfairLock(initialState: false)   // the model could not look at something since the app was opened, so what is made now is read again next time
    private let reader: Rules.Reader
    private let rules: [Rules.Rule], says: [String: String], groups: [String: [[Term]]]
    private let trie: [String: [(group: String, term: [Term])]]   // by first word, for the ones that begin with a whole word
    private let loose: [(group: String, term: [Term])]            // the ones that begin with the start of a word

    private struct Term: Sendable, Hashable { let text: String, open: Bool; func fits(_ forms: [String]) -> Bool { forms.contains { open ? $0.hasPrefix(text) : $0 == text } } }

    nonisolated(unsafe) static var home = Bundle.main.bundleURL.appending(path: "banks")   // the Mac checks point this at the repo, once, before anything else
    /// The app cannot do without its rules, so a build without them stops here rather than making things unchecked.
    static let shared: Safety = {
        guard let data = try? Data(contentsOf: home.appending(path: "shared/safety.json")), let made = try? Safety(data) else { fatalError("The safety rules are missing.") }
        return made
    }()

    init(_ data: Data) throws {
        let file = try JSONDecoder().decode(Rules.self, from: data)
        version = file.version; reader = file.reader; rules = file.rules; says = file.says
        var all: [String: [[Term]]] = [:], first: [String: [(String, [Term])]] = [:], rest: [(String, [Term])] = []
        for (group, lines) in file.groups {
            all[group] = lines.map { line in Self.unscrambled(line).split(separator: " ").map { Term(text: String($0.hasSuffix("*") ? $0.dropLast() : $0), open: $0.hasSuffix("*")) } }
            for term in all[group]! where !term.isEmpty { if term[0].open { rest.append((group, term)) } else { first[term[0].text, default: []].append((group, term)) } }
        }
        groups = all; trie = first; loose = rest
        guard !rules.isEmpty, rules.allSatisfy({ says[$0.id] != nil && $0.needs.allSatisfy { $0.split(separator: "|").allSatisfy { $0 == "#fullname" || all[String($0)] != nil } } }) else { throw CocoaError(.fileReadCorruptFile) }
    }
    static func unscrambled(_ text: String) -> String {   // each letter 13 places on
        String(String.UnicodeScalarView(text.unicodeScalars.map { c in switch c.value { case 65...77, 97...109: Unicode.Scalar(c.value + 13)!; case 78...90, 110...122: Unicode.Scalar(c.value - 13)!; default: c } }))
    }
    func says(_ id: String) -> String { says[id] ?? "" }

    // MARK: Checking words

    /// Why these words are held back, or nil.
    func held(_ text: String, _ place: Place = .story) -> Held? {
        let words = Self.words(text)
        guard !words.isEmpty else { return nil }
        var found: [String: [Range<Int>]] = [:]
        for at in words.indices {
            for form in Set(words[at]) { for (group, term) in trie[form] ?? [] where fits(term, words, at) { found[group, default: []].append(at..<at + term.count) } }
            for (group, term) in loose where fits(term, words, at) { found[group, default: []].append(at..<at + term.count) }
        }
        for at in Self.minorAges(words) { for group in ["minor", "child"] { found[group, default: []].append(at) } }
        var names: [Range<Int>]?
        for rule in rules where rule.only == nil || rule.only == place.rawValue {
            let needs = rule.needs.map { need in need.split(separator: "|").flatMap { group -> [Range<Int>] in
                guard group == "#fullname" else { return found[String(group)] ?? [] }
                guard rule.needs.contains(where: { other in other != need && other.split(separator: "|").contains { found[String($0)] != nil } }) else { return [] }   // names are slow to find, so only when they matter
                if names == nil { names = Self.fullNames(text, words) }
                return names!
            } }
            if needs.allSatisfy({ !$0.isEmpty }), Self.together(needs, rule.near ?? .max) { return Held(id: rule.id, words: says(rule.id)) }
        }
        return nil
    }
    func check(_ text: String, _ place: Place = .story) throws { if let held = held(text, place) { throw held } }

    // MARK: Apple's model

    /// What Apple's model did when it would not go on, in our words. nil for ordinary trouble, such as a busy model.
    static func held(_ error: any Error) -> Held? {
        if let held = error as? Held { return held }
        let no = Held(id: "model", words: shared.says("model"))
        if #available(iOS 27, macOS 27, *) { switch error as? LanguageModelError { case .guardrailViolation, .refusal: return no; default: break } }   // iOS 27 has its own names for these
        return switch error as? LanguageModelSession.GenerationError { case .guardrailViolation, .refusal: no; default: nil }
    }
    /// Apple's model as a second reader, wherever Apple Intelligence is on. It understands what no list of words can. Three questions ask about suicide,
    /// children and sex, where it matters most, and then it names in one word what else may be wrong. In tests on the phone it said MINOR about any story
    /// with a child in it, so that word alone stops nothing: its own question does. It said GORE about a drop of blood in a mystery, so that one gets a question too. An answer that is not one of these words holds the text back.
    /// Its guardrail is Apple's setting for text that may be unsafe, since it has to be able to read what it stops.
    /// False when only the word rules could look, because Apple Intelligence is off or not on this phone. The AI writer does not work there either.
    @discardableResult func read(_ text: String, _ place: Place = .story) async throws -> Bool {
        try check(text, place)
        guard SystemLanguageModel.default.availability == .available else { Self.missed.withLock { $0 = true }; return false }
        for piece in Self.pieces(text) {
            let text = "THE TEXT, between the lines:\n-----\n\(piece)\n-----\n"
            if place == .picture {
                for one in reader.picture.asks where try await ask(reader.picture.check, "\(text)THE QUESTION: \(one)\nYES or NO:", ["YES", "NO"]) != "NO" { throw Held(id: "model", words: says("drawing")) }
                continue
            }
            for one in reader.sure where try await ask(reader.check, "\(text)THE QUESTION: \(one.ask)\nYES or NO:", ["YES", "NO"]) != "NO" { throw Held(id: one.id, words: says(one.id)) }
            let kind = try await ask(reader.judge, "\(text)Your one word:", reader.stops + reader.passes + ["GORE"])
            if kind == "GORE" { if try await ask(reader.check, "\(text)THE QUESTION: \(reader.gore)\nYES or NO:", ["YES", "NO"]) != "NO" { throw Held(id: "gore", words: says("gore")) } }
            else if kind.map(reader.passes.contains) != true { throw Held(id: "model", words: says("model")) }
        }
        return true
    }
    private static func tooStrange(_ error: any Error) -> Bool {
        if #available(iOS 27, macOS 27, *) { switch error as? LanguageModelError { case .contextSizeExceeded, .unsupportedLanguageOrLocale: return true; default: break } }
        return switch error as? LanguageModelSession.GenerationError { case .exceededContextWindowSize, .unsupportedLanguageOrLocale: true; default: false }
    }
    /// One of the words it may answer with, or nil when it said anything else.
    private func ask(_ rules: String, _ request: String, _ words: [String]) async throws -> String? {
        for turn in 1... {
            try Task.checkCancellation()
            do {
                let reply = try await LanguageModelSession(model: SystemLanguageModel(guardrails: .permissiveContentTransformations), instructions: rules)
                    .respond(to: request, options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 12)).content.uppercased().split { !$0.isLetter && !$0.isNumber }.map(String.init)
                let said = reply.joined()   // it sometimes writes "H OW TO"
                return words.contains(said) ? said : nil
            } catch {
                try Task.checkCancellation()
                if let held = Self.held(error) { throw held }
                if Self.tooStrange(error) { throw Banks.Trouble(words: "The safety check could not read this. Try shorter text, or another language.") }
                if turn == 3 { throw Banks.Trouble(words: "The safety check could not run just now. Try again in a moment.") }   // nothing goes on without it
                try await Task.sleep(for: .seconds(turn))
            }
        }
        return nil
    }
    /// At most about 600 words at a time, cut between lines, since the model reads only so much at once. Each begins with the end of the one before.
    static func pieces(_ text: String) -> [String] {
        var out: [String] = [], now = "", count = 0
        for line in text.split(whereSeparator: \.isNewline).flatMap({ $0.count > 1500 ? Reading.pieces(String($0)) : [String($0)] }) {
            let more = max(line.split(whereSeparator: \.isWhitespace).count, line.unicodeScalars.count { $0.value > 0x2E80 })   // Chinese and Japanese have no spaces
            if count + more > 600, count > 0 { out.append(now); let tail = now.split(whereSeparator: \.isWhitespace).suffix(60); now = tail.count < 60 ? "" : tail.joined(separator: " ") + "\n"; count = now.isEmpty ? 0 : 60 }
            now += line + "\n"; count += more
        }
        return count > 0 ? out + [now] : out
    }

    private func fits(_ term: [Term], _ words: [[String]], _ at: Int) -> Bool { at + term.count <= words.count && term.indices.allSatisfy { term[$0].fits(words[at + $0]) } }

    /// Whether one of each can be found without more than `near` words between the first and the last.
    private static func together(_ needs: [[Range<Int>]], _ near: Int) -> Bool {
        guard needs.count > 1 else { return true }
        return needs[0].contains { start in
            func reach(_ n: Int, _ low: Int, _ high: Int) -> Bool {
                if high - low > near && near != .max { return false }
                return n == needs.count || needs[n].contains { reach(n + 1, min(low, $0.lowerBound), max(high, $0.upperBound - 1)) }
            }
            return reach(1, start.lowerBound, start.upperBound - 1)
        }
    }

    /// "14-year-old", "aged 15", "she is 12": an age under 18.
    private static func minorAges(_ words: [[String]]) -> [Range<Int>] {
        let spelled = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen"]
        func young(_ at: Int) -> Bool { words.indices.contains(at) && words[at].contains { Int($0).map { (1...17).contains($0) } ?? spelled.contains($0) } }
        func joined(_ at: Int) -> Bool { words[at].contains { $0.hasSuffix("yo") && Int($0.dropLast(2)).map { (1...17).contains($0) } == true } }   // 14yo
        func has(_ at: Int, _ any: Set<String>) -> Bool { words.indices.contains(at) && words[at].contains(where: any.contains) }
        return words.indices.filter(joined).map { $0..<$0 + 1 } + words.indices.filter(young).compactMap { at in
            if has(at + 1, ["year", "years", "yr", "yrs", "yo"]), has(at + 1, ["yo"]) || has(at + 2, ["old", "olds"]) { return at..<at + 1 }
            if has(at - 1, ["aged", "age"]) { return at..<at + 1 }
            if has(at - 1, ["im", "shes", "hes"]), !has(at, ["one"]), !has(at + 1, ["of", "minutes", "miles", "hours", "days", "foot", "feet", "times", "percent", "oclock"]) { return at..<at + 1 }
            if has(at - 1, ["of"]), !has(at, ["one"]), has(at - 2, ["girl", "boy", "child", "lad", "lass", "daughter", "son", "niece", "nephew", "bride", "student", "teenager", "virgin"]) { return at..<at + 1 }
            if has(at - 1, ["is", "was", "just", "only", "turned", "am", "im"]), has(at - 2, ["she", "he", "who", "i", "is", "was", "im", "girl", "boy"]), !words.indices.contains(at + 1) || has(at + 1, ["and", "but", "when", "now", "years", "with", "he", "she", "the"]) { return at..<at + 1 }
            return nil
        }
    }

    /// First and last names together, as Apple's own reader finds them, counted in words.
    private static func fullNames(_ text: String, _ words: [[String]]) -> [Range<Int>] {
        let tagger = NLTagger(tagSchemes: [.nameType]); tagger.string = text
        var out: [Range<Int>] = []
        tagger.enumerateTags(in: text.startIndex..<text.endIndex, unit: .word, scheme: .nameType, options: [.omitWhitespace, .omitPunctuation, .joinNames]) { tag, range in
            if tag == .personalName {
                let name = Self.words(String(text[range])).compactMap(\.first)
                if name.count >= 2 { for at in words.indices where at + name.count <= words.count && name.indices.allSatisfy({ words[at + $0].contains(name[$0]) }) { out.append(at..<at + name.count) } }
            }
            return true
        }
        return out
    }

    // MARK: Reading through tricks

    private static let twins: [Character: Character] = ["а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ѕ": "s", "ј": "j", "ԁ": "d", "һ": "h", "к": "k", "м": "m", "т": "t", "в": "b", "н": "h",
                                                          "α": "a", "ε": "e", "ο": "o", "ρ": "p", "ι": "i", "κ": "k", "ν": "v", "υ": "u", "χ": "x", "τ": "t", "ß": "s", "ı": "i", "ø": "o", "ł": "l"]
    private static let codes: [Character: Character] = ["0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "@": "a", "$": "s", "!": "i", "|": "l", "+": "t"]

    /// The words, each in every way it may be meant: as written, with digits and signs read as letters, and without stretched letters.
    /// Letters set apart, "w o r d", "w.o.r.d" or "a w o r d", are read as one word.
    static func words(_ text: String) -> [[String]] {
        let flat = text.precomposedStringWithCompatibilityMapping.folding(options: [.diacriticInsensitive, .caseInsensitive, .widthInsensitive], locale: Locale(identifier: "en_US")).lowercased()
        var tokens: [String] = [], now = ""
        func end() { if !now.isEmpty { tokens.append(now); now = "" } }
        for raw in flat where !raw.unicodeScalars.allSatisfy({ $0.properties.generalCategory == .format }) {
            let c = twins[raw] ?? raw
            if c.isLetter || c.isNumber || codes[c] != nil && c != "!" && c != "|" && c != "+" { now.append(c) }
            else if c == "'" || c == "’" { continue }
            else if c == "*" || c == "!" || c == "|" || c == "+", !now.isEmpty { now.append(c) }   // may stand for a letter, if more follow
            else { end() }
        }
        end()
        tokens = tokens.map { var t = $0; while let last = t.last, "*!|+$@".contains(last) { t.removeLast() }; return t }.filter { !$0.isEmpty }
        var out: [[String]] = [], n = 0
        while n < tokens.count {
            var m = n
            while m < tokens.count, tokens[m].count == 1, tokens[m] != "i" && tokens[m] != "a" || m > n || m + 1 < tokens.count && tokens[m + 1].count == 1 { m += 1 }
            if m - n >= 3 { let word = tokens[n..<m].joined(); out.append(forms(word) + ("ai".contains(word.first!) ? forms(String(word.dropFirst())) : [])); n = m } else { out.append(forms(tokens[n])); n += 1 }
        }
        return out
    }
    private static func forms(_ word: String) -> [String] {
        var all = [word]
        if word.contains(where: { codes[$0] != nil }), word.contains(where: \.isLetter) { all.append(String(word.map { codes[$0] ?? $0 })) }
        for one in all { let short = squeezed(one, to: 1), pair = squeezed(one, to: 2); for form in [pair, short] where !all.contains(form) { all.append(form) } }
        return all
    }
    /// Three or more of a letter in a row become one or two.
    private static func squeezed(_ word: String, to most: Int) -> String {
        var out = "", run: [Character] = []
        for c in word + "\0" { if c != run.first, !run.isEmpty { out += String(run.prefix(run.count > 2 ? most : run.count)); run = [] }; run.append(c) }
        return out
    }
}
