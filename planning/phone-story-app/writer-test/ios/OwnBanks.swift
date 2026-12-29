// Banks people add themselves. Each is a folder in Documents/banks with the same files as one that comes with the app:
// bank.json, its row, and the data its source reads. They hold only data, and a broken one is left out by itself.
import Foundation

/// Something already written, opened again to be changed.
struct Pages: Identifiable, Sendable {
    let id = UUID(); let name: String, author: String, text: String, voices: [String: String], script: Bool
    init(name: String, author: String, text: String, voices: [String: String], script: Bool) { self.name = name; self.author = author; self.text = text; self.voices = voices; self.script = script }
    /// A finished show as a script of one's own. The announcer's lines between scenes come along.
    init(_ made: Script) { self.init(name: made.title, author: "", text: Script.text(made.scenes.map { ($0.place, $0.rows) }), voices: Dictionary(made.cast.map { ($0.name, $0.gender) }) { a, _ in a }, script: true) }
}

enum OwnBanks {
    static let folder = URL.documentsDirectory.appending(path: "banks")

    static func add(ideas: [String], name: String, in folder: URL = folder) throws -> String {
        guard !ideas.isEmpty else { throw Banks.Trouble(words: "Add at least one idea.") }
        try ([name] + ideas).forEach { try Safety.shared.check($0) }
        return try save(name, line: "Your own ideas.", icon: "lightbulb", source: "typed", writer: "drama", rules: "my_story", prompt: "Who is in it, and what goes wrong?", credit: "An original story from your idea, written by AI.",
                        ["ideas": JSONEncoder().encode(ideas.enumerated().map { StoryIdea(id: "\($0.offset + 1)", idea: $0.element) })], folder)
    }

    /// `items` is what the website just sent, which is also what the bank offers when there is no internet.
    static func add(feed address: String, name: String, items: [News], in folder: URL = folder) throws -> String {
        try Safety.shared.check(name)
        let items = items.filter(\.allowed)
        guard !items.isEmpty else { throw Banks.Trouble(words: "That address sent no news. Look for the website’s RSS link.") }
        return try save(name, line: "News from a site you added.", icon: "newspaper", source: "feed", writer: "drama", rules: "news", prompt: "", credit: "A made-up story, written by AI from a real headline. The announcer reads the real news at the end.",
                        ["feeds": JSONEncoder().encode(FeedList(shapes: [], feeds: [Feed(name: name, url: address)])), "saved": JSONEncoder().encode(items)], folder)
    }

    static func add(script: Story, in folder: URL = folder) throws -> String {
        try Safety.shared.check(script.words)
        return try save(script.title, line: "A script you wrote.", icon: "scroll", source: "library", writer: "verbatim", rules: nil, prompt: "", credit: script.author.isEmpty ? "Your own script, word for word." : "Written by \(script.author), word for word.",
                 ["stories": JSONEncoder().encode([script])], folder)
    }

    /// What someone wrote, back in the shape they can change: a script, or one idea on each line. nil for the news.
    @MainActor static func pages(_ bank: Bank) -> Pages? {
        switch bank.source {
        case .library: return (try? Banks.shared.stories(bank))?.first.map { story in Pages(name: story.title, author: story.author, text: Script.text(story.scenes.map { ($0.place, $0.rows) }), voices: Dictionary(story.cast.map { ($0.name, $0.gender) }) { a, _ in a }, script: true) }
        case .typed: return (try? Banks.shared.offers(bank)).map { Pages(name: bank.name, author: "", text: $0.map(\.title).joined(separator: "\n"), voices: [:], script: false) }
        default: return nil
        }
    }

    static func delete(_ id: String, in folder: URL = folder) throws { try FileManager.default.removeItem(at: folder.appending(path: id)) }

    private static func save(_ name: String, line: String, icon: String, source: String, writer: String, rules: String?, prompt: String, credit: String, _ files: [String: Data], _ folder: URL) throws -> String {
        let id = "own_" + UUID().uuidString.prefix(8).lowercased(), home = folder.appending(path: id)
        var row: [String: Any] = ["id": id, "name": name, "line": line, "icon": icon, "source": source, "writer": writer, "makes": ["radio", "video"], "prompt": prompt, "credit": credit]
        if let rules { row["rules"] = rules }
        do {
            try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
            for (file, data) in files { try data.write(to: home.appending(path: "\(file).json")) }
            try JSONSerialization.data(withJSONObject: row).write(to: home.appending(path: "bank.json"))   // last, so a half-made bank is never read
        } catch { try? FileManager.default.removeItem(at: home); throw error }
        return id
    }

    /// "example.com/feed" and "http://…" become an https address, or nil when it is not one.
    static func address(_ typed: String) -> String? {
        var text = typed.trimmingCharacters(in: .whitespacesAndNewlines)
        for start in ["https://", "http://", "feed://"] where text.lowercased().hasPrefix(start) { text = String(text.dropFirst(start.count)) }
        guard let url = URL(string: "https://" + text), let host = url.host(), host.contains("."), !host.hasSuffix(".") else { return nil }
        return url.absoluteString
    }

    static let mostSounds = 80    // each one takes about a second of the show
    static let mostWords = 1200   // about eight minutes; longer shows need more memory than some iPhones have

    /// "GUARD 1", "Mara (softly)": who a label names, or nil when it is not a name.
    private static func speaker(_ label: Substring) -> String? {
        let parts = label.replacingOccurrences(of: #"\s*(\([^)]*\)|\[[^\]]*\])"#, with: "", options: .regularExpression).split(separator: " ")
        guard (1...4).contains(parts.count), parts[0].first!.isUppercase, parts.allSatisfy({ $0.first!.isUppercase || $0.first!.isNumber }) else { return nil }
        let name = parts.joined(separator: " ")
        return name.count <= 30 ? name : nil
    }
    /// "finn: Hello". One small word and a colon at the start of a line is somebody speaking, not the last speech going on.
    private static func casual(_ line: String) -> String? {
        line.range(of: #"^\p{Ll}[\p{L}'’-]{1,19}:\s"#, options: .regularExpression).map { String(line[$0].prefix { $0 != ":" }).capitalized }
    }
    private static let headers: Set<String> = ["TITLE", "BY", "WRITTEN BY", "CAST", "CHARACTERS"]   // about the script, so nobody says them
    private static let notNames: Set<String> = ["Remember", "Listen", "Note", "Warning", "Look", "Wait", "Stop", "Yes", "No", "But", "And", "So", "Please", "Question", "Answer", "Well", "Then", "Now", "First", "Second", "Finally", "Promise me"]

    /// "ACT TWO", "THE END", "FADE OUT.": on the page, but nobody says them.
    private static func isMark(_ line: String) -> Bool {
        line.range(of: #"^((?i:act\s+(\d+|one|two|three|four|five|[ivx]+)|the end)|END OF [A-Z0-9 ]+|FADE (IN|OUT|TO BLACK)|CURTAIN)\W*$"#, options: .regularExpression) != nil
    }

    /// The place a scene heading gives ("" when it gives none), or nil when the line is not a heading.
    private static func heading(_ line: String) -> String? {
        for (rule, options) in [(#"^SCENE\b[^:]{0,6}:\s*"#, String.CompareOptions([.regularExpression, .caseInsensitive])), (#"^SCENE(\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten|[IVX]+))?\s*([.—–-]\s*|$)"#, [.regularExpression, .caseInsensitive])] {
            if let sign = line.range(of: rule, options: options) { return String(line[sign.upperBound...]) }
        }
        return line.range(of: #"^(INT|EXT)[./]"#, options: .regularExpression) != nil ? line : nil
    }

    /// Reads a script: NAME: words, [SOUND: what], and SCENE: where. A line with no name goes on with the one before.
    static func story(title: String, author: String, text: String) throws -> Story {
        try Safety.shared.check([title, author, text].joined(separator: "\n"))   // as it was written; what is left of it after reading is checked when it is added
        let lines = text.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty && !isMark($0) }
        func label(_ line: String) -> String? { line.firstIndex(of: ":").flatMap { speaker(line[..<$0]) } ?? casual(line) }
        let titled = lines.contains { label($0)?.uppercased() == "TITLE" }
        var scenes: [(place: String, rows: [ScriptRow])] = [], names: [String] = [], who = ""   // who: the last one named in this scene
        var listing = false, listed: Set<String> = []   // inside a list of who is in it, which ends at the first scene or when someone on it speaks
        for (n, raw) in lines.enumerated() {
            if let place = heading(raw) { scenes.append((place, [])); who = ""; listing = false; continue }
            if listing, listed.insert((label(raw) ?? speaker(raw[...]) ?? raw).uppercased()).inserted { continue }
            listing = false
            if names.isEmpty, ["CAST", "CHARACTERS"].contains(raw.uppercased().trimmingCharacters(in: CharacterSet(charactersIn: ": "))) { listing = lines[n...].contains { heading($0) != nil }; continue }
            if let about = label(raw), about.hasPrefix("NOTE") || names.isEmpty && (headers.contains(about.uppercased()) || titled && about.uppercased() == "AUTHOR") { continue }
            if let open = raw.lastIndex(of: "["), !raw[open...].contains("]") { throw Banks.Trouble(words: "“\(raw[open...].prefix(40))” starts with [ but never closes it. Add a ] after the sound.") }
            if scenes.isEmpty { scenes.append(("", [])) }
            let at = scenes.count - 1
            func sound(_ text: String) {
                let cue = text.replacingOccurrences(of: #"^SOUND\b\s*:?\s*"#, with: "", options: [.regularExpression, .caseInsensitive]).trimmingCharacters(in: .whitespaces)
                if !cue.isEmpty { scenes[at].rows.append(ScriptRow(speaker: "", text: cue)) }
            }
            func isSound(_ text: Substring) -> Bool { text.range(of: #"^\s*SOUND\b"#, options: [.regularExpression, .caseInsensitive]) != nil }
            var line = raw
            if line.uppercased().hasPrefix("SOUND:") { sound(line); continue }
            while line.hasPrefix("[") {
                let inside = line.dropFirst().prefix { $0 != "]" }, rest = String(line.dropFirst(inside.count + 2)).trimmingCharacters(in: .whitespaces)
                if rest.isEmpty || isSound(inside) { sound(String(inside)) }   // "[softly] MARA: words" is only how to say it
                line = rest
            }
            if line.isEmpty { continue }
            if let name = label(line), !notNames.contains(name) {   // anyone new shows up in the list of voices, where a mistake is easy to see
                who = name.uppercased(); line = line[line.index(after: line.firstIndex(of: ":")!)...].trimmingCharacters(in: .whitespaces)
                if who != Script.announcer, !names.contains(who) { names.append(who) }
            }
            guard !who.isEmpty else { throw Banks.Trouble(words: "Who says “\(line.prefix(40))”? Start the line with a name and a colon.") }
            while !line.isEmpty {   // a sound can come in the middle of a speech
                let open = line.firstIndex(of: "[") ?? line.endIndex
                let words = line[..<open].replacingOccurrences(of: #"^\s*\([^)]*\)|(?<=[.!?…]\s{0,2})\(\p{Ll}[^)]{0,40}\)"#, with: "", options: .regularExpression)   // "(sighs)" is how to say it
                for piece in Reading.pieces(words) { scenes[at].rows.append(ScriptRow(speaker: who, text: piece)) }
                let inside = line[open...].dropFirst().prefix { $0 != "]" }
                if isSound(inside) { sound(String(inside)) }
                line = String(line[open...].dropFirst(inside.count + 2))
            }
        }
        names.removeAll { name in !scenes.contains { $0.rows.contains { $0.speaker == name } } }
        let count = scenes.flatMap(\.rows).filter { !$0.speaker.isEmpty }.reduce(0) { $0 + $1.text.split(separator: " ").count }
        guard count > 0 else { throw Banks.Trouble(words: "There are no spoken lines yet. Write them as NAME: words.") }
        guard scenes.count <= Script.most else { throw Banks.Trouble(words: "A show can have four scenes. This has \(scenes.count).") }
        if let n = scenes.firstIndex(where: { !$0.rows.contains { !$0.speaker.isEmpty } }) { throw Banks.Trouble(words: "Nobody speaks in scene \(n + 1).") }
        guard count <= mostWords else { throw Banks.Trouble(words: "This is \(count) words. A show can have \(mostWords).") }
        let noises = scenes.flatMap(\.rows).filter(\.speaker.isEmpty).count
        guard noises <= mostSounds else { throw Banks.Trouble(words: "This has \(noises) sounds. A show can have \(mostSounds).") }
        return Story(id: "mine", title: title, author: author, year: "", logline: "", music: "", cast: names.map { CastMember(name: $0, gender: Casting.gender(name: $0), card: "") },
                     scenes: scenes.map { scene in
                         let place = scene.place.isEmpty ? "A quiet room" : scene.place
                         return Story.Scene(place: place, picture: "", object: "", bridge: "", text: scene.rows.filter { !$0.speaker.isEmpty }.map(\.text).joined(separator: " "), rows: scene.rows)
                     }, own: true)
    }
}
