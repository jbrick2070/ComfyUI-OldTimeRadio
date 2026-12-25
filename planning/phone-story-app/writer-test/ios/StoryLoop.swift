// The story back-and-forth: plan, write three acts, check each one in code.
// The order comes from OTR's my_story lane; see planning/phone-story-app/STORY_LOOP.md.
import Foundation

struct CastMember: Codable { let name: String; let gender: String; let card: String }
struct ActPlan: Codable { var place = ""; var change = ""; var end = "" }
struct StoryPlan: Codable {
    var title = "", logline = "", secret = "", proof = "", ending = ""
    var cast: [CastMember] = []
    var acts: [ActPlan] = []
}
struct ScriptRow: Codable, Equatable { let speaker: String; let text: String }   // speaker "" is a sound cue
struct LoopResult: Codable {
    let id: String; let run: Int; let seconds: Double; let calls: Int
    let plan: StoryPlan?; let rows: [ScriptRow]; let notes: [String]; let error: String?
    let raw: [String]
}

enum StoryText {
    static let planRules = """
    You are a radio dramatist. Turn the listener's idea into the plan for a short radio drama in three acts.
    Keep their people, their names, and what they said happens. Everything they left open is yours to decide.
    Every line is a fact about this story. Add no one they did not ask for.
    Reply with exactly these labels, one per line, and nothing else:
    TITLE: a short title
    LOGLINE: one sentence that does not give away the ending
    PERSON 1: name | male, female or voice | who they are and what they want
    PERSON 2: name | male, female or voice | who they are and what they want
    PERSON 3: the same form, if the idea has a third person or a voice
    SECRET: what one person is hiding, and from whom
    CLUE: the small object or fact that later gives the secret away, named briefly without quotation marks
    ACT 1 PLACE: where it happens
    ACT 1 EVENT: the one thing that happens
    ACT 1 LAST MOMENT: what someone does or learns as it ends
    ACT 2 PLACE: where it happens
    ACT 2 EVENT: the one thing that happens
    ACT 2 LAST MOMENT: what someone does or learns as it ends
    ACT 3 PLACE: where it happens
    ACT 3 EVENT: how the secret comes out
    ENDING: who makes the final choice and exactly what they do
    """

    static let actRules = """
    You write one act of a radio drama as spoken dialogue.
    Write every line as NAME: words. Use only the cast names you are given.
    Only what is spoken out loud. No narration, no stage directions, nothing in parentheses.
    A sound the listener must hear goes on its own line as [SOUND: what it is]. Use one or two.
    Everything the audience needs must be carried in what people say.
    Every line tells the listener something new: a fact, a decision, a refusal or a question.
    Each line is one or two whole sentences, 8 to 20 words, the way people really talk.
    Never begin a line by repeating the other person's last word.
    No riddles, no slogans, no dashes. Even a frightened person speaks in whole sentences.
    Each person sounds different. Something happens that changes what they want.
    Continue from what has happened and do not repeat it.
    """

    /// Voices need "female", "male" or "" for a character with neither.
    static func gender(_ text: String) -> String {
        let words = text.lowercased().split { !$0.isLetter }
        return words.contains("female") ? "female" : words.contains("male") ? "male" : ""
    }

    static func parsePlan(_ raw: String) -> StoryPlan {
        var plan = StoryPlan()
        for line in raw.split(whereSeparator: \.isNewline) {
            let clean = line.replacingOccurrences(of: "*", with: "")
                .trimmingCharacters(in: CharacterSet(charactersIn: " -#\t"))
            guard let colon = clean.firstIndex(of: ":") else { continue }
            let label = clean[..<colon].trimmingCharacters(in: .whitespaces).uppercased()
            let value = clean[clean.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            let parts = value.split(separator: "|").map { $0.trimmingCharacters(in: .whitespaces) }
            switch label {
            case "TITLE": plan.title = value
            case "LOGLINE": plan.logline = value
            case "SECRET": plan.secret = value
            case "CLUE", "PROOF": plan.proof = value.filter { !"\"\u{201C}\u{201D}".contains($0) }
            case "ENDING": plan.ending = value
            case "PERSON 1", "PERSON 2", "PERSON 3", "PERSON 4":
                guard parts.count >= 2 else { continue }
                plan.cast.append(CastMember(name: parts[0].uppercased(), gender: gender(parts[1]).isEmpty ? gender(parts.dropFirst(2).joined(separator: " ")) : gender(parts[1]),
                                            card: parts.dropFirst(2).joined(separator: ", ")))
            case _ where label.hasPrefix("ACT "):
                let words = label.split(separator: " ")
                guard words.count > 1, let n = Int(words[1]), (1...3).contains(n), !value.isEmpty else { continue }
                while plan.acts.count < n { plan.acts.append(ActPlan()) }
                if label.hasSuffix("PLACE") { plan.acts[n - 1].place = value }
                else if label.hasSuffix("LAST MOMENT") { plan.acts[n - 1].end = value }
                else { plan.acts[n - 1].change = value }
            default: continue
            }
        }
        return plan
    }

    /// People the listener typed in capitals. Each of them has to be in the cast.
    static func namesIn(_ idea: String) -> [String] {
        guard idea.contains(where: \.isLowercase) else { return [] }   // typed all in capitals: they mark nobody
        // Capitals can also be stress, or the show's own announcer.
        let notPeople: Set<String> = ["THE", "NOT", "NEVER", "MUST", "AND", "BUT", "ONLY", "VERY", "ALL", "BOTH", "WHO", "WHY", "SHE", "HER", "HIS", "HIM", "YOU", "THEY", "DOES", "WILL", "REALLY", "NOBODY", "NARRATOR", "ANNOUNCER"]
        var found: [String] = []
        for word in idea.split(whereSeparator: { !$0.isLetter && $0 != "'" }).map(String.init)
        where word.count > 2 && word == word.uppercased() && !notPeople.contains(word) && !found.contains(word) { found.append(word) }
        return found
    }

    /// Puts back anyone the plan forgot, so their lines are not thrown away later.
    static func addMissing(_ plan: inout StoryPlan, from idea: String) -> [String] {
        let named = namesIn(idea)
        let isIn = { (name: String, member: String) in member.split(separator: " ").contains { $0 == name } }
        let missing = named.filter { name in
            if plan.cast.contains(where: { isIn(name, $0.name) }) { return false }
            guard let near = castName(name, plan.cast.map(\.name)) else { return true }
            return named.contains { isIn($0, near) }
        }.prefix(max(0, 4 - plan.cast.count))   // four voices at most; capitals can also be initials
        for name in missing {
            let about = idea.split(separator: ".").first { $0.contains(name) }.map { $0.trimmingCharacters(in: .whitespaces) } ?? ""
            plan.cast.append(CastMember(name: name, gender: "", card: about))
        }
        return Array(missing)
    }

    static func planFault(_ plan: StoryPlan) -> String? {
        let names = plan.cast.map(\.name)
        if plan.acts.count != 3 || plan.acts.contains(where: { $0.change.isEmpty }) { return "Each of the three acts needs an EVENT line." }
        if plan.acts[0].end.isEmpty || plan.acts[1].end.isEmpty { return "Acts 1 and 2 each need a LAST MOMENT line." }
        if !(2...4).contains(names.count) { return "There must be two to four PERSON lines, one person on each, as: PERSON 1: name | male or female | who they are." }
        if Set(names).count != names.count { return "Two PERSON lines share a name." }
        if names.contains(where: { $0.contains("ANNOUNCER") || $0.contains("NARRATOR") }) { return "Leave the announcer and narrator out of the cast." }
        if plan.title.isEmpty || plan.logline.isEmpty || plan.ending.isEmpty { return "TITLE, LOGLINE and ENDING must all be filled in." }
        return nil
    }

    /// The show's four writing calls. The last act is two, so its ending is asked for by itself.
    static let parts: [(name: String, act: Int, lines: Int, least: Int)] = [
        ("act 1", 0, 12, 5), ("act 2", 1, 12, 5), ("act 3", 2, 8, 4), ("ending", 2, 7, 4)]

    /// A line that is only stammering: one word three times running, or a word or two said over and over.
    static func isStammer(_ line: String) -> Bool {
        let words = wordsSaid(line)
        if Set(words).isSubset(of: ["no", "yes", "go", "wait", "stop", "please", "help", "run"]) { return false }   // people do say "No, no."
        return longestRun(words) >= 3 || (words.count >= 2 && Set(words).count * 2 <= words.count && Set(words).count <= 2)
    }

    static func wordsSaid(_ line: String) -> [String] {
        let said = line.firstIndex(of: ":").map { line[line.index(after: $0)...] } ?? line[...]
        return said.lowercased().replacingOccurrences(of: "\u{2019}", with: "'").split { !$0.isLetter && !$0.isNumber && $0 != "'" }.map(String.init)
    }

    static func longestRun(_ words: [String]) -> Int {
        var best = 0, run = 0
        for (i, word) in words.enumerated() { run = i > 0 && words[i - 1] == word ? run + 1 : 1; best = max(best, run) }
        return best
    }

    /// Where a reply got stuck, as the text before it, or nil if it did not. Reads the raw reply,
    /// because later steps drop repeated lines. A little hesitation is fine; three such lines are not.
    static func beforeStutter(_ raw: String) -> String? {
        let lines = raw.split(whereSeparator: \.isNewline).map(String.init)
        var stammers: [Int] = [], seen: [String: [Int]] = [:]
        for (i, line) in lines.enumerated() where !line.trimmingCharacters(in: .whitespaces).hasPrefix("[") {
            let words = wordsSaid(line)
            if words.isEmpty { continue }
            if longestRun(words) >= 6 { return lines[..<(stammers.first ?? i)].joined(separator: "\n") }
            if isStammer(line) { stammers.append(i) }
            if stammers.count == 3 { return lines[..<stammers[0]].joined(separator: "\n") }
            if words.count < 3 { continue }   // "Yes." three times is an ordinary answer
            let same = (seen[line] ?? []) + [i]
            seen[line] = same
            if same.count == 3 { return lines[..<same[1]].joined(separator: "\n") }
        }
        return nil
    }

    /// Where a reply should stop: after `limit` spoken lines, or where it shrinks to scraps.
    /// The writer ignores a length asked for in words, and gets worse the longer it runs.
    static func enough(_ raw: String, limit: Int) -> String? {
        var lines = raw.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map(String.init)
        lines.removeLast()   // still being written
        var spoken = 0, scraps: [Int] = []
        for (i, line) in lines.enumerated() {
            let words = wordsSaid(line)
            if words.isEmpty || !line.contains(":") || line.trimmingCharacters(in: .whitespaces).hasPrefix("[") { continue }
            spoken += 1
            scraps = words.count <= 3 ? scraps + [i] : []
            if scraps.count >= 3 && spoken > 6 { return lines[..<scraps[0]].joined(separator: "\n") }
            if spoken == limit { return lines[...i].joined(separator: "\n") }
        }
        return nil
    }

    /// Takes out "A letter?" when the line before just said "a letter", and joins what is left.
    static func withoutParroting(_ rows: [ScriptRow], after last: ScriptRow?) -> [ScriptRow] {
        let plain = { (text: String) in
            Set(wordsSaid("x:" + text).map { $0.hasSuffix("'s") ? String($0.dropLast(2)) : $0 }).subtracting(["a", "an", "the"])
        }
        var out: [ScriptRow] = [], before = last?.text ?? ""
        for row in rows {
            var text = row.text
            if !row.speaker.isEmpty {
                if let mark = text.firstIndex(of: "?") {
                    let asked = plain(String(text[..<mark]))
                    let real: Set<String> = ["i", "you", "he", "she", "it", "we", "they", "who", "what", "why", "where", "when", "how"]   // "Were you?" is a question
                    if !asked.isEmpty, asked.isDisjoint(with: real), asked.count <= 3, !text[..<mark].contains("."), asked.isSubset(of: plain(before)) {
                        text = text[text.index(after: mark)...].trimmingCharacters(in: .whitespaces)
                    }
                }
                before = row.text
                if text.isEmpty { continue }
            }
            if let end = out.last, !end.speaker.isEmpty, end.speaker == row.speaker {
                out[out.count - 1] = ScriptRow(speaker: end.speaker, text: end.text + " " + text)
            } else { out.append(ScriptRow(speaker: row.speaker, text: text)) }
        }
        return out
    }

    /// Who the ending names first: the one who chooses.
    static func chooser(_ plan: StoryPlan) -> String {
        for word in plan.ending.uppercased().split(whereSeparator: { !$0.isLetter && $0 != "'" }).map(String.init) {
            if let name = plan.cast.first(where: { $0.name.split(separator: " ").contains { $0 == word && $0 != "THE" } })?.name { return name }
        }
        return plan.cast[0].name
    }

    static let stutterFault = "The act got stuck repeating itself."

    /// How many lines mostly reuse the words of the few lines before them.
    static func echoes(_ rows: [ScriptRow]) -> Int {
        let small: Set<String> = ["the", "and", "you", "that", "this", "was", "are", "not", "but", "for", "with", "have", "what", "its", "it's", "your", "they", "were", "from", "just"]
        let lines = rows.filter { !$0.speaker.isEmpty }.map { row in
            Set(row.text.lowercased().split { !$0.isLetter && $0 != "'" && $0 != "\u{2019}" }.map(String.init).filter { $0.count > 2 && !small.contains($0) })
        }
        return lines.indices.filter { i in
            guard lines[i].count > 1 else { return false }
            let before = lines[max(0, i - 4)..<i].reduce(into: Set<String>()) { $0.formUnion($1) }
            return Double(lines[i].intersection(before).count) / Double(lines[i].count) >= 0.6
        }.count
    }

    /// Drops spoken lines the play has already used, word for word.
    static func newRows(_ act: [ScriptRow], after rows: [ScriptRow]) -> [ScriptRow] {
        let key = { (row: ScriptRow) in row.speaker + "|" + row.text.lowercased() }
        var seen = Set(rows.filter { !$0.speaker.isEmpty }.map(key))
        return act.filter { $0.speaker.isEmpty || seen.insert(key($0)).inserted }
    }

    /// The cast name a label means, or nil. Accepts "DETECTIVE ROSE" for "ROSE" and one-letter slips.
    static func castName(_ label: String, _ names: [String]) -> String? {
        let key = label.uppercased().trimmingCharacters(in: .whitespaces)
        if names.contains(key) { return key }
        let words = Set(key.split(separator: " "))
        let titles: Set<Substring> = ["MR", "MR.", "MRS", "MRS.", "MS", "MS.", "DR", "DR.", "DETECTIVE", "CAPTAIN", "ENGINEER"]
        let hits = names.filter { name in
            let all = Set(name.split(separator: " ")).subtracting(["THE"]), own = all.subtracting(titles)
            return !words.isDisjoint(with: own.isEmpty ? all : own)
        }
        if hits.count == 1 { return hits[0] }
        let titled = names.filter { !words.isEmpty && words.isSubset(of: Set($0.split(separator: " "))) }   // "CAPTAIN" for "CAPTAIN IVES"
        if titled.count == 1 { return titled[0] }
        let near = names.filter { distance($0, key) == 1 && $0.count > 2 && $0.first == key.first }
        return near.count == 1 ? near[0] : nil
    }

    static func distance(_ a: String, _ b: String) -> Int {
        let a = Array(a), b = Array(b)
        var row = Array(0...b.count)
        for i in 0..<a.count {
            var last = row[0]; row[0] = i + 1
            for j in 0..<b.count {
                let old = row[j + 1]
                row[j + 1] = min(old + 1, row[j] + 1, last + (a[i] == b[j] ? 0 : 1))
                last = old
            }
        }
        return row[b.count]
    }

    /// Removes quotation marks only when one pair wraps the whole line.
    static func unquoted(_ text: String) -> String {
        let marks: Set<Character> = ["\"", "\u{201C}", "\u{201D}"]
        guard text.count > 1, let a = text.first, let b = text.last, marks.contains(a), marks.contains(b) else { return text }
        let inside = String(text.dropFirst().dropLast())
        return inside.contains(where: marks.contains) ? text : inside.trimmingCharacters(in: .whitespaces)
    }

    /// Script rows from a reply, plus speaker labels nobody in the cast owns.
    static func cleanAct(_ raw: String, _ names: [String]) -> (rows: [ScriptRow], strangers: [String]) {
        var rows: [ScriptRow] = [], strangers: [String] = []
        for line in raw.split(whereSeparator: \.isNewline) {
            var text = line.replacingOccurrences(of: "*", with: "").trimmingCharacters(in: .whitespaces)
            if text.uppercased().hasPrefix("[SOUND"), let close = text.firstIndex(of: "]"),
               let colon = text[close...].firstIndex(of: ":"), castName(String(text[text.index(after: close)..<colon]), names) != nil {
                let cue = String(text[..<close].dropFirst())
                    .replacingOccurrences(of: #"^SOUND\s*:?\s*(OF\s+)?"#, with: "", options: [.regularExpression, .caseInsensitive])
                    .trimmingCharacters(in: .whitespaces)
                if !cue.isEmpty { rows.append(ScriptRow(speaker: "", text: cue)) }
                text = text[text.index(after: close)...].trimmingCharacters(in: .whitespaces)
            }
            if text.hasPrefix("["), !text.uppercased().hasPrefix("[SOUND"), let close = text.firstIndex(of: "]") {
                let rest = text[text.index(after: close)...].trimmingCharacters(in: .whitespaces)
                if let colon = rest.firstIndex(of: ":"), castName(String(rest[..<colon]), names) != nil {
                    text = rest   // "[softly] FINN: words" is a normal line
                } else if let first = rest.first, !first.isLowercase, !rest.contains(":"), let last = rows.last, !last.speaker.isEmpty {
                    rows[rows.count - 1] = ScriptRow(speaker: last.speaker, text: last.text + " " + rest)
                    continue
                }
            }
            if text.hasPrefix("[") {
                let cue = String(text.prefix { $0 != "]" }).trimmingCharacters(in: CharacterSet(charactersIn: "[ "))
                    .replacingOccurrences(of: #"^SOUND\s*:?\s*(OF\s+)?"#, with: "", options: [.regularExpression, .caseInsensitive])
                if !cue.isEmpty { rows.append(ScriptRow(speaker: "", text: cue)) }
                continue
            }
            guard let colon = text.firstIndex(of: ":") else { continue }
            let label = String(text[..<colon]).replacingOccurrences(of: #"\s*\(.*?\)"#, with: "", options: .regularExpression)
            if label.count > 30 { continue }
            var words = String(text[text.index(after: colon)...])
            for pattern in [#"\([^)]*\)"#, #"\[[^\]]*\]"#] {
                words = words.replacingOccurrences(of: pattern, with: " ", options: .regularExpression)
            }
            words = words.replacingOccurrences(of: #"\s*[\u2014\u2013]\s*$"#, with: "...", options: .regularExpression)
            words = words.replacingOccurrences(of: #"\s*[\u2014\u2013]\s*"#, with: ", ", options: .regularExpression)
                .replacingOccurrences(of: #"([.?!]),"#, with: "$1", options: .regularExpression)
            words = words.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespaces)
            words = unquoted(words)
            guard let name = castName(label, names) else {
                if !label.uppercased().hasPrefix("ACT") && !label.uppercased().hasPrefix("SOUND") { strangers.append(label) }
                continue
            }
            if words.isEmpty { continue }
            if let previous = rows.last, previous.speaker == name {
                rows[rows.count - 1] = ScriptRow(speaker: name, text: previous.text + " " + words)
            } else { rows.append(ScriptRow(speaker: name, text: words)) }
        }
        return (rows, strangers)
    }

    static func actFault(_ rows: [ScriptRow], _ strangers: [String], names: [String], unheard: [String], least: Int = 5) -> String? {
        let spoken = rows.filter { !$0.speaker.isEmpty }
        let said = spoken.reduce(0) { $0 + wordsSaid("x:" + $1.text).count }   // joined lines are long, not few
        if spoken.count < 3 || (spoken.count < least && said < least * 10) {
            if let name = strangers.first { return "\(name) is not in the cast. Use only: \(names.joined(separator: ", "))." }
            return "That was too short. Write new spoken lines as NAME: words."
        }
        if echoes(rows) * 3 > spoken.count { return "People repeat each other's words and go in circles. Every line must add a new fact, question or decision." }
        let missing = unheard.filter { name in !spoken.contains { $0.speaker == name } }
        if !missing.isEmpty { return "\(missing.joined(separator: " and ")) must speak in this act." }
        return nil
    }

    static func actPrompt(_ plan: StoryPlan, part: Int, previous: [ScriptRow], unheard: [String], calm: Bool = false) -> String {
        let n = parts[part].act, act = plan.acts[n]
        let cast = plan.cast.map { "- \($0.name) (\($0.gender.isEmpty ? "voice" : $0.gender)): \($0.card)" }.joined(separator: "\n")
        var out = "THE STORY: \(plan.logline)\n"
        if n > 0 { out += "THE SECRET: \(plan.secret)\n" }   // act 1 would give it away
        out += "CAST:\n\(cast)\n\n"
        if n > 0 {
            out += "WHAT HAS HAPPENED:\n"
            for done in plan.acts[..<n] { out += "- \(done.change). \(done.end)\n" }
            if part == 3 { out += "- \(act.change). The truth is out.\n" }
            if !calm || part == 3 {
                let last = previous.filter { !$0.speaker.isEmpty }.suffix(3).map { "\($0.speaker): \($0.text)" }.joined(separator: "\n")
                out += "THE LAST LINES WERE:\n\(last)\n"
            }
            out += "\n"
        }
        switch part {
        case 0: out += "WRITE ACT 1 OF 3.\nWHERE: \(act.place)\nWHAT CHANGES: \(act.change)\nIT ENDS: \(act.end)\nSomeone mentions this in passing, in their own words, and nobody explains it: \(plan.proof)\n"
        case 1: out += "WRITE ACT 2 OF 3.\nWHERE: \(act.place)\nWHAT CHANGES: \(act.change)\nIT ENDS: \(act.end)\nThe story is not over yet. Nobody makes the final choice in this act.\n"
        case 2: out += "WRITE THE FIRST HALF OF ACT 3.\nWHERE: \(act.place)\nWHAT CHANGES: \(act.change)\nSomeone brings up the clue in their own words: \(plan.proof)\nThe person hiding the secret denies it, then admits the truth out loud.\nNobody makes the final choice yet.\n"
        default:
            let who = chooser(plan)
            out += "WRITE THE END OF THE PLAY.\nWHERE: \(act.place)\nNOW THIS HAPPENS: \(plan.ending)\n\(who) says what they are doing as they do it. The others try to stop it. \(who) speaks the final line.\n"
        }
        if (part == 1 || part == 2) && !unheard.isEmpty { out += "NOT HEARD YET, MUST SPEAK HERE: \(unheard.joined(separator: ", "))\n" }
        out += "Write \(parts[part].lines) lines.\n"
        out += "Between two of them, put one sound from this place on its own line as [SOUND: what it is].\n"
        if calm { out += "Everyone is calm and speaks in complete sentences.\n" }
        return out
    }
}

/// Runs one story. `ask` sends rules and a request to whatever model the phone has.
/// What the loop is doing, for a screen to show. `kept` rows are final.
enum StoryEvent { case step(Int, String), planned(StoryPlan), redo(String, String), kept(Int, [ScriptRow]) }

@MainActor func writeStory(id: String, idea: String, run: Int, tell: (StoryEvent) -> Void = { _ in },
                           ask: (_ rules: String, _ request: String, _ lines: Int?) async throws -> String) async -> LoopResult {
    let start = Date()
    var calls = 0, notes: [String] = [], rows: [ScriptRow] = [], raw: [String] = []
    var faults: [String] = []   // still wrong after the redo, so the story is not finished work
    var plan: StoryPlan?
    func done(_ last: String? = nil) -> LoopResult {
        let all = faults + [last].compactMap { $0 }
        let error = all.isEmpty ? nil : all.joined(separator: " ")
        return         LoopResult(id: id, run: run, seconds: Date().timeIntervalSince(start), calls: calls,
                   plan: plan, rows: rows, notes: notes, error: error, raw: raw)
    }
    func reply(_ rules: String, _ request: String, lines: Int? = nil) async throws -> String {
        calls += 1
        let text = try await ask(rules, request, lines)
        raw.append(text)
        return text
    }
    /// One try at one part: stopped in time, cleaned, and without lines already used.
    func tryPart(_ part: Int, _ request: String, _ names: [String], _ mustSpeak: [String]) async throws -> (rows: [ScriptRow], strangers: [String], fault: String?, score: Int) {
        let (_, _, limit, least) = StoryText.parts[part]
        let text = try await reply(StoryText.actRules, request, lines: limit)
        let short = StoryText.enough(text + "\n", limit: limit) ?? text
        let good = StoryText.beforeStutter(short)
        let (all, strangers) = StoryText.cleanAct(good ?? short, names)
        let act = StoryText.withoutParroting(StoryText.newRows(all, after: rows), after: rows.last { !$0.speaker.isEmpty })
        var fault = StoryText.actFault(act, strangers, names: names, unheard: mustSpeak, least: least)
        // What came before a stutter can stand, except at the end of the play, where it cuts the ending off.
        if good != nil && (part == 3 || fault != nil) { fault = StoryText.stutterFault }
        let spoken = act.filter { !$0.speaker.isEmpty }
        let silent = mustSpeak.contains { name in !spoken.contains { $0.speaker == name } }
        return (act, strangers, fault, spoken.count - 2 * StoryText.echoes(act) - (silent ? 10 : 0) - (good != nil ? 5 : 0))
    }
    do {
        let request = "THE LISTENER'S IDEA: \(idea)\nPlan it now."
        tell(.step(0, "plan"))
        var draft = StoryText.parsePlan(try await reply(StoryText.planRules, request))
        func repair() {
            let added = StoryText.addMissing(&draft, from: idea)
            if !added.isEmpty { notes.append("plan forgot \(added.joined(separator: ", ")), put back") }
        }
        repair()
        if let fault = StoryText.planFault(draft) {
            notes.append("plan redo: \(fault)")
            tell(.redo("plan", fault))
            draft = StoryText.parsePlan(try await reply(StoryText.planRules, request + "\nYour last plan had a fault: \(fault)"))
            repair()
            if let still = StoryText.planFault(draft) { plan = draft; return done("plan: \(still)") }
        }
        plan = draft
        tell(.planned(draft))
        let names = draft.cast.map(\.name)
        for part in StoryText.parts.indices {
            let title = StoryText.parts[part].name
            tell(.step(part + 1, title))
            let unheard = names.filter { name in !rows.contains { $0.speaker == name } }
            let partRequest = StoryText.actPrompt(draft, part: part, previous: rows, unheard: unheard)
            let mustSpeak = part == 2 ? unheard : part == 3 ? [StoryText.chooser(draft)] : []
            var best = try await tryPart(part, partRequest, names, mustSpeak)
            if let fault = best.fault {
                notes.append("\(title) redo: \(fault)")
                tell(.redo(title, fault))
                let again = fault == StoryText.stutterFault
                    ? StoryText.actPrompt(draft, part: part, previous: rows, unheard: unheard, calm: true)   // same words in, same stutter out
                    : partRequest + "\nYour last try had a fault: \(fault)"
                do {
                    let second = try await tryPart(part, again, names, mustSpeak)
                    if !second.rows.isEmpty && (second.fault == nil || best.rows.isEmpty || second.score > best.score) { best = second }
                } catch {
                    notes.append("\(title) redo failed: \(error)")   // the first try still stands
                }
                if let left = best.fault { faults.append("\(title): \(left)") }
            }
            if !best.strangers.isEmpty { notes.append("\(title) dropped lines by \(Set(best.strangers).sorted().joined(separator: ", "))") }
            if best.rows.isEmpty { return done("\(title) came back empty") }
            rows += best.rows
            tell(.kept(part, best.rows))
        }
        return done()
    } catch { return done(String(describing: error)) }
}
