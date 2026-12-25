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
    PERSON 1: name | male or female | who they are and what they want
    PERSON 2: name | male or female | who they are and what they want
    PERSON 3: the same form, if there is a third person
    SECRET: what one person is hiding, and from whom
    PROOF: the one thing said or heard early that later proves it
    ACT 1 PLACE: where it happens
    ACT 1 EVENT: the one thing that happens
    ACT 1 LAST MOMENT: what someone does or learns as it ends
    ACT 2 PLACE: where it happens
    ACT 2 EVENT: the one thing that happens
    ACT 2 LAST MOMENT: what someone does or learns as it ends
    ACT 3 PLACE: where it happens
    ACT 3 EVENT: how the secret comes out
    ENDING: who makes the final choice, exactly what they do, and what it costs
    """

    static let actRules = """
    You write one act of a radio drama as spoken dialogue.
    Write every line as NAME: words. Use only the cast names you are given.
    Only what is spoken out loud. No narration, no stage directions, nothing in parentheses.
    A sound the listener must hear goes on its own line as [SOUND: what it is]. Use at most three.
    Everything the audience needs must be carried in what people say.
    Every line tells the listener something new: a fact, a question, a decision or a refusal.
    People talk the way people really talk: whole, plain sentences that answer what was just said.
    They ask, refuse, joke and interrupt. No riddles, no slogans, no dashes.
    Even a frightened person speaks in whole sentences. Never repeat a word to show fear.
    Each person sounds different. Something happens in the act that changes what they want.
    Continue from the previous act and do not repeat its lines. Write 8 to 12 lines, then stop.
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
            case "PROOF": plan.proof = value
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
        var found: [String] = []
        for word in idea.split(whereSeparator: { !$0.isLetter && $0 != "'" }).map(String.init)
        where word.count > 2 && word == word.uppercased() && word != "THE" && !found.contains(word) { found.append(word) }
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

    static let actLimit = 14

    /// An act cut to its line limit. The last act loses its middle, never its ending,
    /// and never the first line of someone in `keep`.
    static func capped(_ act: [ScriptRow], isLast: Bool = false, keep: [String] = []) -> [ScriptRow] {
        let spoken = act.indices.filter { !act[$0].speaker.isEmpty }
        guard spoken.count > actLimit else { return act }
        if !isLast { return Array(act[...spoken[actLimit - 1]]) }
        let opening = 4, tail = spoken[spoken.count - (actLimit - opening)]
        let kept = act.indices.filter { $0 <= spoken[opening - 1] || $0 >= tail }
        let owed = keep.filter { name in !kept.contains { act[$0].speaker == name } }
            .compactMap { name in act.firstIndex { $0.speaker == name } }
        return (kept + owed).sorted().map { act[$0] }
    }

    /// A line that is only stammering: one word three times running, or a word or two said over and over.
    static func isStammer(_ line: String) -> Bool {
        let words = wordsSaid(line)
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
            let same = (seen[line] ?? []) + [i]
            seen[line] = same
            if same.count == 3 { return lines[..<same[1]].joined(separator: "\n") }
        }
        return nil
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
        let near = names.filter { distance($0, key) == 1 && $0.count > 2 && $0.count == key.count && $0.first == key.first }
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

    static func actFault(_ rows: [ScriptRow], _ strangers: [String], names: [String], unheard: [String]) -> String? {
        let spoken = rows.filter { !$0.speaker.isEmpty }
        if spoken.count < 5 {
            if let name = strangers.first { return "\(name) is not in the cast. Use only: \(names.joined(separator: ", "))." }
            return "The act is too short. Write 8 to 14 new spoken lines as NAME: words."
        }
        if echoes(rows) * 3 > spoken.count { return "People repeat each other's words and go in circles. Every line must add a new fact, question or decision." }
        let missing = unheard.filter { name in !spoken.contains { $0.speaker == name } }
        if !missing.isEmpty { return "\(missing.joined(separator: " and ")) must speak in this act." }
        return nil
    }

    static func actPrompt(_ plan: StoryPlan, act n: Int, previous: [ScriptRow], unheard: [String], calm: Bool = false) -> String {
        let act = plan.acts[n]
        let cast = plan.cast.map { calm ? "- \($0.name) (\($0.gender))" : "- \($0.name) (\($0.gender)): \($0.card)" }.joined(separator: "\n")
        var out = "THE STORY: \(plan.logline)\n"
        if n > 0 { out += "THE SECRET: \(plan.secret)\n" }   // act 1 would give it away
        out += "CAST:\n\(cast)\n\n"
        if n > 0 {
            let last = previous.filter { !$0.speaker.isEmpty }.suffix(3).map { "\($0.speaker): \($0.text)" }.joined(separator: "\n")
            out += "WHAT HAS HAPPENED:\n"
            for done in plan.acts[..<n] { out += "- \(done.change). \(done.end)\n" }
            out += "- Heard early on: \(plan.proof)\n" + (calm ? "\n" : "THE LAST LINES WERE:\n\(last)\n\n")
        }
        out += "WRITE ACT \(n + 1) OF 3.\nWHERE: \(act.place)\nWHAT CHANGES: \(act.change)\n"
        switch n {
        case 0: out += "IT ENDS: \(act.end)\nThe audience must notice this in passing, and nobody explains it: \(plan.proof)\n"
        case 1: out += "IT ENDS: \(act.end)\nThe story is not over yet. Nobody makes the final choice in this act.\n"
        default: out += "THIS IS THE LAST ACT. THE ENDING IS: \(plan.ending)\nStart with someone bringing up what was said earlier: \(plan.proof)\nThen the truth is admitted out loud.\nThen the ending happens: the person who chooses says what they are doing while they do it, and the others answer.\nFinish with what it cost.\n"
        }
        if n == 2 && !unheard.isEmpty { out += "NOT HEARD YET, MUST SPEAK HERE: \(unheard.joined(separator: ", "))\n" }
        if calm { out += "Everyone is calm and speaks in complete sentences.\n" }
        return out
    }
}

/// Runs one story. `ask` sends rules and a request to whatever model the phone has.
@MainActor func writeStory(id: String, idea: String, run: Int,
                           ask: (_ rules: String, _ request: String) async throws -> String) async -> LoopResult {
    let start = Date()
    var calls = 0, notes: [String] = [], rows: [ScriptRow] = [], raw: [String] = []
    var faults: [String] = []   // still wrong after the redo, so the story is not finished work
    var plan: StoryPlan?
    func done(_ error: String? = nil) -> LoopResult {
        LoopResult(id: id, run: run, seconds: Date().timeIntervalSince(start), calls: calls,
                   plan: plan, rows: rows, notes: notes, error: error, raw: raw)
    }
    func reply(_ rules: String, _ request: String) async throws -> String {
        calls += 1
        let text = try await ask(rules, request)
        raw.append(text)
        return text
    }
    /// One try at an act: cleaned, capped, and without lines already used.
    func tryAct(_ request: String, _ names: [String], _ mustSpeak: [String], isLast: Bool) async throws -> (rows: [ScriptRow], strangers: [String], fault: String?) {
        let text = try await reply(StoryText.actRules, request)
        let good = StoryText.beforeStutter(text)
        let (all, strangers) = StoryText.cleanAct(good ?? text, names)
        let act = StoryText.capped(StoryText.newRows(all, after: rows), isLast: isLast, keep: mustSpeak)
        return (act, strangers, good != nil ? StoryText.stutterFault : StoryText.actFault(act, strangers, names: names, unheard: mustSpeak))
    }
    do {
        let request = "THE LISTENER'S IDEA: \(idea)\nPlan it now."
        var draft = StoryText.parsePlan(try await reply(StoryText.planRules, request))
        func repair() {
            let added = StoryText.addMissing(&draft, from: idea)
            if !added.isEmpty { notes.append("plan forgot \(added.joined(separator: ", ")), put back") }
        }
        repair()
        if let fault = StoryText.planFault(draft) {
            notes.append("plan redo: \(fault)")
            draft = StoryText.parsePlan(try await reply(StoryText.planRules, request + "\nYour last plan had a fault: \(fault)"))
            repair()
            if let still = StoryText.planFault(draft) { plan = draft; return done("plan: \(still)") }
        }
        plan = draft
        let names = draft.cast.map(\.name)
        for n in 0..<3 {
            let unheard = names.filter { name in !rows.contains { $0.speaker == name } }
            let actRequest = StoryText.actPrompt(draft, act: n, previous: rows, unheard: unheard)
            let mustSpeak = n == 2 ? unheard : []
            var best = try await tryAct(actRequest, names, mustSpeak, isLast: n == 2)
            if let fault = best.fault {
                notes.append("act \(n + 1) redo: \(fault)")
                let again = fault == StoryText.stutterFault
                    ? StoryText.actPrompt(draft, act: n, previous: rows, unheard: unheard, calm: true)   // same words in, same stutter out
                    : actRequest + "\nYour last try had a fault: \(fault)"
                let second = try await tryAct(again, names, mustSpeak, isLast: n == 2)
                let score = { (rows: [ScriptRow]) in rows.filter { !$0.speaker.isEmpty }.count - 2 * StoryText.echoes(rows) }
                if second.fault == nil || best.rows.isEmpty || score(second.rows) > score(best.rows) { best = second }
                if let left = best.fault { faults.append("act \(n + 1): \(left)") }
            }
            if !best.strangers.isEmpty { notes.append("act \(n + 1) dropped lines by \(Set(best.strangers).sorted().joined(separator: ", "))") }
            let act = best.rows
            if act.isEmpty { return done("act \(n + 1) came back empty") }
            rows += act
        }
        return done(faults.isEmpty ? nil : faults.joined(separator: " "))
    } catch { return done(String(describing: error)) }
}
