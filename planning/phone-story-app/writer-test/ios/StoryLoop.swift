// The story back-and-forth: plan, write three acts, check each one in code.
// The order comes from OTR's my_story lane; see planning/phone-story-app/STORY_LOOP.md.
import Foundation

struct CastMember: Codable { let name: String; let gender: String; let card: String }
struct ActPlan: Codable { let place: String; let change: String; let end: String }
struct StoryPlan: Codable {
    var title = "", logline = "", secret = "", proof = "", ending = ""
    var cast: [CastMember] = []
    var acts: [ActPlan] = []
}
struct ScriptRow: Codable, Equatable { let speaker: String; let text: String }   // speaker "" is a sound cue
struct LoopResult: Codable {
    let id: String; let run: Int; let seconds: Double; let calls: Int
    let plan: StoryPlan?; let rows: [ScriptRow]; let notes: [String]; let error: String?
}

enum StoryText {
    static let planRules = """
    You are a radio dramatist. Turn the listener's idea into the plan for a short radio drama in three acts.
    Keep their people, their names, and what they said happens. Everything they left open is yours to decide.
    Every line is a fact about this story. Add no one they did not ask for.
    Reply with exactly these labels, one per line, and nothing else:
    TITLE: a short title
    LOGLINE: one sentence that does not give away the ending
    PERSON 1: name | male or female | who they are and how they talk
    PERSON 2: name | male or female | who they are and how they talk
    PERSON 3: only if the idea names a third speaking person, in the same form
    SECRET: what one person is hiding, and from whom
    PROOF: the one thing said or heard early that later proves it
    ACT 1: where | what changes | how the act ends
    ACT 2: where | what changes | how the act ends
    ACT 3: where | what changes | how the act ends
    ENDING: who makes the final choice, exactly what they do, and what it costs
    """

    static let actRules = """
    You write one act of a radio drama as spoken dialogue.
    Write every line as NAME: words. Use only the cast names you are given.
    Only what is spoken out loud. No narration, no stage directions, nothing in parentheses.
    A sound the listener must hear goes on its own line as [SOUND: what it is]. Use at most three.
    Everything the audience needs must be carried in what people say.
    People talk the way people really talk: whole, plain sentences that answer what was just said.
    They ask, refuse, joke and interrupt. No riddles, no slogans, no dashes.
    Each person sounds different. Something happens in the act that changes what they want.
    Continue from the previous act and do not repeat its lines. Write 8 to 14 lines.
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
                plan.cast.append(CastMember(name: parts[0].uppercased(), gender: gender(parts[1]),
                                            card: parts.dropFirst(2).joined(separator: ", ")))
            case "ACT 1", "ACT 2", "ACT 3":
                plan.acts.append(ActPlan(place: parts.first ?? "", change: parts.count > 1 ? parts[1] : value,
                                         end: parts.count > 2 ? parts[2...].joined(separator: ", ") : ""))
            default: continue
            }
        }
        return plan
    }

    static func planFault(_ plan: StoryPlan) -> String? {
        let names = plan.cast.map(\.name)
        if plan.acts.count != 3 { return "There must be exactly three ACT lines." }
        if !(2...4).contains(names.count) { return "There must be two to four PERSON lines, one person on each, as: PERSON 1: name | male or female | who they are." }
        if Set(names).count != names.count { return "Two PERSON lines share a name." }
        if names.contains(where: { $0.contains("ANNOUNCER") || $0.contains("NARRATOR") }) { return "Leave the announcer and narrator out of the cast." }
        if plan.title.isEmpty || plan.logline.isEmpty || plan.ending.isEmpty { return "TITLE, LOGLINE and ENDING must all be filled in." }
        return nil
    }

    /// Drops spoken lines the play has already used, word for word.
    static func newRows(_ act: [ScriptRow], after rows: [ScriptRow]) -> [ScriptRow] {
        var seen = Set(rows.filter { !$0.speaker.isEmpty }.map { $0.text.lowercased() })
        return act.filter { $0.speaker.isEmpty || seen.insert($0.text.lowercased()).inserted }
    }

    /// The cast name a label means, or nil. Accepts "DETECTIVE ROSE" for "ROSE" and one-letter slips.
    static func castName(_ label: String, _ names: [String]) -> String? {
        let key = label.uppercased().trimmingCharacters(in: .whitespaces)
        if names.contains(key) { return key }
        let words = Set(key.split(separator: " "))
        let hits = names.filter { !words.isDisjoint(with: Set($0.split(separator: " ")).subtracting(["THE"])) }
        if hits.count == 1 { return hits[0] }
        let near = names.filter { distance($0, key) == 1 && $0.count > 3 }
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

    /// Script rows from a reply, plus speaker labels nobody in the cast owns.
    static func cleanAct(_ raw: String, _ names: [String]) -> (rows: [ScriptRow], strangers: [String]) {
        var rows: [ScriptRow] = [], strangers: [String] = []
        for line in raw.split(whereSeparator: \.isNewline) {
            let text = line.replacingOccurrences(of: "*", with: "").trimmingCharacters(in: .whitespaces)
            if text.hasPrefix("[") {
                let cue = text.trimmingCharacters(in: CharacterSet(charactersIn: "[] "))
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
            words = words.replacingOccurrences(of: #"\s*[\u2014\u2013]\s*"#, with: ", ", options: .regularExpression)
                .replacingOccurrences(of: #"([.?!]),"#, with: "$1", options: .regularExpression)
            words = words.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                .trimmingCharacters(in: CharacterSet(charactersIn: " \"\u{201C}\u{201D}"))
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
        let missing = unheard.filter { name in !spoken.contains { $0.speaker == name } }
        if !missing.isEmpty { return "\(missing.joined(separator: " and ")) must speak in this act." }
        return nil
    }

    static func actPrompt(_ plan: StoryPlan, act n: Int, previous: [ScriptRow], unheard: [String]) -> String {
        let act = plan.acts[n]
        let cast = plan.cast.map { "- \($0.name) (\($0.gender)): \($0.card)" }.joined(separator: "\n")
        var out = "THE STORY: \(plan.logline)\n"
        if n > 0 { out += "THE SECRET: \(plan.secret)\n" }   // act 1 would give it away
        out += "CAST:\n\(cast)\n\n"
        if n > 0 {
            let spoken = previous.filter { !$0.speaker.isEmpty }.map { "\($0.speaker): \($0.text)" }.joined(separator: "\n")
            out += "THE PLAY SO FAR:\n\(spoken)\n\n"
        }
        out += "WRITE ACT \(n + 1) OF 3.\nWHERE: \(act.place)\nWHAT CHANGES: \(act.change)\n"
        switch n {
        case 0: out += "IT ENDS: \(act.end)\nThe audience must notice this in passing, and nobody explains it: \(plan.proof)\n"
        case 1: out += "IT ENDS: \(act.end)\nThe story is not over yet. Nobody makes the final choice in this act.\n"
        default: out += "THIS IS THE LAST ACT. THE ENDING IS: \(plan.ending)\nSomeone brings up what was said earlier: \(plan.proof)\nThe final choice is made and carried out here, out loud. Do not leave it open.\n"
        }
        if n == 2 && !unheard.isEmpty { out += "NOT HEARD YET, MUST SPEAK HERE: \(unheard.joined(separator: ", "))\n" }
        return out
    }
}

/// Runs one story. `ask` sends rules and a request to whatever model the phone has.
@MainActor func writeStory(id: String, idea: String, run: Int,
                           ask: (_ rules: String, _ request: String) async throws -> String) async -> LoopResult {
    let start = Date()
    var calls = 0, notes: [String] = [], rows: [ScriptRow] = []
    var plan: StoryPlan?
    func done(_ error: String? = nil) -> LoopResult {
        LoopResult(id: id, run: run, seconds: Date().timeIntervalSince(start), calls: calls,
                   plan: plan, rows: rows, notes: notes, error: error)
    }
    do {
        let request = "THE LISTENER'S IDEA: \(idea)\nPlan it now."
        calls += 1
        var draft = StoryText.parsePlan(try await ask(StoryText.planRules, request))
        if let fault = StoryText.planFault(draft) {
            notes.append("plan redo: \(fault)"); calls += 1
            draft = StoryText.parsePlan(try await ask(StoryText.planRules, request + "\nYour last plan had a fault: \(fault)"))
            if let still = StoryText.planFault(draft) { plan = draft; return done("plan: \(still)") }
        }
        plan = draft
        let names = draft.cast.map(\.name)
        for n in 0..<3 {
            let unheard = names.filter { name in !rows.contains { $0.speaker == name } }
            let actRequest = StoryText.actPrompt(draft, act: n, previous: rows, unheard: unheard)
            let mustSpeak = n == 2 ? unheard : []
            calls += 1
            var (act, strangers) = StoryText.cleanAct(try await ask(StoryText.actRules, actRequest), names)
            act = StoryText.newRows(act, after: rows)
            if !strangers.isEmpty { notes.append("act \(n + 1) dropped lines by \(Set(strangers).sorted().joined(separator: ", "))") }
            if let fault = StoryText.actFault(act, strangers, names: names, unheard: mustSpeak) {
                notes.append("act \(n + 1) redo: \(fault)"); calls += 1
                var second = StoryText.cleanAct(try await ask(StoryText.actRules, actRequest + "\nYour last try had a fault: \(fault)"), names)
                second.rows = StoryText.newRows(second.rows, after: rows)
                let better = StoryText.actFault(second.rows, second.strangers, names: names, unheard: mustSpeak)
                if better == nil || second.rows.count >= act.count { (act, strangers) = second }
                if let better { notes.append("act \(n + 1) still: \(better)") }
            }
            if act.isEmpty { return done("act \(n + 1) came back empty") }
            rows += act
        }
        return done()
    } catch { return done(String(describing: error)) }
}
