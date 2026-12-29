// The writers. Each takes a source's material, says up front what its steps are, and hands over scenes as they are finished,
// so voices can start while the rest is still being written. The finished Script is put together from those same scenes.
import Foundation

struct WriteStep: Sendable { let name: String, lines: Int; var sealed = false }   // lines: the most it may add; 0 for planning. sealed: hidden while people watch
enum StoryEvent { case steps([WriteStep]), step(Int), opened(Script), redo(Int, String), kept(Int, [ScriptRow]) }   // `opened` has everything but the rows; `kept` rows are final

/// Sends rules and a request to the phone's own AI. `lines` is where a reply may be cut short; nil lets it finish.
typealias Ask = @MainActor (_ rules: String, _ request: String, _ lines: Int?) async throws -> String

@MainActor struct WriterRoom {
    let banks: Banks, ask: Ask

    /// Writes a whole script, or throws saying why not. `flag` is what is not perfect about it.
    func write(_ bank: Bank, _ material: Material, tell: (StoryEvent) -> Void) async throws -> (script: Script, flag: String) {
        var script = Script(), kept: Set<Int> = []
        let hear: (StoryEvent) -> Void = { event in
            switch event {
            case .opened(let header): script = header; script.bank = bank.id; script.credit = bank.credit; if case .news(let item, _) = material { Self.tie(&script, to: item) }; tell(.opened(script)); return
            case .kept(let n, let rows): if script.scenes.indices.contains(n), kept.insert(n).inserted { script.scenes[n].rows = rows }
            default: break
            }
            tell(event)
        }
        if !banks.famous(bank) { try await Safety.shared.read(material.words) }   // before anything is made of it
        let flag: String
        switch (bank.writer, material) {
        case (.drama, .idea(let idea)): flag = try await drama(idea, rules: banks.rules(bank), tell: hear)
        case (.drama, .news(let item, let shape)):
            flag = try await drama("\(item.title)\n\(item.text)" + (shape.isEmpty ? "" : "\nTHE SHAPE OF THE STORY: \(shape)"), news: item.title + " " + item.text, rules: banks.rules(bank), tell: hear)
        case (.verbatim, .story(let story)): flag = ""; perform(story, tell: hear)
        case (.verbatim, .play(let play, let run)): flag = ""; perform(play, run: run, tell: hear)
        default: throw Banks.Trouble(words: "\(bank.name) gives its writer something it cannot use.")
        }
        if !banks.famous(bank) { try await Safety.shared.read(script.words) }   // the finished script once more, as a whole
        if let fault = script.fault {
            print("SCRIPT_FAULT \(fault) \(flag)")
            throw Banks.Trouble(words: "It could not finish this one. Try again, or change a few words.")
        }
        return (script, flag)
    }

    // MARK: An original story

    private func drama(_ idea: String, news: String? = nil, rules: [String: String], tell: (StoryEvent) -> Void) async throws -> String {
        guard let plan = rules["plan"], let act = rules["act"] else { throw Banks.Trouble(words: "This bank has no plan or act rules.") }
        let result = await writeStory(id: "show", idea: idea, news: news, run: 1, planRules: plan, actRules: act, label: rules["idea"] ?? "THE IDEA", tell: tell, ask: ask)
        if let held = result.held { throw held }
        return result.error ?? ""
    }

    /// The announcer ends a news story by saying what is real, in the newspaper's own words.
    private static func tie(_ script: inout Script, to item: News) {
        script.origin = Origin(title: item.title, outlet: item.outlet, date: item.date, link: item.link)
        script.closing = "You have been listening to \(script.title). The people in it were made up. The news behind it is real. From \(item.outlet)\(item.date.isEmpty ? "" : ", \(item.date)"): \(item.fact.isEmpty ? item.title + "." : item.fact) Good night."
    }

    // MARK: Famous words as their author wrote them, with no AI at all. Computers cut them to length beforehand, see banks/make_library.py

    private func perform(_ story: Story, tell: (StoryEvent) -> Void) {
        let by = story.author.isEmpty ? "" : ", by \(story.author)"
        tell(.steps(story.scenes.indices.map { n in WriteStep(name: "SCENE \(n + 1)", lines: story.scenes[n].rows.count + 1) }))
        tell(.opened(Script(title: story.title, logline: story.logline, opening: "Tonight, \(story.title)\(by). \(story.logline)".trimmingCharacters(in: .whitespaces),
                            closing: "You have been listening to \(story.title)\(by)\(story.own == true ? "" : ", shortened for radio in the author's own words"). Good night.",
                            music: story.music, cast: story.cast, scenes: story.scenes.map { Script.Scene(place: $0.place, picture: $0.picture, object: $0.object) })))
        for (n, scene) in story.scenes.enumerated() {
            tell(.step(n))
            tell(.kept(n, (scene.bridge.isEmpty ? [] : [ScriptRow(speaker: Script.announcer, text: scene.bridge)]) + scene.rows))
        }
    }

    private func perform(_ play: Play, run: Int, tell: (StoryEvent) -> Void) {
        let span = play.runs[run], speeches = play.speeches[span[0]...span[1]], heard = Set(speeches.map(\.who))
        let rows = speeches.flatMap { speech in speech.lines.map { ScriptRow(speaker: speech.who, text: $0) } }
        tell(.steps([WriteStep(name: "THE TEXT", lines: rows.count)]))
        tell(.step(0))
        tell(.opened(Script(title: play.title, logline: play.announce, opening: "Tonight, \(play.title), by William Shakespeare. \(play.announce)",
                            closing: "That was part of \(play.title), \(play.where), by William Shakespeare, in his own words. The text is from Standard Ebooks. Good night.",
                            music: play.music, cast: play.cast.filter { heard.contains($0.name) }, scenes: [Script.Scene(place: play.place, picture: play.picture, object: play.object)])))
        tell(.kept(0, rows))
    }

    // MARK: What a camera would see

    /// Asks once how the people and places look, for the picture makers. What the writer already gave stays, and code fills what the AI leaves out.
    func paint(_ script: Script) async -> Script {
        var out = script
        await paint(&out)
        out.complete()
        // A painter gets no words the rules hold back. The show itself is fine by now, so only the picture turns plain.
        func fine(_ words: String) async -> Bool { (try? await Safety.shared.read(words, .picture)) != nil }
        for i in out.cast.indices { if let look = out.cast[i].look, await !fine(look) { out.cast[i].look = ["female": "woman", "male": "man"][out.cast[i].gender] ?? "a person" } }
        for i in out.scenes.indices {
            if await !fine(out.scenes[i].place) { out.scenes[i].place = "A room" }   // painters are told the place too
            if await !fine(out.scenes[i].picture) { out.scenes[i].picture = "a quiet room" }
            if await !fine(out.scenes[i].object) { out.scenes[i].object = "" }
        }
        return out
    }

    private func paint(_ out: inout Script) async {
        let script = out
        let people = script.cast.indices.filter { script.cast[$0].look == nil }, places = script.scenes.indices.filter { n in script.scenes[n].picture.isEmpty && !script.scenes[..<n].contains { $0.place == script.scenes[n].place } }
        let things = script.scenes.indices.filter { script.scenes[$0].picture.isEmpty }   // two scenes in one place still have their own thing to show
        guard !(people.isEmpty && places.isEmpty), let rules = try? banks.shared()["looks"] else { return }
        var request = "THE STORY: \(script.logline)\n", labels: [String] = []
        for i in people { request += "PERSON \(i + 1): \(["female": "a woman, ", "male": "a man, "][script.cast[i].gender] ?? "a person or a machine, ")\(script.cast[i].card)\n"; labels.append("LOOK \(i + 1):") }
        for i in things {
            let talk = script.scenes[i].rows.filter { !$0.speaker.isEmpty }.map(\.text).joined(separator: " ").split(separator: " ").prefix(110).joined(separator: " ")
            request += "SCENE \(i + 1): \(script.scenes[i].place)\(talk.isEmpty ? "" : "\nTHEY SAY: \(talk)")\n"
            labels += (places.contains(i) ? ["PLACE \(i + 1):"] : []) + ["OBJECT \(i + 1):"]
        }
        guard let reply = try? await ask(rules, request + "Reply with these labels:\n" + labels.joined(separator: "\n"), nil) else { return }
        var given: [String] = []
        for (label, text) in Self.labeled(reply) {
            guard let space = label.lastIndex(of: " "), let n = Int(label[label.index(after: space)...]).map({ $0 - 1 }) else { continue }
            switch label[..<space] {
            case "LOOK" where people.contains(n):
                guard Self.describesSomebody(text), !given.contains(text.lowercased()) else { print("LOOK_LEFT_OUT \(out.cast[n].name): \(text)"); continue }   // the cast card says more
                given.append(text.lowercased())
                out.cast[n].look = Self.look(text, gender: out.cast[n].gender)
            case "PLACE" where places.contains(n): for i in out.scenes.indices where out.scenes[i].place == out.scenes[n].place { out.scenes[i].picture = text }
            case "OBJECT" where things.contains(n): out.scenes[n].object = text
            default: continue
            }
        }
    }

    /// Apple's model sometimes answers with the room, "a closed door, dim light", or gives the whole cast the same look.
    static func describesSomebody(_ text: String) -> Bool {
        text.range(of: #"\b(hair(ed)?|bald|lady|gentlem[ae]n|elderly|glasses|spectacles|sweater|officer|soldier|sailor|face[ds]?|eyes?|beard(ed)?|mustache|moustache|skin(ned)?|shoulders?|clothes|clothing|coat|jacket|dress(ed)?|suit|uniform|shirt|robes?|cloak|gown|apron|hat|cap|hood(ed)?|veil|scarf|boots|armor|rags|machine|robot|android|metal(lic)? (body|frame|shell|skin|arms?|case)|creature|animal|ghost|spirit|monster|fur|feathers|wings|wom[ae]n|m[ae]n|girl|boy|child|soldier|sailor)\b"#, options: [.regularExpression, .caseInsensitive]) != nil
    }

    /// The cast list knows who is a man and who is a woman; the AI sometimes mixes them up.
    static func look(_ text: String, gender: String) -> String {
        guard let (grown, young) = ["female": ("woman", "girl"), "male": ("man", "boy")][gender] else { return text }
        var fixed = text
        for (pattern, right) in [(#"\b(wo)?man\b(?!['’])"#, grown), (#"\b(boy|girl)\b(?!['’])"#, young)] { fixed = fixed.replacingOccurrences(of: pattern, with: right, options: [.regularExpression, .caseInsensitive]) }
        return fixed.range(of: #"\b(woman|man|boy|girl|child)\b(?!['’])"#, options: .regularExpression) == nil ? "\(grown), \(fixed)" : fixed
    }

    /// Reads "LABEL 1: words", and also a label with its words on the line below, which Apple's model likes to write.
    static func labeled(_ reply: String) -> [(String, String)] {
        var out: [(String, String)] = [], waiting: String?
        for line in reply.split(whereSeparator: \.isNewline) {
            let clean = line.replacingOccurrences(of: "*", with: "").trimmingCharacters(in: CharacterSet(charactersIn: " -#\t"))
            guard !clean.isEmpty else { continue }
            if let label = clean.range(of: #"^(LOOK|PLACE|OBJECT) \d+\s*:"#, options: [.regularExpression, .caseInsensitive]) {
                let name = clean[label].dropLast().trimmingCharacters(in: .whitespaces).uppercased(), text = clean[label.upperBound...].trimmingCharacters(in: CharacterSet(charactersIn: " ."))
                if text.isEmpty { waiting = name } else { out.append((name, text)); waiting = nil }
            } else if let name = waiting { out.append((name, clean.trimmingCharacters(in: CharacterSet(charactersIn: " .")))); waiting = nil }
        }
        return out
    }

    /// Turns a few words into something a picture AI can work with.
    func detail(_ words: String) async throws -> String {
        guard let rules = try banks.shared()["detail"] else { return words }
        let reply = try await ask(rules, "THEY SAID: \(words)", nil)
        let line = StoryText.unquoted(reply.split(whereSeparator: \.isNewline).first.map { $0.trimmingCharacters(in: .whitespaces) } ?? "")
        // A refusal must not replace what they said. A picture is never described as "I".
        guard !line.isEmpty, line.range(of: #"^(I|I['’]m|I['’]d|Sorry|Unfortunately|As an AI)\b"#, options: [.regularExpression, .caseInsensitive]) == nil else { throw Banks.Trouble(words: "The AI had nothing to add to that.") }
        return line
    }
}
