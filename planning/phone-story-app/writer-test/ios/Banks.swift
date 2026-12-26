// Where stories come from. Each source bank is a row in banks/banks.json naming a source, which gets the material, and a
// writer, which turns it into a script. Adding a bank with a source and writer that exist needs no change here or on any screen.
import Foundation

struct Bank: Codable, Identifiable, Sendable, Equatable {
    enum Source: String, Codable, Sendable { case typed, dealt, library, plays }
    enum Writer: String, Codable, Sendable { case drama, verbatim; var usesAI: Bool { self != .verbatim } }
    let id: String, name: String, line: String, icon: String
    let source: Source, writer: Writer
    let makes: Set<String>      // the makers that offer it: radio, video, audio
    let prompt: String, credit: String
}

/// Something a source offers to start from: an idea, a card, a story or a scene.
struct Offer: Identifiable, Sendable, Equatable { let id: String, title: String, line: String }

/// What a source hands a writer.
enum Material: Sendable { case idea(String), story(Story), play(Play, run: Int) }

/// A classic, cut into scenes once on a computer by banks/make_library.py. `text` is the author's own.
struct Story: Codable, Sendable {
    struct Scene: Codable, Sendable { let place: String, picture: String, object: String, bridge: String, text: String, rows: [ScriptRow] }   // bridge: what happened since the last scene. rows: the text cut for radio
    let id: String, title: String, author: String, year: String, logline: String, music: String
    let cast: [CastMember], scenes: [Scene]
}

/// A play scene, already cut into lines. Each run is a first and last speech that make a good passage.
struct Play: Codable, Sendable {
    struct Speech: Codable, Sendable { let who: String, lines: [String] }
    let id: String, title: String, `where`: String, place: String, picture: String, object: String, music: String, announce: String
    let cast: [CastMember], speeches: [Speech], runs: [[Int]]
}

struct StoryIdea: Codable, Sendable { let id: String; let idea: String }

struct Banks: Sendable {
    struct Trouble: LocalizedError { let words: String; var errorDescription: String? { words } }
    private struct Deck: Codable { let who: [String], does: [String], what: [String], `where`: [String] }

    static let shared = Banks(Bundle.main.bundleURL.appending(path: "banks"))
    private(set) var all: [Bank] = []
    private(set) var faults: [String] = []   // banks that could not be used, and why; the rest still work
    let folder: URL

    init(_ folder: URL) {
        self.folder = folder
        guard let data = try? Data(contentsOf: folder.appending(path: "banks.json")), let file = try? JSONSerialization.jsonObject(with: data) as? [String: Any], let rows = file["banks"] as? [[String: Any]] else {
            faults = ["banks.json could not be read"]; return
        }
        for row in rows {
            let name = row["id"] as? String ?? "a bank with no id"
            do {
                let bank = try JSONDecoder().decode(Bank.self, from: JSONSerialization.data(withJSONObject: row))
                guard !all.contains(where: { $0.id == bank.id }) else { throw Trouble(words: "there are two") }
                if bank.writer.usesAI { _ = try rules(bank.id) }
                if bank.source != .typed, try offers(bank).isEmpty { throw Trouble(words: "it has nothing to offer") }
                all.append(bank)
            } catch { faults.append("\(name): \(error)") }
        }
        if !faults.isEmpty { print("BANKS_LEFT_OUT \(faults)") }
    }

    func bank(_ id: String) -> Bank? { all.first { $0.id == id } }

    private func read<T: Decodable>(_ path: String) throws -> T { try JSONDecoder().decode(T.self, from: Data(contentsOf: folder.appending(path: path))) }

    /// A bank's instructions for the AI, each under its own name.
    func rules(_ id: String) throws -> [String: String] { try (read("\(id)/rules.json") as [String: [String]]).mapValues { $0.joined(separator: "\n") } }
    func stories(_ bank: Bank) throws -> [Story] { try read("\(bank.id)/stories.json") }

    /// What there is to choose from. Cards are dealt fresh each time.
    func offers(_ bank: Bank) throws -> [Offer] {
        switch bank.source {
        case .typed: return try (read("\(bank.id)/ideas.json") as [StoryIdea]).map { Offer(id: $0.id, title: $0.idea, line: "") }
        case .library: return try stories(bank).map { Offer(id: $0.id, title: $0.title, line: "\($0.author), \($0.year). \($0.logline)") }
        case .plays: return try (read("\(bank.id)/plays.json") as [Play]).map { Offer(id: $0.id, title: $0.title, line: "\($0.where). \($0.announce)") }
        case .dealt:
            let deck: Deck = try read("\(bank.id)/deck.json"), hands = [deck.who, deck.does, deck.what, deck.where].map { $0.shuffled() }
            return (0..<3).filter { n in hands.allSatisfy { $0.count > n } }.map { n in
                let title = "\(hands[0][n]) \(hands[1][n]) \(hands[2][n]).", place = hands[3][n]
                return Offer(id: hands.map { $0[n] }.joined(separator: "|"), title: title.prefix(1).uppercased() + title.dropFirst(), line: "The place: \(place).")
            }
        }
    }

    /// The material behind a choice: an offer's id, or the words someone typed. `run` picks a play's passage; nil is luck.
    func material(_ bank: Bank, _ choice: String, run: Int? = nil) throws -> Material {
        switch bank.source {
        case .typed: return .idea(try (read("\(bank.id)/ideas.json") as [StoryIdea]).first { $0.id == choice }?.idea ?? choice)
        case .dealt:
            let card = choice.split(separator: "|")
            guard card.count == 4 else { throw Trouble(words: "That card is not in the deck.") }
            return .idea("The person: \(card[0]). What they do: this person \(card[1]) \(card[2]). The place: \(card[3]).")
        case .library:
            guard let story = try stories(bank).first(where: { $0.id == choice }) else { throw Trouble(words: "That story is not on this phone.") }
            return .story(story)
        case .plays:
            guard let play = try (read("\(bank.id)/plays.json") as [Play]).first(where: { $0.id == choice }) else { throw Trouble(words: "That scene is not on this phone.") }
            return .play(play, run: run ?? .random(in: play.runs.indices))
        }
    }
}
