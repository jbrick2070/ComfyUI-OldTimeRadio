// Where stories come from. Each source bank is a row in banks/banks.json naming a source, which gets the material, and a
// writer, which turns it into a script. Adding a bank with a source and writer that exist needs no change here or on any screen.
import Foundation

struct Bank: Codable, Identifiable, Sendable, Equatable {
    enum Source: String, Codable, Sendable { case typed, dealt, library, plays, feed }
    enum Writer: String, Codable, Sendable { case drama, verbatim; var usesAI: Bool { self != .verbatim } }
    let id: String, name: String, line: String, icon: String
    let source: Source, writer: Writer
    let makes: Set<String>      // the makers that offer it: radio, video, audio
    let prompt: String, credit: String
    var rules: String? = nil    // the bank whose instructions it uses, when it has none of its own
}

/// Something a source offers to start from: an idea, a card, a story or a scene.
struct Offer: Identifiable, Sendable, Equatable { let id: String, title: String, line: String }

/// What a source hands a writer.
enum Material: Sendable { case idea(String), story(Story), play(Play, run: Int), news(News, shape: String) }

/// A classic, cut into scenes once on a computer by banks/make_library.py, or a script someone wrote. `text` is the author's own.
struct Story: Codable, Sendable {
    struct Scene: Codable, Sendable { let place: String, picture: String, object: String, bridge: String, text: String, rows: [ScriptRow] }   // bridge: what happened since the last scene. rows: the text cut for radio
    let id: String, title: String, author: String, year: String, logline: String, music: String
    var cast: [CastMember], scenes: [Scene]
    var own: Bool? = nil   // written by the person holding the phone
}

/// A play scene, already cut into lines. Each run is a first and last speech that make a good passage.
struct Play: Codable, Sendable {
    struct Speech: Codable, Sendable { let who: String, lines: [String] }
    let id: String, title: String, `where`: String, place: String, picture: String, object: String, music: String, announce: String
    let cast: [CastMember], speeches: [Speech], runs: [[Int]]
}

struct StoryIdea: Codable, Sendable { let id: String; let idea: String }

/// The one thing this app will not make. Everything else is up to whoever holds the phone.
enum Refused {
    static func why(_ asked: String) -> String? {
        asked.range(of: #"\bporn(o|os|s|y|ography|ographic|star|stars)?\b"#, options: [.regularExpression, .caseInsensitive]) == nil ? nil : "Porn is the one thing this app won’t make. Try another idea."
    }
}

struct Banks: Sendable {
    struct Trouble: LocalizedError { let words: String; var errorDescription: String? { words } }
    private struct Deck: Codable { let who: [String], does: [String], what: [String], `where`: [String] }

    @MainActor static private(set) var shared = load()
    static func load() -> Banks { Banks(Bundle.main.bundleURL.appending(path: "banks"), own: OwnBanks.folder, cache: .cachesDirectory.appending(path: "news")) }
    /// After a bank was added or deleted.
    @MainActor static func reload() { shared = load() }

    private(set) var all: [Bank] = []
    private(set) var faults: [String] = []   // banks that could not be used, and why; the rest still work
    let folder: URL, own: URL?, cache: URL?   // what comes with the app, what people added, and the latest news

    init(_ folder: URL, own: URL? = nil, cache: URL? = nil) {
        self.folder = folder; self.own = own; self.cache = cache
        guard let data = try? Data(contentsOf: folder.appending(path: "banks.json")), let file = try? JSONSerialization.jsonObject(with: data) as? [String: Any], let rows = file["banks"] as? [[String: Any]] else {
            faults = ["banks.json could not be read"]; return
        }
        let added = own.flatMap { try? FileManager.default.contentsOfDirectory(at: $0, includingPropertiesForKeys: [.creationDateKey]) } ?? []
        let age = { (url: URL) in (try? url.resourceValues(forKeys: [.creationDateKey]))?.creationDate ?? .distantPast }
        let mine = added.sorted { age($0) < age($1) }.compactMap { home -> [String: Any]? in
            guard let data = try? Data(contentsOf: home.appending(path: "bank.json")) else { return nil }
            var row = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
            row["id"] = home.lastPathComponent   // the folder is the name it is found by
            return row
        }
        for row in rows + mine {
            let name = row["id"] as? String ?? "a bank with no id"
            do {
                let bank = try JSONDecoder().decode(Bank.self, from: JSONSerialization.data(withJSONObject: row))
                guard !all.contains(where: { $0.id == bank.id }) else { throw Trouble(words: "there are two") }
                if bank.writer.usesAI, try rules(bank)["plan"] == nil { throw Trouble(words: "it has no plan rules") }
                if bank.source != .typed, try offers(bank).isEmpty { throw Trouble(words: "it has nothing to offer") }
                all.append(bank)
            } catch { faults.append("\(name): \(error)") }
        }
        if !faults.isEmpty { print("BANKS_LEFT_OUT \(faults)") }
    }

    func bank(_ id: String) -> Bank? { all.first { $0.id == id } }

    func isOwn(_ bank: Bank) -> Bool { bank.id.hasPrefix("own_") }

    private func read<T: Decodable>(_ path: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(contentsOf: (path.hasPrefix("own_") ? own ?? folder : folder).appending(path: path)))
    }

    /// A bank's instructions for the AI, each under its own name. A bank's plan says what is special about it; the form every
    /// plan is written in, and how an act is written, are shared.
    func rules(_ bank: Bank) throws -> [String: String] {
        let common = try shared(), mine = try sheet(bank.rules ?? bank.id)
        var out = common.merging(mine) { $1 }
        if let plan = mine["plan"], let form = common["form"] { out["plan"] = plan + "\n" + form }
        return out
    }
    func shared() throws -> [String: String] { try sheet("shared") }
    private func sheet(_ id: String) throws -> [String: String] { try (read("\(id)/rules.json") as [String: [String]]).mapValues { $0.joined(separator: "\n") } }

    /// The latest news this phone has for a bank, or what came with it.
    func news(_ bank: Bank) throws -> [News] {
        if let cache, let data = try? Data(contentsOf: cache.appending(path: "\(bank.id).json")), let items = try? JSONDecoder().decode([News].self, from: data), !items.isEmpty { return items }
        return try read("\(bank.id)/saved.json")
    }
    /// Gets today's news and keeps it. False when nothing came.
    func refresh(_ bank: Bank) async -> Bool {
        guard bank.source == .feed, let list: FeedList = try? read("\(bank.id)/feeds.json") else { return false }
        let items = await Wire.latest(list.feeds)
        guard !items.isEmpty, !Task.isCancelled else { return false }
        if let cache, let data = try? JSONEncoder().encode(items) {
            try? FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
            try? data.write(to: cache.appending(path: "\(bank.id).json"), options: .atomic)
        }
        return true
    }
    func stories(_ bank: Bank) throws -> [Story] { try read("\(bank.id)/stories.json") }

    /// What there is to choose from. Cards are dealt fresh each time.
    func offers(_ bank: Bank) throws -> [Offer] {
        switch bank.source {
        case .typed: return try (read("\(bank.id)/ideas.json") as [StoryIdea]).map { Offer(id: $0.id, title: $0.idea, line: "") }
        case .library: return try stories(bank).map { Offer(id: $0.id, title: $0.title, line: $0.own == true ? $0.author : "\($0.author), \($0.year). \($0.logline)") }
        case .feed: return try news(bank).map { Offer(id: $0.key, title: $0.title, line: [$0.outlet.prefix(1).uppercased() + $0.outlet.dropFirst(), $0.date].filter { !$0.isEmpty }.joined(separator: ", ")) }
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
        case .typed:
            let idea = try (read("\(bank.id)/ideas.json") as [StoryIdea]).first { $0.id == choice }?.idea ?? choice
            if let why = Refused.why(idea) { throw Trouble(words: why) }
            return .idea(idea)
        case .dealt:
            let card = choice.split(separator: "|")
            guard card.count == 4 else { throw Trouble(words: "That card is not in the deck.") }
            return .idea("The person: \(card[0]). What they do: this person \(card[1]) \(card[2]). The place: \(card[3]).")
        case .library:
            guard let story = try stories(bank).first(where: { $0.id == choice }) else { throw Trouble(words: "That story is not on this phone.") }
            return .story(story)
        case .feed:   // the list may have been replaced by newer news since it was shown
            guard let item = try (news(bank) + (read("\(bank.id)/saved.json") as [News])).first(where: { $0.key == choice || $0.link == choice }) else { throw Trouble(words: "That headline is gone. Pick another.") }
            return .news(item, shape: (try read("\(bank.id)/feeds.json") as FeedList).shapes.randomElement() ?? "")
        case .plays:
            guard let play = try (read("\(bank.id)/plays.json") as [Play]).first(where: { $0.id == choice }) else { throw Trouble(words: "That scene is not on this phone.") }
            return .play(play, run: run ?? .random(in: play.runs.indices))
        }
    }
}
