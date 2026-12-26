// The ways a show can look. A look is a row in looks.json that joins parts the app has: a stage, and makers that each say what they need and
// what they make. A new look from existing parts needs no code here. A new model is one more maker. Same idea as Old Time Radio's video engines.
import Foundation

/// What can pass from one maker to the next. Every show starts with its words and its voices.
enum Port: String, Codable, Sendable { case words, voice, still, depth, mouth, clip }
struct MakerPlug: Sendable { let needs: Set<Port>, makes: Port }

/// The parts that are really in the app. A row in looks.json may name one before it is built; that look is then left out, and says why.
enum Plugs {
    static let makers: [String: MakerPlug] = ["mini": MakerPlug(needs: [.words], makes: .still), "nano": MakerPlug(needs: [.words], makes: .still), "nitro": MakerPlug(needs: [.words], makes: .still)]
    static let stages: [String: Set<String>] = ["shadow": [], "panels": ["place", "person"]]   // each stage, and the slots a look must fill for it
    static func stage(_ name: String, _ show: Showing) -> (any Stage)? { switch name { case "shadow": Shadow(show); case "panels": Panels(show); default: nil } }
}

struct Look: Codable, Identifiable, Sendable, Equatable {
    struct Step: Codable, Sendable, Equatable {
        let slot: String, maker: String
        var from: [String]? = nil    // earlier slots it works on
        var say: String? = nil       // what the maker is told, with the show's own words where {words} stands
        var thing: String? = nil     // the same, for somebody in the cast who is not a person
    }
    let id: String, name: String, line: String, stage: String
    var backup: String? = nil      // the look that stands in when a picture cannot be made
    let steps: [Step]
}

struct Looks: Sendable {
    private(set) var all: [Look] = []
    private(set) var faults: [String] = []   // looks that cannot be used, and why; the rest still work

    static let shared = Looks((try? Data(contentsOf: Bundle.main.bundleURL.appending(path: "looks.json"))) ?? Data())

    init(_ data: Data, makers: [String: MakerPlug] = Plugs.makers, stages: [String: Set<String>] = Plugs.stages) {
        guard let file = try? JSONSerialization.jsonObject(with: data) as? [String: Any], let rows = file["looks"] as? [[String: Any]] else { faults = ["looks.json could not be read"]; return }
        for row in rows {
            let name = row["id"] as? String ?? "a look with no id"
            do {
                let look = try JSONDecoder().decode(Look.self, from: JSONSerialization.data(withJSONObject: row))
                if let why = all.contains(where: { $0.id == look.id }) ? "there are two" : Self.fault(look, makers, stages) { faults.append("\(name): \(why)") } else { all.append(look) }
            } catch { faults.append("\(name): \(error)") }
        }
        // A look whose backup was left out would have nothing to fall back on, and leaving it out may strand another.
        while let lost = all.firstIndex(where: { look in look.backup.map { backup in backup == look.id || !all.contains { $0.id == backup } } ?? false }) {
            faults.append("\(all[lost].id): its backup “\(all[lost].backup!)” cannot be used"); all.remove(at: lost)
        }
    }
    func look(_ id: String) -> Look? { all.first { $0.id == id } }

    private static func fault(_ look: Look, _ makers: [String: MakerPlug], _ stages: [String: Set<String>]) -> String? {
        guard let wants = stages[look.stage] else { return "its stage “\(look.stage)” is not in the app" }
        var made: [String: Port] = [:]
        for step in look.steps {
            guard let maker = makers[step.maker] else { return "its maker “\(step.maker)” is not in the app" }
            if made[step.slot] != nil { return "“\(step.slot)” is made twice" }
            if let early = step.from?.first(where: { made[$0] == nil }) { return "“\(step.slot)” is made from “\(early)”, which is not made yet" }
            let has = Set((step.from ?? []).compactMap { made[$0] }).union([.words, .voice])
            if let lacks = maker.needs.subtracting(has).map(\.rawValue).sorted().first { return "“\(step.maker)” needs a \(lacks) and is not given one" }
            if [step.say, step.thing].contains(where: { $0?.contains("{words}") == false }) { return "what it says for “\(step.slot)” has no {words}" }
            made[step.slot] = maker.makes
        }
        if let empty = wants.subtracting(made.keys).sorted().first { return "nothing makes its “\(empty)”" }
        return nil
    }
}
