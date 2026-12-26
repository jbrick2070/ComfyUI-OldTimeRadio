// Writes shows with the Mac's own copy of Apple's model, to read them without a phone:
//   swiftc -parse-as-library ../ios/{Script,Ledger,Visuals,Casting,Banks,Feeds,OwnBanks,Writers,StoryLoop,Pronounce,Score,Band,Magenta,Sound,Loudness,Rooms}.swift tryout.swift -o /tmp/tryout
//   /tmp/tryout ../banks classics monkeys_paw        (or "all" for everything a bank offers)
import Foundation
import FoundationModels

@MainActor @main struct Tryout {
    static func main() async {
        let words = CommandLine.arguments, banks = Banks(URL(filePath: words[1]), cache: .temporaryDirectory.appending(path: "news"))
        if words[3] == "bake" {   // saves a news bank's free-to-keep items for when there is no internet
            let home = URL(filePath: words[1]).appending(path: words[2]), list = try! JSONDecoder().decode(FeedList.self, from: Data(contentsOf: home.appending(path: "feeds.json")))
            let items = await Wire.latest(list.feeds.filter { $0.keep == true }), pen = JSONEncoder()
            pen.outputFormatting = [.prettyPrinted, .withoutEscapingSlashes, .sortedKeys]
            for one in items { print("- \(one.title) | \(one.outlet) | \(one.date) | \(one.text.count)\n    \(one.fact)") }
            if !items.isEmpty { try! pen.encode(items).write(to: home.appending(path: "saved.json")) }
            return
        }
        guard let bank = banks.bank(words[2]) else { return print("no such bank \(banks.faults)") }
        if words[3] == "live" { print("live \(await banks.refresh(bank))"); for one in try! banks.news(bank) { print("- \(one.title) | \(one.outlet) | \(one.date) | \(one.text.count)\n    \(one.fact)") }; return }
        let model = SystemLanguageModel(guardrails: .permissiveContentTransformations)
        var quiet = false
        let room = WriterRoom(banks: banks) { rules, request, lines in
            let start = Date(); var text = ""
            for try await part in LanguageModelSession(model: model, instructions: rules).streamResponse(to: request, options: GenerationOptions(maximumResponseTokens: 900)) {
                text = part.content
                if let lines, StoryText.enough(text, limit: lines) != nil || StoryText.beforeStutter(text) != nil { break }
            }
            if !quiet { print(String(format: "    (reply %.1f s, %d lines)", Date().timeIntervalSince(start), text.split(separator: "\n").count)) }
            return text
        }
        let all = (try? banks.offers(bank)) ?? []
        for choice in words[3] == "all" ? all.map(\.id) : [words[3]] {
            do {
                let material = try banks.material(bank, choice)
                var (script, flag) = try await room.write(bank, material) { event in
                    if case .redo(let n, let why) = event { print("    (redo \(n): \(why))") }
                }
                quiet = true; script = await room.paint(script); quiet = false
                print("\n===== \(script.title) [\(script.bank)] music \(script.music) flag '\(flag)' fault \(script.fault ?? "none")\n\(script.opening)")
                for one in script.cast { print("  \(one.name) (\(one.gender)): \(one.look ?? "?")") }
                for (n, scene) in script.scenes.enumerated() {
                    print("\n--- \(n + 1). \(scene.place) | \(scene.picture) | \(scene.object) | close-up: \(scene.rows.contains { !$0.speaker.isEmpty && Director.mentions($0.text, scene.object) })")
                    for row in scene.rows { print(row.speaker.isEmpty ? "[\(row.text)]" : "\(row.speaker): \(row.text)") }
                }
                print(script.closing)
            } catch { print("FAILED \(choice): \(error.localizedDescription)") }
        }
    }
}
