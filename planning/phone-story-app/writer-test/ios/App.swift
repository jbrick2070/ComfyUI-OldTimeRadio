// Opens the front door (Workshop.swift). Launched with "prompts", it runs the shared story prompts on Apple's on-device model, twice each, and
// saves the replies to Documents/results.json. Launched with "loop", it writes each
// idea of the My story bank through StoryLoop.swift instead. Launched with "voices", it reads
// voice_script.json aloud into Documents/voices.wav. A test tool, not the product.
import SwiftUI
import FoundationModels

struct StoryPrompt: Codable { let id: String; let text: String }
struct StoryResult: Codable {
    let id: String; let run: Int; let seconds: Double
    let firstTextSeconds: Double?; let text: String; let error: String?
}

@main struct WriterTestApp: App {
    #if canImport(SherpaOnnxC)
    @UIApplicationDelegateAdaptor(Turning.self) private var turning
    #endif
    var body: some Scene {
        WindowGroup {
            #if canImport(SherpaOnnxC)
            let tests: Set = ["prompts", "loop", "voices", "foreign", "kokoro", "magenta"]
            if tests.isDisjoint(with: CommandLine.arguments) { Workshop().font(Face.narrow ? Face.text(.body) : nil) } else { ContentView() }
            #else
            ContentView()
            #endif
        }
    }
}

struct ContentView: View {
    @State private var log = "Starting"
    var body: some View {
        ScrollView { Text(log).font(.callout).padding().textSelection(.enabled) }
            .task { await runAll() }
    }

    @MainActor private func runAll() async {
        UIApplication.shared.isIdleTimerDisabled = true
        defer { UIApplication.shared.isIdleTimerDisabled = false }
        if CommandLine.arguments.contains("foreign") { log = await runForeign(); return }
        #if canImport(SherpaOnnxC)
        if CommandLine.arguments.contains("kokoro") { log = await runKokoro(); return }
        if CommandLine.arguments.contains("magenta") { log = await runMagenta(); return }
        #endif
        if CommandLine.arguments.contains("voices") { log = await runVoices(); return }
        let output = URL.documentsDirectory.appending(path: "results.json")
        try? FileManager.default.removeItem(at: output)
        let model = SystemLanguageModel(guardrails: .permissiveContentTransformations)
        print("AVAILABILITY \(model.availability)")
        log = "Availability: \(model.availability)"
        guard case .available = model.availability else { print("TEST_DONE"); return }
        print("CONTEXT \(model.contextSize)")
        if #available(iOS 27.0, *) { print("MODEL \(model.variant.displayName)") }
        print("SYSTEM \(UIDevice.current.systemVersion)")
        if CommandLine.arguments.contains("loop") { await runLoop(model); return }
        guard let url = Bundle.main.url(forResource: "prompts", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let prompts = try? JSONDecoder().decode([StoryPrompt].self, from: data) else {
            print("NO_PROMPTS"); print("TEST_DONE"); return
        }
        var results: [StoryResult] = []
        for run in 1...2 {
            for prompt in prompts {
                let start = Date()
                var first: Double?
                var text = ""
                var failure: String?
                do {
                    for try await part in LanguageModelSession(model: model).streamResponse(to: prompt.text) {
                        if first == nil { first = Date().timeIntervalSince(start) }
                        text = part.content
                    }
                } catch { failure = String(describing: error) }
                let result = StoryResult(id: prompt.id, run: run, seconds: Date().timeIntervalSince(start),
                                         firstTextSeconds: first, text: text, error: failure)
                results.append(result)
                log += "\n\n\(prompt.id) run \(run), \(Int(result.seconds)) s\n\(failure ?? text)"
                if let line = try? JSONEncoder().encode(result) { print("RESULT " + String(decoding: line, as: UTF8.self)) }
            }
        }
        do {
            try JSONEncoder().encode(results).write(to: output, options: .atomic)
            print("SAVED \(results.count)")
        } catch { print("SAVE_FAILED \(error)") }
        print("TEST_DONE")
    }

    @MainActor private func runLoop(_ model: SystemLanguageModel) async {
        guard let bank = Banks.shared.bank("my_story"), let ideas = try? Banks.shared.offers(bank).map({ StoryIdea(id: $0.id, idea: $0.title) }),
              let rules = try? Banks.shared.rules(bank), let plan = rules["plan"], let act = rules["act"] else {
            print("NO_IDEAS"); print("TEST_DONE"); return
        }
        let options = GenerationOptions(maximumResponseTokens: 600)
        // "loop" runs every idea once; "loop 1_lighthouse 4" runs that one four times.
        let extra = Array(CommandLine.arguments.drop { $0 != "loop" }.dropFirst())
        let chosen = extra.isEmpty ? ideas : ideas.filter { $0.id == extra[0] }
        let runs = extra.count > 1 ? Int(extra[1]) ?? 1 : 1
        for (idea, run) in chosen.flatMap({ idea in (1...max(runs, 1)).map { (idea, $0) } }) {
            let result = await writeStory(id: idea.id, idea: idea.idea, run: run, planRules: plan, actRules: act) { rules, request, lines in
                var text = ""
                for try await part in LanguageModelSession(model: model, instructions: rules).streamResponse(to: request, options: options) {
                    text = part.content
                    // Stop once it has said enough or got stuck, not at the length limit.
                    if let lines, StoryText.enough(text, limit: lines) != nil || StoryText.beforeStutter(text) != nil { break }
                }
                return text
            }
            log += "\n\n\(result.plan?.title ?? idea.id), \(Int(result.seconds)) s \(result.error ?? "")\n"
                + result.rows.map { $0.speaker.isEmpty ? "[\($0.text)]" : "\($0.speaker): \($0.text)" }.joined(separator: "\n")
            if let line = try? JSONEncoder().encode(result) { print("RESULT " + String(decoding: line, as: UTF8.self)) }
        }
        print("TEST_DONE")
    }
}
