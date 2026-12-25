// Runs the shared story prompts on Apple's on-device model, twice each, and
// saves the replies to Documents/results.json. Launched with "loop", it writes each
// idea in ideas.json through StoryLoop.swift instead. A test tool, not the product.
import SwiftUI
import FoundationModels

struct StoryPrompt: Codable { let id: String; let text: String }
struct StoryIdea: Codable { let id: String; let idea: String }
struct StoryResult: Codable {
    let id: String; let run: Int; let seconds: Double
    let firstTextSeconds: Double?; let text: String; let error: String?
}

@main struct WriterTestApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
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
        guard let url = Bundle.main.url(forResource: "ideas", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let ideas = try? JSONDecoder().decode([StoryIdea].self, from: data) else {
            print("NO_IDEAS"); print("TEST_DONE"); return
        }
        let options = GenerationOptions(maximumResponseTokens: 600)
        for idea in ideas {
            let result = await writeStory(id: idea.id, idea: idea.idea, run: 1) { rules, request in
                try await LanguageModelSession(model: model, instructions: rules).respond(to: request, options: options).content
            }
            log += "\n\n\(result.plan?.title ?? idea.id), \(Int(result.seconds)) s \(result.error ?? "")\n"
                + result.rows.map { $0.speaker.isEmpty ? "[\($0.text)]" : "\($0.speaker): \($0.text)" }.joined(separator: "\n")
            if let line = try? JSONEncoder().encode(result) { print("RESULT " + String(decoding: line, as: UTF8.self)) }
        }
        print("TEST_DONE")
    }
}
