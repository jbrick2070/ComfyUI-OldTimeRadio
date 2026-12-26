// Where the app starts. A bench build (-D BENCH) also takes test words when it is launched; the store build has none of that in it.
import SwiftUI

@main struct WriterTestApp: App {
    @UIApplicationDelegateAdaptor(Turning.self) private var turning
    var body: some Scene {
        WindowGroup {
            #if BENCH
            let tests: Set = ["prompts", "loop", "voices", "foreign", "kokoro", "magenta"]
            if CommandLine.arguments.contains("snap") { Color.black.task { await snap(Workshop()) } } else if tests.isDisjoint(with: CommandLine.arguments) { Workshop().font(Face.narrow ? Face.text(.body) : nil) } else { ContentView() }
            #else
            Workshop()
            #endif
        }
    }
}

/// The words a test was launched with, and none at all in the store build, which also keeps quiet about people's stories.
#if BENCH
enum Trial { static let words = CommandLine.arguments }
#else
enum Trial { static let words: [String] = [] }
func print(_ text: @autoclosure () -> String) {}
#endif
