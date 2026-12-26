// Which version this is, from one place: the file VERSION, which build.sh puts in the app. It is on the About page, in the phone's log, in every show and
// picture on the shelf, inside movies, and at the foot of scripts, so anything a person sends us says what made it.
import Foundation
import os

enum Release {
    private static func fact(_ key: String) -> String { Bundle.main.object(forInfoDictionaryKey: key) as? String ?? "" }
    static let name = fact("CFBundleDisplayName").isEmpty ? "Writer Test" : fact("CFBundleDisplayName")
    static let version = fact("CFBundleShortVersionString"), build = fact("CFBundleVersion")
    static let mark = fact("SourceMark")   // the exact source it was built from
    /// "1.0 (3)"
    static let number = "\(version) (\(build))"
    /// "Writer Test 1.0 (3) c301337d"
    static let line = [name, number, mark].filter { !$0.isEmpty }.joined(separator: " ")
    static func log() { Logger(subsystem: Bundle.main.bundleIdentifier ?? "app", category: "release").notice("\(line, privacy: .public)"); print("RELEASE \(line)") }
}
