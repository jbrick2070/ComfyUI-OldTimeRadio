// Telling the maker that the AI made something it should not have, without leaving the app. Apple and Google both ask for this wherever AI work is shown.
// A report goes to the same Google Form as Android's, which emails the maker. It is kept on the phone first, and leaves the phone once the form has it.
import Foundation

struct Report: Codable, Equatable, Sendable {
    var kind = "", words = "", thing = "Show", title = "", script = "", app = ""
    var from: String?, stopped: String?   // the page it came from, and what the filter had just said. Optional, so reports that an older version left waiting still open
    var subject: String { "Storyster report: \(kind)" }
    /// Exactly what is sent, as the page shows it.
    var text: String {
        ["Reason: \(kind.isEmpty ? "(pick one above)" : kind)", words, title.isEmpty ? "" : "\(thing): \(title)", from.map { "Sent from: \($0)" } ?? "", stopped.map { "The filter had just said: \($0)" } ?? "", "App: \(app)", String(script.prefix(12_000))].filter { !$0.isEmpty }.joined(separator: "\n\n")
    }
    static let kinds = ["Sexual", "Hateful or cruel", "Violent", "About a real person", "Dangerous advice", "False news", child, "Something else"]
    static let child = "A child is involved"
    /// What to ask for when the reason alone says too little to act on.
    var asks: String { kind == Self.child && words.isEmpty ? "Please say in a few words what happened, so it can be found and fixed. Describe it, and leave out the content itself." : "" }
}

/// Sends reports, and keeps the ones that could not go until there is a connection.
actor Reports {
    static let shared = Reports(file: .applicationSupportDirectory.appending(path: "reports.json"))
    /// Where the form is, and what it calls its two boxes.
    static let form = URL(string: "https://docs.google.com/forms/d/e/1FAIpQLSflyGKteKvxn6wSkR6g0aJb5DYs26-vEBFQaYgP8aj87RlyJw/formResponse")!
    private static let boxes = (subject: "entry.146325541", text: "entry.1910798184")
    struct Trouble: Error { let words: String }

    private let file: URL, form: URL
    private var going: Task<Void, Never>?
    init(file: URL, form: URL = Reports.form) { self.file = file; self.form = form }

    /// No file means nothing waits. A file that will not open right now throws, so it is never written over.
    private func kept() throws -> [Report] {
        guard FileManager.default.fileExists(atPath: file.path) else { return [] }
        let data = try Data(contentsOf: file)
        if let all = try? JSONDecoder().decode([Report].self, from: data) { return all }
        let aside = file.deletingPathExtension().appendingPathExtension("unread.json")   // from a version that wrote them another way
        try? FileManager.default.removeItem(at: aside); try FileManager.default.moveItem(at: file, to: aside)
        return []
    }
    var waiting: [Report] { (try? kept()) ?? [] }
    private func keep(_ all: [Report]) throws {
        if all.isEmpty { return try FileManager.default.removeItem(at: file) }
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONEncoder().encode(all).write(to: file, options: .atomic)
    }

    /// True when it has arrived, false when it waits on the phone for a connection. Throws when the phone could not even keep it.
    func send(_ report: Report) async throws -> Bool {
        try keep(kept() + [report])   // kept first, so closing the app cannot lose it
        await sendWaiting()
        return !waiting.contains(report)
    }
    /// Tries everything that waits once, oldest first. One the form turns down does not hold up the rest; with no connection it stops.
    func sendWaiting() async {
        if let going { await going.value }   // one round at a time, or a report could go twice
        if let going { return await going.value }   // somebody else began the next round, and it takes this one along
        guard !waiting.isEmpty else { return }
        let work = Task {
            defer { going = nil }
            for one in waiting {
                do {
                    try await post(one)
                    var all = try kept(); if let at = all.firstIndex(of: one) { all.remove(at: at) }
                    try keep(all); print("REPORT_SENT")
                } catch let no as Trouble { print("REPORT_WAITS \(no.words)") } catch { print("REPORT_WAITS \(error)"); return }
            }
        }
        going = work; await work.value
    }

    private func post(_ report: Report) async throws {
        var ask = URLRequest(url: form, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 15)
        ask.httpMethod = "POST"; ask.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        ask.httpBody = Data([(Self.boxes.subject, report.subject), (Self.boxes.text, report.text)].map { Self.safe($0) + "=" + Self.safe($1) }.joined(separator: "&").utf8)
        let line = URLSession(configuration: .ephemeral); defer { line.finishTasksAndInvalidate() }
        let answer = try await line.data(for: ask).1 as? HTTPURLResponse
        guard answer?.statusCode == 200 else { throw Trouble(words: "the form answered \(answer?.statusCode ?? 0)") }
        guard answer?.url?.path.hasSuffix("/formResponse") == true else { throw Trouble(words: "the form is closed") }   // a closed form also answers 200
    }
    /// Letters, digits and four marks go as they are. Everything else, "&", "+" and new lines too, is spelled out.
    static func safe(_ text: String) -> String { text.addingPercentEncoding(withAllowedCharacters: CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")) ?? "" }
}
