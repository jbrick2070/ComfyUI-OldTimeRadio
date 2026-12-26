// Runs one contender on the Mac, in an app of its own: bench <folder of a show> <models folder> <contender> <where to put what it makes>
import Foundation

@main struct OnMac {
    static func main() async throws {
        let words = CommandLine.arguments
        guard words.count > 4 else { return print(Bench.all.map { "\(type(of: $0).round) \($0.id)" }.joined(separator: "\n")) }
        let show = try BenchShow(URL(filePath: words[1]), models: URL(filePath: words[2]), out: URL(filePath: words[4]))
        let score = await Bench.run(words[3], show)
        print("\(score.id): \(score.trouble.isEmpty ? String(format: "load %.0f ms, %.0f ms for %@, peak %d MB", score.load, score.run, score.per, score.peak) : "FAILED \(score.trouble)") \(score.marks) \(score.notes)")
    }
}
