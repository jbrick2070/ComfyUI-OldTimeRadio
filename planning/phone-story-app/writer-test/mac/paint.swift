// Paints a kept show on the Mac with the app's own painter: paint <folder of the show> <NanoDiffuser folder> [look]. Build it with paint.sh.
import CoreGraphics
import Foundation

@main struct Paint {
    struct Kept: Decodable { let title: String, cues: [Cue], script: Script? }
    static func main() throws {
        let words = CommandLine.arguments, folder = URL(filePath: words[1]), name = words.count > 3 ? words[3] : "painted"
        let item = try JSONDecoder().decode(Kept.self, from: Data(contentsOf: folder.appending(path: "item.json")))
        let looks = Looks(try Data(contentsOf: URL(filePath: CommandLine.arguments[0]).deletingLastPathComponent().appending(path: "looks.json")))
        guard let look = looks.look(name) else { return print("no such look \(looks.faults)") }
        let jobs = PaintRoom.jobs(Director.sheet(item.script, item.cues), item.script, look, maker: "nano"), art = "art/\(name)", began = Date()
        try FileManager.default.createDirectory(at: folder.appending(path: art), withIntermediateDirectories: true)
        var done: [Picture] = []
        try NanoPainter(folder: URL(filePath: words[2])).paint(jobs.map { ($0.words, UInt64($0.picture.seed)) }, tries: PaintRoom.tries, go: { true }) { n, image, seed, turn in
            var one = PaintRoom.finish(image, jobs[n])
            if !one.good, turn < PaintRoom.tries { print("again: \(jobs[n].picture.id)"); return false }
            one.picture.seed = Int(seed); one.picture.file = "\(art)/\(n).png"
            try PaintRoom.png(one.image)?.write(to: folder.appending(path: one.picture.file)); done.append(one.picture)
            print("\(one.good ? "ok" : "KEPT ANYWAY") \(one.picture.id), try \(turn), cut \(one.picture.cut.map(String.init) ?? "-"), face \(one.picture.face.map { String(format: "%.2f turn %.2f", $0.h, $0.turn) } ?? "-")")
            return true
        }
        try JSONEncoder().encode(done).write(to: folder.appending(path: "\(art)/pictures.json"))
        print("PAINTED '\(item.title)' \(done.count) of \(jobs.count) in \(String(format: "%.1f", Date().timeIntervalSince(began))) s")
    }
}
