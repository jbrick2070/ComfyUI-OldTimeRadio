// Pictures of a kept show, drawn by the app's own projector, to look at on the Mac: stills <item.json> <out.png> [wide|square] [first shot] [every] [look]
// A look with paintings needs them in the show's folder, from paint.swift or from a phone.
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

@main struct Stills {
    struct Kept: Decodable { let title: String, seconds: Double, cues: [Cue], script: Script?, sheet: SoundSheet? }
    static func main() async throws {
        let words = CommandLine.arguments, item = try JSONDecoder().decode(Kept.self, from: Data(contentsOf: URL(filePath: words[1])))
        let square = words.count > 3 && words[3] == "square", first = words.count > 4 ? Int(words[4])! : 0, every = words.count > 5 ? Int(words[5])! : 1
        let folder = URL(filePath: words[1]).deletingLastPathComponent(), look = words.count > 6 ? words[6] : ""
        let art = (try? JSONDecoder().decode([Picture].self, from: Data(contentsOf: folder.appending(path: "art/\(look)/pictures.json")))) ?? []
        let sheet = Director.sheet(item.script, item.cues).with(art, look: look) { FileManager.default.fileExists(atPath: folder.appending(path: $0).path) }, reel = Reel(title: item.title, script: item.script, cues: item.cues, sheet: item.sheet, visuals: sheet, seconds: item.seconds, makers: [Credit(job: "Voices by", name: "Kokoro-82M")], shape: square ? .square : .wide)
        let show = Showing(title: item.title, script: item.script, cues: item.cues, visuals: sheet, reel: reel, folder: folder, loud: (0..<Int(reel.seconds * 30)).map { Float(abs(sin(Double($0) * 0.7))) })
        let projector = Projector(show, looks: Looks(try Data(contentsOf: URL(filePath: "../looks.json"))))
        let w = square ? 720 : 960, h = square ? 720 : 540, across = square ? 4 : 3, down = square ? 3 : 4
        let picks = Array(stride(from: first, to: reel.parts.count, by: every).prefix(across * down))
        let page = Projector.context(w * across, h * down)!
        var spent = 0.0
        for (i, n) in picks.enumerated() {
            let part = reel.parts[n], at = n == reel.parts.count - 1 ? reel.seconds - 0.5 : part.start + (part.end - part.start) * 0.6
            let one = Projector.context(w, h)!; await projector.ready(at: at); projector.draw(one, CGSize(width: w, height: h), at: at)
            let began = Date(); for k in 0..<5 { projector.draw(one, CGSize(width: w, height: h), at: at + Double(k) * 0.01) }; spent += Date().timeIntervalSince(began) / 5
            page.at(Double(i % across * w), Double((i / across + 1) * h), scale: 1, -1) { page.draw(one.makeImage()!, in: CGRect(x: 0, y: 0, width: w, height: h)) }
        }
        print("\(item.title): drawn by \(Set(projector.stagesUsed).sorted()), \(reel.parts.count) shots, \(String(format: "%.1f", spent / Double(max(1, picks.count)) * 1000)) ms a picture")
        let out = CGImageDestinationCreateWithURL(URL(filePath: words[2]) as CFURL, UTType.jpeg.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(out, page.makeImage()!, nil); CGImageDestinationFinalize(out)
    }
}
