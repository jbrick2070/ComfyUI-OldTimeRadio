// Makes a short movie of a kept show on the Mac and checks that it matches what the screen would draw: film <folder of the show> <out.mp4> [seconds] [wide|tall|square] [look]
import AVFoundation
import CoreGraphics
import Foundation

@main struct Film {
    struct Kept: Decodable { let title: String, seconds: Double, cues: [Cue], script: Script?, sheet: SoundSheet? }
    static func main() async throws {
        let words = CommandLine.arguments, folder = URL(filePath: words[1]), out = URL(filePath: words[2]), length = words.count > 3 ? Double(words[3])! : 20
        let item = try JSONDecoder().decode(Kept.self, from: Data(contentsOf: folder.appending(path: "item.json")))
        func file(_ names: [String]) -> URL? { names.map { folder.appending(path: $0) }.first { FileManager.default.fileExists(atPath: $0.path) } }
        guard let sound = file(["sound.wav", "sound.m4a"]) else { print("no sound"); return }
        let look = words.count > 5 ? words[5] : "", art = (try? JSONDecoder().decode([Picture].self, from: Data(contentsOf: folder.appending(path: "art/\(look)/pictures.json")))) ?? []
        let sheet = Director.sheet(item.script, item.cues).with(art, look: look) { FileManager.default.fileExists(atPath: folder.appending(path: $0).path) }, reel = Reel(title: item.title, script: item.script, cues: item.cues, sheet: item.sheet, visuals: sheet, seconds: item.seconds, shape: Shape(rawValue: words.count > 4 ? words[4] : "wide") ?? .wide), looks = Looks(try Data(contentsOf: URL(filePath: "../looks.json")))
        let show = Showing(title: item.title, script: item.script, cues: item.cues, visuals: sheet, reel: reel, folder: folder, loud: Mouths.read(voices: file(["voices.wav", "voices.m4a"]), sound: sound, cues: item.cues))
        let began = Date(); try await MovieMaker.make(show, looks: looks, sound: sound, to: out, length: length, captions: true)
        let asset = AVURLAsset(url: out), took = Date().timeIntervalSince(began), seconds = try await asset.load(.duration).seconds, audio = try await asset.loadTracks(withMediaType: .audio).count
        let shots = AVAssetImageGenerator(asset: asset); shots.requestedTimeToleranceBefore = .zero; shots.requestedTimeToleranceAfter = .zero
        let projector = Projector(show, looks: looks); var worst = 0.0
        for n in [15, Int(length * 15), Int(length * 30) - 10] {
            let image = try await shots.image(at: CMTime(value: CMTimeValue(n), timescale: 30)).image, w = image.width, h = image.height
            let a = Projector.context(w, h)!, b = Projector.context(w, h)!
            a.at(0, Double(h), scale: 1, -1) { a.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h)) }; await projector.ready(at: Double(n) / 30); projector.draw(b, CGSize(width: w, height: h), at: Double(n) / 30)
            let x = a.data!.assumingMemoryBound(to: UInt8.self), y = b.data!.assumingMemoryBound(to: UInt8.self), count = a.bytesPerRow * h
            worst = max(worst, stride(from: 0, to: count, by: 7).reduce(0.0) { $0 + abs(Double(x[$1]) - Double(y[$1])) } / Double(count / 7))
        }
        print("FILM '\(item.title)' drawn by \(Set(projector.stagesUsed).sorted()), \(seconds) s, \(audio) sound track, made in \(String(format: "%.1f", took)) s, differs from the screen by \(String(format: "%.2f", worst)) of 255 at most")
    }
}
