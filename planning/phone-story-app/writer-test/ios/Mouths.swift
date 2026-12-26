// How loud the speaking voice is at every moment, so that a mouth opens on the words and shuts between them.
import AVFoundation

/// A mouth at one moment, every number 0 to 1.
struct Mouth: Equatable, Sendable { var open: Float = 0, round: Float = 0, shut: Float = 0 }

enum Mouths {
    /// 30 numbers a second for the whole show, 0 to 1. `voices` is the voices-only recording, where each row starts at its own `take`.
    /// Shows made before that was kept give the finished sound instead, music and all: rougher, but better than a still face.
    static func read(voices: URL?, sound: URL, cues: [Cue]) -> [Float] {
        let alone = voices.flatMap(beats)
        guard let heard = alone ?? beats(sound) else { return [] }
        return follow(heard, cues, alone: alone != nil)
    }

    /// Moves each row's loudness from the voices recording to where the row is heard. A quiet voice opens its mouth as wide as a loud one.
    static func follow(_ heard: [Float], _ cues: [Cue], alone: Bool) -> [Float] {
        var out = [Float](repeating: 0, count: Int(max(0, cues.map(\.end).max() ?? 0) * Showing.beats) + 1)
        for cue in cues where !cue.who.isEmpty && cue.end > cue.start {
            guard let from = alone ? cue.take : cue.start else { continue }
            let first = Int(cue.start * Showing.beats), count = min(Int((cue.end - cue.start) * Showing.beats), out.count - first), start = Int(from * Showing.beats)
            let row = (0..<max(0, count)).map { heard.indices.contains(start + $0) ? heard[start + $0] : 0 }, ranked = row.sorted()
            guard let top = ranked.isEmpty ? nil : ranked[min(ranked.count - 1, ranked.count * 9 / 10)], top > 0.002 else { continue }   // nothing was said, so the mouth stays shut
            let floor = alone ? top * 0.12 : ranked[ranked.count / 5]   // under music, the quietest fifth is the music
            var now: Float = 0
            for (i, level) in row.enumerated() { let want = min(1, max(0, (level - floor) / max(0.001, top - floor))); now += (want - now) * (want > now ? 0.75 : 0.5); out[first + i] = now }
        }
        return out
    }

    /// Loudness of a recording, 30 times a second.
    private static func beats(_ url: URL) -> [Float]? {
        guard let file = try? AVAudioFile(forReading: url), file.length > 0 else { return nil }
        let rate = file.processingFormat.sampleRate, block = AVAudioFrameCount(rate)
        guard let room = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: block) else { return nil }
        var out: [Float] = [], sum: Float = 0, count = 0, at = 0
        while file.framePosition < file.length, (try? file.read(into: room, frameCount: block)) != nil, room.frameLength > 0, let data = room.floatChannelData?[0] {
            for i in 0..<Int(room.frameLength) {
                sum += data[i] * data[i]; count += 1; at += 1
                if Double(at) >= Double(out.count + 1) * rate / Showing.beats { out.append((sum / Float(count)).squareRoot()); sum = 0; count = 0 }
            }
        }
        return out.isEmpty ? nil : out
    }
}
