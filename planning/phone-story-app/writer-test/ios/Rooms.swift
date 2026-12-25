// The quiet sound of a place, under a whole scene, so voices stop sounding as if they were recorded in nothing.
import Foundation

enum Rooms {
    private static let table: [(name: String, words: [String])] = [
        ("rain", ["rain", "storm", "stormy", "rainy", "downpour"]),
        ("sea", ["lighthouse", "sea", "ocean", "beach", "shore", "harbor", "dock", "pier", "coast", "cove", "boat", "ship", "island", "coastal", "cliff"]),
        ("hum", ["kitchen", "diner", "bakery", "restaurant", "laboratory", "lab", "hospital", "office", "engine", "station", "submarine", "spaceship", "studio", "deck", "bridge", "factory", "basement", "bunker", "shop", "store"]),
        ("night", ["garden", "forest", "woods", "field", "farm", "porch", "park", "swamp", "graveyard", "cemetery", "camp", "campfire", "yard", "village"]),
        ("wind", ["mountain", "desert", "tower", "attic", "rooftop", "roof", "moor", "hill", "cave", "castle", "ruins", "road", "hilltop"]),
        ("city", ["street", "alley", "city", "apartment", "bar", "cafe", "hotel", "market", "train", "subway", "downtown"])]

    /// The sound that suits a place; a plain quiet room when nothing else fits.
    static func name(for place: String) -> String {
        let said = place.lowercased().split { !$0.isLetter }.map(String.init)
        return table.first { row in row.words.contains { key in said.contains { $0 == key || $0 == key + "s" } } }?.name ?? "room"
    }

    /// Lays one place's sound over `from..<to`, fading in and out, at the loudness asked for.
    static func add(_ name: String, to out: inout [Float], from: Int, to end: Int, level: Float, dice: inout Score.Dice) {
        let n = min(end, out.count) - from, rate = Float(Score.rate), fade = 1.2 * rate
        guard from >= 0, n > Int(rate) else { return }
        var low: Float = 0, lower: Float = 0, body: Float = 0, drop: Float = 0, turn: Float = 0, sum: Float = 0
        var made = [Float](repeating: 0, count: n)
        func wave(_ every: Float, _ t: Float) -> Float { 0.5 + 0.5 * sinf(2 * .pi * t / every) }
        for i in 0..<n {
            let t = Float(i) / rate, hiss = dice.noise()
            func soft(_ keep: Float) -> Float { low += (hiss - low) * keep; lower += (low - lower) * keep; return lower }
            let v: Float
            switch name {
            case "sea": v = soft(0.16) * (0.35 + powf(wave(7.3, t), 2) + 0.6 * powf(wave(11.9, t + 3), 2))
            case "rain":
                if dice.pick(260) == 0 { drop = 0.5 }   // single drops over the wash
                drop *= 0.985
                v = (hiss - soft(0.5)) * 0.30 + lower * 0.35 + hiss * drop * 0.6
            case "wind": v = soft(0.045 + 0.02 * wave(9.1, t)) * (0.4 + wave(6.7, t) * wave(15.3, t + 2) * 1.6)
            case "night":   // crickets: three quick chirps, then a rest
                let beat = t.truncatingRemainder(dividingBy: 1.3)
                turn += 2 * .pi * 4150 / rate; if turn > 2 * .pi { turn -= 2 * .pi }
                v = soft(0.06) * 0.5 + (beat < 0.42 ? sinf(turn) * powf(abs(sinf(beat / 0.14 * .pi)), 2) * 0.035 : 0)
            case "city": v = soft(0.03) * (0.6 + powf(wave(8.7, t), 3) * 1.4)
            case "hum":
                turn += 2 * .pi * 120 / rate; if turn > 2 * .pi { turn -= 2 * .pi }
                v = soft(0.10) * 0.35 + (sinf(turn) + 0.5 * sinf(2 * turn) + 0.2 * sinf(3 * turn)) * 0.035
            default: v = soft(0.07) * 0.5
            }
            body += (v - body) * 0.008   // take out the rumble no phone can play
            made[i] = v - body
            sum += made[i] * made[i]
        }
        let scale = level / max((sum / Float(n)).squareRoot(), 1e-6)
        for i in 0..<n { out[from + i] += made[i] * scale * min(1, Float(i) / fade, Float(n - i) / fade) }
    }
}
