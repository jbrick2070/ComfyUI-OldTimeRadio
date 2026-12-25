// Sets every finished show to one loudness, the way broadcasters measure it (ITU-R BS.1770).
import Foundation

enum Loudness {
    /// Podcasts aim for -16 LUFS in stereo.
    static let target = -16.0
    static let ceiling: Float = 0.84   // -1.5 dB, leaving room for peaks between samples

    /// The loudness of a show, in LUFS. Pauses are left out, as the standard asks.
    static func measure(_ x: Clip, rate: Double = 48000) -> Double {
        let a = tenths(x.left, rate: rate), b = tenths(x.right, rate: rate)
        return gated(zip(a, b).map { $0 + $1 })
    }

    /// The power in each tenth of a second of one channel, as the ear hears it.
    private static func tenths(_ x: [Float], rate: Double) -> [Double] {
        // The standard's two filters, worked out for this sample rate: a treble lift, then a bass cut.
        func pass(f: Double, q: Double, lift: Double?) -> [Double] {
            let k = tan(.pi * f / rate), a0 = 1 + k / q + k * k
            guard let lift else { return [1, -2, 1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0] }
            let high = pow(10, lift / 20), band = pow(high, 0.4996667741545416)
            return [(high + band * k / q + k * k) / a0, 2 * (k * k - high) / a0, (high - band * k / q + k * k) / a0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
        }
        let a = pass(f: 1681.974450955533, q: 0.7071752369554196, lift: 3.999843853973347), b = pass(f: 38.13547087602444, q: 0.5003270373238773, lift: nil)
        let tenth = Int(rate / 10)
        var tenths: [Double] = [], sum = 0.0, a1 = 0.0, a2 = 0.0, b1 = 0.0, b2 = 0.0
        for (i, v) in x.enumerated() {
            let v = Double(v), y = a[0] * v + a1
            a1 = a[1] * v - a[3] * y + a2; a2 = a[2] * v - a[4] * y
            let z = b[0] * y + b1
            b1 = b[1] * y - b[3] * z + b2; b2 = b[2] * y - b[4] * z
            sum += z * z
            if (i + 1) % tenth == 0 { tenths.append(sum / Double(tenth)); sum = 0 }
        }
        return tenths
    }

    private static func gated(_ tenths: [Double]) -> Double {
        guard tenths.count > 3 else { return -70 }
        let blocks = (0...(tenths.count - 4)).map { tenths[$0..<($0 + 4)].reduce(0, +) / 4 }
        func lufs(_ power: Double) -> Double { -0.691 + 10 * log10(max(power, 1e-12)) }
        func mean(_ p: [Double]) -> Double { p.isEmpty ? 0 : p.reduce(0, +) / Double(p.count) }
        let heard = blocks.filter { lufs($0) > -70 }, floor = lufs(mean(heard)) - 10
        return lufs(mean(heard.filter { lufs($0) > floor }))
    }

    /// Turns a show up or down to the target. Loud moments are eased down just before they arrive, so nothing clips.
    static func set(_ x: Clip) -> Clip {
        var now = measure(x), up = 0.0, out = x
        guard now > -60 else { return x }
        for pass in 0..<3 where pass == 0 || abs(target - now) > 0.2 {   // always once, for the peaks; easing them costs a little loudness, so look again
            up = min(20, up + target - now)
            out = limit(x, by: Float(pow(10, up / 20)))
            now = measure(out)
        }
        return out
    }

    private static func limit(_ x: Clip, by gain: Float) -> Clip {
        var turn = zip(x.left, x.right).map { min(1, ceiling / max(max(abs($0), abs($1)) * gain, 1e-9)) }
        let ease = Float(pow(10, 6.0 / 20 / (0.004 * 48000))), back = Float(pow(10, 6.0 / 20 / (0.12 * 48000)))   // 6 dB in 4 ms, and back in 120 ms
        for i in turn.indices.dropLast().reversed() { turn[i] = min(turn[i], turn[i + 1] * ease) }
        for i in turn.indices.dropFirst() { turn[i] = min(turn[i], turn[i - 1] * back) }
        return Clip(left: zip(x.left, turn).map { $0 * gain * $1 }, right: zip(x.right, turn).map { $0 * gain * $1 })
    }
}
