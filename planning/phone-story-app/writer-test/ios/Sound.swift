// Takes 24 kHz sound to 48 kHz, and readies voices for the mix.
import Accelerate

enum Sound {
    /// Twice the sample rate, with nothing added: a smooth curve through the same points.
    static func double(_ x: [Float]) -> [Float] {
        guard !x.isEmpty else { return [] }
        let half = 63, n = 2 * half + 1
        let filter = (0..<n).map { k -> Float in
            let t = Double(k - half), wave = t == 0 ? 1 : sin(.pi * t / 2) / (.pi * t / 2)
            let edge = 0.42 + 0.5 * cos(.pi * t / Double(half)) + 0.08 * cos(2 * .pi * t / Double(half))
            return Float(wave * edge)
        }
        var spread = [Float](repeating: 0, count: 2 * x.count + 2 * half)
        for i in x.indices { spread[half + 2 * i] = x[i] }
        var out = [Float](repeating: 0, count: 2 * x.count)
        vDSP_conv(spread, 1, filter, 1, &out, 1, vDSP_Length(out.count), vDSP_Length(n))
        return out
    }

    /// Voices at 24 kHz in, ready for the mix at 48 kHz.
    /// Kokoro leaves a faint whine at exactly 4800 and 9600 Hz; two very narrow cuts take it out.
    static func voice(_ x: [Float]) -> [Float] { double(cut(9600, from: cut(4800, from: x))) }

    private static func cut(_ hz: Double, from x: [Float]) -> [Float] {
        let turn = 2 * Double.pi * hz / 24000, r = 1 - Double.pi * 40 / 24000, c = cos(turn)   // 40 Hz wide
        let gain = (1 - 2 * r * c + r * r) / (2 - 2 * c)
        var x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0
        return x.map { v in
            let v = Double(v), y = gain * (v - 2 * c * x1 + x2) + 2 * r * c * y1 - r * r * y2
            x2 = x1; x1 = v; y2 = y1; y1 = y
            return Float(y)
        }
    }
}
