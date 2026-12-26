// How far away everything in a painted room is, read by Depth Anything V2 Small. With it the camera can move through the room: near things slide past
// far ones. It is read once for each room and kept beside the painting, so drawing never waits for the model, and a room without it just stays flat.
import CoreGraphics
import CoreML
import Foundation
import ImageIO
import Vision

/// 128 by 128 numbers from 0, far, to 1, near.
struct DepthMap: Sendable {
    static let side = 128
    let v: [UInt8]
    init?(_ file: URL) { guard let data = try? Data(contentsOf: file), data.count == Self.side * Self.side else { return nil }; v = Array(data) }
    init(_ v: [UInt8]) { self.v = v }
    func at(_ x: Double, _ y: Double) -> Double {
        let n = Self.side, a = min(max(x, 0), 1) * Double(n - 1), b = min(max(y, 0), 1) * Double(n - 1), i = min(Int(a), n - 2), j = min(Int(b), n - 2), u = a - Double(i), t = b - Double(j)
        let top = Double(v[j * n + i]) * (1 - u) + Double(v[j * n + i + 1]) * u, low = Double(v[(j + 1) * n + i]) * (1 - u) + Double(v[(j + 1) * n + i + 1]) * u
        return (top * (1 - t) + low * t) / 255
    }
}

enum Depth {
    static let home = Bundle.main.bundleURL.appending(path: "models/depth/DepthAnythingV2SmallF16P6.mlmodelc")
    static func file(_ painting: URL) -> URL { painting.appendingPathExtension("depth") }

    static func rooms(_ sheet: VisualSheet, _ folder: URL?) -> [URL] { folder.map { home in sheet.pictures.filter { $0.kind == .place && !$0.file.isEmpty }.map { home.appending(path: $0.file) } } ?? [] }
    /// Reads every room of a show that has not been read yet. Without the model, or without room to write, the rooms stay flat.
    static func read(_ rooms: [URL], model: URL = home) {
        let new = rooms.filter { !FileManager.default.fileExists(atPath: file($0).path) }
        guard !new.isEmpty, let loaded = try? VNCoreMLModel(for: MLModel(contentsOf: model)) else { return }
        for room in new { autoreleasepool {
            guard !Task.isCancelled, let source = CGImageSourceCreateWithURL(room as CFURL, nil), let image = CGImageSourceCreateImageAtIndex(source, 0, nil), let map = try? read(image, loaded) else { return }
            try? Data(map.v).write(to: file(room), options: .atomic)
        } }
    }
    static func read(_ image: CGImage, _ model: VNCoreMLModel) throws -> DepthMap? {
        let ask = VNCoreMLRequest(model: model); ask.imageCropAndScaleOption = .scaleFill
        try VNImageRequestHandler(cgImage: image).perform([ask])
        guard let page = (ask.results?.first as? VNPixelBufferObservation)?.pixelBuffer, CVPixelBufferGetPixelFormatType(page) == kCVPixelFormatType_OneComponent16Half else { return nil }
        CVPixelBufferLockBaseAddress(page, .readOnly); defer { CVPixelBufferUnlockBaseAddress(page, .readOnly) }
        let w = CVPixelBufferGetWidth(page), h = CVPixelBufferGetHeight(page), row = CVPixelBufferGetBytesPerRow(page) / 2, n = DepthMap.side
        guard let at = CVPixelBufferGetBaseAddress(page)?.assumingMemoryBound(to: Float16.self) else { return nil }
        // The nearest of the dots behind each number, so thin things like lamps and chair legs do not fade into the wall.
        var v = [Float](repeating: 0, count: n * n)
        for y in 0..<n { for x in 0..<n {
            var most: Float = 0
            for j in (y * h / n)..<max(y * h / n + 1, (y + 1) * h / n) { for i in (x * w / n)..<max(x * w / n + 1, (x + 1) * w / n) { most = max(most, Float(at[j * row + i])) } }
            v[y * n + x] = most
        } }
        let low = v.min() ?? 0, high = v.max() ?? 1
        return DepthMap(v.map { UInt8(255 * ($0 - low) / max(1e-4, high - low)) })
    }
}

/// A painted room the camera moves through, drawn anew for every picture.
final class Diorama {
    static let w = 960, h = 540
    private let dots: Dots, map: DepthMap
    private var page = [UInt8](repeating: 0, count: w * h * 4)
    init(_ dots: Dots, _ map: DepthMap) { self.dots = dots; self.map = map }

    /// `slide` to the side and `push` inward, as shares of the painting. `box` is the part of the painting that fills the picture, `edge` how much of the painting's own edge was left off.
    func image(_ box: CGRect, slide: Double, push: Double, edge: Double) -> CGImage? {
        let w = Self.w, h = Self.h, side = dots.side, step = 8, across = w / step + 2, down = h / step + 2
        // Where each corner of a coarse net comes from. Looking the depth up again where the dot came from keeps edges in place.
        var net = [SIMD2<Float>](repeating: .zero, count: across * down)
        for j in 0..<down { for i in 0..<across {
            let x = box.minX + box.width * Double(i * step) / Double(w), y = box.minY + box.height * Double(j * step) / Double(h)
            var fx = x, fy = y
            for _ in 0..<4 { let d = map.at(edge + fx * (1 - 2 * edge), edge + fy * (1 - 2 * edge)) - 0.35; fx = x + slide * d - (x - box.midX) * push * d; fy = y - (y - box.midY) * push * d }
            net[j * across + i] = SIMD2(Float(min(max(fx, 0), 1) * Double(side - 2)), Float(min(max(fy, 0), 1) * Double(side - 2)))
        } }
        page.withUnsafeMutableBufferPointer { into in
            nonisolated(unsafe) let to = into.baseAddress!
            let net = net
            dots.v.withUnsafeBufferPointer { from in
                nonisolated(unsafe) let from = from.baseAddress!
                DispatchQueue.concurrentPerform(iterations: h / 20) { band in
                    for y in (band * 20)..<(band * 20 + 20) {
                        let j = y / step, t = Float(y % step) / Float(step)
                        for i in 0..<(w / step) {
                            let a = net[j * across + i] * (1 - t) + net[(j + 1) * across + i] * t, b = net[j * across + i + 1] * (1 - t) + net[(j + 1) * across + i + 1] * t, by = (b - a) / Float(step)
                            var at = a
                            for x in (i * step)..<(i * step + step) {
                                let sx = Int32(at.x * 256), sy = Int32(at.y * 256), u = sx & 255, s = sy & 255, k = (Int(sy >> 8) * side + Int(sx >> 8)) * 4, o = (y * w + x) * 4
                                for c in 0..<3 {
                                    let top = Int32(from[k + c]) * (256 - u) + Int32(from[k + 4 + c]) * u, low = Int32(from[k + side * 4 + c]) * (256 - u) + Int32(from[k + side * 4 + 4 + c]) * u
                                    to[o + c] = UInt8(truncatingIfNeeded: (top * (256 - s) + low * s) >> 16)
                                }
                                to[o + 3] = 255; at += by
                            }
                        }
                    }
                }
            }
        }
        guard let source = CGDataProvider(data: Data(page) as CFData) else { return nil }
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue), provider: source, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
