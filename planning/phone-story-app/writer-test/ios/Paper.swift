// Cut paper, drawn with Core Graphics alone so that the phone's screen, a movie file and the Mac's test pictures all get the same thing.
// Every y goes down. Nothing here knows about shows; Shadow.swift decides what is cut out.
import CoreGraphics
import CoreText
import Foundation

struct Tint: Equatable, Sendable {
    var r: Double, g: Double, b: Double
    init(_ hex: UInt32) { r = Double(hex >> 16) / 255; g = Double(hex >> 8 & 255) / 255; b = Double(hex & 255) / 255 }
    func mix(_ other: Tint, _ share: Double) -> Tint { var t = self; t.r += (other.r - r) * share; t.g += (other.g - g) * share; t.b += (other.b - b) * share; return t }
    func cg(_ alpha: Double = 1) -> CGColor { CGColor(srgbRed: r, green: g, blue: b, alpha: alpha) }
    static let ink = Tint(0x120823), night = Tint(0x170A2B), plum = Tint(0x2A1649), velvet = Tint(0x4B2A85), lilac = Tint(0x9C82C9), gold = Tint(0xDDB65C), lamp = Tint(0xF6D88F), cream = Tint(0xF1E7D3)
}

typealias P = CGPoint
func p(_ x: Double, _ y: Double) -> P { CGPoint(x: x, y: y) }

enum Cut {
    static func poly(_ points: [P]) -> CGPath { let path = CGMutablePath(); path.addLines(between: points); path.closeSubpath(); return path }
    static func box(_ x: Double, _ y: Double, _ w: Double, _ h: Double, round: Double = 0) -> CGPath {
        let r = min(round, w / 2, h / 2); return CGPath(roundedRect: CGRect(x: x, y: y, width: w, height: h), cornerWidth: r, cornerHeight: r, transform: nil)
    }
    static func oval(_ x: Double, _ y: Double, _ rx: Double, _ ry: Double) -> CGPath { CGPath(ellipseIn: CGRect(x: x - rx, y: y - ry, width: rx * 2, height: ry * 2), transform: nil) }
    /// A smooth outline through every point.
    static func blob(_ points: [P], closed: Bool = true) -> CGPath {
        let path = CGMutablePath(), n = points.count
        guard n > 2 else { return path }
        path.move(to: points[0])
        for i in 0..<(closed ? n : n - 1) {
            let a = points[closed ? (i + n - 1) % n : max(0, i - 1)], b = points[i], c = points[(i + 1) % n], d = points[closed ? (i + 2) % n : min(n - 1, i + 2)]
            path.addCurve(to: c, control1: p(b.x + (c.x - a.x) / 6, b.y + (c.y - a.y) / 6), control2: p(c.x - (d.x - b.x) / 6, c.y - (d.y - b.y) / 6))
        }
        if closed { path.closeSubpath() }
        return path
    }
    static func join(_ paths: [CGPath]) -> CGPath { let out = CGMutablePath(); paths.forEach { out.addPath($0) }; return out }
}

extension CGContext {
    func fill(_ path: CGPath, _ tint: Tint, _ alpha: Double = 1) { addPath(path); setFillColor(tint.cg(alpha)); fillPath() }
    func line(_ path: CGPath, _ tint: Tint, _ width: Double, _ alpha: Double = 1) { addPath(path); setStrokeColor(tint.cg(alpha)); setLineWidth(width); setLineCap(.round); setLineJoin(.round); strokePath() }
    /// A sheet of paper with light catching the edge that faces it.
    func sheet(_ path: CGPath, _ tint: Tint, rim: Tint, from side: CGVector, _ glow: Double) {
        if glow > 0.01 { saveGState(); translateBy(x: side.dx, y: side.dy); fill(path, tint.mix(rim, glow)); restoreGState() }
        fill(path, tint)
    }
    func shade(_ stops: [(Double, Tint, Double)], from a: P, to b: P) {
        guard let g = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: stops.map { $0.1.cg($0.2) } as CFArray, locations: stops.map { CGFloat($0.0) }) else { return }
        drawLinearGradient(g, start: a, end: b, options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
    }
    func glow(_ at: P, _ radius: Double, _ tint: Tint, _ alpha: Double) {
        guard let g = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: [tint.cg(alpha), tint.cg(alpha * 0.35), tint.cg(0)] as CFArray, locations: [0, 0.45, 1]) else { return }
        drawRadialGradient(g, startCenter: at, startRadius: 0, endCenter: at, endRadius: radius, options: [])
    }
    func inside(_ path: CGPath, _ draw: () -> Void) { saveGState(); addPath(path); clip(); draw(); restoreGState() }
    func at(_ x: Double, _ y: Double, scale sx: Double = 1, _ sy: Double? = nil, turn: Double = 0, _ draw: () -> Void) {
        saveGState(); translateBy(x: x, y: y); rotate(by: turn); scaleBy(x: sx, y: sy ?? abs(sx)); draw(); restoreGState()
    }
}
