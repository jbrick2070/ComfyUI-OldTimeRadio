// Makes the icons of both apps and the wide Google Play picture from icon-art.webp. Run in this folder: swift icon.swift
// With a file name it also draws the App Store header, 5244 x 2950: swift icon.swift <header.png>
import AppKit

let art = NSImage(contentsOfFile: "icon-art.webp")!.cgImage(forProposedRect: nil, context: nil, hints: nil)!
let space = CGColorSpace(name: CGColorSpace.sRGB)!
func tint(_ hex: Int, _ alpha: CGFloat = 1) -> CGColor { CGColor(srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat(hex >> 8 & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: alpha) }
func sheet(_ w: Int, _ h: Int, clear: Bool = false) -> CGContext {
    let c = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: space, bitmapInfo: (clear ? CGImageAlphaInfo.premultipliedLast : .noneSkipLast).rawValue)!
    c.interpolationQuality = .high; return c
}
func save(_ c: CGContext, _ name: String) {
    let jpeg = name.hasSuffix(".jpg")
    try! NSBitmapImageRep(cgImage: c.makeImage()!).representation(using: jpeg ? .jpeg : .png, properties: jpeg ? [.compressionFactor: 0.94] : [:])!.write(to: URL(fileURLWithPath: name))
}
/// The radio with a little of its glow around it, which fades out in the shape of the radio, so that it lies on a larger purple without a seam.
func soft(_ size: Int) -> CGImage {
    let mask = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
    let bytes = mask.data!.assumingMemoryBound(to: UInt8.self), row = mask.bytesPerRow, scale = 1254 / CGFloat(size)
    for y in 0..<size { for x in 0..<size {
        let px = abs(CGFloat(x) * scale - 624) / 481, py = CGFloat(y) * scale
        let off = py < 570 ? (hypot(px, (570 - py) / 485) - 1) * 483 : hypot(max(0, px - 1) * 481, max(0, py - 1145))
        let t = min(max((off - 12) / 88, 0), 1)
        bytes[y * row + x] = UInt8(255 * (1 - t * t * (3 - 2 * t)))
    } }
    let c = sheet(size, size, clear: true), box = CGRect(x: 0, y: 0, width: size, height: size)
    c.clip(to: box, mask: mask.makeImage()!); c.draw(art, in: box); return c.makeImage()!
}

let shop = sheet(512, 512)
shop.draw(art, in: CGRect(x: 0, y: 0, width: 512, height: 512)); save(shop, "icon.png")

// Android cuts its icon into a circle or a square and shows the middle 72 of 108. The whole radio has to fit into the circle.
let front = sheet(432, 432, clear: true), side: CGFloat = 432 * 66 / 108
front.draw(soft(1056), in: CGRect(x: (432 - side) / 2, y: (432 - side) / 2 + 4, width: side, height: side))
save(front, "../app/src/main/res/drawable-xxxhdpi/icon_front.png")

let wide = sheet(1024, 500), mid = CGPoint(x: 512, y: 250)
wide.drawRadialGradient(CGGradient(colorsSpace: space, colors: [tint(0x7C18AC), tint(0x6A1098), tint(0x3E0664), tint(0x1E0036)] as CFArray, locations: [0, 0.4, 0.62, 1])!, startCenter: mid, startRadius: 0, endCenter: mid, endRadius: 590, options: .drawsAfterEndLocation)
for n in 0..<4 {
    let line = CGMutablePath(), tall: CGFloat = [44, 30, 20, 12][n]
    for x in stride(from: CGFloat(0), through: 1024, by: 2) {
        let away = abs(x - 512), grow = max(0, min(1, (480 - away) / 200)), y = 250 + tall * grow * sin(away / (13 + CGFloat(n) * 4) + CGFloat(n)) * cos(away / 57) * min(1, max(0, (away - 190) / 40))
        x == 0 ? line.move(to: CGPoint(x: x, y: y)) : line.addLine(to: CGPoint(x: x, y: y))
    }
    wide.addPath(line); wide.setStrokeColor(tint(0xF0BE5A, [1, 0.6, 0.45, 0.3][n])); wide.setLineWidth(n == 0 ? 3.5 : 2); wide.strokePath()
}
wide.draw(soft(1000), in: CGRect(x: 512 - 240, y: 10, width: 480, height: 480)); save(wide, "feature.jpg")

// The iPhone and iPad icons: full, dark (iOS puts its own dark color behind it) and tinted (gray, and iOS adds the color).
let ios = "../../writer-test/ios/Assets.xcassets/AppIcon.appiconset/", box = CGRect(x: 0, y: 0, width: 1024, height: 1024)
let full = sheet(1024, 1024); full.draw(art, in: box); save(full, ios + "icon.png")
let dark = sheet(1024, 1024, clear: true); dark.draw(soft(1254), in: box); save(dark, ios + "icon_dark.png")
let gray = sheet(1024, 1024, clear: true); gray.draw(soft(1254), in: box)
let dots = gray.data!.assumingMemoryBound(to: UInt8.self)
for at in stride(from: 0, to: 1024 * gray.bytesPerRow, by: 4) where dots[at + 3] > 0 {
    let a = CGFloat(dots[at + 3]) / 255, r = CGFloat(dots[at]) / 255 / a, g = CGFloat(dots[at + 1]) / 255 / a, b = CGFloat(dots[at + 2]) / 255 / a
    let light = min(1, 0.14 + 1.1 * (0.25 * r + 0.68 * g + 0.07 * b)), v = UInt8(255 * light * a)   // mostly green, which is where the gold and the purple differ
    dots[at] = v; dots[at + 1] = v; dots[at + 2] = v
}
save(gray, ios + "icon_tinted.png")

// The App Store header. No words in it, and the radio sits in Apple's safe area.
if CommandLine.arguments.count > 1 {
    let c = sheet(5244, 2950), x: CGFloat = 2622, y: CGFloat = 2950 - 1160, middle = CGPoint(x: x, y: y)
    c.drawRadialGradient(CGGradient(colorsSpace: space, colors: [tint(0x7C18AC), tint(0x6A1098), tint(0x3E0664), tint(0x1E0036)] as CFArray, locations: [0, 0.3, 0.62, 1])!, startCenter: middle, startRadius: 0, endCenter: middle, endRadius: 3000, options: .drawsAfterEndLocation)
    c.setFillColor(tint(0xFFFFFF, 0.04))
    for k in 0..<28 { let a = CGFloat(k) * .pi / 14; c.move(to: middle); c.addLine(to: CGPoint(x: x + 5000 * cos(a), y: y + 5000 * sin(a))); c.addLine(to: CGPoint(x: x + 5000 * cos(a + 0.12), y: y + 5000 * sin(a + 0.12))); c.closePath(); c.fillPath() }
    c.setLineCap(.round); c.setLineJoin(.round)
    for side in [CGFloat(-1), 1] { for n in 0..<4 {   // the sound going out, softer the farther it gets
        let k = CGFloat(n)
        for i in 0...240 {
            let t = CGFloat(i) / 240, swell = sin(.pi * min(1, t * 1.15 + 0.04)) * (0.55 + 0.45 * sin(t * 9 + k))
            let p = CGPoint(x: x + side * (640 + 1980 * t), y: y - 40 - sin(t * 34 + k * 1.3) * (190 - 26 * k) * swell)
            i == 0 ? c.move(to: p) : c.addLine(to: p)
        }
        c.setStrokeColor(tint(0xF0BE5A, 0.75 - 0.17 * k)); c.setLineWidth(16 - 3 * k); c.strokePath()
    } }
    c.draw(soft(1254), in: CGRect(x: x - 627, y: y - 627, width: 1254, height: 1254)); save(c, CommandLine.arguments[1])
}
