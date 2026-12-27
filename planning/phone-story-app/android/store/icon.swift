// Makes the app icon and the wide store picture from icon-art.webp. Run in this folder: swift icon.swift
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
