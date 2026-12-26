// Makes the Google Play pictures, 1080 x 1920: a headline over a real page from the phone. swift frames.swift <folder with 1.png to 6.png> <where to put them>
import AppKit

let from = CommandLine.arguments[1], out = CommandLine.arguments[2]
let w: CGFloat = 1080, h: CGFloat = 1920
func tint(_ hex: Int, _ alpha: CGFloat = 1) -> CGColor { CGColor(srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat(hex >> 8 & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: alpha) }
let heads = [["WATCH THE CAST", "SPEAK EVERY LINE"], ["YOUR IDEA BECOMES", "A RADIO DRAMA"], ["SEE IT BEING", "WRITTEN"], ["EVERY VOICE", "STEPS UP"], ["SAVE IT AS", "A MOVIE"], ["REAL AI MODELS,", "ON YOUR PHONE"]]
for (n, head) in heads.enumerated() {
    guard let page = NSImage(contentsOfFile: "\(from)/\(n + 1).png")?.cgImage(forProposedRect: nil, context: nil, hints: nil) else { print("no page \(n + 1)"); continue }
    let c = CGContext(data: nil, width: Int(w), height: Int(h), bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    c.drawLinearGradient(CGGradient(colorsSpace: nil, colors: [tint(0x4B2C86), tint(0x1E0E38), tint(0x12081F)] as CFArray, locations: [0, 0.45, 1])!, start: CGPoint(x: 0, y: h), end: .zero, options: [])
    func line(_ text: String, _ size: CGFloat) -> CTLine { CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: [.font: NSFont(name: "HelveticaNeue-CondensedBlack", size: size)!, .foregroundColor: NSColor(cgColor: tint(0xF5D58A))!])) }
    let size = min(w * 0.84 / head.map { CTLineGetTypographicBounds(line($0, 100), nil, nil, nil) }.max()! * 100, 140)
    var y = h - 80 - size * 0.8
    for text in head { let one = line(text, size); c.textPosition = CGPoint(x: (w - CTLineGetTypographicBounds(one, nil, nil, nil)) / 2, y: y); CTLineDraw(one, c); y -= size * 1.02 }
    // The phone's own clock and signs are cut off the top.
    let bar = 110, body = page.cropping(to: CGRect(x: 0, y: bar, width: page.width, height: page.height - bar))!
    let top = y + size * 0.7 - 40, tall = top - 60, wide = tall * CGFloat(body.width) / CGFloat(body.height)
    let box = CGRect(x: (w - wide) / 2, y: 60, width: wide, height: tall), rim = box.insetBy(dx: -12, dy: -12)
    let edge = CGPath(roundedRect: rim, cornerWidth: 54, cornerHeight: 54, transform: nil)
    c.saveGState(); c.setShadow(offset: CGSize(width: 0, height: -14), blur: 50, color: tint(0, 0.7)); c.setFillColor(tint(0x0A0414)); c.addPath(edge); c.fillPath(); c.restoreGState()
    c.saveGState(); c.addPath(CGPath(roundedRect: box, cornerWidth: 42, cornerHeight: 42, transform: nil)); c.clip(); c.interpolationQuality = .high; c.draw(body, in: box); c.restoreGState()
    c.setStrokeColor(tint(0xD9B25A, 0.6)); c.setLineWidth(4); c.addPath(edge); c.strokePath()
    try! NSBitmapImageRep(cgImage: c.makeImage()!).representation(using: .jpeg, properties: [.compressionFactor: 0.94])!.write(to: URL(fileURLWithPath: "\(out)/phone-\(n + 1).jpg"))
}
