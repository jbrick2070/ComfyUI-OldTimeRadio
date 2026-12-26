// Makes the App Store pictures for iPhone Duo, 2853 x 2007: swift duo_frames.swift <folder of pages> <where to put them>
// The pages are photographs of the app on the iPhone Duo simulator: 1 home, 2 watching open, 3 half open, 4 closed, 5 recording.
import AppKit

let words = CommandLine.arguments, pages = words[1], out = words[2], w = 2853.0, h = 2007.0
func load(_ path: String) -> CGImage? { NSImage(contentsOfFile: path)?.cgImage(forProposedRect: nil, context: nil, hints: nil) }
func tint(_ hex: Int, _ alpha: CGFloat = 1) -> CGColor { CGColor(srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat(hex >> 8 & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: alpha) }
struct Frame { let name: String, head: [String], fold: Bool }
let frames = [
    Frame(name: "1", head: ["YOUR IDEA BECOMES A RADIO DRAMA"], fold: false),
    Frame(name: "2", head: ["OPEN IT UP AND FOLLOW THE SCRIPT"], fold: false),
    Frame(name: "3", head: ["HALF OPEN,", "IT’S A TINY", "THEATER"], fold: true),
    Frame(name: "4", head: ["CLOSED,", "IT’S A POCKET", "RADIO"], fold: false),
    Frame(name: "5", head: ["HEAR THE CAST RECORD EVERY LINE"], fold: false),
]
for frame in frames {
    guard let image = load("\(pages)/\(frame.name).png"), let c = CGContext(data: nil, width: Int(w), height: Int(h), bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { print("no page \(frame.name)"); continue }
    let shade = CGGradient(colorsSpace: nil, colors: [tint(0x4B2C86), tint(0x1E0E38), tint(0x12081F)] as CFArray, locations: [0, 0.5, 1])!
    c.drawLinearGradient(shade, start: CGPoint(x: 0, y: h), end: .zero, options: [])
    func line(_ text: String, _ size: CGFloat) -> CTLine { CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: [.font: NSFont(name: "HelveticaNeue-CondensedBlack", size: size)!, NSAttributedString.Key(kCTForegroundColorAttributeName as String): tint(0xF0DC9A)])) }
    func long(_ line: CTLine) -> Double { CTLineGetTypographicBounds(line, nil, nil, nil) }
    let upright = image.height > image.width, shape = Double(image.width) / Double(image.height)
    var box: CGRect
    if upright {   // the words on the left, the phone on the right
        let tall = h * 0.88, size = min(1080 / frame.head.map { long(line($0, 100)) }.max()! * 100, 300)
        box = CGRect(x: w - 170 - tall * shape, y: (h - tall) / 2, width: tall * shape, height: tall)
        var y = h / 2 + Double(frame.head.count) * size / 2 - size * 0.82
        for text in frame.head { c.textPosition = CGPoint(x: 150, y: y); CTLineDraw(line(text, size), c); y -= size * 1.02 }
    } else {
        let size = min(w * 0.86 / long(line(frame.head[0], 100)) * 100, 190), one = line(frame.head[0], size), tall = h - 70 - size - 150
        c.textPosition = CGPoint(x: (w - long(one)) / 2, y: h - 70 - size * 0.8); CTLineDraw(one, c)
        box = CGRect(x: (w - tall * shape) / 2, y: 75, width: tall * shape, height: tall)
    }
    let round = 60.0, edge = 20.0, rim = CGPath(roundedRect: box.insetBy(dx: -edge, dy: -edge), cornerWidth: round + edge, cornerHeight: round + edge, transform: nil)
    c.saveGState(); c.setShadow(offset: CGSize(width: 0, height: -16), blur: 60, color: tint(0, 0.7)); c.setFillColor(tint(0x0A0414)); c.addPath(rim); c.fillPath(); c.restoreGState()
    c.saveGState(); c.addPath(CGPath(roundedRect: box, cornerWidth: round, cornerHeight: round, transform: nil)); c.clip(); c.interpolationQuality = .high; c.draw(image, in: box)
    if frame.fold {   // a soft shadow where the screen bends
        let bend = CGGradient(colorsSpace: nil, colors: [tint(0, 0), tint(0, 0.45), tint(0, 0)] as CFArray, locations: [0, 0.5, 1])!
        c.drawLinearGradient(bend, start: CGPoint(x: 0, y: box.midY + 45), end: CGPoint(x: 0, y: box.midY - 45), options: [])
    }
    c.restoreGState(); c.setStrokeColor(tint(0xD9B25A, 0.5)); c.setLineWidth(5); c.addPath(rim); c.strokePath()
    try? NSBitmapImageRep(cgImage: c.makeImage()!).representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: "\(out)/duo-\(frame.name).png"))
}
