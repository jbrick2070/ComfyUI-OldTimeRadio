// Makes the App Store pictures: a headline over a real page of the app. On the Mac: swift frames.swift <folder of pages> <folder of posters> <where to put them>
// The pages are drawn by the app itself on the iPhone, with the "snap" test words, at the exact sizes the store asks for.
import AppKit

let words = CommandLine.arguments, pages = words[1], posters = words[2], out = words[3]
func load(_ path: String) -> CGImage? { NSImage(contentsOfFile: path)?.cgImage(forProposedRect: nil, context: nil, hints: nil) }
func tint(_ hex: Int, _ alpha: CGFloat = 1) -> CGColor { CGColor(srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat(hex >> 8 & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: alpha) }

struct Frame { let name: String, head: [String], page: String?, posters: [String] }
let frames = [
    Frame(name: "1", head: ["YOUR IDEA BECOMES", "A RADIO DRAMA"], page: "1", posters: []),
    Frame(name: "2", head: ["WATCH THE CAST", "SPEAK EVERY LINE"], page: "2", posters: []),
    Frame(name: "3", head: ["EVERY SHOW GETS", "ITS OWN POSTER"], page: nil, posters: ["a", "b", "c"]),
    Frame(name: "4", head: ["REAL AI MODELS,", "ALL ON YOUR DEVICE"], page: "5", posters: []),
    Frame(name: "5", head: ["SAVE IT AS", "A MOVIE"], page: "4", posters: []),
]
for (kind, w, h) in [("s", 1206.0, 2622.0), ("p", 2064.0, 2752.0)] {
    for frame in frames {
        guard let c = CGContext(data: nil, width: Int(w), height: Int(h), bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { continue }
        let shade = CGGradient(colorsSpace: nil, colors: [tint(0x4B2C86), tint(0x1E0E38), tint(0x12081F)] as CFArray, locations: [0, 0.45, 1])!
        c.drawLinearGradient(shade, start: CGPoint(x: 0, y: h), end: .zero, options: [])
        // One size for both lines, the biggest that fits.
        func line(_ text: String, _ size: CGFloat) -> CTLine { CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: [.font: NSFont(name: "HelveticaNeue-CondensedBlack", size: size)!, NSAttributedString.Key(kCTForegroundColorAttributeName as String): tint(0xF2CF7E)])) }
        let widest = frame.head.map { CTLineGetTypographicBounds(line($0, 100), nil, nil, nil) }.max()!, size = min(w * 0.84 / widest * 100, h * 0.075)
        var y = h - h * 0.045 - size * 0.8
        for text in frame.head { let one = line(text, size); c.textPosition = CGPoint(x: (w - CTLineGetTypographicBounds(one, nil, nil, nil)) / 2, y: y); CTLineDraw(one, c); y -= size * 1.02 }
        let top = y + size * 0.72 - h * 0.02
        func card(_ image: CGImage, _ box: CGRect, round: CGFloat, edge: CGFloat) {
            c.saveGState(); c.setShadow(offset: CGSize(width: 0, height: -h * 0.008), blur: h * 0.03, color: tint(0, 0.7))
            c.setFillColor(tint(0x0A0414)); c.addPath(CGPath(roundedRect: box.insetBy(dx: -edge, dy: -edge), cornerWidth: round + edge, cornerHeight: round + edge, transform: nil)); c.fillPath(); c.restoreGState()
            c.saveGState(); c.addPath(CGPath(roundedRect: box, cornerWidth: round, cornerHeight: round, transform: nil)); c.clip(); c.interpolationQuality = .high; c.draw(image, in: box); c.restoreGState()
            c.setStrokeColor(tint(0xD9B25A, 0.5)); c.setLineWidth(edge * 0.25); c.addPath(CGPath(roundedRect: box.insetBy(dx: -edge, dy: -edge), cornerWidth: round + edge, cornerHeight: round + edge, transform: nil)); c.strokePath()
        }
        if let page = frame.page {
            guard let image = load("\(pages)/snap_\(kind)\(page).png") else { print("no page \(kind)\(page)"); continue }
            let tall = min(top - h * 0.035, w * 0.86 * h / w), wide = tall * w / h
            card(image, CGRect(x: (w - wide) / 2, y: top - tall, width: wide, height: tall), round: w * 0.055, edge: w * 0.012)
        } else {
            let wide = kind == "s" ? w * 0.6 : w * 0.46, tall = wide * 1.5, mid = CGPoint(x: w / 2, y: top / 2 + h * 0.01)
            for (n, name) in frame.posters.enumerated() {
                guard let image = load("\(posters)/\(name).png") else { print("no poster \(name)"); continue }
                let side = CGFloat([-1, 1, 0][n])
                c.saveGState(); c.translateBy(x: mid.x + side * w * 0.21, y: mid.y + (side == 0 ? -h * 0.03 : h * 0.07)); c.rotate(by: -side * 0.1)
                card(image, CGRect(x: -wide / 2, y: -tall / 2, width: wide, height: tall), round: w * 0.02, edge: w * 0.004); c.restoreGState()
            }
        }
        let to = URL(fileURLWithPath: "\(out)/\(kind == "s" ? "iphone" : "ipad")-\(frame.name).png")
        try? NSBitmapImageRep(cgImage: c.makeImage()!).representation(using: .png, properties: [:])?.write(to: to)
    }
}
