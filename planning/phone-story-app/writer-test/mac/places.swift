// Every place and every object Shadow theater can draw, on one sheet each: places <places.png> <things.png>
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

@main struct Places {
    static func save(_ c: CGContext, _ path: String) { let out = CGImageDestinationCreateWithURL(URL(filePath: path) as CFURL, UTType.png.identifier as CFString, 1, nil)!; CGImageDestinationAddImage(out, c.makeImage()!, nil); CGImageDestinationFinalize(out) }
    static func main() {
        let words = ["Victorian parlor at night, fire", "bedroom, dawn", "kitchen, morning", "office, day", "hallway with stairs", "cellar at night", "attic, dusk", "old book shop, evening", "bridge of a spaceship", "engine room", "train compartment, sunset", "train station platform, dusk", "city street at night", "lighthouse by the sea, dusk", "heath at sunset", "forest, morning", "somewhere"]
        let c = Projector.context(2000, 1125)!
        for (i, one) in words.enumerated() { let x = Double(i % 5) * 400, y = Double(i / 5) * 281; c.inside(Cut.box(x, y, 398, 223)) { c.at(x, y, scale: 0.249) { PaperSet(one).draw(c) } } }
        save(c, CommandLine.arguments[1])
        let d = Projector.context(2000, 1000)!
        for (i, one) in PaperThing.shapes.enumerated() { let x = Double(i % 8) * 250 + 125, y = Double(i / 8) * 250 + 125; d.fill(Cut.box(x - 122, y - 122, 244, 244), .velvet); d.glow(p(x, y), 130, .lamp, 0.6); d.at(x, y, scale: 0.45) { PaperThing.draw(d, one.0, .lamp) } }
        save(d, CommandLine.arguments[2])
    }
}
