// A sheet of paper figures from real cast lists, to look at on the Mac: figures <banks folder> <out.png>
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

@main struct Sheet {
    static func main() {
        let cast: [(String, String, String)] = [("HOLMES", "male", "lean man, sharp quick eyes, dark hair, long dark coat, hat pulled low"), ("WATSON", "male", "sturdy man, neat mustache, brown tweed suit"), ("HELEN", "female", "woman of thirty, brown hair streaked with early gray, tired frightened face, black dress and veil"),
            ("FIRST WITCH", "female", "gaunt old woman, wild gray hair, torn black rags"), ("SECOND WITCH", "female", "hunched old woman, long white hair, muddy green cloak"), ("MACBETH", "male", "weathered soldier in his forties, dark beard, battle-worn leather and steel"),
            ("MR. WHITE", "male", "old man, thin gray beard, worn house coat, stooped shoulders"), ("MRS. WHITE", "female", "white-haired old woman, plain dark dress, apron"), ("VISITOR", "male", "well-dressed man, glossy new silk hat, dark coat, uneasy face"),
            ("MARA", "female", "a young woman, dark hair, dark work clothes, pale face"), ("FINN", "male", "a young man, short hair, light work clothes, tanned face"), ("CAPTAIN IVES", "male", "man, short dark hair, heavy uniform, serious"),
            ("PIP", "male", "boy, curly red hair, blue jacket, cap"), ("ROSE", "female", "woman, hair in a bun, glasses, red coat"), ("NO ONE, JUST THE REEL", "", "machine, metallic frame, silver surface"), ("THE WILL", "", "a person"), ("GHOST", "", "ghost, pale mist, white")]
        let people = cast.map { CastMember(name: $0.0, gender: $0.1, card: "", look: $0.2) }, troupe = Figure.troupe(people)
        let w = 2000, h = 1500
        let c = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        c.translateBy(x: 0, y: CGFloat(h)); c.scaleBy(x: 1, y: -1)
        c.shade([(0, .velvet, 1), (1, Tint(0x8A6BB8), 1)], from: p(0, 0), to: p(0, 1500))
        for (i, one) in people.enumerated() {
            let x = 120 + Double(i % 9) * 220, y = i < 9 ? 520.0 : 1010, talks = i % 3 != 1
            if talks { c.glow(p(x, y - 300), 200, .lamp, 0.75) }
            c.at(x, y, scale: i % 2 == 0 ? 1 : -1, 1) { troupe[one.name]!.draw(c, .init(open: talks ? 0.8 : 0, lift: talks ? 0.6 : 0, lit: talks ? 1 : 0)) }
        }
        for (k, n) in ["HOLMES", "HELEN", "MACBETH", "MRS. WHITE", "MARA", "FINN"].enumerated() {   // close
            let x = 170 + Double(k) * 330
            c.inside(Cut.box(x - 155, 1040, 310, 440)) { c.glow(p(x, 1220), 260, .lamp, 0.9); c.at(x - 10, 2060, scale: k % 2 == 0 ? 2.05 : -2.05, 2.05) { troupe[n]!.draw(c, .init(open: k % 2 == 0 ? 0.9 : 0, lift: 0, lit: k % 2 == 0 ? 1 : 0)) } }
        }
        let out = CGImageDestinationCreateWithURL(URL(filePath: CommandLine.arguments[1]) as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(out, c.makeImage()!, nil); CGImageDestinationFinalize(out)
    }
}
