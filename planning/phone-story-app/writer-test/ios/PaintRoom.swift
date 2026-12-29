// From a show's words to paintings that can go on stage: what to ask the painter for, and what to do with each picture as it lands. People are cut
// out of their paintings and their faces measured by Apple's Vision, so they can stand in a painted room and talk. No screen, no model, no files here.
import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

/// Where a face is in its finished picture. Every number is a share of the picture's side, 0 to 1, from its top left corner.
struct FaceMap: Codable, Equatable, Sendable {
    let x: Double, y: Double, w: Double, h: Double   // the face, forehead to chin
    let mouth: [Double]      // where the lips part: left x and y, the middle's y, right x and y
    let chin: Double         // its y
    let eyes: [[Double]]     // each one's left, top, right and bottom
    let turn: Double         // below 0 looks to the left of the picture, above 0 to the right
}

/// One painting to make. `words` is everything the painter is told.
struct PaintJob: Sendable, Equatable { let picture: Picture, words: String, human: Bool; var plain = "" }   // plain: the same painting of something harmless, for when this one is held back

enum PaintRoom {
    static let tries = 3   // a picture that comes out wrong is painted again this many times in all

    /// What a look still has to paint for a show, or everything it paints with `all`.
    static func jobs(_ sheet: VisualSheet, _ script: Script?, _ look: Look, maker: String? = nil, all: Bool = false) -> [PaintJob] {
        sheet.pictures.compactMap { picture -> PaintJob? in
            guard all || picture.file.isEmpty, let step = look.steps.first(where: { $0.slot == picture.kind.rawValue }), maker == nil || step.maker == maker else { return nil }
            let who = script?.cast.first { "person \($0.name)" == picture.id }, body = who.map { Figure(name: $0.name, look: $0.look ?? "", gender: $0.gender).body }, human = body == .person
            let say = body == .machine || body == .thing ? step.thing ?? step.say : step.say   // a ghost or a hare still has a face
            // The painter reads about 75 word pieces, and how to paint comes last, so a very long description is cut before that is lost.
            let told = human ? Self.sexed(picture.words, who?.gender ?? "") : picture.words, words = told.split(whereSeparator: \.isWhitespace).prefix(38).joined(separator: " ").trimmingCharacters(in: CharacterSet(charactersIn: " .,;"))
            var one = picture; one.maker = step.maker
            let plain = human ? Self.sexed("long coat and scarf, calm face", who?.gender ?? "") : picture.kind == .place ? "a quiet room with a lamp" : picture.kind == .object ? "a closed wooden box" : "an old brass machine"
            func asked(_ words: String) -> String { (say ?? "{words}").replacingOccurrences(of: "{words}", with: words) }
            return PaintJob(picture: one, words: asked(words), human: human, plain: asked(plain))
        }
    }

    /// A look from a book may only say "scholar of thirty", and the painting has to match the voice.
    static func sexed(_ words: String, _ gender: String) -> String {
        guard let who = ["female": "a woman", "male": "a man"][gender], words.range(of: #"\b(wo)?(man|men)\b|\w+(man|woman)\b|\b(boy|girl|lady|gentleman|lad|lass|mother|father|wife|husband|widow|queen|king|child)\b"#, options: [.regularExpression, .caseInsensitive]) == nil else { return words }
        return "\(who), \(words)"
    }

    struct Done { let image: CGImage; var picture: Picture; let good: Bool }

    /// Looks a painting over. `good` false: worth another try, though it can be used if every try is like it.
    static func finish(_ image: CGImage, _ job: PaintJob) -> Done {
        var picture = job.picture
        let look = VNImageRequestHandler(cgImage: image)
        guard picture.kind == .person else {   // nobody should be standing in an empty room
            let bodies = VNDetectHumanBodyPoseRequest(), faces = VNDetectFaceRectanglesRequest()
            try? look.perform([bodies, faces])
            return Done(image: image, picture: picture, good: (bodies.results ?? []).allSatisfy { $0.confidence < 0.5 } && faces.results?.isEmpty != false)
        }
        let front = VNGenerateForegroundInstanceMaskRequest(), faces = VNDetectFaceLandmarksRequest()
        try? look.perform([front, faces])
        let found = (faces.results ?? []).sorted { $0.boundingBox.width > $1.boundingBox.width }, map = found.first.flatMap { measure($0, image.width, image.height) }
        picture.face = map; picture.cut = false
        guard let one = front.results?.first, let buffer = try? one.generateMaskedImage(ofInstances: one.allInstances, from: look, croppedToInstancesExtent: false) else { return Done(image: image, picture: picture, good: false) }
        let masked = CIImage(cvPixelBuffer: buffer)
        guard let cut = CIContext().createCGImage(masked, from: masked.extent, format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!), let dots = Dots(cut) else { return Done(image: image, picture: picture, good: false) }
        // A cutout that kept the picture's corners kept its background, and one without the face kept the wrong thing.
        let n = dots.side - 1, corners = dots.clear(4, 4) && dots.clear(n - 4, 4), kept = map.map { !dots.clear(Int(($0.x + $0.w / 2) * Double(n)), Int(($0.y + $0.h / 2) * Double(n))) } ?? true
        guard corners, kept, dots.filled > 0.08 else { return Done(image: image, picture: picture, good: false) }
        picture.cut = true
        return Done(image: cut, picture: picture, good: !job.human || map != nil && (found.count < 2 || found[1].boundingBox.width < found[0].boundingBox.width * 0.4))
    }

    /// Vision counts from the bottom left; everything here counts from the top left.
    private static func measure(_ face: VNFaceObservation, _ w: Int, _ h: Int) -> FaceMap? {
        guard let marks = face.landmarks, let lips = marks.outerLips, let line = marks.innerLips, face.confidence > 0.4 else { return nil }
        let size = CGSize(width: w, height: h)
        func points(_ part: VNFaceLandmarkRegion2D?) -> [P] { part?.pointsInImage(imageSize: size).map { p($0.x / size.width, 1 - $0.y / size.height) } ?? [] }
        let outer = points(lips), inner = points(line), box = face.boundingBox
        guard let left = outer.min(by: { $0.x < $1.x }), let right = outer.max(by: { $0.x < $1.x }), !inner.isEmpty, right.x - left.x > 0.01 else { return nil }
        let middle = inner.filter { abs($0.x - (left.x + right.x) / 2) < (right.x - left.x) * 0.3 }, low = (middle.isEmpty ? inner : middle).map(\.y).max()!
        let eyes = [marks.leftEye, marks.rightEye].map(points).filter { !$0.isEmpty }.map { e in [e.map(\.x).min()!, e.map(\.y).min()!, e.map(\.x).max()!, e.map(\.y).max()!].map(Double.init) }
        let chin = points(marks.faceContour).map(\.y).max() ?? 1 - box.minY
        return FaceMap(x: box.minX, y: 1 - box.maxY, w: box.width, h: box.height, mouth: [left.x, left.y, low, right.x, right.y].map(Double.init), chin: max(chin, low + box.height * 0.12), eyes: eyes, turn: face.yaw?.doubleValue ?? 0)
    }

    static func png(_ image: CGImage) -> Data? {
        let data = NSMutableData()
        guard let out = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(out, image, nil)
        return CGImageDestinationFinalize(out) ? data as Data : nil
    }
}

/// A square picture as plain dots: blue, green, red, how solid, with the top row first.
struct Dots {
    let side: Int
    var v: [UInt8]
    init?(_ image: CGImage, side: Int? = nil) {
        let n = side ?? image.width; self.side = n
        v = [UInt8](repeating: 0, count: n * n * 4)
        let ok = v.withUnsafeMutableBytes { room -> Bool in
            guard let c = Self.page(room.baseAddress, n) else { return false }
            c.interpolationQuality = .high; c.draw(image, in: CGRect(x: 0, y: 0, width: n, height: n)); return true
        }
        guard ok else { return nil }
    }
    init(side: Int) { self.side = side; v = [UInt8](repeating: 0, count: side * side * 4) }
    private static func page(_ at: UnsafeMutableRawPointer?, _ n: Int) -> CGContext? {
        CGContext(data: at, width: n, height: n, bitsPerComponent: 8, bytesPerRow: n * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
    }
    func clear(_ x: Int, _ y: Int) -> Bool { v[(min(max(y, 0), side - 1) * side + min(max(x, 0), side - 1)) * 4 + 3] < 40 }
    var filled: Double { Double(stride(from: 3, to: v.count, by: 16).count { v[$0] > 128 }) / Double(v.count / 16) }
    var image: CGImage? {
        guard let source = CGDataProvider(data: Data(v) as CFData) else { return nil }
        return CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: side * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue), provider: source, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
