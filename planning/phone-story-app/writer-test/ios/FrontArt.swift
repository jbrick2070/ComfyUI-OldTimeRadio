// The front page shows what the app really makes: paintings NanoDiffuser made on an iPhone, moving the way they do in a show, and the paper theater.
import SwiftUI

/// Three people in a painted room, talking in turn.
struct FrontScene: View {
    @State private var cast: [Actor] = []
    @State private var room: CGImage?
    @Environment(\.accessibilityReduceMotion) private var calm
    private static let home = Bundle.main.bundleURL.appending(path: "art/door")
    private struct Actor: Sendable { let face: FaceMap, lit: [CGImage], dim: CGImage }   // lit: the mouth from shut to open
    private static let places: [(x: Double, order: Int)] = [(0.19, 0), (0.83, 1), (0.52, 2)]   // back to front

    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 15, paused: calm)) { clock in
            let t = calm ? 0.9 : clock.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 3600)
            Canvas { c, size in
                guard let room else { return }
                let wide = max(size.width, size.height * 1.05) * 1.12, drift = sin(t * 0.16) * size.width * 0.025
                c.draw(Image(decorative: room, scale: 1), in: CGRect(x: (size.width - wide) / 2 + drift, y: -wide * 0.16, width: wide, height: wide))
                c.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Ink.night.opacity(0.28)))
                let turn = Int(t / 2.6), into = t / 2.6 - Double(turn), talks = turn % max(1, cast.count)
                for (n, one) in cast.enumerated() {
                    let place = Self.places[n % Self.places.count], on = n == talks ? min(1, into * 7) : n == (talks + cast.count - 1) % cast.count ? max(0, 1 - into * 7) : 0
                    let face = size.height * 0.35, side = min(face / one.face.h, size.height * 1.15), breath = sin(t * 1.4 + Double(n) * 2) * 1.2
                    let box = CGRect(x: size.width / 2 + (place.x - 0.5) * min(size.width, size.height * 1.7) - drift * 0.6 - (one.face.x + one.face.w / 2) * side, y: size.height * 0.42 + breath - (one.face.y + one.face.h * 0.42) * side, width: side, height: side)
                    c.draw(Image(decorative: one.dim, scale: 1), in: box)
                    guard on > 0 else { continue }
                    var lit = c; lit.opacity = on
                    let open = n == talks && into < 0.86 ? abs(sin(t * 9)) * (0.6 + 0.4 * sin(t * 3.1)) : 0
                    lit.draw(Image(decorative: one.lit[min(one.lit.count - 1, max(0, Int(open * Double(one.lit.count))))], scale: 1), in: box)
                }
            }
        }
        .background(Ink.velvet)
        .task {
            guard cast.isEmpty else { return }
            let made = await Task.detached(priority: .userInitiated) { Self.load() }.value
            withAnimation(.easeIn(duration: 0.3)) { room = made.room; cast = made.cast }
        }
        .accessibilityHidden(true)
    }

    nonisolated private static func load() -> (room: CGImage?, cast: [Actor]) {
        let home = Bundle.main.bundleURL.appending(path: "art/door")
        guard let data = try? Data(contentsOf: home.appending(path: "pictures.json")), let all = try? JSONDecoder().decode([Picture].self, from: data) else { return (nil, []) }
        let album = Album(home), cast = all.filter { $0.kind == .person }.compactMap { one -> Actor? in
            let lit = (0..<4).compactMap { album.person(one, mouth: Mouth(open: Float($0) / 3), shut: false, lit: true) }
            guard let face = one.face, lit.count == 4, let dim = album.person(one, mouth: Mouth(), shut: false, lit: false) else { return nil }
            return Actor(face: face, lit: lit, dim: dim)
        }
        return (all.first { $0.kind == .place }.flatMap { album.room($0, soft: true) }, cast)
    }
}

/// The same moment of one show in two looks, painted and paper theater, one after the other.
struct FrontLooks: View {
    @Environment(\.accessibilityReduceMotion) private var calm
    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 15, paused: calm)) { clock in
            let t = calm ? 0 : clock.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 7), paper = min(1, max(0, t < 6.4 ? (t - 3.2) / 0.6 : 1 - (t - 6.4) / 0.6))
            Color.clear.aspectRatio(16 / 9, contentMode: .fit).overlay { Print(name: "painted.jpg") }.overlay { Print(name: "shadow.jpg").opacity(paper) }.clipShape(RoundedRectangle(cornerRadius: 8))
        }.accessibilityHidden(true)
    }
}

/// A painted face, a painted place, and a pixel character: three kinds of picture.
struct FrontPictures: View {
    var body: some View {
        HStack(spacing: 6) {
            tile { Print(name: "helen.png").scaleEffect(1.35, anchor: UnitPoint(x: 0.62, y: 0.75)).background(Ink.velvet) }
            tile { Print(name: "train.jpg") }
            tile { Group { if let ghost = Sprite.image("ghost") { Image(uiImage: ghost).interpolation(.none).resizable().scaledToFit().padding(5) } }.frame(maxWidth: .infinity, maxHeight: .infinity).background(Ink.mat) }
        }.accessibilityHidden(true)
    }
    private func tile(@ViewBuilder _ inside: () -> some View) -> some View { Color.clear.aspectRatio(0.62, contentMode: .fit).overlay { inside() }.clipShape(RoundedRectangle(cornerRadius: 8)) }
}

private struct Print: View {
    let name: String
    var body: some View { if let image = Sprite.image("door/" + name) { Image(uiImage: image).resizable().scaledToFill() } }
}
