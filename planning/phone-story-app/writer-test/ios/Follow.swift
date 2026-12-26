// The words of a show beside its picture: the script that follows along, and the small page a closed iPhone Duo shows.
import SwiftUI

/// Every line of the show. The one being said is bright and stays in view, and a tap on any line plays from there.
struct ScriptRoll: View {
    let show: Screening
    @Environment(\.accessibilityReduceMotion) private var calm
    @Environment(\.dynamicTypeSize) private var type
    @State private var now: Int?
    @State private var held = false     // someone is reading ahead, so the page stays where they put it
    @State private var resting = false  // and their finger is off it

    var body: some View {
        let rows = show.lines
        ScrollViewReader { page in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 4) { ForEach(rows.indices, id: \.self) { n in line(rows[n], on: n == now).id(n) } }.padding(.horizontal, 16).padding(.vertical, 20)
            }
            .onScrollPhaseChange { _, phase in if phase == .interacting { held = true; resting = false } else if phase == .idle { resting = true } }
            .onChange(of: now) { if !held, !UIAccessibility.isVoiceOverRunning, let now { withAnimation(calm ? nil : .snappy) { page.scrollTo(now, anchor: type.isAccessibilitySize ? .top : .center) } } }
            .task(id: held && resting) {   // back to the show a few seconds after the last touch
                guard held, resting, (try? await Task.sleep(for: .seconds(6))) != nil else { return }
                held = false
                if let now { withAnimation(calm ? nil : .snappy) { page.scrollTo(now, anchor: type.isAccessibilitySize ? .top : .center) } }
            }
        }
        .task { let starts = rows.map(\.start); while !Task.isCancelled { let at = Fold.row(starts, at: show.seen); if at != now { now = at }; try? await Task.sleep(for: .milliseconds(200)) } }
        .accessibilityLabel("Script")
    }

    private func line(_ cue: Cue, on: Bool) -> some View {
        Button { held = false; show.seek(cue.start + 0.01); if !show.playing { show.play() } } label: {
            VStack(alignment: .leading, spacing: 3) {
                if !cue.who.isEmpty { Text(cue.who).textCase(.uppercase).font(Face.text(.footnote, bold: true)).foregroundStyle(Ink.gold) }
                Text(cue.who.isEmpty ? "[\(cue.text)]" : cue.text).font(Face.text(cue.who.isEmpty ? .callout : .body, bold: on)).foregroundStyle(on ? Ink.cream : Ink.hint).multilineTextAlignment(.leading).fixedSize(horizontal: false, vertical: true)
            }
            .padding(.horizontal, 14).padding(.vertical, 10).frame(maxWidth: .infinity, alignment: .leading)
            .background { if on { RoundedRectangle(cornerRadius: 12).fill(Ink.panel) } }
            .overlay(alignment: .leading) { if on { Capsule().fill(Ink.gold).frame(width: 4).padding(.vertical, 10) } }
            .contentShape(Rectangle())
        }.buttonStyle(.plain).disabled(!show.open).accessibilityElement(children: .combine).accessibilityHint("Plays from this line").accessibilityAddTraits(on ? .isSelected : [])
    }
}

/// The pocket radio: the poster, and the line being said in large letters.
struct PocketPage: View {
    let show: Screening
    @Environment(\.dynamicTypeSize) private var type
    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.25)) { _ in
            let rows = show.lines, now = Fold.row(rows.map(\.start), at: show.seen).map { rows[$0] }
            VStack(spacing: 14) {
                if !type.isAccessibilitySize { PosterPicture(id: show.item.id).aspectRatio(2 / 3, contentMode: .fit).clipShape(RoundedRectangle(cornerRadius: 14)).shadow(color: .black.opacity(0.5), radius: 14, y: 6).layoutPriority(1) }
                VStack(alignment: .leading, spacing: 10) {
                    Text(show.item.title).font(Face.head(.title3)).foregroundStyle(Ink.gold).fixedSize(horizontal: false, vertical: true).accessibilityAddTraits(.isHeader)
                    if let now {
                        if !now.who.isEmpty { Text(now.who).textCase(.uppercase).font(Face.text(.footnote, bold: true)).foregroundStyle(Ink.hint) }
                        ScrollView { Text(now.who.isEmpty ? "[\(now.text)]" : now.text).font(Face.text(.title3, bold: true)).frame(maxWidth: .infinity, alignment: .leading) }.scrollBounceBehavior(.basedOnSize).id(now.start)
                    }
                }.frame(maxWidth: .infinity, alignment: .leading).frame(height: type.isAccessibilitySize ? nil : 168, alignment: .top)
            }.padding(.horizontal, 22).padding(.vertical, 12).frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .task { while !Task.isCancelled { show.watch(); try? await Task.sleep(for: .milliseconds(33)) } }   // the picture does this elsewhere: it notices that the sound has ended
    }
}

extension View {
    /// Tells the page where the fold is, whenever the phone is bent. Older systems and other phones have none.
    func crease(_ proxy: GeometryProxy) -> CGRect? {
        #if BENCH
        if let i = Trial.words.firstIndex(of: "crease"), i + 1 < Trial.words.count {   // for tests: a fold across the middle, or down it
            let s = proxy.size; return Trial.words[i + 1] == "down" ? CGRect(x: s.width / 2 - 10, y: 0, width: 20, height: s.height) : CGRect(x: 0, y: s.height / 2 - 10, width: s.width, height: 20)
        }
        #endif
        if #available(iOS 27.1, *) { return proxy.reservedRegions(kind: .division).first?.frame }
        return nil
    }
}
