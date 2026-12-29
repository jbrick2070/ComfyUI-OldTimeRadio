// Paints a kept show for a look, one picture at a time, and the sheet on the Watch screen where a look is chosen. Every picture is kept as soon as
// it is done, so stopping, leaving the app or a crash loses at most one.
import SwiftUI

@MainActor @Observable final class PaintShop {
    static let shared = PaintShop()
    private(set) var show: UUID?          // whose pictures are being painted now
    private(set) var look = ""            // and for which look
    private(set) var done = 0
    private(set) var total = 0
    private(set) var latest: UIImage?
    private(set) var subject = ""         // who or what the latest one is
    private(set) var trouble = ""         // what went wrong, for `look` of `troubled`
    private(set) var troubled: UUID?
    private(set) var stopping = false
    private(set) var seconds = 0.0
    private var work: Task<Bool, Never>?
    var working: Bool { work != nil }
    /// Set by the front door: why the phone is too busy to paint, or nil.
    @ObservationIgnored var busy: () -> String? = { nil }

    /// Whether anything can be painted now, in words when it cannot.
    func hold(_ look: Look) -> String? {
        if let why = busy() { return why }
        if Heat.critical { return "The \(Device.name) is too hot to paint. Let it cool for a few minutes." }
        ModelStore.shared.measure()
        return ModelStore.shared.free < 60_000_000 ? "There is no room left on this \(Device.name) for the pictures." : nil
    }
    static func models(_ look: Look) -> [AIModel] { AIModel.pictures.filter { model in look.steps.contains { $0.maker == model.id } } }

    /// Paints what is missing. True when every picture is there at the end.
    func paint(_ id: UUID, _ look: Look) async -> Bool {
        guard work == nil else { return false }
        let task = Task { await run(id, look) }
        work = task
        defer { work = nil }
        return await withTaskCancellationHandler { await task.value } onCancel: { task.cancel() }
    }
    func stop() { if work != nil { stopping = true; work?.cancel() } }

    private func run(_ id: UUID, _ look: Look) async -> Bool {
        let shelf = Shelf.shared, store = ModelStore.shared
        trouble = ""; troubled = id; self.look = look.id; stopping = false; latest = nil; subject = ""; done = 0; total = 0; seconds = 0
        guard let item = shelf.items.first(where: { $0.id == id }), let plan = shelf.visuals(id, look: look.id) else { trouble = "That show could not be opened."; return false }
        await shelf.stage(id)
        let jobs = PaintRoom.jobs(plan, item.script, look), every = PaintRoom.jobs(plan, item.script, look, all: true).count
        guard !jobs.isEmpty else { return true }
        if let why = hold(look) { trouble = why; return false }
        // One maker at a time, so only one model is ever in memory. A look can only get here with makers this app has.
        guard jobs.allSatisfy({ $0.picture.maker == "nano" }), store.state(.nano) == .ready else { trouble = "\(Self.models(look).first?.name ?? "The painter") needs its download."; return false }
        show = id; total = every; done = every - jobs.count; store.drawing = AIModel.nano.id
        shelf.stop(); Awake.begin()
        defer { show = nil; stopping = false; store.drawing = nil; Awake.end() }
        let began = Date(), folder = ModelStore.folder(.nano)
        // Apple's model reads what the painter will be told, whenever the show was written. Shakespeare and the classics were read before they went in.
        var told = [Bool](repeating: true, count: jobs.count)
        if item.script.flatMap({ Banks.shared.bank($0.bank) }).map(Banks.shared.famous) != true {
            for n in jobs.indices {
                do { try await Safety.shared.read(jobs[n].picture.words, .picture) } catch {
                    if Task.isCancelled { return false }
                    guard Safety.held(error) != nil else { trouble = error.localizedDescription; return false }
                    told[n] = false
                }
            }
        }
        let (landings, tell) = AsyncStream.makeStream(of: (PaintRoom.Done, UInt64).self)
        let job = Task.detached(priority: .userInitiated) { [told] in
            defer { tell.finish() }
            var again = 0
            let atelier = try Atelier("nano", folder: folder)
            let left = try atelier.paint(jobs.enumerated().map { (told[$0] ? $1.words : "", $1.plain, UInt64($1.picture.seed)) }, tries: PaintRoom.tries, go: { !Task.isCancelled && ProcessInfo.processInfo.thermalState != .critical }) { n, image, seed, turn in
                let one = PaintRoom.finish(image, jobs[n])
                if !one.good, turn < PaintRoom.tries { again += 1; return false }
                guard atelier.eye.fine(one.image) else { return nil }   // a figure cut out of its background is looked at again
                tell.yield((one, seed)); return true
            }
            return (again, left)
        }
        var kept = 0
        await withTaskCancellationHandler {
            for await (one, seed) in landings {
                var picture = one.picture; picture.seed = Int(seed)
                guard trouble.isEmpty else { continue }
                if let why = await shelf.keepArt(id, look: look.id, picture, one.image) { trouble = why; job.cancel(); continue }
                kept += 1; done += 1; latest = UIImage(cgImage: one.image)
                subject = picture.kind == .place ? "A place in the story" : String(picture.id.dropFirst("person ".count)).capitalized
            }
        } onCancel: { job.cancel() }
        var again = 0, held = 0
        do { (again, held) = try await job.value } catch { if trouble.isEmpty { trouble = "The painting stopped. \(error.localizedDescription)" } }
        seconds = Date().timeIntervalSince(began)
        if trouble.isEmpty, held > 0, !Task.isCancelled, !Heat.critical { trouble = held == 1 ? "One picture was held back by the safety check. Try another look." : "\(held) pictures were held back by the safety check. Try another look." }
        if trouble.isEmpty, kept < jobs.count, !Task.isCancelled { trouble = "The \(Device.name) got too hot, so painting stopped. What is done is kept." }
        print("PAINTED \(kept) of \(jobs.count) for '\(item.title)' in \(seconds) s, \(again) painted again, memory \(memoryMB()), peak \(memoryMB(peak: true)) MB, heat \(ProcessInfo.processInfo.thermalState.rawValue) \(trouble)")
        let rooms = shelf.rooms(id)
        await Task.detached { Depth.read(rooms) }.value
        if kept == jobs.count, shelf.wear(id, look: look.id) { await shelf.makePoster(id) }   // half a set is kept, but not worn
        return kept == jobs.count
    }
}

/// The looks this show can be seen in: what each one is, the AI that makes it, and what it still needs.
struct LooksSheet: View {
    let show: Screening
    @Environment(\.dismiss) private var dismiss
    @Environment(\.accessibilityReduceMotion) private var calm
    private let shop = PaintShop.shared, store = ModelStore.shared

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text("Pick a look").font(Face.head(.title2)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                    Spacer()
                    if !shop.working { Button("Done") { dismiss() }.font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minWidth: 52, minHeight: 44) }
                }
                ForEach(Looks.shared.all) { row($0) }
            }.padding(20).fixedSize(horizontal: false, vertical: true)
        }
        .foregroundStyle(Ink.cream).tint(Ink.gold).background(Ink.night.ignoresSafeArea()).presentationDetents([.medium, .large]).presentationSizing(.page).preferredColorScheme(.dark)
        .interactiveDismissDisabled(shop.working)
    }

    private func row(_ look: Look) -> some View {
        let chosen = show.look == look.id, left = show.unpainted(look), painting = shop.show == show.item.id && shop.look == look.id, needs = PaintShop.models(look).filter { store.state($0) != .ready }
        return VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text(look.name).font(Face.text(.headline)); Spacer()
                if chosen { Label("On now", systemImage: "checkmark").font(Face.text(.subheadline, bold: true)).foregroundStyle(Ink.gold) }
            }
            Text(look.line).font(Face.text(.subheadline))
            if !look.steps.isEmpty { Text("Painted by \(PaintShop.models(look).map(\.name).joined(separator: " and "))").font(Face.text(.footnote)).foregroundStyle(Ink.hint) }
            if !look.steps.isEmpty, show.item.script == nil { Text("This show was made before its people and places were kept, so there is nothing to paint from.").font(Face.text(.callout)) }
            else if painting { progress }
            else if left > 0, let model = needs.first { ModelCard(model: model) }
            else if left > 0 {
                Button { Task { await show.paint(look); if show.look == look.id, show.unpainted(look) == 0 { dismiss() } } } label: { Text(left == show.pictures(look) ? "Paint \(left) pictures" : "Paint the last \(left)").frame(maxWidth: .infinity) }.buttonStyle(Big()).disabled(shop.working || shop.busy() != nil)
                Text(shop.busy() ?? "It happens on this \(Device.name), with no internet. The show waits while it paints.").font(Face.text(.footnote))
            } else if !chosen { Button { show.wear(look); Task { await Shelf.shared.makePoster(show.item.id) }; dismiss() } label: { Text("Use this look").frame(maxWidth: .infinity) }.buttonStyle(Big(quiet: true)).disabled(shop.working) }
            if !look.steps.isEmpty, !painting, !shop.trouble.isEmpty, shop.troubled == show.item.id, shop.look == look.id { Text(shop.trouble).font(Face.text(.callout)).foregroundStyle(Ink.red) }
        }
        .padding(14).background(RoundedRectangle(cornerRadius: 14).fill(chosen ? Ink.velvet : Ink.panel))
        .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Ink.gold.opacity(chosen ? 1 : 0), lineWidth: 2))
    }

    private var progress: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let latest = shop.latest {
                Image(uiImage: latest).resizable().scaledToFit().frame(maxWidth: .infinity, maxHeight: 240).background(Ink.mat).clipShape(RoundedRectangle(cornerRadius: 10))
                    .id(shop.done).transition(calm ? .identity : .opacity).accessibilityLabel(shop.subject)
                Text(shop.subject).font(Face.text(.subheadline, bold: true))
            }
            ProgressView(value: Double(shop.done), total: Double(max(1, shop.total))).tint(Ink.gold).accessibilityLabel("Pictures painted").accessibilityValue("\(shop.done) of \(shop.total)")
            HStack {
                Text(shop.done == 0 ? "Getting the paints ready" : "\(shop.done) of \(shop.total)").font(Face.text(.callout)).monospacedDigit(); Spacer()
                Button(shop.stopping ? "Stopping…" : "Stop") { shop.stop() }.disabled(shop.stopping).font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minWidth: 52, minHeight: 44)
            }
        }.animation(calm ? nil : .easeOut(duration: 0.4), value: shop.done)
    }
}
