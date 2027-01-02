// How the app introduces its AI: a chip with the real name wherever one works, a card with its bar where you
// choose one, and one page that lists them all with the room left on the phone.
import SwiftUI

struct ModelIcon: View {
    let model: AIModel
    var side: CGFloat = 44
    var body: some View {
        Image(systemName: model.icon).font(.system(size: side * 0.45, weight: .bold)).foregroundStyle(Ink.gold)
            .frame(width: side, height: side).background(RoundedRectangle(cornerRadius: side * 0.25).fill(Ink.mat)).accessibilityHidden(true)
    }
}

/// "Made by": the models behind a page. Tap one to read about it.
struct ModelCredits: View {
    let models: [AIModel]
    @State private var reading: AIModel?
    @State private var wrong: Reported?
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("The AI doing the work").font(Face.text(.headline))
            ForEach(models) { model in
                Button { reading = model } label: {
                    HStack(spacing: 12) {
                        ModelIcon(model: model, side: 40)
                        VStack(alignment: .leading, spacing: 2) { Text(model.name).font(Face.text(.callout, bold: true)); Text(model.job).font(Face.text(.footnote)) }
                        Spacer(minLength: 0)
                        Image(systemName: "info.circle").foregroundStyle(Ink.gold).accessibilityHidden(true)
                    }.multilineTextAlignment(.leading).frame(minHeight: 48).contentShape(Rectangle())
                }.buttonStyle(.plain).accessibilityElement(children: .combine).accessibilityHint("Tells you about this AI")
            }
            ReportButton { wrong = .app("the AI models page") }.sheet(item: $wrong) { ReportPage(about: $0) }
        }.sheet(item: $reading) { ModelStory(model: $0) }
    }
}

struct ModelStory: View {
    let model: AIModel
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack(spacing: 14) {
                    ModelIcon(model: model, side: 64)
                    VStack(alignment: .leading, spacing: 4) {
                        Text(model.name).font(Face.head(.title2)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                        Text("by \(model.maker)").font(Face.text(.subheadline))
                    }
                }
                Text(model.job).font(Face.text(.title3, bold: true))
                Text(model.story).font(Face.text(.body))
                fact("Size", model.bytes.map(ModelStore.size) ?? "Part of iOS")
                fact("Works", "On this \(Device.name), with no internet")
                fact("License", model.license)
                Link(destination: model.page) { Label("Its page on the web", systemImage: "arrow.up.right.square").frame(maxWidth: .infinity) }.buttonStyle(Big(quiet: true))
                Button { dismiss() } label: { Text("Done").frame(maxWidth: .infinity) }.buttonStyle(Big())
            }.padding(20).fixedSize(horizontal: false, vertical: true)
        }
        .foregroundStyle(Ink.cream).background(Ink.night.ignoresSafeArea()).presentationDetents([.large]).presentationSizing(.page).preferredColorScheme(.dark)
    }
    private func fact(_ name: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) { Text(name).font(Face.text(.footnote)).foregroundStyle(Ink.hint); Text(value).font(Face.text(.callout)) }.accessibilityElement(children: .combine)
    }
}

/// One model with its bar: empty until it is downloaded, filling as it arrives, full once it is on the phone.
struct ModelCard: View {
    let model: AIModel
    var chosen: Bool? = nil           // nil where there is nothing to choose
    var choose: () -> Void = {}
    private let store = ModelStore.shared
    @State private var reading = false
    @State private var asking = false
    private var state: ModelStore.State { store.state(model) }
    private var size: String { model.bytes.map(ModelStore.size) ?? "" }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                if let chosen {
                    Button(action: choose) { name.contentShape(Rectangle()) }.buttonStyle(.plain).accessibilityAddTraits(chosen ? .isSelected : [])
                } else { name.accessibilityElement(children: .combine) }
                Button { reading = true } label: { Image(systemName: "info.circle").font(Face.text(.title3)).foregroundStyle(Ink.gold).frame(width: 44, height: 44).contentShape(Rectangle()) }
                    .accessibilityLabel("About \(model.name)")
            }
            bar
            ViewThatFits(in: .horizontal) { HStack { status.fixedSize(); Spacer(minLength: 8); action }; VStack(alignment: .leading, spacing: 8) { status; action } }
            if let trouble = store.trouble[model.id] { Text(trouble).font(Face.text(.callout)).foregroundStyle(Ink.red) }
        }
        .padding(14).background(RoundedRectangle(cornerRadius: 14).fill(chosen == true ? Ink.velvet : Ink.panel))
        .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Ink.gold.opacity(chosen == true ? 1 : 0), lineWidth: 2))
        .sheet(isPresented: $reading) { ModelStory(model: model) }
        .confirmationDialog(store.shared(model) ? "Remove \(model.name)? It is in the shared folder, so other apps lose it too." : "Remove \(model.name)? You can download it again.", isPresented: $asking, titleVisibility: .visible) {
            Button("Remove", role: .destructive) { store.remove(model) }
        }
    }

    private var name: some View {
        Row(spacing: 12) {
            ModelIcon(model: model)
            VStack(alignment: .leading, spacing: 2) { Text(model.name).font(Face.text(.headline)); Text(model.job).font(Face.text(.subheadline)) }
            Spacer(minLength: 0)
        }.multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading)
    }
    private var bar: some View {
        GeometryReader { box in
            Capsule().fill(Ink.night)
            Capsule().fill(Ink.gold).frame(width: max(store.share(model) > 0 ? 10 : 0, box.size.width * store.share(model)))
        }.frame(height: 10).overlay(Capsule().strokeBorder(Ink.hint.opacity(0.6), lineWidth: 1)).accessibilityHidden(true)
    }
    private var status: some View {
        Group {
            switch state {
            case .ready: Text(model.bytes == nil ? "Part of iOS" : model.source == nil ? "Built in, \(size)" : store.shared(model) ? "In your shared folder, \(size)" : "On this \(Device.name), \(size)")
            case .loading: Text("\(Int(store.share(model) * 100))% of \(size)").monospacedDigit()
            case .finishing: Text("Getting it ready")
            case .missing: Text(store.share(model) > 0 ? "Paused at \(Int(store.share(model) * 100))% of \(size)" : "Download needed, \(size)")
            }
        }.font(Face.text(.subheadline, bold: true))
    }
    @ViewBuilder private var action: some View {
        switch state {
        case .missing:
            HStack(spacing: 4) {
                if store.canRemove(model) { small("Remove", quiet: true) { asking = true } }
                small(store.share(model) > 0 ? "Continue" : "Download") { choose(); store.download(model) }
            }
        case .loading: small("Pause") { store.pause(model) }
        case .finishing: ProgressView().tint(Ink.gold)
        case .ready: if store.canRemove(model) { small("Remove", quiet: true) { asking = true } }
        }
    }
    private func small(_ title: String, quiet: Bool = false, _ act: @escaping () -> Void) -> some View {
        Button(title, action: act).font(Face.text(.subheadline, bold: true)).foregroundStyle(quiet ? Ink.gold : Ink.night).padding(.horizontal, 16).frame(minHeight: 44)
            .background(Capsule().fill(quiet ? .clear : Ink.gold)).buttonStyle(.plain).accessibilityLabel("\(title) \(model.name)")
    }
}

/// How full the phone is.
struct RoomLeft: View {
    private let store = ModelStore.shared
    var body: some View {
        let used = 1 - Double(store.free) / Double(max(1, store.total))
        VStack(alignment: .leading, spacing: 6) {
            Text("\(ModelStore.size(store.free)) free on this \(Device.name)").font(Face.text(.headline))
            GeometryReader { box in
                Capsule().fill(Ink.night)
                Capsule().fill(Ink.hint).frame(width: box.size.width * min(1, max(0, used)))
            }.frame(height: 10).overlay(Capsule().strokeBorder(Ink.hint.opacity(0.6), lineWidth: 1)).accessibilityHidden(true)
            Text("of \(ModelStore.size(store.total))").font(Face.text(.footnote))
        }.accessibilityElement(children: .combine).onAppear { store.measure() }
    }
}

struct ModelsPage: View {
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    Text("The AI inside").textCase(.uppercase).font(Face.head(.largeTitle)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                    Text("These are real AI models with real names. They all run on this \(Device.name).").font(Face.text(.body))
                    RoomLeft()
                    ForEach(AIModel.all) { ModelCard(model: $0) }
                    MoreWays()
                    Text("The icons are ours, not the makers’ logos.").font(Face.text(.footnote))
                }.page()
            }
            .background(Ink.night.ignoresSafeArea()).toolbarBackground(.hidden, for: .navigationBar)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() }.foregroundStyle(Ink.gold) } }
        }.foregroundStyle(Ink.cream).tint(Ink.gold).preferredColorScheme(.dark)
    }
}

/// For those who like to look under the hood. Nobody needs any of this: the Download buttons do it all.
struct MoreWays: View {
    private let store = ModelStore.shared
    private enum Ask { case share, adopt }
    @State private var open = Trial.words.contains("moreways")
    @State private var asked = Ask.share
    @State private var picking = false
    @State private var stopping = false
    @State private var busy = false
    @State private var news = ""
    var body: some View {
        DisclosureGroup(isExpanded: $open) {
            VStack(alignment: .leading, spacing: 22) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Use a model you already have").font(Face.text(.headline))
                    Text("Did you download NanoDiffuser or Nitro-E before? Show us its folder. We check every file’s SHA-256 and take only the exact files we have tested.").font(Face.text(.subheadline))
                    Button { asked = .adopt; picking = true } label: { Text("Find it in Files").frame(maxWidth: .infinity) }.buttonStyle(Big(quiet: true)).disabled(busy)
                    if !news.isEmpty { Text(news).font(Face.text(.callout, bold: true)) }
                }
                VStack(alignment: .leading, spacing: 8) {
                    Text("Share models with other apps").font(Face.text(.headline))
                    Text(store.sharing ? "NanoDiffuser is kept in your “AI Models” folder. Other apps you allow can use it, so it is not downloaded twice."
                         : store.lostFolder ? "Your shared folder can’t be found. It may have been moved or deleted. Pick it again, or go on without it."
                         : "Pick a place once, such as On My \(Device.name). This app makes an “AI Models” folder there, and other apps can use what is in it.").font(Face.text(.subheadline))
                    Text("Nitro-E is made ready for this app alone, so it stays here.").font(Face.text(.footnote)).foregroundStyle(Ink.hint)
                    if !store.sharing { Button { asked = .share; picking = true } label: { Text("Pick a place").frame(maxWidth: .infinity) }.buttonStyle(Big(quiet: true)).disabled(busy) }
                    if store.sharing || store.lostFolder { Button { stopping = true } label: { Text("Stop sharing").frame(maxWidth: .infinity) }.buttonStyle(Big(quiet: true)).disabled(busy) }
                    if !store.shareTrouble.isEmpty { Text(store.shareTrouble).font(Face.text(.callout)).foregroundStyle(Ink.red) }
                }
                if busy { HStack { ProgressView().tint(Ink.gold); Text("Checking every file").font(Face.text(.callout)) } }
            }.multilineTextAlignment(.leading).fixedSize(horizontal: false, vertical: true).padding(.top, 14)
        } label: { Text("More ways to get models").font(Face.text(.headline)).foregroundStyle(Ink.cream).frame(minHeight: 44) }
        .tint(Ink.gold).padding(14).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
        .fileImporter(isPresented: $picking, allowedContentTypes: [.folder]) { result in
            guard case .success(let folder) = result else { return }
            busy = true
            Task { if asked == .share { await store.share(in: folder) } else { news = await store.adopt(from: folder) }; busy = false }
        }
        .confirmationDialog("This app takes its own copies back. The folder and its models stay where they are.", isPresented: $stopping, titleVisibility: .visible) {
            Button("Stop sharing") { busy = true; Task { await store.stopSharing(); busy = false } }
        }
    }
}
