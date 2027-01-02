// About this app: which version it is, what stays on the phone, and whose work it stands on, with every license to read in full.
import SwiftUI

/// Somebody else's work inside the app, and the terms it came with.
struct Thanks: Identifiable {
    let name: String, by: String, license: String, file: String   // the file in licenses/, without .txt
    var change = ""   // what we did to it, where the license asks
    var id: String { name }
    static let all: [Thanks] = [
        Thanks(name: "Kokoro-82M", by: "hexgrad", license: "Apache 2.0", file: "Apache-2.0", change: "Made smaller, with half as many digits in each number."),
        Thanks(name: "sherpa-onnx", by: "the k2-fsa project", license: "Apache 2.0", file: "Apache-2.0"),
        Thanks(name: "LipSync-2D", by: "Lumonopolis", license: "Apache 2.0", file: "Apache-2.0", change: "Learned from LibriSpeech, FLEURS and Zeroth-Korean, CC BY 4.0, and Common Voice, CC0."),
        Thanks(name: "NSFW Image Detection 384", by: "Marqo", license: "Apache 2.0", file: "Apache-2.0", change: "Converted to ONNX."),
        Thanks(name: "Depth Anything V2 Small", by: "Lihe Yang and others, prepared for iPhone by Apple", license: "Apache 2.0", file: "Apache-2.0"),
        Thanks(name: "Magenta RealTime 2", by: "Google", license: "CC BY 4.0", file: "CC-BY-4.0", change: "Converted to run on an iPhone."),
        Thanks(name: "Mini Pixel Art", by: "AnticPan", license: "MIT", file: "MIT"),
        Thanks(name: "ONNX Runtime", by: "Microsoft", license: "MIT", file: "MIT"),
        Thanks(name: "NanoDiffuser", by: "utkucoban, from Stable Diffusion by Stability AI", license: "OpenRAIL++-M", file: "OpenRAIL", change: "Only if you download it."),
        Thanks(name: "Nitro-E, with Llama 3.2", by: "AMD and Meta", license: "MIT and Llama 3.2 Community License", file: "Llama-3.2", change: "Only if you download it. Built with Llama."),
    ]
    var text: String { (try? String(contentsOf: Bundle.main.bundleURL.appending(path: "licenses/\(file).txt"), encoding: .utf8)) ?? "" }
}

struct AboutPage: View {
    @Environment(\.dismiss) private var dismiss
    @State private var copied = false
    @State private var reading: Thanks?
    @State private var wrong: Reported?
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("About").textCase(.uppercase).font(Face.head(.largeTitle)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                        Text("\(Release.name) is a little studio for radio plays with pictures. AI writes, speaks, scores and paints them, right here on your \(Device.name).").font(Face.text(.body))
                    }
                    Button { UIPasteboard.general.string = Release.line + ", iOS " + UIDevice.current.systemVersion; copied = true } label: {
                        Row {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Version \(Release.number)").font(Face.text(.headline))
                                if !Release.mark.isEmpty { Text("Source \(Release.mark)").font(Face.text(.footnote)).foregroundStyle(Ink.hint) }
                            }
                            Spacer(minLength: 8)
                            Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc").font(Face.text(.subheadline, bold: true)).foregroundStyle(Ink.gold)
                        }.frame(maxWidth: .infinity, alignment: .leading).padding(14).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel)).contentShape(Rectangle())
                    }.buttonStyle(.plain).sensoryFeedback(.success, trigger: copied) { _, now in now }.accessibilityElement(children: .combine).accessibilityHint("Copies the version, for a message about a problem")
                    part("Yours, and only yours", "Your ideas, scripts, shows and pictures are made on this \(Device.name) and stay on it until you share them. There is no account, no ads and no tracking, and we never see any of it, unless you send us a report.")
                    part("When it uses the internet", "Only to download an extra AI you ask for, to read the headlines when you choose a news show or add a website, or to send a report you wrote. Everything else works in airplane mode.")
                    part("Made by AI", "The people, voices, pictures and music are invented. Any likeness to a real person is chance. AI gets facts wrong, so do not take a story as news.")
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Something wrong?").font(Face.text(.title3, bold: true)).accessibilityAddTraits(.isHeader)
                        Text("\(Release.name) is made by \(Release.maker). Write any time.").font(Face.text(.body))
                        ReportButton { wrong = .app("the About page") }
                        if let letter = Release.letter { Link(destination: letter) { Label(Release.contact, systemImage: "envelope").font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minHeight: 44).contentShape(Rectangle()) }.accessibilityHint("Starts an email") }
                        Link(destination: Release.privacy) { Label("Privacy policy", systemImage: "hand.raised").font(Face.text(.headline)).foregroundStyle(Ink.gold).frame(minHeight: 44).contentShape(Rectangle()) }.accessibilityHint("Opens the web page")
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        Text("With thanks to").font(Face.text(.title3, bold: true)).accessibilityAddTraits(.isHeader)
                        ForEach(Thanks.all) { one in
                            Button { reading = one } label: {
                                HStack(spacing: 12) {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(one.name).font(Face.text(.headline))
                                        Text("\(one.by). \(one.license).").font(Face.text(.subheadline))
                                        if !one.change.isEmpty { Text(one.change).font(Face.text(.footnote)).foregroundStyle(Ink.hint) }
                                    }.multilineTextAlignment(.leading)
                                    Spacer(minLength: 0)
                                    Image(systemName: "chevron.right").foregroundStyle(Ink.gold).accessibilityHidden(true)
                                }.padding(.vertical, 6).frame(minHeight: 48).contentShape(Rectangle())
                            }.buttonStyle(.plain).accessibilityElement(children: .combine).accessibilityHint("Shows the license")
                        }
                        Text("The classics are public-domain texts from Project Gutenberg, and Shakespeare’s are from Standard Ebooks.").font(Face.text(.footnote)).foregroundStyle(Ink.hint)
                    }
                }.page()
            }
            .background(Ink.night.ignoresSafeArea()).toolbarBackground(.hidden, for: .navigationBar)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() }.foregroundStyle(Ink.gold) } }
            .navigationDestination(item: $reading) { LicensePage(one: $0) }
            .sheet(item: $wrong) { ReportPage(about: $0) }
        }.foregroundStyle(Ink.cream).tint(Ink.gold).preferredColorScheme(.dark)
    }
    private func part(_ title: String, _ words: String) -> some View {
        VStack(alignment: .leading, spacing: 6) { Text(title).font(Face.text(.title3, bold: true)).accessibilityAddTraits(.isHeader); Text(words).font(Face.text(.body)) }
    }
}

private struct LicensePage: View {
    let one: Thanks
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text(one.name).font(Face.head(.title2)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                // In pieces, because one very long text is slow to lay out.
                LazyVStack(alignment: .leading, spacing: 10) { ForEach(Array(one.text.components(separatedBy: "\n\n").enumerated()), id: \.offset) { Text($1).font(Face.text(.footnote)).textSelection(.enabled) } }
            }.frame(maxWidth: .infinity, alignment: .leading).page()
        }.background(Ink.night.ignoresSafeArea()).toolbarBackground(.hidden, for: .navigationBar)
    }
}

extension Thanks: Hashable { static func == (a: Thanks, b: Thanks) -> Bool { a.id == b.id }; func hash(into hasher: inout Hasher) { hasher.combine(id) } }
