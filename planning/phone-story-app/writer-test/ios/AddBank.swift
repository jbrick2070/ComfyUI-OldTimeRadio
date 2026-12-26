// Where people add a place stories come from: their own ideas, a website's news, or a script they wrote.
import SwiftUI

struct AddBank: View {
    let pages: Pages?, replacing: String?   // something already written, opened again, and the bank the new one takes the place of
    let added: (String) -> Void
    private enum Kind: String, CaseIterable { case ideas = "Ideas", news = "News", script = "Script" }
    @State private var kind = Trial.words.contains("script") ? Kind.script : Kind.ideas
    @SceneStorage private var name: String
    @SceneStorage private var author: String
    @SceneStorage private var ideas: String
    @SceneStorage private var address: String
    @SceneStorage private var script: String
    @State private var fault = ""        // what keeps the script from being performed, a moment after the last key
    @State private var picking = false
    @State private var voices: [String: String] = [:]   // who is a man and who is a woman
    @State private var trouble = ""
    @State private var asking: Task<Void, Never>?
    @FocusState private var typing: Bool
    @Environment(\.dismiss) private var dismiss

    /// What is being changed has its own boxes, so it never covers something new that is half written.
    init(_ pages: Pages? = nil, replacing: String? = nil, added: @escaping (String) -> Void) {
        self.pages = pages; self.replacing = replacing; self.added = added
        let own = pages == nil ? "own" : "change"
        _name = SceneStorage(wrappedValue: "", "\(own) name"); _author = SceneStorage(wrappedValue: "", "\(own) author"); _ideas = SceneStorage(wrappedValue: "", "\(own) ideas")
        _address = SceneStorage(wrappedValue: "", "\(own) address"); _script = SceneStorage(wrappedValue: "", "\(own) script")
        if let pages { _kind = State(initialValue: pages.script ? .script : .ideas); _voices = State(initialValue: pages.voices) }
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if pages == nil { Picker("What to add", selection: $kind) { ForEach(Kind.allCases, id: \.self) { Text($0.rawValue) } }.pickerStyle(.segmented) }
                    switch kind {
                    case .ideas:
                        Text("Your story ideas, one on each line. The AI writes the show from the one you pick.").font(Face.text(.callout))
                        box("Name", $name, "Bedtime stories")
                        box("Ideas", $ideas, "A lighthouse keeper hears a voice on the radio.\nTwo sisters find a map in a piano.", lines: 5...14)
                    case .news:
                        Text("A website’s news. The AI makes up a story from the headline you pick, and the announcer reads the real news at the end. It needs the site’s RSS address.").font(Face.text(.callout))
                        box("Name", $name, "My town news")
                        box("RSS address", $address, "example.com/feed").textInputAutocapitalization(.never).autocorrectionDisabled().keyboardType(.URL)
                    case .script:
                        Text("Your own script, performed word for word.").font(Face.text(.callout))
                        box("Title", $name, "The Last Train")
                        box("Written by", $author, "You can leave this empty")
                        box("Script", $script, "SCENE: A train station at night\nMARA: Is this the last train?\n[SOUND: train whistle]\nFINN: It left an hour ago.", lines: 8...20)
                        helpers
                        count
                        if let story = try? read().get() { people(story) } else if !fault.isEmpty { Text(fault).font(Face.text(.callout)).foregroundStyle(Ink.red) }
                    }
                    if !trouble.isEmpty { Text(trouble).font(Face.text(.callout)).foregroundStyle(Ink.red) }
                    Button { typing = false; add() } label: { Text(asking != nil ? "Asking the website…" : replacing == nil ? "Add it" : "Save it").frame(maxWidth: .infinity) }.buttonStyle(Big()).disabled(!ready || asking != nil)
                    Text("It stays on this \(Device.name).").font(Face.text(.footnote))
                }.padding(.top, 20).page()
            }.scrollDismissesKeyboard(.interactively)
            .background(Ink.night).navigationTitle(pages == nil ? "Add your own" : kind == .script ? "Change the script" : "Change the ideas").navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } } }
        }
        .foregroundStyle(Ink.cream).tint(Ink.gold).preferredColorScheme(.dark)
        .onChange(of: [name, author, ideas, address, script, kind.rawValue]) { trouble = "" }
        .onAppear { if let pages { name = pages.name; author = pages.author; if pages.script { script = pages.text } else { ideas = pages.text } } }
        .task(id: script) {
            fault = ""
            guard kind == .script, !clean(script).isEmpty, (try? await Task.sleep(for: .seconds(0.8))) != nil else { return }
            if case .failure(let error) = read() { fault = error.localizedDescription }
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.plainText]) { got in
            guard case .success(let file) = got else { return }
            let mine = file.startAccessingSecurityScopedResource(); defer { if mine { file.stopAccessingSecurityScopedResource() } }
            if let size = try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize, size < 200_000, let data = try? Data(contentsOf: file), let text = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .isoLatin1) {
                script = text; if clean(name).isEmpty { name = file.deletingPathExtension().lastPathComponent }
            } else { trouble = "That file could not be read. It should be plain text, and shorter than a book." }
        }
        .onDisappear { asking?.cancel() }
    }

    private func box(_ label: String, _ words: Binding<String>, _ hint: String, lines: ClosedRange<Int> = 1...1) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label).font(Face.text(.headline)).accessibilityHidden(true)
            TextField(label, text: words, prompt: Text(hint).foregroundStyle(Ink.hint), axis: lines.upperBound > 1 ? .vertical : .horizontal)
                .lineLimit(lines).focused($typing).padding(14).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
        }
    }

    /// Adds the next line in the right form, so nobody has to remember how it is written.
    private var helpers: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 10) {
                ForEach([("Scene", "SCENE: "), ("Line", "NAME: "), ("Sound", "[SOUND: door]")], id: \.0) { name, line in Button("Add \(name.lowercased())", systemImage: "plus") { script += (script.isEmpty || script.hasSuffix("\n") ? "" : "\n") + line; typing = true } }
                Button("Open a file", systemImage: "folder") { typing = false; picking = true }
            }.font(Face.text(.callout, bold: true)).foregroundStyle(Ink.gold).buttonStyle(.bordered).buttonBorderShape(.capsule).controlSize(.large)
        }
    }
    private var count: some View {
        let words = script.split(whereSeparator: \.isWhitespace).count
        return Text("\(words.formatted()) words. A show can have about \(OwnBanks.mostWords.formatted()), in up to \(Script.most) scenes.").font(Face.text(.footnote)).foregroundStyle(words > OwnBanks.mostWords ? Ink.red : Ink.cream)
    }

    private func people(_ story: Story) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("The voices").font(Face.text(.headline))
            ForEach(story.cast, id: \.name) { one in
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(one.name.capitalized)
                        if let first = story.scenes.lazy.flatMap(\.rows).first(where: { $0.speaker == one.name }) { Text("“\(first.text)”").font(Face.text(.footnote)).foregroundStyle(Ink.hint).lineLimit(1) }
                    }
                    Spacer()
                    Picker("Voice for \(one.name.capitalized)", selection: Binding(get: { voices[one.name] ?? one.gender }, set: { voices[one.name] = $0 })) { Text("Any voice").tag(""); Text("Woman").tag("female"); Text("Man").tag("male") }.tint(Ink.gold)
                }.frame(minHeight: 44)
            }
        }
    }

    private func clean(_ text: String) -> String { text.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var ready: Bool { !clean(name).isEmpty && !clean(kind == .ideas ? ideas : kind == .news ? address : script).isEmpty }
    private func read() -> Result<Story, Error> { Result { try OwnBanks.story(title: clean(name), author: clean(author), text: script) } }

    private func add() {
        do {
            switch kind {
            case .ideas:
                done(try OwnBanks.add(ideas: ideas.split(whereSeparator: \.isNewline).map { clean(String($0)) }.filter { !$0.isEmpty }, name: clean(name))); ideas = ""
            case .script:
                var story = try read().get()
                story.cast = story.cast.map { CastMember(name: $0.name, gender: voices[$0.name] ?? $0.gender, card: "") }
                done(try OwnBanks.add(script: story)); script = ""; author = ""
            case .news:
                guard let link = OwnBanks.address(address) else { trouble = "That does not look like a web address."; return }
                let name = clean(name)
                asking = Task {
                    defer { asking = nil }
                    do {
                        let items = try await Wire.fetch(Feed(name: name, url: link))
                        try Task.checkCancellation()
                        done(try OwnBanks.add(feed: link, name: name, items: Array(items.prefix(Wire.most)))); address = ""
                    } catch { if !Task.isCancelled { trouble = error.localizedDescription } }
                }
            }
        } catch { trouble = error.localizedDescription }
    }
    private func done(_ id: String) {
        if let replacing { try? OwnBanks.delete(replacing) }   // only once the new one is safely kept
        name = ""; Banks.reload(); added(id); dismiss()
    }
}
