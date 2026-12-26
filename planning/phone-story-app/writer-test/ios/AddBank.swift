// Where people add a place stories come from: their own ideas, a website's news, or a script they wrote.
import SwiftUI

struct AddBank: View {
    let added: (String) -> Void
    private enum Kind: String, CaseIterable { case ideas = "Ideas", news = "News", script = "Script" }
    @State private var kind = ProcessInfo.processInfo.arguments.contains("script") ? Kind.script : Kind.ideas
    @SceneStorage("own name") private var name = ""
    @SceneStorage("own author") private var author = ""
    @SceneStorage("own ideas") private var ideas = ""
    @SceneStorage("own address") private var address = ""
    @SceneStorage("own script") private var script = ""
    @State private var voices: [String: String] = [:]   // who is a man and who is a woman
    @State private var trouble = ""
    @State private var asking: Task<Void, Never>?
    @FocusState private var typing: Bool
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Picker("What to add", selection: $kind) { ForEach(Kind.allCases, id: \.self) { Text($0.rawValue) } }.pickerStyle(.segmented)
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
                        if let story = try? read().get() { people(story) }
                    }
                    if !trouble.isEmpty { Text(trouble).font(Face.text(.callout)).foregroundStyle(Ink.red) }
                    Button { typing = false; add() } label: { Text(asking == nil ? "Add it" : "Asking the website…").frame(maxWidth: .infinity) }.buttonStyle(Big()).disabled(!ready || asking != nil)
                    Text("It stays on this iPhone.").font(Face.text(.footnote))
                }.padding(20)
            }.scrollDismissesKeyboard(.interactively)
            .background(Ink.night).navigationTitle("Add your own").navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } } }
        }
        .foregroundStyle(Ink.cream).tint(Ink.gold).preferredColorScheme(.dark)
        .onChange(of: [name, author, ideas, address, script, kind.rawValue]) { trouble = "" }
        .onDisappear { asking?.cancel() }
    }

    private func box(_ label: String, _ words: Binding<String>, _ hint: String, lines: ClosedRange<Int> = 1...1) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label).font(Face.text(.headline)).accessibilityHidden(true)
            TextField(label, text: words, prompt: Text(hint).foregroundStyle(Ink.hint), axis: lines.upperBound > 1 ? .vertical : .horizontal)
                .lineLimit(lines).focused($typing).padding(14).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
        }
    }

    private func people(_ story: Story) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("The voices").font(Face.text(.headline))
            ForEach(story.cast, id: \.name) { one in
                HStack {
                    Text(one.name.capitalized)
                    Spacer()
                    Picker(one.name.capitalized, selection: Binding(get: { voices[one.name] ?? one.gender }, set: { voices[one.name] = $0 })) { Text("Any voice").tag(""); Text("Woman").tag("female"); Text("Man").tag("male") }.tint(Ink.gold)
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
    private func done(_ id: String) { name = ""; Banks.reload(); added(id); dismiss() }
}
