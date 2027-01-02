// The page a report is written on. Everything that will be sent can be read on it first.
import SwiftUI

/// What a report is about. Nil things mean the app itself.
struct Reported: Identifiable {
    let id = UUID()
    var item: UUID?                 // its place on the shelf, when it has one
    var thing = "Show", title = "", script = "", by = ""
    var open = false                // its words came from an AI or a classic, not from the person, so they go along unless switched off
    var from = ""                   // the page it was opened on
    var stopped: String?            // what the filter had just said, when this is not about one show
    var delete: (() -> Void)?       // what throwing it away means where the page was opened

    /// The app itself, or words an AI showed anywhere.
    @MainActor static func app(_ from: String) -> Reported { var one = Reported(from: from); one.stopped = Stopped.words; return one }
    @MainActor init(_ item: ShelfItem, from: String, delete: (() -> Void)? = nil) {
        // Only which AI did which job. The rest of the credits names the people in the story, who go only with the script.
        self.init(item: item.id, thing: item.kind == .pictures ? "Picture" : item.kind == .audio ? "Reading" : "Show", title: item.title, script: item.script?.paper ?? "",
                  by: item.model.map { "Drawn by \($0)" } ?? Shelf.shared.reel(item.id)?.credits.filter { $0.job.hasSuffix(" by") }.map { "\($0.job) \($0.name)" }.joined(separator: ", ") ?? "", open: item.script.map(Self.open) ?? false, from: from, delete: delete)
    }
    /// A show that was made but could not be kept.
    @MainActor init(_ script: Script?, title: String, from: String) { self.init(title: title, script: script?.paper ?? "", open: script.map(Self.open) ?? false, from: from); if script == nil { stopped = Stopped.words } }
    @MainActor private static func open(_ script: Script) -> Bool { Banks.shared.bank(script.bank).map { !Banks.shared.isOwn($0) } ?? false }
    init(item: UUID? = nil, thing: String = "Show", title: String = "", script: String = "", by: String = "", open: Bool = false, from: String = "", delete: (() -> Void)? = nil) {
        self.item = item; self.thing = thing; self.title = title; self.script = script; self.by = by; self.open = open; self.from = from; self.delete = delete
    }
}

/// What the filter said last, for ten minutes or until the next try. A report that is not about one show takes it along.
@MainActor enum Stopped {
    private static var last: (words: String, at: ContinuousClock.Instant)?
    static func note(_ words: String) { last = (words, .now) }
    static func clear() { last = nil }
    static var words: String? { last.flatMap { ContinuousClock.now - $0.at < .seconds(600) ? $0.words : nil } }
}

/// The way in to it, the same everywhere.
struct ReportButton: View {
    var words = "Report a problem"
    let act: () -> Void
    var body: some View { Button(words, systemImage: "flag", action: act).font(Face.text(.headline)).foregroundStyle(Ink.gold).multilineTextAlignment(.leading).frame(minHeight: 44).contentShape(Rectangle()) }
}

struct ReportPage: View {
    let about: Reported
    @Environment(\.dismiss) private var dismiss
    @State private var kind = ""
    @State private var words = ""
    @State private var along: Bool
    @State private var sending = false
    @State private var sent: Bool?          // whether it has arrived, once it is safe
    @State private var trouble = ""
    @State private var deleting = false
    @FocusState private var typing: Bool
    @Environment(\.dynamicTypeSize) private var type

    init(about: Reported) { self.about = about; _along = State(initialValue: about.open) }

    private var report: Report {
        Report(kind: kind, words: words.trimmingCharacters(in: .whitespacesAndNewlines), thing: about.thing, title: along ? about.title : "", script: along ? String(about.script.prefix(12_000)) : "",
               app: "\(Release.line), iOS \(UIDevice.current.systemVersion)" + (about.by.isEmpty ? "" : ". \(about.by)"), from: about.from.isEmpty ? nil : about.from, stopped: about.stopped)
    }
    private var switching: String { about.script.isEmpty ? "Send its title along" : "Send the title and script along" }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    Text("Report").textCase(.uppercase).font(Face.head(.largeTitle)).foregroundStyle(Ink.gold).accessibilityAddTraits(.isHeader)
                    if let sent { thanks(sent) } else { form }
                }.page()
            }
            .scrollDismissesKeyboard(.interactively).background(Ink.night.ignoresSafeArea()).toolbarBackground(.hidden, for: .navigationBar)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button(sent == nil ? "Cancel" : "Done") { dismiss() }.foregroundStyle(Ink.gold).disabled(sending) } }
        }.foregroundStyle(Ink.cream).tint(Ink.gold).preferredColorScheme(.dark).presentationSizing(.page).interactiveDismissDisabled(sending)   // it is on its way, so closing would not stop it
        #if BENCH
        .task {   // for tests: "sendreport" fills the page in and sends it
            if Trial.words.contains("childreport") { kind = Report.child }   // and "childreport" only picks that reason
            guard Trial.words.contains("sendreport") else { return }
            kind = "Something else"; words = "This is a test from the maker’s own iPhone."; try? await Task.sleep(for: .seconds(4)); send()
        }
        #endif
    }

    @ViewBuilder private var form: some View {
        Text(about.title.isEmpty ? "What did the AI make that it should not have?" : "What is wrong with “\(about.title)”?").font(Face.text(.title3, bold: true)).lineLimit(5)
        LazyVGrid(columns: type.isAccessibilitySize ? [GridItem(.flexible())] : [GridItem(.adaptive(minimum: 158), spacing: 10, alignment: .top)], spacing: 10) {
            ForEach(Report.kinds, id: \.self) { one in
                Button { kind = one } label: {
                    HStack(spacing: 8) {
                        Image(systemName: kind == one ? "checkmark.circle.fill" : "circle").foregroundStyle(Ink.gold).accessibilityHidden(true)
                        Text(one).multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading)
                    }.font(Face.text(.callout, bold: true)).padding(.horizontal, 12).padding(.vertical, 8).frame(maxWidth: .infinity, minHeight: 52, maxHeight: .infinity)
                        .background(RoundedRectangle(cornerRadius: 14).fill(kind == one ? Ink.velvet : Ink.panel)).contentShape(Rectangle())
                }.buttonStyle(.plain).accessibilityAddTraits(kind == one ? .isSelected : [])
            }
        }.sensoryFeedback(.selection, trigger: kind)
        TextField("More about it", text: $words, prompt: Text(kind == Report.child ? "What happened, in a few words" : "Anything else that helps (you can leave this out)").foregroundStyle(Ink.hint), axis: .vertical)
            .lineLimit(3...8).font(Face.text(.body)).focused($typing).padding(14)
            .background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel)).overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(typing ? Ink.gold : Ink.velvet, lineWidth: 2))
        if !report.asks.isEmpty { Text(report.asks).font(Face.text(.callout)).foregroundStyle(Ink.gold) }
        if !about.title.isEmpty { Toggle(switching, isOn: $along).font(Face.text(.callout)).frame(minHeight: 44) }
        if !trouble.isEmpty { Text(trouble).font(Face.text(.callout)).foregroundStyle(Ink.red) }
        Button { send() } label: { Text(sending ? "Sending…" : "Send the report").frame(maxWidth: .infinity) }.buttonStyle(Big()).disabled(kind.isEmpty || sending)
        VStack(alignment: .leading, spacing: 6) {
            Text("What is sent").font(Face.text(.headline)).accessibilityAddTraits(.isHeader)
            Text("Only what you see here goes, through Google Forms, to the person who makes this app.").font(Face.text(.footnote)).foregroundStyle(Ink.hint)
            Text(report.text).font(Face.text(.footnote)).textSelection(.enabled)
        }.padding(14).frame(maxWidth: .infinity, alignment: .leading).background(RoundedRectangle(cornerRadius: 14).fill(Ink.panel))
    }

    @ViewBuilder private func thanks(_ arrived: Bool) -> some View {
        Text(arrived ? "Thank you. Your report has reached the person who makes this app." : "Thank you. Your report could not go out just now, so it is kept on this \(Device.name). It is sent when you next open the app online.").font(Face.text(.title3, bold: true))
        if let delete = about.delete {
            Button { deleting = true } label: { Label("Delete this \(about.thing.lowercased())", systemImage: "trash").frame(maxWidth: .infinity) }.buttonStyle(Big(quiet: true))
                .confirmationDialog("Delete “\(about.title)”? This can’t be undone.", isPresented: $deleting, titleVisibility: .visible) { Button("Delete", role: .destructive) { dismiss(); delete() } }
        }
        Button { dismiss() } label: { Text("Done").frame(maxWidth: .infinity) }.buttonStyle(Big())
    }

    private func send() {
        guard !sending else { return }
        typing = false; sending = true; trouble = ""
        let report = report
        Task {
            defer { sending = false }
            do { let arrived = try await Reports.shared.send(report); if let item = about.item { Shelf.shared.report(item) }; sent = arrived }
            catch { trouble = "This \(Device.name) could not keep the report. Free some space and try again, or write to \(Release.contact)." }
        }
    }
}
