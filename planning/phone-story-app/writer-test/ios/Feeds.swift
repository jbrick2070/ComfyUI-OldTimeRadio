// News for the banks whose source is a feed: gets it, and takes the plain words out of the web page inside each item.
import Foundation

/// One real news item. `text` is as published; `fact` is one whole sentence of it, for the announcer.
struct News: Codable, Sendable, Equatable { let title: String, text: String, fact: String, outlet: String, date: String, link: String
    var key: String { link + " " + title }   // some feeds give every item the same link
    /// Whether every part of it may be shown, read out and written about.
    var allowed: Bool { Safety.shared.held([title, text, fact, outlet].joined(separator: "\n")) == nil }
}

struct Feed: Codable, Sendable { let name: String, url: String; var keep: Bool? = nil, skip: [String]? = nil }   // keep: free to save inside the app. skip: titles with these words are left out
struct FeedList: Codable, Sendable { let shapes: [String], feeds: [Feed] }

enum Wire {
    private static let sad = #"(?i)\b(in memoriam|in memory of|remembering|obituary|tribute to|death of|dies|died|passed away|passes away|mourn\w*)\b"#   // a real death is not made into a play
    static let most = 12, words = 1300   // items to offer, and letters of each for the AI

    /// The newest items from every feed that answers, taking turns so no one feed fills the list.
    static func latest(_ feeds: [Feed]) async -> [News] {
        let lists = await withTaskGroup(of: (Int, [News]).self) { group in
            for (n, feed) in feeds.enumerated() { group.addTask { (n, (try? await fetch(feed)) ?? []) } }
            var got = [[News]](repeating: [], count: feeds.count)
            for await (n, items) in group { got[n] = items }
            return got
        }
        var out: [News] = []
        for turn in 0..<(lists.map(\.count).max() ?? 0) { for list in lists where turn < list.count && !out.contains(where: { $0.key == list[turn].key }) { out.append(list[turn]) } }
        return Array(out.prefix(most))
    }

    static func fetch(_ feed: Feed) async throws -> [News] {
        guard let url = URL(string: feed.url), url.scheme == "https" else { throw Banks.Trouble(words: "That address does not work.") }
        let (data, answer) = try await URLSession.shared.data(for: URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 15))
        guard (answer as? HTTPURLResponse)?.statusCode == 200, data.count < 8_000_000 else { throw Banks.Trouble(words: "That website did not send any news.") }
        return read(data, feed)
    }

    /// Reads RSS and Atom. A feed that breaks off partway still gives what came before.
    static func read(_ data: Data, _ feed: Feed) -> [News] {
        let reader = Reader(), parser = XMLParser(data: data)
        parser.delegate = reader; parser.parse()
        var seen = Set<String>()
        return reader.items.compactMap { item in
            let title = plain(item["title"] ?? ""), link = (item["link"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let summary = plain(item["description"] ?? item["summary"] ?? ""), page = item["encoded"] ?? item["content"] ?? item["description"] ?? item["summary"] ?? ""
            let parts = paragraphs(page), body = parts.isEmpty ? plain(page) : parts.joined(separator: " ")
            guard !title.isEmpty, link.hasPrefix("https://") || link.hasPrefix("http://"), body.count >= 80, !(feed.skip ?? []).contains(where: { title.localizedCaseInsensitiveContains($0) }), title.range(of: sad, options: .regularExpression) == nil else { return nil }
            return News(title: title, text: cut(body, to: words), fact: fact(in: [summary] + (parts.isEmpty ? [body] : parts)), outlet: feed.name,
                        date: day(item["pubDate"] ?? item["published"] ?? item["updated"] ?? item["date"] ?? ""), link: link)
        }.filter { seen.insert($0.key).inserted && $0.allowed }
    }

    /// The first whole sentence that tells something, or "".
    static func fact(in texts: [String]) -> String {
        for text in texts {
            var found = "", broken = false   // "the U.S." is not the end of a sentence, and what comes after it is not the start of one
            text.enumerateSubstrings(in: text.startIndex..., options: .bySentences) { part, _, _, stop in
                let line = (part ?? "").trimmingCharacters(in: .whitespacesAndNewlines), lower = line.lowercased(), inside = broken
                broken = line.range(of: #"(\b\p{L}|\b(Dr|Mr|Mrs|Ms|St|Jr|Sr|Inc|Co|No|vs|Gen|Lt|Col|Sen|Rep|Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec))\.$"#, options: .regularExpression) != nil
                guard !inside, !broken else { return }
                guard (50...280).contains(line.count), line.first!.isUppercase || "“\"".contains(line.first!), lower.range(of: #"\b(we|our|you|your|i|just like)\b"#, options: .regularExpression) == nil, ".!".contains(line.last!), !line.contains("…"), !["guest post", "appeared first on", "editor’s note", "advisory", "this entry", "this week", "blog", "written by", "posted this", "this post", "archive submissions", "click "].contains(where: lower.contains) else { return }
                found = line; stop = true
            }
            if !found.isEmpty { return found }
        }
        return ""
    }

    static func cut(_ text: String, to most: Int) -> String {
        guard text.count > most else { return text }
        let short = text.prefix(most)
        return String(short[..<(short.lastIndex(where: { ".!?".contains($0) }).map(short.index(after:)) ?? short.endIndex)])
    }

    /// The page's own paragraphs. Menus, captions and buttons are not in <p>, or are short.
    static func paragraphs(_ page: String) -> [String] {
        guard let rule = try? NSRegularExpression(pattern: #"<p\b[^>]*>(.*?)</p>"#, options: [.dotMatchesLineSeparators, .caseInsensitive]) else { return [] }
        return rule.matches(in: page, range: NSRange(page.startIndex..., in: page)).compactMap { Range($0.range(at: 1), in: page).map { plain(String(page[$0])) } }.filter { $0.count > 60 && !$0.lowercased().contains("appeared first on") }
    }

    /// Words without tags. Feeds often wrap a page twice, so what comes out is unwrapped once more.
    static func plain(_ text: String) -> String {
        var out = text
        for _ in 0..<2 {
            out = out.replacingOccurrences(of: #"(?is)<(script|style)\b.*?</\1>|<!--.*?-->"#, with: " ", options: .regularExpression)
            out = unescaped(out.replacingOccurrences(of: #"<[A-Za-z/][^>]*>"#, with: " ", options: .regularExpression))
        }
        return out.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression).replacingOccurrences(of: #" ([,.;:!?])"#, with: "$1", options: .regularExpression).trimmingCharacters(in: .whitespaces)
    }

    private static let marks = ["amp": "&", "lt": "<", "gt": ">", "quot": "\"", "apos": "'", "nbsp": " ", "rsquo": "’", "lsquo": "‘", "rdquo": "”", "ldquo": "“", "mdash": "—", "ndash": "–", "hellip": "…", "eacute": "é", "copy": "©", "deg": "°"]
    static func unescaped(_ text: String) -> String {
        guard text.contains("&") else { return text }
        var out = "", rest = text[...]
        while let at = rest.firstIndex(of: "&") {
            out += rest[..<at]
            let tail = rest[rest.index(after: at)...]
            if let end = tail.prefix(10).firstIndex(of: ";") {
                let name = tail[..<end]
                let code = name.hasPrefix("#x") || name.hasPrefix("#X") ? UInt32(name.dropFirst(2), radix: 16) : name.hasPrefix("#") ? UInt32(name.dropFirst()) : nil
                if let mark = marks[String(name)] ?? code.flatMap(Unicode.Scalar.init).map({ String(Character($0)) }) { out += mark; rest = tail[tail.index(after: end)...]; continue }
            }
            out += "&"; rest = tail
        }
        return out + rest
    }

    /// "Thu, 24 Dec 2026 10:00:00 +0000" or "2026-12-24T10:00:00Z", as the announcer says it.
    static func day(_ text: String) -> String {
        let read = DateFormatter(), say = DateFormatter()
        for one in [read, say] { one.locale = Locale(identifier: "en_US_POSIX"); one.timeZone = TimeZone(identifier: "UTC") }
        say.dateFormat = "MMMM d, yyyy"
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        for (form, part) in [("EEE, dd MMM yyyy", clean.split(separator: " ").prefix(4).joined(separator: " ")), ("yyyy-MM-dd", String(clean.prefix(10)))] {
            read.dateFormat = form
            if let date = read.date(from: part) { return say.string(from: date) }
        }
        return ""
    }

    private final class Reader: NSObject, XMLParserDelegate {
        var items: [[String: String]] = [], item: [String: String]?, field = "", words = "", depth = 0
        func parser(_ parser: XMLParser, didStartElement name: String, namespaceURI: String?, qualifiedName: String?, attributes: [String: String]) {
            let tag = name.split(separator: ":").last.map(String.init) ?? name
            if tag == "item" || tag == "entry" { item = [:]; depth = 0; return }
            guard item != nil else { return }
            depth += 1
            if depth == 1 { field = name.hasPrefix("media:") || name.hasPrefix("itunes:") ? "" : tag; words = "" } else if !field.isEmpty { words += "<\(tag)>" }
            if depth == 1, tag == "link", let to = attributes["href"], (attributes["rel"] ?? "alternate") == "alternate" { item?["link"] = to }
        }
        func parser(_ parser: XMLParser, foundCharacters text: String) { if depth > 0 { words += text } }
        func parser(_ parser: XMLParser, foundCDATA data: Data) { if depth > 0 { words += String(decoding: data, as: UTF8.self) } }
        func parser(_ parser: XMLParser, didEndElement name: String, namespaceURI: String?, qualifiedName: String?) {
            let tag = name.split(separator: ":").last.map(String.init) ?? name
            if depth == 0, tag == "item" || tag == "entry" { if let item { items.append(item) }; item = nil; return }
            guard item != nil else { return }
            if depth == 1, !field.isEmpty, !words.isEmpty, item?[field] == nil { item?[field] = words } else if depth > 1 { words += "</\(tag)>" }
            depth -= 1
        }
    }
}
