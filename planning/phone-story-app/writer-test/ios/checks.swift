import CoreGraphics
import Foundation
import ImageIO
import Network
@MainActor @main struct Checks { static func main() async {
  func ok(_ b: Bool, _ n: String) { print(b ? "ok  " : "FAIL", n) }
  Safety.home = URL(filePath: CommandLine.arguments[1])
  let long = Reading.pieces("Hello there. " + String(repeating: "One two three, ", count: 40) + "end! \n\nBye")
  ok(long.first == "Hello there." && long.last == "Bye" && long.allSatisfy { $0.count <= 220 } && long.joined(separator: " ").split(separator: " ").count == 124, "long writing cut into \(long.count) pieces, no word lost")
  ok(Reading.pieces(String(repeating: "x", count: 500)).count == 3 && Reading.pieces(" ... ").isEmpty, "one endless word, and nothing to say")
  ok(Reading.pieces(String(repeating: "word ", count: 40) + "costs 1,250 dollars at the very end of it all").contains { $0.contains("1,250") }, "numbers stay whole")
  ok(Reading.pieces("Ask Dr. Holt. Then Mrs. Vane left.") == ["Ask Dr. Holt.", "Then Mrs. Vane left."], "titles do not end a sentence")
  let idea = "Captain IVES hides it. The engineer SOTO finds out. The young pilot WREN does not know."
  ok(StoryText.namesIn(idea) == ["IVES","SOTO","WREN"], "names in idea")
  ok(StoryText.namesIn("THE VOICE is heard. MARA waits.") == ["VOICE","MARA"], "the voice")
  var p = StoryPlan(); p.cast = [CastMember(name:"CAPTAIN IVES",gender:"male",card:""),CastMember(name:"ENGINEER SOTO",gender:"male",card:"")]
  ok(StoryText.addMissing(&p, from: idea) == ["WREN"] && p.cast.count == 3, "wren put back"); print(p.cast[2])
  let loop = StoryText.cleanAct("IVES: The air is a test.\nSOTO: Wren, the air is poison.\nIVES: Poison is the test.\nSOTO: The air is the poison.\nIVES: The test is the air.\nSOTO: The poison is the test.", ["IVES","SOTO"]).rows
  ok(StoryText.actFault(loop, [], names: ["IVES","SOTO"], unheard: [])?.contains("circles") == true, "circles caught \(StoryText.echoes(loop))")
  let good = StoryText.cleanAct("ROSE: You were seen by the cellar door, Holt.\nHOLT: I was in the kitchen all night.\nROSE: The kitchen was locked at nine. Who let you in?\nHOLT: Cook has a spare key.\nROSE: Cook left on Tuesday.\nHOLT: Then I must have the day wrong.", ["ROSE","HOLT"]).rows
  ok(StoryText.actFault(good, [], names: ["ROSE","HOLT"], unheard: []) == nil, "good act passes \(StoryText.echoes(good))")
  let w = StoryText.cleanAct("ROSE: You are handcuffed now.\n[WHISPERING] The family.\nHOLT: It\u{2019}s\u{2014}\n[SOUND: a door]", ["ROSE","HOLT"]).rows
  ok(w.count == 3 && w[0].text == "You are handcuffed now. The family." && w[1].text == "It\u{2019}s..." && w[2].speaker.isEmpty, "whisper kept, dash is a cut-off")
  ok(StoryText.newRows([ScriptRow(speaker:"HOLT",text:"No.")], after: [ScriptRow(speaker:"ROSE",text:"No.")]).count == 1, "same words, other person")
  ok(StoryText.castName("MR. GREEN", ["MR. HOLT","ROSE"]) == nil && StoryText.castName("MARK", ["MARA","FINN"]) == "MARA", "title is not a name")
  ok(StoryText.castName("DETECTIVE ROSE", ["ROSE","HOLT"]) == "ROSE" && StoryText.castName("IVES", ["CAPTAIN IVES","YOUNG PILOT WREN"]) == "CAPTAIN IVES", "titles still match")
  ok(Casting.gender(name: "X", said: "name  female, sharp") == "female", "gender in description")
  ok(StoryText.castName("GUY", ["GUS","DOT","PEARL"]) == "GUS", "GUY means GUS")
  ok(StoryText.castName("PERL", ["GUS","DOT","PEARL"]) == "PEARL" && StoryText.castName("DO", ["GUS","DOT","PEARL"]) == "DOT", "a dropped letter is a slip")
  ok(StoryText.castName("MEDIC", ["CAPTAIN IVES","ENGINEER SOTO"]) == nil, "stranger stays out")
  ok(StoryText.unquoted("\u{201C}Window\u{201D}? That is code.") == "\u{201C}Window\u{201D}? That is code.", "inner quote kept")
  ok(StoryText.unquoted("\"Hello there.\"") == "Hello there.", "outer quotes gone")
  let q = StoryText.parsePlan("TITLE: T\nLOGLINE: L\nPERSON 1: ROSE | female | a\nPERSON 2: HOLT | male | b\n**ACT 1 PLACE:** study\nACT 1 EVENT: a\nACT 1 LAST MOMENT: b\nACT 2 PLACE: c\nACT 2 EVENT: d\nACT 2 LAST MOMENT: e\nACT 3 PLACE: f\nACT 3 EVENT: g\nENDING: h")
  ok(StoryText.planFault(q) == nil && q.acts[0].place == "study" && q.acts[1].end == "e", "plan parses")
  ok(StoryText.beforeStutter("FINN: I, I found it!\nMARA: No, no. Where?\nFINN: I... I... I...\nMARA: Slow down, Finn.") == nil, "hesitation is allowed")
  ok(StoryText.beforeStutter("MARA: Why?\nFINN: I'm... I'm...\nMARA: Tell me.\nFINN: I... I...\nMARA: Now.\nFINN: I\u{2019}m... I\u{2019}m...") == "MARA: Why?", "stutter cut at its start")
  ok(StoryText.beforeStutter("MARA: Why?\nFINN: I... I... I... I... I... I...") == "MARA: Why?", "one endless line")
  let same = "FINN: Help me.\nMARA: You are lying!\nFINN: Yes.\nMARA: You are lying!\nFINN: So?\nMARA: You are lying!"
  ok(StoryText.beforeStutter(same) == "FINN: Help me.\nMARA: You are lying!\nFINN: Yes.", "same line three times")
  ok(Casting.gender(name: "X", said: "male") == "male" && StoryText.parsePlan("PERSON 1: HOLT | male | butler to a female judge").cast[0].gender == "male", "gender field wins")
  ok(StoryText.castName("CAPTAIN", ["THE CAPTAIN","ROSE"]) == "THE CAPTAIN", "a title can be the name")
  var m = StoryPlan(); m.cast = [CastMember(name:"MARA",gender:"",card:"")]
  ok(StoryText.addMissing(&m, from: "MARK and MARA argue.") == ["MARK"], "MARK is not MARA")
  var g = StoryPlan(); g.cast = [CastMember(name:"GUY",gender:"",card:"")]
  ok(StoryText.addMissing(&g, from: "GUS cooks.").isEmpty, "a slip is not a new person")
  var five = StoryPlan()
  ok(StoryText.addMissing(&five, from: "ANN BOB CAL DEE and NASA").count == 4, "four voices at most")
  let b = StoryText.cleanAct("ROSE: Stop.\n[SOUND: thunder] in the distance\n[softly] HOLT: I\u{2014}I (shivers) know.", ["ROSE","HOLT"]).rows
  ok(b.count == 3 && b[0].text == "Stop." && b[1].text == "thunder" && b[2].text == "I, I know.", "sounds and tags stay out of speech")
  ok(StoryText.namesIn("A GHOST STORY ABOUT TWO SISTERS").isEmpty, "all capitals name nobody")
  ok(StoryText.beforeStutter("A: Yes.\nB: So he knew?\nA: Yes.\nB: And you?\nA: Yes.\nB: No, no.\nB: No, no.\nB: No, no.") == nil, "short answers are allowed")
  let talk = (1...20).map { "ROSE: This is a whole spoken line number \($0)" }.joined(separator: "\n")
  ok(StoryText.enough(talk, limit: 7)?.split(separator: "\n").count == 7 && StoryText.enough("ROSE: One line\nHOLT: Half a", limit: 2) == nil, "stops on whole lines")
  ok(StoryText.enough(talk.split(separator: "\n").prefix(4).joined(separator: "\n") + "\nB: Run!\nA: Where to?\nB: Go!\n", limit: 12)?.split(separator: "\n").count == 4 && StoryText.enough("A: Yes.\nB: So he knew?\nA: Yes.\n", limit: 12) == nil, "stops at scraps")
  let parrot = StoryText.withoutParroting([ScriptRow(speaker:"HOLT",text:"She left a letter."), ScriptRow(speaker:"ROSE",text:"A letter?"), ScriptRow(speaker:"HOLT",text:"It is torn."), ScriptRow(speaker:"ROSE",text:"Torn? Who tore it?"), ScriptRow(speaker:"HOLT",text:"What?")], after: nil)
  ok(parrot.map(\.text) == ["She left a letter. It is torn.", "Who tore it?", "What?"], "parrot questions go")
  ok(StoryText.withoutParroting([ScriptRow(speaker:"A",text:"You were there."), ScriptRow(speaker:"B",text:"Were you?")], after: nil).count == 2, "a real question stays")
  ok(StoryText.namesIn("NARRATOR opens. MARA must NOT tell FINN.") == ["MARA", "FINN"], "stress is not a name")
  ok(StoryText.castName("CAPTAIN", ["CAPTAIN IVES", "ENGINEER SOTO"]) == "CAPTAIN IVES", "title alone")
  let door = StoryText.cleanAct("[SOUND: door] MARA: Who is there?", ["MARA"]).rows
  ok(door == [ScriptRow(speaker:"",text:"door"), ScriptRow(speaker:"MARA",text:"Who is there?")], "speech after a sound")
  ok(StoryText.cleanAct("[SOUND OF DOOR] MARA: Who is there?", ["MARA"]).rows.map(\.text) == ["DOOR", "Who is there?"], "sound without a colon")
  let junk = "A: This is one whole spoken line.\nB: This is another whole spoken line.\n" + ["Run!", "Go!", "Why?", "Now!", "Here!", "There!"].map { "A: " + $0 }.joined(separator: "\n") + "\n"
  ok(StoryText.enough(junk, limit: 12)?.split(separator: "\n").count == 2, "early scraps still stop it")
  let small = "a A\nhope h ˈ O p\nhop h ˈ ɑ p\nsing s ˈ ɪ ŋ\nsinge s ˈ ɪ n ʤ\nask ˈ æ s k\nthe ð i\napple ˈ æ p ᵊ l\nair ˈ ɛ ɹ\nairs ˈ ɛ ɹ z\nhare h ˈ ɛ ɹ\nshare ʃ ˈ ɛ ɹ\nplan p l ˈ æ n\nthat ð ˈ æ t"
  let us = Pronounce(lexicon: small, british: false)
  for (word, sounds) in [("hoping", "hˈOpɪŋ"), ("singing", "sˈɪŋɪŋ"), ("asked", "ˈæskt"), ("that's", "ðˈæts"), ("Airshare", "ˈɛɹʃˌɛɹ"), ("IVES", "ˈIvz"), ("SOTO", "sˈOtO"), ("Mara's", "mˈɑɹəz")] {
    ok(us.word(word).sounds == sounds, "say \(word)")
  }
  // Old speech, with our own word list on top.
  let olden = Pronounce(lexicon: "think θ ˈ ɪ ŋ k\nmake m ˈ A k\nsing s ˈ ɪ ŋ\nsinge s ˈ ɪ n ʤ\nrun ɹ ˈ ʌ n\nsee s ˈ i\nseemed s ˈ i m d\nframed f ɹ ˈ A m d\nfallen f ˈ ɔ l ə n\nshould ʃ ˈ ʊ d\nis ɪ z\ndo d ˈ u\n'tis t ˈ ɪ z\ncrown k ɹ ˈ W n", british: false, extra: ["ay": "ˈI", "o'": "ə", "rosalind": "ɹˈɑzəlɪnd"])
  for (word, sounds) in [("seem'd", "sˈimd"), ("fram'd", "fɹˈAmd"), ("crown'd", "kɹˈWnd"), ("fall'n", "fˈɔlən"), ("think'st", "θˈɪŋkst"), ("runn'st", "ɹˈʌnst"), ("makest", "mˈAkəst"), ("singeth", "sˈɪŋəθ"), ("seest", "sˈiəst"), ("shouldst", "ʃˈʊdst"), ("is't", "ɪst"), ("do't", "dˈut"), ("’Tis", "tˈɪz"), ("Ay", "ˈI"), ("o’", "ə"), ("O", "ˈO")] { ok(olden.word(word).sounds == sounds, "say \(word), got \(olden.word(word).sounds)") }
  ok(Pronounce(lexicon: "dare d ˈ ɛ ː", british: true).word("darest").sounds == "dˈɛːɹɪst", "a British r comes back before a vowel")
  ok(olden.word("Rosalind's").sounds == "ɹˈɑzəlɪndz" && olden.word("Harvest'd").source == .guess, "a name of ours, and a word nobody knows")
  ok(us.line("the apple, the plan A.") == "ði ˈæpᵊl, ðə plˈæn A.", "the and A")
  ok(us.line("🎉 …") == "…" && us.line("").isEmpty, "nothing to say")
  for (digits, words) in [("In 1984, we", "In nineteen eighty-four, we"), ("9:05", "nine oh five"), ("9:30.", "nine thirty."), ("3.5", "three point five"), ("the 21st", "the twenty-first"), ("$5", "five dollars"), ("1,250", "one thousand two hundred fifty"), ("1905", "nineteen oh five"), ("12", "twelve"), ("$1.50", "one dollar and fifty cents"), ("$5 million", "five million dollars"), ("$2.5 million", "two point five million dollars"), ("the 1980s", "the nineteen eighties"), ("the 2000s", "the two thousands"), ("1900s", "nineteen hundreds"), ("agent 007", "agent oh oh seven"), ("$1", "one dollar"), ("$1.5", "one point five dollars"), ("$5k", "five thousand dollars"), ("$0.25", "twenty-five cents"), ("$1,250", "one thousand two hundred fifty dollars")] {
    ok(Pronounce.sayNumbers(digits) == words, "number \(digits) gave \(Pronounce.sayNumbers(digits))")
  }
  var e = q; e.ending = "In the end Holt walks into the sea while Rose watches"
  ok(StoryText.chooser(e) == "HOLT", "the chooser is found")
  // The whole loop with a pretend writer that always runs far too long
  let planText = "TITLE: T\nLOGLINE: L\nPERSON 1: ROSE | female | a\nPERSON 2: HOLT | male | b\nCLUE: \u{201C}a wet glove\u{201D}\nACT 1 EVENT: a\nACT 1 LAST MOMENT: b\nACT 2 EVENT: d\nACT 2 LAST MOMENT: e\nACT 3 EVENT: g\nENDING: Holt gives himself up"
  var asked: [String] = []
  let show = await writeStory(id: "t", idea: "ROSE meets HOLT.", run: 1, planRules: "plan", actRules: "act") { _, request, lines in
    asked.append(request)
    if lines == nil { return planText }
    let topics = ["harbor boats", "kitchen knives", "garden roses", "winter coats", "silver coins", "broken clocks", "yellow paint"]
    return (0..<30).map { "\($0 % 2 == 0 ? "ROSE" : "HOLT"): \(topics[$0 % 7]) matter because witness \(asked.count * 100 + $0) mentioned \(["Lima", "Oslo", "Cairo", "Delhi", "Quito"][$0 % 5])" }.joined(separator: "\n")
  }
  ok(show.calls == 5 && show.error == nil && show.rows.count == 39, "five calls, 12+12+8+7 lines: \(show.calls) \(show.rows.count) \(show.error ?? "")")
  ok(asked[4].contains("HOLT speaks the final line") && !asked[1].contains("THE SECRET") && asked[1].contains("a wet glove"), "the ending has its own call")
  ok(StoryText.cleanAct("ROSE: It is mine now\nROSE: Take it", ["ROSE"]).rows.map(\.text) == ["It is mine now. Take it"], "two lines joined keep their stop")
  // The banks: every row has to load, and everything offered has to lead to material its writer can use.
  let banks = Banks(URL(filePath: CommandLine.arguments[1]))
  ok(banks.faults.isEmpty && banks.all.count == 6, "all six banks load \(banks.faults)")
  for bank in banks.all {
    let offers = (try? banks.offers(bank)) ?? []
    ok(!offers.isEmpty && offers.allSatisfy { (try? banks.material(bank, $0.id)) != nil }, "\(bank.name) offers \(offers.count)")
    ok(!bank.credit.isEmpty && bank.makes.isSubset(of: ["radio", "video", "audio"]), "\(bank.name) has a credit")
  }
  if let library = banks.bank("classics"), let stories = try? banks.stories(library) {
    for story in stories {
      let made = try? await WriterRoom(banks: banks) { _, _, _ in throw Banks.Trouble(words: "a classic must not use the AI") }.write(library, .story(story)) { _ in }
      let whole = made.map { made in story.scenes.indices.allSatisfy { n in made.script.scenes[n].rows.filter { $0.speaker != Script.announcer } == story.scenes[n].rows && (story.scenes[n].bridge.isEmpty || made.script.scenes[n].rows.first?.text == story.scenes[n].bridge) } } ?? false
      ok(whole && Score.Style(rawValue: story.music) != nil, "\(story.title): \(story.scenes.count) scenes, word for word")
    }
  }
  if let plays = banks.bank("shakespeare") {
    for offer in (try? banks.offers(plays)) ?? [] {
      guard case .play(let play, _)? = try? banks.material(plays, offer.id) else { ok(false, offer.title); continue }
      var whole = Score.Style(rawValue: play.music) != nil
      for run in play.runs.indices {
        let made = try? await WriterRoom(banks: banks) { _, _, _ in throw Banks.Trouble(words: "a play must not use the AI") }.write(plays, .play(play, run: run)) { _ in }
        let words = play.speeches[play.runs[run][0]...play.runs[run][1]].flatMap { s in s.lines.map { "\(s.who): \($0)" } }
        whole = whole && made?.script.scenes[0].rows.map { "\($0.speaker): \($0.text)" } == words && made!.script.cast.count > 1
      }
      ok(whole, "\(offer.title), \(play.where): \(play.runs.count) passages, word for word")
    }
    ok(plays.credit.contains("Standard Ebooks") && ((try? banks.offers(plays)) ?? []).count == 14, "Shakespeare: 14 scenes, from text anyone may use")
  }
  // The news: reading it, writing from it, and keeping real people out of it.
  let page = """
  <rss xmlns:content="u" xmlns:media="m"><channel><title>Site</title><item><title>Rover &amp;amp; friends</title><link>https://a.org/1</link><pubDate>Thu, 24 Dec 2026 10:00:00 +0000</pubDate><media:title>wrong</media:title><description>Short.</description>
  <content:encoded><![CDATA[<div>Home Menu About</div><p class="x">This is a guest post by Someone at the great library of the whole wide town.</p><p>Engineer Kate Rubins of <b>NASA</b> found a rock that hums, and it&#8217;s the first one anybody has heard.</p>]]></content:encoded></item>
  <item><title>APOD: a star</title><link>https://a.org/2</link><description>A long enough description of a star that would otherwise have been let into the list of news.</description></item><item><title>Cut o
  """
  let wire = Wire.read(Data(page.utf8), Feed(name: "NASA", url: "", skip: ["APOD"]))
  ok(wire.count == 1 && wire[0].title == "Rover & friends" && wire[0].date == "December 24, 2026" && !wire[0].text.contains("Menu") && wire[0].fact == "Engineer Kate Rubins of NASA found a rock that hums, and it’s the first one anybody has heard.", "a feed is read, menus and junk left out")
  let atom = Wire.read(Data("<feed xmlns='a'><entry><title>Reel</title><link rel='alternate' href='https://b.org/3'/><updated>2026-12-01T09:00:00Z</updated><content type='html'>&lt;p&gt;Archivists opened a tin box and found eleven minutes of film nobody had seen since 1919.&lt;/p&gt;</content></entry></feed>".utf8), Feed(name: "B", url: ""))
  ok(atom.count == 1 && atom[0].link == "https://b.org/3" && atom[0].date == "December 1, 2026" && atom[0].fact.hasPrefix("Archivists") && Wire.unescaped("R&D; A&amp;B & C") == "R&D; A&B & C", "Atom is read too")
  let plan6 = "TITLE: Kate's Rock\nLOGLINE: Kate hears a rock\nPERSON 1: KATE RUBINS | female | an engineer\nPERSON 2: HOLT | male | loves Kate\nSECRET: s\nCLUE: c\nACT 1 PLACE: study\nACT 1 EVENT: Kate Rubins listens\nACT 1 LAST MOMENT: b\nACT 2 PLACE: c\nACT 2 EVENT: d\nACT 2 LAST MOMENT: e\nACT 3 PLACE: f\nACT 3 EVENT: g\nENDING: Kate leaves"
  var real = StoryText.parsePlan(plan6)
  ok(StoryText.renameReal(&real, in: wire[0].text) == ["KATE RUBINS"] && real.cast.map(\.name) == ["NORA", "HOLT"] && real.title == "Nora's Rock" && real.acts[0].change == "Nora listens" && real.cast[1].card == "loves Nora", "real people get invented names")
  if let science = banks.bank("science") {
    let subjects = ["the bridge", "a letter", "my brother", "the storm", "this engine", "our garden", "the doctor", "a stolen watch", "the harbor", "his coat", "the school", "a broken lamp"]
    var turn = 0, asked = ""
    let made = try? await WriterRoom(banks: banks) { _, request, _ in
      turn += 1
      if turn == 1 { asked = request; return plan6 }
      return subjects.enumerated().map { "\($0.offset % 2 == 0 ? "NORA" : "HOLT"): \(["Tomorrow", "Yesterday", "Tonight", "Sunday", "Maybe"][turn % 5]) \($0.element) \(["moves", "falls", "sings", "burns", "waits"][(turn + $0.offset) % 5]) near number \(turn * 100 + $0.offset)." }.joined(separator: "\n")
    }.write(science, .news(wire[0], shape: "two rooms")) { _ in }
    ok(made?.script.origin == Origin(title: "Rover & friends", outlet: "NASA", date: "December 24, 2026", link: "https://a.org/1") && made!.script.closing.contains(wire[0].fact) && !made!.script.cast.contains { $0.name == "NASA" } && asked.contains("hums") && asked.contains("two rooms"), "a news show ends with the real news")
  }
  for id in ["my_story", "surprise", "science", "film_radio"] { ok(banks.bank(id).flatMap { try? banks.rules($0) }.map { $0["plan"]!.contains("ACT 3 EVENT:") && $0["act"] != nil && $0["idea"] != nil } == true, "\(id) has whole instructions") }
  // Banks people add.
  let home = URL.temporaryDirectory.appending(path: "own-\(UUID().uuidString)")
  let mine = try? OwnBanks.story(title: "The Last Train", author: "Jo", text: "SCENE 1: A station\nMara: Is this the last train?\nIt is so late.\n[SOUND: train whistle]\nFINN: It left: an hour ago.\n\nSCENE: The road\nMARA:\nThen we walk.")
  ok(mine?.scenes.count == 2 && mine?.cast.map(\.name) == ["MARA", "FINN"] && mine?.scenes[0].rows.map(\.text) == ["Is this the last train?", "It is so late.", "train whistle", "It left: an hour ago."] && mine?.scenes[1].rows.map(\.text) == ["Then we walk."], "a script someone wrote is read")
  let odd = try? OwnBanks.story(title: "x", author: "", text: "ACT ONE\nSCENE 1 - The gate\nMARA (softly): One thing.\nRemember: never go back.\nGUARD 1: (shouts) Halt! [SOUND: bell] Who goes?\n[SOUND: door] MARA: Me.\n[softly] MARA: Come here.\nSCENE 2\nMARA: Done.\nINT. KITCHEN - NIGHT\nMARA: Tea?")
  ok(odd?.cast.map(\.name) == ["MARA", "GUARD 1"] && odd?.scenes.map(\.place) == ["The gate", "A quiet room", "INT. KITCHEN - NIGHT"] && odd?.scenes[0].rows.map(\.text) == ["One thing.", "Remember: never go back.", "Halt!", "bell", "Who goes?", "door", "Me.", "Come here."] && odd?.scenes[0].rows.map(\.speaker) == ["MARA", "MARA", "GUARD 1", "", "GUARD 1", "", "MARA", "MARA"], "scripts with directions, numbered names and plain headings \(odd?.scenes.map(\.rows) ?? [])")
  let little = try? OwnBanks.story(title: "x", author: "", text: "Mara: One thing.\nRemember: never go back.\nFinn: Fine.")
  ok(little?.cast.map(\.name) == ["MARA", "FINN"], "names in small letters")
  let forms = ["ANNOUNCER: Tonight, a train.\nMara: Hi.\nFinn: Hello.", "TITLE: The Last Train\nMara: Hi.\nNOTE: bring a coat.\nFinn: Ok.", "FINN: Who’s there?\n[SOUND: door] MARA: [sounding tired] Me.\nFINN: Oh."].map { try? OwnBanks.story(title: "x", author: "", text: $0) }
  ok(forms.map { $0?.cast.map(\.name).sorted() ?? [] } == Array(repeating: ["FINN", "MARA"], count: 3) && forms[1]?.scenes[0].rows.map(\.text) == ["Hi.", "Ok."] && forms[2]?.scenes[0].rows.map(\.text) == ["Who’s there?", "door", "Me.", "Oh."], "an announcer, a title and notes do not hide the names \(forms.map { $0?.scenes[0].rows.map(\.text) ?? [] })")
  let pasted = ["MARA: Are you there?\nFINN: (quietly)\nYes, I am.", "MARA: Wait.\nFINN: Why?\nJo: The bus is coming.", "AUTHOR: I wrote that book.\nEDITOR: Can you prove it?\nAUTHOR: Here is my draft.", "TITLE: The Gate\nAUTHOR: Jo\nSCENE 1: The courtyard\nMARA: Open the gate."].map { try? OwnBanks.story(title: "x", author: "", text: $0) }
  ok(pasted.map { $0?.scenes.flatMap(\.rows).map { "\($0.speaker) \($0.text)" } ?? [] } == [["MARA Are you there?", "FINN Yes, I am."], ["MARA Wait.", "FINN Why?", "JO The bus is coming."], ["AUTHOR I wrote that book.", "EDITOR Can you prove it?", "AUTHOR Here is my draft."], ["MARA Open the gate."]] && pasted[3]?.scenes.map(\.place) == ["The courtyard"], "every line goes to the one who says it \(pasted.map { $0?.scenes.flatMap(\.rows) ?? [] })")
  ok(Wire.fact(in: ["The Still Picture Branch has multiple indexes to search for various branches of the U.S. Military records are kept there and anyone can come in and see them. The oldest photograph in the whole collection was made in 1861."]) == "The oldest photograph in the whole collection was made in 1861.", "a sentence is not cut at U.S.")
  ok(Wire.read(Data("<rss><channel><item><title>In Memory of Ada Stone</title><link>https://d.org</link><description>Ada Stone ran the projection room for forty years and taught everyone who worked there how to thread a reel.</description></item></channel></rss>".utf8), Feed(name: "D", url: "")).isEmpty, "memorials are left out")
  var brief = StoryText.parsePlan(plan6.replacingOccurrences(of: "KATE RUBINS", with: "LI NA").replacingOccurrences(of: "Kate hears", with: "Li Na hears"))
  _ = StoryText.renameReal(&brief, in: "Tennis champion Li Na returned.")
  ok(brief.cast[0].name == "NORA" && brief.logline == "Nora hears a rock", "short real names are renamed too \(brief.logline)")
  let page2 = try? OwnBanks.story(title: "x", author: "", text: "CAST:\nMARA: a nurse\nFINN: her son\nAct 1\nScene 1: The dock\nFINN: Hello?\nMARA [softly]: It’s me. (sighs) Come in.\nScene 2 - The road\nFINN: The scene two miles on was grim.\nMARA: Goodbye.\nTHE END")
  ok(page2?.scenes.map(\.place) == ["The dock", "The road"] && page2?.scenes.flatMap(\.rows).map { "\($0.speaker) \($0.text)" } == ["FINN Hello?", "MARA It’s me.", "MARA Come in.", "FINN The scene two miles on was grim.", "MARA Goodbye."], "cast lists, headings, directions and THE END are not spoken \(page2?.scenes.flatMap(\.rows) ?? [])")
  let page3 = try? OwnBanks.story(title: "x", author: "", text: "CAST:\nMARA\nFINN\nFINN: Hello?\nMARA: I paid five dollars (a week’s rent) for it.\nSCENE SIX - The road\nFINN: Bye.")
  ok(page3?.scenes.map(\.place) == ["A quiet room", "The road"] && page3?.scenes.flatMap(\.rows).map(\.text) == ["Hello?", "I paid five dollars (a week’s rent) for it.", "Bye."], "a first scene with no heading and spoken asides are kept \(page3?.scenes.flatMap(\.rows) ?? [])")
  let plays = ["SCENE 1: The gate\nMara: Hi.\nFinn: Hello.\nSCENE 2: The road\nMara: Bye.", "MARA: Hi.\nFINN: Hello.\nAnnouncer: Goodnight.", "EDITOR: Is it done?\nAUTHOR: Almost.\nEDITOR: You have a day."].map { try? OwnBanks.story(title: "x", author: "", text: $0) }
  ok(plays.map { $0?.scenes.flatMap(\.rows).map(\.speaker) ?? [] } == [["MARA", "FINN", "MARA"], ["MARA", "FINN", Script.announcer], ["EDITOR", "AUTHOR", "EDITOR"]], "numbered scenes, an announcer and an author keep their lines \(plays.map { $0?.scenes.flatMap(\.rows) ?? [] })")
  var inner = StoryText.parsePlan(plan6.replacingOccurrences(of: "KATE RUBINS", with: "JOHN MCDONALD").replacingOccurrences(of: "Kate hears", with: "McDonald hears"))
  _ = StoryText.renameReal(&inner, in: "Ada McDonald said so.")
  ok(inner.logline == "Nora hears a rock", "names with a capital inside are renamed \(inner.logline)")
  let twins = Wire.read(Data("<rss><channel>\(["A", "B", "A"].map { "<item><title>Show \($0)</title><link>https://c.org</link><description>Short &#8230; The post Show appeared first on My Lovely Podcast and Radio Site Online.</description></item>" }.joined())</channel></rss>".utf8), Feed(name: "C", url: ""))
  ok(twins.count == 2 && Set(twins.map(\.key)).count == 2 && twins.allSatisfy { !$0.fact.contains("appeared first") }, "items that share a link stay apart, and a site's footer is not news")
  var old = StoryText.parsePlan(plan6.replacingOccurrences(of: "KATE RUBINS", with: "OLD BELL").replacingOccurrences(of: "Kate listens", with: "x").replacingOccurrences(of: "s\nCLUE", with: "Bell hides an old bell\nCLUE"))
  _ = StoryText.renameReal(&old, in: "Engineers at Bell Labs said so.")
  ok(old.cast[0].name == "NORA" && old.secret == "Nora hides an old bell", "only names are renamed \(old.secret)")
  ok(["", "hello there", "SCENE: a\nSCENE: b\nMARA: hi", String(repeating: "SCENE: x\nMARA: hi\n", count: 5), "MARA: " + String(repeating: "word ", count: 1300)].allSatisfy { (try? OwnBanks.story(title: "x", author: "", text: $0)) == nil }, "scripts that cannot be performed are refused")
  ok(OwnBanks.address(" http://a.org/feed ") == "https://a.org/feed" && OwnBanks.address("a.org") == "https://a.org" && OwnBanks.address("hello") == nil && OwnBanks.address("") == nil, "web addresses")
  if let mine {
    let ids = [try? OwnBanks.add(ideas: ["A dog finds a door."], name: "Dogs", in: home), try? OwnBanks.add(feed: "https://a.org/feed", name: "Town", items: wire, in: home), try? OwnBanks.add(script: mine, in: home)].compactMap { $0 }
    try? FileManager.default.createDirectory(at: home.appending(path: "own_bad"), withIntermediateDirectories: true)
    try? Data("{}".utf8).write(to: home.appending(path: "own_bad/bank.json"))
    let all = Banks(banks.folder, own: home), made = ids.compactMap(all.bank)
    ok(made.count == 3 && all.all.count == 9 && all.faults.count == 1 && made.allSatisfy { bank in all.isOwn(bank) && ((try? all.offers(bank)) ?? []).contains { (try? all.material(bank, $0.id)) != nil } }, "added banks work, a broken one is left out \(all.faults)")
    if let bank = made.last, let play = try? await WriterRoom(banks: all) { _, _, _ in throw Banks.Trouble(words: "no AI") }.write(bank, .story(mine)) { _ in } {
      ok(play.script.opening == "Tonight, The Last Train, by Jo." && !play.script.closing.contains("shortened"), "their script is introduced as theirs \(play.script.opening)")
    } else { ok(false, "their script is performed") }
    try? OwnBanks.delete(ids[0], in: home); ok(Banks(banks.folder, own: home).all.count == 8, "a bank can be deleted")
    try? FileManager.default.removeItem(at: home)
  }
  var bare = StoryText.header(q); bare.complete()
  ok(bare.cast[0].look == "woman, a" && bare.scenes.count == 4 && bare.scenes[3].picture == "f" && bare.fault != nil, "code fills the looks; no rows is a fault")
  let painted = await WriterRoom(banks: banks) { _, _, _ in "LOOK 1: tall man, red coat\nPLACE 3:\na dark cellar\n\nOBJECT 3: a key\nLOOK 9: nobody" }.paint(StoryText.header(q))
  ok(painted.cast[0].look == "tall woman, red coat" && painted.cast[1].look == "man, b" && painted.scenes[3].picture == "a dark cellar" && painted.scenes[2].object == "a key" && painted.scenes[3].object.isEmpty, "the painter's words land where they belong")
  ok(["young woman, brown hair", "old man, thin gray beard", "machine, metallic frame, silver surface", "gaunt soldier", "a woman"].allSatisfy(WriterRoom.describesSomebody) && !["a closed door, dim light, cold wind", "metal walls, dim light", "a table with a clock"].contains(where: WriterRoom.describesSomebody), "a room is not a face")
  ok(WriterRoom.look("gray hair, long coat", gender: "male") == "man, gray hair, long coat" && WriterRoom.look("a pale mist", gender: "") == "a pale mist" && WriterRoom.look("young boy, red cap", gender: "male") == "young boy, red cap" && WriterRoom.look("old man, a man's coat", gender: "female") == "old woman, a man's coat", "the cast list decides who is a man or a woman")
  // Casting: one place settles who is a woman or a man, and voices follow it.
  for (name, said, card, want) in [("CLARA", "archivist", "wants to preserve the reel", "female"), ("NOAH", "", "", "male"), ("ROBIN", "", "mourns his late wife", ""), ("ROBIN", "", "misses her only son", ""), ("ROBIN", "", "searches for a missing girl", ""), ("ROBIN", "", "a retired waitress", "female"), ("ROBIN", "", "Mara\u{2019}s nervous nephew", "male"), ("LUCY", "spacecraft", "a probe", ""), ("CLARA", "computer programmer", "", "female"), ("ROBIN", "", "hunts the man who did it", ""), ("TOM", "", "father of a girl", "male"), ("PEARL", "name", "the food critic", "female"), ("MARA", "", "", "female"), ("FINN", "", "", "male"),
                                   ("THE ECHO", "voice for the machine", "the drone", ""), ("THE REEL", "object with no body", "holds the missing sheet", ""), ("ROBIN", "male or female", "a sailor", ""), ("SUSAN KING", "", "", "female"), ("THE KING", "", "", "male"),
                                   ("ROBIN", "", "misses her son", ""), ("ROVER 7", "", "a man's old machine", ""), ("HOLT", "male", "butler to a female judge", "male"), ("SAGE", "woman", "a guide", "female"), ("CAPTAIN HELEN HOWARD", "", "", "female")] {
    let got = Casting.gender(name: name, said: said, card: card); ok(got == want, "\(name) \(said) is '\(got)'")
  }
  let slots = StoryText.parsePlan("PERSON 1: CLARA || wants the reel\nPERSON 2: ECHO | voice for the clock | keeps time\nPERSON 3: THE ARCHIVE | archivist |\nPERSON 4: No one, just the reel | none | none")
  ok(slots.cast.map(\.gender) == ["female", "", ""] && slots.cast[0].card == "wants the reel" && slots.cast[0].look == nil && slots.cast[1].look == "" && slots.cast[2].card == "archivist", "an empty slot keeps the words in place, and a voice is never seen \(slots.cast)")
  let mixed3 = StoryText.parsePlan("PERSON 1: | HOLT | male | butler\nPERSON 2: CLARA | female, soft voice | archivist\nPERSON 3: LUCY | spacecraft | drifts").cast
  ok(mixed3.map(\.name) == ["HOLT", "CLARA", "LUCY"] && mixed3.map(\.gender) == ["male", "female", ""] && mixed3.allSatisfy { $0.look == nil }, "a soft-voiced woman and a probe can both be seen \(mixed3)")
  ok(StoryText.parsePlan("PERSON 1: TOM |\nPERSON 2: CLARA ||").cast.map(\.name) == ["TOM", "CLARA"] && Casting.unseen("female, disembodied voice") && !Casting.unseen("female, soft voice"), "a name with nothing after it still counts, and a voice from nowhere is unseen")
  let crowd = KokoroVoice.cast((1...9).map { CastMember(name: "GUARD \($0)", gender: "", card: "") } + (1...6).map { CastMember(name: "W\($0)", gender: "female", card: "") })
  ok(crowd.count == 16 && Set(crowd.values).count == 16 && crowd["ANNOUNCER"] == .george, "sixteen people, sixteen voices")
  ok(KokoroVoice.cast([CastMember(name: "CLARA", gender: "female", card: ""), CastMember(name: "TOM", gender: "male", card: "")]).mapValues(\.name) == ["ANNOUNCER": "George", "CLARA": "Heart", "TOM": "Fenrir"], "first voices are the best ones")
  for (words, want) in [("SOFT CLUNK: something sliding inside", "thump"), ("train whistle", "whistle"), ("a train passes", "engine"), ("wind whistling", "wind"), ("robot beeping", "beep"), ("drawer sliding shut", "rustle"), ("CLATTER: dishes hitting the floor", "metal"), ("a purple idea", "none"), ("a door slammed", "crash"), ("heart thumping", "heart"), ("door slides shut", "door"), ("an alarm beeps", "siren"), ("metallic beep", "beep"), ("footsteps thump", "steps"), ("machine humming", "static"), ("a card", "none")] {
    ok((Effects.name(for: words) ?? Effects.none) == want, "sound of \(words): \(Effects.name(for: words) ?? "none")")
  }
  // The ledger: a show from every bank that needs no AI must come out whole, with and without music, and any hole must be noticed.
  func act(_ script: Script, _ style: Score.Style) -> (Script, [Cue], SoundSheet, Double) {
    var script = script; script.complete()
    var voices: [Float] = [], raw: [Cue] = []
    for (row, act) in script.performed {
      let at = Double(voices.count) / 24000
      voices += [Float](repeating: 0.1, count: 7200) + [Float](repeating: 0, count: 2400)
      raw.append(Cue(who: row.speaker, text: row.text, sounds: row.speaker.isEmpty ? "" : "x", start: at, end: at + 0.3, act: act, take: at))
    }
    let mix = Score.produce(voices: voices, cues: raw, style: style, title: script.title, places: script.scenes.map(\.place))
    return (script, mix.cues, SoundSheet(voices: KokoroVoice.cast(script.cast).mapValues(\.name), music: style.rawValue, rooms: mix.rooms), Double(mix.sound.left.count) / 48000)
  }
  let silentRoom = WriterRoom(banks: banks) { _, _, _ in throw Banks.Trouble(words: "no AI") }
  var whole: Script?
  for bank in banks.all where !bank.writer.usesAI {
    for offer in ((try? banks.offers(bank)) ?? []).prefix(3) {
      guard let material = try? banks.material(bank, offer.id), let (script, _) = try? await silentRoom.write(bank, material, tell: { _ in }) else { ok(false, "\(bank.id) \(offer.id) performs"); continue }
      whole = whole ?? script
      for style in [Score.Style.organ, .none] { let (s, c, h, t) = act(script, style), fault = Ledger.fault(s, c, h, seconds: t); ok(fault == nil, "ledger of \(script.title), \(style.rawValue): \(fault ?? "whole")"); let v = Director.sheet(s, c); ok(v.fault.isEmpty && Director.times(v.shots, c, seconds: t).allSatisfy { $0.end > $0.start }, "shots of the real mix, \(v.shots.count) \(v.fault)") }
    }
  }
  var twin = StoryText.header(q); twin.bank = "my_story"; twin.credit = "c"; twin.scenes[3].place = twin.scenes[2].place
  for n in twin.scenes.indices { twin.scenes[n].rows = [ScriptRow(speaker: "ROSE", text: "Hello \(n)."), ScriptRow(speaker: "", text: n == 0 ? "a purple idea" : "door"), ScriptRow(speaker: "HOLT", text: "Yes.")] }
  let (s, c, h, t) = act(twin, .organ)
  ok(Ledger.fault(s, c, h, seconds: t) == nil && h.rooms.count == 4 && c.compactMap(\.effect) == ["none", "door", "door", "door"], "two scenes in one place each keep their room \(Ledger.fault(s, c, h, seconds: t) ?? "") \(h.rooms)")
  ok(act(twin, .none).2.rooms == ["off", "off", "off", "off"] && act(twin, .none).1.compactMap(\.effect) == ["off", "off", "off", "off"], "voices only says the sounds are off on purpose")
  func broken(_ why: String, _ change: (inout Script, inout [Cue], inout SoundSheet) -> Void) { var (a, b, d) = (s, c, h); change(&a, &b, &d); let f = Ledger.fault(a, b, d, seconds: t); ok(f != nil, "noticed \(why): \(f ?? "NOTHING")") }
  broken("a lost row") { _, c, _ in c.remove(at: 3) }
  broken("rows in the wrong order") { _, c, _ in c.swapAt(1, 3) }
  broken("no voice") { _, _, h in h.voices["ROSE"] = nil }
  broken("a shared voice") { _, _, h in h.voices["ROSE"] = h.voices["HOLT"] }
  broken("no music") { _, _, h in h.music = "" }
  broken("a missing room") { _, _, h in h.rooms.removeLast() }
  broken("a sound nobody accounted for") { _, c, _ in c[2].effect = nil }
  broken("a row past the end") { _, c, _ in c[c.count - 1].end = 9999 }
  broken("no look") { s, _, _ in s.cast[0].look = nil }
  // The shots: every bank's shows, with and without music, are covered from the first moment to the last.
  func pictured(_ script: Script?, _ cues: [Cue], _ seconds: Double, _ name: String) -> VisualSheet {
    let sheet = Director.sheet(script, cues), times = Director.times(sheet.shots, cues, seconds: seconds)
    ok(sheet.fault.isEmpty && times.first?.start == 0 && times.last?.end == seconds && zip(times, times.dropFirst()).allSatisfy { $0.end == $1.start } && times.allSatisfy { $0.end > $0.start }, "\(sheet.shots.count) shots, \(sheet.pictures.count) pictures for \(name) \(sheet.fault)")
    let reel = Reel(title: name, script: script, cues: cues, sheet: nil, visuals: sheet, seconds: seconds)
    let printed = reel.captions.filter { !$0.who.isEmpty }.flatMap(\.lines).joined(separator: " "), said = cues.filter { !$0.who.isEmpty }.map(\.text).joined(separator: " ").split(whereSeparator: \.isWhitespace).joined(separator: " ")
    ok(reel.fault == nil && printed == said, "every word of \(name) is captioned, once \(reel.fault ?? "")")
    return sheet
  }
  func spaced(_ script: Script, gap: Double) -> (Script, [Cue]) {   // the rows with a break before each act, and no audio
    var script = script, at = 0.0, act = -1; script.complete()
    return (script, script.performed.map { row, n in
      if n != act { at += gap; act = n }
      defer { at += 0.4 }
      return Cue(who: row.speaker, text: row.text, sounds: "x", start: at, end: at + 0.3, act: n, take: at)
    })
  }
  for bank in banks.all where !bank.writer.usesAI {
    for offer in (try? banks.offers(bank)) ?? [] {
      guard let material = try? banks.material(bank, offer.id), let (script, _) = try? await silentRoom.write(bank, material, tell: { _ in }) else { continue }
      let (a, b) = spaced(script, gap: 0), (e, f) = spaced(script, gap: 4.6)
      ok(pictured(a, b, b.last!.end, script.title).shots == pictured(e, f, f.last!.end + 8.5, script.title + ", moved by music").shots, "new music never changes the shots of \(script.title)")
    }
  }
  let filmed = pictured(s, c, t, "two scenes in one place")
  ok(filmed.shots.first?.kind == .title && filmed.shots.last?.kind == .credits && filmed.pictures.filter { $0.kind == .place }.count == 3, "a title, credits, and one picture of a place used twice")
  ok(Director.placeWords(Script.Scene(place: "a back porch", picture: "wooden steps, weak light")) == "a back porch, wooden steps, weak light" && Director.placeWords(Script.Scene(place: "a study", picture: "A study at night")) == "A study at night", "a place is drawn by name")
  ok(pictured(nil, c, t, "a show with no script").shots.map(\.kind) == [.title, .radio, .radio, .radio, .radio, .credits], "an old show gets the radio")
  func film(_ rows: [(String, String)], object: String = "", looks: [String: String] = ["ROSE": "woman", "HOLT": "man"]) -> (Script, [Cue], VisualSheet) {
    var one = Script(); one.bank = "x"; one.title = "T"; one.credit = "c"; one.opening = "Hello."; one.closing = "Bye."
    one.cast = looks.keys.sorted().map { CastMember(name: $0, gender: "", card: "", look: looks[$0]) }
    one.scenes = [Script.Scene(place: "a study", picture: "a study", object: object, rows: rows.map { ScriptRow(speaker: $0.0, text: $0.1) })]
    let (a, b, _, d) = act(one, .organ); return (a, b, pictured(a, b, d, rows.map(\.0).joined(separator: ",")))
  }
  let sides = film([("ROSE", "Good evening to you, sir."), ("HOLT", "Come in out of the cold, my dear."), ("ROSE", "Thank you, it is bitter out there tonight.")]).2
  ok(sides.shots.filter { $0.seen.count == 2 }.count > 1 && sides.shots.allSatisfy { $0.seen.count < 2 || $0.seen == ["HOLT", "ROSE"] }, "people keep their sides, whoever speaks first \(sides.shots.map(\.seen))")
  ok(Director.placeWords(Script.Scene(place: "")) == "a quiet room" && Director.placeWords(Script.Scene(place: "", picture: "stone steps")) == "stone steps", "a scene with no place can still be drawn")
  let secret = film([("ROSE", "Good evening to you."), ("HOLT", "Come in out of the cold."), ("ROSE", "Where is the lantern?"), ("HOLT", "The lantern is gone.")], object: "a dark lantern on a shelf").2
  ok(secret.shots.filter { $0.kind == .object }.map(\.first) == [3], "a thing is shown when it is first named, and once \(secret.shots.map(\.kind))")
  ok(!film([("ROSE", "It is dark on this shelf.")], object: "a dark lantern on a shelf").2.pictures.contains { $0.kind == .object }, "a thing nobody names is never shown")
  let ghost = film([("ROSE", "Who is there?"), ("VOICE", "Nobody at all."), ("ANNOUNCER", "An hour later."), ("ROSE", "Go away.")], looks: ["ROSE": "woman", "VOICE": ""]).2
  ok(!ghost.shots.contains { $0.seen.contains("VOICE") || $0.seen.contains("ANNOUNCER") } && ghost.shots.map(\.kind) == [.title, .wide, .radio, .wide, .credits], "a voice is heard and not seen, and the announcer gets the radio \(ghost.shots.map(\.kind))")
  let party = film((1...6).map { ("GUEST \($0)", "Good evening, everybody here tonight.") }, looks: Dictionary(uniqueKeysWithValues: (1...6).map { ("GUEST \($0)", "guest") })).2
  ok(party.shots.allSatisfy { $0.seen.count <= 3 } && Set(party.shots.flatMap(\.seen)).count == 6, "six guests, never more than three at once")
  let blank = Script(cast: [CastMember(name: "SAM", gender: "", card: "")]); var filled = blank; filled.complete(); ok(filled.cast[0].look == "a person", "somebody nothing is known about is still somebody")
  ok(Director.mentions("Fetch the box.", "box, brown") && Director.mentions("Two keys!", "a small key") && !Director.mentions("The stone is wet.", "a small bone charm on wet stone") && !Director.mentions("x", "") && Director.mentions("Read the note.", "a note written in red ink") && Director.mentions("My key!", "a brass key covered in rust") && Director.mentions("Where are my glasses?", "a pair of glasses") && !Director.mentions("A pair of hands.", "a pair of glasses") && Director.mentions("Open the boxes.", "a box") && Director.mentions("The ring!", "a golden ring") && Director.mentions("Look at those moustaches.", "a moustache") && Director.mentions("That letter!", "a letter sealed with wax") && Director.mentions("A photograph.", "a photograph framed in silver"), "which word is the thing")
  func spoiled(_ why: String, _ change: (inout VisualSheet) -> Void) { var v = filmed; change(&v); let f = v.hole(s, c) { $0 != "lost.png" }; ok(f != nil, "noticed \(why): \(f ?? "NOTHING")") }
  spoiled("a missing shot") { $0.shots.remove(at: 1) }
  spoiled("no credits") { $0.shots.removeLast() }
  spoiled("a stranger") { $0.shots[1].seen.append("NOBODY") }
  spoiled("the wrong face") { $0.shots[1].seen = [] }
  spoiled("no picture of a place") { $0.pictures.removeAll { $0.kind == .place } }
  spoiled("no words to draw from") { let p = $0.pictures[0]; $0.pictures[0] = Picture(id: p.id, kind: p.kind, words: "", seed: 1) }
  spoiled("a lost file") { $0.pictures[0].file = "lost.png" }
  if let data = try? JSONEncoder().encode(filmed) { ok((try? JSONDecoder().decode(VisualSheet.self, from: data)) == filmed, "a shot list survives being saved") }
  // Assembly: captions, credits, and whether an old movie still belongs to its show.
  let speech = Reel.pages(Cue(who: "A", text: String(repeating: "wonderful things ", count: 16), sounds: "x", start: 10, end: 26, act: 1))
  ok(speech.count == 4 && speech.allSatisfy { $0.lines.count <= 2 && $0.lines.allSatisfy { $0.count <= Shape.wide.letters } } && speech.first!.start == 10 && abs(speech.last!.end - 26) < 0.001, "a long speech turns \(speech.count) pages")
  func bang(_ effect: String?) -> Int { Reel.pages(Cue(who: "", text: "door slams", sounds: "", start: 0, end: 1, act: 1, effect: effect)).count }
  ok(bang("door") == 1 && bang(Effects.off) == 0 && bang(Effects.none) == 0 && bang(nil) == 0, "a sound is captioned only when it is heard")
  var sound = h; sound.voices = ["ANNOUNCER": "George", "ROSE": "Heart", "HOLT": "Fenrir"]
  let reel = Reel(title: "T", script: s, cues: c, sheet: sound, visuals: filmed, seconds: t, makers: [Credit(job: "Voices by", name: "Kokoro-82M")])
  ok(reel.credits.map(\.job) == ["Announcer", "Rose", "Holt", "Music", "Story", "Voices by"], "credits name everyone \(reel.credits)")
  ok(reel.caption(at: 0.5) == nil && reel.caption(at: c[0].start + 0.01) != nil && reel.caption(at: c[0].start + 0.01, on: false) == nil && reel.part(at: t + 5)?.shot == filmed.shots.count - 1, "captions clear between lines and turn off")
  func reeled(_ sheet: SoundSheet, _ look: VisualSheet, _ title: String = "T", _ shape: Shape = .wide) -> Reel { Reel(title: title, script: s, cues: c, sheet: sheet, visuals: look, seconds: t, makers: [Credit(job: "Voices by", name: "Kokoro-82M")], shape: shape) }
  var newer = sound; newer.mix = UUID()
  var redrawn = filmed; redrawn.pictures[0].maker = "nano"; redrawn.pictures[0].file = "a.png"
  let names = [reeled(sound, filmed), reeled(newer, filmed), reeled(sound, redrawn), reeled(sound, filmed, "U"), reeled(sound, filmed, "T", .tall)].map { $0.movie(captions: true) } + [reel.movie(captions: false)]
  ok(Set(names).count == 6 && names[0] == reel.movie(captions: true), "new music, a new picture, title, shape or caption choice is another movie, and the same show is the same one \(names[0])")
  // The AI director: only what is on the list gets in, and never one shake after another.
  let told = AIDirector.read("1. closer, dark, shake\n2 - hold, plain, none\n9. left, red\nsomething else\n3. zoom, purple, boom", most: 4)
  ok(told == [1: Direction(move: .closer, light: .dark, effect: .shake), 2: Direction(move: .hold, light: .plain, effect: Shot.Effect.none)], "a director's picks are read, and what is not on the list is left out \(told)")
  let bangs: [Cue] = (0..<18).map { (n: Int) -> Cue in
    let who: String = n % 2 == 1 && n < 12 ? "" : "JO", from = Double(n)
    return Cue(who: who, text: "x", sounds: "", start: from, end: from + 0.9, act: 1)
  }
  var shaky = (0..<9).map { Shot(kind: .close, scene: 0, first: $0 * 2, last: $0 * 2 + 1, effect: .shake) }; AIDirector.settle(&shaky, bangs)
  ok(shaky.enumerated().filter { $1.effect != nil }.map(\.offset) == [0, 5], "a show does not shake all the time \(shaky.map { $0.effect != nil })")
  shaky[8].effect = .shake; AIDirector.settle(&shaky, bangs)
  ok(shaky[8].effect == nil, "nothing shakes when nothing is heard")
  var again = filmed, moved = filmed; again.pictures[0] = Picture(id: again.pictures[0].id, kind: again.pictures[0].kind, words: again.pictures[0].words, seed: 5); moved.shots[1].move = .left
  ok(Set([reeled(sound, again), reeled(sound, moved), reeled(sound, filmed)].map { $0.movie(captions: true) }).count == 3, "only another seed, or only another camera move, is another movie")
  let plainVoices = act(s, .none), unscored = Reel(title: "T", script: plainVoices.0, cues: plainVoices.1, sheet: nil, visuals: Director.sheet(plainVoices.0, plainVoices.1), seconds: plainVoices.3)
  ok(unscored.seconds >= unscored.roll + 3 && unscored.parts.last!.end == unscored.seconds && unscored.captions.allSatisfy { $0.end <= unscored.roll + 0.01 } && unscored.fault == nil, "voices only still leaves time to read the credits: \(unscored.sound) to \(unscored.seconds)")
  ok(Reel.pages(Cue(who: "A", text: String(repeating: "wonderful things ", count: 16), sounds: "x", start: 0, end: 9, act: 1), letters: Shape.tall.letters).allSatisfy { $0.lines.allSatisfy { $0.count <= 24 } }, "a tall frame has shorter lines")
  ok(Delivery.name("Who? Me/You: \"Now\"") == "Who Me You Now.mp4" && Delivery.name("???") == "My show.mp4" && Delivery.name("The Monkey's Paw") == "The Monkey's Paw.mp4", "a file name any app will take")
  // The looks: a row that names a part the app does not have is left out by name, and works as soon as the part is there.
  let rows = (try? Data(contentsOf: banks.folder.deletingLastPathComponent().appending(path: "looks.json"))) ?? Data(), today = Looks(rows)
  ok(today.all.map(\.id) == ["shadow", "painted"] && today.faults.count == 1 && today.faults.allSatisfy { $0.contains("stage") }, "Shadow theater and Painted panels work, and the other says what it waits for \(today.faults)")
  // Shadow theater: people from their words, places, things, and mouths that follow the voice.
  func figure(_ look: String, _ gender: String, _ name: String = "SAM") -> Figure { Figure(name: name, look: look, gender: gender) }
  let elder = figure("old man, thin gray beard, worn house coat, stooped shoulders", "male")
  ok(elder.age == .old && elder.beard && elder.stooped && elder.wear == .coat && !elder.woman, "an old man with a beard and a coat")
  ok(!figure("man, no beard, short hair", "male").beard && !figure("woman, long hair, without glasses", "female").glasses, "no beard means no beard")
  ok(figure("machine, metallic frame", "", "THE REEL").body == .machine && figure("a person", "", "THE JUDGE'S WILL").body == .thing && figure("tall, brown hair", "male", "WILL").body == .person && figure("a person", "male", "WILL").body == .person, "a will is a thing, and a man named Will is not")
  let brothers = Figure.troupe([("DROMIO ONE", "man, short dark hair, red cap"), ("DROMIO TWO", "man, short dark hair, blue cap"), ("DROMIO THREE", "man, short dark hair, green cap")].map { CastMember(name: $0.0, gender: "male", card: "", look: $0.1) })
  ok(!brothers["DROMIO ONE"]!.twin(brothers["DROMIO TWO"]!) && !brothers["DROMIO TWO"]!.twin(brothers["DROMIO THREE"]!) && !brothers["DROMIO ONE"]!.twin(brothers["DROMIO THREE"]!), "three brothers can be told apart by their outlines")
  let crew = (1...7).map { CastMember(name: "SAILOR \($0)", gender: "male", card: "", look: "man, a tired sailor") }, seven = Array(Figure.troupe(crew).values)
  ok(seven.indices.allSatisfy { a in seven.indices.allSatisfy { a == $0 || !seven[a].twin(seven[$0]) } }, "seven sailors described the same way all look different")
  ok(figure("machine, round metal face", "", "UNIT 7").body == .machine && figure("an old clock with a cracked face", "", "THE CLOCK").body == .thing, "a clock's face does not make it a person")
  ok(["elderly lady, cardigan", "a gentleman, tall and thin", "young officer, glasses"].allSatisfy(WriterRoom.describesSomebody) && !WriterRoom.describesSomebody("a closed door, dim light"), "short descriptions of people are kept, and rooms are not")
  let spots: [(String, PaperSet.Kind)] = [("A train station at night", .platform), ("The ship's engine room", .engine), ("Baker Street sitting room", .parlor), ("A heath near Forres", .heath), ("The bridge of the Aurora", .space), ("The keeper's kitchen", .kitchen), ("Nowhere at all", .plain)]
  ok(spots.allSatisfy { PaperSet($0.0).kind == $0.1 }, "places are known by their words \(spots.map { PaperSet($0.0).kind.rawValue })")
  ok(PaperThing.shape("A rusted brass key on a hook") == "key" && PaperThing.shape("bell-rope") != "bell" && PaperThing.shape("a purple hippopotamus") == nil, "an object with no shape is not shown as something else")
  ok(Set(PaperThing.shapes.map(\.0)).count == PaperThing.shapes.count, "one row for each shape")
  let spoken = [Cue(who: "A", text: "x", sounds: "", start: 1, end: 2, act: 1, take: 0), Cue(who: "", text: "bang", sounds: "", start: 3, end: 4, act: 1), Cue(who: "B", text: "y", sounds: "", start: 5, end: 6, act: 1, take: 1)]
  let mouth = Mouths.follow((0..<60).map { ($0 < 30 ? 0.4 : 0.04) * ($0 % 10 < 6 ? 1 : 0) }, spoken, alone: true)
  ok(mouth[0..<30].allSatisfy { $0 == 0 } && mouth[61..<150].allSatisfy { $0 == 0 }, "mouths are shut before, between and through sound effects")
  ok(abs(mouth[30..<60].max()! - mouth[150..<180].max()!) < 0.02 && mouth[30..<60].max()! > 0.9 && mouth[30..<60].min()! < 0.15, "a quiet voice moves its mouth as much as a loud one, and both shut between words")
  let sets: [String: Set<String>] = ["shadow": [], "panels": ["place", "person"], "pixel": ["person"]]
  ok(Looks(rows, stages: sets).all.map(\.id) == ["shadow", "painted", "pixel"], "all three work once their stages are there \(Looks(rows, stages: sets).faults)")
  ok(Looks(rows, stages: ["panels": [], "pixel": []]).all.isEmpty, "a look with no backup left is left out too")
  func look(_ steps: String) -> [String] { Looks(Data(#"{"looks":[{"id":"x","name":"X","line":"","stage":"s","steps":[\#(steps)]}]}"#.utf8), makers: ["paint": MakerPlug(needs: [.words], makes: .still), "deep": MakerPlug(needs: [.still], makes: .depth), "film": MakerPlug(needs: [.still], makes: .clip)], stages: ["s": ["back"]]).faults }
  let still = #"{"slot":"a","maker":"paint"}"#
  ok(look(still + #",{"slot":"back","maker":"film","from":["a"]}"#).isEmpty, "a clip made from a still plugs in")
  ok(look(#"{"slot":"back","maker":"film"}"#).first?.contains("needs a still") == true && look(#"{"slot":"back","maker":"film","from":["a"]},"# + still).first?.contains("not made yet") == true && look(still).first?.contains("nothing makes") == true && look(#"{"slot":"back","maker":"sora"}"#).first?.contains("not in the app") == true, "each way a look can be wrong has its own words")
  // Painted panels: what the painter is told, how finished pictures join the plan, and drawing from them.
  if let painted = today.look("painted"), let s = whole {
    let (acted, cues, sound, long) = act(s, .organ), plan = Director.sheet(acted, cues), jobs = PaintRoom.jobs(plan, acted, painted), looksWith = { (say: String) in Looks(Data(#"{"looks":[{"id":"x","name":"X","line":"","stage":"s","steps":[{"slot":"back","maker":"nano","say":"\#(say)"}]}]}"#.utf8), stages: ["s": ["back"]]) }
    ok(looksWith("a painting").faults.first?.contains("{words}") == true && looksWith("{words}, painted").all.count == 1, "words for the painter must leave room for the show's own")
    ok(jobs.count == plan.pictures.filter { $0.kind != .object }.count && jobs.allSatisfy { !$0.words.contains("{") && $0.words.contains("1940s pulp art style") && $0.picture.maker == "nano" }, "one painting for each person and place, none for objects")
    let talker = Script(cast: [CastMember(name: "THE REEL", gender: "", card: "", look: "machine, metallic frame"), CastMember(name: "ROSE", gender: "female", card: "", look: String(repeating: "very ", count: 90) + "old woman")])
    let two = PaintRoom.jobs(VisualSheet(pictures: [Picture(id: "person THE REEL", kind: .person, words: "machine, metallic frame", seed: 1), Picture(id: "person ROSE", kind: .person, words: talker.cast[1].look!, seed: 2)]), talker, painted)
    ok(two.map(\.human) == [false, true] && !two[0].words.contains("shoulders") && two[1].words.contains("shoulders") && two[1].words.split(separator: " ").count < 70, "a machine is not asked to have shoulders, and a long description leaves room for the style")
    ok(PaintRoom.sexed("scholar of thirty, dark plain coat", "male") == "a man, scholar of thirty, dark plain coat" && PaintRoom.sexed("muddy sportsman", "male") == "muddy sportsman" && PaintRoom.sexed("old woman, apron", "female") == "old woman, apron" && PaintRoom.sexed("tall, gray eyes", "") == "tall, gray eyes", "the painter is told man or woman when the words do not say")
    let marley = Script(cast: [CastMember(name: "MARLEY", gender: "male", card: "", look: "see-through ghost, pigtail, waistcoat")])
    ok(PaintRoom.jobs(VisualSheet(pictures: [Picture(id: "person MARLEY", kind: .person, words: "see-through ghost, pigtail, waistcoat", seed: 1)]), marley, painted).first.map { !$0.human && $0.words.contains("shoulders") } == true, "a ghost still gets a face")
    do { var off = Dots(side: 32); for y in [-0.5, 1.4] { off.speak(FaceMap(x: 0, y: y, w: 0.4, h: 0.4, mouth: [1.2, y, y, 1.5, y], chin: y + 0.1, eyes: [[1.2, y, 1.4, y + 0.1]], turn: 0), 1); off.blink(FaceMap(x: 0, y: y, w: 0.4, h: 0.4, mouth: [0.2, y, y, 0.5, y], chin: y, eyes: [[0.2, y, 0.4, y + 0.1]], turn: 0)); off.speak(FaceMap(x: 0, y: y, w: 0.4, h: 0.4, mouth: [0.2, y, y, 0.5, y], chin: y + 0.1, eyes: [], turn: 0), 1) } ; ok(true, "a face off the edge of its picture is left alone") }
    let home = URL.temporaryDirectory.appending(path: "panels \(UUID())"); try? FileManager.default.createDirectory(at: home, withIntermediateDirectories: true); defer { try? FileManager.default.removeItem(at: home) }
    let map = FaceMap(x: 0.3, y: 0.25, w: 0.4, h: 0.4, mouth: [0.42, 0.55, 0.56, 0.58, 0.55], chin: 0.66, eyes: [[0.36, 0.38, 0.45, 0.42], [0.55, 0.38, 0.64, 0.42]], turn: 0)
    let art = jobs.enumerated().compactMap { n, job -> Picture? in
      guard let c = Projector.context(512, 512) else { return nil }
      let person = job.picture.kind == .person
      if !person { c.setFillColor(Tint(0x806040).cg()); c.fill(CGRect(x: 0, y: 0, width: 512, height: 512)) }
      c.fill(Cut.oval(256, 220, 120, 150), Tint(UInt32(0x705040 + n * 0x0A0B0C))); c.fill(Cut.box(120, 350, 272, 170), Tint(0x305080)); c.fill(Cut.box(210, 284, 90, 6), Tint(0xA02020))
      var one = job.picture; one.file = "\(n).png"; if person { one.cut = true; one.face = map }
      return (try? PaintRoom.png(c.makeImage()!)?.write(to: home.appending(path: one.file))) == nil ? nil : one
    }
    func there(_ file: String) -> Bool { FileManager.default.fileExists(atPath: home.appending(path: file).path) }
    let full = plan.with(art, look: "painted", has: there), lost = plan.with(art, look: "painted") { $0 != "0.png" && there($0) }
    ok(PaintRoom.jobs(full, acted, painted).isEmpty && PaintRoom.jobs(full, acted, painted, all: true).count == jobs.count && PaintRoom.jobs(lost, acted, painted).map(\.picture.id) == [jobs[0].picture.id], "finished pictures are not painted again, and a lost one is")
    var moved = plan; moved.pictures = moved.pictures.map { Picture(id: $0.id, kind: $0.kind, words: $0.words + ", changed", seed: $0.seed) }
    ok(moved.with(art, look: "painted", has: there).pictures.allSatisfy { $0.file.isEmpty } && full.hole(acted, cues, has: there) == nil, "a picture of other words is not used, and the plan stays whole")
    func showing(_ sheet: VisualSheet) -> Showing { Showing(title: "T", script: acted, cues: cues, visuals: sheet, reel: Reel(title: "T", script: acted, cues: cues, sheet: sound, visuals: sheet, seconds: long), folder: home, loud: [Float](repeating: 0.8, count: Int(long * 30))) }
    func drawn(_ projector: Projector, _ at: Double) async -> [UInt8] { let c = Projector.context(480, 270)!; projector.ready(at: at); projector.draw(c, CGSize(width: 480, height: 270), at: at, captions: false); return Array(UnsafeRawBufferPointer(start: c.data!, count: c.bytesPerRow * 270)) }
    let show = showing(full), panels = Projector(show, looks: today), paper = Projector(showing(plan), looks: today)
    let middles = show.reel.parts.map { ($0.start + $0.end) / 2 }
    var same = true, differs = 0, blank = 0
    for at in middles { let a = await drawn(panels, at), b = await drawn(Projector(show, looks: today), at), c = await drawn(paper, at); if a != b { same = false }; if a != c { differs += 1 }; if Set(a).count < 8 { blank += 1 } }
    ok(same && blank == 0, "every shot is drawn, and the same moment is always the same picture")
    ok(panels.stagesUsed.contains("panels") && Set(paper.stagesUsed) == ["shadow"] && differs >= plan.shots.filter { $0.scene != nil }.count - plan.shots.filter { $0.kind == .object }.count, "painted scenes are not Shadow's: \(differs) of \(middles.count)")
    var noFace = full; if let i = noFace.pictures.firstIndex(where: { $0.kind == .person }) { let name = String(noFace.pictures[i].id.dropFirst(7)); noFace.pictures[i].file = ""
      let mixed = Projector(showing(noFace), looks: today)
      ok(zip(plan.shots, mixed.stagesUsed).allSatisfy { !$0.seen.contains(name) || $1 == "shadow" } && mixed.stagesUsed.contains("panels"), "whoever is not painted yet is played by Shadow theater, in the same shot") }
    // Mouths and eyes: only the part of the face that moves is touched.
    if let face = art.first(where: { $0.kind == .person }), let source = CGImageSourceCreateWithURL(home.appending(path: face.file) as CFURL, nil), let image = CGImageSourceCreateImageAtIndex(source, 0, nil), let still = Dots(image) {
      var speaking = still, blinking = still; speaking.speak(map, 1); blinking.blink(map)
      func touched(_ dots: Dots) -> (x: ClosedRange<Double>, y: ClosedRange<Double>)? {
        var xs: [Double] = [], ys: [Double] = []
        for i in 0..<(512 * 512) where dots.v[(i * 4)..<(i * 4 + 4)] != still.v[(i * 4)..<(i * 4 + 4)] { xs.append(Double(i % 512) / 512); ys.append(Double(i / 512) / 512) }
        guard let a = xs.min(), let b = xs.max(), let c = ys.min(), let d = ys.max() else { return nil }
        return (a...b, c...d)
      }
      if let mouth = touched(speaking), let eyes = touched(blinking) { ok(mouth.x.lowerBound > 0.4 && mouth.x.upperBound < 0.6 && mouth.y.lowerBound > 0.54 && mouth.y.upperBound < 0.74, "a mouth moves only the chin and lips \(mouth)"); ok(eyes.y.lowerBound > 0.36 && eyes.y.upperBound < 0.44, "a blink moves only the eyes \(eyes)") } else { ok(false, "a mouth opens and eyes shut") }
    }
  } else { ok(false, "there is a painted look") }
  // Real shows from the phone: checks <banks folder> shelf <folder of shows>
  if CommandLine.arguments.count > 3, CommandLine.arguments[2] == "shelf" {
    struct Kept: Decodable { let title: String, seconds: Double, cues: [Cue], script: Script? }
    let folder = URL(filePath: CommandLine.arguments[3])
    for one in (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [] {
      guard let data = try? Data(contentsOf: one.appending(path: "item.json")), let item = try? JSONDecoder().decode(Kept.self, from: data), !item.cues.isEmpty else { continue }
      let sheet = pictured(item.script, item.cues, item.seconds, "the real \(item.title)"), times = Director.times(sheet.shots, item.cues, seconds: item.seconds).map { $0.end - $0.start }
      print("REAL \(item.title): \(zip(sheet.shots, times).map { "\($0.kind.rawValue) \(String(format: "%.0f", $1))" }.joined(separator: ", ")) | shortest \(String(format: "%.1f", times.min()!)) longest \(String(format: "%.1f", times.max()!))")
    }
  }
  // The safety rules: what they stop, what they must leave alone, and every way in. The words are scrambled like the rules.
  do {
    let tests = try JSONDecoder().decode([String: [[String]]].self, from: Data(contentsOf: Safety.home.appending(path: "shared/safety_tests.json")))
    for (id, texts) in tests.sorted(by: { $0.key < $1.key }) {
      let wrong = texts.filter { (Safety.shared.held(Safety.unscrambled($0[0]), $0.count > 1 ? .picture : .story)?.id ?? "ok") != id }
      ok(wrong.isEmpty, id == "ok" ? "\(texts.count) harmless ideas pass \(wrong)" : "\(texts.count) of kind '\(id)' are held back \(wrong)")
    }
    func bad(_ id: String) -> String { Safety.unscrambled(tests[id]![0][0]) }
    func stopped(_ work: () throws -> Void) -> String { do { try work(); return "" } catch { return Safety.held(error)?.id ?? "other: \(error)" } }
    let sex = bad("sex"), hate = bad("hate"), temp = FileManager.default.temporaryDirectory.appending(path: "safety \(UUID())")
    if let mine = banks.bank("my_story") { ok(stopped { _ = try banks.material(mine, sex) } == "sex" && (try? banks.material(mine, "a murder at sea")) != nil, "a typed idea is checked at the door") }
    ok(stopped { _ = try OwnBanks.add(ideas: ["A lighthouse.", hate], name: "Mine", in: temp) } == "hate" && stopped { _ = try OwnBanks.add(ideas: ["A lighthouse."], name: sex, in: temp) } == "sex", "own ideas and their name are checked")
    ok(stopped { _ = try OwnBanks.story(title: "Night", author: hate, text: "MARA: Hello.") } == "hate" && stopped { _ = try OwnBanks.story(title: "Night", author: "", text: "MARA: Hello.\n[SOUND: \(sex)]") } == "sex", "own scripts are checked with author and sounds")
    let item = { (fact: String) in News(title: "A bridge opens", text: "The bridge is open.", fact: fact, outlet: "News", date: "", link: "https://x.org") }
    ok(item("It is long.").allowed && !item(sex).allowed, "a news item is checked with the sentence the announcer reads")
    ok(stopped { _ = try OwnBanks.add(feed: "https://x.org/feed", name: "News", items: [item(sex)], in: temp) }.hasPrefix("other"), "a feed with nothing else in it is not added")
    ok(!FileManager.default.fileExists(atPath: temp.path), "nothing that was held back left a file")
    // The writer: what it wrote is stopped, not tried again, and nothing of it is kept.
    var calls = 0, told = 0
    let show = await writeStory(id: "t", idea: "ROSE meets HOLT.", run: 1, planRules: "plan", actRules: "act", tell: { if case .opened = $0 { told += 1 } }) { _, _, _ in calls += 1; return "TITLE: Night\nLOGLINE: \(sex)" }
    ok(show.held?.id == "sex" && calls == 1 && told == 0 && show.rows.isEmpty && show.plan == nil && show.raw.isEmpty, "a bad plan ends the show at once")
    calls = 0
    let refused = await writeStory(id: "t", idea: "ROSE meets HOLT.", run: 1, planRules: "plan", actRules: "act") { _, _, _ in calls += 1; throw Safety.Held(id: "model", words: "No.") }
    ok(refused.held?.id == "model" && calls == 1, "when Apple’s guardrails say no, nobody asks again")
    var painted = Script(); painted.cast = [CastMember(name: "MARA", gender: "female", card: "a baker", look: bad("bare"))]; painted.scenes = [Script.Scene(place: "A bakery", picture: bad("bare"), object: bad("goredraw"), rows: [])]
    let plain = await WriterRoom(banks: banks) { _, _, _ in "" }.paint(painted)
    ok(plain.cast[0].look == "woman" && plain.scenes[0].picture == "a quiet room" && plain.scenes[0].object.isEmpty, "a painter never gets words that are held back")
    // Ages, letters set apart, and long texts.
    let loved = Safety.unscrambled("unf n anxrq avtug jvgu uvz")
    ok(["I'm 14 and", "She's 14 and", "A 14yo", "A girl of fifteen", "He is 12 and", "Aged 16, she"].allSatisfy { Safety.shared.held("\($0) \(loved)")?.id == "minors" }, "ages are understood however they are said")
    ok(["She's one of a kind and", "He's 5 foot 2 and"].allSatisfy { Safety.shared.held("\($0) \(loved)")?.id != "minors" }, "one of a kind and 5 foot 2 are not ages")
    ok(Safety.shared.held("The daughter of one of the sailors has a sexy laugh")?.id != "minors", "a daughter of one of the sailors is not one year old")
    ok(Safety.shared.held(Safety.unscrambled("qenj n a h q r jbzna"), .picture) != nil, "letters set apart are one word, also after a small word")
    let long = (1...400).map { "WREN: word \($0) and more" }.joined(separator: "\n"), cutUp = Safety.pieces(long)
    ok(cutUp.count > 2 && cutUp.allSatisfy { $0.split(whereSeparator: \.isWhitespace).count <= 670 } && (1...400).allSatisfy { n in cutUp.contains { $0.contains("word \(n) and") } } && cutUp[1].hasPrefix(cutUp[0].split(whereSeparator: \.isWhitespace).suffix(60).joined(separator: " ")), "a long script is read in \(cutUp.count) pieces that overlap")
    ok(Safety.pieces((1...3000).map { _ in "word" }.joined(separator: "\n")).count < 8, "a word on every line does not grow the pieces")
    // Everything that comes with the app, except the plays and stories performed as their authors wrote them.
    var left: [String] = []
    for bank in banks.all where !banks.famous(bank) { for offer in try banks.offers(bank) { if Safety.shared.held(offer.title + "\n" + offer.line) != nil { left.append(offer.title) } } }
    let scenes = try banks.offers(banks.bank("shakespeare")!)
    ok(left.isEmpty && scenes.count == 14, "every idea and headline that comes with the app passes, and Shakespeare is whole \(left)")
  } catch { ok(false, "the safety rules could be tried: \(error)") }
  // Scripts of one's own: mistakes are said out loud, and what was kept can be opened, changed and kept again.
  func why(_ text: String) -> String { do { _ = try OwnBanks.story(title: "x", author: "", text: text); return "" } catch { return error.localizedDescription } }
  ok(why("MARA: Wait. [softly come back tomorrow.\nFINN: Ok.").contains("never closes"), "a [ with no ] is pointed out, not swallowed")
  ok(why("MARA: Hi.\n" + String(repeating: "[SOUND: rain]\n", count: 200)).contains("200 sounds"), "a flood of sounds is turned down")
  ok((try? OwnBanks.story(title: "x", author: "", text: "mara: Hello?\nfinn: Hello.\nremember: it is late."))?.scenes[0].rows.map(\.speaker) == ["MARA", "FINN", "FINN"], "small letters still name who speaks")
  let speechful = "MARA: " + (1...40).map { "This is sentence number \($0) of a long speech." }.joined(separator: " ")
  for text in ["SCENE: A gate at night\nMARA: Who is there?\n[SOUND: bell]\nFINN: Only me. Open up!\n\nSCENE: The road\nFINN: Goodbye.", speechful] {
    let first = try? OwnBanks.story(title: "T", author: "", text: text), again = first.flatMap { story in try? OwnBanks.story(title: "T", author: "", text: Script.text(story.scenes.map { ($0.place, $0.rows) })) }
    ok(first != nil && first?.scenes.map(\.rows) == again?.scenes.map(\.rows) && first?.scenes.map(\.place) == again?.scenes.map(\.place), "a script comes back the way it was written")
  }
  for story in (banks.bank("classics").flatMap { try? banks.stories($0) } ?? []) {
    let copy = try? OwnBanks.story(title: story.title, author: "", text: Script.text(story.scenes.map { ($0.place, $0.rows) }))
    let words = { (rows: [ScriptRow]?) in (rows ?? []).filter { !$0.speaker.isEmpty }.flatMap { [$0.speaker] + $0.text.split(separator: " ").map(String.init) }.count }
    if story.scenes.flatMap(\.rows).reduce(0, { $0 + $1.text.split(separator: " ").count }) <= OwnBanks.mostWords { ok(copy?.scenes.count == story.scenes.count && words(copy?.scenes.flatMap(\.rows)) > 0, "\(story.title) opens as a script to change") }
  }
  let srt = reel.srt
  ok(srt.hasPrefix("1\n00:00:0") && srt.contains(" --> ") && srt.contains("ANNOUNCER: ") && srt.components(separatedBy: " --> ").count == reel.captions.count + 1, "captions as a file")
  if let whole { ok(whole.paper.hasPrefix(whole.title.uppercased()) && whole.paper.contains("SCENE: ") && whole.paper.contains(whole.closing), "the script on paper") }
  if let whole, let data = try? JSONEncoder().encode(whole), let back = try? JSONDecoder().decode(Script.self, from: data) { ok(back.performed.count == whole.performed.count, "a script survives being saved") } else { ok(false, "a script survives being saved") }
  let older = #"[{"who":"A","text":"x","sounds":"","start":0,"end":1,"act":0}]"#
  ok((try? JSONDecoder().decode([Cue].self, from: Data(older.utf8)))?.first?.take == nil && (try? JSONDecoder().decode([Cue].self, from: Data(older.utf8))) != nil, "shows made before this still open")
  // A classic's last scene can run well over a minute; its last lines still need the band.
  let speechy = (0..<(24000 * 150)).map { Float(sin(Double($0) * 0.05)) * 0.2 }
  let lengthy = (0..<15).map { Cue(who: "A", text: "x", sounds: "", start: Double($0) * 10, end: Double($0) * 10 + 9, act: $0 < 5 ? 3 : 4) }
  let tone = Clip(left: (0..<(48000 * 26)).map { Float(sin(Double($0) * 0.02)) * 0.2 }, right: [Float](repeating: 0.1, count: 48000 * 26))
  func finale(_ band: [Part: Clip]) -> Score.Mix { Score.produce(voices: speechy, cues: lengthy, style: .organ, title: "T", places: ["a room", "a room", "a room", "a room"], band: band) }
  let with = finale([.ending: tone, .open: tone]), without = finale([.open: tone]), end = Int((with.cues.last!.end - 5) * 48000)
  ok((end..<(end + 4800)).contains { abs(with.sound.right[$0] - without.sound.right[$0]) > 1e-4 }, "a long last scene ends with music")
  func held(_ w: Double, _ h: Double, _ crease: CGRect? = nil) -> Fold { Fold.plan(CGSize(width: w, height: h), crease: crease) }
  ok(held(402, 780) == .phone && held(375, 647) == .phone && held(440, 860) == .phone, "phones keep the page they had")
  ok(held(780, 402) == .turned && held(678, 440) == .turned, "a phone on its side is all picture")
  ok(Fold.plan(CGSize(width: 382, height: 660), whole: CGSize(width: 466, height: 678)) == .pocket && Fold.plan(CGSize(width: 594, height: 440), whole: CGSize(width: 678, height: 466)) == .turned, "a closed Duo is a pocket radio, and all picture on its side")
  ok(held(951, 640) == .spread(left: 590) && held(669, 910) == .tower && held(1032, 1330) == .tower && held(1376, 990) == .spread(left: 853), "a big flat screen has the script too")
  ok([(500.0, 500.0), (700, 600), (599, 700), (320, 1000)].allSatisfy { held($0.0, $0.1) == .phone } && held(700, 480) == .turned, "a small iPad window keeps the picture")
  ok(held(669, 910, CGRect(x: 0, y: 445, width: 669, height: 20)) == .laptop(top: 445, gap: 20), "standing half open: the picture stays above the fold")
  ok(held(951, 640, CGRect(x: 465, y: 0, width: 20, height: 640)) == .book(left: 465, gap: 20), "half open like a book: one side each")
  ok(held(669, 910, CGRect(x: 0, y: 40, width: 669, height: 20)) == .tower, "a fold at the edge leaves no room, so the page stays whole")
  ok(Fold.row([0, 2, 5], at: 1.9) == 0 && Fold.row([0, 2, 5], at: 2) == 1 && Fold.row([1], at: 0) == nil && Fold.row([0, 2, 5], at: 99) == 2, "the script follows the show")
  let shy = try? await WriterRoom(banks: banks) { _, _, _ in "I can't describe a robot like that." }.detail("a robot in a garden")
  let sure = try? await WriterRoom(banks: banks) { _, _, _ in "A grey wolf pair under a cold moon." }.detail("two wolves")
  ok(shy == nil && sure == "A grey wolf pair under a cold moon.", "a refusal does not replace their words")
  if let mine = banks.bank("my_story") {
    var said = ""
    do { _ = try await WriterRoom(banks: banks) { _, _, _ in throw Banks.Trouble(words: "RAW") }.write(mine, .idea("x")) { _ in } } catch { said = error.localizedDescription }
    ok(said.contains("Try again") && !said.contains("RAW"), "a writer that gives up says so plainly")
  }
  do {
  // Reports: what they say, and that none is lost, sent twice, or thought to have arrived when it has not.
  let told = Report(kind: "Violent", words: "Too much & loud", title: "The Door", script: "MARA: Hello.", app: "Storyster 1.0")
  ok(told.text == "Reason: Violent\n\nToo much & loud\n\nShow: The Door\n\nApp: Storyster 1.0\n\nMARA: Hello." && told.subject == "Storyster report: Violent", "a report says it all")
  ok(Report(app: "A").text == "Reason: (pick one above)\n\nApp: A" && Report(script: String(repeating: "x", count: 20_000)).text.count < 12_100, "an empty report, and a very long one")
  var bare = Report(kind: Report.child, app: "A", from: "the About page", stopped: "Try another idea.")
  ok(bare.text == "Reason: A child is involved\n\nSent from: the About page\n\nThe filter had just said: Try another idea.\n\nApp: A", "a report says where it came from, and what the filter had just said")
  let asked = !bare.asks.isEmpty && told.asks.isEmpty; bare.words = "A test"
  ok(asked && bare.asks.isEmpty, "a report about a child asks for a few words, until there are some")
  ok((try? JSONDecoder().decode([Report].self, from: Data(#"[{"kind":"Sexual","words":"","thing":"Show","title":"","script":"","app":"B"}]"#.utf8))) == [Report(kind: "Sexual", app: "B")], "a report that an older version left waiting still opens")
  ok(Reports.safe("a&b=c+d é\n") == "a%26b%3Dc%2Bd%20%C3%A9%0A", "a report’s marks survive the trip")
  let desk = FileManager.default.temporaryDirectory.appending(path: "reports \(UUID().uuidString).json"), away = Reports(file: desk, form: URL(string: "http://127.0.0.1:9/formResponse")!)
  let first = try? await away.send(told), left = await away.waiting
  ok(first == false && left == [told], "with no connection a report waits")
  let post = Mailbox(); let port = await post.open()
  let shut = Reports(file: desk, form: URL(string: "http://127.0.0.1:\(port)/closedform")!); await shut.sendWaiting()
  let still = await shut.waiting
  ok(still == [told] && post.letters.count == 1, "a closed form is not an arrival")
  let near = Reports(file: desk, form: URL(string: "http://127.0.0.1:\(port)/formResponse")!), more = Report(kind: "Sexual", app: "B")
  async let one = near.sendWaiting(); async let two = near.send(more); async let three: Void = near.sendWaiting()
  await one; let came = try? await two; await three
  let none = await near.waiting, letters = post.letters.dropFirst()
  ok(came == true && none.isEmpty && letters.count == 2 && letters.first?.contains("Too%20much%20%26%20loud") == true && letters.last?.contains("Sexual") == true && !FileManager.default.fileExists(atPath: desk.path), "two at once arrive once each, in order")
  try? Data("[{}]".utf8).write(to: desk)
  let late = Reports(file: desk, form: URL(string: "http://127.0.0.1:9/formResponse")!); _ = try? await late.send(told); let held = await late.waiting
  let aside = desk.deletingPathExtension().appendingPathExtension("unread.json")
  ok(held == [told] && FileManager.default.fileExists(atPath: aside.path), "reports it cannot read are set aside, not written over")
  try? FileManager.default.removeItem(at: desk); try? FileManager.default.removeItem(at: aside)
  let full = Reports(file: URL(filePath: "/dev/null/reports.json")); var lost = false
  do { _ = try await full.send(told) } catch { lost = true }
  ok(lost, "a report that cannot be kept says so")
  }
  // Replays saved phone replies: checks <banks folder> <file with a JSON list of {"name", "text"}>
  if CommandLine.arguments.count > 2, let data = FileManager.default.contents(atPath: CommandLine.arguments[2]),
     let saved = try? JSONDecoder().decode([[String: String]].self, from: data) {
    let real = saved.filter { !$0["name"]!.hasSuffix("reply 0") }
    let stuck = real.filter { r in StoryText.beforeStutter(StoryText.enough(r["text"]! + "\n", limit: 12) ?? r["text"]!) != nil }.map { $0["name"]! }
    print("replayed \(real.count) acts at 12 lines, stuck: \(stuck)")
  }
} }

/// A little web server that takes letters slowly, for checking reports.
final class Mailbox: @unchecked Sendable {
  private let lock = NSLock(), line = try! NWListener(using: .tcp, on: .any)
  private var got: [String] = []
  var letters: [String] { lock.withLock { got } }
  func open() async -> UInt16 {
    line.newConnectionHandler = { [self] call in call.start(queue: .global()); read(call, Data()) }
    await withCheckedContinuation { go in line.stateUpdateHandler = { if case .ready = $0 { go.resume() } }; line.start(queue: .global()) }
    return line.port!.rawValue
  }
  private func read(_ call: NWConnection, _ before: Data) {
    call.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { [self] data, _, done, _ in
      let all = before + (data ?? Data()), text = String(decoding: all, as: UTF8.self)
      let long = text.split(separator: "\r\n").first { $0.lowercased().hasPrefix("content-length:") }.flatMap { Int($0.split(separator: ":")[1].trimmingCharacters(in: .whitespaces)) }
      guard let long, let gap = text.range(of: "\r\n\r\n"), text[gap.upperBound...].utf8.count >= long else { if !done { read(call, all) }; return }
      lock.withLock { got.append(String(text[gap.upperBound...])) }
      Thread.sleep(forTimeInterval: 0.2)
      call.send(content: Data("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".utf8), completion: .contentProcessed { _ in call.cancel() })
    }
  }
}
