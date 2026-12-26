import Foundation
@MainActor @main struct Checks { static func main() async {
  func ok(_ b: Bool, _ n: String) { print(b ? "ok  " : "FAIL", n) }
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
  ok(StoryText.gender("name  female, sharp") == "female", "gender in description")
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
  ok(StoryText.gender("male") == "male" && StoryText.parsePlan("PERSON 1: HOLT | male | butler to a female judge").cast[0].gender == "male", "gender field wins")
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
  ok(banks.faults.isEmpty && banks.all.count == 4, "all four banks load \(banks.faults)")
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
        let words = play.speeches[play.runs[run][0]...play.runs[run][1]].flatMap(\.lines)
        whole = whole && made?.script.scenes[0].rows.map(\.text) == words && made!.script.cast.count > 1
      }
      ok(whole, "\(offer.title), \(play.where): \(play.runs.count) passages, word for word")
    }
  }
  var bare = StoryText.header(q); bare.complete()
  ok(bare.cast[0].look == "woman, a" && bare.scenes.count == 4 && bare.scenes[3].picture == "f" && bare.fault != nil, "code fills the looks; no rows is a fault")
  let painted = await WriterRoom(banks: banks) { _, _, _ in "LOOK 1: tall man, red coat\nPLACE 3:\na dark cellar\n\nOBJECT 3: a key\nLOOK 9: nobody" }.paint(StoryText.header(q))
  ok(painted.cast[0].look == "tall woman, red coat" && painted.cast[1].look == "man, b" && painted.scenes[3].picture == "a dark cellar" && painted.scenes[3].object == "a key", "the painter's words land where they belong")
  ok(WriterRoom.look("gray hair, long coat", gender: "male") == "man, gray hair, long coat" && WriterRoom.look("a pale mist", gender: "") == "a pale mist" && WriterRoom.look("young boy, red cap", gender: "male") == "young boy, red cap" && WriterRoom.look("old man, a man's coat", gender: "female") == "old woman, a man's coat", "the cast list decides who is a man or a woman")
  // A classic's last scene can run well over a minute; its last lines still need the band.
  let speechy = (0..<(24000 * 150)).map { Float(sin(Double($0) * 0.05)) * 0.2 }
  let lengthy = (0..<15).map { Cue(who: "A", text: "x", sounds: "", start: Double($0) * 10, end: Double($0) * 10 + 9, act: $0 < 5 ? 3 : 4) }
  let tone = Clip(left: (0..<(48000 * 26)).map { Float(sin(Double($0) * 0.02)) * 0.2 }, right: [Float](repeating: 0.1, count: 48000 * 26))
  func finale(_ band: [Part: Clip]) -> Score.Mix { Score.produce(voices: speechy, cues: lengthy, style: .organ, title: "T", places: ["a room", "a room", "a room", "a room"], band: band) }
  let with = finale([.ending: tone, .open: tone]), without = finale([.open: tone]), end = Int((with.cues.last!.end - 5) * 48000)
  ok((end..<(end + 4800)).contains { abs(with.sound.right[$0] - without.sound.right[$0]) > 1e-4 }, "a long last scene ends with music")
  let shy = try? await WriterRoom(banks: banks) { _, _, _ in "I can't describe a robot like that." }.detail("a robot in a garden")
  let sure = try? await WriterRoom(banks: banks) { _, _, _ in "A grey wolf pair under a cold moon." }.detail("two wolves")
  ok(shy == nil && sure == "A grey wolf pair under a cold moon.", "a refusal does not replace their words")
  if let mine = banks.bank("my_story") {
    var said = ""
    do { _ = try await WriterRoom(banks: banks) { _, _, _ in throw Banks.Trouble(words: "RAW") }.write(mine, .idea("x")) { _ in } } catch { said = error.localizedDescription }
    ok(said.contains("Try again") && !said.contains("RAW"), "a writer that gives up says so plainly")
  }
  // Replays saved phone replies: checks <banks folder> <file with a JSON list of {"name", "text"}>
  if CommandLine.arguments.count > 2, let data = FileManager.default.contents(atPath: CommandLine.arguments[2]),
     let saved = try? JSONDecoder().decode([[String: String]].self, from: data) {
    let real = saved.filter { !$0["name"]!.hasSuffix("reply 0") }
    let stuck = real.filter { r in StoryText.beforeStutter(StoryText.enough(r["text"]! + "\n", limit: 12) ?? r["text"]!) != nil }.map { $0["name"]! }
    print("replayed \(real.count) acts at 12 lines, stuck: \(stuck)")
  }
} }
