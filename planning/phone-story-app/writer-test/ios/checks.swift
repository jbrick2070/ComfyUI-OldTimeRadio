@main struct Checks { static func main() {
  func ok(_ b: Bool, _ n: String) { print(b ? "ok  " : "FAIL", n) }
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
  ok(StoryText.castName("MEDIC", ["CAPTAIN IVES","ENGINEER SOTO"]) == nil, "stranger stays out")
  ok(StoryText.unquoted("\u{201C}Window\u{201D}? That is code.") == "\u{201C}Window\u{201D}? That is code.", "inner quote kept")
  ok(StoryText.unquoted("\"Hello there.\"") == "Hello there.", "outer quotes gone")
  let q = StoryText.parsePlan("TITLE: T\nLOGLINE: L\nPERSON 1: ROSE | female | a\nPERSON 2: HOLT | male | b\n**ACT 1 PLACE:** study\nACT 1 EVENT: a\nACT 1 LAST MOMENT: b\nACT 2 PLACE: c\nACT 2 EVENT: d\nACT 2 LAST MOMENT: e\nACT 3 PLACE: f\nACT 3 EVENT: g\nENDING: h")
  ok(StoryText.planFault(q) == nil && q.acts[0].place == "study" && q.acts[1].end == "e", "plan parses")
  let long = (1...28).map { ScriptRow(speaker: "A", text: "line \($0)") } + [ScriptRow(speaker: "", text: "door")]
  let cut = StoryText.capped(long, isLast: true)
  ok(cut.count == 15 && cut[3].text == "line 4" && cut[4].text == "line 19" && cut[13].text == "line 28" && cut[14].text == "door", "last act keeps its ending")
  ok(StoryText.capped(Array(repeating: ScriptRow(speaker:"A",text:"x"), count: 40)).count == 14, "cap")
} }
