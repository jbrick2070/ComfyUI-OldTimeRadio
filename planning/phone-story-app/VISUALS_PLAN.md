# Visuals plan: the open architecture first (2026-12-25)

Status: steps 1 to 4 are built and tested on the iPhone 16 Pro: Shadow theater (STAGE_PLAN.md) and Painted panels (PAINT_PLAN.md). Steps 5 and 6 are not started. Nothing is
downloaded without asking Jeffrey first.

## The question, answered

Code-made art, stills, video, or a mix? **All of them, through one door.** A *look* is a row of data that says which engines make the
picture and how they join. The looks we build first are mixes: still art that code moves in time with the show.

| Way | What we know today | Its place |
|---|---|---|
| Code draws it (procedural) | No model file, works on any phone. The lab drew a 123 s show this way in 23 s | The first look, and every other look's safety net |
| AI stills | Our app already draws with Mini Pixel Art (built in) and NanoDiffuser (a 475 MB download it already offers). On the iPhone 16 Pro, NanoDiffuser drew four pictures in 10 to 11 s, using about 580 MB | People, places, objects |
| AI video | Not judged yet. Drishya Tiny (671 MB, noncommercial) ran once on the iPhone, but the lab looked at one frame of it and did not time it alone | An open slot. It joins when a model earns it |
| Mix | The lab's 91.5 s show took 78 s, 31 s of it art. That was with Apple's plain voices, not our voices and band. Rooms came out nearly black, and the detective became a hat with a face | How the show is put together |

## 1. The open architecture

    ledger  ->  Director  ->  ShotList  ->  Makers  ->  Stage  ->  Assembly  ->  screen or movie  ->  delivery
                 (code)       (data)      (plugs)     (layers)  (joins, captions, credits)      (Apple's own sheets)

**Three plugs, and a look that joins them.** This is the same idea as OTR's video engines: each one says what it needs, what it makes,
and why it cannot run.

    protocol Maker {                         // anything that makes something once, ahead of time
        var id, needs: Set<Port>, makes: Port, model: AIModel?     // Port: words, voice, still, depth, mouth, clip
        func open() async throws;  func close() async
        func make(_ job: Job) async throws -> Asset                // job: words, kind, seed, size, seconds, and earlier assets
    }
    protocol Layer { func draw(in: Canvas, at: Moment) }           // moment: time, shot, how far into it, cue, voice level
    protocol Stage { func layers(for: Shot, assets, look) -> [Layer] }

    { "id": "painted", "name": "Painted panels", "stage": "panels", "backup": "shadow",
      "steps": [ {"slot": "place",  "maker": "nano"},
                 {"slot": "person", "maker": "nano"},
                 {"slot": "depth",  "maker": "depth", "from": ["place"]} ] }

| Test | How it fits, with no change to the app around it |
|---|---|
| Moving code background | A layer. No maker |
| Still with depth | still -> depth maker -> a layer that shifts it |
| Talking figure | still + voice loudness -> a layer that opens the mouth |
| Two-second AI clip from a still | still -> clip maker -> a clip layer that says what it does at its end: hold, loop or cut |
| Whole-screen AI video | one clip layer for the shot, under the captions |

- A new look from existing plugs is one row of JSON. A new model is one Maker. A look naming a plug that is not there, or a step whose
  needs are not made, is left out with a named fault. Nothing is swapped silently: a stand-in is written down as a stand-in.
- The Director is code at first. The writer AI has already described the people, places and objects. In the lab, every one of the 30
  shot lines it wrote needed repair. **Since December 26 the AI directs too:** code still cuts the shots, and the writer AI picks each scene's light, turn and one
  effect from fixed choices (`AIDirector.swift`). It also designs each show's poster from the pictures the show has (`Poster.swift`).
- Android reads the same looks and ShotLists, with its own plugs.

### Captions: burned in, on by default

- One caption pass, drawn last over every look: code, stills, video or a mix. No look draws its own words, so none can forget them.
- They are part of the picture, on screen and in a saved movie. A simple switch turns them off, and the same art is reused.
- Words come from the cues, with the speaker's name. Real shows have lines up to 280 letters, so long ones turn pages, two lines at a time.
- Each look keeps a caption area clear, on or off, so faces are never covered. If every picture fails, the captions still play.

### Assembly, storage and delivery

One timed plan, the `Reel` (`Assembly.swift`), is worked out from the record each time and never saved. The live screen and the movie file
both play it, so they cannot differ.

- **Joining.** Every shot runs until the next begins. Joins are plain cuts; a look may add its own fades between two shots, inside the same
  times. The screen follows the sound's own clock. A movie draws picture *n* at exactly *n*/30 s, so small errors never add up.
- **Captions** are drawn last (above). A sound is captioned, such as [door slams], only when the record says it was heard. The words are also
  given to VoiceOver.
- **Credits** start after the last word and come from the record: announcer and cast with their voices, the music, the news story or book, and
  the real names of the AI models with what their licenses ask for (Magenta: Google, CC BY 4.0; Nitro-E: Built with Llama). Voices only ends
  with its last word, so a silent moment is added there for reading them.
- **Shape.** Wide (1920 by 1080) first. Tall and square use the same reel with shorter caption lines.
- **Movie file.** H.264 and AAC, 30 frames a second, ready to stream in Messages, with Apple's AVAssetWriter. It opens the sound once at the
  start and holds it, and the shelf waits before shrinking or replacing that sound. Room for the movie and a shared copy is checked first.
- **Stopping.** iOS does not let an app draw in the background. The phone stays awake while a movie is made. If the app is left, a call takes
  over or someone taps Stop, the half movie is thrown away; the pictures are already saved, so it starts again quickly on return. Leftovers are
  swept at launch.
- **Storage.** The movie sits in the show's own folder under a name made from everything in it: sound mix, pictures, words, credits, shape and
  caption choice. It moves there only when finished. So a movie that is there is always the right one, and other movies are removed. It is
  left out of iCloud backup, because it can be made again. Deleting the show deletes it.
- **Delivery** is Apple's own share sheet: Messages, AirDrop, Save to Files and Save Video are all in it. It opens once the movie is ready, with a
  copy named after the show in a folder of its own, removed when the sheet is done and at launch. The Photos line in Info.plist is there now;
  without it the app would close on Save. Saying no to Photos leaves every other way open.
- **Works with no network.** Writing, voices, music, pictures, watching and saving all happen on the phone. Only two things use the internet:
  today's headlines, if someone picks a news source, and a model someone chooses to download. With no network the news sources use the
  stories built into the app.
- **No login, no accounts, no points or rewards.** Decided 2026-12-25.

## 2. The ledger

`visuals.json`, beside `item.json`, never changing the sound. It holds the look, the shots, and for each picture its words, maker, seed,
file, and whether it is a stand-in. Finished art is saved with the show, so it still plays if a model is deleted later.

- **Shots point at cues, never at seconds.** Some music changes move the lines: going to Voices only does, one band style to another does not. Times are worked out from the cues each time, and a saved
  movie's name includes the mix it was made for (`sheet.mix`), so an old one is never shown with new sound.
- **Every moment is covered.** Real shows have 4.6 s before the first word, gaps up to 5.3 s, and about 9 s at the end. These get a title
  card, a held picture and credits. Mouths close and captions clear in the gaps.
- **Who is seen and who is speaking are separate.** A voice with `look == ""` is never drawn; the show stays on the room or the listener. The
  announcer gets the radio, not a body, even inside a scene. A person whose description simply failed is "a person",
  never mistaken for an unseen voice.
- **At most three people on screen.** The speaker comes first, and others wait off screen.
- **Same place, same room picture.** Objects belong to the scene, so a clue does not show up early.
  The writer now picks each scene's object from what is said in it. It is shown close up only when somebody names it, which was 6 of 16
  scenes in four new stories.
- **Old shows** without a script, sheet or voices recording get titles, captions and a radio that glows with the sound.

`VisualSheet.hole` checks that every cue is in one shot, in order; everyone drawn is in the cast and meant to be seen; and every file exists.

## 3. Memory, heat and stopping

- **Voices and band now close when they are done.** A full three-minute show with music on the iPhone 16 Pro used 1,569 MB at its highest, while
  the voices recorded, and 525 MB at the end. The show before this fix ended at 1,460 MB. Makers open one at a time after that.
- Shows already end at `serious` heat. So the show opens in Shadow theater at once, and AI pictures fill in as the phone cools to `fair`.
  At `critical`, drawing stops.
- **Stop means stop.** Canceling keeps the pictures already done and draws nothing else. Only a failed picture gets a stand-in.
- Leaving the app pauses the work, and it picks up at the next unfinished picture. A model in use cannot be deleted.

## 4. The looks

1. **Shadow theater** (no download). Cut-paper figures against lit windows, deep purple and soft gold. Hat, hair, coat and age come from the cast.
   Built to be good enough to win, not a placeholder.
2. **Painted panels** (NanoDiffuser). Large faces, slow camera moves, light on the speaker. Both reviewers and I expect the best
   pictures here.
3. **Pixel stage** (Mini Pixel Art, built in). A style choice, not the default: at 16 by 16 dots the test figures looked like toys.
4. **AI video.** Open slot.

In the app, each look shows its models' real names, a bar for "download needed" with its size, and the space left. The listener picks big or
little characters, and can tap a person to see other tries. Both come after the first two looks work.

## 5. Order of work, each step shown on the iPhone

1. **Done.** Let the voices and band out of memory, and measure the true peak.
2. **Done.** ShotList, Director, looks, `visuals.json` and their checks, run on shows from every bank. The reel, captions and
   credits are worked out and checked too, ready to be drawn.
3. **Done.** Stage, captions and Shadow theater, live with the sound, plus a short saved movie to prove both match. "Radio with video" opens.
4. **Done.** Painted panels, side by side with Shadow on the same show, with mouths by LipSync-2D and a camera that moves through rooms by Depth Anything V2.
5. Pixel stage, character size, and choosing a picture.
6. **Done on iPhone.** Save and share the whole movie, wide, tall or square. Then Android.

## 6. Downloads

**None are needed for steps 1 to 3.** Step 4 uses NanoDiffuser, 475 MB from Hugging Face, which the app already offers as a button.
Depth Anything V2 Small (19 MB, Apache 2.0) and LipSync-2D (3.75 MB, Apache 2.0) came from the lab on this computer and are built into the app. Not planned: Supra2, for its dark rooms and its open license question. Mini Pixel Art has a license
question too, to settle before the app is sold.

## 7. Passing grade

With the sound off, people can tell who is speaking. Each person is recognizable from shot to shot. Rooms can be made out in daylight. Captions are always
readable. Goals not yet proved: pictures for a 3-minute show in under 90 s, no higher than the sound's own memory peak, and no hotter than the
sound left it. Test on three-minute shows from each bank, with a change to Voices only, a skip, a phone call in the middle, and two shows in a row.

## 8. Review

Codex and agy read the draft against the code and the test pictures. Both agreed with the mix, with Shadow first, and with Painted before
Pixel. Both asked for plugs that say what they need and make, which replaced the draft's fixed slots. The draft had also blamed another model's
68 to 96 seconds on Drishya; that is corrected.
On the settled version agy agreed. Codex found the architecture sound and one sentence wrong, about which music changes move the lines; it is fixed.
They read the assembly section separately. Both called for changes before it is built: name a movie by everything in it, plan for leaving the
app mid-movie, credit what licenses ask for, leave time for credits after Voices only, and do not caption an old sound without proof it
played. All of these are above.
