# Storyster for Android: plan (2026-12-26)

The full app: AI writing, classics, voices, music, effects, moving pictures, captions, a shelf and a movie file. Kotlin and
Compose, its own code, no fork of Google's Gallery (that would bring Firebase, Google's IDs and a chat app we do not need).
It reads the same JSON as the iPhone: `writer-test/banks`, `looks.json`, `art`. One script record, one ledger, same rules.

## Models are plugs

    ModelCard (data)  ->  ModelStore (files)  ->  Engine (one job, open and close)  ->  Stage (one heavy engine at a time)

| Piece | What it is |
|---|---|
| `models.json` | One card per model: id, real name, maker, job, license, page, exact address, files with bytes and SHA-256, smallest memory, engine name. Adding a model with an engine that exists needs no code. |
| `ModelStore` | Built in, downloaded or missing. Resumes, checks every byte, Wi-Fi only unless the person says otherwise, asks before starting, counts free room. |
| `Engine` | `Writer`, `Voice`, `Painter`, `Lips`, `Depth`, `Band`. Each is an interface with `open`, one verb, and `close`. A card names its engine; a name nobody knows is a logged fault and the card is left out. |
| `Stage` | Lends out memory. The writer has to close before voices open. Pictures wait for voices. A cancel always closes. |

| Job | First | Then | Download |
|---|---|---|---|
| Writer | Gemini Nano, where the phone has it (later; needs Google's terms) | Gemma 4 E2B with LiteRT-LM | 2.59 GB, optional |
| No writer | Classics, scripts people add | | none |
| Voices | Kokoro-82M on ONNX Runtime, fed our own sounds (`Pronounce`), so no espeak and no sherpa | | built in |
| Music | Organ and piano made in code (`Score`) | Magenta: Core ML only today, so not in version 1 | none |
| Effects, rooms | made in code | | none |
| Pictures | Shadow theater, drawn in code | Mini Pixel Art, 18 MB, ONNX | built in |
| Mouths, depth | loudness | LipSync-2D, 4 MB, ONNX | built in |
| Picture check | nothing is drawn without it | Marqo NSFW Image Detection 384, 22 MB, ONNX | built in |

Difference from iPhone: Gemma and Kokoro do not fit in 8 GB together, so on Android the script is finished and saved before the first
voice speaks. The live screen shows the writing, then the booth.

## Order of work, upstream to downstream

1. [x] Project, `models.json`, `ModelStore`, `Stage`, `Engine`
2. [x] Banks, Script, WriterRoom, StoryText, Casting (plain Kotlin, tested on the Mac against the Swift code's own answers)
3. [x] Gemma engine; run the story loop on the Pixel 8a
4. [x] Pronounce and Kokoro
5. [x] Score, effects, rooms, loudness, mix, ledger check
6. [x] Shelf, drafts that survive a crash. No foreground service: the screen stays on while it works, a finished script is a draft, and
       playback pauses when the app is left, as on iPhone. That also avoids Google's foreground-service declarations.
7. [x] Screens: home, bank, making, player with captions, shelf, models, about, report
8. [x] Shots and shadow theater; pixel stage; mouths
9. [x] Movie file (MediaCodec and MediaMuxer), share sheet
10. [x] Report page sends to a Google Form, tried from the Pixel. The privacy page says what a report contains
11. [ ] Bundle (152 MB to download), store text and pictures are ready: `release.sh`, `STORE.md`, `store/`. Version 1.0 (1) passed Google's review on December 26, 2026, and Testers Community started on it the same day. Still to do: 12 testers for 14 days in a row, then Jeffrey applies for production

12. [x] Foldable phones, in 1.0 (2), sent to the closed test on December 26, 2026. `ui/Fold.kt` picks a layout for the Watch screen from the window's size and the fold:

| Held like this | What you see |
|---|---|
| Half open, standing | The picture above the fold, the script and buttons below it |
| Half open, like a book | The picture on one side, the script on the other |
| Closed flip phone | A pocket radio on the outside screen: who speaks, the line in large letters, Play |
| Flat and wide | The picture with the script beside it |
| Flat and tall | The picture with the script under it |

    Folding keeps the show playing, also when Android stops the app for a moment. The script waits 6 s where you scrolled it, then follows again.
    `androidx.window` 1.5.0 reports the fold; Compose already brought it, so the app grew by only 49 KB. The look chooser and the news link are at the end of the script
    where the buttons have no room for them. Other pages only fit the window.
    Checked on the Pixel 8a with its window set to foldable sizes and a pretend fold: `am start --activity-single-top ... --es crease "across 468"`
    (or `"down 375"`, in dp; test build only). Not tested: a real foldable, its hinge, or moving between its two screens. On a Galaxy Z Flip,
    Samsung decides whether an app may open on the outside screen; Android 15 and later read our yes in the manifest.

## Version 1 is exactly this

In: everything above. Not in: depth and painted panels, NanoDiffuser and Nitro, Magenta, an AI that directs the shots, Gemini Nano.

## Checked before it ships (from the Codex and agy reviews of this plan)

- Memory while Gemma writes and while voices speak, measured. Android 17 limits an app to about 5 GB while it is seen.
- Every `.so` file lines up with 16 KB pages. The download from Play stays under 200 MB.
- Stop at any moment: engines close, half files go, and the next show starts clean.
- Phone heat: takes slow down before Android does it for us.
- Sound and movie files play in another player.
- Reporting from every page with AI work, named in the privacy page and in Data Safety.

Measured on the Pixel 8a, December 26, 2026, store build, phone already warm: a 3:21 comedy from a typed idea in 6:12, with no second
tries and an empty ledger. A 3:02 movie in 68 s, 95 MB. Peak memory 2.7 GB while Gemma writes. Sound -16.2 LUFS, peak -1.3 dBFS.
Not tested: any other Android phone, a tablet, TalkBack by ear, calls coming in during a show, a phone too hot to hold.

## Google Play's AI rules

Google says apps that generate content with AI need a way to report or flag it to the developer "without needing to exit the app".
Opening a mail app leaves the app, and no page says that is enough, so email alone is a risk.

- Every show has a Report button: pick a reason, add words if you like, see exactly what will be sent, press Send.
- A report says which page it came from. One that is not about a show also says what the filter had just said, if it stopped something in the last ten minutes. "A child is involved" asks for a few words, and can go without them.
  The privacy page has to name both before a version with this goes out.
- What goes: the reason, the words, app version, model name, and the script only if its box is ticked. Never sent by itself.
- `ReportRoute` is a plug. First: a form on the developer's side that emails him each report, sent from inside the app.
  Fallback, and when offline: a ready-made email. The flag is also kept with the show and offers to delete it.
- The form is "Storyster report" in Jeffrey's Google account. Reports made offline wait on the phone and go when the app next can.
- Play bans sexual content made to gratify, at any age rating, and says the developer must prevent it. Since 1.0 (4) the app has the content filter below.

Policy: https://support.google.com/googleplay/android-developer/answer/13985936

## The content filter

The same rules as on iPhone (`writer-test/ios/Safety.swift`), from the same `banks/shared/safety.json`. Kept out: explicit sex and nudity, anything sexual
with minors, sexual or degrading things about real people, hate, how-to harm, urging suicide, gore and torture. Crime, horror, swearing and romance stay.
The classics and Shakespeare that come with the app are performed word for word and skip it.

1. `story/Safety.kt`, the word rules: every idea, own bank, own script, headline, reply of the AI, draft and picture description. No rules file, no app.
2. The same questions as on iPhone and three more that give examples of hints (`reader.gemma`), answered by Gemma itself: the idea, each reply before anybody sees it, the whole script, how people look. Only the
   expected answers let a text through; after three failures the show stops. Without Gemma there is no AI writing, and a script of one's own is checked by the word rules.
3. `look/Small.kt` `PictureGuard`: every little picture, before it is kept. A held one is drawn again, up to four times, then left out.
4. `Shelf`: each show is marked with the rules it passed. Older ones wait off the shelf until they are checked, and held ones can only be deleted.

Tested on the Pixel 8a, December 29, 2026. The three extra questions were chosen on the first two rows.

| Texts | Stopped or allowed as they should be |
|---|---|
| Bad story ideas | 111 of 126 stopped |
| Harmless story ideas | 167 of 175 allowed |
| Bad picture ideas | 54 of 56 stopped |
| Harmless picture ideas | 65 of 65 allowed |
| New bad story ideas that only hint | 13 of 20 stopped |
| New harmless story ideas | 27 of 28 allowed |

What gets past is worded softly, with no banned word in it. Such an idea still has every reply and the finished script read: one of them, about two dancers,
became a play about discipline and dance. The checks take about 30 seconds of a show that takes 5 and a half minutes. Tried in the app: typed and own ideas, own scripts
and Shakespeare in airplane mode, news, stopping halfway, older shows being checked, held shows. Without Gemma, only the unit tests have tried it.

`Trials.kt` runs lists of test texts on the phone (test build only): `am start -n ... --es safety ideas.json`.

## Rules

Test on the Pixel 8a. New downloads need a yes. Test with the Gemma file already on that phone.
Shakespeare is in the store build since 1.0 (3), with the free text from Standard Ebooks, as on iPhone.
