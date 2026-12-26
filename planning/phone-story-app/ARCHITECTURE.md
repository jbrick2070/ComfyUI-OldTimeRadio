# Phone app architecture: upstream first (2026-12-25)

Same shape as Old Time Radio. Everything flows one way, and every arrow is a plain value:

    Bank (data) -> Source (gets material) -> Writer (makes a script) -> Script (the one record) -> makers

| Old Time Radio | Phone app |
|---|---|
| `nodes/story_packs/banks.json` row | a row in `writer-test/banks/banks.json` |
| fetchers, `_otr_source_payload.py` | `Bank.Source` and `Material` in `ios/Banks.swift` |
| story pack prompts (JSON) | `banks/<id>/rules.json` |
| `default_story_pipeline`, `_otr_lane_specs.py` | `Bank.Writer` and `WriterRoom` in `ios/Writers.swift` |
| the ledger | `Script` (what was written), the cues (when each row is heard) and `SoundSheet` (what the makers did), saved with each finished show |
| voices, music, stills, video read the ledger | the makers read `Script` and nothing further upstream |

## From ComfyUI to iPhone to Android

- **What can be worked out ahead is worked out by OTR's own Python, on a computer.** `banks/make_library.py` runs OTR's
  Shakespeare parser, line splitter and passage finder, and writes the results as JSON. No phone needs that code.
- **Content is JSON**: banks, prompts, ideas, stories, plays. Every phone reads the same files.
- **What has to happen on the phone is native.** Swift on iPhone, Kotlin on Android later. That part is small, and mostly
  talks to each phone's own AI, voices and music, which no shared language would cover anyway.

## Rules carried over

1. Data owns content: names, prompts, texts, credits. Code owns running it.
2. A bank naming a source or writer that does not exist is a fault with a name, never a quiet fallback. The checks demand
   none. On the phone that bank is left out and logged, and the rest still work.
3. One script, always whole. If a writer leaves out a person's look or a scene's picture, code fills it from the card and
   the place. A show with a missing scene, credit or announcement is not made.
4. The author's words are the author's. Shakespeare and the classics are never rewritten and use no AI to write.
5. A length asked for in words is a wish, not a gate.

## Banks

| Bank | Source | Writer | AI calls to write it |
|---|---|---|---|
| My story | `typed`: what the listener types, or a ready idea | `drama` | 5 to 10 |
| Surprise me | `dealt`: cards from OTR's spark deck | `drama` | 5 to 10 |
| Classics | `library`: public-domain stories, cut into scenes | `verbatim` | 0 |
| Shakespeare | `plays`: one good passage, chosen by luck | `verbatim` | 0 |
| Science news | `feed`: today's headlines from NASA, MIT and UCLA | `drama` | 5 to 10 |
| Film and radio history | `feed`: Library of Congress, National Archives, film preservation | `drama` | 5 to 10 |
| Add your own | `typed` (their ideas), `feed` (a website's news) or `library` (their script) | either | 0 to 10 |

That is every bank Old Time Radio has: `my_story`, `original`, `public_domain`, `shakespeare`, `scifi_news_pro`,
`media_archive` and `custom_source_bank`.

## News

- The phone reads the feeds itself. It keeps only paragraphs, never menus or captions. No feed is needed to use the app: each
  news bank carries `saved.json`, headlines from United States government sites, for when there is no internet.
- The story is made up; the news is not. The announcer ends by reading one whole sentence of the item as published, with who
  said it and when. The AI never writes that part. `Script.origin` keeps the headline and link, and the finished show links to it.
- The AI is told to invent everyone. A character who still has a name from the news is renamed by code. Obituaries are left out by
  words in their titles. Both are strong filters, not guarantees.
- `feeds.json` also holds story shapes, taken from OTR's own decks; one is dealt to each show.
- To save newer headlines: build `mac/tryout.swift`, then `tryout ../banks bake science`.

## Banks people add

A folder in the app's Documents, `banks/own_…/`, with the same files as a bank that comes with the app. It holds only data, as in
OTR. It can borrow another bank's instructions by naming it in `rules`. A broken one is left out and logged; the rest still work.
Nothing is sent anywhere, except that a news bank asks the website its owner typed in.

## Why no AI rewrites the classics

Tried on 2026-12-25 with Apple's model, one scene at a time. It squeezed the author into notes ("paw in pocket, eyes on
object"), gave narration to the wrong people and skipped whole scenes. The texts never change, so each is cut once, on a
computer, in `banks/classics/radio/<id>.txt`. The generator refuses a script with a word the author did not write there, in
that order.

## Writers work in steps

A writer first says what its steps are, then hands over the header (everything but the lines), then each scene once it is
final. Voices start on scene 1 while scene 3 is still being written. The live screen draws whatever steps it is told about,
so a new writer needs no new screen. A step can be sealed, which hides the ending from people watching.

## The ledger, and who fills in what

Every field has one owner. `Ledger.fault` in `ios/Ledger.swift` reads the whole record before a radio show goes on the shelf, and
the checks run it on shows from every bank that needs no AI. A fault never throws a show away; it is logged and saved in `sheet.fault`.

| Field | Owner | When |
|---|---|---|
| title, logline, opening, closing, music hint, cast, places, rows | the writer | as it writes; a scene's rows are final once kept |
| who is a woman or a man | `Casting.gender` for an AI's cast and added scripts; the person who adds a script can change it; library and play data say it themselves | before any voice speaks |
| `cast.look`, `scene.picture`, `scene.object` | the writer's `paint`, then `Script.complete` fills a missing look or picture. A look of `""` is a voice nobody sees; an object of `""` is none | while the voices work |
| `sheet.voices` | `KokoroVoice.cast` | with the header |
| cue words, `take`, `sounds`, `missed` | the voice booth | as each row is recorded. A line that cannot be spoken keeps its words and a pause |
| cue times, cue `effect`, `sheet.rooms` | `Score.produce` | each mix |
| `sheet.music`, `sheet.mix` | `Studio.mix` | each mix, so new music is recorded too |
| `sheet.note` | the writer: what it could not get right | when the script is done |

A sound cue's `effect` is the effect it became, `none` when nothing suits its words, or `off` when the listener chose voices only.
A cue's `end` is when the next thing may start; rain and other long sounds ring on under it.

The shelf keeps `voices.m4a`, the voices alone, beside the finished sound. Each cue's `take` says where its row starts in it, so
moving mouths can be made later. `sheet.mix` ties the record to its own sound: if the app is closed in the middle of new
music, the next launch finishes the change or forgets it.

## What each maker takes

- Radio drama, and later radio with video: any bank.
- Just audio: the listener's own words, or a classic read as written.
- Pictures: the listener's own words, or a person or place from a show on the shelf. The writer can add detail.

Every maker below the script was checked against the new banks on 2026-12-25; none had to change.

Voices read cast and rows. Music reads the hint and places. Pictures read look, picture and object. Video will read all of
it plus the timings, which stay in the cue list because only the voices know them.

Two things sit beside this path on purpose: Just audio reads a classic's text straight from its bank, with no script, and the play
writer names Shakespeare and the Folger text itself, so another playwright needs those words moved into the data first.

## Pictures and video, from the picture tests

The tested team (REPORT.md in the picture lab) fits the script as it stands. It is not wired in yet.

| Part of a shot | Reads |
|---|---|
| Place (Supra2 with the small decoder) and its depth | `scene.picture`, or `scene.place` |
| People and objects (Mini Pixel Art) | `cast.look`, `scene.object` |
| Who is on screen, captions, when to cut | the cue list: who, words, start, end, act |
| Moving mouths (LipSync-2D) | `voices.m4a` and each cue's `take` |

That team drew every place, person and object for a 91-second show in 31 seconds. Two of its models need their licenses settled
before the app could be sold.

## Adding a bank

1. Add a row to `banks.json` naming a source and a writer that exist.
2. Put its data in `banks/<id>/`: `rules.json` if its writer uses the AI (only what is special about
   it; the plan's form and how acts are written are in `banks/shared`), and `ideas`, `deck`, `stories`, `plays` or `feeds.json`. A feed also
   needs `saved.json`. Then raise the bank counts in `ios/checks.swift`.
3. Run the checks. The bank then shows up by itself; no screen or maker changes.

A new kind of source or writer is one new case and one new function.
