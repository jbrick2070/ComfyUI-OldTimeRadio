# Phone app architecture: upstream first (2026-12-25)

Same shape as Old Time Radio. Everything flows one way, and every arrow is a plain value:

    Bank (data) -> Source (gets material) -> Writer (makes a script) -> Script (the one record) -> makers

| Old Time Radio | Phone app |
|---|---|
| `nodes/story_packs/banks.json` row | a row in `writer-test/banks/banks.json` |
| fetchers, `_otr_source_payload.py` | `Bank.Source` and `Material` in `ios/Banks.swift` |
| story pack prompts (JSON) | `banks/<id>/rules.json` |
| `default_story_pipeline`, `_otr_lane_specs.py` | `Bank.Writer` and `WriterRoom` in `ios/Writers.swift` |
| the ledger | `Script` in `ios/Script.swift`, saved with each finished show |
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

Next, not built: science news (needs the internet, so it comes last) and banks people add themselves.

## Why no AI rewrites the classics

Tried on 2026-12-25 with Apple's model, one scene at a time. It squeezed the author into notes ("paw in pocket, eyes on
object"), gave narration to the wrong people and skipped whole scenes. The texts never change, so each is cut once, on a
computer, in `banks/classics/radio/<id>.txt`. The generator refuses a script with a word the author did not write there, in
that order.

## Writers work in steps

A writer first says what its steps are, then hands over the header (everything but the lines), then each scene once it is
final. Voices start on scene 1 while scene 3 is still being written. The live screen draws whatever steps it is told about,
so a new writer needs no new screen. A step can be sealed, which hides the ending from people watching.

## What each maker takes

- Radio drama, and later radio with video: any bank.
- Just audio: the listener's own words, or a classic read as written.
- Pictures: the listener's own words, or a person or place from a show on the shelf. The writer can add detail.

Voices read cast and rows. Music reads the hint and places. Pictures read look, picture and object. Video will read all of
it plus the timings, which stay in the recording's cue list because only the voices know them.

## Adding a bank

1. Add a row to `banks.json` naming a source and a writer that exist.
2. Put its data in `banks/<id>/`: `rules.json` if its writer uses the AI, and `ideas`, `deck`, `stories` or `plays.json`.
3. Run the checks. The bank then shows up by itself; no screen or maker changes.

A new kind of source or writer is one new case and one new function.
