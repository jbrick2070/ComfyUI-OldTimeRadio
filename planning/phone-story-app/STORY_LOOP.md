# Phone story loop: OTR's logic, new code (2026-12-25)

OTR's `my_story` lane is: understand the idea, plan (treatment), write each act,
write the announcer frame, then judge and repair lines. Source:
`nodes/_otr_my_story.py`, `nodes/_otr_ledger_clean.py`,
`nodes/story_packs/my_story/my_story.json`. The phone keeps that order with the
fewest model calls. Now 5 calls, at most 10, for a three-act show.

| Step | Who | What it does | OTR source |
|---|---|---|---|
| 1. Plan | model, 1 call | title, logline, cast with gender and voice, the secret, a clue, three acts (where, what happens, last moment), the ending as a concrete choice | interpret + treatment, merged |
| 2. Check plan | code | three acts, 2 to 4 unique names, no announcer in the cast, ending present; one retry naming the fault | treatment validator |
| 3. Acts | model, 4 calls: act 1, act 2, act 3, the ending | spoken lines only, `NAME: words`; the app stops the reply at 12, 12, 8 and 7 lines | act pass |
| 4. Clean each act | code | strip brackets, asterisks, headings, labels; fix near-miss names; keep `[SOUND: ...]` rows apart | script prep, act validator |
| 5. Redo | model, once per act, only if it is too short, circles, stutters or someone never speaks | same prompt plus the named fault; after a stutter, a calmer prompt | retry ladder, cut to one |
| 6. Frame | code | announcer open from title and logline, fixed close | frame pass, no call |

Each act call sends the logline, the cast cards, this act's plan, a short list of what
has happened and the last three lines. Act 1 is not told the secret; act 2 is told to leave the final choice alone.
A fresh session per call, so the window never fills.

Dropped: the second rewrite after every pass, the per-line judge, gender call,
summaries, visual brief, receipts, everything for ComfyUI, VRAM, cloud and video.

Plain labelled text, not JSON. Apple's guided output always runs the stricter
content filter, which matters for a murder mystery, and the same text format
works for Gemma on Android.

Known weak spot: code can see a missing speaker, not a clue that makes no sense.
The plan step carries that load by naming the clue and the lie up front.

## First results (2026-12-25)

- **Mac: good.** Four stories, four calls each, no redos. Clues and endings were used.
- **iPhone 16 Pro: not good enough.** Four stories, 26 to 41 s each, 4 to 6 calls.
  Two of the four plans left out a named character (PEARL, WREN), so that person's lines
  were dropped. Acts ran on in circles ("The air is the truth." "The truth is the
  course."), and only the murder reached its planned ending.
- The Mac does not predict the phone. Tune and judge on the phone only.
- Gemma has not been run through this loop. In single calls on the Pixel 8a it wrote
  the most natural dialogue of the phone runs, at 21 to 40 s a scene.

## After the fixes (same day, iPhone only)

Four stories, 23 to 39 s, 4 or 5 calls: `writer-test/results_loop2_iphone16pro.md`.

- **Only the comedy fully reaches its planned ending.** In the murder Holt breaks down but is
  never arrested; in the ship story Wren never takes the controls. (Corrected after review:
  this first said three of four.)
- Everyone named in the idea is in all four casts. THE VOICE still never speaks.
- **The lighthouse is broken.** In act 3 the writer got stuck on "I... I... I..." until it
  hit the length limit, on both tries. The code saw a fault and still returned the story
  with no error.
- The talk is still stiff: people echo each other's last word, and clues are named more
  than used.
- One run per idea, and the writing changes from run to run. Not a success rate.

What changed: the plan gives each act its own PLACE, EVENT and LAST MOMENT lines; code
puts back a forgotten character; acts stop at 14 spoken lines, and the last act loses its
middle, never its ending; circling acts get one redo; act 3 no longer sees the whole play.
Checks for the code: `writer-test/ios/checks.swift`.

The phone and the Mac run different models. Apps can read the name: the iPhone says
"AFM 3 Core", the Mac "AFM 3 Core Advanced". That fits the Mac writing better. Apple updates
the model with iOS, so log the name and iOS version, and rerun these ideas after updates.

## The five-call version (same day)

Twelve stories, three runs of each idea, 19 to 29 s, 5 or 6 calls, none stuck, none marked failed. A strict outside count: 7 fully reach their
planned ending, 4 partly, 1 not (murder 3 of 3, comedy 3 of 3, ship 1, lighthouse 0). Runs A and B
came before two small fixes. Scripts:
`writer-test/results_loop3_iphone16pro.md`.

What was really wrong, found by outside review (agy, then Fable) and checked in the raw replies:

- The writer ignores "8 to 12 lines, then stop" and ran to 50. The longer it ran, the worse it
  got, until it repeated itself. Stopping the reply by line count fixed it: of 67 saved acts cut
  at 12 lines, none is stuck.
- It did write endings, early, and our code kept the rambling tail instead. The ending now has
  its own short call.
- Describing how a person talks ("rapid, fidgety words") set off the stutter. The plan now
  says what each person wants.
- Code removes parrot questions ("A letter?"), and a story still faulty after its redo is
  marked failed.
- An idea typed all in capitals no longer turns every word into a character.

Still weak: the talk is plain and repeats its key words, clues are named more than used, the
secret sometimes slips out before act 3, and the ship story is the shakiest.

Known gap: code takes the first person named in the ending as the one who chooses.

Next: the same loop with Gemma for comparison, or voices.

Reviewed before building by agy (Gemini). Taken: full memory for act 3 (removed after
the first phone run), hide the secret from act 1, fewer redos. Not taken: dropping sound cues, and
a separate payoff rewrite, which is still open.

## Porting the rest of OTR's story logic

Jeffrey asked on 2026-12-25 whether we bring it all over at some point. Plan: yes, the logic, one
story type at a time, as new Swift code. OTR stays the reference; the ComfyUI, VRAM, cloud and
video plumbing stays behind. OTR has six built-in story types plus user-made ones.

| Order | Story type | What the phone needs | Status |
|---|---|---|---|
| 1 | My Story | short loop above | working on the iPhone |
| 2 | Shakespeare | pick a passage by code and perform the author's words exactly. No AI writer needed | next pick |
| 3 | Public domain stories | bundled texts; the writer adapts one scene without inventing | after 2 |
| 4 | Original | the app makes up the idea, then the My Story loop writes it | small step |
| 5 | Sci-fi news, media archive | need the internet for fresh items, or saved ones offline | later |
| 6 | User-made banks | an import screen | later |

- Shakespeare text: Standard Ebooks (CC0), after the Globe edition, since December 27, 2026. The Folger editions carry
  noncommercial terms, so they stay in Old Time Radio on the computer.
- Bring over early: gender and voice matching the source, and the author's text kept as written.
- Prove each one on the phone before starting the next. The Mac did not predict the phone.

## Pictures: experiments to try

Real AI video on the phone is unproven for us. Ideas asked for on 2026-12-25, none built yet:

- **Wobbly sketch:** two to four rough drawings of each picture, flipped so the lines wobble.
- **Paper cutout:** flat characters slide around and their mouths flap in time with the voices.
- **Pixel art:** small code-drawn scenes with weather, flicker and captions.
- **Dreamy AI clips:** an AnimateDiff-type model, if one can really run on the phone.

The wide search is in `VISUALS_RESEARCH_PROMPT.md`.
