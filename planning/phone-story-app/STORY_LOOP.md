# Phone story loop: OTR's logic, new code (2026-12-25)

OTR's `my_story` lane is: understand the idea, plan (treatment), write each act,
write the announcer frame, then judge and repair lines. Source:
`nodes/_otr_my_story.py`, `nodes/_otr_ledger_clean.py`,
`nodes/story_packs/my_story/my_story.json`. The phone keeps that order with the
fewest model calls. Target: 4 calls, at most 8, for a three-act show.

| Step | Who | What it does | OTR source |
|---|---|---|---|
| 1. Plan | model, 1 call | title, logline, cast with gender and voice, the secret, three acts (where, what changes, where it ends), the ending as a concrete choice | interpret + treatment, merged |
| 2. Check plan | code | three acts, 2 to 4 unique names, no announcer in the cast, ending present; one retry naming the fault | treatment validator |
| 3. Acts 1 to 3 | model, 1 call each | spoken lines only, `NAME: words` | act pass |
| 4. Clean each act | code | strip brackets, asterisks, headings, labels; fix near-miss names; keep `[SOUND: ...]` rows apart | script prep, act validator |
| 5. Redo | model, once per act, only if it is too short or someone never speaks | same prompt plus the named fault | retry ladder, cut to one |
| 6. Frame | code | announcer open from title and logline, fixed close | frame pass, no call |

Each act call sends the logline, the cast cards, this act's plan and the whole play
so far. Act 1 is not told the secret; act 2 is told to leave the final choice alone.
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

Fixes to try next, in order: refuse a plan that is missing a person the idea names; stop
an act at 14 lines; send act 3 a short list of facts in place of every earlier line, to
stop the echo; then the same loop with Gemma.

Reviewed before building by agy (Gemini). Taken: full memory for act 3 (now suspect on
the phone), hide the secret from act 1, fewer redos. Not taken: dropping sound cues, and
a separate payoff rewrite, which is still open.
