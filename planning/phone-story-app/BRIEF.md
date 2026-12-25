# Phone story app: research brief (2026-12-25)

A new product, not a port of OTR. No ComfyUI, no server, no cloud, no API keys.
Idea in, finished radio play out, all on the phone. Only a small writing test app
exists (`writer-test/`). The product is not built.

Operator direction, same day: break free of Comfy; make it like the small local
AI apps but with a story workflow; borrow from open source apps that already
download models; if Google's model is already on the phone, do not download
another one.

## Our test phones, and what they change

Read over USB through the Mac on 2026-12-25. Test apps went on both later that day.

| | iPhone 16 Pro | Pixel 8a |
|---|---|---|
| System | iOS 27.3, Developer Mode on | Android 17 (API 37), 7.75 GB memory visible |
| Writer already on the phone | Apple's model, open to apps since iOS 26 | Google's AICore service is installed, but the Pixel 8 family is not on Google's supported list |
| Writer download | none expected | 2.59 GB (Gemma 4 E2B), and memory is tight |

**Recommendation: build for the iPhone first.** It is the phone here where the
"do not download it twice" idea works. The design below stays as the Android plan.

Apple's model, tried on the Mac (macOS 27, M6), not on the phone:

- Two radio scenes, complete with an ending: 161 words in 6.1 s, 180 words in 3.7 s.
  About 250 words were asked for, so it runs short.
- The poisoned-judge murder scene was not refused, using the
  `permissiveContentTransformations` guardrail setting, which works for plain text only.
- Defects to clean up in code: character names changed form, markdown stars, stage
  directions mixed into speech. The mystery told the clues more than it played them.
- Two prompts, one run each. Not a quality verdict, and the phone may use a different
  model version or run slower.

On the iPhone itself (`writer-test/results_iphone16pro.md`): 10 of 10 replies, no
errors, no refusals. Scenes took 5.2 to 9.3 s and ran 143 to 227 words against the 250
asked for. It kept adding stage directions after being told not to, and in both runs of
the "ship has air for two" scene the characters never made the choice.

On the Pixel 8a (`writer-test/results_pixel8a.md`): Gemma 4 E2B wrote all four scenes in
21 to 40 s each. Android closed background apps to fit it. Better mood and talk than
Apple's model, same thin plots. OTR's plan-then-write logic is in `STORY_LOOP.md`; on the
iPhone the five-call version wrote twelve stories with no breakdowns, in under 30 s each.

Limits: Apple's guide says 4,096 tokens per session, input plus output; the iPhone
reported 8,192. One short call per scene either way.
https://developer.apple.com/documentation/foundationmodels
Apple's use rules bar content that promotes violence and state no fiction exemption
or age limit: https://developer.apple.com/apple-intelligence/acceptable-use-requirements-for-the-foundation-models-framework/

Not checked yet: which Kokoro build to use on iOS.

## The design (Android)

| Step | First choice | Backup | Download |
|---|---|---|---|
| Writer | Gemini Nano, when the phone has it | Gemma 4 E2B (LiteRT-LM, Apache-2.0, needs 8 GB RAM) | none, or 2.59 GB |
| Voices | Kokoro 82M through MediaPipe (28 English voices, Apache-2.0) | Phonon 31M (87 MB); Google's ML Kit speech (alpha, 8 voices) | 295 MB |
| Music and effects | Score made by code from mood, key and tempo picked by the writer | Stable Audio 3 Small, 1.2 to 1.7 GB, later | none |
| Pictures | Animated procedural art driven by mood and the sound | Bonsai Image 4B stills, 4.3 GB, 12 GB RAM phones, later | none |
| Movie file | Media3 Transformer, no ffmpeg | | none |

Total model download: about 295 MB on a Nano phone, about 2.9 GB elsewhere.

Order: write, check the script in plain code, unload the writer, voice, mix, draw, export.
One short model call per scene. Save after each scene.

## Base app: fork Google AI Edge Gallery (Android)

- Apache-2.0, Kotlin, active (last push 2026-12-23): https://github.com/google-ai-edge/gallery
- Already has a Gemini Nano (AICore) runtime path, Gemma 4 E2B, Kokoro, resumable
  downloads, and a CustomTask extension point for adding a screen like ours.
  Checked in its source and `model_allowlists/1_0_25.json`.
- It has no picture or music models. Its movie code only trims a clip, so the
  episode assembler is new work. Its iPhone source is not public.
- Fork cleanup: remove Firebase, Google's app ID, debug signing.
- Runner-up: react-native-executorch (MIT, Android and iPhone). Its own table shows
  Gemma 4 E2B at 4.5 tok/s on a Galaxy S26 Ultra CPU
  (https://github.com/software-mansion/react-native-executorch/blob/main/docs/docs/04-benchmarks/imported.json)
  against Google's 46.9 CPU and 52.1 GPU for LiteRT-LM on the same phone
  (https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm). Test setups differ.
- Do not fork: Local Dream (non-commercial), LLM Hub (bars app stores), ChatterUI
  (AGPL), Box (public source lacks its newer features).

## Gemini Nano: what Google allows

- Runs on the device. Prompt API generally available 2026-12-08, `genai-prompt` 1.0.0:
  https://developers.google.com/ml-kit/release-notes
- Listed phones include Pixel 9, 10, 11 and Galaxy S25, S26, Z Fold7/8, Z Flip7/8:
  https://developers.google.com/ml-kit/genai
- Input plus output is typically 4,000 tokens, about 3,000 words. No unlocked bootloaders:
  https://developers.google.com/ml-kit/genai/prompt/android/get-started
- App must be on screen. There is a per-app quota with no published number.
- Policy checks can reject a prompt or a reply.
- **Not for an app aimed at, or likely to be used by, under-18s.** Preview and
  experimental services are barred from production:
  https://developers.google.com/ml-kit/genai-terms
- The terms forbid extracting the model, so the app can only ask it questions.

## Risks

- Story quality on a phone is only lightly tested, and mixed (`STORY_LOOP.md`). In OTR, Gemma 4 E2B int8 is the 8 GB
  NVIDIA writer with published episodes (`apple/WRITERS.md`), but the phone build
  is a different compression.
- Open LiteRT-LM reports of garbled output on phone GPUs (issues 4001 and 2202).
  User reports, not reproduced by us. Short calls plus a script checker are the guard.
- Kokoro is weaker on very short lines, by its author's notes, and has no emotion control:
  https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md
- No published export time was found for the movie step.
- The same character's face across pictures is not proven on a phone.
- iPhone and Android are two separate apps.

## The wait is part of the show

Jeffrey's direction (2026-12-25): the progress screen should wow people, LogBlaster style. While
the AI works, its work log becomes the show.

- Big, loud, live log lines and bars: "Writing act 2", "Captain Ives is recording line 12 of 41".
- Script lines pop up as they are written.
- Every bar and line comes from what the phone is really doing. No fake timers.
- Measured on the iPhone 16 Pro: about 20 to 29 s of writing, then about 95 s of Kokoro voices.
- Built 2026-12-25 in the test app: `Studio.swift` (the work), `StudioView.swift` (the screen),
  `Glass.metal` (the curved glass). Two whole shows on the iPhone 16 Pro took 92 and 94 s to make
  and run about 2 min 33 s. Kokoro stayed at about 1.6 times real time with the screen running,
  the low end of what it did alone. The phone's heat state stayed normal.
- Act one is the writing: the newest line is giant and types itself in. When the script is done,
  the voice booth takes over the screen, and each finished take adds to one waveform of the show.
- The ending stays hidden behind blocks until it is performed.
- Screens reviewed by Gemini Neon and Codex Astra 6.3. Not done from their lists: larger text
  settings inside the drawn screen, and a check on a smaller iPhone.

## Choosing by comparison

Jeffrey's direction (2026-12-25): when there is a choice (voices, art styles, screen looks), make
the same scene both ways and compare. Claude judges quality first and says which is better and
why; Jeffrey has the final say.

## Order of work

1. Writing test on the iPhone with our scene prompts, using a tiny test app around
   Apple's model. If most scripts are poor, change the writer before building.
2. Voice test: 30 short lines across 3 or 4 Kokoro voices.
3. One screen (new iPhone app; a Gallery fork on Android later): idea to playable two-minute show, three characters,
   coded music, one animated picture, captions.
4. Movie export.
5. AI pictures and AI music as optional downloads.
