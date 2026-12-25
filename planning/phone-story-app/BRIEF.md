# Phone story app: research brief (2026-12-25)

A new product, not a port of OTR. No ComfyUI, no server, no cloud, no API keys.
Idea in, finished radio play out, all on the phone. Nothing is built and nothing
has been measured on a phone of ours.

Operator direction, same day: break free of Comfy; make it like the small local
AI apps but with a story workflow; borrow from open source apps that already
download models; if Google's model is already on the phone, do not download
another one.

## The design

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

- Story quality on a phone is untested. In OTR, Gemma 4 E2B int8 is the 8 GB
  NVIDIA writer with published episodes (`apple/WRITERS.md`), but the phone build
  is a different compression.
- Open LiteRT-LM reports of garbled output on phone GPUs (issues 4001 and 2202).
  User reports, not reproduced by us. Short calls plus a script checker are the guard.
- Kokoro is weaker on very short lines, by its author's notes, and has no emotion control:
  https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md
- No published export time was found for the movie step.
- The same character's face across pictures is not proven on a phone.
- iPhone would be a second app. Apple's built-in model is the no-download route there.

## Order of work

1. Writing test on the real phone in the stock Gallery app, with our scene prompts.
   No code. If most scripts are poor, change the writer before building.
2. Voice test: 30 short lines across 3 or 4 Kokoro voices.
3. Fork, one new screen: idea to playable two-minute show, three characters,
   coded music, one animated picture, captions.
4. Movie export.
5. AI pictures and AI music as optional downloads.
