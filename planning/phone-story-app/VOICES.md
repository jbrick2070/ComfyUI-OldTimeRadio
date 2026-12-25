# Phone voices: first test (2026-12-25)

The same 41-line ship story (`writer-test/voice_script.json`, 379 words, four speakers), read by
two sets of voices. No download. Listening decides; nothing here is a quality verdict.

| | The iPhone's own voices | Kokoro 82M |
|---|---|---|
| Ran on | iPhone 16 Pro, iOS 27.3 | the PC's RTX 5080, not a phone |
| Length | 140 s | 159 s |
| Time to make | 23 s | 14.5 s |
| Download on the phone | none | needed; build not chosen |
| Voices | 12 natural English ones on this phone, all saved to a file | 28 English |
| Cast | Aaron, Arthur, Daniel, Nicky | bm_george, am_fenrir, am_michael, af_heart |

- All 12 are Apple's small versions. Better ones are a free download in the phone's Settings,
  and only the phone's owner can add them. An app cannot count on them.
- `ios/Voices.swift` gives each character its own voice by gender, tests every voice first, and
  writes one sound file. Run the test app with `voices`.
- The first try hung: Apple's `write` never sent its closing empty buffer. The code now also
  ends a line when Apple reports it finished, or after a time limit.
- Names in capitals are put in normal case before reading, by the script maker for now. The app
  still has to do that itself.
- The recordings are not in this public repo: Apple's terms for sharing them are not checked.
- Word check with a small speech recognizer (whisper-tiny.en): iPhone 365 of 379 words heard as
  written, Kokoro 370. The differences are nearly all sound-alikes ("Wren" as "ren", "frayed" as
  "freight"), and no line is missing. It checks words, not acting.

## Which voices can ship (web research, 2026-12-25; nothing below was run on our phone)

**Apple's voices, sharing:** no permission found to distribute the audio. The macOS 27 licence limits
system voices to personal, non-commercial use; the iOS 27 licence text we could read does not mention
them. Treat them as fine for listening in the app, and get a clear answer before exporting shows with them.

| Option | Licence (code / model) | Download | English voices | Notes |
|---|---|---|---|---|
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) + Kokoro int8 | Apache-2.0 / Apache-2.0 | 132 MB | 28 | GPL espeak removed in 2.0; unknown words not checked |
| [FluidAudio](https://github.com/FluidInference/FluidAudio) + Kokoro CoreML | Apache-2.0 / Apache-2.0 | about 700 MB | 28 | guesses unknown names; its newest path is not validated on a real iPhone |
| FluidAudio + [Phonon 31m](https://huggingface.co/gradium/phonon-31m-en) | Apache-2.0 / Apache-2.0 | about 182 MB | 25 | not heard yet |
| [kokoro-ios](https://github.com/mlalma/kokoro-ios) (MLX) | MIT / Apache-2.0 | 342 MB | not checked | author measured 3.3x real time on an iPhone 13 Pro |

First to try: sherpa-onnx, for its size. FluidAudio is the researcher's pick and the next one if
names come out wrong. Still to check: licences of the word lists and of single voices.

## Line endings (review fix)

Every one of 53 lines ended by Apple's "finished" message, never by the closing empty buffer. The
code now waits a moment after "finished" so late sound is not cut. A reread with a 0.3 s wait gave
the same 139.73 s of audio as the first run, so nothing had been cut before; the wait is now 0.1 s.

## Other languages (iPhone 16 Pro, 2026-12-25)

Run the test app with `foreign`. Apple's writer wrote a four-line scene in each language and the
phone read it, with no download:

| Language | Time to write | Voices on this phone |
|---|---|---|
| Spanish (Spain) | 2.4 s | Mónica |
| French | 1.3 s | Daniel, Thomas, Marie |
| German | 1.1 s | Martin, Anna, Helena |
| Italian | 1.9 s | Alice |
| Brazilian Portuguese | 1.7 s | Luciana |
| Japanese | 0.8 s | Kyoko, O-ren |

- Apple's writer lists 15 languages, counting regional forms once. The phone has voices for more
  than 35, but most have a single voice. Of the ones that can also be written, only English, French,
  German and Mandarin have both a male and a female voice here (Dutch does too, across two accents).
- Kokoro would help: it has male and female voices for Spanish, Italian, Portuguese and Japanese,
  but no German.
- No fluent speaker has checked the writing. The German has an odd line ("room for two seats"), and
  the full story loop's checks have only been used in English.

## Kokoro on the iPhone 16 Pro (2026-12-25)

Jeffrey listened and chose Kokoro ("superior"). It now reads the same 41-line story on the phone, offline.

| | Result |
|---|---|
| Show made | 160 s of audio in 91 to 99 s over three runs, about 1.6 to 1.8 times real time |
| Slowest line | 0.77 of its own length, so a show could start playing while the rest is made |
| Loading | 2.2 s |
| Memory | up to 617 MB |
| Two threads or four | the same speed, so the app uses two |
| Lines silent | none; 366 of 379 words heard as written (PC version 370) |
| Heat reading at the end | normal |

- Files, checked against the official checksums: `kokoro-int8-multi-lang-v1_0.tar.bz2` (132 MB) and
  `sherpa-onnx-v2.0.4-ios-shared-onnxruntime-static.xcframework.zip` (34 MB), both from sherpa-onnx.
  They stay on the Mac, not in this repo. The app needs about 155 MB of the voice files.
- The voice archive still carries espeak data (GPL). We leave it out, and engine 2.x ignores it.
- Without espeak the word list misses everyday words ("that's", "asked", "decisions"). `ios/Pronounce.swift`
  gives Kokoro the sounds itself: word list, then endings, then joined words ("Airshare"), then a guess from
  spelling for names. Over all saved scripts it found sounds for every word; about ten names were guesses.
- It also reads names in capitals as names, so the app no longer has to change their case.
- Apple's AI chip setting ("coreml") crashes with this compressed model. Not pursued.
- Still open: words spelled alike but said differently ("read", "lead"), languages other than English, and
  joining the writer and the voices into one run.
