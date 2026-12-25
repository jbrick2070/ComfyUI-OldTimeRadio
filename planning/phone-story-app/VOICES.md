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
