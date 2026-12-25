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
