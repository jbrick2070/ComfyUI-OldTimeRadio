# Music and sound effects on the phone (first version, 2026-12-25)

Made entirely in code by `writer-test/ios/Score.swift`. No model, no recordings, no download.

- **Two styles to compare:** Organ (1940s radio organ) and Piano (sparse and noir). "Voices only" is the control.
  The finished show has a switch, so the same performance can be heard all three ways.
- **What it plays:** an opening theme, a sting before each act, a quiet bed at the start and end of an act and under
  the whole ending, and a closing theme. The title picks the key, chords and tune, so a show always gets the same music.
- **Sound effects:** 24 kinds, matched to the script's own `[SOUND: ...]` lines. A sound it cannot make (a scream,
  a sigh) keeps its caption and a short pause.
- **Voices win:** music drops for the whole of every line.

## Measured on "Whispers on the Coast" (iPhone 16 Pro voices, 36 takes, 177 s)

| | Organ | Piano |
|---|---|---|
| Mixing time on the iPhone | 0.7 s | 0.4 s |
| Voice above music and effects, typical line | 22 dB | 22 dB |
| Clipped samples | 0 | 0 |
| Longest silence | 3.2 s | 3.2 s |
| Words heard by speech recognition (voices only: 332 of 350) | 338 | 340 |

The writer called for six sounds and all six were made: a creak, waves twice, wind three times. It skipped sounds
until each act's request asked for one. After several shows in a row the phone reached "hot" and still finished in
82 to 106 seconds.

**Not judged yet:** whether it sounds good. That needs Jeffrey's ear. The music research is for finding out if a small
music model beats this.

## What the music deep dive changed (2026-12-25)

Jeffrey's report: https://docs.google.com/document/d/1XNMNfuC1-DfdmLQJVWE-k9p-pEpsHWwTFMS1SFCTkrY/edit

**Its main answer: keep making the music in code.** Same code on both phones, exact timing, one tune that returns all
show, no download. AI music is an optional extra on the iPhone. Nothing in the report was run on our two phones.

### Free improvements to try, in this order

1. **One four-note tune for the whole show**, recast by act: bright at the start, slow and low in the middle, changed
   at the end. The title picks it today; the writer could pick mood, speed and tension.
2. **Room sound under every scene** (night, rain, a hum), and a little shared echo on voices and effects, so the
   voices stop sounding pasted in.
3. **More silence.** Keep most lines bare, and go fully quiet just before a confession.
4. **A character's own voice as the eerie background:** stretch one spoken vowel about 12 times.
   Signalsmith Stretch, MIT.
5. **Theremin and tape loops** as a third style.
6. **Phone speakers:** add overtones to the low organ notes, because a phone cannot play deep bass, and set every
   show to one loudness (the report says -16 LUFS). **Measured: our shows are at -23.9, about 8 dB too quiet**, with
   peaks at -2.4, so this needs a limiter and not only more volume. Do this one first.

### Checked at the source

| Find | What is true |
|---|---|
| Mutable Instruments synths (Plaits, Rings, Clouds, Beads) | MIT for the STM32 modules, GPL for the AVR ones. Beads is there and its code says MIT. The name is a trademark, so never use it in the app. |
| Signalsmith Stretch, TinySoundFont, rFXGen, ymfm, libebur128, RustySynth | All exist and all allow a paid app (MIT, MIT, zlib, BSD, MIT, MIT). |
| VCSL instrument recordings | CC0. **The report is wrong that it has a toy piano and a celesta.** It has pipe organ (about 45 MB per volume level as WAV), harpsichords, kalimbas, harmonicas, wine glasses, glockenspiel and upright pianos. |
| Magenta RealTime 2 on iPhone | Real: ten minutes at 1.03 times real time on an iPhone 15 Pro Max, CC-BY 4.0, about 520 MB of the 817 MB repository. **The report leaves out that a style description has to be prepared on a Mac first**, so the app could only offer styles we ship. Its author calls that part experimental and ships one test style. Not tried on an iPhone 16 Pro. |
| TinyAudio (small AI for sound effects) | Code and weights say MIT. The official phone-style files total about 353 MB; the 129 MB version is someone else's, fixed at 2 second clips. Trained partly on YouTube sound, which is a risk for a paid app. No phone test. |
| Stable Audio Open Small for Core AI | 1,060 MB, free under $1M a year. Its card says 12 s of sound in about 1 s on an iPhone 17 Pro and also says the iPhone speed is still pending; the report found another developer who measured 9.2 s. |
| TunesFormer (AI that writes tunes) | MIT. 356 MB as published, last updated in 2024, would need converting for a phone. |

Not checked: the report's paper results, the sound libraries' terms (Sonniss, Kenney, Freesound), and Orpheus's
411 MB conversion.

### The one AI worth a test

Magenta RealTime 2 on the iPhone, against the improved code music. It needs a download of about 520 MB, so ask first,
and a few styles prepared on the Mac. The Pixel 8a has no known way to run it at speed.
