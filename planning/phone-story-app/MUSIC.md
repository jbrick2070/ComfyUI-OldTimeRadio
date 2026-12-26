# Music and sound effects on the phone

## Where it stands now (2026-12-25)

**The AI band is in the app and follows the story.** Everything it needs is inside the app, so a user sets up nothing. The app is about 720 MB.

- **Seven old-radio styles**, picked from the story idea by its words (a murder gets noir jazz, a diner comedy gets big band). The finished
  show has a menu to change the music; the new music takes about 80 s to make.
- **One tune per show.** It opens the show, starts each act and returns at the end. The model is given the actual notes.
- **Moods:** each style has a main, calm, tense and closing version. Each act builds up and ends on a scare chord right after its last word.
- **Mix:** 48 kHz stereo at -16 LUFS. If the band cannot play, the code organ steps in.
- **Voices:** the small Kokoro file (int8) made voices duller between 1,200 and 4,000 Hz and added a whine at 4,800 and 9,600 Hz. The app now
  uses the full model stored in half the space (163 MB, was 114), made by `writer-test/voice_model/make_half.py`. The whine is filtered out.
- **Code:** `Band.swift` (what the band plays), `Magenta.swift` (the player), `Score.swift` (the mix), `Sound.swift` (voice cleanup).
  `music_styles/bake_moods.py` makes `band.bin`, the 227 KB file with the styles, moods and notes.

| Shows made on the iPhone 16 Pro | Time to make | Show length | Words heard |
|---|---|---|---|
| Whispers on the Coast, mystery strings (longer music) | 158 s | 194 s | 326 of 363, checked in long pieces |
| The Last Sip, noir jazz | 132 s | 169 s | 334 of 342 |
| Airbound, changed to quiet piano | 157 s | 169 s | 270 of 287 |
| The Last Steak, big band | 143 s | 170 s | 296 of 313 |
| The Last Sip again, phone already hot | 187 s | 188 s | not checked |
| Whispers of the Beacon, after 5 minutes of cooling | 132 s | 182 s | not checked |

Before the band a show took 86 to 91 s. The voices and the band slow each other down, and the phone reports serious heat (2 on a scale of 0 to 3)
in every run. Cooling first helps: 132 s, against 187 s on a hot phone.

**Known weak spots:** the noir scare chord is sometimes no louder than the music before it, and the theater organ drifts off key more than the
others (measured on Mac-made shows). An ending longer than about 23 s plays its last part without music. The Pixel 8a still has only the code music.

**Next idea:** start playing the show while the later music is still being made.

Everything below is the history of how it got here.

## The first version: music made in code

Made entirely in code by `writer-test/ios/Score.swift`. No model, no recordings, no download.

- **Two styles to compare:** Organ (1940s radio organ) and Piano (sparse and noir). "Voices only" is the control.
  The finished show has a switch, so the same performance can be heard all three ways.
- **One tune:** every show has its own four notes, picked by the title. They open the show, start each act (bright, then
  low and slow, then with a wrong last note), show up quietly under the talk, and come back happy at the end.
- **Room sound:** each act gets the quiet sound of its place from the plan: sea, rain, wind, night, city, a machine hum
  or a plain room (`Rooms.swift`).
- **Loudness:** every show, "Voices only" too, is set to -19 LUFS with the peaks held under -1.5 dB (`Loudness.swift`).
- **Sound effects:** 24 kinds, matched to the script's own `[SOUND: ...]` lines. A sound it cannot make (a scream,
  a sigh) keeps its caption and a short pause.
- **Voices win:** music drops for the whole of every line.

## Measured on "Whispers from the Beacon" (iPhone 16 Pro voices, 36 takes, 174 s)

| | Organ | Piano |
|---|---|---|
| Mixing time on the iPhone | 0.8 s | 0.5 s |
| Loudness (it was about -24) | -19.1 LUFS | -19.1 LUFS |
| Voice above everything else, typical line (it was 22) | 20 dB | 20 dB |
| Clipped samples | 0 | 0 |
| Longest silence (it was 3.2 s) | 1.7 s | 1.7 s |
| Words heard by speech recognition (voices only: 327 of 354) | 349 | 344 |

Three shows made on the iPhone with this music: no silent lines, every sound effect made, each ready in 86 to 91 s.
The lowest line is 8 dB above the background, where a long effect such as waves is still fading under it.

**Not judged yet:** whether it sounds good. That needs Jeffrey's ear.

## What the music deep dive changed (2026-12-25)

Jeffrey's report: https://docs.google.com/document/d/1XNMNfuC1-DfdmLQJVWE-k9p-pEpsHWwTFMS1SFCTkrY/edit

**Its main answer: keep making the music in code.** Same code on both phones, exact timing, one tune that returns all
show, no download. AI music is an optional extra on the iPhone. Nothing in the report was run on our two phones.

### Free improvements to try, in this order

1. **Done: one four-note tune for the whole show.** Still to try: the writer picking mood, speed and tension.
2. **Done: room sound under every scene.** Still to try: a little shared echo on voices and effects.
3. **More silence.** Keep most lines bare, and go fully quiet just before a confession.
4. **A character's own voice as the eerie background:** stretch one spoken vowel about 12 times.
   Signalsmith Stretch, MIT.
5. **Theremin and tape loops** as a third style.
6. **Done: one loudness.** The goal of -16 LUFS is for stereo; one channel, like ours, reads 3 lower, so the target is
   -19 and shows had been about 5 dB too quiet. Still to try: overtones on low notes, because a phone cannot play
   deep bass.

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

## The AI music test (2026-12-25)

[Magenta RealTime 2 small](https://huggingface.co/mattmireles/magenta-realtime-2-iphone) ran on our iPhone 16 Pro, fully on the
phone. Code: `writer-test/ios/Magenta.swift`, started with `magenta <style> <seconds>`. It is a test, not part of the app's shows yet.

| Measured on the iPhone 16 Pro | Result |
|---|---|
| Download used | about 525 MB (four parts and one style) |
| First load / later load | 10.5 s / 0.1 s |
| 60 s of music | 29 s |
| 176 s of music, enough for a whole show | 85 s; first sound after 0.5 s |
| Memory, music alone | 613 MB at most |
| Heat | 0, then 1 near the end of the long run |
| Bad samples | none |

**In the same show** ("Whispers from the Beacon", same voices, places, effects and dips, one take each). Words heard come from a
speech-to-text check, out of 354.

| Music | Extra download | Time to make it | Words heard | Voice above background, typical |
|---|---|---|---|---|
| Organ (code) | none | 0.8 s with the mix | 349 | 20 dB |
| Piano (code) | none | 0.5 s with the mix | 344 | 20 dB |
| Magenta, made on the iPhone | 525 MB | 85 s | 340 | 18 dB |
| Magenta, a second take made on the Mac | 525 MB | 42 s | 344 | 18 dB |

- It is real music: a steady beat, a key and chord changes. We judged that by measurement, not by ear.
- **In this first test, only one style:** "smooth electronic", the one that ships with the phone copy. It suits a modern show more than a
  1940s one. Other styles are made ahead of time on a Mac, and need about 1.7 GB of Google's files there. Each finished style is 1 KB in the app.
- It does not know the story. It has no returning tune and no scare chord at a turn, and it does not end; we fade it out.
- Making the music would about double the wait for a show (now 86 to 91 s) unless it plays as it is made. Running it next to the
  writer and voices has not been tried.
- The very first starting value is not in the phone copy, so this test started from zeros. Fixed below.
- Its raw sound can go past full volume (peaks up to 1.7), so it has to be turned down before saving. The show mix does this.
- License: weights CC-BY 4.0, so the app must credit them.

## Old-radio styles (2026-12-25)

Jeffrey listened and said the AI is far above the code organ, but the samples sounded low-res. Part of that was our mix: it squeezed the
AI's 48 kHz stereo down to 24 kHz and one channel. A full-quality trial mix keeps it whole. The voices are still 24 kHz, which is what Kokoro makes.

**His rule:** nothing a user would have to set up. Styles pass: each is made once on a Mac and is a 1 KB file inside the app.

- Seven are made: theater organ, mystery strings, noir jazz, swing, adventure brass, theremin and piano. Files and words are in
  `writer-test/music_styles/`. Remaking the developer's own style gave the same numbers to within 0.000002, so the maker works.
- Same show, full quality, words heard out of 354: mystery strings 349, noir 346, organ 345 (made on the iPhone).
- The organ run on the iPhone: 176 s of music in 96 s, 615 MB, heat 2 right after a build and a fresh load. Watch heat.
- Fixed: a loud click in the first 0.04 s of some takes. The player now makes a fifth of a second extra and never plays it.
- `start.bin` is the model's true starting value, taken from Google's file.

**What was still to solve then** (1, 2, 3 and 5 are done, see the top)
1. The 525 MB model has to come inside the app or fetch itself on first open, with no steps for the user.
2. Play the show while music is still being made, or make it alongside the voices; neither has been tried.
3. The app's own mixer is still 24 kHz and one channel.
4. No proven way to run it on the Pixel 8a. The code music stays as the fallback there.
5. Steering it by story: a tune that returns, a scare at a turn. The model accepts notes as well as words, so this looks possible; untested.
