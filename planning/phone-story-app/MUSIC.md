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
