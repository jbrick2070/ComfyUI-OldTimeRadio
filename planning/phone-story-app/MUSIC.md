# Music and sound effects on the phone (first version, 2026-12-25)

Made entirely in code by `writer-test/ios/Score.swift`. No model, no recordings, no download.

- **Two styles to compare:** Organ (1940s radio organ) and Piano (sparse and noir). "Voices only" is the control.
  The finished show has a switch, so the same performance can be heard all three ways.
- **What it plays:** an opening theme, a sting before each act, a quiet bed at the start and end of an act and under
  the whole ending, and a closing theme. The title picks the key, chords and tune, so a show always gets the same music.
- **Sound effects:** 24 kinds, matched to the script's own `[SOUND: ...]` lines. A sound it cannot make (a scream,
  a sigh) keeps its caption and a short pause.
- **Voices win:** music drops for the whole of every line.

## Measured on "Whispers on the Waves" (iPhone 16 Pro voices, 41 takes)

| | Organ | Piano |
|---|---|---|
| Mixing time on the iPhone | 0.7 s | 0.3 s (other show) |
| Voice above music, typical line | 25 dB | 25 dB |
| Clipped samples | 0 | 0 |
| Longest silence | 2.5 s | 3.2 s |

Speech recognition heard 368 (Organ) and 377 (Piano) of 395 words, against 380 with voices only. It skipped one
11-word sentence in both music versions; played alone, all 11 words were heard in both.

**Not judged yet:** whether it sounds good. That needs Jeffrey's ear. The music research is for finding out if a small
music model beats this.
