# Tried models: one running table

One row per model, machine and setting, stating current truth. Edit a row when it is measured again; no change log. Details and samples are in the dated file named in the last column.

"GPU" is peak extra memory. A desktop timing is not a phone test.

## Video

| Model or add-on | Machine | Size and frames | Time | GPU | Verdict | Measured |
|---|---|---|---|---|---|---|
| MiniMax H3 fl2va pruned int8, 20 steps, no turbo | 5080 | 832x480, 56 frames at 24 fps (2.3 s) | 88 s (warm) | about 15.6 GB total in use | baseline | 2026-12-28 |
| Same plus ForecastCache (defaults) | 5080 | same | 64 s (warm) | same | use | 2026-12-28 |
| Same plus DopeRef LoRA (no ForecastCache) | 5080, card shared with Folding@home | same | 110 s, against 113 s without it | about 15.5 GB total in use | skip: no visible gain; not compared with Ref2VA | 2027-01-01 |

## Upscalers (one still, 832x480 to 1664x960)

| Model | Machine | Time | GPU | Verdict | Measured |
|---|---|---|---|---|---|
| Kandinsky ImageSR 2.0 int8, creativity 2 | 5080 | 2 s warm | about 8 GB | use for illustrated stills | 2026-12-28 |
| SeedVR2 3B int8 | 5080 | 2 s warm | about 4.5 GB | skip for illustrated style | 2026-12-28 |
| RAVU 2x, radius 3 | 5080 | 1 s | none measurable | maybe (lands half a pixel off) | 2026-12-28 |

## Video upscalers (56 frames, 832x480 to 1664x960)

| Model | Machine | Time | GPU | Verdict | Measured |
|---|---|---|---|---|---|
| RelayVSR 2x int8 | 5080, card shared with Folding@home | 15.6 s including loading | not isolated | skip (Jeffrey's call): sharp and steady, but adds contrast and dark lines | 2027-01-01 |

## Pictures (1472x832, engraving style)

| Model | Machine | Time | GPU | Verdict | Measured |
|---|---|---|---|---|---|
| MOSS 4-step int8 (today's picture model) | 5080, card shared with Folding@home | 4.6 s warm | not isolated | baseline | 2027-01-01 |
| Kromoss int8, 8 steps, LoRA 0.70, CFG 1.75 | same | 11.2 s warm | not isolated | skip: gibberish captions | 2027-01-01 |
| Kromoss int8, 8 steps, LoRA 1.0, CFG 1 | same | 6.9 s warm | not isolated | skip: gibberish captions, weaker faces | 2027-01-01 |

## Picture restorers (368x208 damaged engraving stills)

| Model | Machine | Time | GPU | Verdict | Measured |
|---|---|---|---|---|---|
| Ideogram 4.6 int8 + Restore LoRA, 12 steps, to 1472x832 | 5080 | 19.1 to 19.4 s warm | 15.4 GB peak, total card | skip for OTR: loses the pen strokes, shifts the picture; photos untested; non-commercial | 2027-01-01 |
| same, to 2720x1536 | 5080 | 91.4 s | 15.6 GB peak, total card | same | 2027-01-01 |
| Ideogram 4.6 int8 without the LoRA, to 1472x832 | 5080 | 21.0 s | 15.5 GB peak, total card | keeps blotches and damage | 2027-01-01 |

## Voices ("speed" is seconds of speech per second of work, English)

| Model | Machine | File size | Speed | Languages of 8 | Verdict | Measured |
|---|---|---|---|---|---|---|
| Kokoro (today's voice) | 5080 laptop CPU | 0.33 GB | 8.0x | 8 | baseline | 2026-12-28 |
| KittenTTS 2 Mini int8 | 5080 laptop CPU | 83 MB | 7.5x | 6 | phone trial, English only | 2026-12-28 |
| KittenTTS 2 Mini int4 | 5080 laptop CPU | 48 MB | 5.4x | 6 | int8 is better | 2026-12-28 |
| Pokka 1.0 | 5080 laptop CPU | about 0.5 GB | 5.6x | 8 | use on desktop | 2026-12-28 |
| Pokka 1.0 | Mac mini graphics | about 0.5 GB | 15x | English only timed | use | 2026-12-28 |
| Pokka 1.0 | Mac mini CPU | about 0.5 GB | 8.5x | English only timed | use | 2026-12-28 |
| MOSS-TTS-Nano, cloned voice | 5080 laptop CPU | 0.73 GB | 2.5x | 8 | Jeffrey's ear: sounds best, though close (Apache-2.0) | 2026-12-28 |

## Looked at, not run

| Model | Why |
|---|---|
| CrispVAE | needs a third-party node pack |
| h3-ncnn-vulkan | 128 GB download and an unverified program |
| Reverb-TTS | non-commercial license |
| EverWorld-Omni | too big for 16 GB without offload |
| TBDub | no ComfyUI node |
| Relic-Y2K 20B | 40.7 GB official download, and it needs the author's own code |
| SenseNova-Realita | 21 GB, over the day's limit alongside other tests |
| VoXtream3 | needs extra software |
| Steppe-H3-Video | needs a third-party node pack |
