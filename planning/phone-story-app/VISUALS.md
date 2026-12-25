# Pictures on the phone: first search (2026-12-25)

Web research only. Nothing here has been downloaded or run on our phones. Speeds are other people's.

| Option | Download | iPhone proof | Catch |
|---|---|---|---|
| [SDXS-512](https://huggingface.co/IDKiro/sdxs-512-dreamshaper) stills, redrawn 3 to 6 times | about 1.1 GB ([Core ML copy](https://huggingface.co/languel/genereticore-sdxs-coreml)) | one [unreviewed report](https://github.com/tetherto/qvac-ext-stable-diffusion.cpp/pull/66): 0.1 s a picture, iPhone 16 | may change too much between redraws |
| [MobileI2V](https://github.com/hustvl/MobileI2V), picture to video | 1.07 GB plus other parts | [authors](https://arxiv.org/html/2511.21475): 17 frames in 2.24 s on a 16 Pro class phone | we would have to convert it ourselves; memory not stated |
| [AnimateDiff-Lightning](https://huggingface.co/ByteDance/AnimateDiff-Lightning) | 0.91 GB plus an SD 1.5 model | none found | unproven on iPhone |
| [Depth Anything V2 Small](https://huggingface.co/apple/coreml-depth-anything-v2-small), 3D-like camera moves on a still | 50 MB | Apple: 34 ms on iPhone 15 Pro Max | needs a picture first |
| Apple frame interpolation | none, built in | no timing found | smooths motion, does not invent it |

- **Not usable now:** SnapGen-V makes 5 s clips in 4.1 s on an iPhone 16 Pro Max, but no files were found.
  Draw Things' engine is GPL-3.0. Apple's ImageCreator is deprecated in iOS 27.

## The deep dive changed the plan (2026-12-25)

Source: [Offline Mobile Radio-Drama Visuals](https://docs.google.com/document/d/184hRdUCsb0BYiI7DYNPiVeeAP3QJjgsPnSjwfogcNzk/edit),
Jeffrey's research report. "Checked" below means we opened the model's own page. Nothing has run on our phones.

**Main idea:** do not make video. Make a few pictures or puppets, then move them live in code, in time with
the voices. It starts at once, stays cooler, and characters keep their looks. The report found AI video far too
slow for the Pixel 8a: about 20 minutes for a one-second clip on a Pixel 8 Pro, which has the same chip.

| Try | What it is | Download | Checked? |
|---|---|---|---|
| 1. Puppet and comic-panel theater | paper-cutout or shadow figures, mouths flap with the voice, camera cuts and shakes, all code | none, or 30 to 60 MB of old public-domain art | not needed for the code-only version |
| 2. [Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) pixel art | draws 32x32 characters and props with clear backgrounds from words | report: about 144 MB with its text reader | yes: real, 0.48 s a sprite on a computer GPU. No phone timing |
| 3. Dream morphs: [RIFE 4.25 Lite](https://huggingface.co/litert-community/RIFE-4.25-Lite) melts one still into the next | closest to sloppy AnimateDiff | 24 MB, plus a way to make stills | yes: real, MIT |
| 4. Painted stills: [DreamShaper 8 LCM](https://huggingface.co/darkmaniac7/TokForge-DreamShaper-8-LCM-CoreML-6bit) with depth moves | storybook pictures in 4 steps | about 0.95 GB plus 50 MB for depth | yes: files exist; speed on our iPhone unknown |
| 5. [Three-Live](https://github.com/google/three-live) toy sets | the writer AI describes a tiny 3D room and the phone builds it | tiny code library | yes: real, Apache 2.0, very new |

**Corrections to the report**
- Solstice's drawing model is Apache 2.0, but its small text reader is under Google's
  [Gemma terms](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b-fp8), not Apache. The "100% clear" label is wrong.
- Its picture-making times for our two phones are marked as guesses in the report itself.

**Good free ideas to borrow:** hold strong poses instead of moving all the time; wobble the ink lines at 8 frames a
second; light the speaker and dim the others; shake the screen on a shout; frame the show inside an old radio or TV;
render live and only save a video when someone shares.

**A/B order:** (A) code-only shadow puppets against (B) Solstice pixel actors on the same stage and the same show.
B needs a download, so ask first. Then dream morphs, if the sloppy look is still wanted.
