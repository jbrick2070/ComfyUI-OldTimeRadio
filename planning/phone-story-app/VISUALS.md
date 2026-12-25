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
- **First AI test, if wanted:** SDXS redraws, for the wobbly-cartoon look. Measure memory, heat and speed.
- **No-download path:** code-drawn art with wobble; one bundled picture with depth moves is next cheapest.
- **Not searched yet:** small GANs, neural cellular automata, pixel-art and sprite models. The wide search
  is in `VISUALS_RESEARCH_PROMPT.md`.
