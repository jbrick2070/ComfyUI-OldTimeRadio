# The bench for small AIs

Every model gets the same finished show from the story engine: its script, cast, cue ledger, voices and paintings. Each runs alone in a fresh app, so its
time and memory are its own. What it made is kept beside its numbers in `score.json`.

- **Mac:** `ORT=<onnxruntime.xcframework> build.sh <folder>`, then `bench.sh <folder>/bench <show folder> <models folder> <results folder> <round or all>`.
- **iPhone:** copy the models to `Documents/bench/models`, then launch the bench build with `bench <contender> "<start of a show's title>"`.
- **A new model:** add one `Contender` to `../ios/Bench.swift` and its name to `Bench.all`. Beat the plain code in the same round, or leave it out of the app.
- The store build has none of this in it.

## Results, December 26, 2026

One contender at a time, iPhone 16 Pro ("The Last Train", 53 s) and Mac mini ("Hand-Colored Shadows", 172 s). Memory is the app's peak.

| Round | Contender | Size | iPhone | Mac | iPhone memory | License | Verdict |
|---|---|---|---|---|---|---|---|
| mouths | Loudness (plain code) | 0 | 32 ms a show | 42 ms | 139 MB | ours | The jaw flaps; lips never close on an M or round on an O |
| mouths | **LipSync-2D INT8** | 3.8 MB | 88 ms a show | 182 ms | 188 MB | Apache-2.0 | **In the app.** Rounder in lines full of O (0.43 against 0), lips shut more in lines full of M, B and P (0.21 against -0.19) |
| mouths | LipSync-2D FP16 | 6.9 MB | not run | 332 ms | - | Apache-2.0 | Same mouths, twice the size |
| rooms | Flat zoom (plain code) | 0 | not run | 0 | - | ours | Used now |
| rooms | **Depth Anything V2 Small** | 19 MB | 32 ms a room, 4 s to open | 18 ms | 196 MB | Apache-2.0 | Very good depth; walls and floor move apart. **In the app**, in wide shots |
| ink | Informative Drawings | 17 MB | 1.0 s a picture | 0.5 s | 402 MB | not stated with this copy | Lovely pen drawings, a whole new look. Needs its license cleared first |
| sharpen | Smooth resize (plain code) | 0 | not run | 6 ms | - | ours | Good enough |
| sharpen | Real-ESRGAN x4v3 | 4.9 MB | 6.2 s a picture | 3.0 s | 174 MB | BSD-3-Clause | Crisper hair and edges, but skin turns to plastic. Not worth the wait |
| painters | Mini Pixel Art | 17 MB | not run | 1.0 s for four | - | MIT | Already in the app |
| painters | NanoDiffuser | see Models.swift | not run | 5.6 s for four | - | OpenRAIL++-M | Already in the app |
| director | Plain rules | 0 | - | 0 | - | ours | Stands in when there is no writing model |
| director | **Apple Foundation Model, by scene** | part of iOS | 6.9 s for 50 shots | 0.8 to 3.3 s a show | not measured | part of iOS | **In the app.** Picks the light, the turn and one effect for each scene, and finds real moments: the wish, the whistle, the snake |
| director | The same, by shot | part of iOS | not run | 3.4 to 5.5 s a show | - | part of iOS | The light jumps about. By scene is calmer |
| poster | **Apple Foundation Model** | part of iOS | works, not timed | 1.2 to 3.5 s | not measured | part of iOS | **In the app.** Picks who, where and the light, and writes the line. The app draws it |
| effects | DyNCA-S flames, smoke, sea | 0.1 MB each | not run | 6 ms a picture | - | weights unclear, training code CC BY-NC-SA | Smoke and sea are lovely, flames look like ink. Test only until the license is clear |

The two mouth scores compare lines with each other and run from -1 to 1, where 0 is a guess. One 39-line show is a small sample, so watch the films too.
