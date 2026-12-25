# Deep research prompt: every way to make pictures move on a phone

Paste everything below the line into a deep research tool.

---

I'm building a phone app that makes short radio-drama-style shows, fully offline. The phone writes the story, reads it aloud with several character voices, and then needs something to WATCH. Find every visual approach that could work, including ones I haven't thought of.

**What I have**
- Test phones: iPhone 16 Pro (A18 Pro, 8 GB of memory, iOS 27) and Pixel 8a (Tensor G3, 8 GB). Everything must run on the phone itself, with no cloud.
- For each show: a script of about 40 lines, who says each line, exact timing for every line, sound cues, the place, the mood and a short plan of the plot. Shows run 2 to 3 minutes.
- About 600 MB of memory is used by voices, but pictures can be made before or after the voices, not only at the same time.

**What I want**
- Fun, strange, handmade or dreamlike beats realistic. Sloppy is fine if it has charm. I love AnimateDiff-type weirdness, early computer art, pixel art, demoscene, old cartoons, puppet shows and radio-era graphics.
- A new-looking show each time, not the same template.
- Ideally a 2 to 3 minute show is ready in under 10 minutes, without overheating the phone. Tell me about great ideas that miss this too.

**Look at all of these, then go past them**
1. Tiny video generators: AnimateDiff-type, distilled, pruned, few-step, very low resolution, looping, or image-to-video.
2. Fast still-image models, and tricks that make stills move: redrawing with small changes, morphing between pictures, depth and parallax, frame interpolation, warping, cutouts, lip flap.
3. Small experimental or forgotten models: small GANs, VQ models, pixel-art and sprite models, sketch and stroke models, vector and SVG generators, neural cellular automata, tiny diffusion models under 500 MB, style transfer, audio-reactive models, implicit neural art.
4. A language model as the artist: writing SVG, canvas code, shaders, pixel grids, ASCII, stage directions or puppet rigs that the phone then draws.
5. Pure code art: shaders, particles, fractals, silhouettes, shadow puppets, paper cutouts, kinetic type, comic panels, oscilloscope and vector-display looks, simple 3D sets.
6. What the phone already has: Apple and Google built-in image, depth, segmentation, face, body, 3D and animation features that an outside app may use. Say if a feature is limited to certain apps, styles or phones.
7. Public-domain and openly licensed art, film, sprites and 3D models that could be bundled and remixed.
8. Mixtures of the above, such as one AI picture per scene with code-drawn motion on top.

**Find my blind spots**
- What approach would an animator, a demoscene coder, a game developer, a puppeteer, a comics artist, a VJ and a 1980s graphics programmer each suggest that isn't on my list?
- What am I assuming that is wrong? For example, does the show need continuous motion, a full screen, faces, or pictures at all?
- What did people do well on much weaker machines that has been forgotten?
- What has appeared in the last six months that most lists miss? Search papers, model hubs, GitHub, app stores, forums, demoscene and creative-coding sites, and work not written in English.
- Which popular suggestion would probably disappoint me, and why?

**For every candidate, give**
- Name, link, and one line on what it looks like on screen
- Can the files actually be downloaded today, and how big are they?
- License of the code AND of the model or art, and whether a free or paid app may use it
- Has anyone really run it on a phone? Which phone, how fast, and who measured it
- Memory needed, picture size, clip length, and what form it comes in (Core ML, MLX, ONNX, LiteRT, plain code)
- Can it keep the same characters and place from scene to scene?
- Mark each fact PROVEN ON A PHONE, PROVEN ON A COMPUTER, PAPER ONLY, or YOUR GUESS

Check facts at the source: the model page, code repository, paper or official documentation. If you can't confirm something, write "not found". Don't fill gaps with guesses, and don't leave out something fun just because it's unproven; label it.

**Finish with**
1. The ten most promising ideas, ranked by charm for the effort, in one table
2. Three experiments I could try in one day each: one safe, one weird, one that might fail wonderfully
3. The best plan if I can add only 200 MB to the app, and the best plan if I can add 2 GB
4. The five most surprising things you found
5. The questions you couldn't answer
