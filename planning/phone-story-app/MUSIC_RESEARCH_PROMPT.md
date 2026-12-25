# Deep research prompt: every way to make music and sound on a phone

Paste everything below the line into a deep research tool.

---

I'm building a phone app that makes short radio-drama-style shows, fully offline. The phone writes the story and performs it with several character voices. Now it needs music and sound effects. Find every approach that could work, including ones I haven't thought of.

**What I have**
- Test phones: iPhone 16 Pro (A18 Pro, 8 GB of memory, iOS 27) and Pixel 8a (Tensor G3, 8 GB). Everything must run on the phone itself, with no cloud.
- For each show: a script of about 40 lines, exact timing for every line, the mood, the place, a short plan of each act, and sound cues such as "[SOUND: wind howling]". Shows run 2 to 3 minutes.
- Writing and voices take about 95 seconds and use about 700 MB of memory. Music can be made before, after or between those steps.

**What I want**
- An opening theme, short stings between acts, quiet music under some scenes, an ending, and sound effects that match the cues.
- Music that fits this story, so a murder and a comedy don't sound alike, and a new score each time.
- It must never bury the voices.
- Charm matters more than polish. I like old-time radio organ, theremin, tape loops, chiptune, early synthesizers, techno and house, toy pianos and strange experimental sound.
- Ideally all the music for a show is ready in under 60 seconds without overheating the phone. Tell me about great ideas that miss this too.

**Look at all of these, then go past them**
1. Small AI models that make finished audio: text to music, text to sound effects, loops, continuation, and distilled or few-step versions.
2. Small AI models that write notes instead of audio: MIDI, ABC notation, tracker patterns, drum patterns, chords, melody, accompaniment.
3. A language model as the composer: writing notes, chords, live-coding patterns, synth settings or a cue sheet that the phone then plays.
4. Pure code music: generative rules, Euclidean rhythms, Markov chains, counterpoint rules, adaptive game music, physical modeling, FM, wavetable, granular and speech-driven music.
5. Good small instruments: SoundFonts, sample packs and synth engines that may be bundled in an app.
6. Sound effects made by code (wind, rain, doors, footsteps, engines, radio static), by a small AI model, or from openly licensed recordings.
7. What the phone already has: Apple and Google audio, MIDI, synth, spatial sound, and any built-in music or sound generation that an outside app may use. Say if a feature is limited to certain apps or phones.
8. Public-domain and openly licensed music, themes and recordings that could be bundled, cut up or rearranged. The recording and the composition can have different rights; check both.
9. Mixing: lowering music under speech, loudness targets, picking keys and rhythms that stay out of the way of voices, making a cheap mix sound rich on a phone speaker.
10. Mixtures of the above, such as an AI-written melody played by code instruments, with one AI-made texture under it.

**Find my blind spots**
- What would a radio-era organist, a film composer, a game audio designer, a foley artist, a demoscene musician, a live coder and a modular synth player each suggest that isn't on my list?
- What am I assuming that is wrong? For example, does the show need music under the voices, or would silence, ambience or voice sounds work better?
- What did people do well on much weaker machines that has been forgotten?
- What has appeared in the last six months that most lists miss? Search papers, model hubs, GitHub, app stores, forums, music-coding communities, and work not written in English.
- Which popular suggestion would probably disappoint me, and why?

**For every candidate, give**
- Name, link, a place to hear it, and one line on what it sounds like
- Can the files actually be downloaded today, and how big are they?
- License of the code, the model AND any instruments or recordings, what the model was trained on if stated, and whether a free or paid app may use it and share what it makes
- Has anyone really run it on a phone? Which phone, how fast, and who measured it
- Memory needed, longest clip, sample rate, and what form it comes in (Core ML, MLX, ONNX, LiteRT, plain code)
- Can it hit an exact length, loop cleanly, and keep one theme through the whole show?
- Mark each fact PROVEN ON A PHONE, PROVEN ON A COMPUTER, PAPER ONLY, or YOUR GUESS

Check facts at the source: the model page, code repository, paper or official documentation. If you can't confirm something, write "not found". Don't fill gaps with guesses, and don't leave out something fun just because it's unproven; label it.

**Finish with**
1. The ten most promising ideas, ranked by charm for the effort, in one table
2. Three experiments I could try in one day each: one safe, one weird, one that might fail wonderfully
3. The best plan if I can add only 50 MB to the app, and the best plan if I can add 1 GB
4. The five most surprising things you found
5. The questions you couldn't answer
