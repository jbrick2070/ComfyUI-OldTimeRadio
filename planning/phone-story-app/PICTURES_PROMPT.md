# Prompt: a team of tiny AI models that draws the show

You already proved that Pixel Sprite Diffusion, DyNCA and Drishya Tiny run on my iPhone 16 Pro and Pixel 8a. Great work. This next job has two parts: look for what you missed, then work out how several small models can team up to picture a whole radio show on the phone.

Start from your own files: `C:\Users\jeffr\.codex\visualizations\2026\12\25\01a2af5d-71bf-7771-867a-d3f7773aa73a\` (`Research.md`, `Visual-notes.md`, `sources\`). Don't repeat that research.

## The app the pictures go into

- Fully local iPhone app. The person types a story idea and gets a finished radio show. No account, no server, no setup.
- Apple's built-in language model writes the script. Kokoro speaks it. Magenta RealTime 2 small plays the music. All of that works today.
- One measured show: 2 min 49 s long, 37 spoken lines, 4 acts, made in 132 seconds. Peak memory was about 1.3 GB and the phone reported serious heat. That is before any pictures.
- The app is already about 720 MB. Smaller additions are better.
- The look today is a black screen with glowing yellow text and a waveform, like an old terminal.
- Code: `C:\Users\jeffr\Documents\ComfyUI\custom_nodes\ComfyUI-OldTimeRadio\planning\phone-story-app\writer-test\ios\`. Read it, but don't change it. Build your tests as a separate app.

## Part 1: what did we miss?

Look for small models that can be packed inside a phone app, especially ones released in the last six months. Weird, tiny and experimental is welcome. Look for:

1. Backgrounds and places: rooms, streets, storms, a lighthouse at night. Sprites cover characters and objects, but not places.
2. Keeping one character the same from shot to shot, and changing pose or expression.
3. Making a still picture move: blinking, talking mouths, walking, smoke, depth or camera moves.
4. Making tiny pictures bigger in a good-looking way, including pixel art upscalers.
5. Line drawing, ink, woodcut, silhouette, ASCII or one-color looks that suit old radio.
6. Models already on the phone that an app can use without a download. Check what Apple and Google allow today.

Also try the ones you listed but did not test: Mini Pixel Art (4.74 MB, transparent sprites), Pixy (takes a rough guide image), PXG-Tiny and Tessera Anim Small.

## Part 2: make them work as a team

Design and test at least three different teams. One possible team:

- The local language model reads the finished script and writes a shot list: who, where, which object, what mood, what moves.
- A sprite model draws each character and object once. The app keeps and reuses them.
- A second model draws the places.
- DyNCA adds moving smoke, rain, fire, water and TV static.
- Ordinary code puts the layers together and adds camera moves, shadows, flicker, film grain and mouths that move with the voice.
- A short burst of Drishya video appears only for the strangest moment.

Come up with better teams than that one. For each team, answer:

1. What does each model do, and what does ordinary code do better than a model?
2. How do the pieces end up looking like one show? Test a shared color palette, dithering, outlines and one common pixel size.
3. Can the small language model write a dependable shot list? Give it a fixed form with short choices, and show what happens when it gets one wrong.
4. How does the app pick the best of four sprites without a person looking? Test a small automatic check, such as CLIP score, and count how often it picks a bad one.
5. What does the viewer see if a model fails or the phone gets hot? The show must still finish.

## Prove it

Make one complete picture version of a real show, at least 60 seconds long, on the iPhone 16 Pro. Use this story: "A detective questions the butler about a poisoned judge." Everything in it must be generated on the phone.

Measure, on the phone:

- Time for the whole set of pictures, not one picture
- Peak memory, with models loaded one at a time and with any that must be loaded together
- Heat at the start and end, and how much slower the last picture was than the first
- Added app size
- Results on Pixel 8a, or say plainly that you did not run it there

Target: pictures for a three-minute show in under 3 minutes of extra time, under 1.5 GB of memory, and under 300 MB added to the app. If that can't be done, show me the closest version.

Judge the quality yourself. Show the bad results next to the good ones, with the number of tries each good one took. Don't show only the best picks.

## Rules

- Every model must be something we can pack inside the app. Nothing the user has to install, sign up for or set up.
- Give the license of the code, the weights and the training data. Mark clearly what can't go in a paid app. Those are still fine as experiments.
- Mark each claim as tested on my phone, reported by the author, or your estimate.
- Another test app of mine, Writer Test, uses the same iPhone. Before you start a run on the phone, check on the Mac that no other `devicectl` launch or install is running, and wait if there is one. Don't remove my apps.
- Ask me before any download over 500 MB.

## Give me

1. The finished 60-second video, first.
2. One picture showing every team side by side on the same six shots.
3. Your single recommended team, with its time, memory and size.
4. The model files, the conversion steps and the source of the test app, in one folder.
5. A short list of what failed and why.
