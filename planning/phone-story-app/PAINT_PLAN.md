# Step 4: Painted panels (built 2026-12-26)

## What was built and measured

Built after reviews by Codex and agy. Where this part and the older plan below differ, this part is right.

- Files: `PaintRoom.swift` (words, cutout, face map), `Panels.swift` (the stage), `PaintShop.swift` (painting a show, and the "Pick a look" sheet).
  `mac/paint.sh` runs the real painter on a Mac, `mac/stills.swift` and `mac/film.swift` take a look's name.
- iPhone 16 Pro, *The Monkey's Paw*: 8 pictures in about 29 s, stopped at 2 and carried on from there. Peak 873 MB while painting, about 300 MB afterward, no heat warning.
- Watching: middle 12 to 13 ms a picture, 95 in 100 under 17 to 18 ms, peak 160 MB. A 20-second movie takes 8.6 s to make.
- Objects stay Shadow's cut-paper shapes over the painted room, out of focus. NanoDiffuser could not draw them reliably.
- "Wide establishing shot of" stopped stray people: none in 10 rooms. All 15 people tried on the Mac were cut out with a face found.
- A voice from somebody who is not in the picture leaves everybody in half light, so nobody seems to be the one talking.
- ONNX Runtime gets its large memory straight from the phone (`Onnx.mm`) and gives it straight back. Before that, 800 MB stayed counted against the app.
- Known: a thin dark edge is left around some hair.

# The plan as first written (2026-12-25)

From VISUALS_PLAN.md, step 4. NanoDiffuser (475 MB) is already on the test phone; nothing else is downloaded. Read with STAGE_PLAN.md.

## What was tried first

NanoDiffuser, run on the PC with the app's own numbers, painted 52 people, 44 places and 24 objects, most from descriptions in real shows. Faces are strong and
most places are good. Apple's Vision, built into iOS, was tried on the first 40 people: it cut them all out and found every face, about 15 ms each on the Mac.
So a painted person can stand in a painted room and talk. Not tried yet: any of this on the iPhone, beyond the painter itself.

What the words do:
- "purple" colors clothes, hair and props. Leaving it out fixes that, and the room can get its purple from the app's own light.
- "portrait" adds picture frames, and "waist up, plain dark background" still does sometimes. The cutout should remove them; check that.
- "waist up" makes some faces small. "Close-up, face and shoulders, facing forward" gives bigger ones.
- "nobody there" adds tiny people. Leave it out; one still turns up now and then.
- Objects are hit or miss: a monkey's paw came out as a flower, then as seed pods. Letters come out as nonsense. "On a wooden table" puts a door bolt on a table.

Best so far, not final. People: `{words}, waist up, facing forward, plain dark background, warm gold light, 1940s pulp art style`, still to be tried with the
close-up words. Places: `{words}, bright gold lamplight, 1940s pulp art style`. Objects have no good answer yet; Shadow's drawn object may be the better picture.

## Where this stands

Reviewed by Codex and agy on 2026-12-26, then built.

## The look

- **Room:** the painted place fills the frame. Behind a close-up it is larger, softer and darker, so it reads as distance.
- **People:** cut out of their paintings, sized by their faces so all heads match, always running off the bottom of the frame. In profile order as in
  Shadow: first in the cast on the left. The speaker is bright with a warm glow behind; listeners are darker and still.
- **Mouths:** the part of the face below the lips is a soft-edged patch that moves down with the voice's loudness, over a dark mouth. Eyes blink now
  and then. Both only when Vision found the face. Reduce Motion stops blinking and swaying; mouths still move.
- **Objects:** the painting fills the frame, slowly closer.
- **Shared with Shadow:** title curtain, announcer's radio, weather, lightning, credits. Captions stay the projector's.
- A person with no face found (a machine, a reel) keeps the cutout and glows with the voice. With no cutout, the painting hangs in a gold frame.

## Data

- `looks.json` steps get `"say"`: the painter's words with `{words}` in them, so iPhone and Android ask the same way and a new style needs no code.
- `Picture` gets `face: FaceMap?` (lips, eyes, box, 0 to 1). Everything in a show's folder: `art/<look id>/pictures.json` and its PNG files. `visuals.json` keeps
  the shots and which look is chosen, so changing looks loses nothing and two looks never mix files. `Shelf.visuals(id)` joins the two.
- A finished picture is written at once (file first, then the list), so Stop, a crash or a full phone keeps what is done, and it goes on from there.
- `Showing.art`: picture id to file and face map. No picture for a shot: that shot is drawn by the look's backup, decided when the show opens.

## Painting

`PaintShop` (main actor, observable): `paint(show, look)`, `stop()`, what is done, the latest picture, trouble.
- Groups a look's missing pictures by maker; opens one maker at a time; `Painter.paint(jobs)` reads every prompt first, closes the reader, then paints
  all of them with the model open once.
- Then, off the main thread, a person is cut out and the face mapped. A human with no face is tried again with another seed, twice at most.
- Will not start while a show, voice or picture is being made, or the model is missing, or room is short. Stops at critical heat and says so.
- Marks the model as in use, keeps the phone awake, and lets go of memory when done.

## Screen

Watch gets a brush button. It opens a small sheet with every look in the app: name, one line, the model's real name, and what it needs: nothing, its
download (size, bar, space left), or "Paint 9 pictures". While painting, the show pauses and each picture appears as it lands, with who or what it is and a bar.
When done, the show goes on from the same second in the new look. The choice is kept with the show.

## Drawing

`Panels: Stage`. An `Album` decodes each file once, makes the lit and the dim version at the size needed, and is dropped with the projector. Layers are
still for rooms and moving for people. Budget is the same as Shadow: under 15 ms a picture on the iPhone, under 200 MB added.

## Checks

A look with `say`; art merged and lost files redrawn; a missing picture falls to the backup and keeps the same shot; prompts for every bank's show; the same
moment drawn twice is identical; the mouth changes only near the mouth; Shadow's pictures unchanged. Then on the phone: time and memory to paint *The Monkey's Paw*
(9 pictures), stop and go on, frame time, a movie, and both looks side by side for Jeffrey.
