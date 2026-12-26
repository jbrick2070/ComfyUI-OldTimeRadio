# Coding plan for step 3: the stage, captions, Shadow theater, a short movie (2026-12-25)

From VISUALS_PLAN.md, step 3. No download. Captions burned in, on by default, with an off switch.

## One drawing, three uses

    Reel (times, captions, credits) + ShotList + script + voice loudness
        -> Projector.draw(CGContext, size, at: seconds, captions: on/off)
        -> live screen  |  movie file  |  test pictures on the Mac

- Everything is drawn with Core Graphics and Core Text, no SwiftUI or UIKit. So the phone, the movie and the Mac tests run the same code.
- **The Projector** finds the shot, asks its stage for layers, draws them, then always draws, last, the parts every look shares: title card,
  credit roll, captions. It is a pure function of time, so seeking works and picture n of a movie is exactly n/30 s.
- **Layer** `draw(in: CGContext, size, Moment)`. Moment: time, seconds into the shot, share of the shot, cue, voice loudness 0 to 1.
- **Stage** `layers(for: Shot, art) -> [Layer]?`. nil means "I cannot draw this shot": the Projector then holds the shot before it, or the
  room. Layers are made once per shot; still parts are kept as an image so only moving parts are drawn again.

## Many models in one movie

A movie is never tied to one model.
1. In one look, each slot has its own maker, and makers can feed each other: rooms by NanoDiffuser, people by another model, then depth, then a clip.
2. A step can be limited to kinds of shot (`"shots": ["object"]`), so close-ups can come from a different model than rooms.
3. A shot can name its own look (`Shot.look`, empty means the show's). The Projector holds one stage for each look in use, so painted, shadow
   and AI video shots can sit side by side in one show, all under the same captions and credits.
4. Models run one at a time, all of one model's pictures first, then it closes, to stay inside the phone's memory.
Step 3 builds 3 and the data for 2. The makers themselves come with step 4.

## Voice loudness (mouths)

Read `voices.wav/.m4a` once, off the main thread, into 30 values a second. A cue's `take` says where its row starts, so
loudness at show time t = voices[take + (t - cue.start)]. Without a voices recording: the show's own sound, only while a person's cue is on.

## Shadow theater

Cut-paper figures in profile, in front of a lit backdrop. Deep purple paper, soft gold light. The speaker is known with the sound off:
a warm glow behind them, a hinged jaw that opens with their voice, a hand that lifts, and the others go a shade darker and still.
- **Figure** is worked out from `look` and `gender`, by plain word lists: child, young, adult, old; woman or man; hair (short, long, bun, curly,
  bald, white); beard, mustache; hat, cap, helmet, veil, hood; coat, cloak, dress, uniform, robe, apron; stooped, thin, sturdy; glasses. A machine
  or creature gets its own body. Anything missing is chosen by a die seeded with the name, and no two people in a show get the same figure.
- **Set** is worked out from the place and picture words: parlor, bedroom, kitchen, office, hall and stairs, cellar, attic, shop, ship or
  space bridge, engine room, train car, station platform, street, dock and sea, heath, forest, and a plain window for the rest. Time of day (night, dawn,
  day, dusk) and fire or candle set the light. Rain, snow, fog and lightning are layers.
- **Object** close-ups: about 20 paper shapes (key, letter, book, lamp, candle, watch, bell, bottle, cup, box, reel, phone, knife, hat, rope, ring, map, tool,
  photo, bone charm). An object with no shape returns nil and the speaker stays on screen; no wrong picture.
- **Announcer:** a table radio with a dial that glows with the voice.
- Slow camera moves come from `Shot.move`. Reduce Motion stops camera moves, flicker and lightning; jaws still move.
- Captions sit in the bottom fifth, which every stage keeps clear.

## Screen

- "Radio with video" opens to the same studio as Radio drama; the finished show opens in the theater. Every show on the shelf gets **Watch**.
- Portrait phone: the wide picture across the top, captions under it inside the same frame, controls below. Turned sideways: full screen.
- Play, pause, a slider, a captions button (remembered). VoiceOver reads the captions. The picture follows the audio player's own clock.
- 30 pictures a second. If one takes too long to draw, the next is skipped; the sound never waits.

## Movie

`MovieMaker`: AVAssetWriter, H.264 and AAC, 1920x1080, 30 a second, one reused set of pixel buffers, same Projector. It opens the
sound once at the start. Leaving the app, Stop, or a failure throws the half movie away. Finished ones move to `Reel.movie(captions:)`.
Step 3 makes a 20-second one by a test command and compares frames with the screen's drawing. The button and share sheet come in step 6.

## Upstream fixes found in real shows

1. The painter sometimes gives a person a place's words (HOLT: "man, a closed door, dim light, cold wind") or copies one look to the whole cast. Code
   checks each look: it must say something about a person or a machine, and not repeat an earlier one. Otherwise use the character card.
2. A thing that speaks (a will, a tape dispenser, a reel) should be drawn as that thing or a machine, never a woman.

## Checks

Every bank's show drawn at every shot's middle, at three shapes, with no crash and no blank frame; speaker's jaw moves and others' do not; captions off changes
only the caption area; the same moment drawn twice is identical; figures in one show all differ; a movie frame matches the drawing. Stills are looked at.
Passing: time to draw one 1080p frame on the iPhone under 15 ms on average, and playing adds under 200 MB.

## What the reviews changed (Codex Astra 6.3 and agy, December 25)

Both read this plan before the code and asked for changes. Taken:

- Credits play on a plain clock after the sound ends, on screen as in a movie.
- A mouth opens only between a row's start and end, and shuts for silence, sound effects and missed lines.
- What a look cannot draw is swapped when the show opens, not while it plays, so jumping around always finds the same picture.
- Drawing runs off the screen's thread, one picture at a time; late ones are skipped. A movie gets its own projector.
- No more than three shots' backdrops are kept.
- "No beard" means no beard. A will, a reel or a robot is not drawn as a person. Doubles must differ in outline, not only in color.
- Words sit under the picture in an upright or square frame, never over a thin strip.

Left for step 4, when the first painted look needs them: steps limited to certain shots (`"shots"`), pictures kept per look and per shot, and film clips.
`Shot.look` and `Stage.ready` are in place for that. Left for step 6: holding recordings while a whole movie is written, and stopping cleanly in the background.

## Sending a show to a TV or speaker

- **AirPlay:** Apple's own button is on the Watch screen, beside captions. Watch draws live, so this sends the sound only, and the picture waits for
  late sound where the phone reports the delay. Sending the picture too needs the saved movie (step 6) or the phone's own Screen Mirroring.
- **Google Cast** (Google Home, Nest, Chromecast): its own piece, for iPhone and Android. AirPlay does not reach them. It needs Google's Cast add-on in the
  app and permission to use the home network, and it plays saved movies and sound files. Ask before downloading the add-on.

## Measured on the iPhone 16 Pro, December 25

Watch, upright: 29 pictures a second, 11 ms each (95 in 100 under 12.5 ms), peak 104 MB, no extra heat over 25 seconds. A 20-second 1080p movie: 6.2
seconds to make, peak 265 MB, and within 1 part in 255 of the live drawing (compared on the Mac). Not tried by hand yet: turning the phone sideways, AirPlay
to a real speaker, a phone call in the middle, and a whole show from start to finish.
