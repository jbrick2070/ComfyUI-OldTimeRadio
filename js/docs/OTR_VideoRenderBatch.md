<!-- Written by scripts/build_node_docs.py from config/node_docs.json and the node's own definition. Edit those, then run the script. -->
# Video Render

Films every planned shot with the chosen video lanes, one clip per beat, inside the ComfyUI process.

## What it does

Executes the in-process video rendering loop across planned shots using registered video models. Verifies that all required still images exist on disk before rendering, tracks VRAM usage, and emits a frame-accurate clip manifest for composite assembly. Connect the planned ledger, frozen master audio path, and the image-done gate to control rendering.

## Inputs

The shipped workflows set these; most people never change them.

### Optional

**`patched_ledger_json`** -- a connection from another node (`STRING`).

The episode's ledger, with its shots planned by Shot Lock and its stills made. One clip is rendered for each shot, and the list of clips goes to Video Composite.

**`master_audio_path`** -- a connection from another node (`STRING`).

The finished soundtrack, from Episode Assembler. A shot whose line has no audio file of its own uses its part of this one; the file is only read, never changed. Left empty, a video engine that draws from the sound stops the run at such a shot.

**`image_done`** -- a connection from another node (`STRING`).

The done signal from Image Generator. Wire it so video rendering waits until every still is on disk.

## Outputs

- `render_report_json` (`STRING`)
- `clip_manifest_json` (`STRING`)

This is an output node: the workflow runs to reach it.

## Read more

- [VIDEO_MODELS.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/apple/VIDEO_MODELS.md)
- [MACHINES.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/apple/MACHINES.md)

Class `OTR_VideoRenderBatch`, category `OldTimeRadio/video`.
