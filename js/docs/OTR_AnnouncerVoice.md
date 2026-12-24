<!-- Written by scripts/build_node_docs.py from config/node_docs.json and the node's own definition. Edit those, then run the script. -->
# Announcer Voice

Speaks the announcer's lines: the opening, the title, the bookends and the closing. The engine comes from Cast Lock.

## What it does

Synthesizes narration, opening introductions, and outro bookends for the episode using the selected voice engine. Dispatches each announcer line from the script to generate an audio batch for the scene sequencer. The engine is chosen on OTR_CastLock (announcer_voice_engine), which casts the announcer before this node runs -- Kokoro, Chatterbox, Bark or a cloud voice.

## Inputs

The shipped workflows set these; most people never change them.

**`script_json`** -- a connection from another node (`STRING`).

The approved script, from Script Review and Freeze.

### Optional

**`ledger_json`** -- a connection from another node (`STRING`).

The script with its voices assigned, from Cast Lock. Engines that speak one line at a time read the voices and the seed from here.

**`gate_in`** -- a connection from another node (`STRING`).

Optional ordering signal. Wire an upstream 'done' here to force this node to run after it. Optional on the first chain node; the audio chain binds it node->node.

## Outputs

- `announcer_audio` (`AUDIO`)
- `render_log` (`STRING`)
- `done` (`STRING`)

## Read more

- [VOICES.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/apple/VOICES.md)

Class `OTR_AnnouncerVoice`, category `OldTimeRadio/audio`.
