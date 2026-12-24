<!-- Written by scripts/build_node_docs.py from config/node_docs.json and the node's own definition. Edit those, then run the script. -->
# Character Voices

Speaks every character line in the script with the cast that Cast Lock fixed, one audio clip per line.

## What it does

Synthesizes spoken dialogue for all dramatic characters in the script using voice assignments from the production ledger. Dispatches character lines to the chosen speech engine and packs the resulting audio into a batch for sequencing. The engine is chosen on OTR_CastLock (char_voice_engine), which casts every voice before this node runs -- Kokoro, Bark, Chatterbox or a cloud voice.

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

- `character_audio` (`AUDIO`)
- `render_log` (`STRING`)
- `done` (`STRING`)

## Read more

- [VOICES.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/apple/VOICES.md)

Class `OTR_BatchCharacterVoices`, category `OldTimeRadio/audio`.
