# Security

What this pack does on your machine, what it never does, and how to report a
problem. Every statement here describes the code in the version that carries
this file, and each one names where to check it.

ComfyUI's own HTTP API has no login, so anything a node returns, raises or
logs can be read by whoever can reach the server. The pack is written with
that in mind.

## What the pack never does

- **It registers no HTTP route.** Nothing here adds an endpoint to ComfyUI's
  server (`tests/test_pack_registers_no_http_route.py`). ComfyUI serves the
  pack's browser files from `js/`, as it does for every pack that has them.
- **It runs no `eval` or `exec`, and it calls no `pickle`.** The pack's
  direct `torch.load` calls (the Kokoro voice files) pass
  `weights_only=True`. No load turns `trust_remote_code` on: the writer's
  loads pass `False`, and the Bark and MusicGen loads leave it unset, which
  is off. Most weights are safetensors. The others, and what opens each: the
  Kokoro model by the `kokoro` library, or its ONNX copy by `onnxruntime`;
  Bark's `.bin` by `transformers`; the ESRGAN upscaler's `.pth`, checked
  against a pinned SHA-256 first, by `spandrel`; the Silero voice-activity
  model, a TorchScript file that comes inside the `silero-vad` package, with
  `torch.jit.load`; the Whisper speech-detection model, a CTranslate2 file,
  by `faster-whisper`; and the AnimateDiff motion modules (`.ckpt`, `.pth`)
  by the AnimateDiff-Evolved pack, not this one.
- **It installs no Python at run time.** No `pip`, no wheel, and nothing
  downloaded is imported. Python dependencies are the ones in
  `requirements.txt`, installed by ComfyUI Manager or by you. There is one
  downloaded program, described under Programs it starts: SmallTide, which
  runs the Qwen4 writer on Windows.
- **It runs no shell.** In the package the registry distributes, every
  process the pack starts goes through one module
  (`nodes/_otr_shared/proc.py`) that takes an argument list, refuses
  `shell=True`, and refuses any program not on its list.
- **It sends no telemetry.** It collects nothing about you and reports nothing
  to the author. It sets `HF_HUB_DISABLE_TELEMETRY=1` if you have not set it.
- **It reads no credential at startup.** No token or key is read when
  ComfyUI starts, and none is copied into the process environment
  (`tests/test_hf_token_is_never_read_from_the_registry.py`). The one place
  it asks for a stored login is described under Credentials below.
- **It runs no code from outside the package.** A source bank you add under
  `user_packs/source_banks/` is data only: a JSON row, story packs and
  optional fixtures, routed to one of the pack's shipped fetchers and
  interpreters. No Python file in a bank folder is imported, at boot, during
  a run or by `otr_check bank --activate`. A bank that still names its own
  code (`"self"`) is refused at load as `executable_code_unsupported`.
- **It does not change other packs or run a prestartup script.** No
  `prestartup_script.py` ships with the pack; at load time it replaces no
  module of another package, changes no global ComfyUI CLI flags, reads no
  Windows registry keys, and leaves nothing of its own on the import path
  (`tests/test_prestartup_leaves_the_process_alone.py`,
  `tests/test_voice_menu_offers_only_installed_engines.py`,
  `tests/test_hf_token_is_never_read_from_the_registry.py`). It does quiet
  some log lines and warnings of the Hugging Face and transformers libraries,
  and that applies to the whole ComfyUI process.

## Programs it starts

| Program | Why | When |
|---|---|---|
| `ffmpeg`, `ffprobe` | every encode, mux, caption burn and probe | every episode |
| `git` | the commit stamp in an episode's record | only when the pack is a git checkout |
| `nvidia-smi` | the driver version in an episode's record, and the GPU's name and memory when torch cannot answer | when an episode renders |
| `vm_stat`, `sysctl` | free and total memory | macOS only |
| `blender` | the `mesh_stage` video engine | only if you select that engine and point `OTR_BLENDER_EXE` at Blender |
| `smalltide-cli` | the Qwen4 writer's server (see below) | only if the Qwen4 writer is selected, until the script is written |
| `omlx` | the Mac Qwen4 writer's server (see below) | macOS only, if that writer is selected, until the script is written |
| `python` | a small program of the pack's own, `scripts/_otr_omlx_watch.py`, that ends that server if ComfyUI is gone (see below) | macOS only, beside `omlx`, for as long as it runs |
| `python` | the Chatterbox voice engine's worker, run by the interpreter in that engine's own folder (`chatterbox`, in ComfyUI's root, outside this pack) | only if you select that engine and that folder exists; `OTR_CHATTERBOX_VENV` names a different interpreter |

The ffmpeg used is the one on your machine or the one the `imageio-ffmpeg`
dependency ships. No node takes a program path as an input.

**SmallTide is the one program the pack downloads.** The Qwen4 writer
(`smalltide:qwen4-35b-a3b-nvfp4`) cannot run inside ComfyUI, so the first time a
workflow selects it the pack downloads the Windows build of SmallTide v0.4.4
from that project's GitHub release (MIT,
`github.com/raspy135/SmallTide`) into `models/LLM/smalltide-runtime`. The zip
must match a SHA-256 in the code, seven named files are taken out of it and its
scripts are not, and the program itself must match a second SHA-256 before
every start (`nodes/_otr_smalltide_install.py`). It is a native program built by
that project, not by this one, and it runs with your account's rights. It is
started on `127.0.0.1` at a random port, with no login of its own, so while the
script is being written another program on this computer could reach it. It gets
the prompt text and nothing else. The pack ends it when the script is done, on
Cancel, after two idle minutes and when ComfyUI closes
(`nodes/_otr_smalltide_backend.py`). `OTR_SMALLTIDE_DIR` names a folder with
your own build instead; its hash is then not checked. Pick any other writer and
none of this happens.

**oMLX is one you install.** The Mac's Qwen4 writer
(`omlx:qwen4-35b-a3b-mlx-24gb`) uses the oMLX already on your Mac, from Homebrew or
its own app; the pack never downloads it. It is started the same way: on
`127.0.0.1`, at a random port, without a login, with a settings folder of the pack's
own under `~/Library/Caches/ComfyUI-OldTimeRadio`, and with none of your keys in its
environment. It is ended at the same moments. If ComfyUI is killed and cannot do that,
`scripts/_otr_omlx_watch.py` does: it waits for either program to end, then ends the
server the pack started and nothing else. The model's repository also holds
Python files; the pack does not download them and never gives them to oMLX
(`nodes/_otr_omlx_backend.py`). An oMLX you run yourself is left alone.

The IndexTTS2 voice engine is in the GitHub tree and is left out of the
registry package. It starts its own worker process directly, outside the
module above, and only if you select that engine.

## Network access

- **Hugging Face (`huggingface.co`).** Model weights are downloaded when a run
  needs them and they are not on disk, each from a repository named in the
  code. Pinned to one commit, with every downloaded file checked against
  its SHA-256: most image and video weights (`nodes/_otr_visual_assets.py`),
  the LTX 2.5 files included (two community repositories,
  `joeygambino/LTX-2.5-Quantized` and `yuvraj108c/LTX-2.5`), and Kokoro's model, config and voice files, its ONNX export and the
  Whisper speech-detection model (`nodes/_otr_model_pins.py`), and the Qwen4
  writers' repositories (`nodes/_otr_smalltide_install.py`,
  `nodes/_otr_omlx_backend.py`). A pinned
  file already on disk is used with no network call; Kokoro's voice files
  and ONNX model, once in the models folder, are used as they are, and a
  copy found in the Hugging Face cache is checked first. From the
  repository's current revision: the other writer models, Bark, MusicGen,
  Chatterbox, and these image, video and music weights (each checked
  against the size and hash the Hub lists for it) -- Z-Image Turbo,
  LTX-Video 0.9.8, Stable Audio 3, SD 1.5 and its VAE, Lumina Image 2.0, AnimateDiff-Lightning and the
  T5 text encoder. The two AnimateDiff `.ckpt` files are pinned like the
  rest. A writer model that is not on the pack's list and not already on
  disk is downloaded only with `OTR_MODEL_CATALOG_ALLOW_REMOTE=1`, and never
  with your token. The Kokoro voice files, and on Python 3.13 the Kokoro
  ONNX model, are fetched before the first Kokoro episode, not when ComfyUI
  starts; set `OTR_SKIP_KOKORO_PREFETCH=1` or `HF_HUB_OFFLINE=1` to stop
  that.
- **GitHub (`github.com`).** One file, the SmallTide release described above,
  and only when the Qwen4 writer is selected and it is not on disk.
- **News feeds.** Only when you pick a source bank that reads feeds. The
  reader (`nodes/_otr_feed_fetch.py`) uses https only, refuses any address
  that is not publicly routable, connects to the address it validated, and
  caps size and time.
- **Cloud lanes (off by default).** OpenRouter, the Google API and Comfy
  credits are used only when you enable a cloud slot in the workflow and
  supply your own key or sign-in. A key is sent only to its provider's own
  host, over https, unless you name another https address yourself in the
  environment (`OPENROUTER_BASE_URL`, `OTR_GOOGLE_API_BASE`); for Comfy
  only a `comfy.org` host is accepted. The OpenRouter and Comfy credits writers
  and the reads of OpenRouter's model list go through the `requests` library
  and follow no redirect. On the Google lane and in the balance check, a
  redirect to another host drops the key, and one to plain http or to an
  address that is not publicly routable is refused. The check that a model
  still exists sends OpenRouter no key. Every reply is read up to a size cap.
  The writers' requests to OpenRouter and Comfy credits carry a title header
  naming this project, and the OpenRouter ones a referrer header pointing at
  this repository; neither says anything about you. A provider's result is downloaded over https, and
  only from a host whose addresses are all publicly routable. That is
  checked when the name is resolved and is not pinned for the connection
  that follows. `OTR_CLOUD_RESULT_ANY_HOST=1` turns the address check off,
  for networks that map every host to a private address. The result's URL is
  kept out of error text.

The registry's automatic scan looks for certain standard calls by their exact
text. Earlier versions were flagged for calls this pack needs, so some are
written another standard way that the scan does not match: the environment
reads, the program starts in `nodes/_otr_shared/proc.py`, the web requests and
the news reader's connection. They do the same thing either way. A clean scan
is therefore not proof that the pack makes no such calls; this file lists what
they are for, and `tests/test_network_call_sites_are_named.py` in the GitHub
tree names every file under `nodes/` whose own code opens a connection.

With the models on disk, no cloud slot enabled and a source bank that does not
read feeds, an episode can render with the network unplugged (set
`HF_HUB_OFFLINE=1`). Online, the Hugging Face libraries may still check cached
files against the Hub.

## Files

- **Reads.** A path that arrives through a node input is confined to ComfyUI's
  input and temp folders, its `otr/` folders under output, its saved-workflow
  folders, the pack's own folders, the models folders (for a voice's reference
  recording), and any folder you add yourself in the environment
  (`OTR_EXTRA_OUTPUT_ROOTS`, `OTR_MESH_CACHE_DIR`) before it is opened
  (`nodes/_otr_paths.py`).
- **Writes.** Episodes and their working files go under ComfyUI's output
  folder, in `otr/`. Some video engines take their still and sound through
  ComfyUI's own loaders, so a copy of each is left in ComfyUI's input folder.
  Models go under ComfyUI's models folder and the Hugging
  Face cache. Short-lived scratch files (an ffmpeg error log, a probe
  sample, an assembly folder, a lock folder for GPU use) go in the system
  temp folder; `OTR_GPU_LEASE_DIR` moves the lock folder. With the Google
  lane on, a cache of that provider's model list goes in ComfyUI's user
  folder, under `old_time_radio/`.
- **Private state.** Run reports, worker error logs, My Story drafts, the
  news history, the cloud billing ledger and the environment snapshot go in
  ComfyUI's system user folder `__old_time_radio` (inside ComfyUI's user
  folder), which ComfyUI never serves over HTTP. On an older ComfyUI that has
  no system user folders they go under the output folder, in
  `otr/episodes/_shared/state/`; an earlier version's files there are moved
  across the first time the private folder is used.
- **Hugging Face cache selection.** When a model load needs the Hugging Face
  cache and `HF_HOME` is not already set in the process environment, the pack
  picks `<configured models root>/huggingface` on Windows (when configured in
  ComfyUI's model-paths YAML or environment and within Windows `MAX_PATH`
  room) or the standard user cache (`~/.cache/huggingface`). A cache folder an
  earlier version already filled stays in use, within the same path room,
  unless that choice already holds more of this pack's models. It does not read
  the Windows registry (`winreg`) and does not pin `HF_HOME` at ComfyUI boot.

## What it shows and records

- **The pack's own errors, log lines and on-canvas text carry no absolute
  paths.** A path is cut to its file name before it leaves a node, in the
  whole exception chain (a pydantic validation error and a failed program's
  output included), in the pack's own log records and in the text a node
  draws on the canvas (`nodes/_otr_error_text.py`). On Linux a path is
  recognized by its first folder (`/home`, `/mnt`, `/workspace` and similar) or
  by being in this ComfyUI's own folders; one under another top-level folder is
  not. Log lines written by
  other libraries are theirs and are not rewritten. The type name ComfyUI reports beside an
  error is cut the same way (`tests/test_error_type_names_carry_no_path.py`).
  No value a node declares to ComfyUI is an absolute path
  (`tests/test_object_info_has_no_absolute_paths.py`).
- **What ComfyUI adds by itself.** When any node fails, ComfyUI attaches a
  traceback that names each source file by its full path, its own files
  included, and echoes the failing node's inputs. That is ComfyUI's behavior
  for every pack, and this pack does not alter it.
- **An episode's record.** Each episode writes a ledger under the output
  folder. Once the episode is finished, the ledger names every file in the
  output folder by its output-relative path (`otr/episodes/<ep>/...`,
  `otr/obs/...`). While the episode is still rendering, and in one that stopped
  partway, it can hold full paths, because the nodes open them. A path outside
  the output folder, such as a replay bundle you chose, is kept as you gave it,
  and a replay bundle's own manifest names the folder it was made from.
  The ledger also stamps the software it ran on: ComfyUI's version, this pack's
  version, Python, torch, CUDA, the GPU and its driver, and the operating
  system. Clip manifests passed between video nodes use output-relative paths.
  It does not list your other custom node packs unless you start ComfyUI with
  `OTR_ENV_FINGERPRINT_PACKS=1`. Whether the ledger is removed once the episode
  is published depends on the workflow's cleanup setting, and a cleanup that is
  refused keeps it. Read a ledger before you attach it to a public issue.
- **The credits.** The finished video's credits include a SYSTEM block naming
  the machine's CPU, GPU, memory, operating system and library versions. It
  carries no host name and no account name. It is part of the video you
  publish, so know that it is there.

## Credentials

API keys for the OpenRouter and Google lanes come from environment variables
or from a key file you create (`api_key.location.example` shows the layout).
The Comfy credits lane uses the sign-in ComfyUI itself hands to the node; the
pack keeps it in memory for the prompt that is running and drops it when that
episode ends (or, if the run dies first, when the next prompt starts), and
writes it nowhere. ComfyUI's page load also checks whether an OpenRouter or
Google key exists, to fill the model menus. A key is attached to its provider's
requests only, and kept out of the pack's error text and log
lines. Never paste a key or a token into a workflow widget: a value saved in
a workflow travels with it.

A Hugging Face token is not needed for any model the pack ships a choice for.
If you have one (`HF_TOKEN` in the environment that started ComfyUI, or your
`hf auth login`), the writer, image and video model downloads send it to
huggingface.co with the download, which is what lets a gated model of your
own work. The pack finds a saved login only through `huggingface_hub`
itself: when the pack has moved the Hugging Face cache, it asks that library
once more with the library's usual login file location, and opens no token
file of its own. The Kokoro voice fetch (before the first Kokoro episode)
and the speech-detection model fetch send none. Other loads go through the Hugging Face libraries, which attach a
saved login to their own requests by default.

## Third-party code and data inside the pack

- `nodes/_otr_audio_engines/_misaki/` -- phonemizer modules from misaki
  (Apache-2.0).
- `nodes/_otr_audio_engines/_spacy_model/` -- spaCy's small English pipeline
  `en_core_web_sm` (MIT), a byte-for-byte copy of the published release.
- `nodes/fonts/` -- DejaVu Sans and DejaVu Sans Mono (the DejaVu licence),
  Noto Sans SC (SIL Open Font License), and a Devanagari and Latin font
  merged from two unmodified Noto fonts (SIL Open Font License).
- `config/source_banks/` -- public-domain story texts, and Shakespeare
  sources and translations, that the adaptation lanes read.

The misaki and spaCy folders each carry a `PROVENANCE.json` naming the source
and the SHA-256 of every file, and their licence files (spaCy's sit inside
the model folder, as published). The fonts folder carries each font's
licence. Each public-domain story text and each Shakespeare source scene has
a provenance record beside it, and
`config/source_banks/shakespeare/translations/manifest.json` names the
translator, the edition and the source of every translated scene.

The GitHub tree also holds files the registry package leaves out, among them
`assets/` (art, and the Inter Display font with its SIL Open Font License)
and `contest/`, the author's own companion app.

## Reporting a problem

Please report a security problem privately through GitHub's
"Report a vulnerability" on this repository's Security tab. For anything that
is not sensitive, open an issue. Say which version you are on and how to
reproduce it.
