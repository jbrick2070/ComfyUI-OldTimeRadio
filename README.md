<p align="center">Episodes in<br><strong>English · Español · Português · Italiano · Français · हिन्दी · 日本語 · 中文</strong></p>

# ComfyUI-OldTimeRadio

<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/jbrick2070/ComfyUI-OldTimeRadio@main/assets/otr_icon_master.png" alt="Old Time Radio: the station ident -- Script, Voices, Music, Episode. SIGNAL LOST." width="400">
</p>

<p align="center">
  <a href="https://registry.comfy.org/nodes/comfyui-old-time-radio"><img src="https://img.shields.io/badge/install-ComfyUI%20Manager-0a7bbb" alt="Install from ComfyUI Manager"></a>
  <a href="https://registry.comfy.org/nodes/comfyui-old-time-radio"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fapi.comfy.org%2Fnodes%2Fcomfyui-old-time-radio&query=%24.downloads&label=registry%20installs&color=0a7bbb" alt="Registry installs"></a>
  <a href="https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fcdn.jsdelivr.net%2Fgh%2Fjbrick2070%2FComfyUI-OldTimeRadio%40main%2Fpyproject.toml&query=%24.project.version&label=version&color=0a7bbb" alt="Version"></a>
  <a href="https://github.com/jbrick2070/ComfyUI-OldTimeRadio/stargazers"><img src="https://img.shields.io/github/stars/jbrick2070/ComfyUI-OldTimeRadio?color=0a7bbb" alt="GitHub stars"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/jbrick2070/ComfyUI-OldTimeRadio?color=0a7bbb" alt="License"></a>
</p>

**Installing with an AI agent?** Hand it [apple/AGENT_INSTALL.md](apple/AGENT_INSTALL.md).
It is written for Claude Code, Codex, Cursor, Gemini CLI or any agent with a
terminal: a prompt to paste, a check that proves each step worked, and the traps
that waste an agent's time. It is optional -- the five install steps below need no
agent.

> *"Good evening. This is SIGNAL LOST."*

<p align="center">
  <a href="https://youtu.be/AOn21EG9u-U"><img src="https://cdn.jsdelivr.net/gh/jbrick2070/ComfyUI-OldTimeRadio@main/assets/otr_episode_still.jpg" alt="A frame from THE SHIVERING GAUGE: two men over developing tanks in a film lab, drawn in the storybook-engraving style, with a speaker-labelled caption burned in. Click to watch the episode." width="760"></a>
</p>
<p align="center"><strong><a href="https://youtu.be/AOn21EG9u-U">Hear a complete episode first -- ninety seconds</a></strong></p>
<p align="center"><em><strong>The Shivering Gauge</strong>: a film archivist and his apprentice racing
vinegar syndrome through one night in the lab. Written, cast, performed, scored,
drawn and cut on one machine, from a Library of Congress feed. Its sound effects
are not a library: this episode ran the foley lane (<code>otr_16gb_foley</code>),
where the video model generates the scene's own audio and the workflow mixes it
under the voices. The default workflow draws its pictures from the audio instead;
the foley lane is a 16 GB pick, not the starting point.</em></p>

That is how every episode opens. What follows is a radio drama nobody has heard
before: a script written on your own machine from tonight's news, a public-domain
story, a scene of Shakespeare, or nothing at all; a cast of neural voices and an
announcer; a theme composed in the musical style of wherever the story came
from; pictures to watch while you listen;
burned captions and a credit roll. One workflow, one press of **Run**, and a
finished `.mp4` lands in your output folder.

## Install and run it

1. In ComfyUI open **Extensions -> Node Manager**, search **old time radio**, click **Install**.
   *No Node Manager?* The official Windows portable ships without it. In the
   portable folder run
   `python_embeded\python.exe -m pip install -r ComfyUI\manager_requirements.txt`,
   then add `--enable-manager` to the end of the `main.py` line in
   `run_nvidia_gpu.bat` and start ComfyUI with that file. ComfyUI Desktop already
   has it.
   *It installed an older version?* Node Manager's list can lag a release by
   hours. Open the pack's card, pick **Latest** in its version picker, then
   **Apply Changes**.
2. Install ffmpeg: `winget install Gyan.FFmpeg` on Windows, `brew install ffmpeg` on a Mac.
3. Restart ComfyUI.
4. **Workflow -> Browse Templates -> Extensions -> Old-Time Radio**, open `otr_canonical`.
5. Press **Run**. The first run downloads several GB of models
   ([what](apple/INSTALL.md#weights-what-you-do-not-have-to-do)). Your episode is an `.mp4` in
   `<your ComfyUI output folder>/otr/obs/`.

**It performs your story, not only its own.** On the **OTR_LedgerScriptWriter**
node set `source_bank` to `my_story` and type your idea into `custom_premise`;
`story_characters`, `story_plot` and `story_setting` on the same node take the
rest. Leave them blank and the pack rolls a show of its own: tonight's news, a
public-domain book, a scene of Shakespeare, or original fiction.

**It speaks English, Español, Português, Italiano, Français, हिन्दी, 日本語 and 中文.** One `episode_language`
switch on the same node carries the writing, the voices and the captions;
[apple/MULTILINGUAL.md](apple/MULTILINGUAL.md) says how each one performs.
ComfyUI Desktop and the Windows portable build ship Python 3.13, where Kokoro
runs as `kokoro-onnx`: it speaks all eight there, with the same phonemes the
torch build uses. The small libraries Mandarin and Japanese need install with
the pack. If an install lost them, a language roll leaves that language out,
and picking it stops the run when you press Run with the pip line that puts
them back (`pip install jieba pypinyin cn2an ordered-set`, `pip install fugashi jaconv unidic-lite`).

Change nothing else in the workflow. You need an NVIDIA card with 8 GB or more, a 16 GB
Apple Silicon Mac, or just a CPU (start ComfyUI with `--cpu`; slow but it works),
plus about 25 GB of free disk (about 70 GB more for the `otr_16gb_*` workflows'
writer). On a Mac or a CPU, read [the engines](#the-engines)
first: the episodes measured there (2026-09-13) used the Qwen writer -- the
`otr_mac16_*` workflows ship it -- and the canonical's native writer is not yet
proven on either. No account, no API key, nothing paid. If a step
fails, [Make an episode](#make-an-episode) below walks through each one.

One `episode_language` switch carries writing, Kokoro casting, captions and
audience-facing credits. Captions mirror the written line rather than
translating it. The admitted rows, the voice pools, and how Shakespeare and
Public Domain perform in another language are in
[apple/MULTILINGUAL.md](apple/MULTILINGUAL.md).

Every model runs on your own machine: no account, no API key, no paid service,
on NVIDIA cards and on Apple Silicon. `media_archive` and `scifi_news_pro`
read public RSS feeds when they come up, so a default run reaches the internet for tonight's
news and for the first model download and for nothing else. Paid options exist
for people who want them, and every one of them stays off until you turn it
on.

## API keys (Google, OpenRouter, Comfy Cloud)

You do not need these. Local is the default. Never paste a key into a
workflow widget.

### Google and OpenRouter -- two ways to enter a key

Same recipe for both.

1. Put the key on the first line of the `.secret` file in this pack folder.
2. Or keep the key in a file you already have, and put that file's full path
   on the first line of the matching `.location` file in this pack folder.

| Lane | Key file | Or point from | Also accepted |
|---|---|---|---|
| Google | `google.secret` | `google_api_key.location` | `OTR_GOOGLE_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY` |
| OpenRouter | `openrouter.secret` | `openrouter_api_key.location` | `OPENROUTER_API_KEY` |

Environment wins if more than one is set. Both files stay off git. Restart
ComfyUI after you add one. `api_key.location.example` in this folder is the
blank reminder.

**What a Google key gets you, and the one limit that shapes it.** With a key
in place the Google lane writes the script (Gemini Flash / Flash-Lite), casts
and speaks every part (Gemini TTS), scores it (Lyria) and draws every still
(Gemini image) -- a whole episode with **no GPU at all**: nothing loads
locally, so it runs on a laptop with no graphics card. What it does *not* do
by default is generate video, and the reason is worth knowing before you go
looking for the switch: Google rations its video models on the paid **Tier 1**.
The retired Veo lane, measured on 2026-09-19, was allowed **2 requests a minute
and 10 a day**, while a single episode asks for about sixteen clips; Omni's
allowance has not been measured. So the shipped Google workflow,
`otr_google_still`, composites the stills instead (`still_flat`) and never
calls a video model.

**If your Google account allows more video, turn it on yourself:**

* Open `otr_google_still` and pick `google_omni_video` (Gemini Omni 1.1
  Flash) in the three VideoDirector visual dropdowns in place of
  `still_flat`. Its daily allowance has not been measured here.
* The Veo engine (`google_veo_video`) was retired on 2026-10-14: Google
  removes the Veo 3.1 preview models from the Gemini API on 2026-10-22, and a
  saved graph that still names it stops with a "retired" error.
* A 429 mid-episode is a quota wall, not a broken key: the run keeps its
  place, floors the beat to its still, and publishes anyway.
* Google's own *Increase Requests* tab (Cloud console → Quotas) is how the
  daily number goes up without waiting for Tier 2.

### Comfy Cloud -- sign into the app

Sign into Comfy **with a Comfy API key** (the API-key option on ComfyUI's
sign-in dialog; a plain email or Google login injects no key). That is the
whole instruction. The pack reads the same
`api_key_comfy_org` ComfyUI's own partner nodes use, and nothing else: no
key file, no environment variable on the server. One node, **0 - Comfy
Credential**, receives it and hands it on, and that node cannot fail -- so the
key never appears in an error report or in the queue history.

Headless box with no login: put the key in `OTR_COMFY_API_KEY` in the
environment of the machine that *submits* the prompt and submit through
`scripts/otr_api.py`, which sends it as `extra_data.api_key_comfy_org`
exactly as the app's sign-in would.

What those lanes turn on, and how to pick a hosted writer, is
[apple/CLOUD.md](apple/CLOUD.md).

---

## Make an episode

**New to ComfyUI? This is a short read and then a button.** You need a
working ComfyUI (Desktop, portable or a git install -- any of them), about
**25 GB of free disk** -- the first run fetches several GB of models (the
writer is the biggest, and which one depends on the workflow), and an
episode's working files need room too -- and one of the machines below. You do not need an account, an API key, a paid
service, or any of the saved workflows further down this page:
those are per-machine presets you can grow into. Installing the pack and
pressing **Run** is the whole path.

| Your machine | What to expect on a first short episode |
|---|---|
| NVIDIA, 16 GB or more | Minutes for a one-act show. Every default is proven here, and all but the heaviest video lanes are open to you. |
| NVIDIA, 10 to 15 GB | Minutes. The defaults are proven both above and below you, so run the canonical as shipped. No pre-set workflow exists for this class yet. |
| NVIDIA, 8 GB | Minutes for the canonical (21 on an RTX 4060 laptop). Every 8 GB workflow published from a clean Node Manager install on 2026-09-27; the LTX 2.5 lanes run here too, in hours rather than minutes. Measured times are under [A workflow pre-set for your machine](#a-workflow-pre-set-for-your-machine). |
| Apple Silicon, 16 GB | **It runs.** Every Mac workflow published a finished episode on a 16 GB M4 on 2026-09-13 -- the writer is Qwen3.5-4B, unquantized. Open an `otr_mac16_*` workflow: the canonical now ships the ComfyUI-native writer, which is not yet proven on a Mac. Tens of minutes. Read [apple/MAC.md](apple/MAC.md) first anyway: memory is unified, so an out-of-memory here can reboot the machine, and the fit has no margin for anything else running. |
| Apple Silicon, 24 GB or more | Everything the 16 GB Mac runs, plus a bigger writer and a better picture model: the `otr_mac24_*` workflows use Qwen4-35B-A3B through oMLX, which you [install once](apple/WRITERS.md#qwen4-on-a-24-gb-mac), and the ones with pictures paint them with MOSS-Image, which downloads itself: about a minute a picture. On an M6 Mac mini `otr_mac24_low`, which paints nothing, made a 6.6-minute episode in 19 minutes, four of them writing; `otr_mac24_still` made a 9.4-minute one with 34 MOSS-Image pictures in 51 minutes (2026-12-31). The video one has not finished an episode on that Mac: one act came to 132 clips at about 97 seconds each. |
| No GPU at all | About twenty minutes, and it works -- measured, not assumed. Start ComfyUI with `--cpu`. |
| AMD | **It runs.** First full episode off a Radeon on 2026-09-14 -- RDNA4 (R9700), Ubuntu 24.04, ROCm 7.2, clean pass. Still tier only, and RDNA3 / Windows / 8 GB are untested. [apple/ROCM.md](apple/ROCM.md) has the receipt and what is still open. |

**Install the pack.** In ComfyUI, open **Extensions -> Node Manager** and search
for **old time radio** (registry id `comfyui-old-time-radio`, publisher `fluxus`).
Or clone it into `custom_nodes/`:

```bash
git clone https://github.com/jbrick2070/ComfyUI-OldTimeRadio
python -m pip install -r ComfyUI-OldTimeRadio/requirements.txt
```

**Run that `pip install` with ComfyUI's own Python, not a system one** -- this
is the most common way an install fails, and it fails much later, as nodes that
quietly refuse to load. Python 3.10 through 3.13 are fine and speak every
language. Python 3.14 has no Kokoro voice build yet. `main` is the branch: it is the default and the only
one that moves. A clone that still tracks a branch other than `main` wants
re-cloning rather than pulling.

**Put `ffmpeg` and `ffprobe` on your PATH.** Both binaries, and a current
build: `winget install Gyan.FFmpeg` on Windows, `brew install ffmpeg` on a Mac.
On Debian or Ubuntu take a static build -- 22.04's apt ffmpeg is too old to
write the MP4 this pack makes -- and install one monospace font
(`fonts-dejavu-core` is enough) for the captions. Japanese, Mandarin and Hindi
need a face for their script: the pack ships Noto Sans SC and Noto Sans
Devanagari and uses them when the machine has none of its own, so the text never
burns as empty boxes; installing `fonts-noto-cjk` (and `fonts-noto-core` for
Hindi) gives Japanese its own letterforms and is still the better choice. You do not have to check
versions yourself for the part that would waste a whole render: the pack pushes
a fifth of a second of silence through your build at the start of every run and
refuses in about a second if it cannot write the final audio, rather than at the
end. That early check covers the MUX only. Burned captions need more from
ffmpeg -- the `ass` filter and libx264 -- and a build without them produces a
finished, playable episode with no captions on it, which the console says out
loud. A full `winget`/`brew`/static build has everything; the `imageio-ffmpeg`
wheel that comes down with the requirements typically does not.
[apple/INSTALL.md](apple/INSTALL.md) has the version floor and what was
measured where.

**Restart ComfyUI fully** and look for `[OldTimeRadio]` in the console and an
**OldTimeRadio** category in the node menu. The first restart after installing
fetches the Kokoro voices (a few hundred MB, and on Python 3.13 the ONNX model
with them) so the default voice is ready before you ever queue -- if the console
pauses on `[OldTimeRadio]` lines, that is what it is doing.

**Load the show.** **Workflow → Browse Templates → Extensions → Old-Time
Radio**. Open **`otr_canonical`** and press **Run** -- it runs on any machine. On a Mac open **`otr_mac16_low`**
instead: the canonical's writer is very slow there. (The other entries are the same show preset
for one machine each; see [A workflow pre-set for your
machine](#a-workflow-pre-set-for-your-machine).) (If the gallery lists it but opening it fails, drag
`custom_nodes/ComfyUI-OldTimeRadio/workflows/otr_canonical.json` onto the canvas
instead -- same workflow, and it has happened.) You do not have to change anything: every dropdown already
holds a working value, and the ones set to *roll* pick for themselves, so two runs
in a row give you two different shows.

**Or use it as an app.** Every gallery entry carries the same simple form
(ComfyUI's app view): language, acts, cast, story bank, visual style, then the
video, image, voice, music and writer models, then the My Story fields and the
space saver. **`otr_app`** and the per-machine workflows below open straight
into it, the per-machine ones with their machine's models already chosen;
**View graph** shows the canvas behind it. Fill it in and press Run; the
finished episode plays in the app.

**Wait, then look in `<your ComfyUI output folder>/otr/obs/`.** The first run
downloads the writer, the music model and its text encoder, and the Kokoro
voices -- several GB, listed in [apple/INSTALL.md](apple/INSTALL.md#weights-what-you-do-not-have-to-do)
-- and then writes, casts, performs, scores and cuts an episode.
Later runs skip the download. On a 16 GB NVIDIA card a short episode is minutes;
on CPU it is a long wait, and that is the model working, not a hang. On an 8 GB
card the LTX 2.5 workflows are the same story in hours: a three-act foley
episode took six and a half hours on an RTX 4060, with the progress bars moving
the whole time.

**The canvas shows you almost nothing until the end.** No thumbnail, no player,
no progress picture while it works -- and then a single still from the finished
episode on the last node. The file is the real product and the folder is where
it lives; the still is only there so a finished run does not look like one that
did nothing. The first person outside this project to run it had no still, went
looking in the UI, found nothing, and only then found the files.

That folder is the finish line, and the console tells you what
happened. **`LOUD publish: final episode -> <path>`** names the published
file the moment it lands, and the end-of-run summary repeats it as
**`obs_publish OK -> <path>`**. Every finished episode is published, whatever
its source's rights receipt says: if the receipt did not clear, the line adds
`(rights receipt did not clear: ...)` and the console warns, but the episode is
still in `otr/obs/`. A My Story episode (picked or rolled) is also checked
against its delivery record and fails the run if that cannot be confirmed, so
read the run's own final status too. **No publish line** means the run did not
finish, however green the console looked.
[apple/RUN.md](apple/RUN.md#find-it) has the full reading; for failures go to
[When something goes wrong](#when-something-goes-wrong).

To stop a run, press **Cancel** in the ComfyUI menu (or clear the queue). It
stops at the next step rather than instantly, so a long video beat finishes
first. Nothing is published, and the part-built episode stays in
`otr/episodes/<episode>/`.

**Queue one episode at a time.** The ledger that carries an episode between
nodes is held per process, so two runs in flight can read each other's. On a
machine with more than one GPU, start ComfyUI with `CUDA_VISIBLE_DEVICES` set to
the card you want.

The long form of the install, with the traps: [apple/INSTALL.md](apple/INSTALL.md)
and [apple/RUN.md](apple/RUN.md). To hand the install to an AI agent instead, see
[apple/AGENT_INSTALL.md](apple/AGENT_INSTALL.md).

### The widgets worth touching

All on **OTR_LedgerScriptWriter**. Everything else has a considered default.

| Widget | What it does |
|---|---|
| `episode_title` | Blank, and the show titles itself. Anything you type becomes the title card. |
| `num_characters` | Speaking parts. Ships at 2. |
| `act_count` | `1` for a short show, `3` for a full one with act breaks. Ships at 1. **This is what moves the clock** -- episodes here run about one to four minutes, and three acts is roughly three times the render, not three times the fun. |
| `custom_premise` | A sentence or two of your own. Blank means the source decides. |
| `source_bank` | Where the story comes from. Ships on *roll*, which picks any eligible bank. |
| `visual_style` | How it looks. Ships on *roll*. The ids are in [apple/STYLES.md](apple/STYLES.md). |
| `lemmy_cameo` | Whether a character named Lemmy drops by. Ships on *roll*, about an 11% chance. |
| `episode_language` | One switch. See [apple/MULTILINGUAL.md](apple/MULTILINGUAL.md). |
| `asset_cleanup` | What to delete from the episode's working folder once it is published: `off (keep everything)`, `partial (keep only the text files)` or `full (keep only the published video)` (an episode whose rights receipt did not clear keeps its ledger). Ships **full**: once the episode is in `otr/obs`, its working folder goes. See [Where things land](#where-things-land). |

`episode_title` and `custom_premise` are set on the node in graph view; the app form leaves them off and they stay blank unless you fill them there.

Pin `source_bank` and `visual_style` when you want to compare two runs; a rolled
bank and a rolled style change more than anything else you could adjust.

**Randomize the models.** Three Yes/No switches, all shipped **off**, draw the
models for you. They are meant for cards with 16 GB or more:

| Switch | Node | What it draws |
|---|---|---|
| `roll_video_lanes` | OTR_VideoDirector | One local video lane for the whole episode, in all three video roles. |
| `roll_still_models` | OTR_VideoDirector | One local image model for every still. Nothing is drawn when no video lane uses a still. |
| `roll_audio_engines` | OTR_CastLock | One local voice engine for the whole cast and one local music engine for the theme. |

To narrow a draw, tick lanes under **Video lanes to roll** or models under
**Still models to roll**; with nothing ticked, the draw uses every local model
that runs here. Those two checklists sit at the bottom of the app view with the
language, bank and style checklists, after Space saver.

Cloud engines are never drawn, and neither is anything this machine cannot run:
a lane whose node pack or separate install is missing, one this server's boot
does not allow, or a voice the episode's language does not offer. A lane it
draws downloads its models the first time, as if you had picked it. What was
drawn, from which list and with which seed, is recorded in the ledger
(`video_lane_roll`, `still_model_roll`, `voice_engine_roll`, `music_engine_roll`)
and named in the credits. To replay a draw, start ComfyUI with
`OTR_VIDEO_LANE_SEED`, `OTR_STILL_MODEL_SEED`, `OTR_VOICE_ENGINE_SEED` or
`OTR_MUSIC_ENGINE_SEED` set to the recorded seed; the draw is made inside
ComfyUI, so a variable set anywhere else is not seen. The same seed draws the
same model only while the same models are available to draw from.

**Your own story:** set `source_bank` (Story bank on the form) to
**`my_story`** and fill the My Story boxes: `story_characters`, `story_plot`,
`story_setting` and `story_author` (on the form: who is in it, what happens,
where and when, by). Put `(she)` or `(he)` after a name in
`story_characters` (`Ada (she), the keeper.`) and that role is voiced to match. That bank exists to produce your idea rather than adapt
something. The roll can land on it like any other bank: a run that arrives
with those fields blank writes a standing premise that ships with the pack, so
it always has something to perform, and anything you type wins over it. When
the roll lands on another bank, the boxes are ignored and the log says so.

---

## The guides that ship with it

These user guides ship in the pack, whichever way you installed it. (The
folder name is historical; the guides cover every platform.) The rest of
`apple/` -- plans, bug logs and other development records -- lives only in the
GitHub repository.

| Page | The question it answers |
|---|---|
| [apple/INSTALL.md](apple/INSTALL.md) | How do I get the nodes loading? |
| [apple/AGENT_INSTALL.md](apple/AGENT_INSTALL.md) | Can an AI agent do that install for me? |
| [apple/RUN.md](apple/RUN.md) | Where does the first episode land, and what if it does not? |
| [apple/BANKS.md](apple/BANKS.md) | What kind of episode do I get? |
| [apple/MULTILINGUAL.md](apple/MULTILINGUAL.md) | How does the language switch work? |
| [apple/MACHINES.md](apple/MACHINES.md) | What runs on my machine, and where do the weights come from? |
| [apple/WRITERS.md](apple/WRITERS.md) | Which language model writes the script? |
| [apple/VOICES.md](apple/VOICES.md) | Who speaks, and which engine says it? |
| [apple/MUSIC.md](apple/MUSIC.md) | Why is the theme this genre, and why is there no music? |
| [apple/IMAGE_MODELS.md](apple/IMAGE_MODELS.md) | What draws the still pictures? |
| [apple/VIDEO_MODELS.md](apple/VIDEO_MODELS.md) | How does a beat become moving picture? |
| [apple/STYLES.md](apple/STYLES.md) | How does the episode look? |
| [apple/UPSCALERS.md](apple/UPSCALERS.md) | Why is the upscale step off? |
| [apple/MAC.md](apple/MAC.md) | What is different on Apple Silicon? |
| [apple/ROCM.md](apple/ROCM.md) | What is different on AMD? |
| [apple/RUNPOD.md](apple/RUNPOD.md) | How do I rent a GPU for a lane my card cannot hold? |
| [apple/CLOUD.md](apple/CLOUD.md) | How do I turn on a paid writer? |
| [apple/EXTENDING.md](apple/EXTENDING.md) | How do I add an engine, bank, writer, or language? A video lane that is only new weights is the short case, and it is a dropdown entry rather than a new workflow. |
| [apple/PREFLIGHT.md](apple/PREFLIGHT.md) | Will what I built actually work? |
| [apple/LLM_PREFLIGHT.md](apple/LLM_PREFLIGHT.md) | How do I add a writer LLM? |

The development record -- the bug log, the plan, generated matrices, design
notes -- also lives in `apple/` in the
[GitHub tree](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/tree/main/apple)
but is **not** part of a Manager install (`.comfyignore` excludes it by name).
Nothing in this file depends on it.

---

## What it makes

### The story

Every runnable source bank rolls automatically -- My Story among them, writing the standing premise when you leave its fields blank -- and one dropdown row, `custom_source_bank`, is not a bank but the signpost for adding your own. Each bank is
independent -- its own story pack, its own fetch -- and each fails closed: a bad
source, a context overflow or a broken contract stops the run rather than shipping
a degraded story. The language model writes every line of prose; Python validates,
it never rewrites.

| Bank | Where the story comes from |
|---|---|
| `scifi_news_pro` | A live science feed, turned into science-fiction radio. |
| `media_archive` | Media RSS and archive items, turned into restoration-adventure episodes. |
| `public_domain` | A faithful radio adaptation of a public-domain source text. |
| `shakespeare` | A Folger scene, adapted with the author's own language carried as written. The Folger texts are noncommercial (CC BY-NC), and an episode inherits that. How another language performs that text is in [apple/MULTILINGUAL.md](apple/MULTILINGUAL.md). |
| `original` | No source at all: original fiction seeded from an entropy draw. |
| `my_story` | Your idea, characters, plot and setting. Rolled like any other bank; a blank run writes the standing premise that ships with the pack. |

### The music each bank gets

Every bank has a fixed musical identity, and the composer leads every cue with it.

| Bank | Idiom |
|---|---|
| `media_archive` | small-group jazz quartet, relaxed swing -- brushed drums, walking upright bass, piano, tenor sax |
| `original` | salsa conjunto at 100 BPM, clave-driven -- congas and timbales, montuno, tumbao, brass |
| `public_domain` | Chicago house at 122 BPM, soulful and steady -- TR-707, rolling bass, warm piano chords |
| `scifi_news_pro` | Detroit techno at 128 BPM, hypnotic machine funk -- TR-909, sub bass, detuned stabs |
| `shakespeare` | Elizabethan consort music -- viols, recorders, lute |
| `my_story` | **Yours.** Type it into the `music_style` widget on **OTR_StableAudioTheme**: "gamelan orchestra", "surf rock", "solo cello". Blank means the house radio orchestra. |

`music_style` is honoured on `my_story` only. Every other bank keeps the idiom
in the table above whatever is typed -- the pairings are part of how each bank
sounds, and they are fixed so an episode's music matches where its story came
from.

### The look

The visual styles, rolled or pinned on `visual_style`, live in
[apple/STYLES.md](apple/STYLES.md). `visual_storybased` is minted from the
story rather than loaded from a pack -- which is why you will not find it
among the files in `nodes/visual_styles/`.

**A style only shows where there is a picture to style.** It drives the stills
and the video-diffusion lanes. The procedural lanes the canonical ships
draw their frames from the audio and never read it -- so on a default run the
style is written into the episode's filename and changes nothing you can see.
Switch a video role to a `still_*` or diffusion lane, or pin an image engine,
and the style starts doing its job.

### The engines

The video, image, voice and music layers are each a registry of swappable
engines, chosen per role from dropdowns. Whatever you pick is honoured exactly: a
missing or out-of-memory engine **stops the render with a named error** rather
than swapping in something you did not choose. No engine is ever silently
swapped for another one.

That promise is about ENGINE CHOICE, and it is worth saying where it stops.
Infrastructure failures below the engines do have recovery paths, and they say
so in the log rather than in silence: if `pyloudnorm` cannot measure a master,
the older peak-based mastering runs instead; if no monospace font can be loaded,
the credits fall back to a bitmap font and look worse; if a voice bank cannot
serve the requested gender, casting stamps the line `gender_unservable` and
continues. One of them is sharper than the others: **if the master WAV cannot be
written to disk, the assembler logs it and carries on, but the run cannot
finish** -- the final mux needs that master and stops with a named error
(`master audio missing`; on a foley episode, a missing-file error while it
mixes the bed). The logs, the ledger and the working files stay in
`otr/episodes/<episode>/`. (A master that WAS written but whose identity hash
could not be computed is a different, harmless case: the audio is used as
normal.) Each of those prints what it did; none of them substitutes an engine
you did not pick.

What `otr_canonical` ships, and why:

- **Video:** procedural, audio-reactive lanes -- `viz_mxc_cpu`, `viz_green`,
  `viz_camera` -- one per role. They draw their own frames, download nothing, and
  run on every machine including CPU. Real video diffusion (LTX, Wan, HuMo,
  AnimateDiff, MiniMax H3) and the `still_*` family are all one dropdown away.
- **Images:** `z_image_turbo`, sitting **dormant**. The procedural video
  lanes consume no still, so the image weights are never fetched on a default run.
  Switch a video role to a still-consuming lane and they download then.
- **Voices:** `kokoro` on both slots. It is the only one-click voice on every
  platform, which is why it is the default. The voice engines come with a Manager
  install, except one: the IndexTTS2 voice cloner ships in the GitHub tree only.
  Chatterbox assumes Windows -- it runs in its own venv and installs through a
  PowerShell script with no shell twin. Point `OTR_CHATTERBOX_VENV` at your own
  interpreter to run it elsewhere; nothing here has proven that path.
- **Music:** `stable_audio_3`. Commercially clean and ungated. MusicGen remains
  selectable and is noncommercial.

Audio is the source of truth. The script is written, cast and performed into one
frozen 48 kHz master, and that master defines the timeline; video is rendered to
fit it and muxed in last. The archival copy in `otr/episodes/` keeps that audio
byte-identical; the published copy in `otr/obs/` re-encodes it to AAC for players.

```
source bank -> LedgerScriptWriter -> LedgerFreezeCascade -> CastLock
    -> character voices + announcer + theme  -> SceneSequencer -> AudioEnhance
    -> EpisodeAssembler                                    ==> 48 kHz MASTER (frozen)
    -> VideoDirector / ShotLock -> image prompts -> VideoRenderBatch
    -> SilentComposite -> CaptionBurn -> CreditsRoll -> MasterAudioMux
                                                       ==> final .mp4 in otr/obs/
```

Renders are deterministic for a given request hash, and every episode carries a
ledger (`episode_canon.json`) recording what actually ran.

The engine dropdowns live on **OTR_VideoDirector** (video and image roles),
**OTR_CastLock** (the two voice slots) and **OTR_StableAudioTheme** (music). The
writer dropdowns are on **OTR_LedgerScriptWriter**. You never need every weight
in this workflow: one workflow ships, and its dropdowns decide what it loads.

| role | the canonical ships | what it costs |
|---|---|---|
| video | `viz_mxc_cpu` / `viz_green` / `viz_camera` | nothing -- they draw their own frames |
| images | `z_image_turbo`, dormant | nothing on a default run; those video lanes consume no still |
| voices | `kokoro` on both slots | fetches once, about 0.3 GiB |
| music | `stable_audio_3` | fetches once |
| writer | `comfy_native:gemma4-e2b-it-int8-convrot` (Gemma 4 E2B, run by ComfyUI itself) | fetches once, about 4.8 GiB |

**The image trap.** With the procedural video lanes the `z_image_turbo` default
costs nothing. Pick a `still_*` or `ltx098_low_video` lane and it wakes up: a
19 GB download, and on a 16 GB Mac an out-of-memory. If you did not mean to
spend that, set the three image dropdowns to `sd15` (2 GB, same job) at the
same time. Both fetch themselves; the only thing that changes is which one
you spend.

**The writer is one of the biggest single downloads.** The canonical ships Gemma 4
E2B run by ComfyUI's own loader: ungated, Apache-2.0, one 5.2 GB file, and
measured in episodes at about 63 tokens a second on an 8 GB RTX 4060 and 124 on
an RTX 5080 -- five to twelve times the writers it replaced. The Mac and AMD
workflows ship `Qwen/Qwen3.5-4B` until that path is proven there, and a
CPU-only run with the native writer has not been measured; pick Qwen in both
writer dropdowns for the measured CPU path.
The 16 GB NVIDIA workflows ship the largest one: `smalltide:qwen4-35b-a3b-nvfp4`
(Qwen4-35B-A3B), 47.7 GB to download plus 18.2 GB it writes once, about 118 tokens
a second on an RTX 5080. It is run by [SmallTide](https://github.com/raspy135/SmallTide),
a separate program the pack downloads, starts and stops itself. It needs Windows
and an RTX 30 series or newer card; on Linux pick
`comfy_native:gemma4-12b-int8-convrot` in both writer dropdowns.
[apple/WRITERS.md](apple/WRITERS.md#the-qwen4-writer-and-the-program-that-runs-it)
has the details. A Mac with 24 GB can run the same model: the `otr_mac24_*`
workflows use it through [oMLX](https://github.com/jundot/omlx), a free program you
[install once](apple/WRITERS.md#qwen4-on-a-24-gb-mac), and it is a 23.7 GB download.
[apple/MACHINES.md](apple/MACHINES.md) says which other writers fit
your machine, and the pack refuses before downloading if you pick one that
will not.

---

## A workflow pre-set for your machine

`otr_canonical` names no vendor anywhere and resolves your device at run time,
so it is correct as shipped on NVIDIA, Apple Silicon and CPU. If you would rather
skip the dropdowns, the pack also ships **a generated workflow per machine, right
beside the canonical in Browse Templates** (and in
`custom_nodes/ComfyUI-OldTimeRadio/workflows/`) -- one per card and episode
kind, named `otr_<card>_<kind>`. A 10-15 GB card runs an `otr_8gb_*` one, or
tries an `otr_16gb_*` one at its own risk. Pick one from the menu, drag the file
onto the canvas, or open it with Workflow → Open. Never hand-edit one; each is
the canonical with its dropdowns set, regenerated from it, and checked against
it.

The tiers are named by what the episode is made of. **low** runs the procedural
visualiser lanes and needs no video or image weights at all. **still** generates
one image per beat and animates it (`still_motion`). **video** is real video
diffusion. **foley** is video that generates its own sound, mixed under the
voices; **mime** is the same render as a silent performance -- the video's
own sound carries its beats and the voices and music are muted there.
**animatediff** is SD 1.5 motion driven by the text prompt alone; it mints
no still. Kokoro voices on every workflow; the upscaler is off.

**Each machine-tier preset opens at three acts and three characters, and the hardware proof
behind `shipping` was a one-act episode.** The qualification run smokes every
workflow in a night, which means overriding the act count; the preset itself is
unchanged and is what you get when you open it. Both facts are true and neither
implies the other.

Every pre-set workflow scores with **Stable Audio 3**, the same engine the
canonical opens on -- ungated, and commercially clean. The one exception is
the CPU preset, which scores with **MusicGen**, because Stable Audio 3 declares
CUDA and Metal only. MusicGen is noncommercial (see
[Licence](#licence-and-credits)), so on that preset alone, change the music
dropdown on **OTR_StableAudioTheme** if that matters to you.

Which file to open and what each engine costs:
[apple/MACHINES.md](apple/MACHINES.md).

Every
`shipping` workflow in that table has put a finished episode into `otr/obs/`
on the hardware its row names, all on 2026-09-13, the day 2.0.0 was published:
the 8 GB rows on a physical RTX 4060 laptop, and again on 2026-09-27 from a
clean Node Manager install of 2.3.11 (times below); the 16 GB rows
on an RTX 5080 laptop; the Apple rows on a Mac mini M4 with 16 GB; and the CPU
row on that same 5080 laptop with
ComfyUI started in `--cpu` mode, the card present and unused. `draft` means not
yet promoted -- it is a status, not a verdict on proof: the AMD stills workflow
reads `draft` and has an outside tester's published episode behind it.

What the 8 GB workflows took on that clean install -- an RTX 4060 laptop, the
shipped settings, three acts unless noted, each time including that workflow's
own first-run downloads:

| Workflow | Time |
|---|---|
| `otr_canonical` (one act) | 21 min |
| `otr_8gb_low` | 25 min |
| `otr_8gb_still` | 37 min; 58 min on a longer Shakespeare story |
| `otr_8gb_video` | 46 min; 41 min on a rerun with the models already down |
| `otr_8gb_animatediff` | 1 h 41 min, after installing its node pack |
| `otr_8gb_ltx25_foley` | 6 h 27 min |

The story sets the clock more than the download does: the longer still run drew
47 stills where the shorter one drew 18. LTX 2.5 renders each 3.9-second clip in
about eight and a half minutes on this card, so the `ltx25_*` workflows are an
overnight job here, not a hung one.

`scripts/otr_provision.py` needs the **git clone**: `scripts/` is not in a
Manager install. The saved workflows in `workflows/` need nothing but a pick from
Browse Templates, and the weights a workflow selects download at queue time whenever the pack
can fetch them itself.

A few engines build their graph out of another pack's nodes. Those are ComfyUI
node packs, not Python packages, so `pip` cannot supply them. Install them into
`custom_nodes/` and restart. Nothing the canonical selects needs any of these.
The AnimateDiff lanes -- the workflows `otr_8gb_animatediff.json`,
`otr_16gb_animatediff.json` and `otr_mac16_animatediff.json`, each built from
the matrix row of the same name -- want [ComfyUI-AnimateDiff-Evolved](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved).
That is the only one: every LTX lane, `ltx098_low_video` included, uses nodes
that ship with ComfyUI itself (update ComfyUI if one is reported missing).
If you pick an AnimateDiff lane without its pack, the render stops before
anything downloads, with an error that names the pack and its URL -- and since
2.3.12 the workflow says so the moment it opens: ComfyUI's own missing-node card
names `comfyui-animatediff-evolved`, and its errors panel leads to Node Manager.

---

## Weights, tokens and downloads

**Most engines fetch their own weights** the first time a dropdown selects them
-- either through the engine's own library and the Hugging Face cache, or through
`OTR_WorkflowValidator`, a node inside the workflow that looks at what you actually
picked and pulls only that, before the writer runs. Where a file lands depends on
what kind it is; the first three are ComfyUI registered folders that
`extra_model_paths.yaml` can move:

- **ComfyUI-native weights** -- the default native Gemma writer, and Stable
  Audio 3 with its text encoder -- go in ComfyUI's own `text_encoders` and
  `checkpoints` folders, like any other ComfyUI model.
- **The Qwen4 writer** of the 16 GB workflows lands in the same LLM folder, as
  `Qwen4-35B-A3B-NVFP4`, `Qwen4-35B-A3B-Dflash2` and `smalltide-runtime`. The
  24 GB Mac's is one folder there, `Qwen4-35B-A3B-AppleSilicon-24GB-MLX`.
- **Other writers** (Qwen and the rest) land as ordinary files in
  **`LLM/<org>--<name>/`** under your LLM folder. No symlinks, so Windows never
  asks for Developer Mode; a copy already in the Hugging Face cache keeps working.
- **Kokoro** keeps its files in `TTS/KokoroTTS/` under ComfyUI's models folder.
- **What a library fetches for itself** uses the Hugging Face cache, which this
  pack points at a folder beside your models at startup if you have not set
  `HF_HOME` yourself. If that volume is short of room, set `HF_HOME` **before**
  launching, because setting it later creates a second cache rather than moving
  the first.

The details, and the Windows long-path fallback, are in
[apple/INSTALL.md](apple/INSTALL.md#weights-what-you-do-not-have-to-do).

**You do not need a Hugging Face token to run OTR.** No model in any dropdown is
gated: every writer, voice, music engine and default weight downloads with no
account (the two gated options, `google/gemma-2-2b-it` and `stable_audio_music`,
were removed in 2.3.60).

**Never paste a token into a workflow widget.** No node here asks for one, and a
value saved into a workflow travels with it -- into every workflow you share, every
queue entry, and the metadata of every image you generate. A token in the login
file (`hf auth login`), or in `HF_TOKEN` in the environment that launches
ComfyUI, is the whole setup, and you only need one if you point the pack at a
gated model of your own. The pack reads a token only when a download asks for
it and hands it to that download alone: it does not read the Windows registry
for one and does not export one into the ComfyUI process (it did both through
2.3.64). The login file is the habit to build: it works on every platform.

Nearly every weight fetches itself. The picks that do not are listed in
[apple/MACHINES.md](apple/MACHINES.md); where no manifest exists -- `mesh_stage`
today -- the engine refuses by name before anything else runs, naming what it is
missing and where it expects it.

The script step alone can run on OpenRouter, Google, or Comfy Credits; voices,
music, images and video stay local either way. It costs money and it is off
until you turn it on. [apple/CLOUD.md](apple/CLOUD.md) has the switches.

---

## Where things land

Everything for an episode goes under your ComfyUI output folder:

- `otr/episodes/<episode>/` -- the working files: stems, frames, intermediate
  clips, and the ledger.
- `otr/obs/` -- the **finished, playable episodes**.

The working folders add up fast. `asset_cleanup` on **OTR_LedgerScriptWriter**
tidies each one after its episode is published: `partial` deletes the sound and
the pictures and keeps every text file (ledger, canon, captions, QA), `full`,
the default, deletes the whole folder (an episode whose rights receipt did not
clear keeps its ledger), and `off` keeps everything. None of them
touch `otr/obs/`, and nothing is deleted unless the published copy is there. A cleaned episode can
no longer be frozen into a replay bundle, so pick `off` (or freeze first) if you want one. More
in [apple/RUN.md](apple/RUN.md#saving-disk-space).

The published file is named after what produced it, so a folder of episodes reads
at a glance without opening any of them:

```
<title>_<timestamp>__<style>__<video>__<image>__<tts>__<bank>__<writer>__<music>_final.mp4
```

A lane that renders no stills reports `none` in the image field.

### Continuous 24/7 broadcast (OBS automation)

Run the pipeline as a live generative broadcast: each finished episode loads into OBS as soon as it is published.

**Prerequisites:**

- [OBS Studio](https://obsproject.com/download)
- [Media Playlist Source (OBS plugin)](https://obsproject.com/forum/resources/media-playlist-source.1765/)
- [Directory Sorter for OBS](https://github.com/CodeYan01/directory_sorter_for_obs) (Python script)

**Setup:**

1. Install OBS and the Media Playlist Source plugin.
2. In OBS: **Tools > Scripts > Python Settings**, point to your Python install.
3. Load the `directory_sorter_for_obs` script and point it at `<your ComfyUI output folder>/otr/obs/`.
4. Add a **Media Playlist Source** scene item pointed at the same folder.
5. OBS picks up each new MP4 as the pipeline publishes it.

> **Tip:** If the GPU is saturated by inference, set OBS to encode on the integrated GPU (QSV AV1 or HEVC) so the stream stays smooth.

---

## When something goes wrong

**The whole OldTimeRadio category is missing.** That is never a missing library
-- each node loads in its own try/except, so a missing library costs one node and
prints `[OldTimeRadio] Skipped '<name>': <reason>`. A total absence means the pack
is in the wrong folder or ComfyUI crashed during startup before any node loaded.

**One node is missing.** Find that `Skipped` line in the console; it names the
library. Install it into ComfyUI's own interpreter.

**The render stops naming a missing class.** Read what the error asks for.
`ADE_*` classes belong to a node pack: the AnimateDiff lanes need
ComfyUI-AnimateDiff-Evolved, and the message names it -- install it and restart.
`LTXV*` classes ship with ComfyUI itself, and that error says to update ComfyUI:
yours is older than those nodes. [apple/RUN.md](apple/RUN.md#when-something-goes-wrong)
has the same split.

**The render stops naming a missing file.** The lane needs weights that do not
fetch themselves. The message names the file; it never quietly substitutes
another. [apple/MACHINES.md](apple/MACHINES.md) says where it comes from.

**It refuses before downloading, saying the writer will not fit.** You picked a
language model bigger than your card's ceiling. Pick a smaller one.

**No mp4, and the log mentions ffmpeg or ffprobe.** You need both binaries. The
`imageio-ffmpeg` wheel that comes down with the requirements ships only ffmpeg.
If yours lives somewhere unusual, set `OTR_FFMPEG` to the binary's full path.

**`neither kokoro backend is installed` at the first voice line.** Python 3.10 to
3.12 run Kokoro on torch and serve every admitted language. Python 3.13
runs Kokoro through `kokoro-onnx` on the CPU (or on CUDA by itself when
`onnxruntime-gpu` is installed) and speaks every language; the
Mandarin and Japanese libraries install with the pack (if they went missing:
`pip install jieba pypinyin cn2an ordered-set`, `pip install fugashi jaconv unidic-lite`). Python 3.14 has no Kokoro build yet and is refused. The message names
the exact pip line. An English episode can use Bark instead, except on a 16 GB
Mac where Bark is a memory hazard. Non-English rows admit Kokoro -- the only
local voice they admit -- and the hosted voices Google TTS and ElevenLabs
(your own account and key). A full non-English episode on
3.14 through a hosted voice has not been run.

**On a Mac, a 19 GB download starts the moment you queue.** The image dropdowns
still say `z_image_turbo` while the video lane you picked consumes a still. Set
the image dropdowns to `sd15` first.

**The episode plays but has no captions.** No ffmpeg on this machine can burn
text: captions need the `ass` filter (libass) and libx264. When your usual
ffmpeg lacks them, the caption step switches to the one the `imageio-ffmpeg`
wheel bundles (0.8.1 ships ffmpeg 9.0 with both), so this only happens when
that one lacks them too. Homebrew split its formula: plain `ffmpeg` has no
libass, so on a Mac `brew install ffmpeg` does not fix this, while
`ffmpeg-full` has it but installs off the PATH -- point `OTR_FFMPEG` at
`/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg` to use it. `pip install -U
imageio-ffmpeg` also fixes it. The console says `CAPABILITY GAP on this host` and names what is
missing. The episode is finished and correct otherwise -- it is not
re-rendered, because a host's missing filter is not worth throwing an episode
away. On Windows `winget install Gyan.FFmpeg` carries both, and on Linux a
static build does.

**It ran, but nothing showed up in ComfyUI.** The last node draws one still
from the finished episode; nothing else in the workflow draws anything, and the
still is skipped rather than retried if it cannot be made. Either way the
episode is a file: look in `<your ComfyUI output folder>/otr/obs/` for the
finished `.mp4`, and in `otr/episodes/<episode>/` for the working files it was
built from. If you run ComfyUI in Docker, that is whichever host folder you
mapped to ComfyUI's output directory.

**Still stuck?** Open an issue at
[github.com/jbrick2070/ComfyUI-OldTimeRadio/issues](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/issues)
with the console from the end backwards -- the `[OldTimeRadio]` lines and the
last error are what identify it.

**An LTX 2.5 workflow on an 8 GB card has run for hours.** That is its pace, not
a hang: about eight and a half minutes per clip on an RTX 4060, six and a half
hours for a three-act foley episode. As long as the progress bars keep moving,
leave it.

**It finished but nothing is in `otr/obs/`.** Find the publish line in the
console first. Every finished episode is published, so a missing file means the
run did not finish (or `OTR_OBS_DIR` points somewhere other than the folder you
are watching). No publish line at all means a real failure:
read the console from the end backwards for the first error, and if it has been
quiet for more than five minutes after the downloads finished, it is not going
to finish.

**Two GPUs, and it measured the wrong one.** Launch ComfyUI with
`CUDA_VISIBLE_DEVICES` set so the card you want is the only one it sees. The
pack reads VRAM from CUDA device 0, so a box whose device 0 is an integrated or
smaller card gets sized against that one.

**`BUG-LOCAL-098` on a second queue.** Restart ComfyUI and queue again. The
check caught bitsandbytes silently falling back to fp16 on a reload, and refused
the wrongly-quantized model rather than rendering with it.

---

## The one thing to know before you run it

**Some episodes hand a line to the wrong character.** A character may claim a
job that belongs to someone else, or -- rarest and most obvious -- address
themselves by name. It is uncommon and it does not break a render, but it is
real, and it is the one limitation that changes whether you want this at all.
The automatic fix made episodes worse on a 12B model, the largest a 16 GB card
holds, so it ships off; on a much larger model the switch is
`JUDGE_ATTRIBUTION` in `nodes/_otr_ledger_clean.py`.

**AMD has a receipt.** An outside tester ran
`otr_amd_still.json` end to end on a Radeon AI PRO R9700
(RDNA4) under ROCm 7.2 on Ubuntu 24.04, 2026-09-14, with no edits to the workflow,
and published a finished episode. Nobody on the project owns a Radeon, so what
is proven is the still tier on that one card: RDNA3, Windows and an 8 GB AMD
workflow are still unmeasured. `otr_amd_still` ships `draft` because `status`
records promotion, not proof.
[apple/ROCM.md](apple/ROCM.md) has the workflow, the lab notes, a five-minute
probe that downloads nothing, and the open questions. The first episode off a
Radeon earns its author the AMD column in
[apple/MACHINES.md](apple/MACHINES.md).

---

## Adding to it

You can add an **engine**, a **source bank**, a **writer LLM**, or an
**episode language**. A writer LLM is one catalog row, and every workflow's
writer dropdown offers it after a restart with no workflow edit; a workflow
changes only when the row becomes the one it selects.
[apple/EXTENDING.md](apple/EXTENDING.md) is the recipe,
[apple/LLM_PREFLIGHT.md](apple/LLM_PREFLIGHT.md) is the writer-LLM page,
and [apple/PREFLIGHT.md](apple/PREFLIGHT.md) is the checklist, and the rule
underneath both is the same one the rest of the pack lives by: **green tests are
not a lane.** The proof is one real render through `otr_canonical` that lands a
file in `otr/obs/`.

Adding a bank uses `scripts/otr_check.py`, so it wants the git clone.

Development runs under a sibling QA harness, the
[ComfyUI Custom Node Survival Guide](https://github.com/jbrick2070/comfyui-custom-node-survival-guide):
a machine-readable bible of bugs distilled from this project's live incidents,
with a regression suite that runs against the pack after every change. Only bugs
that actually failed in a real run get in.

---

## Workflow sources and acknowledgments

Several lanes run a recipe that someone else worked out and published first.
This section credits them by name, links the exact file each one came from, and
says what the pack took from it. The adapter beside each lane carries the
detail in its comments.

**Workflows and recipes the pack follows:**

| Creator | Source | What the pack reused or adapted |
|---|---|---|
| ByteDance | [AnimateDiff-Lightning: `comfyui/animatediff_lightning_workflow.json`](https://huggingface.co/ByteDance/AnimateDiff-Lightning/blob/main/comfyui/animatediff_lightning_workflow.json) | The Lightning lane's graph: its loader and sampler settings (8 steps, cfg 1.0, euler, sgm_uniform) and its layout with no LoRA. |
| Lightricks | [ComfyUI-LTXVideo: `ltxvideo-i2v-distilled.json`](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/864ffa6183ba39a9d799c465465d157f7cf93ba0/example_workflows/low_level/ltxvideo-i2v-distilled.json) (removed upstream in January 2026; linked at its last version) and [LTX-Video: `configs/ltxv-2b-0.9.8-distilled.yaml`](https://github.com/Lightricks/LTX-Video/blob/main/configs/ltxv-2b-0.9.8-distilled.yaml) | The distilled sigma schedule, offered as an opt-in setting on the 8 GB LTX lane. |
| Black Forest Labs | [flux-3-image-klein-comfy: `workflows/flux3_klein_int8_t2i.json`](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy/blob/main/workflows/flux3_klein_int8_t2i.json) (gated: sign in and accept the licence on Hugging Face) | The FLUX 3 Klein still recipe: 16 steps, cfg 1.0, euler, simple, with ModelSamplingFlux. |
| Comfy-Org | [Template `image_moss_image_t2i`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_moss_image_t2i.json) | The MOSS-Image graph, and its 25-step recipe (cfg 2.5, er_sde, simple), which runs with `OTR_MOSS_LORA=off`. |
| lvladikov | [MOSS-SFT-Distill-4step-LoRA](https://huggingface.co/lvladikov/MOSS-SFT-Distill-4step-LoRA) (Apache-2.0) | The MOSS-Image recipe the workflows run: 4 steps, cfg 1, euler, on the LoRA's own four noise levels. |
| Comfy-Org | [Template `image_qwen_image_2_1_t2i`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_qwen_image_2_1_t2i.json) | The Qwen-Image 2.1 recipe: int8 ConvRot model, 25 steps, cfg 1, euler, simple. |
| Comfy-Org | [Template `image_krea2_turbo_t2i_int8`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_krea2_turbo_t2i_int8.json) | The Krea 2 Turbo recipe: int8 ConvRot model, 8 steps, cfg 1, euler, simple, with the prompt zeroed out as the negative. |
| Comfy-Org | [Template `image_ideogram4_t2i`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_ideogram4_t2i.json) | The local Ideogram 4 graph, its canvas arithmetic, and the three-key caption schema from its magic-prompt subgraph. |
| Comfy-Org | [Template `llm_gemma4_text_gen`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/llm_gemma4_text_gen.json) | The Comfy-native Gemma 4 writer: a stock CLIPLoader feeding core TextGenerate. |
| Comfy-Org | [Templates `audio_stable_audio_3_medium`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/audio_stable_audio_3_medium.json) and [`audio_stable_audio_3_medium_base`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/audio_stable_audio_3_medium_base.json) | The reference for Stable Audio 3's settings, one recipe per checkpoint. |
| Comfy-Org | [Template `audio_stable_audio_example`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/audio_stable_audio_example.json) (Stable Audio 1.0) | Stable Audio 3's sampler pair: dpmpp_3m_sde_gpu with exponential, at 100 steps. |
| Comfy-Org | [Template `api_ltx2_5_i2v`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/api_ltx2_5_i2v.json) | The cloud LTX 2.5 lane's defaults: Fast mode, 8 seconds, 1920x1080, 25 fps, sound on. |
| Comfy-Org | [Template `video_humo`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_humo.json), announced in [HuMo and Chroma1-Radiance support](https://blog.comfy.org/p/humo-and-chroma1-radiance-support) | The HuMo lane's graph and sampler recipe: 6 steps, cfg 1.0, uni_pc, simple, shift 8 with the lightx2v distill LoRA. |
| Comfy-Org | [Blueprint "Image to Model (Hunyuan3d 2.1)"](https://github.com/Comfy-Org/ComfyUI/blob/master/blueprints/Image%20to%20Model%20(Hunyuan3d%202.1).json) | The mesh stage's node layout and its shift of 1. |
| Comfy-Org | [Blueprint "Text to Image (NetaYume Lumina)"](https://github.com/Comfy-Org/ComfyUI/blob/master/blueprints/Text%20to%20Image%20(NetaYume%20Lumina).json) and [`comfy_extras/nodes_lumina2.py`](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_lumina2.py) | The Lumina engine's system prompts, copied word for word, and the way it composes them into the text encoder. |
| Comfy-Org | [`comfy_extras/nodes_minimax_h3.py`](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py) and [`nodes.py`](https://github.com/Comfy-Org/ComfyUI/blob/master/nodes.py) in ComfyUI core | Two small functions, copied so they run without ComfyUI loaded: MiniMax H3's frame-count alignment and the body of RepeatLatentBatch. |

**Node packs, weights and graphs that made a lane possible:**

- **Kosinkadink** -- [ComfyUI-AnimateDiff-Evolved](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved),
  the node pack the AnimateDiff lanes build their graphs from.
- **Kijai** -- hosts the 14B HuMo weights in
  [WanVideo_comfy_fp8_scaled](https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled)
  and the lightx2v distill LoRA in
  [WanVideo_comfy](https://huggingface.co/Kijai/WanVideo_comfy), which the
  HuMo lane downloads. His Wan 2.2 and SVI Pro native example was studied while
  planning the video lanes; no public link was recorded for it, and nothing from
  it ships.
- **amao2001** -- the community
  [HuMo native unlimited workflow](https://github.com/amao2001/ganloss-latent-space/blob/main/workflow/2025-09-27%20video_humo_native_unlimited_workflow.json),
  the reference for running HuMo landscape at 832x480, which the wide HuMo
  variant uses. Its sliding-window length technique was studied and not adopted.

If your work shaped a lane and it is missing here, open an issue and it will be
added.

---

## Licence and credits

The pack is [MIT](LICENSE). It is built on ComfyUI and the open-weight LTX, Wan,
HuMo, AnimateDiff, Z-Image-Turbo, Lumina, Kokoro, Stable Audio,
Qwen and Gemma ecosystems, plus the optional MOSS-Image (with lvladikov's
4-step LoRA), Chatterbox, Bark, MusicGen and IndexTTS2 engines, SmallTide with RadixArk's Qwen4 build for the
16 GB writer, and oMLX with Omko's Qwen4 build for the 24 GB Mac -- thanks to all
of their authors. The workflows
and recipes the lanes follow are credited by name, with links, in
[Workflow sources and acknowledgments](#workflow-sources-and-acknowledgments).

**Third-party pieces that ship inside the pack**, each with its licence and a
provenance record beside it: a copy of [misaki](https://github.com/hexgrad/misaki)'s
phonemizer modules (Apache-2.0, `nodes/_otr_audio_engines/_misaki/`), and
spaCy's small English pipeline `en_core_web_sm` 3.7.1 by Explosion (MIT,
`nodes/_otr_audio_engines/_spacy_model/`), which Kokoro's English voices use
for tokenizing and tagging. The model's files are a byte-for-byte copy of the
published release, so nothing is downloaded or installed for it.

**The shipped defaults are not a blanket commercial clearance.** A few optional,
off-by-default pieces carry restricted terms:

- `flux_gen1` (Flux.1-dev) -- BFL non-commercial licence.
- `flux3_klein` (FLUX 3 Image Klein) -- FLUX Kommunity License: free to use, and
  outputs are commercial-use only for a Qualifying User (under US$5M annual revenue
  with affiliates). BFL's repos are gated, so the pack fetches byte-identical files
  from a pinned, ungated mirror; see `apple/FLUX3_KLEIN_LICENSE_ATTESTATION.md`.
- `qwen_image_21` (Qwen-Image 2.1) -- Qwen Research License: non-commercial use only; any
  commercial use needs a separate licence from Qwen. The pack does not ship the weights; it
  fetches them on first use from Comfy-Org's public repackage; see
  `apple/QWEN_IMAGE_21_LICENSE_ATTESTATION.md`.
- `krea2_turbo` (Krea 2 Turbo) -- Krea 2 Community License: commercial use only while you and
  your affiliates earn under US$1M a year, and whoever runs it must keep reasonable content
  filtering or human review in place. The pack does not ship the weights and adds no filter
  of its own; it fetches them on first use from Comfy-Org's public repackage; see
  `apple/KREA2_LICENSE_ATTESTATION.md`.
- `ideogram4_local` -- non-commercial model agreement. The pack does not ship the
  weights; it fetches them on first use from Comfy-Org's public Ideogram-4
  repackage on Hugging Face, under that agreement.
- `h3_low_video` / `h3_low_audio_in` (MiniMax H3) -- a personal, non-transferable
  authorization the maintainer obtained directly from MiniMax. It does not carry to
  your install.
- The AnimateDiff lanes are declared not commercially clean. The haunted
  lane's motion module publishes no licence grant at all; fine for personal use,
  not cleared for commercial redistribution.
- `musicgen` and `indextts2` carry non-commercial terms; `bark`'s are unconfirmed.
- Several heavier video lanes -- `ltx25_*`, the `humo*` family, `mesh_stage`
  -- also declare themselves not commercially clean in their adapters. Read each model's own licence.
- The `shakespeare` bank adapts Folger Digital Texts, which are CC BY-NC.

Review the exact source, engine and weight licences before commercial use. A
successful render is not a licence receipt.

---

## The Lemmy easter egg

Every so often a character named **Lemmy** makes a cameo -- a small tribute
carried across the project's generations. Born of the machine, still loud on the
airwaves.

---

## Known failures

None at the tip of `main`.
[apple/known-failures.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/apple/known-failures.md)
(in the GitHub repository; it is not part of the installed pack) explains why the expected-failure set is kept empty on purpose -- a failing
test is fixed or deleted with its feature, never parked. Tests that need
downloaded weights, voice references or optional language packs fail on a
machine that does not have them yet; that is the machine, not the code. If
something fails for you in practice, open an issue with the episode's ledger
attached.
