# Your first episode

The short version: open the canonical workflow, press **Run**, wait. You do not
have to choose anything. Every dropdown already has a working value, and the ones
set to *roll* pick for themselves, so two runs in a row give you two different
shows.

---

## Open the workflow

**Workflow → Browse Templates → Extensions → Old-Time Radio**.
Start with **`otr_canonical`**. That is the canonical workflow: it names no
vendor anywhere and resolves your GPU at run time, so the same file is correct on
NVIDIA, on Apple Silicon and on CPU. **On a Mac, start with `otr_mac16_low`
instead**: the canonical's writer runs on the CPU there and is very slow.
(Dragging `workflows/otr_canonical.json` onto the canvas loads the same file.)

If you would rather have a workflow pre-set for your hardware, the other entries in
the same list are exactly that -- the canonical with its dropdowns set for one
machine (`otr_8gb_still`, `otr_16gb_video`, `otr_mac16_low`, `otr_mac24_low`, ...).
[MACHINES.md](MACHINES.md#which-workflow-do-i-open) names the one for your machine.

**Want the simple form instead of the node graph?** Open **`otr_app`** from the
same list. It opens in ComfyUI's App Mode: one form with every choice on the
right and a **Run** button, no nodes. The per-machine workflows open the same way.

**Keep it in your Apps tab.** Save it once (**Workflow → Save**, any name). ComfyUI
saves an App Mode workflow as `<name>.app.json` and lists it in the **Apps** tab on
the left sidebar, so next time it is one click away. A node pack cannot add itself
to that tab; the save is what puts it there. (Checked on ComfyUI frontend 1.61.)

## Press Run

The first run downloads several GB of models (what, and where it lands:
[INSTALL.md](INSTALL.md#weights-what-you-do-not-have-to-do)) and
then writes, casts, performs, scores and cuts an episode. Later runs skip the
download.

Expect a first episode to take a while — the writing pass alone is a local
language model producing a full script before a single frame is drawn. On a
16 GB NVIDIA card a short episode is minutes, not seconds; on CPU it is a long
wait, and that is the model, not a hang. On an 8 GB card the LTX 2.5 workflows
take hours (a three-act foley episode measured six and a half hours on an RTX
4060), and the progress bars keep moving the whole time.

## Find it

```
<your ComfyUI output folder>/otr/obs/
```

That is where a finished episode lands — the `.mp4`, with its audio mixed,
captions burned and credits rolled. The working files for each run live one level
up in `otr/episodes/<episode>/` if you want the stems.

**If nothing is in `otr/obs/`, read the end of the console before concluding
anything.** Two different questions have two different answers there:

- **Did the run finish?** ComfyUI's own result says so: a failed run ends in
  an error that names the node that stopped it
  (`!!! Exception during processing !!!` in the console, a red node on the
  canvas). Read that, not the absence of an error you were expecting.
- **Was a copy published?** Two lines say so, at two moments. The instant a
  copy lands, `LOUD publish: final episode -> <path>` names it. At the very end
  the node's summary repeats the outcome as `obs_publish OK -> <path>`. Every
  finished episode is published whatever its source's rights receipt says: when
  the receipt did not clear, the summary line adds `(rights receipt did not
  clear: <reason> -- published anyway)` and the console warns, but the file is
  still in `otr/obs/`.

A **My Story** episode -- whether you picked the bank or the roll landed on
it -- is also checked against its delivery record, and fails the run
(`DeliveryContractError`) if that record cannot be confirmed. A run that stops
AFTER the copy landed -- the same My Story gate
finding that the episode's delivery record cannot be confirmed or that the
ledger does not name the published file, or a Cancel pressed in the last
seconds -- never prints the end-of-run summary: the file in `otr/obs/` is
complete, and the `LOUD publish` line is the record of it. No publish line of either kind means the run stopped
before publishing, however green the console looked.

---

## The widgets worth touching

Everything else has a considered default. These are the ones that change the
show, all on the **OTR_LedgerScriptWriter** node unless noted.

| Widget | What it does |
|---|---|
| `episode_title` | Leave it blank and the show titles itself. Whatever you type becomes the title card. |
| `num_characters` | How many speaking parts. Ships at 2. |
| `act_count` | 1 for a short one, 3 for a full show with act breaks. Ships at 1. |
| `custom_premise` | A sentence or two of your own. Blank means the source bank decides. |
| `source_bank` | Where the story comes from — ships on *roll*, which picks any eligible bank. |
| `visual_style` | How it looks — ships on *roll*, which picks any of them. |
| `episode_language` | One switch for writing, Kokoro casting, caption labels/wrapping/fonts, and audience-facing credits. See [MULTILINGUAL.md](MULTILINGUAL.md). |
| `asset_cleanup` | What to delete from the episode's working folder once it is published. Ships **full**. See [Saving disk space](#saving-disk-space). |

`episode_title` and `custom_premise` are set on the node in graph view; the app form leaves them off and they stay blank unless you fill them there.

**There is no ONE seed for the episode.** The two director nodes each carry
a `seed_mode` and a `request_seed` widget for their own lane, but there is no
sampler node and no single knob that reproduces a whole show. What makes a
run reproducible is the frozen ledger, not a number you set. If you want two
comparable runs, pin `source_bank` and `visual_style` instead.

Two of those ship on **roll** on purpose: the canonical is meant to hand you a
different show each time you press Run. Pin them when you want to compare two
runs, because a rolled bank and a rolled style change more than anything else you
could adjust.

## Making a multilingual episode

Set `episode_language` on **OTR_LedgerScriptWriter**. Keep the voice engines
on **Kokoro**. The admitted rows, the voice pools, and how Shakespeare and
Public Domain perform in another language are in
[MULTILINGUAL.md](MULTILINGUAL.md).

## Saving disk space

An episode's working folder in `otr/episodes/<episode>/` holds every stem,
still and clip the run made, and it adds up fast. `asset_cleanup` on
**OTR_LedgerScriptWriter** tidies it once the episode is published:

- **off (keep everything)** -- nothing is deleted.
- **partial (keep only the text files)** -- the sound and the pictures go
  (video, audio, images); the ledger, the canon, the treatment, the manifests,
  the captions and the QA reports stay.
- **full (keep only the published video)** -- the default. The whole episode
  folder goes -- except that an episode whose source's rights receipt did not
  clear keeps its ledger, which holds that receipt (everything else still
  goes).

All three leave `otr/obs/` alone. Nothing is deleted unless the published copy
is on disk there, so an episode with no published copy is never cleaned.
A file Windows has
open is skipped and named in the log, never forced.

**The one thing you give up:** a `partial` or `full` episode can no longer be
frozen into a replay bundle, because the freeze needs the master WAV and the
stills. Freeze it first, or run it `off`. A workflow saved before Space saver
existed opens with the default too, so it runs `full` unless you change it. The
ledger records what was removed
under `asset_cleanup_receipt`.

## Writing your own story

Set `source_bank` to **`my_story`** and put your premise in `custom_premise`.
The dropdown lists bank *ids*, so `my_story` is the value you pick -- there is no
"My Story" entry. That bank exists to take your idea and produce it, rather than
adapting something.

The roll can also land on it on its own (since 2026-09-13). A run that gets
there with every creative field blank writes a standing premise that ships with
the pack rather than refusing, so an unattended overnight run is safe. One typed
word beats it.

## Changing what renders it

The engine dropdowns live on **OTR_VideoDirector** (video and images),
**OTR_CastLock** and the voice nodes (speech), and **OTR_StableAudioTheme**
(music). The canonical ships:

- **Video:** procedural lanes that draw their own frames -- nothing to
  download, and they work on every machine including CPU.
- **Images:** Z-Image-Turbo, sitting **dormant**, because those three video lanes
  consume no still. Switch one to a still-consuming lane and the image weights
  download then.
- **Voices:** Kokoro, on every slot. It is the only one-click voice on every
  platform, which is why it is the default.
- **Music:** Stable Audio 3.

Before you change one, check it against your machine in
[MACHINES.md](MACHINES.md#will-this-engine-run-on-my-machine) -- it says what runs where, how big the
download is, and whether it needs another node pack.

Or let the pack draw them. Three Yes/No switches, all shipped off and meant for
cards with 16 GB or more, sit above the pickers they replace in the app view:
**Randomize video (16 GB+)** and **Randomize stills (16 GB+)** on
OTR_VideoDirector, and **Randomize audio (16 GB+)** on OTR_CastLock. Each
draws one local model for the whole episode from the ones this machine can run,
downloading it the first time as if you had picked it. To narrow the video or
still draw, tick models in **Video lanes to roll** or **Still models to roll**
at the bottom of the app view; tick none to draw from all of them. The credits name what was
drawn, and the ledger records the seed that replays it.

---

## When something goes wrong

**The render stops naming a missing class.** Read what the error asks for.
If it names a node pack -- the AnimateDiff lanes need ComfyUI-AnimateDiff-Evolved
-- install it into `custom_nodes/`, restart, try again. If it says to update
ComfyUI -- every LTX lane uses nodes that ship with ComfyUI itself -- your
ComfyUI is older than those nodes: update it. [MACHINES.md](MACHINES.md#which-workflow-do-i-open)
lists which lanes are which.

**The render stops naming a missing file.** Nearly every lane fetches its own
weights, so this is a download that could not complete (offline, out of disk, a
Hugging Face outage), or one of the few picks
[MACHINES.md](MACHINES.md#where-do-the-manual-weights-come-from) lists as a hand
download. The error names the file; it never quietly substitutes a different one.

**It refuses before downloading, saying the writer will not fit.** You picked a
language model bigger than your card's ceiling. Pick a smaller one -- the writer
column in [MACHINES.md](MACHINES.md#will-this-engine-run-on-my-machine) shows which fit your machine.

**No mp4, and the log mentions ffmpeg or ffprobe.** See
[INSTALL.md](INSTALL.md#ffmpeg-and-ffprobe) -- you need both binaries, and the bundled
wheel supplies only one of them.

**Captions are blank boxes on Linux.** Install a monospace TTF.

**It finished but nothing is in `otr/obs/`.** Find the publish lines first
(`LOUD publish`, then the `obs_publish` summary) -- see [Find it](#find-it).
Every finished episode is published, whatever its rights receipt says, so a
missing file means the run did not finish (or `OTR_OBS_DIR` points elsewhere).
No publish line is a real failure: read the console from the end
backwards for the first error.
