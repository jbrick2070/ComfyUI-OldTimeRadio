---
hide:
  - navigation
  - toc
---

# Old Time Radio

<div class="otr-hero" markdown>

[![A frame from The Shivering Gauge: two men over developing tanks in a film lab, drawn in the storybook-engraving style, with a speaker-labeled caption burned in.](../../assets/otr_episode_still.jpg)](https://youtu.be/AOn21EG9u-U)

<p class="otr-tagline"><strong>Radio dramas nobody has heard before, written, cast, scored, drawn and cut on your own machine, inside ComfyUI.</strong></p>

[Hear a complete episode first (ninety seconds)](https://youtu.be/AOn21EG9u-U){ .md-button .md-button--primary }
[Install it](../../apple/INSTALL.md){ .md-button }

</div>

> *"Good evening. This is SIGNAL LOST."*

That is how every episode opens. What follows is a script written on your own
machine from tonight's news, a public-domain story, a scene of Shakespeare,
your own idea, or nothing at all; a cast of neural voices and an announcer; a
theme composed in the musical style of wherever the story came from; pictures to
watch while you listen; burned captions; and a credit roll. One workflow, one
press of **Run**, and a finished `.mp4` lands in your output folder.

Everything runs on your own machine: you need no account, no API key and no
paid service. Which engines your machine can run is in
[Which machine runs what](../../apple/MACHINES.md). A default run reaches the
internet only for the first model download and for the public news feeds some of
the story banks read. Paid cloud options exist for people who want them, and
each one stays off until you turn it on.

## Three steps to a first episode

<div class="otr-grid otr-steps">
<div class="otr-card"><div class="otr-card-body">
<strong>Install the pack</strong>
In ComfyUI, open <b>Extensions -&gt; Node Manager</b>, search for <b>old time radio</b> and click <b>Install</b>. Install ffmpeg, then restart ComfyUI.
<p><a href="../../apple/INSTALL.md">The full install guide</a></p>
</div></div>
<div class="otr-card"><div class="otr-card-body">
<strong>Open the workflow</strong>
<b>Workflow -&gt; Browse Templates -&gt; Extensions -&gt; Old-Time Radio</b>, then open <code>otr_canonical</code> and change nothing. On a Mac, open an <code>otr_mac16_</code> workflow instead.
<p><a href="workflows.md">Every saved workflow</a></p>
</div></div>
<div class="otr-card"><div class="otr-card-body">
<strong>Press Run</strong>
The first run downloads several GB of models. Your episode is an <code>.mp4</code> in <code>otr/obs/</code> under your ComfyUI output folder.
<p><a href="../../apple/RUN.md">Your first episode, step by step</a></p>
</div></div>
</div>

## Where the stories come from

Leave the story fields blank and the pack rolls a show of its own. Pick a bank
to choose the kind of episode:

| Bank | Where the story comes from |
|---|---|
| `scifi_news_pro` | A live science feed, turned into science-fiction radio. |
| `media_archive` | Media RSS and archive items, turned into restoration-adventure episodes. |
| `public_domain` | A faithful radio adaptation of a public-domain source text. |
| `shakespeare` | A Folger scene, adapted with the author's own language carried as written. |
| `original` | No source at all: original fiction seeded from a random draw. |
| `my_story` | Your idea, characters, plot and setting. |

Each bank has its own musical identity too, from a jazz quartet to Elizabethan
consort music. [Story banks](../../apple/BANKS.md) and [Music](../../apple/MUSIC.md)
say more.

## It speaks your language

English, Español, Português, Italiano, Français, हिन्दी, 日本語 and 中文. One
`episode_language` switch carries the writing, the voices and the captions.
[Languages](../../apple/MULTILINGUAL.md) says how each one performs.

## What it runs on

| Your machine | What to expect |
|---|---|
| NVIDIA, 16 GB or more | Minutes for a one-act show. Every default is proven here. |
| NVIDIA, 10 to 15 GB | Minutes. Run the default workflow as shipped. |
| NVIDIA, 8 GB | Minutes for the default workflow. The LTX 2.5 video lanes run here too, in hours rather than minutes. |
| Apple Silicon, 16 GB | It runs, in tens of minutes, from an `otr_mac16_` workflow. Read [Apple Silicon](../../apple/MAC.md) first. |
| Apple Silicon, 24 GB or more | The same, or an `otr_mac24_` workflow with a bigger writer and a better picture model, once [oMLX is installed](../../apple/WRITERS.md#qwen4-on-a-24-gb-mac). |
| AMD | It runs on Linux with ROCm. [AMD](../../apple/ROCM.md) has what is proven and what is still open. |
| No GPU at all | Slow, but it works. Start ComfyUI with `--cpu`, and read the [full README](../../README.md#the-engines) first. |

You also need about 25 GB of free disk. [Which machine runs what](../../apple/MACHINES.md)
has the details, and the [workflow gallery](workflows.md) has saved workflows
set up for particular machines.

## Find your way around

- **New here?** [Install](../../apple/INSTALL.md), then [Your first episode](../../apple/RUN.md).
- **Using an AI coding agent?** Hand it [Install with an AI agent](../../apple/AGENT_INSTALL.md).
- **Want to change how it sounds or looks?** [Voices](../../apple/VOICES.md),
  [Music](../../apple/MUSIC.md), [Visual styles](../../apple/STYLES.md),
  [Image engines](../../apple/IMAGE_MODELS.md) and [Video engines](../../apple/VIDEO_MODELS.md).
- **Want to add an engine, a bank or a writer?** [Adding to OTR](../../apple/EXTENDING.md).
- **Want everything on one page?** [The full README](../../README.md).

Every guide on this site is read from the repo when the site builds, so what you
read here is what ships.
