# Apple Silicon

It works, and the short version is that you do not have to do anything special.
Install as in [INSTALL.md](INSTALL.md), open a Mac graph, press Run. Every
Mac graph has published an episode on a Mac mini M4 / 16 GB:

```
workflows/otr_mac16_low.json          procedural lanes, no weights
workflows/otr_mac16_still.json        sd15 stills with motion
workflows/otr_mac16_video.json        ltx098 video diffusion
workflows/otr_mac16_animatediff.json  SD 1.5 motion from the prompt
```

A Mac with 24 GB or more has four of its own. They are the same four with a much
bigger writer, Qwen4-35B-A3B, and a newer picture model, MOSS-Image. The writer needs
[oMLX installed first](WRITERS.md#qwen4-on-a-24-gb-mac):

```
workflows/otr_mac24_low.json
workflows/otr_mac24_still.json
workflows/otr_mac24_video.json
workflows/otr_mac24_animatediff.json
```

The 16 GB graphs run on a bigger Mac too, and need nothing installed.

Start with `otr_mac16_low` if you want the fastest proof that it works at all.
Each is the canonical with Mac-appropriate dropdowns already saved. The
canonical itself also runs, but its writer runs on the CPU here, at about one
token a second against about seven for the writer these ship, so the script alone
can take an hour or more.

(Each graph is generated from the row of the same name in
`config/workflow_matrix.json`.)

What runs on a Mac and what does not is the **Mac 16 GB** column in
[MACHINES.md](MACHINES.md). That table is generated from the same data the code
uses, so it is the one to trust; this page is only the things that are different
*because* it is a Mac.

---

## The one warning that matters

**An out-of-memory on Apple Silicon can take the machine down, not just the
render.** Unified memory means the GPU allocation and the system's are the same
pool, so an overcommit does not fail politely the way a discrete card's does —
it can reboot you.

This is why the Mac column is conservative, and why lanes that merely *fit* on a
16 GB NVIDIA card read as **not offered** here. They are not omissions.

## The writer is the memory hog, not the video

Counter-intuitive but consistently true: the lane most likely to push a 16 GB Mac
over is the language model writing the script, not anything that draws pixels.
The 16 GB Mac graphs enforce a **10 GB ceiling** on it for that reason, and ship
`Qwen/Qwen3.5-4B` unquantized. The 24 GB graphs' writer holds about 15 GB while it
writes, and is gone before the voices and pictures start.

**Close other applications before a run.** A browser with many tabs is a real
factor on a 16 GB machine, and it is the cheapest thing you can change.

## Images

The Mac still and video graphs mint stills and ship **SD 1.5** for it --
`otr_mac16_still` and `otr_mac16_video` — one 2 GB checkpoint, ungated, no
account, fetched on first use. `otr_mac16_low`, the one to start with, draws its
own frames and never fetches an image model at all. `otr_mac16_animatediff`
renders from the prompt alone and fetches its own weights on first use, about
3 GB. What it cannot fetch is the ComfyUI-AnimateDiff-Evolved node pack: that is
code, so install it from Node Manager yourself and restart ComfyUI.
[MACHINES.md](MACHINES.md#which-workflow-do-i-open) lists every pick that needs it.

The 24 GB graphs paint with **MOSS-Image** instead: a 12.7 GB download, ungated, no
account, fetched on first use, on ComfyUI's own nodes. It needs ComfyUI v0.42.0 or
newer and takes 30 to 60 seconds a picture on an M6 Mac mini; `sd15` in the three
image dropdowns is the quick way back. It has not been tried on a 16 GB Mac.

Z-Image-Turbo is what the canonical graph uses and is a ~19 GB download; leaving it
selected on a Mac with a still-consuming video lane starts that download. If you
did not mean to, that is the usual cause.

## Video

The Mac graph ships **procedural lanes** -- they draw their own frames and
download nothing. Every `still_*` lane is proven here too, plus the
AnimateDiff Lightning lane.

**LTX 0.9.8 is a swap, not a default.** It is real video diffusion and it is
proven on Apple Silicon, but selecting it starts a ~16 GiB download. It is
image-to-video, so it consumes the SD 1.5 still — which the Mac graph already
selects, so that half costs you nothing extra.

## Python and voices

3.12 or earlier runs Kokoro on torch and speaks every row. 3.13 runs Kokoro
through `kokoro-onnx` on the CPU automatically and speaks every language; the
Mandarin and Japanese libraries install with the pack (the repair lines, if an
install lost them: `pip install jieba pypinyin cn2an ordered-set`, `pip install
fugashi jaconv unidic-lite`). 3.14 has no Kokoro build and is refused
rather than half working. Details in [INSTALL.md](INSTALL.md#python-versions) and
[MULTILINGUAL.md](MULTILINGUAL.md).

Kokoro is the shipped voice on every platform. The cloning engines need a
Windows-only installer and are not available here.

## Fonts

Captions and credits need a real font. macOS has plenty, so this is normally a
non-issue — unlike Linux, where a headless image often has none.

---

## The receipts behind this page

Every row above is backed by a named run on a physical Mac mini M4 / 16 GB: the
the shipping graphs, the AnimateDiff re-tests, and the MPS decode fix that came
out of them. The lab notebook in the GitHub tree holds the evidence —
[apple/MAC_PORTABILITY_GUIDE.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/apple/MAC_PORTABILITY_GUIDE.md) (every measurement and dead end behind the rows
above). It does not ship in a Manager install, and it does not need to:
what you need to run OTR on a Mac is above this line.
