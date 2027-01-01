# Which machine runs what

Every figure here is read from the code that uses it, so this page cannot drift from what the pack actually does.

Three questions, in the order people ask them.

## Which workflow do I open?

**On a first run, open the canonical.** It names no vendor anywhere and resolves your device at run time, it is the otr_canonical entry in Browse Templates, and it fetches no video or image weights -- which is why every machine below can run it. The one exception is a Mac: start with `workflows/otr_mac16_low.json`, because the canonical's writer runs on the CPU there and is very slow. The per-machine rows are a STEP UP once that has worked: each one is the canonical with its dropdowns pinned to heavier lanes, so the first queue on one of them downloads whatever those lanes need.

| Your machine | Open this | Also install |
|---|---|---|
| Anything, to start | `workflows/otr_canonical.json` (Workflow &rarr; Browse Templates &rarr; Extensions &rarr; Old-Time Radio) | nothing |
| 8 GB NVIDIA -- RTX 4060 / 3070 / 2080 class | `workflows/otr_8gb_video.json` | nothing |
| 16 GB+ NVIDIA -- RTX 5080 / 4080 / 3090 class. On Linux also pick `comfy_native:gemma4-12b-int8-convrot` in both writer dropdowns: the writer this one ships needs Windows and an RTX 30 series card or newer | `workflows/otr_16gb_video.json` | nothing |
| Mac 16 GB -- Apple Silicon, unified memory. With 24 GB or more, `workflows/otr_mac24_video.json` has a bigger writer and a better picture model, and needs [oMLX installed first](WRITERS.md#qwen4-on-a-24-gb-mac) | `workflows/otr_mac16_video.json` | nothing |
| AMD ROCm -- Windows or Linux -- and read "What the words mean" at the foot of this page before trusting any AMD cell | `workflows/otr_amd_still.json` | nothing |
| CPU only -- no GPU at all | `workflows/otr_cloud_low.json` | nothing |

Every machine needs **ffmpeg and ffprobe** on PATH, and Linux needs one monospace TTF installed for burned captions.

If you change a dropdown yourself, these are the only picks that need anything beyond this pack. Everything not listed here runs on what you already have.

| If you select | Install |
|---|---|
| `animatediff15_lightning_video` | ComfyUI-AnimateDiff-Evolved |
| `animatediff15_v3_haunted_video` | ComfyUI-AnimateDiff-Evolved |

## Will this engine run on my machine?

**Video -- procedural, no video weights**

| dropdown | how you get it | size | 8 GB NVIDIA | 16 GB+ NVIDIA | Mac 16 GB | AMD ROCm | CPU only |
|---|---|---|---|---|---|---|---|
| `still_flat` | nothing | -- | fits | **proven** | **proven** | ? | ? |
| `still_motion` | nothing | -- | **proven** | **proven** | **proven** | **proven** | ? |
| `still_pan` | nothing | -- | **proven** | **proven** | **proven** | ? | ? |
| `still_word` | nothing | -- | fits | measured | **proven** | ? | ? |
| `viz_camera` | nothing | -- | fits | **proven** | **proven** | ? | ? |
| `viz_green` | nothing | -- | fits | **proven** | **proven** | ? | ? |
| `viz_mxc_cpu` | nothing | -- | **proven** | **proven** | **proven** | **proven** | ? |
| `viz_mxc_mandala` | nothing | -- | fits | **proven** | fits | ? | ? |

**Video -- hosted, no weights but you supply the key**

| dropdown | how you get it | size | 8 GB NVIDIA | 16 GB+ NVIDIA | Mac 16 GB | AMD ROCm | CPU only |
|---|---|---|---|---|---|---|---|
| `cloud_ltx25_audio_in` | none | -- | key | key | key | key | key |
| `cloud_ltx25_foley_plus` | none | -- | key | key | key | key | key |
| `cloud_seedance_2` | none, **but see below** | -- | key | key | key | key | key |
| `cloud_vidu_q2_pro_fast_720p` | none | -- | key | key | key | key | key |
| `cloud_wan_i2v` | none | -- | key | key | key | key | key |
| `cloud_wan_i2v_audio` | none | -- | key | key | key | key | key |
| `google_omni_video` | none | -- | key | key | key | key | key |

**Video -- local diffusion**

| dropdown | how you get it | size | 8 GB NVIDIA | 16 GB+ NVIDIA | Mac 16 GB | AMD ROCm | CPU only |
|---|---|---|---|---|---|---|---|
| `animatediff15_lightning_video` | **auto** | 3.1 GiB | fits | fits | **proven** | ? | not offered |
| `animatediff15_v3_haunted_video` | **auto** | 3.6 GiB | **proven** | **proven** | not offered | ? | not offered |
| `mesh_stage` | manual | 4.6 GiB | fits | fits | not offered | ? | not offered |
| `humo17_high_audio_in_portrait` | **auto** | 12.6 GiB | **OOM** | **proven** | not offered | ? | not offered |
| `humo17_high_audio_in_wide` | **auto** | 12.6 GiB | **OOM** | **proven** | not offered | ? | not offered |
| `ltx098_low_video` | **auto** | 16.1 GiB | **proven** | **proven** | **proven** | ? | not offered |
| `razzle_ltx_8gb` | **auto** | 16.1 GiB | fits | fits | fits | ? | not offered |
| `ltx25_foley_blackwell` | **auto** | 24.2 GiB | ? | ? | not offered | ? | not offered |
| `ltx25_audio_in_16gb` | **auto** | 25.4 GiB | ? | ? | not offered | ? | not offered |
| `ltx25_audio_in_8gb` | **auto** | 25.4 GiB | ? | ? | not offered | ? | not offered |
| `ltx25_foley_16gb` | **auto** | 25.4 GiB | ? | ? | not offered | ? | not offered |
| `ltx25_foley_8gb` | **auto** | 25.4 GiB | ? | ? | not offered | ? | not offered |
| `ltx25_high_video` | **auto** | 25.4 GiB | measured | measured | not offered | ? | not offered |
| `ltx25_low_video` | **auto** | 25.4 GiB | ? | ? | not offered | ? | not offered |
| `ltx25_mime_16gb` | **auto** | 25.4 GiB | ? | ? | not offered | ? | not offered |
| `ltx25_mime_8gb` | **auto** | 25.4 GiB | ? | ? | not offered | ? | not offered |
| `humo14_high_audio_in_portrait` | **auto** | 26.7 GiB | **OOM** | **proven** | not offered | ? | not offered |
| `humo14_high_audio_in_wide` | **auto** | 26.7 GiB | **OOM** | **proven** | not offered | ? | not offered |
| `ltx25_audio_in_24gb` | **auto** | 32.5 GiB | ? | ? | not offered | ? | not offered |
| `ltx25_foley_24gb` | **auto** | 32.5 GiB | ? | ? | not offered | ? | not offered |
| `ltx25_mime_24gb` | **auto** | 32.5 GiB | ? | ? | not offered | ? | not offered |
| `h3_low_video` | **auto** | 39.0 GiB | **OOM** | **proven** | not offered | ? | not offered |
| `h3_low_audio_in` | **auto** | 39.5 GiB | **OOM** | fits | not offered | ? | not offered |

**Image -- local**

| dropdown | how you get it | size | 8 GB NVIDIA | 16 GB+ NVIDIA | Mac 16 GB | AMD ROCm | CPU only |
|---|---|---|---|---|---|---|---|
| `sd15` | **auto** | 2.0 GiB | fits | **proven** | **proven** | ? | too slow |
| `lumina_image` | **auto** | 10.0 GiB | **OOM** | **proven** | not offered | ? | not offered |
| `flux3_klein` | **auto** | 10.3 GiB | **proven** | **proven** | not offered | ? | not offered |
| `flux3_klein_ref` | **auto** | 10.3 GiB | **proven** | **proven** | not offered | ? | not offered |
| `moss_image` | **auto** | 12.7 GiB | **proven** | **proven** | ? | ? | not offered |
| `flux_gen1` | **auto** | 16.1 GiB | **OOM** | **proven** | not offered | ? | not offered |
| `qwen_image_21` | **auto** | 16.1 GiB | ? | **proven** | not offered | ? | not offered |
| `krea2_turbo` | **auto** | 17.3 GiB | ? | **proven** | not offered | ? | not offered |
| `z_image_turbo` | **auto** | 19.3 GiB | **proven** | **proven** | not offered | **proven** | not offered |
| `ideogram4_local` | **auto** | 27.5 GiB | **no** | **proven** | not offered | not offered | not offered |

**Image -- hosted**

| dropdown | how you get it | size | 8 GB NVIDIA | 16 GB+ NVIDIA | Mac 16 GB | AMD ROCm | CPU only |
|---|---|---|---|---|---|---|---|
| `cloud_flux_pro` | none | -- | key | key | key | key | key |
| `cloud_krea_2_turbo` | none | -- | key | key | key | key | key |
| `cloud_nano_banana_2` | none | -- | key | key | key | key | key |
| `cloud_seedream_2` | none | -- | key | key | key | key | key |
| `google_image` | none | -- | key | key | key | key | key |
| `ideo` | none | -- | key | key | key | key | key |

**Voice and music -- local**

| dropdown | how you get it | size | 8 GB NVIDIA | 16 GB+ NVIDIA | Mac 16 GB | AMD ROCm | CPU only |
|---|---|---|---|---|---|---|---|
| `kokoro` | **auto** | 0.3 GiB | **proven** | **proven** | **proven** | **proven** | **proven** |
| `musicgen` | **auto** | 2.2 GiB | **proven** | **proven** | measured | ? | **proven** |
| `chatterbox` | own installer (Windows) | 3.0 GiB | not offered | fits | not offered | not offered | not offered |
| `stable_audio_3` | **auto** | 3.5 GiB | **proven** | **proven** | **proven** | ? | not offered |
| `bark` | **auto** | 4.2 GiB | **proven** | **proven** | **OOM** | ? | too slow |
| `indextts2` | own installer (Windows) | 11.1 GiB | not offered | **proven** | not offered | not offered | not offered |

**Voice and music -- hosted**

| dropdown | how you get it | size | 8 GB NVIDIA | 16 GB+ NVIDIA | Mac 16 GB | AMD ROCm | CPU only |
|---|---|---|---|---|---|---|---|
| `cloud_elevenlabs` | none | -- | key | key | key | key | key |
| `google_lyria` | none | -- | key | key | key | key | key |
| `google_tts` | none | -- | key | key | key | key | key |
| `sonilo` | none | -- | key | key | key | key | key |

**Upscale**

| dropdown | how you get it | size | 8 GB NVIDIA | 16 GB+ NVIDIA | Mac 16 GB | AMD ROCm | CPU only |
|---|---|---|---|---|---|---|---|
| `off` | nothing | -- | **proven** | **proven** | **proven** | ? | ? |
| `spandrel_esrgan` | **auto** | 0.1 GiB | fits | **proven** | measured | ? | ? |
| `rtx_vsr` | **pip** | 0.5 GiB | measured | ? | not offered | not offered | not offered |

**Writer (the LLM that writes the script)**

| dropdown | how you get it | size | 8 GB NVIDIA | 16 GB+ NVIDIA | Mac 16 GB | AMD ROCm | CPU only |
|---|---|---|---|---|---|---|---|
| `unsloth/Llama-3.2-3B-Instruct` | **auto** | 6.0 GiB | fits | fits | fits | ? | ? |
| `Qwen/Qwen3.5-4B` | **auto** | 8.7 GiB | **proven** | **proven** | **proven** | ? | ? |
| `google/gemma-4-E2B-it` | **auto** | 9.5 GiB | **proven** | **proven** | **OOM** | ? | ? |
| `google/gemma-4-E4B-it` | **auto** | 14.9 GiB | measured | **proven** | **tight** | ? | ? |
| `google/gemma-4-12b-it` | **auto** | 22.3 GiB | measured | **proven** | **no** | ? | ? |
| `mistralai/Mistral-Nemo-Instruct-2407` | **auto** | 22.8 GiB | **no** | **proven** | **no** | ? | ? |
| `Qwen/Qwen3.8-27B` | **auto** | 51.7 GiB | **no** | **24 GB+** | **no** | ? | ? |

## Where do the manual weights come from?

Only the picks below still need a hand step.

### A package that installs with the pack

Not a weight file: the engine's runtime ships inside a pip package that `requirements.txt` declares for the platforms it exists on (Windows and Linux x86-64), so a registry or Manager install already has it and nothing is fetched at run time (the Comfy Registry forbids a node pack installing packages then). If it is missing anyway -- a git clone that skipped `pip install -r requirements.txt` -- run the line once with ComfyUI's own Python, never a system pip. A box without the package keeps rendering: the composite says so in its report and uses `off`.

| If you select | If it is missing, run once with ComfyUI's own Python |
|---|---|
| `rtx_vsr` | `python -m pip install "nvidia-vfx>=0.2,<0.3"` |

### No manifest ships for these

This pack cannot fetch them, and no table here can tell you the filename, because the engine chooses it. Select one anyway and it refuses by name before anything else runs, naming what it is missing and where it expects it. It never quietly substitutes another.

* `mesh_stage`

## What the words mean

**How you get the weights.** Three things do the fetching for an **auto** row, and
none of them is a script you have to run: the engine's own library pulls it
through the Hugging Face cache, `OTR_WorkflowValidator` -- a node inside the
workflow -- downloads it at queue time, or the engine fetches its own pinned file
when it loads (Real-ESRGAN). NVIDIA RTX VSR is a **pip** row: its `nvidia-vfx`
package is declared in the pack's requirements for the platforms NVIDIA builds
it for, so it installs with the pack and nothing is fetched at run time (a node
pack may not install packages then, Comfy Registry standards). A **manual** row may still have a helper in
`scripts/`, but `scripts/` is not in the registry bundle, so from a normal
install it is a step you take by hand and it is labelled as one.

**auto** -- fetched on first use, no account and no
token; just pick it and run. **GATED** -- fetches itself, but only after you
accept a licence on the model page and set `HF_TOKEN`. **manual** -- you fetch
it yourself; the section above lists every manual pick and how to get its files. **pip** -- the engine's runtime ships inside a Python package the pack's
requirements declare for the platforms it exists on; nothing to fetch or place.
**none** -- no weights at all. *no lane* -- the engine is registered but no
provisioning lane is declared for it, so nothing will fetch it for you.

**own installer** -- installs through its own script rather than the model
provisioner; **(Windows)** marks the three whose installer is PowerShell with no
`.sh` twin, so on Linux and macOS there is no install path today. That is
packaging, not hardware -- writing the shell installer is what clears it. **nothing** -- pure code; there is nothing to obtain.

Sizes are GiB, summed from the real artifact bytes in the fetch manifests where
a lane carries them, otherwise the figure the fetcher's own pick list states.

**What a machine cell means, and read this before you read one.** Each cell
answers TWO questions in order.

* **not offered** -- this engine's declaration does not list that backend, so
  nothing here claims it works there. It is a statement about RECEIPTS, **not
  about your hardware and not about the menu**: several of these have run on
  that hardware, and the dropdown is built from the whole registry, so the
  engine IS still selectable on that machine. What protects you is not a hidden
  filter -- it is that an engine which cannot run stops the render with a named
  error instead of quietly substituting something else. Moving a cell out of
  this state is a declaration change plus a receipt, not a purchase.
* **too slow** -- offered on a CPU-only box in principle, kept off it because it
  is not practical there.
* Otherwise the engine IS offered, and the word is the memory verdict:
  **proven** (a PUBLISHED EPISODE used it), measured (it ran on that hardware
  in a lab test and worked, but no episode has ever used it), fits (nothing
  blocks it and the arithmetic says it fits -- nobody has run it at all),
  **OOM** (expect to exhaust memory), **?** (offered, nobody has measured it).
  **24 GB+** appears only in the "16 GB+ NVIDIA" column and means what it
  says: too big for a 16 GB card, fine on the 24 GB end of that same column.
  It exists because that column spans the 5080 and the 3090, and a writer can
  land between them.

**The proven/measured split IS the test plan.** "measured" is precisely the list
of engines to close next, and the distinction was earned: a first pass called
both states "proven", which put engines in the same column as ones that had
carried a whole episode. Note also that an episode's FILENAME records only its
dominant video lane, so counting receipts from filenames under-reports -- one
published episode here ran viz_camera, viz_mxc_cpu and viz_green together.

**The AMD column is the weakest one here, and it is weak by construction.** The
ROCm workflows declare `device_backend: "cuda"`, because that is how ROCm
presents itself to torch -- so every CUDA lane reads as offered there, and the
column is really answering "is this vendor-locked or sidecar-locked?" rather
than "has this been run on AMD?". So treat an unmarked AMD cell as the absence
of a hard blocker, nothing more.

**AMD HAS A RECEIPT, and this paragraph used to deny it.** An outside tester ran
`otr_amd_still.json` end to end on a Radeon AI PRO R9700
(32 GB, RDNA4 / gfx1201) under ROCm 7.2 on Ubuntu 24.04 and published a finished
episode, with no edits to the workflow -- commit `0fc0fb90`, 2026-09-14, pack commit
`0b38424`. Four engines are marked **proven** there from their own artifacts
rather than their summary: `viz_mxc_cpu`, `still_motion`, `kokoro` and
`z_image_turbo`. Their music line was ambiguous, so no music engine is marked.
What that receipt does NOT cover, and still reads **?**: RDNA3, Windows, the
8 GB AMD workflow, and every lane past the still tier. It is also 100+ commits
old and the widget tier has regenerated the workflows since, so what is proven
is that the PIPELINE and the engines that workflow selects run on ROCm -- not
that
today's file byte-for-byte has been through a Radeon.

**On a Mac, OOM is a HARD MACHINE REBOOT, not a failed render** -- unified
memory has no separate pool to exhaust. That is why the Mac column is worth
reading before you pick, and why an unmeasured **?** there deserves more caution
than the same mark on a discrete card.

**Where a hosted key goes.** The cell says **key**. How you enter it is the
heading of the README. Google and OpenRouter: `google.secret` /
`openrouter.secret`, or a path in the matching `*_api_key.location` file.
Comfy Cloud: sign into the app. A Comfy key file is only for a headless
box. Never paste a key into a workflow.

---

*This page is generated. To change it, edit `scripts/otr_dropdown_matrix.py` in the GitHub tree and run it -- `scripts/` is not part of an installed copy, so there is nothing here to hand-edit.*
