# Image engines -- what draws the picture

Every beat of the episode shows something. The **image engine** is the model that
draws that still picture; the video lane then takes the still and makes it move.

Every local engine is one-click: pick it and it fetches itself. That is the
only part of this page most people need.

And before any of it: **on the shipped canonical graph the image pick does
nothing at all.** That is not a fault, and the section after next explains it.

---

## Where the control is

Three dropdowns, all on **OTR_VideoDirector**:

| Widget | The still it draws |
|---|---|
| `announcer_image_model` | The announcer beats -- the voice that opens and closes the show |
| `music_image_model` | The music beats |
| `character_image_model` | The character beats -- the shots that carry a face |

`OTR_ImageDirector` has no image-model dropdowns of its own. It reads these
three, so there is one place to set them, not two. If you go looking on the
image node for a model dropdown, that is why you cannot find one.

---

## First check whether a picture is being drawn at all

These video lanes draw their own frames and never touch the still. If the
role you care about is on one of them, its image engine sits idle, nothing
downloads, and changing the pick changes nothing:

`viz_camera`, `viz_green`, `viz_mxc_cpu`, `viz_mxc_mandala`,
`animatediff15_lightning_video`, `animatediff15_v3_haunted_video`

The `viz_` lanes say so in the dropdown itself -- the canonical's saved
value reads `viz_mxc_cpu (16:9) (audio-reactive, no scene image)`. The
AnimateDiff lanes animate from their own checkpoint instead.

**The canonical graph has all three video roles on `viz_` lanes.** It also has
all three image slots set to `z_image_turbo`, and that engine is dormant there:
no weights are fetched, because nothing will ask it for a picture. Switch one
video role to a lane that does consume a still -- `still_flat`, `still_motion`,
`still_pan`, `still_word`, any of the LTX or Wan or HuMo lanes, or a hosted
video lane -- and the image engine for *that role* wakes up and its download
happens then.

This is also the answer to "why did my first run take 20 GB". A `still_` lane
paired with `z_image_turbo` fetches about 19 GiB before it can draw anything.

---

## The engines you can pick

The dropdown lists them by their plain id, which
is exactly what you see below.

### Local -- runs on your own machine

| Dropdown | Download | Fetches itself? | What it is |
|---|---|---|---|
| `sd15` | 2.0 GiB | **yes** | Stable Diffusion 1.5. The small one, and the only local engine proven on a 16 GB Mac (a 24 GB one runs `moss_image`). Native 512; the pack fits every request down to 768 on the long side, because past that it starts drawing two heads. |
| `z_image_turbo` | 19.3 GiB | **yes** | The canonical graph's saved pick, and the AMD graph's -- the one with a Radeon receipt. Eight steps a still, so it is quick once the weights are down -- but they are among the largest downloads here; only Ideogram's fp8 set is bigger. |
| `lumina_image` | 10.0 GiB | **yes** | Lumina-Image 2.0. Opt-in; no shipped graph selects it. Fetches the ungated Comfy-Org split set on first use, same path as `sd15` -- a 5.2 GB model, a 5.2 GB text encoder and the 0.3 GB VAE it shares with `z_image_turbo` (10.0 GiB in all). |
| `flux_gen1` | 16.1 GiB | **yes** | FLUX.1-dev. Its licence is non-commercial. |
| `flux3_klein` | 10.3 GiB | **yes** | FLUX 3 Image Klein (BFL, released 2026-10-15), text-to-image only for now: 16 steps, no guidance. **The still engine in every 8 GB NVIDIA graph and the 24 GB foley graph (2026-10-18; the 16 GB graphs moved to `moss_image` on 2026-10-19); needs ComfyUI v0.41.0 or newer.** About 21 s a still on an RTX 4060 8 GB. Its licence is the FLUX Kommunity License: free for non-commercial use, and outputs may be used commercially only if you and your affiliates earn under US$5M a year ([attestation](FLUX3_KLEIN_LICENSE_ATTESTATION.md)). The int8 set (5.8 GB model, 4.9 GB Qwen3-VL encoder, 0.3 GB VAE) comes from an ungated mirror pinned to BFL's exact bytes, because BFL's own repos need a Hugging Face login. Plain `flux3_klein` paints from text alone; its reference mode is the separate `flux3_klein_ref` below. |
| `flux3_klein_ref` | 10.3 GiB (the same files) | **yes** | FLUX 3 Klein with reference pictures ALWAYS on (2026-10-20): every character still is painted from that character's portrait -- or the photos a person gave the character -- plus the portraits of the others in the frame, through core's ReferenceLatent, so faces hold from beat to beat. Same files, recipe and licence as `flux3_klein`. **Selected for character stills in `otr_16gb_foley_flux3_ref` and its open-weights twin `otr_16gb_foley_open_flux3_ref` (ffmpeg 1080p, no RTX VSR; what Radio Play Studio's My Story runs); every other graph lists it and keeps its own pick.** Never drawn by a random roll. At most three references a still (measured: the 3-act My Story demo of 2026-10-20 on an RTX 5080 Laptop 16 GB, both leads from reference pictures). |
| `moss_image` | 12.7 GiB | **yes** | MOSS-Image SFT (OpenMOSS-Team), text-to-image only: **four steps since 2026-12-31**, with lvladikov's 4-step LoRA at the noise levels it was trained on, cfg 1, euler. **The still engine in every 16 GB NVIDIA graph and every 24 GB Mac graph (NVIDIA: operator 2026-10-19, by eye, after a same-scene, same-style A/B against `flux3_klein`: Klein's faces carried big black smudges he did not like); needs ComfyUI v0.42.0 or newer.** Apache-2.0, so its outputs carry no commercial restriction. Fetches Comfy-Org's ungated repackage on first use: the 5.4 GB int8 SFT model, the 7.3 GB Qwen3.5-9B w4a8 text encoder and the 0.25 GB small Flux 2 VAE, plus the 0.6 GB LoRA from [its author's own repo](https://huggingface.co/lvladikov/MOSS-SFT-Distill-4step-LoRA) (Apache-2.0 too, ungated). Comfy's prompt upsampler is not used (the pack writes its own full caption). Measured on an RTX 5080 Laptop 16 GB, twelve prompts from published episodes at 1472x832 with the models already loaded: 4.0 s a still, against 39 s for the 25-step recipe the same day. On a 24 GB M6 Mac mini: about 60 s at that size and 30 s at 832x480, loading included. That recipe (Comfy's own template: 25 steps, cfg 2.5, er_sde) is still there: set `OTR_MOSS_LORA=off` before starting ComfyUI, and `OTR_MOSS_STEPS` / `OTR_MOSS_CFG` / `OTR_MOSS_SAMPLER` / `OTR_MOSS_SCHEDULER` tune it. |
| `qwen_image_21` | 16.1 GiB | **yes** | Qwen-Image 2.1 (Alibaba Qwen, released 2026-09-20), text-to-image only for now: Comfy's own template recipe, 25 steps, cfg 1, euler. Opt-in; no shipped graph selects it, and it serves all three picture slots (announcer, character, music) like every other engine. **Needs ComfyUI v0.37.0 or newer.** Its licence is the Qwen Research License: **non-commercial use only**, and commercial use needs a separate licence from Qwen ([attestation](QWEN_IMAGE_21_LICENSE_ATTESTATION.md)). Fetches Comfy-Org's ungated repackage on first use: the 7.3 GB int8 model, the 9.4 GB Qwen3-VL-8B int8 text encoder (dropped before sampling) and the 0.7 GB VAE. Comfy's prompt rewriter is not used (the pack writes its own full caption). Measured on an RTX 5080 Laptop 16 GB with no out-of-memory: about 13 to 18 s a 1024 still (87 s the first time the files are read from disk), about two minutes at native 2048, so it is slower than `flux3_klein` and `moss_image`. Edit and native-transparency modes are not wired. |
| `krea2_turbo` | 17.3 GiB | **yes** | Krea 2 Turbo (Krea, released 2026-06-22), text-to-image only: Comfy's own template recipe, 8 steps, cfg 1, euler. Opt-in; no shipped graph selects it, and it serves all three picture slots like every other engine. Side by side on the pack's own prompts it was strongest at anime, cartoon looks and lettering, and weakest at staying in an old print style (it turned an engraving into a photo). **Needs ComfyUI v0.30.0 or newer.** Its licence is the Krea 2 Community License: commercial use only while you and your affiliates earn under US$1M a year, and whoever runs it must keep reasonable content filtering or human review in place ([attestation](KREA2_LICENSE_ATTESTATION.md)). Fetches Comfy-Org's ungated repackage on first use: the 13.5 GB int8 model and the 0.25 GB Qwen-Image VAE, plus the 4.9 GB Qwen3-VL-4B text encoder that `flux3_klein` already uses. Comfy's prompt enhancer and the style LoRAs are not used (the pack writes its own full caption). Measured on an RTX 5080 Laptop 16 GB: about 17 to 19 s a 1472x832 still, so it is slower than `moss_image`. Proven there on 2026-12-31 with a full published episode, 57 stills and no out-of-memory. Not the same engine as `cloud_krea_2_turbo`, which paints through a paid partner API. |
| `ideogram4_local` | 27.5 GiB | **yes** | Typography specialist -- built for the `still_word` card, where the script's own words go on screen. Measured at about 95 seconds a card against `z_image_turbo`'s 12, and its licence is non-commercial. An RTX 50-series card fetches the 16.4 GiB nvfp4 set instead of the fp8 one. |

### Hosted -- no weights, you supply an account

| Dropdown | Provider |
|---|---|
| `cloud_flux_pro` | Comfy partner |
| `cloud_krea_2_turbo` | Comfy partner |
| `cloud_nano_banana_2` | Comfy partner |
| `cloud_seedream_2` | Comfy partner |
| `ideo` | Comfy partner (Ideogram) |
| `google_image` | Google directly, with your own API key |

These download nothing and use no video memory. They cost money instead, per
picture. [CLOUD.md](CLOUD.md) covers the keys and how to set them.

Every hosted row checks credentials at the same point in the pipeline: per
still, while the dispatcher renders each shot -- which is after the script is
written and the voices are recorded. Picking `google_image` over a Comfy
partner row does not buy you an earlier warning; set the key you need before
you queue, whichever hosted row you use.

### `+ Add Custom Model`

The last entry in the dropdown is not an engine. It is the door to naming one of
your own. Declare it on **`OTR_VideoDirector`**, in its `custom_models_json` --
the same box that maps the video roles also maps the image roles, e.g.
`{"music_image_model": "my_engine"}`. That one declaration is what the queue
check reads and what the render uses: `OTR_VideoDirector` resolves the image
sentinel to your engine id before `OTR_ImageDirector` ever sees it (since
2026-10-14).

`OTR_ImageDirector` also carries a `custom_models_json`. It is read only when a
`+ Add Custom Model` image pick reaches it unresolved -- a policy built without
`OTR_VideoDirector`. In the shipped graphs, leave it as `{}`.

Pick the sentinel and leave that role out of the mapping, and the queue refuses
it before anything renders, naming the slot. That holds even when the role's
video lane takes no still: the asset check resolves every image pick before it
skips the ones no lane consumes, so declare it or pick from the dropdown.

---

## Which ones download themselves

All nine local engines: **`sd15`**, **`z_image_turbo`**, **`lumina_image`**,
**`flux_gen1`**, **`ideogram4_local`**, **`flux3_klein`**, **`moss_image`**, **`qwen_image_21`** and **`krea2_turbo`**. Pick any of them and a node inside the
graph fetches it at queue time -- no account, no token, no script to run.
`moss_image` is what the 16 GB NVIDIA and 24 GB Mac graphs ship and `flux3_klein` what the 8 GB ones ship, so
the default NVIDIA path downloads itself; `flux_gen1` and `ideogram4_local` joined the list on
2026-09-29. None of them ever quietly substitutes another model.

[MACHINES.md](MACHINES.md#will-this-engine-run-on-my-machine) has the per-machine grid -- which of these
has actually been run on 8 GB, on 16 GB, on a Mac, on CPU, and which will run out
of memory.

---

## Three roles, three engines

The three slots are independent. Nothing makes you set them the same, and every
shipped graph setting them the same is a convenience, not a rule.

Where that earns its keep: put `ideogram4_local` on the one role whose lane is
`still_word` and leave the other two on something quicker, and you pay the slow
typography engine only for the cards that need lettering. Or run the character
role on a bigger local engine and the announcer and music beats on `sd15`, which
is a fraction of the download and a fraction of the time.

Each role mints on the model picked for that role. A slot that is present but
blank fails loudly -- it never borrows the engine from the slot next to it.

---

## When something goes wrong

In the order it actually happens.

**Nothing downloaded and the picture never changes when I change the engine.**
Your role's video lane draws its own frames. See
[First check whether a picture is being drawn at all](#first-check-whether-a-picture-is-being-drawn-at-all)
-- this is correct behaviour, not a miss.

**It stops at Run with a download error.** An image weight could not be
fetched -- offline, out of disk, or a Hugging Face outage. The run stops at
queue time, before the writer or any model loads, and nothing is substituted.
Fix the cause and press Run again.

**A hosted pick failed partway through.** No credentials. Every hosted row --
`google_image` included -- discovers this at the same point, when the dispatcher
tries to draw that still. [CLOUD.md](CLOUD.md).

**Two heads, mirrored bodies, duplicate limbs -- on `sd15`.** That is SD 1.5
past its native resolution. The pack already holds it down to 768 on the long
side for exactly this reason, so if you are seeing it, something is asking for a
bigger canvas than the engine can hold.

---

Adding an image engine of your own is a supported path --
see [EXTENDING.md](EXTENDING.md).
