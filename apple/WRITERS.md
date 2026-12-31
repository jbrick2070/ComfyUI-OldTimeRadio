# The writer models -- what actually writes your script

Every episode starts as a script, and a language model running on your own
machine writes it. Two dropdowns on the **OTR_LedgerScriptWriter** node choose
which one: `creative_writing_model` and `technical_model`.

`episode_language` is a separate control on that node. It asks the creative
model to author natively; it does not translate an English draft afterwards.
Language adherence therefore still depends on the selected writer. If that
model leaks an English line, the voice performs that English text and the
caption remains English. See [MULTILINGUAL.md](MULTILINGUAL.md).

This is the largest download in the pack and usually the longest part of a run.
It is also the one choice where picking a model your machine cannot hold costs
you the whole episode.

You do not have to choose -- every pre-set workflow already ships a writer that
fits its own tier. Which one depends on which workflow you opened:

| Workflow | Both slots ship |
|---|---|
| 16 GB NVIDIA (`otr_16gb_*`) | **Qwen4-35B-A3B run by SmallTide** (`smalltide:qwen4-35b-a3b-nvfp4`, about 47.7 GB download, plus 18.2 GB written on first start). Windows x64 and an RTX 30 series or newer card; [on Linux, pick another writer](#the-qwen4-writer-and-the-program-that-runs-it) |
| 24 GB NVIDIA (`otr_24gb_*`) | **Gemma 4 12B run by ComfyUI itself** (`comfy_native:gemma4-12b-int8-convrot`, about 12.1 GB download) |
| 8 GB NVIDIA and the canonical | **Gemma 4 E2B run by ComfyUI itself** (`comfy_native:gemma4-e2b-it-int8-convrot`, about 5.2 GB download) |
| 16 GB Mac, AMD | **one Qwen row** (`Qwen/Qwen3.5-4B`). Mac loads full (`none`). There is no `:nf4` picker entry. |
| 24 GB Mac (`otr_mac24_*`) | **Qwen4-35B-A3B run by oMLX** (`omlx:qwen4-35b-a3b-mlx-24gb`, about 23.7 GB download). [Install oMLX first](#qwen4-on-a-24-gb-mac) |
| Comfy Cloud cheap (`otr_cloud_low*`) | creative **Sonnet 5** (`anthropic/claude-sonnet-5`), tech **GPT 5.6 Luna** (`openai/gpt-5.6-luna`) |
| Comfy Cloud deluxe (`otr_cloud_deluxe_3act`) | creative **Sonnet 5** (`anthropic/claude-sonnet-5`), tech **GPT 5.6 Luna** (`openai/gpt-5.6-luna`) |
| Google, your own key (`otr_google_still`) | creative **Gemini Flash** (`gemini-flash-latest`), tech **Gemini Flash-Lite** (`gemini-flash-lite-latest`) |

The Comfy Cloud workflows (`otr_cloud_low` is also the CPU pick) use the same
cheap pair -- Sonnet 5 to write, Luna for JSON -- and bill Credits rather than
VRAM. The Google workflow bills your own Google key instead. Leaving those
dropdowns alone is still the right answer there.

**Since 2026-12-30 the 16 GB NVIDIA workflows write with Qwen4-35B-A3B**, and a
fresh writer node on a 16 GB NVIDIA card starts on it too. It is run by a
separate program the pack downloads, starts and stops;
[its own section](#the-qwen4-writer-and-the-program-that-runs-it) says how. It is
about three times as fast as the 12B it replaced there. It won all three blind
story comparisons it was put in, against Mistral 5 Nano; nobody has compared its
stories with the 12B's. A workflow you saved before keeps the writer you saved.

**The other NVIDIA workflows write with Gemma 4 run by ComfyUI itself** (since
2026-09-26) -- the 12B on 24 GB, the E2B on 8 GB. ComfyUI's own loader
opens one int8 file from Comfy-Org and ComfyUI's own generate loop writes the
script, so ComfyUI loads and unloads it like any other model -- no
transformers, no bitsandbytes, no Quant choice. All of them fetch themselves the
first time you press Run, with no token. Measured in canonical episodes, except
Qwen4's figures, which were measured on their own:

| writer | RTX 4060 8 GB | RTX 5080 16 GB | peak |
|---|---|---|---|
| Qwen4-35B-A3B, SmallTide (16 GB workflows) | not tried | ~118 tok/s | ~10.9 GB |
| Gemma 4 12B, ComfyUI-native (24 GB workflows) | does not fit | ~41 tok/s | ~13.5 GB |
| Gemma 4 E2B, ComfyUI-native (8 GB workflows, canonical) | ~63 tok/s | ~124 tok/s | ~5 GB |
| Gemma 4 12B NF4 through transformers (what 16 GB shipped until 2026-09-26) | does not fit | ~10 tok/s | ~7.3 GB |
| Qwen3.5-4B NF4 through transformers (what 8 GB shipped before) | ~13 tok/s | ~14-17 tok/s | ~4.3 GB |

The 12B tells a better story than the E2B (the operator's call), and the
ComfyUI path makes it four times faster than the same 12B under bitsandbytes. It
is still in the 16 GB dropdown, and it is the one to pick there if you have no
room for Qwen4. On an 8 GB card the E2B turned a one-act writing phase from 6.5
minutes into 1.9.

**A 16 GB Mac and AMD stay on `Qwen/Qwen3.5-4B`** until the ComfyUI-native writer is
proven on that hardware. Qwen is the writer every Mac episode used, and the AMD
workflow ships it too -- though [MACHINES.md](MACHINES.md) marks this writer's
AMD cell `?`, because the Radeon tester's artifacts attest the engines that emit
their own ids, not the model that wrote the script. On a Mac, open an
`otr_mac16_*` workflow rather than the canonical: the canonical ships the
ComfyUI-native writer, which on Apple Silicon runs on the CPU at about one token a
second (measured on an M6), where Qwen reaches about seven.

The earlier NVIDIA picks -- Qwen3.5-4B on 8 GB, `gemma-4-12b-it` (NF4) on
16 GB, `Qwen/Qwen3.8-27B` on 24 GB -- all stay in the dropdown, unchanged.

---

## Two slots, one job each

| Widget | Which passes it runs |
|---|---|
| `creative_writing_model` | The writing -- outline, cast, dialogue, title |
| `technical_model` | The bookkeeping -- JSON the pipeline has to parse, reviewer verdicts, cast contract checks, format normalization |

**Set them to the same model unless you have a reason not to.** When both slots
name the same model, it loads once and stays loaded. When they differ, the pack
tears one down and loads the other every time the script crosses from a writing
pass to a structured one, and back. That is deliberate and it works -- it is how
you run a big writer on a card that can only hold one at a time -- but you pay
for it in minutes.

The reason to split them is memory, not taste: a smaller `technical_model` frees
headroom for a larger creative one.

---

## The list you see

This is the advertised list, exactly as the dropdown spells it. You can still
pick any of them. What the workflows *ship*: the ComfyUI-native Gemma 4 E2B on
8 GB NVIDIA and in the canonical, Qwen4-35B-A3B on 16 GB NVIDIA, the
ComfyUI-native Gemma 4 12B on 24 GB, Qwen4-35B-A3B again on a 24 GB Mac, and
Qwen 3.5 4B on a 16 GB Mac and AMD.

| What the dropdown says | Download | Fits | Licence | Worth knowing |
|---|---|---|---|---|
| `comfy_native:gemma4-e2b-it-int8-convrot` | 5.2 GB | not rated (run by ComfyUI itself) | Apache 2.0 | **The 8 GB NVIDIA and canonical writer.** Gemma 4 E2B run by ComfyUI itself (its own loader and generate loop), already int8. About 63 tok/s on an 8 GB RTX 4060, 124 on an RTX 5080; episodes published on both. Works inside ComfyUI only. Unproven on Mac and AMD so far. |
| `comfy_native:gemma4-e4b-it-int8-convrot` | 8.1 GB | not rated (run by ComfyUI itself) | Apache 2.0 | The same path, a size up: ~84 tok/s on an RTX 5080, one episode. No workflow ships it. |
| `comfy_native:gemma4-12b-int8-convrot` | 12.1 GB | not rated (run by ComfyUI itself) | Apache 2.0 | **The 24 GB NVIDIA writer**, and the 16 GB one until 2026-12-30. Gemma 4 12B run by ComfyUI itself: ~41 tok/s on an RTX 5080, four times the NF4 row below, ~13.5 GB peak -- too big for an 8 GB card. Works inside ComfyUI only. |
| `smalltide:qwen4-35b-a3b-nvfp4` | 47.7 GB, plus 18.2 GB written on first start | not rated (run by SmallTide) | Apache 2.0 | **The 16 GB NVIDIA writer.** Qwen4-35B-A3B, by far the largest writer that runs on a 16 GB card. [How it works and what it needs](#the-qwen4-writer-and-the-program-that-runs-it). |
| `omlx:qwen4-35b-a3b-mlx-24gb` | 23.7 GB | not rated (run by oMLX) | Omko Open Model License 1.0: free below 10 million US dollars of yearly revenue | **The 24 GB Mac writer.** The same Qwen4-35B-A3B in a build made for Macs. [What it needs](#qwen4-on-a-24-gb-mac). |
| `Qwen/Qwen3.5-4B` | 9.3 GB | `mac16-tight` `nv8-nf4` `nv16` `nv24` | Apache 2.0 | **The one Qwen**, and the Mac and AMD default. NVIDIA loads NF4 (`nv8-nf4`). Mac / CPU load full (`mac16-tight`). There is no second Qwen row. |
| `unsloth/Llama-3.2-3B-Instruct` | 6.4 GB | `mac16` `nv8` `nv16` `nv24` | Llama 3.2 Community | **The no-quantization row.** It is the one to pick if your machine has no `bitsandbytes` -- AMD above all. Nobody has published an episode with it yet. |
| `mistralai/Mistral-Nemo-Instruct-2407` | 24.5 GB | `nv16-nf4` `nv24-nf4` | Apache 2.0 | Not what any workflow ships -- an earlier writer, still proven on 16 GB+ NVIDIA, and the pack's audio regression baseline. |
| `google/gemma-4-E2B-it` | 10.2 GB | `mac16-tight` `nv8-nf4` `nv16` `nv24` | Apache 2.0 | Compact technical-slot option. Loads the native text decoder (PBUG-20260906-07). OOM on a 16 GB Mac -- do not pick it there. |
| `google/gemma-4-E4B-it` | 16.0 GB | `mac16-tight` `nv16-nf4` `nv24` | Apache 2.0 | Same family, a size up. Proven on 16 GB NVIDIA. Not an 8 GB pick: it does not fit there as NF4 and only crawls (~0.5 tok/s) through CPU offload. |
| `google/gemma-4-12b-it` | 23.9 GB | `nv16-nf4` `nv24-nf4` | Apache 2.0 | What the 16 GB NVIDIA workflows shipped until 2026-09-26. NF4 is baked into the pick, so you do not also change Quant; it loads NF4 even if Quant still says `none`. Too big for an 8 GB card -- it is refused at the gate there, not at the crash. |
| `Qwen/Qwen3.8-27B` | 55.6 GB | `nv24-nf4` | Apache 2.0 | **The big-card writer**, and the only row here that asks for more than 24 GB of card. Same architecture as the Qwen above it, six times the parameters, and prose quality is the only thing it buys -- it is about a quarter slower than `gemma-4-12b-it`. NF4 is baked into the pick. Measured on an RTX 5090: 17.7 GB resident, coherent prose, and constrained JSON that parsed. No workflow ships it and nobody has published an episode with it yet -- pick it deliberately, and mind that the download is over 50 GB. |

Every local row downloads itself; none needs a Hugging Face login. (The one gated writer, `google/gemma-2-2b-it`, was removed on 2026-11-20: no gated models.)

The `openrouter:`, `comfy:` and `google_api:` entries are the optional paid cloud
writers -- see [CLOUD.md](CLOUD.md). They are always listed, and each one needs
your own key or Comfy login before it will run. One thing to know: once you set an
OpenRouter key, a writer node you add yourself starts on `openrouter:slot-a`,
which is paid. Saved workflows keep the writer they were saved with.

---

## Reading the tooltip

The dropdown shows only the model's name -- the same name it saves, so a
later size correction never changes what a workflow saves. Hover over either writer box
and the tooltip lists every writer like this:

`- Qwen/Qwen3.5-4B: about 9.3 GB; fits mac16-tight nv8-nf4 nv16 nv24`

| Piece | Means |
|---|---|
| `about 9.3 GB` | What it downloads, once, in the decimal gigabytes a disk or browser shows (measured from the files). Not what it occupies while running. |
| `nv8-nf4` | Fits an 8 GB NVIDIA card only as NF4, which that machine already bakes. Plain `nv8` means it fits without quantizing. (Measured on an RTX 4060 Laptop 8 GB, 2026-10-14: `gemma-4-E2B-it` loads as NF4 at 6.1 GiB, which with the desktop's share fills the 8 GB card, and writes at about 7 tokens a second -- so it is `nv8-nf4`, tight. `gemma-4-E4B-it` ran out of memory loading as NF4 on that card; it has run there through CPU offload, at about half a token a second (2026-09-06; the offload needs roughly 12 GiB of free RAM by the loader's own planner), which is not a fit, so it has no 8 GB tag.) |
| `nv16` `nv24` | Fits an NVIDIA card of that many GB at full precision. `nv16-nf4` means only the quantized load fits. |
| `mac16` | Fits a 16 GB Apple Silicon machine. |
| `-tight` | Fits with nothing to spare. Close everything else. |
| `gated` | Needs a Hugging Face account and an accepted licence before it will download. |
| A missing tag | Do not pick it on that machine. Mistral-Nemo's `fits nv16-nf4 nv24-nf4` has no `nv8`, so an 8 GB card should leave it alone. |
| `fit not rated` | The ComfyUI-native rows. The tags do not rate them; the table above says where each was proven. |
| `run by SmallTide`, `run by oMLX` | The two Qwen4 rows. Each line says in words what it needs. |

**The size is the download everywhere; the fit tags are the part that changes
by machine.** On NVIDIA the pack loads these models 4-bit, so a 24 GB download
runs in roughly 12 GB. Apple Silicon has no 4-bit path at all, so the same
model there costs its full size. That is why the tooltip carries tags instead
of one number.

A workflow saved before 2026-10-14 may still hold the old long label, such as
`Qwen/Qwen3.5-4B (8.7 GB download, mac16-tight nv8-nf4 nv16 nv24)`. The writer
reads it as the bare name, and the box shows the bare name once the workflow is
open -- so a workflow you built yourself, or a copy of `otr_canonical`, runs
unchanged. A saved copy of a per-machine preset (`otr_8gb_low` and the like) is
different: the preset's own file changed, so its preflight check stops the run
with "re-open the workflow from Workflow > Browse Templates", exactly as after
any update that changes a preset. Re-open it there and set your story again.

### The Mac exception, and it is the expensive one

The recorded result of running `google/gemma-4-E2B-it` on a 16 GB Mac is out of
memory. On a Mac that is a hard reboot, not a failed render. Leave it off a
Mac workflow even though the dropdown still lists it.

**On a Mac, use the Mac workflows' writer.** `Qwen/Qwen3.5-4B` is what the 16 GB
Mac workflows ship with and what every episode published on an M4 used. A Mac with
24 GB can run [Qwen4](#qwen4-on-a-24-gb-mac) instead. The
canonical's ComfyUI-native writer does run on a Mac, on the CPU, at about one
token a second.

---

## The Qwen4 writer, and the program that runs it

`smalltide:qwen4-35b-a3b-nvfp4` is Qwen4-35B-A3B, a 35-billion-parameter mixture
of experts. A model that size does not fit a 16 GB card, so it is run by
[SmallTide](https://github.com/raspy135/SmallTide), a separate MIT-licensed
program that keeps the experts in use on the card and the rest in system memory
and on disk. A small draft model (DFlash 2) guesses ahead, and the big model
checks every guess. Its thinking is off, like every writer here.

| | |
|---|---|
| Needs | Windows x64, an NVIDIA RTX 30 series or newer card with 16 GB, about 16 GB of free system memory, about 66 GB of disk |
| Measured | RTX 5080 with 64 GB of system memory, 2026-12-30: 118 tokens a second, 10.9 GiB on the card, 11.6 GiB of system memory, 15 s to start |
| In an episode | `otr_16gb_low`, three acts, published 2026-12-30: 17 lines, 968 words, 6.5 minutes of writing. Another program held 3 to 4 GB of the card for part of it; the writer gave memory back, ran slower and finished |
| First use | Downloads 47.7 GB, then writes an 18.2 GB file of its own beside the model, once |

**The pack downloads the program, runs it and stops it.** You install nothing.
It comes from SmallTide's own GitHub release, pinned to one file by its
SHA-256, and is checked again before every start. It listens on this computer
only (`127.0.0.1`), starts when the writer is needed, and is stopped when the
script is done, before the voices and pictures need the card. It also stops when
you press Cancel, after two minutes without work, and when ComfyUI closes. A
SmallTide you started yourself is never touched.

**How it sizes itself.** At each start it looks at the free memory and gives the
experts up to 7,800 MiB on the card and 11,000 MiB of system memory, less on a
busy machine, which makes it slower. It uses the processor as well as the card, so heavy
work beside it (a full test run here) made it about five times slower until that ended. With less than about 5.5 GB of the card free
it says so, tries anyway, and may not start. There is no Quant
choice, and `llm_vram_ceiling_gb` does not apply.

**Two widgets do not apply to it.** SmallTide has no `min_p`, and a
`repetition_penalty` would switch off the draft model, which is most of its
speed. Both are left out for this writer.

**Where the files go.** In your writer folder (`models/LLM`):
`Qwen4-35B-A3B-NVFP4`, `Qwen4-35B-A3B-Dflash2` and `smalltide-runtime`. Copies
already there under those names are used when every file has the size this pack
expects. A file of another size is left alone, and the run stops and names it.
Deleting the three folders removes it completely.

**On Linux** SmallTide publishes no x86-64 build. If you build it yourself, set
`OTR_SMALLTIDE_DIR` to the folder holding your `smalltide-cli` before starting
ComfyUI. On a machine that cannot run it, the run stops before any download and
says why. Nothing is substituted.

### Qwen4 on a 24 GB Mac

`omlx:qwen4-35b-a3b-mlx-24gb` is the same model for a Mac with Apple Silicon and
24 GB of memory or more. Omko packed it for Macs, and
[oMLX](https://github.com/jundot/omlx), a free Apache 2.0 program, runs it. The
`otr_mac24_*` workflows select it.

**You install oMLX once.** In Terminal:

```
brew install omlx
```

The oMLX app from its own site works too. The pack looks for either and needs
version 0.8.5 or newer. Without it, the run stops before any download and says
this.

| | |
|---|---|
| Needs | Apple Silicon, 24 GB of memory, oMLX 0.8.5 or newer, about 25 GB of disk |
| Measured | M6 Mac mini with 24 GB, 2026-12-30: 40 to 45 tokens a second, about 15 GB of memory, 15 to 60 s to start |
| In an episode | `otr_mac24_low`, three acts, published 2026-12-31 on the same Mac: 1,065 words, about four minutes of writing, 19 minutes for the whole 6.6-minute episode. `otr_mac24_still`, one act, the same night: 1,055 words, 16 minutes for 8.2 (with SD 1.5 pictures; MOSS-Image, which it paints with now, takes about a minute a picture) |
| First use | Downloads 23.7 GB. A complete copy you already have in oMLX's own model folder is used where it is |

**The pack runs its own copy of the server.** It starts oMLX on this computer only
(`127.0.0.1`), with its own settings, and stops it when the script is done, before
the voices and pictures need the memory, on Cancel, and after two minutes without
work. An oMLX you run yourself is never touched, and neither are its settings.

**Close other programs first.** While the script is being written less than a tenth of a
24 GB Mac's memory is left. If an oMLX of your own holds a model at the same time,
unload it first: two do not fit.

`min_p`, `repetition_penalty`, the Quant choice and `llm_vram_ceiling_gb` do not
apply to it.

**The license is the maker's own**, the Omko Open Model License 1.0: free,
commercial use included, while your yearly revenue is below 10 million US dollars.
The pack downloads the model to your Mac from its maker, and the license file comes
with it. [What it says, in short](model-license-omko-ai--qwen4-35b-a3b-applesilicon-24gb-mlx.md).

---

## What downloads, and when

Nothing downloads when you pick a model. It downloads the first time you press
Run with that model selected, and never again. The console says so:

```
[OTR] Downloading Qwen/Qwen3.5-4B -- 9.3 GB -> ... (first run only)
```

A first Queue that appears to sit still for a long time is usually this. Let it
run.

The download needs the model's size **plus 5 GiB (5.4 GB) of headroom** on the drive
holding your Hugging Face cache, or it stops before starting and tells you the
numbers.

---

## The sampling knobs

Three widgets on the same node adjust how the model picks its words. They ship
tuned, and the honest advice is to leave them alone.

| Widget | Ships at | Range | What it does |
|---|---|---|---|
| `min_p` | 0.05 | 0.0 - 0.5 | Cuts the tail of unlikely words -- the occasional off-key word in an otherwise good line. 0.0 turns it off. 0.10 is aggressive. |
| `repetition_penalty` | 1.03 | 1.0 - 1.2 | Stops a small model looping on a character's name. 1.0 turns it off. Above 1.08 commonly makes short lines worse, not better. |
| `max_new_tokens_cap` | 200 | 40 - 400 | How much the model may write per line before it is cut off. A budget, not a length target -- raising it does not make the episode longer. |

**There is no creativity dial (removed 2026-09-25).** Each writer model
samples at the settings its own maker publishes -- temperature, top_p and
top_k from the model's generation_config or model card -- and a cloud model
runs at its provider's default. One preset map for every model had Qwen3
running hotter and Gemma 4 cooler than their makers intend, and
Mistral-Nemo at more than double its card's value. If you want the show to
read differently, pick a different writer model; the sampling follows the
pick. The per-model table lives in [OTR_STANDING_RULINGS.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/apple/OTR_STANDING_RULINGS.md) under "NO
CREATIVITY DIAL".

---

## Every writer row downloads itself

Every local writer in both dropdowns is a safetensors model that
downloads itself the first time a slot selects it -- there is no writer that
has to be fetched and placed by hand. Two older writer widgets were REMOVED on
2026-09-24 with the retired backend they configured, so if you are reading an
older copy of this page and hunting for them on the node, stop -- they are
gone, not hidden. A workflow you saved before that date still opens: the pack
migrates it by widget name on load, or refuses it with a readable message
rather than shifting your other values.

---

## When it goes wrong

In the order these actually happen.

**"VRAM-fit estimate FAIL ... estimated N GB peak resident vs M GB ceiling".**
A recommendation in the log, not a hard refusal. The load still attempts; a
real OOM is the authority. On NVIDIA, an oversized NF4 pick may retry with
CPU overflow after that runtime failure.
Pick a model whose tooltip line carries your machine's tag. The ceiling itself is the
`llm_vram_ceiling_gb` widget, and raising it does not create memory; it only
moves where the failure happens.

**"... is not a valid choice" for `google/gemma-2-2b-it` in a saved
graph.** That writer was the one gated row and was removed on 2026-11-20 (no
gated models). Pick another writer; for a small one on a Mac,
`unsloth/Llama-3.2-3B-Instruct`.

**"requires bitsandbytes, which is not importable on this host".** Your machine
has no 4-bit support -- most often AMD.

**Change `llm_quant_policy` to `none`. That is the fix, and picking a smaller
model instead will not work.** The check fires on the POLICY alone, before any
model is considered, so leaving the policy at `bnb_nf4` raises the same error no
matter which row you choose. Once the policy is `none` the model loads at full
size, so pick one your machine can hold unquantized -- roughly four times its
4-bit size.

The pre-set AMD, Mac and CPU workflows already ship with that policy set to `none`,
so this only comes up if you changed it or built a workflow yourself.

**"InsufficientDiskSpaceError".** Exactly what it says, with the arithmetic
shown. Free up space and press Run again.

**The first run sits for a long time with no error.** It is downloading. Read
the console for the `[OTR] Downloading` line and its size.

**It finished, but it took far longer than you expected.** Check whether your
two model slots name different models. Two different writers means the pack
swaps them in and out of memory throughout the run. Set them the same.

**"The writer ... stopped answering while writing a line for ...".** The writer
died or lost its connection in the middle of the script. The pack waited about a
minute for it to come back (longer if each request takes long to fail), then
stopped the run, so no half-written episode was published. The end of the message
is the writer's own last error. For a cloud writer, check your credits and your
connection; for a local one, close whatever else is using the graphics card. Then
press Run again. If a writer drops out and comes back within that minute, the
episode simply goes on.

**Nothing substitutes itself, ever.** If the model you chose cannot load, the
run stops and says so. It will never quietly write your episode with a different
model than the one the workflow names.

---

Which writers have actually been proven on which hardware -- as opposed to
which ones fit on paper -- is in [MACHINES.md](MACHINES.md#will-this-engine-run-on-my-machine).

---

## A model that is not in this list

The rows above are the curated advertised set. You can run a different Hugging Face
causal LM without editing this pack: put a complete snapshot in the cache,
restart ComfyUI, pick it. That is allowed. It is not the same as what the pack
ships. Shipping a new row in the dropdown is a catalog change and wants the
git clone.

Both paths, and the checks that decide whether it will actually write an
episode, are [LLM_PREFLIGHT.md](LLM_PREFLIGHT.md).
