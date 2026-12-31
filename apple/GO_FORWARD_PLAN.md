# OTR Go-Forward Plan

**ONLY UNFINISHED WORK BELONGS HERE.** When work finishes, its receipt moves to
[HANDOFF_LOG](HANDOFF_LOG.md) or its own evidence folder and the row leaves this
page. A finished prerequisite earns **one clause inside the row that still needs
it** -- never a receipt, never a struck-through or "SHIPPED" row. The test is one
question: *does a row still in this file stop making sense without that
sentence?* No -> cut it.

Read AGENTS.md, CLAUDE.md and [standing rulings](OTR_STANDING_RULINGS.md) first;
this file does not restate them, and does not restate the review or push rules.
**For what already happened -- commits, measurements, receipts -- read
[HANDOFF_LOG](HANDOFF_LOG.md), newest entry first.**

## Live box -- 5080 (2026-09-25, night)

ComfyUI is resident on port 8000 (`scripts/_otr_soak_server_launch.cmd`).
Before any headless run, check `/queue`: if a prompt is running, it is someone's
leg -- do not reset. When the queue is empty, reset per CLAUDE.md section 4. The
tree stays clean: no unpushed patches.

## The finish line -- three sprints (operator asked 2026-09-25 night)

1. **DONE 2026-09-25/26 night.** 0e app mode, both shapes, proven live
   (`fad90bf7` `a2c36590` `0d6aea68`); the 5080's `otr_8gb_ltx25_audio_in`
   1-act PASSED (`stone_key_20260925_230558`; whether the lips follow the
   lines is his eye); TEST_WAVE Part B B3a/B3/B4/B1 PASSED on the 4060; the
   Cursor portability commits pulled and reviewed (all HOLD).
2. **DONE 2026-09-26 early morning -- Sprint 2's code is complete.** The B4
   RAM fix (`f011bb79`, PBUG-20260926-01, one T5 load per beat, 5080 proof
   leg 6 loads of 13); 0k (`2e78e2b6` `9d50e7fe`, proven live -- see the
   row); 0d's Start-here note (`f9552204`) and palette (`af526cd7`, stock
   purple and gold, his call); the app form's premise row (`47e0ab05`);
   the UI wording (`2b3c0ec8`). 0c item 5 PARKED with the reason. Optional,
   only if wanted: progress bars for `google_image` / `google_lyria` (0f
   item 2 note).
3. **TEST AND RELEASE SPRINT -- NEXT, the final regression.** TEST_WAVE Part
   C is DONE (Bug Bible 46 passed / 0 failed against OTR). Left: the 4060's
   B5/B6/B7 at `0d44385c` (running at write time); the 4060 B4 free-RAM
   re-measure on `f011bb79` or later; a full suite on the final HEAD; 2.3.7
   to the registry ON HIS WORD ONLY (0f item 6's Banner line rides that
   bump).

NOT COUNTED, needs his yes to spend: the RunPod proofs of
`ltx25_foley_blackwell`, `ltx25_mime_24gb` and `ltx25_audio_in_24gb`.

## Operating order (hard)

1. **SCOPE AND DECIDE** -- more than one defensible answer? It lives here, and
   no code is written on it.
2. **CODE** -- one verifiable answer? Build it. An open fork elsewhere does not
   freeze a decided row.
3. **TEST** -- only when 1 and 2 are both empty.

A row that can only be settled by a live leg is not a row: settle it without the
leg, or cut it with the reason written in. Testing never settles a decide or a
code row (operator 2026-09-12 / 2026-09-17).

**Operator 2026-09-25: "the only thing is to regress test."** The regression
wave is open and is [TEST_WAVE](TEST_WAVE.md). The section 1 forks are his words
and do not hold it; the section 2 rows land on their own and each wave receipt
records the HEAD it ran. **Active now:** the rest of TEST_WAVE Part B on the
4060 (B5/B6/B7), run against ONE pinned commit the 5080 names (the operator's
rule of 2026-09-25: no moving target). Part C's Bug Bible run is DONE.

## 0. The bar

> **"As long as it doesn't crash when it's not supposed to."** -- operator,
> 2026-09-11. *"I'm not expecting anything exact."*

Crash-class and durability-class defects are the work: an uncaught exception, a
live asset written where a sweeper can delete it, an identity that resolves
outside its episode, a machine that silently renders a configuration already
proven wrong. Aesthetic drift is closed.

## 1. SCOPE AND DECIDE

Open forks. One word from him closes a row into section 2, or cuts it.

* All five forks that stood here were closed by his word on 2026-09-25 and
  are now section 2 rows 0h-0k (the pre-push hook is cut: "12 minutes of
  tests for every commit, probably not needed"; the suite at every push
  stays the guard).

### Elsewhere Broadcasting Service Roku app -- public discovery MVP (2026-10-28)

The operator wants a public Roku app that people can find in the Streaming
Store, install, and browse. The working public name is **Elsewhere
Broadcasting Service**; OTR remains the production system behind it, not the
consumer-facing brand. The scoped MVP is a free, browseable on-demand catalog
of 8-12 short-form original visual audio dramas, backed by a versioned HTTPS
catalog and HLS media on a custom-domain object store. The detailed contract,
delivery boundary, certification work, and launch gates live in
[`planning/elsewhere-broadcasting-service/ROKU_MVP_SCOPE.md`](../planning/elsewhere-broadcasting-service/ROKU_MVP_SCOPE.md).

The non-negotiable delivery boundary is that `otr/obs` is never scanned or
published automatically. It deliberately contains every completed local
render, including ones with an uncleared rights receipt. A public entry needs
an exact eligible receipt, final media QA, and an explicit curator approval.
Continue from the development package in the private
[EBS delivery repository](https://github.com/jbrick2070/Elsewhere-Broadcasting-Service).
Next proof is installation on the operator's Roku stick, followed by selected
HLS/caption media playback. Open decisions before public distribution: brand
and domain clearance, the Roku developer account owner, initial store regions,
and the curated pilot slate.

### Foley speech duck: live ear proof and registry dependencies

The settled detector is implemented in the existing mux: CPU Silero VAD,
Whisper base (automatic tokenless download, CUDA when available / CPU int8),
one batch on the episode's technical slot, then x0.5 on flagged foley stems.
Foley video lanes only; mime and audio-in bypass detection and ducking.
Any detector failure keeps the old mix and records why in meta.foley_speech.

Remaining: on the operator's next registry publish, mirror
`silero-vad>=6.0` and `faster-whisper>=1.1.0` into the static pyproject
dependency list. Its dependency-sync check intentionally flags these until
that authorised release. Do not trigger a registry publish just to clear it.

Live proof needs one canonical foley episode with a known vocalising clip,
its meta.foley_speech receipt, the final file in otr/obs, and the operator's
ear on the 50% depth and false positives from effects/music. Mocked tests
prove wiring and gain arithmetic, not ASR/LLM judgement. No live/GPU work was
performed in the isolated duck build while the regression chain was running.

### ltx_8gb looks steppy and soft -- problem statements (2026-10-01, revised)

Operator, on `otr/obs/ice_relay_fr_20261001_034937__shst__lx8g__...mp4`
(overnight soak, 5080): "a little staggery, steppy, loose." Measured with a
per-frame motion trace (mean abs grey difference, 256x144) over the final file
and the leg's lines in `tmp/overnight_20260930/server.log`. Frame rate is not
the cause: native 25 fps, delivered 25 fps, almost no repeated frames.
Revised the same day after an outside review argued the first draft welded two
failures into one cause; a second measurement settled which half it had right.

**P1. Long beats ease off, then lurch, at the 6.44 s join.**
* *Evidence.* 11 of 15 beats are two-segment chains; segment 1 is 161 frames
  (6.44 s at 25 fps). Motion jumps on the first frames of segment 2 (to
  3.5-12.4) at 15.96, 24.40, 42.08, 54.04, 66.08, 75.00, 98.84, 107.28, 114.00
  and 139.64 s. Same shape at every join.
* *Where segment 1 loses its motion -- the deciding number.* Across the ten
  joined beats, motion per 20-frame bin relative to frames 5-39: 1.10, 0.93,
  2.23, 2.39, 2.44, 1.59, 0.97, 0.69. The clip is alive through about frame
  120 and eases off over its last ~40 frames to roughly a third of its
  mid-clip peak. It never goes dead early: by a 25%-of-early-motion test it
  "dies" in 3 of 10 beats, and only in the last 2-9 frames (f152-f159). The
  first draft's "near zero (0.1-1.5)" mixed in beats that were nearly still
  for their whole length (100.84, 133.20); it was not decay.
* *So there are two mechanisms at one timestamp.* (1) The tail eases off
  inside segment 1, before any handoff. (2) Segment 2 is an image-to-video
  restart from one still (`render_driver` -> `extract_terminal_frame`, a
  shared path for every chaining engine), and it comes out moving at its own
  fresh-start pace -- a speed mismatch against a slow tail, plus a one-frame
  pop at the join on the quiet beats (0.4 -> 3.7 -> 1.7). The fear cape is
  not involved: it fires only at 4+ segments (one beat here, `shot_002_b3`).
* *Fixed frame, or end of whatever was asked for?* (second review's question;
  answered as far as this file can.) Per quarter of each clip, relative to its
  first quarter: the 161-frame segment-1 renders average 1.00, 1.56, 1.93,
  1.09 (n=6 moving) -- they ease off in the last quarter. The two moving
  single-segment beats, 125 and 74 frames, do NOT: 1.00, 1.41, 2.01, 1.96 and
  1.00, 1.00, 1.00, 1.11. So the ease-off tracks the long render, not the end
  of every request. n=2 short clips is thin, and their last few frames were
  trimmed to the beat (a rendered rung is cut down), so this supported trying
  the cap; it did not prove it, and the paired result below closed the cap. Segment 2s mostly start hot and settle (001_b2: 19.4
  -> 3.1 across its quarters) -- the lurch, seen from the other side.
* *RESULT 2026-10-01 -- THE 121 CAP IS CLOSED; 161 STAYS.* Paired replay on
  the 5080 of the 70-shot costume bundle, v5 untouched, the ONLY change the
  ledger's `video.max_render_frames` 161 -> 121 (a derived bundle, every plan
  re-stamped by `otr_shot_lock._stamp_coverage_plan`; 47 of 70 changed). Both
  arms RESULT SUCCESS + obs_publish OK (`costume_masquerade_20261001_115540` =
  161, `..._122600` = 121; 23:49 vs 24:41). Scored on the finals over 73 shared
  beat cuts (`tmp/ltx8_cap_ab/compare_finals.py`, `join_breakdown.py`):

  | | joins | jump at join, median / >=3x | speed mismatch, median / >=2x | detail |
  |---|---|---|---|---|
  | 161 | 39 | 1.51x / 7 | 2.50x / 20 | 708 |
  | 121 | 65 | 1.77x / 11 | 2.28x / 37 | 698 |

  26 more joins, 17 more bad ones, and the per-join jump did not shrink.
  **Where the extra bad joins come from:** joins followed by a full segment
  14/30 bad at 161 vs 27/49 at 121; joins followed by a stub (< 40 frames,
  e.g. `[121, 9]`) 6/9 vs 10/16. So most of the increase is new joins cutting
  beats that used to be one clip, not the stubs -- stubs are bad more often
  but are the minority. (At 121, 63 of 65 joins sit where 161 had none.)
  **What it does NOT show:** that a clip eases off at the end of whatever
  length it is given. Full-length segments only (stubs excluded), motion per
  10 frames vs frames 5-24: the 161 clips rise to 1.38 at f50 and are still
  1.09 at f150 -- no end sag on this set; the 121 clips sag mildly to 0.92 at
  f90-100. The earlier last-quarter ratio (0.80 / 0.83) hid that shape and is
  withdrawn as evidence. **What the joins DO show:** the 8 frames after a join
  move 2.50x the 8 before (median, 161) -- the next segment restarts fast. On
  this set the lurch is the restart, not a dying tail.
  **Settled, and no wider:** the evidence does not justify another cap sweep
  (97, 81): the rung chosen from "alive through f120" added cuts and did not
  calm the joins.
* *HIS EYE, 2026-10-01 -- REVERSES "CLOSED".* A side-by-side page of nine
  7-second windows (`tmp/ltx8_cap_ab/viewer/`, served locally): windows 1-6
  centred on the 161 cut's joins (worst three, two typical, one smooth), 7-9
  on the 121 cut's own worst joins so neither side is shown only at its
  weakest. His picks: **121 better 5, 161 better 2, same 1** (one unrated),
  and 121 won all three windows centred on its own worst joins. He changed
  five of six first-pass picks on a second pass, so the difference is real
  but subtle. The motion-trace join counts above do NOT match what he sees,
  and his eye is the gate, so the cap is open again, as a decision for him,
  not a closed arm. The `ice_relay_fr` reference window was not played, so
  whether this bundle reproduces his original complaint is still unknown.
* *State of P1 now (written before his eye; read with the paragraph above).*
  * **Gate before any design: his eye.** Watch `costume_masquerade_20261001_115540`
    (161) and `..._122600` (121). If the 161 cut shows the stagger he saw on
    `ice_relay_fr` and the 121 is worse, the design question is the restart at
    a 161-frame join. If the 161 already looks acceptable, this bundle did not
    reproduce the complaint strongly enough to build on, and the next step is a
    bundle that does (ice_relay_fr has none frozen).
  * **The candidate after that gate: a motion-bearing handoff, a design, not a
    knob.** It stays on this lane (`extract_terminal_frame` is shared; a
    lane-scoped adapter capability, as `accepts_last_frame` already is). It
    keeps v5's grip on the still. "Several frames" and "latent continuation"
    are different graphs: the first re-generates from pictures and can repeat
    action or pop anyway; the second continues the sample and must say which
    frames are context and which advance the beat. The name is not evidence --
    the arm has to show the motion carried. Its control KEEPS the 161-frame
    plans and the delivered join positions; re-planning again would mix a new
    cut pattern into what is being measured.
  * **No crossfade.** A dissolve between two clips reads as mush, the other
    half of "loose".
* *Fence.* Whatever ships keeps v5's grip on the still. The 2026-09-28 paired
  replays reverted v4 because its distilled schedule let the picture leave
  the still (hard cuts inside half a second; `eng_ltx_8gb.py`, the v5
  comment). Do not loosen sampling to buy motion.
* *Proof.* A paired replay on the 4060's eight-beat test set, his eye
  deciding. The motion trace (mean abs grey difference) is a change signal,
  not subject speed: read it beside the actual subject and camera movement.
  Still fidelity is a separate gate -- more motion that leaves the character,
  framing or scene fails.

**P2. The lane renders 512x288 and is stretched 3.75x to 1080p.**
* *Evidence.* `eng_ltx_8gb.render_canvas = (512, 288)`; log
  `VRAM render-phase peak 8989-10653 MB @ 512x288`. The motion trace does NOT
  measure softness; the evidence today is his eye plus the canvas. Before any
  go, measure detail the way the v5 notes did (variance of the Laplacian).
* *Fix to decide.* The 0.9.8 latent spatial upscaler x2 plus its refine pass
  (512x288 -> 1024x576). That halves the stretch, it does not remove it: 1080p
  is still another 1.875x. The 0.9.8 upscaler is NOT on disk
  (`C:\ComfyUI-Models\latent_upscale_models` holds only the LTX-2 / 2.3 / 2.5
  upscalers, which do not fit the 0.9.8 latent), and it adds a second call per
  segment on the lane whose whole point is the 8 GB ceiling.
* *The 8 GB baseline is already proven; the 5080 number is not that proof.*
  The 5080's 8,989-10,653 MB is measured with room to spare (10,653 is the
  segment where T5 loads). The v5 comment in `eng_ltx_8gb.py` records the
  4060's own: the clink replay peaked at 7,476 of 8,188 MiB through five
  161-frame segments. The upscale candidate is measured against THAT, on the
  4060, with the same peak definition.
* *Proof and stop rule.* The 4060's measured peak first. If it does not fit
  8 GB, this row ends; it never ships as 16 GB behaviour under the 8 GB name.
  Then matching crops at the same display size (faces, hands, clothing
  edges, background texture, steadiness over time), with the Laplacian as a
  supporting number, never the only gate. v5 sampling stays the control: the
  official multiscale config differs, and the 2026-09-28 replays already
  showed its distilled schedule losing the still.

**Experiments, one change at a time.**

| Arm | Answers | State |
|---|---|---|
| v5, 161-frame cap | the reproducible baseline | ran 2026-10-01 |
| v5, 121-frame cap | does a shorter render improve the whole beat? | ran; numbers worse, his eye prefers it 5-2 -- his call |
| 161 plans + motion-bearing handoff | is the lurch the still-only restart? | after his eye, after a design round |
| best motion arm, with vs without 0.9.8 refine | is the detail worth its cost, inside 8 GB? | P2, separate |

Never move cap, sampling, conditioning, upscaling and encoding together: a
better picture would not say which change earned it.

**Label, not a problem: this file is the 8 GB lane on a 16 GB card.** The
soak's `FAST_LANES` covers every fast lane on purpose. Do not read
`ice_relay_fr` as what the 5080 can do. A 16 GB lane on the same story is a
different model and canvas, so it neither confirms nor kills P1.

**PARKED 2026-10-01 (his call: "probably not worth a code update").** 161
stays. The 121 preference was mild and flipped between passes, and the
motion numbers lean the other way, so neither justifies touching the shipped
workflows. The handoff design stays unopened. Reopen only if the stagger
comes back as a complaint; the viewer, scripts and both cuts are in
`tmp/ltx8_cap_ab/` and `otr/obs/` to start from. P2 is a different complaint with a
different proof.

### The registry -- his clicks and his word

* **2.3.51 came back Flagged, signed (read 2026-11-10):**
  `policy-v0.7: information-disclosure, too-many-findings`, the only live
  version, so Manager reads "no Active releases". PBUG-20261110-01: the
  no-login `GET /otr/latest_ledger` route (whole ledger to any caller) and
  the machine name the credits burned into every episode, plus two
  absolute paths in exception text. All fixed on main; the shipped set now
  registers no HTTP route at all. The registry's precedent is
  deno-custom-nodes 0.7.127: same class, deleted its no-login route, went
  Active on "Passed automated checks" with no human. Next: 2.3.52 carries
  the fix; once it shows on `/versions`, 2.3.51 is his to delete (one
  version live). If 2.3.52 is flagged again on a signed class, read the
  class before touching anything -- `too-many-findings` means the reviewer
  stopped listing, so the next lever is whatever else a no-login caller or
  a shared episode can see. **Accepted residual, named so it is the first
  lever if the class repeats:** about 320 `raise` sites in 74 shipped files
  interpolate a path-like name into exception text, which ComfyUI echoes to
  `/history` (Sonnet QA of adf158352). Only the ffmpeg-log and key-file
  sites were basenamed; the rest follow ComfyUI core's own practice and were
  left rather than rewritten blind.

* **2.3.48 is the latest published version** (`f5545e5ff`, 2026-10-30 23:57
  PT): cut at the operator's new rule, "bumps should be done at every
  logical step" (CLAUDE.md 7A, amended 2026-10-31). The step: Studio /direct
  and the VR staging-room plans, plus the fresh-install proof of 2.3.47. The
  shipped files equal 2.3.47's apart from the version stamps. Gate: full
  suite on the exact tree 19,181 passed, no failures; replica 0 findings.
  Registry: Pending, 31 dependencies, none a URL; installs serve it. The
  reviewers' "no bump while Pending" stopping rule below is superseded for
  logical steps; the scheduled check judges whichever version is newest.
  **Scheduled check 2026-11-01 21:08 PT:** the list (read twice, identical)
  now holds only 2.3.50 (Pending, 18.8 h, `status_reason` "") and 2.3.49
  (Pending, 38.7 h, ""); 2.3.46, 2.3.47 and 2.3.48 answer Deleted.
  `latest_version` is null and `/install` serves 2.3.50 Pending. Registry-wide
  62 versions Pending, the oldest 97 h. Newest is Pending, so nothing changed
  and nothing was bumped. LogBlaster 1.1.2 is Active ("Passed automated
  checks"); 1.1.1 stays Flagged on the two respelled literals only
  (`$socket4` js/log_blaster.js:442, `$socket3` web_app/index.html:606).
* **2.3.47 was published before it** (`6cf093da5`, 2026-10-30 21:50
  PT, at the operator's "i say asap"): 2.3.46 plus K (`17c820333`, the spaCy
  URL line out of both dependency files) and L (`c9cd41fac`, the two October
  scanner rules that flag a version alone cleared: three `Path(x).read_text(`
  reads and a literal-name import). Registry record: Pending, 31
  dependencies, none a URL, no accelerators; the install endpoint serves it.
  Release gate: full suite on the exact tree 19,181 passed, no failures;
  replica 0 findings. Also checked clear that night: the 100 MB size limit
  (zip 11.7 MB), every shipped `.py` parses, the lint layer's prohibited
  string `AUTH_TOKEN_COMFY_ORG` (only in a YAML pylint does not read; 2.3.20
  shipped it and passed), the provenance check (flags bundled libraries; our
  six JavaScript files are hand-written and unchanged since 2.3.20). Open
  suspect if it is flagged: `tempfile.gettempdir(` (`$encoded_stage_temp`,
  three sites, never flagged a version alone). How others recovered, measured
  the same night: of 394 packs auto-flagged since 10-08, 24 published a fixed
  version that passed (median about a day from the flag, usually first try;
  comfyui-visage, flagged for the same URL rule, passed 2.1 hours later), 7
  got a human reviewed-safe, 363 have nothing Active. And what a flag costs
  users: Manager installs a Flagged version anyway when ComfyUI listens on
  127.0.0.1 (Desktop and portable do), and Pending has no status gate.

  **Fresh-install receipt, the 4060, 2026-10-30 22:17-22:58 PT** (operator:
  "run it", then "nuke all models and such so it's fresh" -- done as a
  separate scratch install on D:, not by deleting the box's own models).
  Same ComfyUI 0.43.2 code copied without models, custom_nodes or user data;
  a new venv from the same Python 3.13.12; torch 2.12.1+cu130, the core
  requirements and comfyui-manager 4.2.2 downloaded fresh (10 minutes); every
  cache pointed at an empty folder. Then the user's path, in the browser:
  Extensions > search "old time radio" > version picker "Latest (2.3.47)" >
  Install. Manager downloaded the registry zip, unpacked 714 files and, on
  Windows, QUEUED the 31 requirement lines (one `uv pip install` each) for the
  next start; "Apply Changes" restart ran them all: 30 of 30 applicable
  packages present, kokoro skipped by its marker on 3.13, nvidia-vfx built
  from NVIDIA's index in 24 s; the pack's boot fetched the Kokoro ONNX model
  (326 MB) and 54 voices; `OK - All 23 nodes loaded successfully`. The shipped
  canonical at one act: the validator planned three pinned, hashed files
  (Stable Audio 3 music 2.27 GB, its text encoder 1.19 GB, the Gemma 4 E2B
  int8 writer 5.20 GB = 8.66 GB) and skipped the image model the lane does
  not use; `Prompt executed in 00:17:44` including the downloads,
  `obs_publish OK`, a 53 MB episode
  (`registry_install_20261030_225059__cart__vcam__none__koko__pubd__cg4e2__sa3_final.mp4`,
  kept in the 4060 Desktop install's obs). Models land as hard links shared
  with the HF cache, so nothing is stored twice. Scratch install removed
  afterwards; logs kept at `C:\Temp\otr_fresh_2347_logs` on the 4060.
  **Two Manager behaviours a user meets, neither a pack defect:** (1) with no
  Active release the card's version reads "nightly", so the card's plain
  Install clones GitHub main; choosing "Latest (2.3.47)" in the picker gets
  the registry release -- this goes away once a version is Active; (2) Manager
  refuses installs ("security_level must be normal or below, and network_mode
  must be personal_cloud") when ComfyUI listens on a network address; a
  local Desktop or portable install is unaffected.
* **2.3.46 was published earlier that night** (`bdebb3512`, 2026-10-30 20:19
  PT): the same code as 2.3.45; the one change is pyproject's classifiers,
  which now declare NO accelerator. ComfyUI-Manager's version picker compares
  the machine's short device name ("CUDA", "Metal", "ROCm", "CPU") against
  the registry's string ("GPU :: NVIDIA CUDA") as an exact match
  (ComfyUI_frontend issue 15364, open since 2026-08-17, fix PR 15468
  unmerged, frontend 1.59 has it), so any declared accelerator made EVERY
  machine, CUDA boxes included, read "GPU/Accelerator not supported"; an
  empty list is unrestricted. Registry record: Pending,
  `supported_accelerators = []`, the three OS tags, 32 dependencies; the
  install endpoint serves it. Codex and agy both advised waiting for 2.3.45's
  verdict and keeping an Active version up; the operator chose to publish
  now and delete 2.3.45 himself, and took their shared metadata verdict.
  **Restore `Environment :: GPU :: NVIDIA CUDA`, `:: Apple Metal` and
  `:: AMD ROCm` the day that frontend fix ships.** The stopping rule both
  reviewers gave, to hold from here: no further bump while the newest version
  is Pending or `reflag-pending-review`; bump only on a signed
  `policy-vN: <class>`, one lever per verdict; the "Security verification
  pending" line in the picker clears only when the scan passes. **How long
  to expect, measured 2026-10-31:** the registry's public
  `GET /versions?statuses=NodeVersionStatusPending` listed 88 Pending
  versions registry-wide, none older than 49 hours, so every version gets a
  status within about two days; re-read that endpoint before calling the
  wait stuck. (The public registry-backend's scan code, last changed
  2025-02-05, is not what production runs: production's install endpoint did
  not follow that code's version-string sort.) **Standing authorization
  (operator, 2026-10-30, "Fix and publish"):** if 2.3.46 comes back Flagged
  with a SIGNED policy class, fix the one cause the reason names (matched to
  the class, not the next lever in a list) and publish 2.3.47 without asking,
  full suite green on the bumped tree first; a bare `reflag-pending-review`,
  Pending or Banned changes nothing, and 2.3.46 is never deleted by a window.
  A one-time scheduled task, `otr-registry-verdict-2346`, reads the verdict
  2026-11-01 20:07 PST and acts on exactly this rule.
  **2.3.46 will most likely be auto-Flagged, and the fix is already on main
  (`17c820333`, 2026-10-31).** The registry's pattern scan has a rule our
  replica never modelled, `contains_custom_url_dependency` (strings
  `$plaintext_url`, `$whl_string`): any web address in a requirements file,
  a comment included, and a URL dependency in pyproject. comfyui-visage 1.0.0
  was Flagged on that one finding alone; the Active versions that carry such
  a line got there by a human's reviewed-safe. 2.3.45/2.3.46 carried exactly
  one: the `en_core_web_sm` wheel URL from G, the only difference from
  2.3.20's dependency files. K removed it (the Kokoro refusal names
  `python -m spacy download en_core_web_sm` on a 3.12 install; 3.13 never
  needed it) and the replica now models the rule. Publishing it as 2.3.47 is
  the operator's call; the scheduled task does it if 2.3.46 comes back
  flagged on that finding and nothing has been published since.

  **Registry-install receipt, the 4060, 2026-10-30 20:30-21:00 PT** (the box
  that owns the fresh-install path; ComfyUI 0.43.2, Python 3.13.12, frontend
  1.57.4, comfyui-manager 4.2.2 as a pip package, RTX 4060 Laptop 8 GB, torch
  2.12.1+cu130). Installed 2.3.46 the way Manager's `cnr_install` does it:
  the registry zip (11.7 MB) flattened into `custom_nodes\comfyui-old-time-radio`
  with a `.tracking` of 714 files, the git checkout renamed aside, then
  `pip install <line>` for each of the 32 requirement lines with the venv's
  interpreter, Manager's order: 59 s, 0 failures. `nvidia-vfx` was uninstalled
  first so the stub was measured for real: it built
  `nvidia_vfx-0.2.0.0-cp312-abi3-win_amd64.whl` (436 MB) in 25 s; the
  `en_core_web_sm` line answered "Ignoring ... markers don't match" on 3.13 as
  designed, kokoro likewise, kokoro-onnx 0.6.1 and the phonemizers were
  already there; imageio-ffmpeg 0.6.0 and av 18.1.0 present. Boot: 23 `OTR_`
  classes in `/object_info`; with Manager enabled the console printed
  `[OldTimeRadio] OK - All 23 nodes loaded successfully` and registered
  `GET /otr/latest_ledger` (under `--disable-all-custom-nodes` the print is
  absent from the log, the count is not). Run: the shipped
  `workflows/otr_canonical.json` (sha256 identical to the repo's) at one act
  through `scripts/otr_canonical_api_run.py` over an ssh tunnel: RESULT
  SUCCESS, "Prompt executed in 332.21 seconds", `obs_publish OK` ->
  `registry_check_20261030_204304__pori__vcam__none__koko__marc__cg4e2__sa3_final.mp4`
  (66 MB) in that install's `output\otr\obs`. Manager's picker on that
  frontend, read through the tunnel: the card says `2.3.46 > Oct 30, 2026,
  fluxus, 79 downloads` with a triangle beside Enabled; the picker's rows are
  "Latest (2.3.46)" carrying "Security verification pending - compatibility
  cannot be verified" and "Latest stable" greyed with "This pack has no
  Active releases."; the words "GPU/Accelerator" and "not supported" appear
  nowhere (the classifier change verified on a second machine and frontend);
  Node Pack Info shows Status "Conflicting", which is that frontend's word for
  an unverified version (the left nav counts it as "Conflicting 1"). What a
  new user gets today: a working pack after one extra click on "Latest",
  with a triangle that says the scan is pending. Restored afterwards: the
  test copy removed, the git checkout re-enabled (still at `1e5e0af94`, that
  box's own business), the four test tasks deleted; the venv holds
  `nvidia-vfx 0.2.0.0` as it did before.
* **2.3.45 was published first that night** (`8b0f26173`, 2026-10-30 17:25
  PT, at the operator's word "once you're all done, publish your best guess
  and wait"): the registry hardening below reaches the registry. It landed
  **Pending** with 32 dependencies recorded -- the registry accepted both new
  spellings, the `nvidia-vfx` platform marker and the `en_core_web_sm` wheel
  URL -- and the publish Action (run 41150051568) was green. Release gate as
  cut: the full suite on the bumped tree, 19,172 passed, 169 skipped, 1
  xfailed, no failures (a first run on the bumped tree found one test still
  faking `urlopen` after H's opener; `4dd87d08d` J fixed it); scan replica 0
  on every commit. What to watch: a clean automated scan auto-Actives; a
  flagged one comes back `policy-vN: <class>` after `reflag-pending-review`,
  and the backup plan in the next bullet says which lever that text selects.
* **2.3.44 was the previous published version** (`e43e278e7`, cut from the 4060
  on 2026-10-29 at the operator's word, "Release tonight"): the AnimateDiff
  rip reaches the registry. It landed **Pending**, and
  `/nodes/comfyui-old-time-radio/install` serves it already, with the same 31
  dependencies as 2.3.43. Its 714-file zip matches git at `e43e278e7` byte for
  byte, with no `contest/`; against 2.3.43's 716 it drops the two retired lab
  engine files and changes nothing else but the rip, its docs and the version
  stamps. Expect it to go Flagged like 2.3.21-2.3.43 (below). The release
  gate, kept for the next one: on this box the full suite had the same 23
  failures on 2.3.43 and on HEAD, plus
  `test_cache_persist_failure_does_not_mask_render_exception`, which failed
  by thread schedule: it raised on the third CALL, and Google TTS renders its
  lines in parallel (cloud fan-out), so when line 1 made that call nothing
  was stamped or flushed. Fixed the same night: it raises on line 3 now,
  proven with each line held back in turn.
* **Delete `v2.0-alpha`.** Unblocked: 2.1.1 is Active, the registry icon points
  at `/main/`, and the last live pin -- the RunPod bootstrap `curl` in
  RUNPOD_INSTALL -- moved to `/main/` on 2026-09-25. One click, his.
* **Flagged registry versions -- diagnosed 2026-10-30, and it IS a code
  finding.** Every registry version from 2.3.21 to 2.3.43 is Flagged (21 of
  them; 2.3.41 and 2.3.42 never appeared on the registry), 2.3.20
  (2026-10-01) is the newest Active one, and 2.3.44 is Pending. [Superseded
  the same night: he soft-deleted every version but 2.3.45 from the registry
  page. A direct sweep of `/versions/2.3.0` through `/versions/2.3.45` read
  44 rows Deleted, 2.3.37 still Flagged mid-sweep, 2.3.45 Pending. Two
  corrections it measured: 2.3.41 and 2.3.42 HAD been on the registry (now
  Deleted), and the versions LIST endpoint hides Deleted rows and returns
  different row sets from different replicas (19 rows one read, 34 the
  next), so only a per-version GET is a fact about a version.] Read with
  `?include_status_reason=true`, the verdicts come in two eras. 2.3.21-2.3.33
  carry `policy-v0.6` class verdicts (arbitrary-file-read, -write,
  path-traversal, information-disclosure) that PBUG-20261018-01 fixed by
  2.3.34. 2.3.34 and 2.3.35 carry `policy-v0.7: code-install`: `rtx_vsr` ran
  `python -m pip install nvidia-vfx` at load, which the registry's published
  standards forbid ("runtime package installation through subprocess calls is
  not permitted"). 2.3.36-2.3.43 sit at `policy-v0.7: reflag-pending-review`,
  the queue state every flagged pack gets before its verdict (kjnodes 1.5.3
  and rgthree-comfy got the same words this month), and every one of them
  still shipped that install. PBUG-20261030-01 removes it: `load` imports
  the SDK and otherwise refuses by name, the composite still degrades to
  `off`, and since `8667ab55c` the SDK is a declared dependency (below). A
  clean automated scan auto-Actives (22 packs did in October); a flagged one
  waits for the reviewer, whose last pass over OTR stopped at 2.3.35.
* **2.3.45 is the registry-hardening release -- what it carries, and the
  backup plan if it is flagged again (2026-10-30).** Twelve commits on `main`
  between 2.3.44 and the release, `68d0a1417..4dd87d08d`: the run-time pip is
  gone (`68d0a1417`, `9112ef498`), then "Registry sinks" A-J, where I
  (`74c4deada`) folds the four Codex items that held (the still-cache probe
  refuses by text, a receipt's confined spelling is the one used, the card is
  named even when the SDK imports, a relative `..` run is scrubbed), J
  (`4dd87d08d`) names the result GET's transport so tests fake it, and H folds the
  Sonnet refutation of the pushed diff (the ledger route's scrubber stopped
  at a space and served a user name, the result download followed a redirect
  off https, the Google POST path carried the key across a redirect; Codex's
  first QA pass produced nothing -- OpenAI's safeguard flagged the brief's
  wording -- and was re-run as the defensive review it is). Two panels were
  asked what else the policy reviewer would flag -- Codex Astra (eleven
  file-access claims) and Gemini Argon (twelve, run by the operator) -- and a
  Sonnet fan-out reproduced every claim against the real files with executed
  probes before any code moved. The panel proposed; the probes disposed.
  Scan replica 0 findings on HEAD; scoped suite green on every push; the
  Linux install check (`linux_install_check.yml`, runs 41143993912 and
  41143997369) installed the new requirements on Python 3.13 and 3.12: the
  nvidia-vfx stub built NVIDIA's 443 MB `cp312-abi3` manylinux wheel on both,
  `en_core_web_sm` 3.8.0 landed on 3.12 and was skipped by its marker on 3.13.

  Astra's eleven, each closed by a commit with a test that reproduces the
  escape (`50ccbbd0a` A, `36ca25d68` B, `502aeeda6` C; `164d205d0` D folds
  the Codex review of C):

  | # | class the reviewer would write | verdict | where it is closed |
  |---|---|---|---|
  | 1 | arbitrary-file-read, information-disclosure: a ledger `char_id` stat'ed and hashed as a file | CONFIRMED | A: `_otr_producer_clips._as_file` hashes only inside the read roots |
  | 2 | path-traversal, arbitrary-file-write: `content_hash` became a filename tail | CONFIRMED (textual, no link needed) | A: `render_driver._still_spine_materialize_row` hex-only digest, destination confined |
  | 3 | code-install: `tokenizer*` fetched a `.py` from a ledger-named repo | CONFIRMED as download only, execution refuted | A: `_otr_model_catalog.IGNORE_PATTERNS` excludes code and binaries |
  | 4 | arbitrary-file-write through a junction at the episode stills dir | CONFIRMED (planted link) | C: `portrait_ledger.episode_stills_dir`, dispatcher copy and manifest confined |
  | 5 | arbitrary-file-write: derived sidecars (caption .ass, credits frames and concat, composite .qa.json) | CONFIRMED (planted link) | C: each sidecar confined where it is built |
  | 6 | arbitrary-file-read: bundle children (`manifest.json`, `cards.json`) opened after only the parent was proven | CONFIRMED (planted link) | B: children confined with `roots=[bundle]`; cards must be listed |
  | 7 | arbitrary-file-read: case-folded membership, raw spelling opened | CONFIRMED (harmless on NTFS) | B: exact membership, manifest canonicalized, ledger confined |
  | 8 | information-disclosure: the freezer copied through links and junctions | CONFIRMED (planted link) | B: every source proven inside the episode before the copy |
  | 9 | producer clip bundles via a planted junction | REFUTED on its spelling (regex-pinned, root realpath-checked) | C: hardened anyway, one call per site |
  | 10 | arbitrary-file-read: listed frames opened and handed to ffmpeg unchecked | CONFIRMED (planted link) | C: `directory_clip.list_directory_frames` refuses a link child |
  | 11 | arbitrary-file-read: fingerprint hooks stat the raw spelling after proving another | CONFIRMED (IS_CHANGED only) | C: `_quiet_file_sha256` and the composite hook use the proven spelling |

  Argon's twelve (`636b18227` E, `438e98081` F, `8667ab55c` G):

  | rank | class | verdict | where it is closed |
  |---|---|---|---|
  | 1 | code-install: misaki's English G2P pip-installs spaCy's model mid-render when absent | CONFIRMED | F: the Kokoro backend refuses by name before KPipeline; G: `en_core_web_sm` declared by its release wheel under kokoro's marker |
  | 2 | code-install / arbitrary-file-write / ssrf: `validate_model_id` Path 3 admits any `org/name` repo; `tokenizer*` admitted `.py` | CONFIRMED as download only | F: `IGNORE_PATTERNS` excludes code, binaries and the pack's own receipt; the catalog restriction itself is a product decision, OPEN (below) |
  | 3 | any-code-execute: `prestartup_script.py` loads the pack's own HF-home helper with `exec_module` | reads the pack's own file; optics only | OPEN, product decision (below) |
  | 4 | ffmpeg concat injection: a newline in a filename is a second `file` directive | CONFIRMED with real ffmpeg | F: `_otr_paths._refuse_by_text` refuses every control character; `directory_clip` refuses a listed name carrying one |
  | 5 | credentialed path injection: a ledger `provider_voice_id` interpolated into the Comfy proxy's URL path | CONFIRMED | F: `eng_cloud_elevenlabs` accepts `[A-Za-z0-9_-]{1,64}` and nothing else |
  | 6 | path-traversal / arbitrary-file-stat: receipt keys stat'ed unconfined; the receipt itself fetched from a repository | CONFIRMED | F: `_otr_llm_folder._receipt` requires every key inside its folder; the receipt name is never fetched |
  | 7 | unsolicited boot download: Kokoro voice and ONNX fetches unpinned; `ffmpeg-downloader` declared and never invoked | CONFIRMED | G: ffmpeg-downloader dropped with the resolver step that preferred it (imageio-ffmpeg encodes, PyAV probes, as Comfy-Org's own nodes do); boot-time pinning OPEN (below) |
  | 8 | information-disclosure: `GET /otr/latest_ledger` scrubbed only whole-string paths | CONFIRMED | F: `_otr_scrub_paths` scrubs a path token wherever it sits, keys included, and withholds past depth 24 |
  | 9 | credential leak on redirect: the Google key followed a cross-origin redirect | CONFIRMED | E: `_KeyStaysOnOrigin` strips it; `_absolute_url` pins the origin |
  | 10 | insecure temp file: chatterbox sidecar via `tempfile.mktemp` | CONFIRMED | F: the pack's mkstemp allocator under the in-tree scratch folder |
  | 11 | arbitrary-file-read / unguarded fetch: omni-video `_image_part` read an unconfined path; the cloud download was unbounded and any scheme | CONFIRMED | E: `confine_to_read_roots`; https-only, 2 GiB ceiling, partial file unlinked |
  | 12 | scanner-evasion optics: shipped comments said a spelling "clears" a scanner literal | CONFIRMED (comments) | F: eighteen comments state the invariant the spelling serves |

  **Three dependency decisions, his (2026-10-30):** `nvidia-vfx>=0.2,<0.3`
  is DECLARED the way Comfy-Org's own ComfyUI_Nvidia_VFX_Nodes declares it,
  under a marker for the wheels pypi.nvidia.com publishes (win_amd64, linux
  x86_64; the PyPI entry is a wheel-stub that fails the whole install
  elsewhere) -- an AMD or Intel x86-64 box downloads 540 MB it cannot use and
  the engine refuses by hardware, a cost he took over a run-time install;
  `en_core_web_sm` declared by its GitHub release wheel (best practice over a
  gated or automatic download, the Kokoro-ONNX reasoning); `ffmpeg-downloader`
  dropped. Each is also an A/B lever if the next verdict flags.

  **Left OPEN as product decisions, not taken on the diff:** (a) Path 3 of
  `validate_model_id` still admits any `org/name` repository when
  auto-download is on -- restricting the writer to the curated catalog is a
  feature cut, his call; (b) the boot-time Kokoro voice and ONNX fetches are
  unpinned (hash-pinning is a `_otr_kokoro_voice_prefetch.py` change plus a
  manifest); (c) prestartup's `exec_module` of the pack's own helper could be
  a plain import. None of the three is a registry standards violation on the
  published text; each is on the A/B list below in the order the panel
  ranked them.

  **Metadata defect, CLOSED in 2.3.46 the other way round** (the frontend's
  exact-match bug above means no accelerator classifier at all is the only
  clean picker today; what follows is the diagnosis as first written):
  pyproject's classifiers declared
  `Environment :: GPU :: NVIDIA CUDA` alone (since 2.3.38), so the registry
  records `supported_accelerators = ['GPU :: NVIDIA CUDA']` and Manager tells
  every Mac, AMD and CPU box "GPU/Accelerator not supported" -- while the pack
  ships Mac and AMD workflows. Add `Environment :: GPU :: Apple Metal` and
  `Environment :: GPU :: AMD ROCm` (the registry spec lists those; it has no
  CPU classifier, so a CPU-only box will always see the warning on any pack
  that declares accelerators). Editing pyproject fires a publish, so this
  waits for 2.3.46 rather than stacking a Pending version under review.

  **If 2.3.45 is flagged: the backup plan, one lever per version.** Codex
  (gpt-5.6-sol, file-grounded, 2026-10-30) ranked the levers and agreed with
  the driver's own order; it also grepped the 714-file shipped set for
  anything A-G does not name and found no further lever (the three
  non-literal imports read checked-in tables; the two writes outside the
  output tree are the HF-cache probe and the fixed Comfy models folder).
  Rule zero: `reflag-pending-review` is the queue, not a verdict -- it alone
  justifies no change. Wait for a signed `policy-vN: <class>`, read its text,
  then pull ONE lever and publish the next patch version:
  1. **Revert the `nvidia-vfx` declaration** to the documented manual pip line
     (the refusal hint and the `pip_dependency` lane already carry the line;
     the lane word goes back to manual) -- when the flag names `nvidia-vfx`,
     `pypi.nvidia.com`, a wheel-stub or a third-party index, or says
     `code-install` with no file:line at a Python call. A structured
     `subprocess-pip-install` finding that points at a Python call means fix
     that call instead, not this. Cost: RTX VSR becomes a one-line manual
     setup on NVIDIA; AMD and Intel lose nothing.
  2. **Revert the `en_core_web_sm` URL line** to the refusal plus the
     documented `python -m spacy download en_core_web_sm` -- when the flag
     says direct-url dependency, external wheel, supply-chain, or names
     `en_core_web_sm` or GitHub; or when lever 1 was pulled and the same
     signed class persists. Cost: English Kokoro on Python below 3.13 needs
     one manual line on a fresh install.
  3. **Path 3 of `validate_model_id` goes curated-only** while auto-download
     is on -- when the flag says arbitrary-download, user-controlled model
     fetch, remote model download, or cites `snapshot_download`. Cost: a
     custom remote writer repository is downloaded by hand first; curated
     rows and already-local models are untouched.
  Not levers on their own: boot-time fetch pinning, prestartup's
  `exec_module`, the ledger route, the spawn boundary. None violates the
  published text and none matches an observed verdict class; take one only
  when the flag text names it. Every lever is a code decision he has already
  weighed once; pulling one needs his word, since it removes a convenience
  the current version promises.
* **Comfy Desktop's registry Install is intermittent** (PBUG-20260925-01: a
  green "installed" toast and nothing on disk, twice; then fine). Not ours to
  fix; worth telling Comfy-Org, with the 4060's timeline. His Discord.

## 2. CODE -- decided, in order

### 0u. Qwen4-35B-A3B, the 16 GB NVIDIA writer -- landed and proven 2026-12-30; three things open

Operator: "Make Qwen4-35B-A3B the default writer for ALL NVIDIA 16 GB paths."
Both slots of every `otr_16gb_*` workflow name `smalltide:qwen4-35b-a3b-nvfp4`, and
`default_writer_for_host` gives it to a fresh or emptied writer on a 16 GB NVIDIA
card that can run it. Every other tier, the canonical and every saved workflow
keep the writer they had.

**Design** (kibitz-runs/2026-12-30-qwen4-writer): SmallTide v0.4.4 runs as a
loopback server the pack owns (`_otr_smalltide_install.py`, `_otr_smalltide_backend.py`).
It has no schema enforcement and no token mask to reach, so
`_otr_smalltide_grammar.py` checks the text as it streams, keeps the legal part and
asks again from there. A key the model misses three times is written for it; a value
never is.

**Proven:** `impunity_claim_20261230_185044` (`otr_16gb_low`, three acts, RTX 5080)
in `otr/obs/`. Both slots were Qwen4, one start served the whole script, and the
server was gone before the voices. It also found PBUG-20261230-01.

**OWED:**
1. PBUG-20261230-01's fix has unit proof only: one leg on a source bank whose notes
   Qwen4 finishes.
2. Linux x86-64: SmallTide publishes no build, so an `otr_16gb_*` workflow stops
   there and asks for another writer.
3. No comparison of its stories with the native 12B's has been made.

### 0t. Final audit 2026-11-19 -- code landed (2.3.53 + follow-ups); what is left

The report is `C:\Users\jeffr\Documents\ComfyUI\otr_reviews\OTR-final-audit-and-coding-plan.md`.

**Already true, proven on a live 2-act canonical leg** (obs `desk_ink_20261119_025209_..._final.mp4`):
- the act-break bridge is L = R (0.195/0.195);
- SlotContract runs at 29.6 tok/s (22.7 before).
- His ear, 2026-11-19: the closing line sounds fine under the 500 ms crossfade, so N-A1 is closed with no change.

**Pushed after 2.3.53 and not yet released:**
- O6 streaming encode, `fd858c5a` + `afe5de74`;
- the Studio `::1` bind, reconcile body and no-MAKE-without-choices fixes, `da718ca7`;
- the theme cue lengths, Bark prepare and SA3 per-call pins, `20e172d0`.

These ride the next bump, once 2.3.53 is Active or Flagged.

**Left:**

1. **Studio double render (N-S1).** The plain-episode path keeps no attempt record, so a lost submit reply or a settle timeout re-enables MAKE while ComfyUI keeps rendering. This needs a design choice: hold an attempt as the producer path does, or check ComfyUI's queue.
2. **Mux episode identity.** `_master_wav_owes_a_delivery_gain` and `_obs_basename` read the in-flight ledger without an identity check. The existing stem check cannot be reused, because the master WAV keeps its `pending_` name after the episode is retitled. It needs a rename-proof key.
3. **Operator decision on the spaCy wheel.** agy rated the 2.3.51 boot-time spaCy wheel fetch a HIGH registry-policy risk. Revisit it only if 2.3.53 is Flagged.
4. **One Google-writer leg** should log "Build 3 slot drama contracts: N slot(s)" (PBUG-20261119-02).
5. **IndexTTS2 device and `mktemp`: on purpose, not changed.** `eng_indextts2.py` is byte-fingerprinted for the Lemmy route, so an edit demotes the route.

### 0p. Gemini audit 2026-10-13 -- code landed; three live proofs and one row left

The seven fixes and both forks are code on `claude/vigilant-lamport-p6x7ck`
(PR jbrick2070/ComfyUI-OldTimeRadio#7), each scoped suite diffed against its
same-HEAD baseline with no new failure: the act-break bridge cue is mixed
before the master WAV is written and hashed (`c1ace8cd`); IndexTTS2 reaps its
worker and partial WAV on every failure branch (`26eb9212`); the `ltx_8gb`
refusals point at `otr_fetch_lane_weights.py ltx_8gb`, now pinned to revision,
bytes and SHA-256 (`c14d21c5`); four tests that guarded nothing now do, and
the forbidden-pattern sweep judges each hit where it sits (`94c290cc`); the
public-domain fetch normalizes each work once (`96f3e917`); the v1 ledger
viewer is retired (`d41f25b3`); the dead-symbol wave (`4f24985a`); F1 ripped
`audio_motion_profile` and F2 wired the acceptance grader into
`OTR_VideoRenderBatch` (`491ac7a1`, `09db856c`). CastLock's announcer bank lookups stayed:
they are live admission checks.

Left, in order. Every one needs this box or the 5080 after the PR merges:

1. **The bridge, by ear.** One 2-act canonical leg to `otr/obs`; his ear on
   the act break. The log reads `[EpisodeAssembler] mixed interstitial cue`
   BEFORE the master is written now. Then the PBUG (admission rule: the
   evidence is any episode published since 2026-09-15 with a `music_inter`
   line, whose `<ep>_master.wav` is digital silence in that row's window) and
   its Bible entry; `tests/test_interstitial_cue_reaches_master.py` is the
   executable coverage.
2. **The IndexTTS2 orphan, forced.** A PBUG needs a smoke on a 16 GB box with
   the IndexTTS2 venv: `OTR_SIDECAR_REQUEST_TIMEOUT=1`, one line, then the
   process list shows no worker left behind. Coverage:
   `tests/test_indextts2_worker_lifecycle.py`.
3. **The grader's first real episode.** Any video leg: read
   `acceptance_finding_count` in `node_episode_report.json`. Zero, or each
   `[OTR_VideoRenderBatch] acceptance:` log line names a real gap. The grader
   already passes a sanctioned (floored) beat.
4. **Port one thing into the GPU reset script.** `otr_reset_gpu_box.ps1` is gone
   (2026-10-14); `scripts/otr_reset_gpu.ps1` is the one reset script, and
   `tests/test_reset_gpu_selection.py` now pins its protected-process list (there
   was no test before; the old line calling it "the tested one" was wrong). The
   deleted copy did one thing better: it polled up to 40 s for VRAM to drop,
   where the survivor checks once after a fixed 6 s, so a slow release reads as
   "RESET INCOMPLETE". Porting the poll needs real PowerShell, which the cloud
   container lacks: the 4060 or the 5080 does it, running the script once.

The B7 sweep gate (`tests/test_b7_forbidden_sweep.py`) diffs against tag
`s29-clean-slate-gate`, which exists only on the 5080's clone; run it there
once after the merge.

### 0q. Dead code: what the reachability pass left for a ruling (2026-10-14)

Five commits landed (`4d92cfaf` `0d461867` `e6daae04` `f74316a5` `22231ffa`; about
2,600 lines, three finished one-shot scripts among them), and then the last three
scripts with no reader (`otr_build_obs_listen_page`, `otr_gemma4_doctor`,
`otr_tail_logs`) went at the operator's word, and `retry_taxonomy`'s retry policy
went once the Bug Bible showed it pinned none of it. A symbol is dead when
nothing reachable from the pack's real roots (the node table in `__init__.py`,
`scripts/`, `tools/`) reads it. Tests are neither roots nor evidence: a test that is
a symbol's only reader is read for what it asserts, then deleted with a subject
that was only itself, retargeted onto the live path when it pinned live behaviour
through the dead helper, or kept when it is an oracle, a drift guard or an inverted
tripwire. The 119 symbols the pass still lists are overwhelmingly that last kind.
Each of these survived on purpose and needs a ruling, not a deletion:

- **Role-query aliases.** `engines_for_role` / `default_engine_for_role` on the audio,
  image, video and upscale registries, the two `EngineRegistry` base methods and the
  upscale `is_registered`: no production caller, kept as the "1:1 registry surface"
  and as the query API the capability-matrix tests read. All or none: delete the
  family and let the matrices read `descriptor_for_engine`, or declare it public.
- **`OTR_VIDEO_MUTE`** (`cloud_media_backend`): an inert knob for an operator
  amendment (2026-07-02) that nothing enforces. Enforce it or retire it.
- **Closed vocabulary.** The still-plan cardinalities `per_recurring_subject` and
  `per_bookend_role` and the aspect `portrait` have no declarer left; `Quality` and
  `Policy` on `VideoRequest` have no reader or writer. Removing one narrows what the
  schema accepts, so it is a schema ruling.
- **Parked D2c few-shot** (`render_prompt`, `render_few_shot_block`, `PeriodExemplar`):
  pinned unwired on purpose by a test.
- **`profile_max_render_frames`** and `_active_profile`: the KNOWN OPEN cap-authority
  row in the standing rulings.

### 0s. Muse review queue: MRKT edited the 5080's files (2026-10-14 -- live proof open)

Operator, 2026-10-14: "MRKT may edit the canonical workflow while the 5080 is
busy." So the 4060 crossed the section 1 split for one queue -- VF-01 (NVENC
probe recovers from a transient failure), voice V1-V3, the story-path banks
(OR/SH/PD/MS), the viz-channel round-trip cut, and the early-scopes retirement,
which removed `OTR_SignalLostVideo.draw_scopes` from `otr_canonical.json` and
regenerated all 26 variants (trailing widget, zero `dst_slot` repairs, 27/27
graphs censused, nothing outside node 12 changed). No 5080 window was live to
agree in-message, so this row is the record. **The 5080 should pull before it
next opens `otr_canonical.json`.**

**Final MRKT 8 GB one-act leg: PASSED on `9f653c1a`.** `otr_8gb_low`, RESULT
SUCCESS, 383 s prompt / 391 s wall, `obs_publish OK` ->
`three_boxes_20261014_123150__...final.mp4` (85.5 s, 1920x1080 h264 + aac),
node 12 on `h264_nvenc`, 0 acceptance findings, 0 tracebacks, peak 7.1 GB of
8 GB; live `/object_info` shows node 12 without `draw_scopes`. Receipt:
`D:\otr-4060-testing\qa-20261014-final-1act\RESULTS.md` on MRKT.

Two video-lane items from the same review landed after it: the Ghost
`prepare()` unwind (`a87d8257`) and the mesh single digest (`a39d1e42`), both
CPU-proven only. Correction to `a87d8257`'s message: `otr_8gb_animatediff`
DOES run a Ghost lane (`animatediff15_v3_haunted_video`); MRKT simply has none
of its weights (SD1.5 fp16, `v3_sd15_mm.ckpt`, `v3_sd15_adapter.ckpt`), so the
live proof belongs to a box that has them. Open: the review's item 3 --
profile green / rainbow / mandala (audio analysis, per-clip prep, per-frame
paint+CRT, encode) on a quiet box before choosing any further change.

**Released as 2.3.27 (`b9733a23`, 2026-10-14 21:31 UTC): publish Action
green, registry row Pending with 31 dependencies.** The mux hardening after
the last live leg (`2c901787` `39508e1a` `9e763d14`) is failure-path only and
unit-proven; the next MRKT leg on any later tree re-proves the shipped path.

**Mux finishing (Muse review, 4 items) landed and is live-proven on MRKT.**
`733c2386` + QA follow-ups `4a406d20` `b4a1f00f` `2c901787`: finals are
replaced only by validated candidates (OBS ones staged in `obs/.otr_staging`),
the terminal stamp writes only the ledger that answers for the video's stem,
Cancel is polled at each finishing boundary with Comfy's own exception, and a
missing audio/video stream is refused by name (`STREAM_MISSING`). Two more
`otr_8gb_low` one-act legs passed: on `733c2386` (648 s wall, 145 MB final,
no staging residue) and on `b4a1f00f` (487 s wall, 91.6 MB, peak 6.8 GB).
Receipts: `D:\otr-4060-testing\qa-20261014-final-1act-mux` and `-b4a1`.

**Measured speedup (MRKT, quiet CPU, `3b655fde` vs HEAD, byte-identical
output):** node 12 floor frame 75.8 -> 71.2 ms (-6.1%); camera painter
90.8 -> 83.2 ms (-8.4%); rainbow 89.4 -> 81.7 ms (-8.7%); green 82.1 ->
74.0 ms (-9.8%); whole-clip audio analysis 0.28 -> 0.01 s.

**Replay A/B, 2.3.26 (`ac768f1e`) vs 2.3.27 (main), MRKT, 2026-10-14.** One
`otr_8gb_low` one-act episode frozen (`otr_freeze_replay_bundle.py`, 36 planned
shots) and replayed through the canonical driver (`--replay-from`) four times,
alternating, each on a FRESH server (ComfyUI caches node outputs between
prompts), the same junction repointed at a worktree of the old commit, CPU
otherwise idle. A replay skips writing and TTS and re-runs the video phase and
the publish tail -- exactly where the 2.3.27 changes are. All four published
the same 123.6 s video / 94.0 s audio, 0 tracebacks.

| | 2.3.26 | 2.3.27 |
|---|---|---|
| prompt time | 337.0 s, 309.9 s | 298.4 s, 295.9 s |
| video-beat rendering (render_driver span) | 141.8 s, 128.7 s | 122.5 s, 117.9 s |
| node 12 floor, 2,350 frames | 58.0 s, 56.3 s | 53.9 s, 55.9 s |

Mean -8.1% on this post-writing part; 2.3.27 won both pairs, but the two
2.3.26 runs differed by 27 s, so read it as 4-12%. Writing and TTS (5-8 min
of a real episode) are unchanged, so a ~10 min one-act episode saves roughly
15-30 s. Receipts and scripts: `D:\otr-4060-testing\qa-20261014-replay-ab`
(`ab_results.json`, timestamped logs); the bundle stays at
`<output>\otr\episodes\_replay\signal_lost_the_rainbow_boxes_20261014_145758`
for any future A/B.

### 0r. 8 GB regression: every 8 GB graph, 1 act, fastest first (MRKT -- open; legs 1-2 passed on 2.3.26)

Operator, 2026-10-14: "run 1 act from fastest to longest 8gb on this rig to
regress", and again after 2.3.25: "let's remember to run the local Comfy 8 GB
test here too." 2.3.24 removed about 1,200 lines from nodes/ (dead-code waves,
the retry policy) and 2.3.25 retired the Veo engine; neither changed an 8 GB
graph, so this is a regression pass over every 8 GB graph on the 2.3.25 tree,
not a new proof. The cloud session that published both has no GPU and no
peer window was reachable; this is the 4060's (MRKT) row. Pull to 2.3.25
(`1b8b0dbc` or later) first.

Same driver and settings as the 2026-10-13 MRKT receipt, one leg at a time,
reset between legs (section 4), each leg must reach `otr/obs/`:

    python scripts/otr_canonical_api_run.py --comfyui-url http://127.0.0.1:8188 --workflow-id <id> --act-count 1

| order | profile | expected 1-act wall (from earlier MRKT receipts) |
| --- | --- | --- |
| 1 | `otr_8gb_low` | ~6-10 min (1-act 6:10 on 2026-10-13, 9:49 on 09-26) |
| 2 | `otr_8gb_still` | ~15-20 min (3-act 37:21) |
| 3 | `otr_8gb_video` | ~15-20 min (3-act 41:16 / 46:20) |
| 4 | `otr_8gb_animatediff` | ~35-40 min (3-act 1:40:31) |
| 5 | `otr_8gb_ltx25_audio_in` | ~2 h (1-act 2:00:29 on 09-25) |
| 6 | `otr_8gb_ltx25_mime` | ~2 h, never measured (same weights as foley) |
| 7 | `otr_8gb_ltx25_foley` | ~2 h+ (3-act 6:26:58) |

Per leg, record: episode id, RESULT, obs_publish, wall, sampled peak VRAM,
acceptance_finding_count, and any Traceback / AttributeError / ImportError
(an import of a deleted name would surface as one of these). A failure is a
fix or a revert commit with the reason; a pass closes the row.

**Where it stands (2026-10-16).** The MRKT session ran it on the 2.3.26 tree
(`ac768f1e`) on 2026-10-14 and recorded this only in its own transcript, so it
is copied here before it is lost; the laptop then went unreachable (the
operator: "i crashed").

| leg | result | wall | peak VRAM | grader | notes |
| --- | --- | --- | --- | --- | --- |
| 1 `otr_8gb_low` | PASS, obs_publish OK | 14:39 | 7605 MiB | 0 | `floor_confession_20261014_002030`, 73.8 s; slower than the 6-10 min estimate, not investigated |
| 2 `otr_8gb_still` | PASS, obs_publish OK | 11:43 | 7403 MiB | 0 | 133.7 s mp4 |
| 3 `otr_8gb_video` | BLOCKED | -- | -- | -- | exit 1: the lane's weights are not on MRKT (Desktop Shared models hold 0 of them); nothing was downloaded |
| 4-7 | not run | | | | same cause: ltx_8gb 16.1 GB, haunted 3.6 GB, ltx25_16gb 25.4 GB, about 45 GB in all; the download is the operator's call and was still open |

No Traceback, AttributeError, NameError or ImportError on legs 1-2 (only the
disabled optional triton line), so nothing deleted in 2.3.24-2.3.26 broke the
two lanes that ran.

**What changed since, and why the rerun is worth more now:** `232e372d`
(2026-10-15) moved the three 8 GB LTX 2.5 lanes to a single stage decoded at
832x480, not yet proven on a leg, and `ece6ed34` put every NVIDIA workflow on
`rtx_vsr`, which until 2.3.44 installed `nvidia-vfx` itself on first load
(`509e88bc`, `dd889dcc`; the install left on 2026-10-30, PBUG-20261030-01, so
the 4060 runs `pip install "nvidia-vfx>=0.2,<0.3"` once before these legs).
Rerun from current main, not 2.3.26: legs 1-2 again (rtx_vsr is
new on them), then legs 3-7 once the weights decision is made.

### 0. Voice-route deletion -- DONE 2026-09-26 (`88211ed2`), proven live

`nodes/_otr_voice_route.py` and everything that only compiled because of it
are gone, per [ROUTE_DELETION_PLAN](ROUTE_DELETION_PLAN.md); voice identity
is `RECURRING_CHARACTER_VOICES` + `reserved_for`. Full suite 16965 passed,
0 failed (= 16973 - 10 removed + 2 renamed, set-diffed). LIVE (5080, 1-act
`otr_8gb_low`, Lemmy forced in): PASS 9:26, `cold_iron_hum_20260926_053814`;
Lemmy cast on kokoro as `bm_george`, his recurring-table voice.

### 0m. No VRAM reserves; models unload after use -- DONE 2026-09-26

The operator: "I don't like messing with reserves"; "we need to unload models
after they are used, and if it OOMs we record it, not artificially create a
scenario". Code: `84c98900` `6f4cdd95` (H3), `205e96ad` `7c6e9cb2` (no reserve
knob anywhere, humo_diet deleted, launcher passes none), `64d1b256` `5df92ba4`
(the validator sets ComfyUI's own free_memory flag; a prompt-start sweep
clears an earlier failed prompt's writer LLM / Bark). Reviews: Sonnet on each,
agy and Cursor HOLD on the set.
LIVE, stock boot: H3 clip 1 rendered (243 frames, 864x480, peak 15,959 MB, no
OOM); on prompt end the card fell 15,460 -> 2,029 MiB in ~5 s (cancelled) and
to 1,824 MiB after the successful `rattling_tray_20260926_115907` (1 act,
otr_16gb_video, 1:45:46, in obs). Before this, a finished render stayed
~9-10 GB resident.
STILL OWED, not blocking: the clean H3 auto-download proof -- ref2va was moved
off the box to `C:\OTR-H3-moved-aside\`; `--video-lane h3_low_audio_in` on a
fresh boot must fetch it (21 GB) and render.

### 0n. The Comfy-native Gemma 4 writers -- SHIPPED 2026-09-26

ComfyUI ships an official `llm_gemma4_text_gen` template: the stock CLIPLoader
plus the built-in TextGenerate node, running Gemma 4 inside ComfyUI's own model
management. OTR now writes with the same models. **What ships (c1d071c4,
79923170):** the 16 and 24 GB NVIDIA workflows select
`comfy_native:gemma4-12b-int8-convrot`; the 8 GB NVIDIA workflows and the
canonical select `comfy_native:gemma4-e2b-it-int8-convrot` (`DEFAULT_LLM`); Mac
and AMD keep `Qwen/Qwen3.5-4B` (`QWEN_LLM`) until the native path is proven
there, and a fresh or emptied writer on those machines falls back to Qwen
(`default_writer_for_host`). Operator: "12x speed up is too hard to ignore";
"I want 12b fast where it fits because I think it tells better stories".

**Design** (kibitz-runs/2026-09-26-comfy-gemma-writer, r1-r3): an adapter that
speaks the transformers `generate()` subset over ComfyUI's `CLIP.generate`, so
the writer's three generation factories, halt rules, grammar and stop trimming
run unchanged; weights come through the queue-time preflight's pinned fetch;
`request_slot` gives them the same residency rules as a transformers writer;
teardown hands them back through ComfyUI's `unload_model_and_clones`. Each row
carries an 8192 working cap, because ComfyUI allocates the KV cache for
prompt + budget up front. The adapter closes ComfyUI's graph scope after every
call (PBUG-20260926-04, Bible 12.178) and primes the 12B's empty thought block
the way ComfyUI does.
Commits: 3687e592, 34e5e3a2, 5699e232, 810d3a26, 576103d3, 3b1aced6, f488f4d7,
67da20b9, 44877ade, 2b921bc5, 40b998e2 (E4B/12B rows), 1e7ef149 (12B thought
block), c1d071c4 (the switch), 79923170 (12B where it fits), a05b2cc8.

**Measured, 1-act canonical episodes, both writer slots on the row:**
| writer | 4060 8 GB steady / overall | 5080 16 GB steady / overall | peak | episode |
|---|---:|---:|---:|---|
| native Gemma 4 12B (16/24 GB) | does not fit | 41 / 36 tok/s | ~13.5 GB | 5080 dead_wire_20260926_184325 |
| native Gemma 4 E4B (no workflow) | -- | 84 / 46 tok/s | ~8.8 GB | 5080 tar_line_20260926_183241 |
| native Gemma 4 E2B (8 GB, canonical) | 63 / 45 tok/s | 124 / 63 tok/s | ~5.1 GB | 4060 clink_bone_20260926_175812, ink_secrets_20260926_190737 (shipped otr_8gb_video as-is, 11:30); 5080 knot_midnight_20260926_180140 |
| Qwen3.5-4B NF4 (8 GB before) | 13 / 12 tok/s | 14-17 / 14-16 tok/s | ~4.3 GB | 4060 cold drill full leg; 5080 t5cache + appcheck legs |
| Gemma 4 12B NF4 (16 GB before) | does not fit | 10 / 9-10 tok/s | ~7.3 GB | 5080 h3_stock legs |
"Steady" is the median over writer calls of 256+ tokens; "overall" includes
prefill and per-call overhead. Peaks are machine-wide nvidia-smi on the 5080,
the 4060 figure from its probe. Grammar-bound JSON held throughout (two typed
repairs in one 4060 script, none elsewhere). Every native weight fetched
itself, token-less.

**OWED:**
1. Mac and AMD: prove the native writer on that hardware (the Mac box; the
   Radeon tester), then move those rows.
2. The working cap: a 14k-token prompt probe decides whether 8192 can rise. No
   writer pass overflowed it in any episode above.
3. `scripts/otr_dropdown_matrix.py` still skips `comfy_native` rows and their
   writer-tooltip lines carry no fit tags; list them with the proven classes
   (nv8 for E2B, nv16 for 12B).

### 0o. Selective rolls -- SHIPPED 2026-09-26 (operator: "build all of it")

Two native multi-select COMBOs appended to the writer as its trailing widgets
(`style_roll_pool`, `language_roll_pool`; both `multiselect` and
`multi_select` keys -- core validates on one, the frontend mounts on the
other), and a new `roll (any language)` sentinel on `episode_language`. Empty
pool = the whole list; one = a pick, no receipt; two or more = a draw over
exactly those, receipted (`meta.style_roll` / new `meta.language_roll`,
seed `OTR_LANGUAGE_SEED`). The language roll resolves after the bank and
honours each row's `source_bank_exclusions` (the 09-18 ruling made every
lane eligible, so the earlier "fidelity banks refuse non-English" note was
stale); a replay under the roll keeps the frozen language, like Off. The
dynamic-style floor draws from the roll's own pool minus the dynamic lane
(byte-identical for the whole-list roll). Both API converters now send a
list widget value as `{"__value__": [...]}`, as the frontend does -- a bare
list reads as a link. App form: each pool under its dropdown (moved to the
foot of the form on 2026-09-28; see the amendment below). Docs:
`STYLES.md`, `MULTILINGUAL.md`. Tests: `tests/test_selective_rolls.py`
plus the pinned widget count 35 -> 37. **Owed:** a live app-view click of
the picker (the chain holds the 5080 tonight; a CPU-only server on another
port can do it), then one rolled episode.
**AMENDED 2026-09-27: the pools are typed lists now.** The owed click was
done on a CPU-only server (:8001, sandboxed): the app view (frontend 1.52.7)
drew both multi-selects as a BLANK CANVAS -- zero drawn pixels, no control --
with Nodes 2.0 off AND on, while STRING rows (source_ref, title) render real
inputs. That is the fallback this row named: both pools became STRING
(`anime, video_art`), parsed by the same `parse_roll_pool` (commas,
semicolons, new lines; a list saved by a 2.3.8 graph still reads). The
tooltips name every valid entry. Owed: one rolled episode.
**AMENDED 2026-09-28: clickable, and all at the foot.** The typed pools draw as
clickable checklists in the app view and the graph (`51fb394d`), and every
checklist -- these three plus the new video-lane and still-model pools --
sits at the foot of the app form after Space saver (`38faa134`; operator:
"all the clickbox sections are at the bottom after space saver"). The owed
rolled episode is settled: every canonical episode rolls its bank and style.

### 0a. Windows HF_HOME -- DONE 2026-09-25 (`a0875708`, `89a95212`)

One chooser pins a short root when the models-adjacent pin cannot fit
MAX_PATH ([HF_HOME_WINDOWS_PIN](HF_HOME_WINDOWS_PIN.md)); the prestartup
interaction followed in `89a95212`. Reviewed: Spark for Composer, plus
Sonnet, HOLD. 0c item 4 folded in and is resolved with it.

### 0b. The talking-face still mode -- RIPPED 2026-09-25 (`b118c377`)

Operator: "I don't want to bring it to the brand level of talking face."
Every `wants_talking_prompt` lookup, the `when_engine_talking` token,
`TALKING_PORTRAIT_GEOMETRY` and the packs' `portrait_look_talking` are gone
(`a0341900`: frozen ledgers from before the rip replay again). HuMo keeps its
own portrait framing; the audio-in lanes already get each character's clean
own voice (0b2 Step 1).

### 0b2. One lane per workflow, and drop "native" from the names (operator 2026-09-25, HARDENED)

**Step 1 -- DONE 2026-09-25 (commit 66272d49).** `otr_8gb_ltx25_native_audio_in`'s
`character_visual` was moved onto the same engine as `announcer_visual` and
`music_visual`, and the row's `display_name` no longer claims the audio-in
lane is unsafe for character faces (false per
`render_driver._uses_ambient_master_audio`, which already excludes
character-face beats from the ambient slice, 2026-06-26). Regenerated,
`--check` clean. STILL OWED: a live `otr_8gb_ltx25_audio_in` leg (1 act)
proving a character beat's lips track that character's own line, not the
mix -- code-complete and reviewed, not yet proven on hardware.

**Step 2 -- DONE 2026-09-25, mechanical rename, plain (no alias, no
back-compat -- a saved workflow naming an old engine id just stops
resolving).** Dropped "native" from the 7 engine ids
(`ltx25_native_foley_16gb` -> `ltx25_foley_16gb` and the other six the same
way) and the 4 workflow file stems it touched
(`otr_8gb_ltx25_native_foley.json` -> `otr_8gb_ltx25_foley.json`, `_mime`
and `_audio_in` the same way, `otr_24gb_native_foley.json` ->
`otr_24gb_foley.json`; the other 21 workflows keep their filename and only
change the engine ids they reference), plus the 3 lane-fetch weight-family
tokens in `otr_fetch_lane_weights.py` (`ltx25_native_16gb` ->
`ltx25_16gb`, `_24gb`, `_blackwell` likewise) that the plan's own
measurement grep caught but did not list by name. Shortcode VALUES
(`n16f`/`n24f`/`nbwf`/`n16m`/`n24m`/`n16a`/`n24a`) were left untouched --
only the dict keys renamed, so old published filenames keep their meaning.
`test_ltx25_native_lane_contract.py` renamed to `test_ltx25_lane_contract.py`.
Re-grep of the six search strings across the repo (excluding `otr/`, the
two append-only logs, and git history) found zero remaining hits meaning a
live engine id; every survivor is a generic English "native" (native
resolution, native audio track, `native_frame_count` the ledger field,
Python identifiers like `_native_dit`) or a reference to an
already-retired, unregistered id kept for historical accuracy. `--check`
clean, full suite green.
- DECIDED (operator 2026-09-25: "let's try keeping the engines if they
  work, and we can test them"): KEEP the four engines no workflow selects
  (`ltx25_foley_blackwell`, `ltx25_mime_24gb`,
  `ltx25_audio_in_24gb`, `minimax_h3_audio_in`) and PROVE each one:
  a 1-act leg per engine, hand-picked on the canonical, on hardware that
  fits it. One that fails is fixed or removed in the commit that says which.
  THE BAR (operator, same day): kept only if proven to work, not GGUF, and it
  downloads itself -- "if they required extra work, no". Measured against
  `_otr_visual_assets.planned_downloads`:
  * `ltx25_foley_blackwell` -- auto-downloads (NVFP4 transformer + the
    shared LTX 2.5 VAEs, upscaler and Gemma encoder). Needs a big Blackwell:
    prove it on a RunPod Blackwell pod.
  * `ltx25_mime_24gb`, `ltx25_audio_in_24gb` -- auto-download
    (int8 transformer + the same shared files). Prove on a 24 GB pod; one pod
    session can prove all three.
  * DONE 2026-09-26 (`32c1d7f9`): both now auto-download at queue time from
    pinned specs, and a queue-time gate refuses a boot H3 cannot run on --
    LIVE on a stock 5080 boot: refused in 2 s, restart flags first, nothing
    downloaded. (Superseded by 0m, `84c98900`: a stock Sage-free boot now
    passes and only a Sage boot is refused.) Owed: a leg on a box WITHOUT the weights, proving the fetch.
    Was: `minimax_h3_video` and `minimax_h3_audio_in` (dropdown names
    `h3_low_video`, `h3_low_audio_in`; no workflow selects either) -- KEEP
    and MAKE THEM AUTO-DOWNLOAD (operator: "keep them as long as they are
    auto download"; "MiniMax 3 is popular, so people have it"). Today they
    are "manual": ~59 GB fetched only by
    `scripts/otr_fetch_lane_weights.py minimax_h3`. Measured 2026-09-25: the
    files come from `Comfy-Org/MiniMax-H3`, which is PUBLIC and NOT GATED
    (anonymous 302 on the pinned revision 4cc1d817), licence "other"; Comfy's
    own gallery ships several MiniMax H3 templates. Work: move those pinned
    WeightSpecs (revision, size, sha256 already in the fetcher) into
    `_otr_visual_assets._SOURCES`, cover both engines in `_COVERED` with their
    weight tokens so `planned_downloads` names them, drop the dropdown's
    "manual" row, and re-prove both on a leg that downloads its own weights
    (h3_low_video is already proven on 16 GB; h3_low_audio_in "fits").
- **Per-workflow music column: ALREADY EXISTS, nothing to build.** Operator
  2026-09-25: "the matrix should say what music model is being used" --
  it does. `apple/MACHINE_MATRIX.md` (generated by
  `scripts/otr_machine_matrix.py`) carries one row per workflow, all 24,
  grouped by VRAM tier, with `video | voice | music | image | status`
  columns: e.g. `otr_mac16_low | viz_camera | kokoro | stable_audio_3 |
  sd15 | shipping`. An earlier draft of this row proposed a second such
  table in `MACHINES.md`; cut, one source is enough. Two small items it
  surfaced, one commit -- BOTH DONE in `66272d49`: (1) `MACHINES.md`'s "Which graph do I open?" heading
  becomes "Which workflow do I open?" (official language; the string lives in
  `scripts/otr_dropdown_matrix.py`, the MACHINES.md writer) and gets
  one sentence pointing at that table for "what each workflow uses"; (2) the
  generator's tier headings read "N experimental profile(s), N shipping" --
  the retired word (operator: "THERE ARE NO PROFILES"); the strings are
  `scripts/otr_machine_matrix.py:510` (the VRAM-band heading) and `:531` (the
  "draft profile(s)" summary); change both to "workflow(s)" -- the word is WORKFLOW, ComfyUI's own term (operator, same day: "we have 24 workflows, can we just call them workflows"; "I want to use official language") -- and regenerate. The canonical has
  no matrix row and so no line there; its picks are its saved widgets
  (music `stable_audio_3`).
  Music engines as shipped, measured from the matrix the same day: every
  local workflow -- the four Mac ones and the AMD one included -- selects
  `stable_audio_3`; the five cloud workflows select `sonilo`. The feasibility
  table marks `stable_audio_3` **proven** on Mac 16 GB (musicgen is only
  "measured" there), so SA3 on Mac is confirmed, not assumed. The AMD cell
  is still `?`: `otr_amd_still` selects SA3 unproven, which is the
  experimental-AMD position already on record.

### 0h / 0i / 0j. The Google lane -- DONE 2026-09-25, proven live

- **0h** ("yes we should have a Google JSON with stills"): row
  `otr_google_still` ships -- Gemini image stills composited by
  `still_flat`, Google TTS, Lyria, Flash / Flash-Lite writers, CPU, no
  download, key `OTR_GOOGLE_API_KEY`. Copied from the preset that
  published English Hamlet 1.1 in 218 s on 2026-09-19. README,
  CLOUD.md, VIDEO_MODELS.md and WRITERS.md name it instead of the deleted
  `google_still_*` / `google_veo_low_*` presets. The writer's Google rows
  and slot models are now listed with or without a key (as OpenRouter's
  and Comfy's always were), so the workflow opens clean on a keyless
  machine and Queue stops on the named missing-key message.
- **0i** (b2cf4251): every language row admits `google_tts` after
  `kokoro`; the 30 Gemini voices are tagged with all eight languages.
- **0j** (dca81735, 610bda1e): a character with no stated gender -- or a
  gender no Google voice carries, like the writer's `other` -- is cast on
  `google_tts` by the episode seed; a stated man or woman is never crossed.
  The `other` half was found LIVE: the first English leg died in CastLock
  on row c04 (prompt cd9e589e); the fix re-ran and published.

LIVE 2026-09-25 on the 5080: English PASSED (`refined_metal_20260925_223823`,
219 s, after 610bda1e). Spanish PASSED (`canvas_firewood_es_20260925_224243`)
and a `my_story` cast with unstated genders PASSED (`grey_reef_20260925_224927`,
Sam and Robin -> `gender_unspecified`). Nothing owed.

### 0k. The Comfy credential -- DONE 2026-09-26, proven live (`2e78e2b6`, `9d50e7fe`)

`OTR_ComfyCredential` ("0 - Comfy Credential") is the only node that declares
the hidden Comfy key, and it cannot raise; the nine hosts dropped it (a V1
node that declares it has the key written into /history when it raises). One
link into the Workflow Validator -- the only root of every shipped workflow --
orders it first. The writer's auth is bound to its prompt id; the per-prompt
stash is never swept while its prompt runs. Built as a V1 node that cannot
raise, not the V3 shape first sketched: the pack's tests and offline tools run
outside ComfyUI. Reviews: Opus and agy Pro on the design; Cursor, agy Pro and
Sonnet HOLD on the diff. LIVE on a fresh server (ComfyUI 0.37.4): a fake probe
key and a forced validator refusal -- the key is absent from the error record,
/history, /api/jobs and the server log.

### 0l. Official language sweep -- DONE 2026-09-25 (66272d49, 388ce6bc)

Operator: "no graph, no profile, no variant, just workflow". A person reads
"workflow" for every shipped JSON file. Re-verified 2026-09-26: 641 passed
in the scoped tests and `build_variants.py --check` clean. The hits that
remain were each read in context and are meant: the canvas or execution
graph, an OS user profile folder, the literal `--profile` flag (renamed `--workflow-id` 2026-10-18), a model
variant, the `workflows/variants/` path, operator quotes. Generated docs
change only through their generators.

### 0c. Portability fixes (Composer audit 2026-09-25, each claim grounded)

Found by asking "what assumes the developer's machine?" after the models
root defect (PBUG-20260925-03). Ranked by what a stranger would hit. The
top 3 are HARDENED below; 4-8 stay a reviewed backlog, one commit each.

**Items 1-3 DONE 2026-09-25** (92388af7): `cuda:N` is an admitted writer
device, Bark's first load no longer calls CUDA on a Mac or CPU-only torch,
and the platform quant bakes NF4 only when the vendor is NVIDIA.

**Backlog, 4-8 (grounded, not yet hardened into steps):**
4. DONE with 0a (`a0875708`, `89a95212`).
5. PARKED 2026-09-26, with the reason -- no user has hit it. Kokoro
   (`eng_kokoro.py:72-77`, `_otr_kokoro_voice_prefetch.py`) joins
   `TTS/KokoroTTS` onto `models_dir`, so an `extra_model_paths.yaml` that
   relocates model types does not move Kokoro. It still WORKS there; it just
   ignores the yaml. A design round (Sonnet contrarian) grounded the facts:
   boot order is fine (`main.py:231` applies the yaml before `:237` runs
   prestartup), no installed pack registers a `TTS` category, and Kokoro
   never resolves the voice bank's `ref_path` (it keys on `voice_ref_id`).
   The fix is what fails the bar: a yaml `TTS:` entry would move Kokoro away
   from its existing files, so it either re-downloads at boot (and an
   offline box then fails the render, because the engine refuses to fetch
   mid-render), or needs a "read the first folder that has Kokoro" rule --
   which must test COMPLETENESS (the ONNX file plus the voices), not
   existence, or it repeats the empty-folder defect `_has_entries` fixed in
   `_otr_models_root` on 2026-09-25, and would sit beside `model_type_dir`'s
   own first-registered rule as a second selection rule. Reopen when a real
   user reports Kokoro landing outside a relocated models tree.
6. `_otr_model_loader.py` hardcodes CUDA device 0 (~1030, ~1289) and tells
   Accelerate the CPU has 64 GiB (~556). Thread the resolved device; size
   the CPU lane from available RAM. DEVICE HALF DONE 2026-09-25 (1c0b1dd4):
   item 1 turned a second-GPU pick from a crash into a writer silently
   loaded on GPU 0, so load_llm now probes and places on the policy's CUDA
   ordinal; c4fcae80 makes that GPU the CURRENT device for the load and
   the teardown wash. The 64 GiB CPU-lane half is DONE too (`a70d22b4`:
   the CPU lane is sized from the RAM actually available). Known
   telemetry-only gap (Sonnet review): the VRAM_RESET / VRAM_SNAPSHOT
   lines `_run_with_timeout` writes during generation still read GPU 0's
   counters for a `cuda:N` writer. Generation itself is correct (inputs
   go to `model.device`); fix only if a two-GPU user reports it.
7. DONE 2026-09-25 (c04aad46 + 2c952de1, Cursor): the cloud media cache,
   the sidecar stderr files and `otr_runtime.log` write under the output
   tree; the old pack-folder billing ledger is copied forward once. The
   episode's telemetry line reads the live log only -- the frozen
   pack-folder log is history, never read as current (a Sonnet review
   reproduced a stale model name leaking in). The log tailer that used to
   display it, `otr_tail_logs`, was deleted 2026-10-14 with the other
   scripts nothing reads.
8. Lower. DONE: the Chatterbox default venv path (`3e1fd8be`) and the
   video no-ledger output fallback (`ed4cd47b`). Still open: NVFP4 is preferred among installed files without a hardware check;
   `config/otr_windows_extra_model_paths.yaml` names `C:/ComfyUI-Models`.
LOW PRIORITY, operator ruling 2026-09-25 ("no biggie" / "doesn't matter
much") -- both are off-default picks only; do not re-raise:
- Gemma 4 12B on AMD bakes NF4 ON PURPOSE since a06ee44d (Cursor): the
  bitsandbytes docs list gfx1201, and a Sonnet review confirmed it. Qwen on
  AMD stays full precision (item 3) because that is what the Radeon tester's
  published episode proved. A Mac now loads Gemma full precision.
- Bark's first load on Metal reclaims no MPS pool (`_unload_bark` does).
  Kokoro is the default voice on every local lane.
Every fix measures the 5080 unchanged (CLAUDE.md section 0B): items 1-3
touch shared code with a fallback branch that never fires today on a
single-GPU NVIDIA box -- print the resolved value before/after in the
commit message, same as the models-root and per-type work earlier today.

### 0d. Gallery and JSON hygiene -- DONE 2026-09-26

Done 2026-09-25 and out of this row: every node stamped `cnr_id` + `ver`
from the live pyproject (`--check` enforces it), `extra.info` dropped, the
gallery category reads "Old-Time Radio" through `locales/en/main.json`,
and (by 0e) every generated workflow has its own id. Left, in order:
- DONE `af526cd7`: the palette, his call ("compliant standard ... Lakers
  purple and gold") -- ComfyUI's stock purple and yellow pairs alternating by
  stage. The Story Writer stays EXPANDED ("whatever is most standard":
  official templates do not ship collapsed nodes, and app view hides the
  widget wall).
- DONE `f9552204` (text `2b3c0ec8`): the Start-here MarkdownNote, with
  NOTE_NODE_TYPES skipped by both converters, the identity stamp and the
  parity checks.
- CHECKED 2026-09-26, no change: the saved viewport (`extra.ds`, scale 0.48,
  offset [28, 16]) opens on the START HERE group's top-left, and the Start-here
  note lands near screen (340, 453) px -- in view on any ordinary window.
- **Rejected, with the reason:** an `index.json` in workflows/ (the glob
  would list it as a template named "index"); renaming files for prettier
  titles (stems are coupled to matrix ids, stamps, headless runs, tests);
  replacing `seed_mode` / `request_seed` with stock seed controls (the
  deterministic request hash is a feature); a blanket `shape: 7` sweep;
  moving validator stamps out of widgets; `properties.models` links;
  subgraphs; `widgets_values_named`; `localized_name` cleanup;
  pretty-printing the per-machine workflows; hand-stamping
  `extra.frontendVersion` (nothing loads on it; a fixed value goes stale).

### 0e. OTR app mode -- DONE 2026-09-26, proven live; his look is the last word

Built as the operator chose ("Both"), after one contrarian design round
(Sonnet: CHANGE on three points, all taken). `config/app_mode.json` holds
two hand-ordered forms by node type + widget; `scripts/build_variants.py`
resolves them per file and refuses a missing, duplicated or linked widget:
- every per-machine workflow opens STORY-ONLY (language, acts, cast, Lemmy,
  bank, style, the My Story fields, the space saver last) -- the card is
  the lane, its machine tuning stays hidden;
- NEW `workflows/otr_app.json` is the canonical opened with EVERY picker in
  his order (plus `source_ref` under the bank, described: refused with the
  roll); it is generated, checked, stamped and has its gallery art;
- the canonical carries neither (`--check` fails if it ever does);
- every generated workflow has its own `id` (uuid5 of its stem; the
  frontend reads a same-id load as the same workflow);
- the mux node also returns the published episode as a `video` entry when
  it sits under ComfyUI's output folder, so the app pane plays it (the
  canvas keeps its poster frame).
Each form row carries a plain-English label ("Acts", "Story bank",
"Space saver") written as the widget input's `label` -- what ComfyUI's
own Rename writes -- on the generated workflows only; the canonical keeps
its raw widget names. SEEN LIVE 2026-09-26 in the browser pane on a
CPU-only server: the gallery category reads "Old-Time Radio", `otr_app`
and `otr_8gb_low` open straight into app view with the labels and notes.
(Later the same day the per-machine workflows moved to opening on the canvas,
the operator's call -- f785f657 -- and that evening back to opening as the
app: "per machine app view". The canonical alone opens on the graph.)
WRAPPING THE CANONICAL IN A SUBGRAPH -- CONSIDERED AND PARKED 2026-09-26 (the
operator: "maybe we just leave be"). It would give a readable one-box graph
with promoted controls and a reusable blueprint; it would cost reworking the
generator, the validator and the headless runner's API conversion (which would
have to flatten subgraphs) plus the workflow tests. App view already gives
newcomers the simple face. Do not re-propose it without a new reason.
The reusable-blueprint variant was measured 2026-09-27 (it wrapped cleanly,
but a saved workflow lost the box's changed values on reload) and then
DROPPED by the operator the same day: OTR is a whole pipeline, not a piece
anyone splices into another workflow.
`tests/test_app_mode.py` pins both forms, the labels, the output node, the ids, and
that every matrix user-choice key is on the advanced form while no
machine-tuning key is. PROVEN LIVE 2026-09-26 01:05 on the 5080 (09fea0ed):
`otr_app` opened from the gallery, Run pressed in the app form, "The Last
Bee on the List" published in 9:13 (`final_bee_list_20260926_010709`) and
PLAYED in the app pane (history: node 85 `video` = the obs mp4). Left for
him: his own look, and any label wording he wants different.

### 0f. Custom-node best practice gaps (audit 2026-09-25, docs.comfy.org + core)

Already followed: IS_CHANGED, VALIDATE_INPUTS, hidden inputs, logging over
print, WEB_DIRECTORY with a tested JS extension, soft_empty_cache and
interrupt checks on the heavy nodes, a static dependency list, no
eval/exec/runtime pip, and `.comfyignore` stripping dev files. Gaps, in
order:

1. DONE 2026-09-25 (cf75a95e, agy): `DESCRIPTION` on all 24 nodes and a
   tooltip on all 184 inputs; `tests/test_node_descriptions.py` pins both.
2. DONE 2026-09-25: `nodes/_otr_shared/node_progress.py` draws ComfyUI's bar
   over the three loops that showed nothing -- the writer's per-beat compose,
   the local voice lines, the scene sequencer. Nodes already showing a
   sampler bar or the Comfy partner heartbeat get no second bar; the direct
   Google API voice gets it on the fan-out path too (Cursor review). Cancel
   lands at the next item boundary. PROVEN LIVE 2026-09-26 (the app run above):
   the writer's bar finished 6/6 and Character Voices stepped 1/4..4/4 in
   ComfyUI's own progress stream. STILL SILENT: `google_image` stills and
   `google_lyria` music (cloud-side, no heartbeat) -- same fix shape if the
   Google workflow's bar is wanted there.
3. `requires-comfyui` in `[tool.comfy]`, set to the oldest core that runs
   the canonical workflow -- measured, never guessed; too high blocks installs.
4. DONE: `build_variants.py --all` writes a gallery card beside the
   canonical and every workflow -- since 2026-10-14 each its own, lettered
   with its hardware and video lane (`scripts/gallery_thumbs.py`) -- and
   `--check` fails on a missing, stale or look-alike one. The
   audit's "rename to example_workflows/" half is rejected (Fable's call,
   OTR_STANDING_RULINGS 2026-09-25: `workflows/` stays).
5. Maybe: a GitHub Actions job running the CPU suite on push/PR (torch
   makes it heavy).
6. `Banner` in `[tool.comfy]`: the ART IS IN THE REPO (operator's own,
   2026-09-25): `assets/otr_banner.jpg`, a 21:9 crop (the registry spec)
   of `assets/otr_banner_master.webp`. Add
   `Banner = "https://raw.githubusercontent.com/jbrick2070/ComfyUI-OldTimeRadio/main/assets/otr_banner.jpg"`
   in the SAME commit as the next version bump -- editing pyproject.toml
   auto-publishes, so it never goes in on its own. Served live from `main`
   like the Icon. The Icon stays the animated GIF (his call), though the
   spec asks for square and at most 400x400; it has been accepted as is.
   (GitHub social preview: done 2026-09-25, the same art at 2:1, uploaded by
   the operator and confirmed live through the API.)
Parked, large: loading models through `comfy.model_management` so ComfyUI
can evict them for other packs (touches every model load; multi-box proof),
and the V3 `comfy_api` node schema (24 classes, workflow-adjacent).

## 3. TEST

Open by his word (2026-09-25). The wave -- the 5080 overnight review, the 4060
regression on the 8 GB rows, the suite and the Bug Bible -- is
[TEST_WAVE](TEST_WAVE.md). Do not freeze a head for it: each receipt records
the HEAD it ran. Standing 2026-09-25 afternoon: Part A done (the chain: 4
queued / 4 published, no failure; A3 and A4 settled by one
`otr_16gb_animatediff` leg on the 5080 that published in 28 minutes). Part B
on the 4060: B2 PASSED through the GUI on a fresh
2.3.4 install (`c2f14301`); B3's weight auto-download proof PASSED and the
leg then FAILED on the missing AnimateDiff-Evolved pack (PBUG-20260925-02,
fixed `02758478`); the operator is wiping the 4060 for a fresh start, so the
sequence there is: install, queue `otr_8gb_animatediff` WITHOUT the pack and
log the t=0 refusal (the live verify), install the pack, B3, B4. Measured
2026-09-25 from the live server's `/object_info` `python_module`: AnimateDiff-
Evolved is the ONLY third-party node pack any shipped engine needs; every
class LTX 2.5, LTX 8 GB, HuMo, MiniMax H3 and the mesh stage ask for is
ComfyUI core, so a missing one of those means an old ComfyUI, and the gate
now says "Update ComfyUI" for them. Since then: B3a/B3/B4/B1 PASSED on the
fresh 4060 (TEST_WAVE Part B); B5/B6/B7 re-run at `0d44385c`. Part C DONE
2026-09-26: the suite is green (16928 passed at `f011bb79`) and the Bug Bible
regression reads 46 passed / 0 failed against the pack.

## Parked

**Vendored Shakespeare translations -- PARKED 2026-09-19 (operator: "cut our
losses so we can ship").** 43 scenes ship (it 13, fr 12, es 6, zh 5, pt 5,
ja 2). The full reopen record -- the scanned-lane speaker-emission gap, the
per-cell holds, the markup lessons and the open cell list -- is in git at
`d167f0ab:apple/GO_FORWARD_PLAN.md` (section 1 and section 2 row 1). Rights
are not a gate (standing rulings).

**Possible to-do: review the stills before filming (operator 2026-11-03: "I
kind of like the idea of reviewing the stills, though, before it renders").**
Not scheduled, his call when. Start from what exists: Scene Producer already
stops a My Story run after the stills, one card per shot, with paint again,
edit and keep (`planning/scene-producer/PLAN.md`). The open questions are
whether that stop should reach the other banks and the plain workflows, and
whether an optional Gemma 4 vision pass should flag suspect stills (wrong
cast, changed face) so he looks at those first. It flags and never blocks. The
idea comes from Open Cinema Studio (github.com/afj176/open-cinema-studio, MIT;
README read, code not), which separates a confirmed defect, an unsure result
and a failed reviewer, and keeps a flagged shot in a playable draft. Anything
that touches the canonical workflow gets a design review first.

Also from that README, ideas only: per-shot prop and state tracking for Scene
Producer, in-world titles painted into the opening shot, a "how it was made"
record on each take, a trailer cut to a generated score, and a check against
repeated words in episode titles.

Not tracked further here: unqualified installed-family combinations, H3
policy receipts, cfg promotion
comparisons, the AMD scoped pod and platform acceptance, cloud billing opt-in
routing, operator-parked casting/adaptation ideas, OTR-Lite after v2, the release
runway, the missing `device_options` test module, regenerating
`apple/MODEL_ASSET_INDEX.md`, and writer widget-label cosmetics.
