# Problem Statement: Old-Time Radio 2.3.72 is "Flagged" on the Comfy Registry

Date: 2026-12-04
Repo: https://github.com/jbrick2070/ComfyUI-OldTimeRadio (branch main)
Registry node: comfyui-old-time-radio (publisher: fluxus) - https://registry.comfy.org/nodes/comfyui-old-time-radio
Flagged release commit: [9a879dc "Release 2.3.72"](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/commit/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70)
Shipped zip: https://cdn.comfy.org/fluxus/comfyui-old-time-radio/2.3.72/node.zip

Code links marked "(2.3.72)" are permalinks to the release commit, so line numbers match exactly what
the reviewer saw. Links to `main` are where fixes go.

This folder is excluded from the registry zip by `.comfyignore` (`planning/`), so it never ships.

## 1. The registry's own reason (measured 2026-12-04)

The API DOES return a reason when asked with `include_status_reason=true`. (Older notes in CLAUDE.md
section 7A say there is no reason field. That was true of the plain endpoints, not this flag.)

    GET https://api.comfy.org/nodes/comfyui-old-time-radio/versions?include_status_reason=true

    2.3.72  NodeVersionStatusFlagged  2026-11-30
    {"message": "policy-v0.10: reflag-pending-review", "by": "drltdata@comfy.org", "statusHistory": []}

What that means:
- `reflag-pending-review` is NOT a defect category. Defect flags name one, for example
  `path-traversal`, `arbitrary-file-read, ssrf`, `code-execution`, `insecure-deserialization`,
  `too-many-findings`. This one says the version was re-flagged and is waiting for a human reviewer
  under policy-v0.10, most likely because earlier OTR versions were flagged (2.3.21-22, 2.3.34-37,
  2.3.43, 2.3.51, 2.3.61-63).
- Precedent: was-node-suite-comfyui 3.14.8 got the same `policy-v0.10: reflag-pending-review` on
  2026-11-24 and was cleared to Active the same day.
- OTR 2.3.72 has been waiting 4 days (2026-11-30 to 2026-12-04).
- The publisher account and the node are both Active. Sister pack comfyui-logblaster 1.1.7 is Active.

So the question is not "what did we break." It is "has a human looked yet, and will 2.3.72 pass when
they do."

## 2. Prior deep review already exists (and mostly landed)

A full policy review of the 2.3.72 candidate was done on 2026-11-29:
`planning/registry-review/report.md` (with `astra-qa-report.md`, `shipped_inventory.json`,
`verify_all.py`). Those files are LOCAL and UNTRACKED on the 5080 box, not on GitHub yet.

It predicted "likely Flagged (~80%)" and listed 14 findings. Spot check of the shipped 2.3.72 zip
on 2026-12-04 shows the top findings were FIXED before publish:

| Finding (11-29 report) | Policy category | In shipped 2.3.72? |
|---|---|---|
| 1. feedparser.parse(str) re-opens strings as URL / local path | arbitrary-file-read + ssrf | Fixed: now parses io.BytesIO ([_otr_media_archive_sources.py#L170](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_media_archive_sources.py#L170), [story_orchestrator.py#L1026](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/story_orchestrator.py#L1026)) |
| 3. workflow_schema.js dialog renders workflow names as HTML | client code-execution (DOM XSS) | Fixed: builds a text div ([workflow_schema.js#L60](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/js/workflow_schema.js#L60-L66)) |
| 4. find_spec vs spacy.util.is_package mismatch lets misaki run pip | code-install | Fixed: checks the distribution record ([_kokoro_backends.py#L938](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_audio_engines/_kokoro_backends.py#L938)) |
| 6. Hard-coded C:\ComfyUI-Models read root | arbitrary-file-read | Fixed: string no longer present |
| 7. spec_from_file_location + exec_module on user bank .py files | code-execution | STILL PRESENT ([_otr_user_banks.py#L749](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_user_banks.py#L749)) |
| 2, 5, 8-14 (output/ disclosure, token read, path walks, unpinned revisions, prestartup prefetch, ...) | information-disclosure, credential-access, path-traversal | NOT re-checked yet |

Next step for a desktop session: re-run the 11-29 checklist (`planning/registry-review/verify_all.py`)
against the 2.3.72 zip and mark each of findings 2, 5 and 7-14 fixed or open.

## 3. Context: the r/comfyui "Slop Coding Plague" post (2026-12-02)

https://www.reddit.com/r/comfyui/s/U7TAPGLAkJ - u/C__reddit, Security Alert flair, about 59 upvotes,
94 comments. It describes what reviewers and users now push back on:
1. Ignoring ComfyUI conventions (NODE_CLASS_MAPPINGS stability, extra_model_paths.yaml, standard
   model folders); dumping weights into bespoke cache folders.
2. Requirements that upgrade or downgrade torch / numpy / transformers and break other packs.
3. Silent background downloads mid-execution instead of visible, verified downloads.
4. Monkey-patching ComfyUI's execution engine, server routes or samplers at load.
5. Subprocess, eval, auto-updating startup scripts, unpinned weights, pickle.
6. Packs that "hijack local environments" and "hide what they are downloading".

Calibration from the 11-29 peer benchmark: SIZE AND FILE COUNT ARE NOT FLAG CAUSES. comfyui_controlnet_aux
(38 MiB, 747 files) and comfyui-web-viewer (103 MiB) are Active. Every real flag in Oct-Nov 2026 named
a code defect (path-traversal, arbitrary-file-read, ssrf, code-execution, insecure-deserialization,
information-disclosure). Treat the post as a list of what a human reviewer will frown at, not as the
scanner's rules.

## 4. What a human reviewer will still see in 2.3.72 (static read of the shipped zip)

Shipped: 756 files, 44 MB unpacked, 318 .py files.

### Clean (say this to the reviewer)
- No eval(), exec(), compile(), os.system, os.popen, pickle.load.
- torch.load always weights_only=True ([#L281](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_audio_engines/_kokoro_backends.py#L281), [#L821](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_audio_engines/_kokoro_backends.py#L821)) (2.3.72).
- No shell=True; every subprocess goes through the allow-list in
  [proc.py](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_shared/proc.py#L158) (2.3.72).
- No PromptServer routes; no assignments into comfy / execution / server internals.
- No secrets in the zip; [SECURITY.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/SECURITY.md) present; cloud lanes off by default.

### Still open, ranked by reviewer risk
1. Dynamic code execution: exec_module on user bank files
   ([_otr_user_banks.py#L749](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_user_banks.py#L749)) (2.3.72).
   `code-execution` is an active policy-v0.9/v0.10 flag category (comfyui-easy-use was flagged for it).
2. Process-wide changes at startup in
   [prestartup_script.py](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/prestartup_script.py) (2.3.72).
   Of the 19 packs installed on this box, only ComfyUI-Manager ships a prestartup script. OTR's:
   - sets HF_HOME for the whole ComfyUI process when unset
     ([#L147](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/prestartup_script.py#L147)),
     which moves every other pack's HF cache too. The folder chooser
     [otr_hf_home_pin.py](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/otr_hf_home_pin.py)
     reads the Windows registry ([#L43](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/otr_hf_home_pin.py#L43), [#L65](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/otr_hf_home_pin.py#L65))
     and writes probe files ([#L87](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/otr_hf_home_pin.py#L87));
   - sets three env defaults process-wide ([#L63-L65](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/prestartup_script.py#L63-L65));
   - loads code by path with exec_module ([#L54](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/prestartup_script.py#L54), [#L135](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/prestartup_script.py#L135))
     and installs a global log filter ([#L55](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/prestartup_script.py#L55));
   - on macOS, changes ComfyUI's own attention flag ([#L210](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/prestartup_script.py#L210)).
3. Dependency pressure on a shared venv: 30 packages in
   [requirements.txt](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/requirements.txt) (2.3.72), including
   [transformers>=5.10.4,<6](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/requirements.txt#L9)
   (forces a major upgrade on 4.x users),
   [bitsandbytes](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/requirements.txt#L52),
   [av>=17](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/requirements.txt#L265),
   [nvidia-vfx](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/requirements.txt#L283),
   and a CJK phonemizer stack installed for everyone.
4. Runtime network: HF downloads in 8 files (unpinned revisions per 11-29 Finding 10); RSS/news
   fetches against about 25 outside hosts; raw socket use in
   [_otr_feed_fetch.py#L55](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_feed_fetch.py#L55),
   [credential_origin.py#L31](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_shared/credential_origin.py#L31),
   [cloud_media_invoke.py#L650](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_shared/cloud_media_invoke.py#L650) (2.3.72).
5. Low-level patterns: sys.path.insert/append in 8 files; ctypes.windll in
   [motion_common.py#L531](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_video_engines/motion_common.py#L531) (2.3.72);
   winreg in 2 files; shutil.rmtree in 10 files.
6. Optics, not flag causes: personal photos shipped
   ([story_packs/my_story/photos](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/tree/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/story_packs/my_story/photos)),
   vendored spaCy binaries
   ([_spacy_model](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/tree/9a879dcb68b336c06eb2c6d7c96fdc71f8f7af70/nodes/_otr_audio_engines/_spacy_model)),
   400 KB single .py files.

## 5. Goal

Get a version to NodeVersionStatusActive and keep later versions Active, without dropping the product:
one Run makes a whole episode, offline by default.

## 6. Constraints

- OTR CLAUDE.md release rules: a new PATCH version for every publish (2.3.73 next), no minor bump without
  Jeffrey's call, and DO NOT STACK PUBLISHES while one is under review. A new upload now may restart the
  queue for 2.3.72.
- Verify by downloading the published zip. [.comfyignore](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/.comfyignore) decides what ships.
- Regression test widgets after any INPUT_TYPES or workflow change; lockstep verification after push.
- Node class names stay stable.

## 7. Plan

A. Ask, zero code (do first). Message Comfy-Org (Discord registry channel, or drltdata@comfy.org, the
   reviewer named in the reason). Text is in section 9.
B. Do not publish 2.3.73 until 2.3.72 gets a human verdict, unless the reviewer asks for changes.
C. Meanwhile, on main, prepare fixes for the next version:
   1. Remove exec_module of user bank .py files ([_otr_user_banks.py](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/nodes/_otr_user_banks.py)).
      Load banks as JSON/YAML data instead of Python.
   2. Re-verify 11-29 findings 2, 5 and 8-14 against the current tree with
      `planning/registry-review/verify_all.py`.
   3. Shrink [prestartup_script.py](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/prestartup_script.py):
      no global HF_HOME (pass cache_dir= to OTR's own HF calls, or register a folder with folder_paths
      and honor extra_model_paths.yaml), no winreg or probe writes at boot, no macOS flag change without
      opt-in. Ideally delete it.
   4. Move optional stacks in [requirements.txt](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/requirements.txt)
      and [pyproject.toml](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/pyproject.toml) (kept in sync by hand)
      to documented extras; loosen or justify the transformers floor.
   5. Pin HF revisions; list every outside host in
      [SECURITY.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/SECURITY.md); log each download's URL,
      destination and size; make the news lane opt-in.
   6. Optics: drop personal photos via .comfyignore; replace sys.path.insert with package imports.
   7. Fill the changelog field on the next publish (empty today) with a short reviewer-facing note.

## 8. Definition of done

- A published version reads NodeVersionStatusActive on
  https://api.comfy.org/nodes/comfyui-old-time-radio/versions?include_status_reason=true
- No exec_module of user-supplied files anywhere in the shipped zip.
- prestartup_script.py sets no process-wide env vars and reads no registry keys, or is gone.
- Every outside host is listed in SECURITY.md.
- Shipped workflows load with zero widget errors.

## 9. Paste-ready message to Comfy-Org

Hi Comfy registry team. comfyui-old-time-radio (publisher fluxus,
https://registry.comfy.org/nodes/comfyui-old-time-radio, source
https://github.com/jbrick2070/ComfyUI-OldTimeRadio) version 2.3.72 has shown
"policy-v0.10: reflag-pending-review" since 2026-11-30. It includes fixes for the feedparser
file-read/SSRF path, the workflow dialog HTML rendering, and the spaCy runtime-install path. Is it
still in the review queue, and is there anything you need from me? If you have specific findings,
I will fix them in 2.3.73 rather than publishing again before you get to it. Thanks.
