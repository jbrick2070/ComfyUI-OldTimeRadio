# Comfy Registry Security & Policy Review — `ComfyUI-OldTimeRadio` (`2.3.72`)

## 1. Verdict

**Verdict: `likely Flagged`** (calibrated estimate on these exact bytes: **~80% Flagged, ~18% Active, ~2% Banned**).

### Why

- **Why not `likely Banned` (~2%)**: There is no credential exfiltration, arbitrary shell (`shell=True`, `os.system`), direct `eval`/`exec`/`pickle.load`/`yaml.load`, unconditional runtime package installer, or unauthenticated custom HTTP route. Prior `Banned` alpha builds have no match in this candidate, and Comfy Registry's current enforcement (`policy-v0.9` / `policy-v0.10`, Nov 2026) places packs with file-read, SSRF, path-confinement, or disclosure defects into **`Flagged`** pending fixes — not `Banned`.
- **Why automated pre-checks pass (~18% path to `Active` if automated-only)**: Both `scripts/otr_registry_scan_oracle.py` (**0 findings**) and `ruff check --select S102,S307,E702` (**0 findings** across all 316 shipped `.py` files) pass cleanly, static packaging metadata is valid, and bundle size (~27.0 MiB deflated ZIP) is well within approved norms.
- **Why `likely Flagged` (~80%)**: Four prior OTR releases (`2.3.21–22`, `2.3.34–35`, `2.3.51`, `2.3.61–63`) passed the local lexical oracle and were still **Flagged** by Comfy-Org's deeper policy/human review (`drltdata@comfy.org`, now at **`policy-v0.10`** across the Registry as of late November 2026). Fact-verified testing of `2.3.72` against ComfyUI `0.46.4`, frontend `1.59.10`, and the Python `3.12.11` dependency stack confirms **four direct hits on active Registry policy categories** plus several hardening gaps:
  1. **`arbitrary-file-read` + `ssrf` (`policy-v0.10`)**: Both RSS fetch consumers (`story_orchestrator.py:1008`, `_otr_media_archive_sources.py:167`) pass fetched document text as a `str` to `feedparser.parse()`, which `feedparser 6.0.12` re-interprets as a URL or local file path when no `<` is present — reopening local files or private URLs outside `_otr_feed_fetch`'s guards (`FACT-VERIFIED`, reproduced live).
  2. **`information-disclosure` (`policy-v0.7`–`v0.10`)**: Shared state, user `My Story` drafts, raw Chatterbox subprocess stderr, environment fingerprints, legacy/active cloud billing rows, and per-episode/replay JSONs containing full OS absolute paths are written under ComfyUI's `/view`-served `output/` directory (`otr_video_render_batch.py`, `render_driver.py`, `eng_chatterbox.py`, `_otr_story_drafts.py`, `env_fingerprint.py`, `cloud_media_backend.py`, `_otr_ledger.py`) and survive `asset_cleanup="full"` (`FACT-VERIFIED`, reproduced live).
  3. **Client-side `code-execution` / DOM XSS**: `js/workflow_schema.js:63` passes a string containing workflow-controlled node/widget names to `app.ui.dialog.show()`, which ComfyUI frontend `1.59.10` assigns directly to `innerHTML` when opening a workflow before queueing (`FACT-VERIFIED` in `ui-CVPs7VkL.js`).
  4. **Conditional runtime `code-install` (`policy-v0.7`–`v0.10`)**: `_kokoro_backends.py:933` checks `importlib.util.find_spec("en_core_web_sm")`, whereas `misaki 0.9.4` checks `spacy.util.is_package("en_core_web_sm")` (`importlib.metadata.distribution`) and calls `spacy.cli.download()` (`python -m pip install`) on a mismatch (`FACT-VERIFIED` in installed `misaki`/`spacy` source).

*(Note: As of 2026-11-29, `2.3.71` [26.98 MiB ZIP] is `Pending` on `api.comfy.org`, `2.3.72` is unpublished, and earlier `2.3.51`–`2.3.70` versions are `Deleted`.)*

---

## 2. What Ships & Comparison to Approved Comfy Registry Packs

### Shipped Archive Inventory (`2.3.72`)
Verified independently via `git ls-files -z` + `pathspec` (`gitwildmatch` on `.comfyignore`) and cross-checked against `comfy-cli`'s `zip_files` selection logic:

| Metric | Fact-Verified Value |
|---|---|
| Git-tracked files | **2,030** |
| Excluded by `.comfyignore` | **1,276** |
| **Shipped files** | **754** (`316` `.py`, `162` `.json`, `145` `.txt`, `50` `.md`, `36` `.jpg`, `6` `.js`, `5` `.yaml`, `4` fonts, `30` other/vendored) |
| **Uncompressed size** | **44,304,557 bytes (42.25 MiB)** |
| **Deflated ZIP size** | **~27.00 MiB** (`26.98 MiB` measured on `2.3.71` Registry upload) |
| **`scripts/otr_registry_scan_oracle.py`** | **`0` findings** (exit `0`) |
| **`ruff check --select S102,S307,E702`** | **`0` findings** across all 316 shipped `.py` files |

### Empirical Benchmark: Peer Comfy Registry Packs (Similar Size & Late-2026 Dates)
Read-only inspection of `https://api.comfy.org/nodes/<id>/versions?include_status_reason=true` and 19 locally installed `custom_nodes` packs establishes what Comfy Registry **actually approves vs flags** in October–November 2026:

| Registry Pack | Deflated ZIP Size | Latest `Active` Version & Date | Recent `Flagged` History & Exact Registry Reason (`drltdata@comfy.org`) | Takeaway for OTR `2.3.72` |
|---|---:|---|---|---|
| **`was-node-suite-comfyui`** | **24.42 MiB** | `3.14.10` (`2026-11-24`) | `3.14.8` (`2026-11-24`): `policy-v0.10: reflag-pending-review` -> cleared & `Active` same day | **~25–27 MiB ZIPs pass `policy-v0.10` routinely** once policy findings are clean. |
| **`comfyui-impact-pack`** | **2.51 MiB** | `9.3.1` (`2026-11-23`) | `9.2.0` (`2026-11-21`): `policy-v0.10: path-traversal, too-many-findings` -> fixed & `Active` in 2 days | `policy-v0.10` actively enforces path confinement and aggregates smaller leaks under `too-many-findings`. |
| **`comfyui_controlnet_aux`** | **37.94 MiB** | `1.1.5` (`2026-04-13`) | `1.1.6` (`2026-09-28`): `policy-v0.5: insecure-deserialization` (`747` files, `666` `.py`) | **750-file / 38 MiB packs are not flagged for file count or size**; only code/deserialization defects flag. |
| **`comfyui-web-viewer`** | **102.80 MiB** | `1.1.27` (`2026-08-07`) | `1.1.12` (`2026-01-20`): `policy-v0.5: insecure-deserialization` | Even **100+ MiB** archives with bundled assets are `Active` when deserialization/IO are safe. |
| **`comfyui-wanvideowrapper`** | **18.23 MiB** | `1.4.7` (`2026-02-01`) | `1.4.8` (`2026-11-13`): `policy-v0.9: path-traversal` | Path-confinement gaps remain a top Nov 2026 rejection trigger. |
| **`comfyui-ltxvideo`** | **35.93 MiB** | — | `1.1.1` (`2026-11-12`): `policy-v0.9: arbitrary-file-read, path-traversal` | Unconfined file reads/stats trigger immediate `Flagged` holds. |
| **`comfyui-rmbg`** | **3.21 MiB** | `3.1.0` (`2026-07-21`) | `3.4.0` (`2026-11-24`): `policy-v0.10: arbitrary-file-read, ssrf` | **`policy-v0.10` explicitly scans for `ssrf` + `arbitrary-file-read`** (exact match to Finding 1). |
| **`comfyui-easy-use`** | **1.83 MiB** | `1.3.6` (`2026-01-23`) | `1.4.2` (`2026-11-14`): `policy-v0.9: code-execution` | Dynamic module execution (`exec_module`, Finding 7) and client XSS (Finding 3) sit in an actively flagged category. |
| **`comfyui-logblaster`** | **0.09 MiB** | `1.1.7` (`2026-11-28`) | Previously flagged on lexical `.connect(`/`.bind(` in HTML/JS; `1.1.7` `Active` | Confirms lexical YARA rules apply to non-Python web/data files, and clean fixes pass quickly. |

**Local peer comparison on `prestartup_script.py`**: Out of the 19 other packs installed in `custom_nodes/` (`comfyui-impact-pack`, `ComfyUI-KJNodes`, `comfyui-videohelpersuite`, `comfyui_controlnet_aux`, `ComfyUI-RMBG`, `ComfyUI-SeedVR2_VideoUpscaler`, `ComfyUI-LTXVideo`, etc.), **only `ComfyUI-Manager` ships a `prestartup_script.py`** — **0 of the 18 content/model node packs use `prestartup_script.py`**, download weights at ComfyUI boot, or mutate global `comfy.cli_args`.

---

## 3. Ranked Findings

Each item carries an explicit verification tag:
- **`FACT-VERIFIED (CONFIRMED)`**: Proven by live offline execution or direct source-to-sink trace across OTR + installed ComfyUI `0.46.4` / frontend `1.59.10` / venv package code.
- **`FACT-VERIFIED (CONDITIONAL)`**: Code path proven in OTR + dependency source, gated on a specific host state or optional lane.
- **`BEST-PRACTICE / REVIEWER-JUDGMENT`**: Behavior verified in code; not an automatic rule violation on its own, weighed by human reviewer norms and peer-pack comparison.

---

### Finding 1 — `feedparser.parse(document)` re-opens strings as URLs or local file paths (`arbitrary-file-read` + `ssrf`)
- **Verification**: `FACT-VERIFIED (CONFIRMED)` — reproduced offline in `verify_all.py` (`str_reopen='REOPENED_LOCAL_FILE'` vs `bytesio_safe=None`)
- **Category**: 3. Network (`ssrf`) & 4. Files (`arbitrary-file-read`) — matches `policy-v0.10: arbitrary-file-read, ssrf`
- **Reach**: **Every stranger's install** when running any RSS-backed science or media-archive story bank
- **Locations**:
  - `nodes/story_orchestrator.py:1008` (`feed = feedparser.parse(document)`)
  - `nodes/_otr_media_archive_sources.py:157-167` (`document = fetch_feed(raw_or_url).text` -> `feed = feedparser.parse(document)`)
- **What a scanner or reviewer sees**: `_otr_feed_fetch` carefully enforces HTTPS, public-IP pinning, 3-redirect cap, and 2 MiB size limit, then hands `document` (a Python `str`) to `feedparser.parse(document)`. In installed `feedparser 6.0.12` (`feedparser/api.py:109-130`, `_open_resource`), any `str` lacking `<` is tried first as a URL (`http://`, `ftp://`, etc.) via `urllib` and then as a **local/UNC filesystem path** via `open()` before falling back to raw text. A remote feed (or configured feed URL) returning a one-line HTTP 200 body such as `http://169.254.169.254/...`, `http://127.0.0.1:8188/...`, or `C:\path\to\file.xml` causes `feedparser` to perform a second, completely unguarded network or local-file read.
- **How it is reached**: Normal execution of `OTR_LedgerScriptWriter` on a feed-backed bank when an upstream feed entry or response body contains a URL/path string without angle brackets.
- **Smallest fix**: Pass an in-memory byte stream (`io.BytesIO(fetched.bytes)` or `io.BytesIO(document.encode("utf-8"))`) to `feedparser.parse(...)` at both call sites so `feedparser._open_resource` reads stream bytes directly and never opens a URL or file.

### Finding 2 — Persistent `/view`-served state, drafts, stderr, environment fingerprints, billing, and absolute paths under `output/` (`information-disclosure`)
- **Verification**: `FACT-VERIFIED (CONFIRMED)` — reproduced offline (`manifest_abs=True`, `ledger_abs_keys=8`, `asset_cleanup="full"` leaves `_shared/state/` untouched; `/view` exposure verified in ComfyUI `server.py:599-747` and `folder_paths.py:229-235`)
- **Category**: 1. Information disclosure — matches OTR `2.3.51`'s `policy-v0.7: information-disclosure, too-many-findings`
- **Reach**: **Every stranger's install** (reachable by any client able to reach ComfyUI's `/view` endpoint)
- **Locations**:
  - **Permanent shared state (`<output>/otr/episodes/_shared/state/`, never deleted by `asset_cleanup="full"`)**:
    - `nodes/otr_video_render_batch.py:598-607, 785-786` & `nodes/_otr_video_engines/render_driver.py:7417-7425`: writes `node_episode_manifest.json` and `node_episode_report.json` at fixed names containing full OS absolute paths (`clips[].path`, `clips[].init_image`).
    - `nodes/_otr_audio_engines/eng_chatterbox.py:124-130`: appends raw, unredacted subprocess stderr (tracebacks, venv/account paths) to `_otr_chatterbox_worker.err`.
    - `nodes/_otr_story_drafts.py:110-120, 279-287`: persists raw and normalized `My Story` user submissions in `story_drafts/<digest>/input.json` (surviving failed/unpublished runs; `<digest>` is stamped in the ledger).
    - `nodes/_otr_shared/env_fingerprint.py:264-294, 323` & `nodes/otr_master_audio_mux.py:2512`: writes `known_good_env.json` at a fixed name exposing exact OS build, GPU, NVIDIA driver, Python, torch, and ComfyUI commit.
    - `nodes/_otr_shared/cloud_media_backend.py:653, 672-678, 691`: writes `cloud_media/billing_ledger.jsonl` (provider/job/cost accounting, plus verbatim forward-copy of pre-`c283b2faf` legacy rows containing full paths).
  - **Per-episode & replay receipts under `<output>/otr/episodes/`**:
    - `nodes/_otr_ledger.py:292-327`: `_build_meta_paths` stamps 8 absolute OS path fields into `<ep>_ledger.json` (documented in `SECURITY.md:133`, live via `/view` during renders, on errors, or when cleanup is `off`/`partial`).
    - `nodes/otr_image_gen_dispatcher.py:2867, 2892` (`stills_manifest.json`), `nodes/_otr_audio_cache.py:207, 224` (audio cache sidecars), and `nodes/_otr_replay_freezer.py:369` (`replay_manifest.json` `source_episode_root`).
- **How it is reached**: Normal episode render, My Story submission, cloud media call, Chatterbox run, or replay freeze, followed by `GET /view?filename=<name>&subfolder=otr/episodes/_shared/state&type=output`. **Important host fact**: ComfyUI's `/view` serves `output`, `temp`, *and* `input` (`folder_paths.py:229-235`), so relocating files to `temp/` does **not** make them private; ComfyUI `0.46.4` provides `folder_paths.get_system_user_directory("old_time_radio")` (`folder_paths.py:169-197`) specifically for non-served pack state.
- **Smallest fix**: Redirect `otr_state_dir()` (diagnostics, stderr, story drafts, env fingerprint, billing ledger — scrubbing legacy paths during migration) to `folder_paths.get_system_user_directory("old_time_radio")` outside `output`/`temp`/`input`, and write episode-relative POSIX paths instead of absolute paths in `<ep>_ledger.json`, `stills_manifest.json`, audio cache sidecars, and `replay_manifest.json` (resolving against `otr_episodes_root()` on read).

### Finding 3 — DOM XSS in frontend workflow refusal dialog (`innerHTML` sink before queueing)
- **Verification**: `FACT-VERIFIED (CONFIRMED)` — verified in `js/workflow_schema.js` and installed `comfyui_frontend_package` (`ui-CVPs7VkL.js:1`)
- **Category**: 2. Code execution (browser DOM XSS)
- **Reach**: **Every stranger's install** opening a stale or crafted workflow JSON in the ComfyUI UI
- **Locations**:
  - `js/workflow_schema.js:53-63` (`app.ui?.dialog?.show?.(msg)`)
  - `js/workflow_schema_core.js:256-258, 298-299` (interpolates `node.type` and saved widget names into `verdict.detail`)
- **What a scanner or reviewer sees**: In ComfyUI frontend `1.59.10`, `ComfyDialog.show(e)` runs `typeof e == "string" ? this.textElement.innerHTML = e : this.textElement.replaceChildren(...)`. Because `app.loadGraphData` runs the moment a user opens/drops a workflow file (before pressing Run) and `msg` embeds untrusted strings from the workflow JSON (`<img src=x onerror=...>`), opening a crafted workflow executes arbitrary JavaScript in the ComfyUI browser origin.
- **How it is reached**: Drag-and-drop or open an untrusted `.json` workflow containing an `OTR_*` node with HTML/JS payload in a duplicate or dropped widget descriptor name.
- **Smallest fix**: Pass a DOM node with `textContent` (`const pre = document.createElement("div"); pre.style.whiteSpace = "pre-wrap"; pre.textContent = msg; app.ui?.dialog?.show?.(pre);`) so `show()` takes the safe `replaceChildren` branch.

### Finding 4 — `find_spec` vs `spacy.util.is_package` mismatch can trigger runtime `pip install` via `misaki` (`code-install`)
- **Verification**: `FACT-VERIFIED (CONDITIONAL)` — verified in `_kokoro_backends.py` + installed `misaki 0.9.4` (`en.py:499-501`) + `spacy 3.8.11` (`util.py:991-1002`, `cli/download.py:179-180`)
- **Category**: 2. Code execution / 7. Packaging — matches OTR `2.3.34–35`'s `policy-v0.7: code-install`
- **Reach**: **Strangers** whose Python environment has an importable `en_core_web_sm` folder on `sys.path` missing its `.dist-info` distribution metadata (clean cold installs have OTR's bundled `en_core_web_sm-3.7.1.dist-info` and are unaffected)
- **Locations**: `nodes/_otr_audio_engines/_kokoro_backends.py:933-948, 968-970`
- **What a scanner or reviewer sees**: `_kokoro_backends.py:933` checks `if importlib.util.find_spec("en_core_web_sm") is None:` before appending OTR's bundled `_spacy_model`. However, `KPipeline` -> `misaki.en.G2P.__init__` checks `if not spacy.util.is_package(name): spacy.cli.download(name)`, where `is_package` requires `importlib.metadata.distribution("en_core_web_sm")`. If `find_spec` is non-`None` while `is_package` is `False`, OTR skips its bundled copy and `misaki` spawns `python -m pip install` mid-render.
- **How it is reached**: Running English Kokoro TTS (torch backend) on an environment with an incomplete/unpacked `en_core_web_sm` directory lacking `.dist-info`.
- **Smallest fix**: Check `if not spacy.util.is_package("en_core_web_sm"):` at `_kokoro_backends.py:933`, append `shipped_spacy_english()`, and assert `spacy.util.is_package("en_core_web_sm")` is `True` before calling `KPipeline()` (raising `BackendUnavailable` if false so `spacy.cli.download` is unreachable).

### Finding 5 — Downstream `execution_error` input serialization, `pydantic.ValidationError` bypass, unwrapped hooks, and log/stderr leaks (`information-disclosure`)
- **Verification**: `FACT-VERIFIED (CONFIRMED)` — reproduced offline in `verify_all.py` and verified against ComfyUI `execution.py:425, 650-673` & `internal_routes.py:22-30`
- **Category**: 1. Information disclosure
- **Reach**: **Every stranger's install** when hitting validation errors, schema errors, Blender worker errors, or downstream composite/mux failures
- **Locations**:
  - `nodes/otr_video_render_batch.py:626, 650, 785` (returns JSON string carrying full clip/still paths on wire to downstream nodes)
  - `nodes/_otr_error_text.py:46, 53-58, 279-290, 372-397, 400-427, 467-503`
  - `nodes/otr_character_photo.py:95-106` (`VALIDATE_INPUTS` echoes raw path)
  - `nodes/_otr_video_engines/eng_mesh_stage.py:811-817` (includes Blender subprocess output)
  - `scripts/otr_openrouter_refresh.py:60` (prints unredacted cache path)
  - `SECURITY.md:122` (overstates log-redaction completeness)
- **What a scanner or reviewer sees**:
  1. **Downstream `current_inputs` leak**: ComfyUI `execution.py:650-673` serializes a failing node's materialized `current_inputs` into `execution_error` (websocket + `/history`), so full paths inside `OTR_VideoRenderBatch`'s `clip_manifest_json` output are published if `OTR_SilentComposite` or `OTR_MasterAudioMux` fails.
  2. **`pydantic.ValidationError` bypass (`CONFIRMED`)**: Pydantic v2 formats `str(exc)` from Rust internals rather than `exc.args`, so `redact_exception()` leaves `C:\Users\alice\secret.json` intact.
  3. **Path grammar gaps (`CONFIRMED`)**: `_WINDOWS_PATH` stops at whitespace outside home/install (`D:\My Studio\Secret Folder\x.mp4` -> `My Studio\Secret Folder\x.mp4`), and `_POSIX_ROOTS` omits `/Library`, `/storage`, `/scratch`, `/nix`, `/shared`.
  4. **Unwrapped hooks & external stderr**: `guard_node_class()` wraps only `FUNCTION`, leaving 41 `VALIDATE_INPUTS`/`IS_CHANGED`/`INPUT_TYPES` hooks unwrapped (`OTR_CharacterPhoto.VALIDATE_INPUTS` returns raw input paths to `/prompt`), and third-party logs (`huggingface_hub` warnings) plus subprocess stderr (`CalledProcessError.stderr`, Blender failures) bypass `_from_this_pack()` into ComfyUI's `/internal/logs`.
- **How it is reached**: Malformed/failing prompt validation, Pydantic validation failure on a path field, custom storage mount with spaces or `/storage`/`/Library`, or downstream composite failure.
- **Smallest fix**: Make `clip_manifest_json` paths episode-relative; convert/redact `pydantic.ValidationError` and `CalledProcessError.stderr`/`output` at OTR boundaries; redact `OTR_CharacterPhoto.VALIDATE_INPUTS`, `eng_mesh_stage` errors, and `otr_openrouter_refresh.py:60`; widen `_POSIX_ROOTS` + space handling; narrow `SECURITY.md:122` to OTR-controlled loggers/boundaries.

### Finding 6 — Hard-coded `C:\ComfyUI-Models` unconditionally added to Windows `voice_read_roots()` (`arbitrary-file-read` root overreach)
- **Verification**: `FACT-VERIFIED (CONFIRMED)` — reproduced offline (`C:\ComfyUI-Models` appears twice in `voice_read_roots()`)
- **Category**: 4. Files & 8. Hard-coded developer machine paths
- **Reach**: **Every Windows stranger's install**
- **Locations**:
  - `nodes/_otr_paths.py:510-511` (`if os.name == "nt": candidates.append("C:\\ComfyUI-Models")`)
  - `nodes/_otr_models_root.py:112-114, 171`
  - `otr_hf_home_pin.py:13, 171`
  - `nodes/_otr_hf_env.py:64`
  - `nodes/_otr_audio_engines/base.py:218`
  - `config/otr_windows_extra_model_paths.yaml:12`
- **What a scanner or reviewer sees**: A developer-workstation directory (`C:\ComfyUI-Models`) is hard-coded across 5 runtime Python modules and 1 YAML config, and `_otr_paths.py:511` unconditionally admits `C:\ComfyUI-Models` into `voice_read_roots()` on every Windows install even when ComfyUI is not configured to use it.
- **How it is reached**: Voice reference path confinement (`voice_read_roots()`) and fallback model-root resolution on Windows.
- **Smallest fix**: Remove literal `C:\ComfyUI-Models` from shipped Python code (derive roots strictly from `folder_paths` and explicit `OTR_COMFYUI_MODELS_ROOT` / `HF_HOME` env vars) and exclude `config/otr_windows_extra_model_paths.yaml` via `.comfyignore` (or replace with a placeholder example).

### Finding 7 — Dynamic `.py` module execution (`spec_from_file_location` + `exec_module`) in `nodes/_otr_user_banks.py` (`code-execution`)
- **Verification**: `FACT-VERIFIED (CONFIRMED)` — reproduced offline (`exec_module` ran arbitrary `.py` bundle gated only by local SHA-256 receipt)
- **Category**: 2. Code execution — matches `policy-v0.9: code-execution`
- **Reach**: **Every stranger's install** (shipped in zip; executes if `<pack_root>/user_packs/source_banks/<id>/` contains a bundle + matching local SHA-256 receipt)
- **Locations**: `nodes/_otr_user_banks.py:382-397, 707-718`
- **What a scanner or reviewer sees**: `load_bundle_module()` dynamically loads and executes arbitrary `.py` files from `user_packs/source_banks/`. Its `activation.json` digest is an unsigned local hash (not publisher authentication), and the CLI required to activate bundles (`scripts/otr_check.py`) is excluded by `.comfyignore` — leaving an arbitrary-code-execution loader in the Registry package that normal Registry users cannot even activate through supported tooling.
- **How it is reached**: Selecting a user source bank after a bundle + matching `activation.json` exists under `user_packs/source_banks/`.
- **Smallest fix**: Require an explicit local environment opt-in (e.g., `OTR_ALLOW_USER_BANK_CODE=1`, default OFF) before `exec_module` can run, and document it as a local-developer integration hook in `SECURITY.md`.

### Finding 8 — Manual `~/.cache/huggingface/token` read, overridable `OTR_COMFY_API_BASE` for `API_KEY_COMFY_ORG`, and 26 unused `auth_token_comfy_org` lines (`credential-access`)
- **Verification**: `FACT-VERIFIED (CONFIRMED)` — verified in source and `/object_info`
- **Category**: 6. Credentials
- **Reach**: **Every stranger's install** with local Hugging Face login or Comfy account sign-in
- **Locations**:
  - `nodes/_otr_hf_auth.py:85-95` (opens `~/.cache/huggingface/token` directly)
  - `nodes/otr_comfy_credential.py:102` (`"hidden": {"api_key_comfy_org": "API_KEY_COMFY_ORG"}`)
  - `nodes/_otr_comfy_backend.py:504-533` & `nodes/_otr_shared/cloud_media_backend.py:718-769`
  - `nodes/_otr_shared/partner_nodes.yaml:11-20` (26 occurrences of `auth_token_comfy_org`)
- **What a scanner or reviewer sees**:
  - `_otr_hf_auth.py:85-95` manually opens `~/.cache/huggingface/token` on disk after `huggingface_hub.get_token()`, directly contradicting `SECURITY.md:37` (*"It does not go looking for credentials"*).
  - `OTR_ComfyCredential` requests `API_KEY_COMFY_ORG`, stores it in an in-memory table (`_PROMPT_API_KEYS`, retained up to 6 hours or while active), and `_otr_comfy_backend.py:529` sends it as `Authorization: Bearer` to `OTR_COMFY_API_BASE` without restricting host origin to `api.comfy.org`.
  - `partner_nodes.yaml` lists `auth_token_comfy_org` 26 times even though `cloud_media_invoke.py:441, 573-586` never uses `auth_token_comfy_org` (unlikely to fail YARA alone since the alpha flag was a Python pylint rule, but trivial dead credential schema).
- **How it is reached**: Writer model download (`_otr_hf_auth.py`), Comfy Credits queue (`OTR_ComfyCredential`), and static inspection of `partner_nodes.yaml`.
- **Smallest fix**: Remove lines 84–97 of `_otr_hf_auth.py` (use `HF_TOKEN` / `huggingface_hub.get_token()` only), pin `_otr_comfy_backend.py` to `https://api.comfy.org` (unless an explicit local test seam is active), remove unused `auth_token_comfy_org` entries from `partner_nodes.yaml`, and document `_PROMPT_API_KEYS` retention accurately in `SECURITY.md`.

### Finding 9 — Unconfined `os.stat` in `OTR_MasterAudioMux.IS_CHANGED`, symlink/junction walk in `_otr_pending_cleanup.py`, and non-exclusive `.otr_hf_write_probe` (`path-traversal` / file safety)
- **Verification**: `FACT-VERIFIED (CONFIRMED)` — verified in source
- **Category**: 4. Files (`path-traversal` / file probing / deletes)
- **Reach**: **Every stranger's install** on affected paths
- **Locations**:
  - `nodes/otr_master_audio_mux.py:2336-2343` (`os.path.isfile(obs)` / `os.stat(obs)` before confinement)
  - `nodes/_otr_pending_cleanup.py:195-211` (walks `pending_*` before checking `is_symlink()` / `isjunction()`)
  - `otr_hf_home_pin.py:66-79` (`open(probe, "w")` truncates fixed `.otr_hf_write_probe` then unlinks)
- **What a scanner or reviewer sees**: `IS_CHANGED` stats `led["meta"]["obs_final_path"]` without `confined_or_empty()`, allowing an altered ledger path (including a Windows UNC path) to trigger an out-of-root/SMB stat during cache fingerprinting; `_otr_pending_cleanup.py` traverses `pending_*` children before rejecting links/junctions; and `otr_hf_home_pin.py` opens a fixed filename in `"w"` mode rather than exclusive creation.
- **How it is reached**: Queue cache check on `OTR_MasterAudioMux`, `pending_*` sweep, and Windows `HF_HOME` fallback probe.
- **Smallest fix**: Wrap `obs` with `confined_or_empty(obs)` before `os.path.isfile`; check `child.is_symlink() or os.path.isjunction(child)` at the start of `_otr_pending_cleanup.py`'s loop; use `open(..., "x")` with a unique nonce name in `otr_hf_home_pin.py` and delete only if created by this call.

### Finding 10 — Unpinned model revisions (`22/53` visual assets incl. 2 `.ckpt` files & 7 personal HF repos; Bark/MusicGen/Chatterbox/LLMs), execution-side `validate_model_id` Path 3, and incomplete `SECURITY.md` disclosure
- **Verification**: `FACT-VERIFIED (CONFIRMED)` — exact `31` pinned / `22` unpinned split and `SECURITY.md` text verified; ComfyUI `validation.py:193-242` COMBO link check verified
- **Category**: 2. Deserialization & 3. Network (unpinned downloads)
- **Reach**: **Every stranger's install** selecting those lanes
- **Locations**:
  - `nodes/_otr_visual_assets.py:232-349, 1094-1152`
  - `nodes/_otr_bark_lib.py:306, 337`, `nodes/_otr_audio_engines/eng_musicgen.py:70-75`, `scripts/_otr_chatterbox_worker.py:87`
  - `nodes/_otr_model_catalog.py:2141-2168, 2879-2891`
  - `SECURITY.md:68-82`
- **What a scanner or reviewer sees**:
  - `31` of `53` visual weights in `_otr_visual_assets.py` have hard-coded commit + SHA-256 pins; the remaining `22` validate Hub metadata on first download (stronger than blind fetch, preventing mid-stream corruption) but float on `main` across installs — including **2 legacy `.ckpt` checkpoints** (`guoyww/animatediff`: `v3_sd15_mm.ckpt`, `v3_sd15_adapter.ckpt`), **7 files in personal HF namespaces** (`joeygambino/LTX-2.5-Quantized`, `yuvraj108c/LTX-2.5`), and 13 safetensors (`z_image_turbo`, `LTX-Video`, `stable-audio-3`, `sd15`, `Lumina`, `AnimateDiff-Lightning`, etc.). Bark, MusicGen, Chatterbox, and writer LLMs also float on `main`.
  - While ComfyUI `0.46.4` (`comfy_execution/validation.py:193-242`) blocks wiring a plain `"STRING"` node into `OTR_LedgerScriptWriter`'s COMBO dropdowns, `validate_model_id()` Path 3 (`_otr_model_catalog.py:2167`) still admits arbitrary `<org>/<repo>` IDs by default (`auto_download_enabled=True`) at the execution boundary (reachable via wildcard/`*` custom nodes or internal callers) and passes `resolve_hf_token()`.
  - `SECURITY.md:68-76` lists only writer models, Bark, MusicGen, and AnimateDiff as unpinned, omitting Z-Image, LTX 0.9.8, LTX 2.5, Stable Audio 3, SD 1.5, and Lumina.
- **How it is reached**: First download of those visual/audio/writer lanes, or execution-boundary writer resolution via a wildcard caller.
- **Smallest fix**: Pin commit + SHA-256 on the 2 `.ckpt` checkpoints first (and pin or migrate the 7 personal-namespace LTX 2.5 files), require `OTR_MODEL_CATALOG_ALLOW_REMOTE=1` for uncurated writer repos in `validate_model_id()` Path 3 (never sending `HF_TOKEN` to uncurated repos), and make `SECURITY.md:68-76` match `_SOURCES` vs `_PINNED_SOURCES` exactly.

### Finding 11 — Google API transport lacks redirect/byte bounds; Cloud media downloader uses hostname after IP check
- **Verification**: `FACT-VERIFIED (CONFIRMED)` — verified in source (`_otr_google_api/client.py:405-450`, `cloud_media_invoke.py:654-780`)
- **Category**: 3. Network
- **Reach**: **Strangers** using BYO Google API or Comfy Cloud media lanes
- **Locations**: `nodes/_otr_google_api/client.py:405-450`, `nodes/_otr_shared/cloud_media_invoke.py:654-730`
- **What a scanner or reviewer sees**: `_KeyStaysOnOrigin` drops `X-goog-api-key` on scheme/host changes, but `_get_bytes` still follows redirects to `http://` or private IPs and calls unbounded `resp.read()`. `cloud_media_invoke.py` validates HTTPS + public IPs per hop and caps bytes, then connects by hostname rather than pinning the resolved IP (`SECURITY.md:91-93` discloses this honestly).
- **How it is reached**: Google API HTTP responses or provider-returned media URLs.
- **Smallest fix**: Add HTTPS-only + public-IP redirect enforcement and a max-bytes read cap to `_otr_google_api/client.py` (sharing `_otr_feed_fetch`'s transport helper where practical).

### Finding 12 — Automatic boot-time Kokoro prefetch (up to ~354 MB) and global macOS attention flag mutation in `prestartup_script.py`
- **Verification**: `BEST-PRACTICE / REVIEWER-JUDGMENT` (code-verified: `28,264,709` B across 54 `.pt` voices + `325,532,232` B ONNX = `353,796,941` B max on cold Py 3.13 / `OTR_KOKORO_BACKEND=onnx`)
- **Category**: 3. Network at startup & 7. Packaging/host hygiene
- **Reach**: **Every stranger's cold install** (`~28 MiB` voices on Py `<3.13`; `~354 MiB` with ONNX on Py `3.13`); **macOS installs** for attention flag
- **Locations**: `prestartup_script.py:185, 242-265`, `nodes/_otr_kokoro_voice_prefetch.py:163-210, 293-361`
- **What a scanner or reviewer sees**: Downloads are pinned, SHA-256 verified, and `token=False`, and Registry rules do not ban model downloads — **however**, 0 of 18 comparable content/model packs in `custom_nodes/` ship a `prestartup_script.py`, fetch 350 MB before the user places a node, or mutate `comfy.cli_args.args.use_pytorch_cross_attention = True` globally for other packs.
- **How it is reached**: First ComfyUI boot after installing the pack.
- **Smallest fix**: Move `prefetch_at_boot()` out of `prestartup_script.py` into `OTR_WorkflowValidator` / first Kokoro node run, and scope SDPA attention to OTR's own model invocations rather than mutating global `comfy.cli_args`.

### Finding 13 — Wrapper aliasing & scanner-evasion commentary in source comments
- **Verification**: `BEST-PRACTICE / REVIEWER-JUDGMENT` (verified in `proc.py:67-68`, `env.py:44`, `_otr_comfy_backend.py:504`, `_otr_openrouter_backend.py:1077, 1141`)
- **Category**: 2 & 3. Code readability under human review
- **Reach**: **Shipped everywhere**
- **Locations**: `nodes/_otr_shared/proc.py:67-68`, `nodes/_otr_shared/env.py:44`, `nodes/_otr_comfy_backend.py:504`, `nodes/_otr_openrouter_backend.py:1077, 1141`
- **What a scanner or reviewer sees**: Readable centralized wrappers (`otr_proc` enforces real executable/argv allowlists and `shell=False`) are standard in approved packs and **not** prohibited obfuscation, **but** inline comments explicitly discussing dodging scanner spellings can invite extra human skepticism during `policy-v0.10` review.
- **How it is reached**: Human source review.
- **Smallest fix**: Keep the `otr_proc`/`otr_env` security boundaries intact (do **not** mass-rename aliases and trip lexical YARA rules!), simply keep comments focused on the security invariant (executable allowlist, testability) rather than scanner avoidance.

### Finding 14 — Home-directory fallback (`~/.otr_state`) and redundant Silero VAD disk round-trip
- **Verification**: `BEST-PRACTICE / REVIEWER-JUDGMENT` (code-verified)
- **Category**: 2. Deserialization & 4. Files
- **Reach**: Import-failure fallback (`story_orchestrator.py`) and foley speech ducking (`foley_speech.py`)
- **Locations**: `nodes/story_orchestrator.py:503-505`, `nodes/_otr_video_engines/foley_speech.py:80-86`
- **What a scanner or reviewer sees**: `story_orchestrator.py` retains a fallback path `~/.otr_state/news_history.json` in the user's home folder; `foley_speech.py` reads `silero_vad.jit` from the installed wheel, writes it to `models/foley_speech/silero-vad/silero_vad.jit`, and calls `torch.jit.load(str(path))` from disk instead of loading the wheel bytes in memory.
- **How it is reached**: `_otr_paths` failure fallback; first foley-speech run.
- **Smallest fix**: Drop the `~/.otr_state` fallback once `otr_state_dir()` uses `get_system_user_directory`, and pass `io.BytesIO(data)` directly to `torch.jit.load()`.

---

## 4. Prioritized Action Plan (and What NOT to Churn)

### Must-Fix Before Publishing (Highest Registry / Security Impact)
1. **Fix `feedparser` string re-open (`arbitrary-file-read` + `ssrf`)**: Pass `io.BytesIO(...)` at `nodes/story_orchestrator.py:1008` and `nodes/_otr_media_archive_sources.py:167` + add unit test proving a path/URL body performs zero I/O.
2. **Move `otr_state_dir()` out of `/view`-served `output/` (`information-disclosure`)**: Route `otr_state_dir()` (manifest/report diagnostics, `_otr_chatterbox_worker.err`, `story_drafts/`, `known_good_env.json`, `billing_ledger.jsonl` with legacy-path scrubbing) to `folder_paths.get_system_user_directory("old_time_radio")` (never `output/` or `temp/`), and convert paths in `<ep>_ledger.json`, `stills_manifest.json`, audio cache sidecars, `clip_manifest_json`, and `replay_manifest.json` to episode-relative paths.
3. **Fix workflow refusal dialog DOM XSS**: Pass a `textContent` DOM node instead of a string in `js/workflow_schema.js:63`.
4. **Close the `misaki` / `spaCy` runtime `pip install` gap (`code-install`)**: Switch `_kokoro_backends.py:933` from `find_spec` to `spacy.util.is_package("en_core_web_sm")` and fail closed with `BackendUnavailable` if still false after appending `shipped_spacy_english()`.

### High-Value Hardening (Eliminates `too-many-findings` Accumulators)
5. **Remove `C:\ComfyUI-Models` from runtime Python & `.comfyignore` `otr_windows_extra_model_paths.yaml`** (`_otr_paths.py`, `_otr_models_root.py`, `otr_hf_home_pin.py`, `_otr_hf_env.py`, `audio_engines/base.py`).
6. **Tighten credential & user-bank boundaries**: Remove manual `~/.cache/huggingface/token` read in `_otr_hf_auth.py:85-95`, pin `_otr_comfy_backend.py` default host to `https://api.comfy.org`, strip unused `auth_token_comfy_org` lines from `partner_nodes.yaml`, gate `_otr_user_banks.py` `exec_module` behind an explicit local env opt-in, and update `SECURITY.md` (`37`, `68-82`, `122`).
7. **Close confinement & redaction gaps**: Confine `obs` in `otr_master_audio_mux.py:2340` (`IS_CHANGED`), reject symlinks/junctions before walking `pending_*` in `_otr_pending_cleanup.py:195`, use exclusive unique temp creation in `otr_hf_home_pin.py:66-79`, redact `pydantic.ValidationError` / `OTR_CharacterPhoto.VALIDATE_INPUTS` / `eng_mesh_stage` stderr / `otr_openrouter_refresh.py:60`, and add HTTPS/public-IP/size bounds to `_otr_google_api/client.py`.
8. **Pin the 2 legacy `.ckpt` weights + lock `validate_model_id` Path 3**: Pin `guoyww/animatediff` `.ckpt` entries (and ideally the 7 personal-namespace LTX 2.5 weights), require `OTR_MODEL_CATALOG_ALLOW_REMOTE=1` for uncurated writer repos, and move `prefetch_at_boot()` from `prestartup_script.py` to queue/first-use time.

### Verified Clean — Do NOT Churn
- **Archive size (`42.25 MiB` raw / `~27.0 MiB` ZIP), vendored `_spacy_model/` (all 31 files match `PROVENANCE.json` SHA-256s; keep it so English Kokoro stays offline), fonts (`NotoSansSC-Regular.otf`), and 36 EXIF-empty `.jpg`s**: Proven acceptable by `Active` Registry peers up to `102.8 MiB`.
- **Packaging & metadata**: `pyproject.toml` vs `requirements.txt` (30 identical PEP 508 requirements), `2.3.72` across all 30 workflows, 23 `node_list.json` mappings, no install hooks, no accelerator classifiers, 0 custom HTTP routes, 0 direct `eval`/`exec`/`shell=True`/`pickle.load`/`yaml.load`, Ruff `S102/S307/E702` = 0, local oracle = 0.
- **`OTR_ComfyCredential` `/history` handling**: Safe (`bind()` cannot raise, and ComfyUI `server.py:1225-1230` strips sensitive `extra_data` before saving history).
- **Plain `PrimitiveString` -> `OTR_LedgerScriptWriter` COMBO link**: Blocked by ComfyUI `0.46.4` `comfy_execution/validation.py:193-242`.
- **`json.JSONDecodeError` / `DossierSectionDefect` formatting**: Properly redacted via `args[0]` on Python `3.12`.
- **`otr_proc` / `otr_env` aliases, cross-process `gpu_residency.py` OS-temp lockdir, FFmpeg filter/concat escaping, Blender fixed-script argv, and hardware notes in docs/comments**: Leave alone; churning `otr_proc`/`otr_env` spellings risks tripping lexical YARA rules that currently read `0`.

---

## 5. Files Not Covered

All **754** shipped files (`shipped_inventory.json`) were inventoried and screened for encoding, mode, size, and lexical rules; all **316** `.py` files were AST-parsed and checked with Ruff + the scan oracle; all **6** `.js` files, **30** `workflows/*.json` files, and JSON/YAML configs were parsed and audited; all **31** vendored spaCy files were SHA-256 verified against `PROVENANCE.json`; and all **36** `.jpg` files were header/EXIF-checked. The following files were outside manual line-by-line semantic or binary-disassembly inspection:

1. **Binary spaCy model/lookup blobs (hash-verified against `PROVENANCE.json`, binary internals not disassembled — 13 files)**: under `nodes/_otr_audio_engines/_spacy_model/en_core_web_sm/en_core_web_sm-3.7.1/`: `attribute_ruler/patterns`, `lemmatizer/lookups/lookups.bin`, `ner/model`, `ner/moves`, `parser/model`, `parser/moves`, `senter/model`, `tagger/model`, `tok2vec/model`, `tokenizer`, `vocab/key2row`, `vocab/lookups.bin`, `vocab/vectors`.
2. **Binary font files (4 files, 10,248,392 B)**: `nodes/fonts/DejaVuSans.ttf`, `DejaVuSansMono.ttf`, `NotoSansSC-Regular.otf`, `OTRNotoDevanagariLatin-Regular.ttf`.
3. **JPEG image pixel contents (EXIF/comments verified clean; pixels not visually audited — 36 files, 1,883,060 B)**: `nodes/story_packs/my_story/photos/{jeffrey,magnoliarex}_{1..3}.jpg` (6) and `workflows/*.jpg` (30).
4. **Bulk corpus prose, wordlists, and documentation (mechanically scanned via regex/JSON/UTF-8 checks rather than read line-by-line — 291 files)**: `config/source_banks/**` (233 `.txt`/`.json` corpus files), `nodes/_otr_audio_engines/_misaki/data/ja_words.txt` + spaCy text/JSON vocab files (9), and `apple/*.md` + `js/docs/*.md` + `README.md` (49 `.md` files; `SECURITY.md` and `api_key.location.example` read in full; zero real `*.secret` or `*_api_key.location` files exist in the shipped set or were opened).
5. **Domain-logic Python modules (~220 of 316 `.py` files)**: Covered by full-AST security indexing, Ruff `S102/S307/E702`, lexical oracle, and filesystem/print/download call-site audits; ~96 boundary/security-relevant `.py` modules were read directly.
