# 2.3.73: every piece of registry feedback, in one list

Sources merged here, so nothing is left behind:
- the Nov 29 review findings (`planning/registry-review/report.md`, 14 findings)
- the Reddit "Slop Coding Plague" post (good-neighbor behavior)
- the Gemini deep-research report (`GEMINI_DEEP_RESEARCH_2026-12-04.md`)
- Codex's cheap-fix sheet (`CODEX_CHEAP_FIX_SHEET.md`)

Corrections to Gemini's report are in `VERIFICATION.md`.

Rule for this release (operator, 2026-12-04): ship every cheap fix, plus any bigger fix that can be shown to leave the code cleaner. Everything else goes under Next with the reason it waits.

## Shipped in 2.3.73

| # | Fix | Finding / source | Where |
|---|---|---|---|
| 1 | The two `extra_model_paths` example YAMLs no longer ship (they stay in git as docs) | F6, Gemini, Codex a1 | `.comfyignore` |
| 2 | prestartup no longer sets three library env defaults for every pack. The Hub telemetry opt-out stays in the pack's own `__init__.py` | F12, Reddit, Codex d | `prestartup_script.py`, `tests/test_prestartup_leaves_the_process_alone.py` |
| 3 | Physical-RAM probe uses `psutil` instead of a hand-built `ctypes` call into kernel32 | Codex e | `nodes/_otr_video_engines/motion_common.py`, `tests/test_ghost_signal_lightning_lane.py` |
| 4 | The audio-cache sidecar stores the payload's file name, not its absolute path | F2 (part), Codex extra | `nodes/_otr_audio_cache.py`, `tests/test_audio_cache_impl.py` |
| 5 | `stills_manifest.json` paths are relative to the episode. No runtime reader uses them; the ledger keeps the full path | F2 (part), Codex reader map | `nodes/otr_image_gen_dispatcher.py` |
| 6 | The seven LTX 2.5 files from personal HF namespaces (`joeygambino`, `yuvraj108c`) download only at a fixed commit, with byte size and SHA-256 checked. Values read from the Hub API on 2026-12-04 | F10, Gemini, Codex f | `nodes/_otr_visual_assets.py`, `tests/test_minimax_h3_auto_download.py` |
| 7 | SECURITY.md corrected:<br>- the LTX pins<br>- OpenRouter's transport is described exactly (timeout, redirect drops the key, no byte cap)<br>- the Kokoro fetch is first-use, not startup | Codex extra | `SECURITY.md` |
| 8 | User source banks can no longer run their own Python. The `exec_module` loader and `OTR_ALLOW_USER_BANK_CODE` are removed | F7, Gemini, Codex b | see the 2.3.73 commit |

| 9 | pakfur scan: a docstring no longer spells out the cloud-metadata IP as a URL (it is the address the fetcher refuses; the scanner read it as a HIGH "hardcoded raw IP") | pakfur `comfyui-node-review` | `nodes/_otr_feed_fetch.py` |
| 10 | pakfur scan: `OTRVideoRenderBatch.INPUT_TYPES` carries an empty `required` key (all its inputs are optional wires; no widget change) | pakfur `comfyui-node-review` | `nodes/otr_video_render_batch.py` |

### pakfur `comfyui-node-review` result (commit dfff605, run 2026-12-04 on the 754 shipped files)

Exit 2. Before the two fixes above it reported high 7, medium 22, low 31 and info 4; there were no criticals. The triage:

- **HIGH x6, `winreg`:** `nodes/_otr_hf_env.py:150-156` and `otr_hf_home_pin.py:47-70` read the `HF_HOME` and `LongPathsEnabled` values. This is the Finding 12 prestartup HF_HOME pin, disclosed in SECURITY.md. It is now under Next, along with merging the two copies of that registry read into one module.
- **HIGH x1, raw IP:** fixed (row 9). It was a docstring.
- **MEDIUM, `requests` x19:** the cloud lanes and the feed fetcher, all expected. **Dynamic import** in `__init__.py:288`: the node registry, which imports a fixed module list. **OBF-BLOB x2:** word lists (country names, Shakespeare names) in `ghost_scene_object_author.py`, not encoded data.
- **MEDIUM, INPUT_TYPES has no `required`:** fixed (row 10).
- **MEDIUM, node ID collision with `otr_zip`:** a false positive. The scan saw an old OTR extract sitting next to it in the scratch folder.
- **LOW:** 18 `rmtree` calls (the pack's own cleanup inside its own output folders), pinned `hf_hub_download` / `snapshot_download` calls, and the copy of the environment that subprocesses get. Two `torch.load` flags are false positives: `torch.jit.load` from bytes and `torchaudio.load`. Seven `IS_CHANGED` methods return NaN: on purpose for the credential, validator and composite nodes.
- **INFO:** 27 `print()` calls, `base64` decodes of Google media replies, and a project name that contains "comfyui". That name is the registry id and can't change.
- The scanner found only 2 of the 23 nodes, because the registry imports the rest dynamically.

Already fixed in 2.3.72 (credited, nothing to do): F1 feedparser, F3 dialog XSS, F4 spaCy runtime pip, F5 error/log redaction, F8 credentials, F14 home fallback + VAD disk round-trip, F6 in code. Codex found the F9 and F13 fixes present in source.

## Next (deferred, with the reason)

| Item | Source | Why it waits |
|---|---|---|
| Absolute paths in the episode ledger and the clip manifest | F2 | High risk. Later steps open those paths: `_otr_voice_node_common.py` (495-521, 768-806), `save_ledger_safe`, Silent Composite `IS_CHANGED`/composite. It needs a resolve-relative-to-episode helper used by every reader, then a full render on both machines. SECURITY.md already discloses it. |
| Cloud media download: connect to the validated IP, not a second hostname lookup | F11 | Est. 90-160 lines. TLS SNI, IPv6, redirects, proxies, partial files and paid-job accounting all carry compatibility risk. A transport mistake strands a render that was already paid for. Model it on `_otr_feed_fetch.py`, which already does this. |
| Move OpenRouter onto the shared origin, redirect and byte-cap helpers | Codex SECURITY note | Same transport-risk class as F11. Today `requests` drops the key on a host change, so the gap is the missing byte cap only. |
| prestartup HF_HOME pin, Windows registry read, macOS cli_args change | F12, Reddit | Each one fixes a real failure: Windows MAX_PATH on a stock Desktop root, and the Stable Audio attention fix on Mac. Removing them needs a replacement that happens on first use, not at boot. |
| Make the RSS banks (`media_archive`, `scifi_news_pro`) manual-only | Codex extra | A product decision, not cleanup. The operator decided on 2026-09-13 that every shipped bank rolls on equal footing. The feedparser fix (F1) already closed the security part. |
| Transformers floor forces 5.x on everyone; optional deps should be opt-in | Reddit, PROBLEM_STATEMENT | A requirements change that touches every install. Needs a dependency audit and a clean-venv install test. |
| `verify_all.py`: match code instead of comments, and exit non-zero on a failed probe | VERIFICATION.md | Internal tooling. It is not shipped (`planning/` is excluded). |
| Fill the changelog for 2.3.72/2.3.73 with `PUT /publishers/{p}/nodes/{n}/versions/{v}` | Gemini, Codex h | Needs Jeffrey's credentials. The publish token got a 401 on DELETE before, and the same may happen on PUT. |
| DONE 2026-12-04 (see above). Run an outside reviewer's checklist over the pack: pakfur's `comfyui-node-review` Claude skill (https://github.com/pakfur/comfyui-node-review) checks for malicious code and ComfyUI good-practice violations. Read its rules first; run its `scanner.py` only after reading it | Reddit thread comment | It's a third-party tool, so it gets read before it runs. A free second opinion that comes from outside our own scan oracle. |
| Run a YARA scan before each publish | Reddit thread (a node author's own pre-push checklist) | Cheap to add to the release gate, but it needs a ruleset picked first. |
| One Windows-registry reader instead of two (`_otr_hf_env.py` and `otr_hf_home_pin.py`), or none at all once HF_HOME is chosen on first use | pakfur scan HIGH x6, F12 | Goes with the prestartup HF_HOME item above. |
| Replace the 27 `print()` calls with logging | pakfur scan INFO | Cosmetic. Each one needs checking, because some are the boot banner that users read. |
| Ask Comfy for agent-readable rules and exact rule/file/line feedback | Reddit, CEO call | Outside the repo. See `REDDIT_REPLY_DRAFT.md`. |

Kept on purpose: the My Story photos ship (operator, 2026-12-04; other approved packs ship photos of people).
