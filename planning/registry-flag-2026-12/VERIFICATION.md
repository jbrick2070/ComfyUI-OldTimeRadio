# Verification of the Gemini Deep Research report (2026-12-04)

> Later read: CODEX_CHEAP_FIX_SHEET.md (same day) corrects parts of this file. Finding 9 and 13 fixes are
> present in source; Finding 8 is SDK-mediated lookup that still touches shared HF token-path constants;
> "byte caps" do not cover OpenRouter's direct requests. Use the Codex sheet where they differ.

Checked by Claude Code on 2026-12-04 against: commit 9a879dc (the 2.3.72 release), the shipped
2.3.72 zip from cdn.comfy.org, the live registry API, Comfy-Org GitHub issues, and the registry's
public openapi.yml. Report: GEMINI_DEEP_RESEARCH_2026-12-04.md.

Verdict: mostly accurate and useful. Its biggest contribution is crediting fixes that 2.3.72 already
shipped. It gets three finding statuses wrong (it calls fixed things open), one registry claim wrong,
and its proposed verify_all.py code has checks that would misfire.

## Confirmed

| Claim | Evidence |
|---|---|
| comfy_node_extract_status is "pending" on 2.3.72 | Live API, 2026-12-04 |
| changelog is empty on 2.3.72 | Live API |
| Cited GitHub issues exist and match their described use | registry-backend #185, #224 (Jeffrey's own, closed same day), #227, #231, #260, #367; ComfyUI-Manager #3169, #3479 |
| PUT /publishers/{p}/nodes/{n}/versions/{v} updates changelog + deprecated in place | openapi.yml operationId updateNodeVersion, schema NodeVersionUpdateRequest {changelog, deprecated}, BearerAuth |
| A push to main that touches pyproject.toml auto-publishes | .github/workflows/publish_action.yml: on push, branches main, paths pyproject.toml |
| otr_state_dir() moved to get_system_user_directory("__old_time_radio") | nodes/_otr_paths.py at 9a879dc |
| HTTPS origin pinning + byte caps (refuse_unsafe_redirect, read_at_most) | credential_origin.py, _otr_google_api/client.py, cloud_balance_preflight.py |
| Unlisted writer repos gated by OTR_MODEL_CATALOG_ALLOW_REMOTE | nodes/_otr_model_catalog.py |
| User-bank Python gated by OTR_ALLOW_USER_BANK_CODE (off by default), exec_module still present | nodes/_otr_user_banks.py |
| AnimateDiff checkpoints pinned with SHA-256 | nodes/_otr_model_pins.py, nodes/_otr_visual_assets.py |
| Kokoro prefetch removed from prestartup (now first use) | prestartup_script.py docstring + comment at L156-160 |
| 7 LTX 2.5 assets in personal HF namespaces | nodes/_otr_visual_assets.py L325-337 (joeygambino/LTX-2.5-Quantized x4, yuvraj108c/LTX-2.5 x3) |
| Cloud media download reconnects by hostname via urllib after the IP check | build_opener(_HttpsOnly()) in nodes/_otr_shared/cloud_media_invoke.py |
| config/otr_windows_extra_model_paths.yaml and config/otr_mac_extra_model_paths.yaml ship | shipped zip |
| verify_all.py exits 0 whatever the probes say | only `return 0` in main() |

## Wrong in the Gemini report

| Gemini says | Reality at 9a879dc |
|---|---|
| Finding 8 OPEN: _otr_hf_auth.py manually opens ~/.cache/huggingface/token | FIXED. Uses resolve_hf_token() then huggingface_hub.get_token(); the docstring records that the old open() was removed |
| Finding 8 OPEN: partner_nodes.yaml still carries auth_token_comfy_org | FIXED. Zero occurrences anywhere under nodes/ (only in docs, tests and the scan oracle) |
| Finding 14: VAD disk round-trip still to fix | FIXED. foley_speech.py L89: torch.jit.load(io.BytesIO(data), map_location="cpu") |
| Finding 14: "confirm zero .otr_state references" | Home fallback is FIXED (L510-514: path comes from otr_state_dir(), else empty). The remaining mentions are a comment, so a plain substring check fails falsely |
| "comfy_node_extract_status pending leaves the public listing pinned to v2.3.63" | NOT what the API says: the node record's latest_version is 2.3.72 (Flagged). The registry web page was not checked |
| "pass deprecated:false because the example body defaults to true" | Not confirmed; openapi.yml shows no default. Passing false explicitly is harmless |
| PUT works with the comfyui- publish token | UNVERIFIED. OTR CLAUDE.md 7A records that the publish token got 401 "user not found" on the DELETE endpoint, which has the same BearerAuth; PUT may also need the browser (Firebase) session |
| my_story photos are ~1.05 MB | 6 files, 0.89 MB |

## Not checked (left as Gemini wrote them)

- Peer queue turnaround figures (8-12 days, etc.) and the peer flag-history examples beyond the issues above.
- ComfyUI master requirements (psutil, av, numpy floors). The local ComfyUI is a Desktop install with no
  requirements.txt at its root, so this was not compared.
- The Mac MPS spectral-flatness numbers and the Windows MAX_PATH 96-character figure.
- Line numbers inside C.2 (the five JSON writers) beyond the verify_all.py result that finding 2 is open.

## verify_all.py upgrade: what to keep from Gemini's proposed code

Good ideas: AST-check OTR's own feedparser.parse call sites; read workflow_schema.js source directly;
fail on the shipped Windows/Mac YAMLs; count exec_module / spec_from_file_location sites; test path
confinement with a symlink and ".." escape; return non-zero when any probe fails.

Would misfire as written:
- Finding 8 `"open(" in hf_auth_src` flags any open() in the file, including unrelated ones.
- Finding 14 `".otr_state" not in so_src` fails on the explanatory comment at L506.
- Finding 3 `"innerHTML" not in ws_js` fails on the explanatory comment at L64-65.
Match code, not comments (use ast, or strip comments first).

## Corrected 14-finding scoreboard for shipped 2.3.72

| # | Status |
|---|---|
| 1 feedparser | FIXED |
| 2 absolute paths in /view-served output JSON | OPEN (state dir moved; manifests and ledger still absolute) |
| 3 dialog XSS | FIXED |
| 4 spaCy runtime pip | FIXED |
| 5 error/log redaction | FIXED (wire residue goes away with 2) |
| 6 C:\ComfyUI-Models | FIXED in code; the two extra_model_paths YAMLs still ship |
| 7 exec_module user banks | GATED (off by default), still present |
| 8 credentials | FIXED |
| 9 path confinement | Not re-run; Gemini says strong |
| 10 unpinned revisions | PARTLY (AnimateDiff pinned; 7 personal-namespace LTX files and others unpinned) |
| 11 cloud transport | PARTLY (Google bounded; cloud media hostname reconnect open) |
| 12 prestartup | PARTLY (boot download gone; HF_HOME, env, winreg, cli_args remain) |
| 13 comment optics | Not checked |
| 14 home fallback + VAD | FIXED |

Fixed: 1, 3, 4, 5, 8, 14 and 6 in code. Open: 2, 7. Partly: 10, 11, 12. Unchecked: 9, 13.
