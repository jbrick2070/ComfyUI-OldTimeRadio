# What the 2.3.74 QA left open (2026-12-23)

Everything here was measured or read on the 2.3.74 code. Fixed items are in the
commit messages of eaecb1433, 96f1a26c1 and the two commits after 2.3.75. Nothing below is started.

## For the registry

1. **Pin the publish action.** `.github/workflows/publish_action.yml` runs
   `Comfy-Org/publish-node-action@main` with the publishing token. Whoever can
   push to that branch can use the token. Pin it to a commit.
2. **Say how some calls are spelled.** Since b431b128f a few standard calls are
   written in a form the registry's scan does not match, for example
   `requests.request("GET", ...)` instead of `requests.get(...)`. They do the
   same thing and SECURITY.md lists the network access, but it does not mention
   the spelling. A human reviewer who notices may read it as hiding. One plain
   sentence in SECURITY.md would settle it.
3. **`apple/source_chunks_claude_constitution.md`** is untracked and `apple/`
   ships. If it is ever committed it goes into the package unless
   `.comfyignore` names it.
4. **Cloud results** are checked by address when the name is resolved, then
   fetched by name. SECURITY.md says so. Connecting to the checked address
   would close it, as the news reader already does.

## Size and dead weight (316 Python files, 200,175 lines)

5. **Four modules no node uses**, 981 lines: `_otr_gender_pronoun_scan.py`,
   `_otr_slug_provenance.py`, `_otr_shared/slug_inventory.py` (scripts and
   tests use these three) and `_otr_content_safety.py` (tests only). Move the
   first three beside the scripts; delete the last with its tests.
6. **Up to 2,657 more lines in 183 functions and constants** look unused. The
   list has false hits (`clip_reuse_key` is used, through a variable), so each
   needs a check.
7. **Comments and docstrings are 46.5% of all lines**: 2,759 dated notes, 1,087
   mentions of "operator", 469 bug ids. Git and the bug log already hold that
   history. This is what makes the pack look machine-written. Trim a file
   when it is next worked on, not in one sweep.
8. **30 functions are over 300 lines.** The longest: the writer's `run`
   (3,367), `build_request_from_shot` (1,625), `dispatch_images` (1,271).
9. **66 unused imports, 14 unused variables** (`ruff --select F401,F841`).
   Some imports are there for tests to reach.
10. **Every import is written twice**, once for ComfyUI and once for tests that
    load files flat: 619 blocks, about 3,050 lines. Loading the tests through
    the package would remove them.
11. **The node list is kept twice**: `_NODE_MODULES` in `__init__.py` and
    `_otr_class_registry.py`. Several tests pin both.

## Speed

12. **The final frame-count check decodes the whole video**: 10 to 29 s an
    episode. Counting packets takes 0.2 s and gave the same count on three
    published episodes, but a frame that cannot be decoded would pass. The
    decode is deliberate, so this is a choice.
13. **The animated background is drawn for the whole episode** and used only
    where no clip covers the time. Nobody has measured how much of it is seen.
14. **Loading `transformers` is 1.4 s of the pack's 1.5 s** at ComfyUI's start.

## Small faults that still happen

15. A rare Japanese kana stops the Japanese phonemizer with a KeyError.
16. A line of only symbols stops the Kokoro ONNX voice.
17. The repeated-phrase guard misses Japanese and Chinese, which have no spaces.
18. A published file name over 150 bytes is not recorded correctly in the ledger.
19. The credits portrait is off screen at 832x1216.
20. "$cincuenta" is read wrongly in Spanish.
