# Extending OTR -- add your own source bank

**Status:** requirements contract of record (2026-07-24).
Every field name below is grounded against the live code; re-verify pins at
build time.

**Extending OTR in other ways.** This doc covers source banks (the heavy
bundle+activation pattern). For adapter-style extensions -- adding your own
AUDIO / VIDEO / IMAGE / UPSCALE engine -- the pattern is a lighter code drop:
create `nodes/_otr_<kind>_engines/eng_<yourname>.py` (the image namespace names
its local adapters `<yourname>.py`; the `eng_` prefix is the audio/video/upscale
convention), decorate the class with `@register` from the namespace's
`registry.py`, add a `CAPABILITIES` row, and add a guarded
`from . import <yourmodule>` line to that namespace's `__init__.py` -- adapters
are imported explicitly, never discovered by scanning, so without the import
line the engine never registers and the boot roster audit only logs it as
missing. With all four in place the dropdown auto-populates on the next boot.
The image, video and upscale namespaces carry a 'HOW TO ADD YOUR OWN ...'
docstring in `__init__.py` (the upscale one at
`nodes/_otr_upscale_engines/__init__.py` is the fullest and mirrors the shipped
audio/video/image conventions); the audio namespace documents the same shape in
its module docstring only.

OTR ships six runnable source banks (`media_archive`, `original`,
`scifi_news_pro`, `public_domain`, `shakespeare`, `my_story`) plus one non-runnable
signpost row, `custom_source_bank` (`+ Add Your Own`). Every runnable bank is
INDEPENDENT and EQUAL -- its own definition, its own fetch/interpret strategy,
its own story pack. Adding your own bank means adding a peer, not
plugging into a special "user" tier. Your bank runs through the same trusted
shared writer and the same production tail as the shipped banks.

This is not foolproof and is not meant to be. You own your bank. OTR gives you
one honest contract, loud failures that name the broken field, and a cleanup
pass that helps you meet the contract. If your bank ships a broken episode
anyway, that is a bug in your bank: fix it and re-run.

---

## 1. The one rule that matters: the ledger must be COMPLETE

Everything downstream of the writer -- TTS, per-beat audio slicing, shot
direction, captions, the credits roll, final assembly and `obs_publish` --
reads LEDGER FIELDS, not intentions. An episode with a hole in its ledger is a
broken render, no matter how good the story is.

Your bank's job is simple to state: after the writer finishes, the episode
ledger (`{"cast": [...], "lines": [...], "meta": {...}}`) must be complete.
The shared writer and its ledger-cleanup pass (section 4) do most of this FOR
you -- but they can only clean what your source material and story pack let
them build. Learn this contract before you author a pack.

### What each consumer reads (the contract, grounded)

**Voice / TTS** (all voice nodes share one loop): per line -- `line_id`,
`char_id`, `text` (non-empty unless the row is an explicit skip), tension.
Cast row -- `char_id`, `name`, `gender`, `voice_preset` / `voice_ref_id`,
timbre/age when present. Meta -- `episode_seed` (drives deterministic voice
casting), `cast_lock_revision`. Content-owned lanes must stamp verified
`text_for_tts`; a stale or missing stamp is a terminal error BEFORE audio
generation.

**Scene sequencing / per-beat slicing:** `lines[].speaker_role`, `line_id`
(this is the key that matches every audio clip back to its script row),
`text`; music rows -- `cue_id`, `placement`, `description`, `title`; the
stamped timeline (`start_s`, `dur_s`) and the clips manifest.

**Shot direction / video:** `speaker_role` maps to a video role with NO
FALLBACK -- an unknown role stops the render loudly. Also read: `line_id`,
`skip`, `boundary`, `beats[].beat_id`, the cast row's `appearance` and
`presence` (else `name`; `voice_cue` is LLM context only), `meta.episode_id`,
`meta.story_brief_terms.setting`, music `cue_id`, `visual_prompt`.

**Captions:** per line `start_s`, `dur_s`, `text`, `speaker_role`, `char_id`;
the speaker label comes from the cast row's `name`. A missing `start_s`/`dur_s`
means zero-width cues; a missing cast row means unlabeled dialogue.

**Credits roll (NO-FALLBACK -- raises on any missing receipt):**
`meta.episode_title`, `meta.visual_style` (the look that governs image work;
`meta.style` stays in the ledger as provenance and is not read here --
operator ruling 2026-08-03), `meta.render_engines`, `meta.image_engines`,
`meta.music_engine`, and `meta.cast_contract.cast_seed` OR
`meta.episode_seed` (one of the two is REQUIRED).
`meta.gen_params_initial.seed_source` is printed beside the seed when present
and is not required.

**Final assembly / publish:** the clips manifest (`clips`, per-row `shot_id`,
`beat_id`, `start_s`, `target_frame_count` > 0, manifest `fps` > 0); the mux
stamps `final_video_path` and publishes to `otr/obs/` (`obs_publish OK`).

**Allowed `speaker_role` values:** `character`, `announcer`, `music_open`,
`music_close`, `music_inter`. Nothing else. A skip row must carry empty text
plus a `tts_skip_reason`.

The authored-inputs table (exact minimum fields for cast / scenes / shots /
beats / lines / music) lived in the retired source-bank guide; the consumer
list above IS the complete-ledger contract now.

---

## 2. What YOU provide (one folder, one bank)

```
user_packs/source_banks/<bank_id>/
  bank.json          # {"schema_version": "v2.0", "bank": { ...the row... }}
                     #   the row is EXACTLY a shipped banks.json row:
                     #   source_bank_id (must equal the folder name), label,
                     #   source_kind, fetcher/interpreter entry points,
                     #   default_story_pipeline, default_story_model,
                     #   defaults, required_seams, runnable, guide_ref.
                     #   Every key except `defaults` is required (`defaults`
                     #   may be omitted and reads as {}); interpreter, fetcher
                     #   and guide_ref may be empty strings; runnable must be
                     #   a JSON boolean; required_seams is a list of non-empty
                     #   production seam names; unknown keys are rejected.
  story_packs/
    <model_id>.json  # >=1 story pack, filename == its story_model_id
  fixtures/          # optional: recorded fetch payloads, one JSON each,
                     #   validated at --activate by normalize_fetch_result
  .otr_receipt.json  # WRITTEN BY --activate; never hand-edit
```

- `<bank_id>` is the folder name, the row's `source_bank_id`, and the dropdown
  value -- all three must match. Use lowercase letters, digits and underscores,
  starting with a letter. All seven ids in `banks.json` -- the six shipped banks
  and `custom_source_bank` -- are protected: a bundle that tries to shadow one
  is quarantined (`protected_id`), and the shipped row is untouched.
- Your bank row is parsed by the SAME parser that validates the shipped rows
  (`_parse_bank`, the one bank-row parser in the tree) and held to the same
  cross-reference contracts: the default pipeline must be
  registered, the default pack must exist under your own `story_packs/` and
  declare that pipeline, every `required_seams` entry must be present in it,
  and a `runnable` bank must have a real execution lane.

- **A bank is data only -- it names shipped entry points.** Set the row's
  `fetcher` and `interpreter` to registered shipped ids (`science_rss`,
  `media_archive_rss`, `public_domain_source`, `shakespeare_folger` /
  `news_interpreter`, `media_archive_interpreter`, `public_domain_interpreter`,
  `shakespeare_interpreter`) and reuse those lanes wholesale. Any other value is
  a typo and quarantines the bundle, so a client bank can never shadow, replace
  or extend a shipped entry point.
- **OTR never runs code from a bank folder.** Older bundles could set
  `fetcher` / `interpreter` to the reserved value `"self"` and ship a
  `<bank_id>.py` holding their own `fetch_source` / `interpret_source`. That
  lane is retired: a row that still says `"self"` is quarantined at load with
  the issue `executable_code_unsupported` and stays out of the dropdown until
  it names shipped ids. A leftover `<bank_id>.py` in an otherwise data-only
  bank is ignored and never imported; it remains part of the bundle's
  authoring bytes, so an existing activation receipt still matches.

## 3. What OTR provides (so you cannot break the pipeline)

- **The shared writer builds the ledger on the source-contract pipelines.** A
  client row on `legacy_many_pass` or `legacy_many_pass_adapt` supplies source
  material and briefs through the shipped entry-point ids it names; the
  writer's own body authors the script, owns every ledger write, and runs the
  shared tail, so a bank never touches the canonical ledger and a broken bank
  cannot corrupt an episode's durable state. Two neighbouring routes are NOT this one. The registry also
  lets a client row name the dispatched `scifi_news_pro_multipass` pipeline
  (its pack must then declare exactly that lane's six seams); that lane is a
  FIRST-PARTY runner (`nodes/_otr_scifi_news_pro.py`, dispatched by pipeline
  id from `_otr_lane_specs.LANE_SPECS`) which builds its own ledger rows from
  the fetched payload and hands tail parts to the writer -- use it only if you
  are reproducing that lane's whole seam set. And an end user typing an idea
  into node 1's `custom_premise` is not extending OTR at all: on any bank with
  a source contract the text becomes a source payload with no outlet that
  replaces the fetch, and on the original lane it rides as an operator hint beside the
  spark draw. For a story driven by your own idea, characters, plot and setting,
  select `my_story`; see [My Story](MY_STORY_GUIDE.md).
- **Validation + quarantine.** `otr_check bank <path> --activate` -- the
  checker is `scripts/otr_check.py`; on Windows run it as
  `scripts\otr_check.bat bank <path> --activate` from the repo root (the
  wrapper picks the ComfyUI venv python, or `OTR_PYTHON` if you set it, and
  forces UTF-8), on any platform
  `python scripts/otr_check.py bank <path> --activate` with the same
  interpreter ComfyUI uses -- validates your JSON, your bank row, your story
  packs and every cross-reference boot enforces, and validates each
  `fixtures/*.json` as a recorded fetch payload through the very
  `normalize_fetch_result` every live fetch result meets. Nothing in the
  bundle is executed. A broken bundle is QUARANTINED with a named, actionable
  issue -- it never appears in the dropdown and never breaks ComfyUI boot.
  Run `otr_check bank <path>` with no `--activate` for the same report without
  writing anything, and `otr_check bank --all` for every client bank at once
  (`--all` never activates; consent is per bundle).
  Activation writes a content-addressed snapshot plus `.otr_receipt.json`; boot
  admits your bank only when the bundle's authoring bytes still hash to that
  receipt AND the snapshot is present. Edit anything and the bank goes STALE
  (quarantined, named) until you re-activate. The digest covers every authored
  file's path, size and content and ignores timestamps, so re-activating
  unchanged bytes is a no-op.
- **One quarantine never spreads.** Each bundle is judged alone: a broken bank
  costs its own dropdown row and nothing else. Every shipped bank and every
  healthy client bank still loads. The refusals print at load and are readable
  programmatically from the routing layer's validation-issue list.
- **Bounded fetch.** Network access goes through one bounded fetch seam
  (timeouts, redirect cap, size cap, https-only, loopback/private reject).
  A tripped bound fails loudly; there is no silent retry-forever.
- **Loud, named failures everywhere.** No silent fallback to another bank,
  model, feed, or asset -- ever.

## 4. The ledger-cleanup pass (your safety net, not your license)

After the fetch, the interpreter and the writer's passes, the shared tail runs two
passes back to back inside one reconciled window:
`nodes/_otr_ledger_clean.run_ledger_clean` (a model judges each spoken row for
words that are not dialogue -- stage business, labels, wrappers -- and a model
repairs what it named; bounded, and an imperfect row ships rather than failing
the episode), then `nodes/_otr_ledger_cleanup.run_ledger_cleanup` --
deterministic completion, then a bounded LLM fill of `meta.episode_title` --
which stamps its receipt at `meta.ledger_cleanup`. The receipt's `safety` key
survives with `status: "retired"`; nothing in this tail rewrites a delivered
spoken row for its language. On a bank whose story pack declares the
`line_composer_system` seam (every source-contract pipeline requires it; a
content-owned lane such as `scifi_news_pro` is skipped) the writer tail's
cast-coverage repair runs after both and is the last point that touches
canonical `text` before the freeze cascade.

- **It fills what it can derive.** A row with no `line_id` gets one minted; a
  duplicate id is renamed, not dropped; a blank `speaker_role` is resolved
  from a `char_id` that names a real cast row; a row with nothing sayable
  becomes an EXPLICIT skip carrying its reason instead of a silent hole; stale
  word/char counts are re-derived. Nothing here authors prose.
- **Content is never repaired and never fatal (operator directive
  2026-08-03/05).** There is no profanity, weapon or sexual-language rewrite in
  the tail and no terminal content gate in the freeze cascade: the
  safety-repair step and the G9 freeze check were both deleted 2026-08-05, and
  on an adaptation lane the author's own language is carried as written. The
  `meta.ledger_cleanup.safety` receipt key survives with `status: "retired"` so
  no downstream reader loses a field. Do not add a content policy to your
  pack. Length, style, vocabulary and quality NEVER fail a story
  (the standing law: an audit may improve a story, never fail one).
- **One prose field is filled for you.** A blank `meta.episode_title` gets one
  bounded same-story LLM title, then a title derived from your source
  headline. `otr_credits_roll` raises on a missing title, so a hole here would
  otherwise surface as a crash minutes later in a node with no idea which bank
  caused it.
- **Structure is fatal.** A required field with NO owner and NO value after
  all of the above hard-fails with every offending field named at once: a
  blank `speaker_role` that no `char_id` could resolve, a role outside the
  five allowed values, a voiced row with no `char_id` at all, a skip row with
  no reason, a cast row with no `char_id` or no `name`, an unfillable
  `episode_title`. Fix the bank, not the symptom.
- **What it does NOT judge.** Fields another producer stamps later are not
  holes here: `meta.style`, `meta.render_engines` / `image_engines` /
  `music_engine`, the timeline (`start_s` / `dur_s`) and the clips manifest.
  Nor is the episode-seed receipt, which is owned by the cast picker or by the
  writer's content-owned branch. And a voiced `char_id` need not name a cast
  row -- the ANNOUNCER speaks on nearly every episode with no cast entry at
  all.

## 5. Author checks before you activate

1. Read the consumer list and the authored-inputs fields above end to end.
2. Run your bank against your REAL source at both size extremes -- prompts
   silently tune themselves to the source shape they were tested on.
3. Extract cast FROM your source where the source has one; never let the
   model invent an adaptation's characters.
4. Confirm every generation-time seam in your pack says what YOUR source
   needs (adaptation packs: carry the source's own words; original packs:
   invent freely). The seam that misbehaves is the one in the prompt at that
   moment -- trace it, do not guess.
5. `RESULT SUCCESS` is not proof. Proof is `obs_publish OK` plus the episode
   file in `otr/obs/`.
6. Change one thing at a time and re-run; a bank is qualified by artifacts
   (ledger + episode asset + publish receipt), nothing softer.

---

## 6. Selecting your bank in ComfyUI

There is nothing to wire. The workflow already carries the surface your bank
arrives on, and adding a bank changes no node, no widget and no link.

- **Your bank is a row in the `source_bank` dropdown** on node 1, the Story
  Writer (`OTR_LedgerScriptWriter`). That dropdown is not a stored list: its
  choices are read LIVE from the routing registry every time ComfyUI asks the
  node for its inputs, and activated client banks are folded into that registry
  beside the six shipped banks and the `+ Add Your Own` signpost. Activate,
  restart ComfyUI, and your `<bank_id>` is simply there.
- **Restart is the refresh.** The registry is built once per process and cached,
  so a bank activated while ComfyUI is running does not appear until you restart
  it. The same is true in reverse: edit your bundle without re-activating and
  the bank goes STALE and drops out of the list at the next start.
- **Your story pack needs no widget.** The pack comes from your own row's
  `default_story_model`, resolved inside your own bundle's `story_packs/`
  folder. There is no pack selector to set and no shipped directory your pack
  has to be copied into -- ship more than one pack if you like, the row's
  default is the one that runs.
- **`+ Add Your Own` is a signpost, not your bank.** That row ships
  non-runnable on purpose (its id is `custom_source_bank`). Picking it fails
  loud before any story work, and the error repeats the path in this document.
  Your bank is its own row; you never select this one.
- **A quarantined bank is simply absent.** If your bundle fails validation it
  does not appear in the dropdown at all -- it does not appear greyed out, and
  it never blocks boot. Run `otr_check bank <path>` to see the named reason.

*The ledger contract in section 1 applies to every bank, shipped or
client-authored. Sections 2-6 describe the v1 authoring surface as it is
LANDED: bundle integrity and admission, data-only banks on shipped entry
points, the `otr_check bank --activate` CLI, the bounded fetch seam, the
ledger-cleanup pass, and the dropdown surface above.*
