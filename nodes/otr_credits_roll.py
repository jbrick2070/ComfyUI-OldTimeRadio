"""OTR_CreditsRoll -- the ONE late viewer-credits surface, rendered as the
operator's 3-column SIGNAL LOST console (credits enrichment 2026-07-03, per
the credits-overlay build plan).

WIRED 86 (OTR_CaptionBurn) -> OTR_CreditsRoll (node 95) -> 85. Renders the
COMPLETE viewer credits LATE, from post-render truth: the DURABLE production-ledger
singleton (S2 stamps) + the clip manifest (node 92 slot 1). Appended as a SILENT
tail to node 86's output; the video ENDS at credit-end.

Presentation model (operator lock 2026-07-03):
- COLUMNS 1 + 2 are a STATIC dashboard (title / MODELS / [PRODUCTION LEDGER] /
  [SYSTEM]  |  CAST & VOICES / [WRITER-LLM-CONFIG]) -- held the whole time.
- COLUMN 3 SCROLLS the full narrative (STORY SPINE -> full CLASSIFIED TRANSCRIPT
  -> SOURCE INTERCEPT -> DIAGNOSTIC). NOTHING is dropped; the whole script rolls.
  The credits-tail DURATION follows the col-3 scroll length and is DECLARED to the
  credits-aware mux (node 85) so its guard permits it.

Hard contracts:
- NO FALLBACKS. A missing RECEIPT (title/style/cast/engines/seed/code) RAISES
  CreditsDataError before mux. Only probe fields ([SYSTEM]/VRAM) and pure in-world
  flavor text may be soft; frozen story facts (spine/news) are omitted-if-absent,
  never a quiet "(not recorded)".
- Code identity is COMMIT for Git checkouts, SOURCE SHA-256 for packaged Python
  source. Registry ZIPs need no developer-only .git directory. SOURCE is not a
  commit or release version; malformed existing Git metadata still raises.
- LOOK CONTRACT (operator 2026-06-17, amended by the 2026-07-28 wiring arc):
  the backdrop under the console is the drama's LAST FRAME, held and darkened;
  the radial console panel is composited at partial alpha so it ghosts through
  (never credits-over-black). It was the last drama CLIP looped until
  2026-07-29 -- that read the clip manifest, and an all-mesh_stage episode has
  no file clip in it, so the terminal node refused a finished episode. The
  frame now comes from this node's own input video (`extract_final_frame`),
  which `otr_silent_composite` has already flattened every clip into. HELD
  rather than looping is a visible change and is flagged for an eyeball.
"""
from __future__ import annotations

import json
import logging
import os
import uuid

try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore
try:
    from ._otr_shared import proc as otr_proc
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import proc as otr_proc  # type: ignore

try:  # ComfyUI loads these node modules flat as well as packaged
    from ._otr_shared import ffprobe as _ffp
except ImportError:  # pragma: no cover -- flat (sys.path) test import
    from _otr_shared import ffprobe as _ffp  # type: ignore

try:
    from ._otr_shared.pathbudget import compact_scratch, path_fits
except ImportError:  # pragma: no cover -- flat (sys.path) test import
    from _otr_shared.pathbudget import compact_scratch, path_fits  # type: ignore

try:
    from . import _otr_captions as _CAP
    from . import _otr_shaped_text as _SHAPE
except ImportError:  # pragma: no cover -- flat (sys.path) test import
    import _otr_captions as _CAP  # type: ignore
    import _otr_shaped_text as _SHAPE  # type: ignore

try:
    from ._otr_error_text import redact_paths as _redact_paths
except ImportError:  # pragma: no cover -- flat (sys.path) load
    from _otr_error_text import redact_paths as _redact_paths  # type: ignore

log = logging.getLogger("OldTimeRadio")

# --------------------------------------------------------------------------- #
# Palette (from the operator's Credits Overlay design). RGB.
# --------------------------------------------------------------------------- #
_TEAL = (94, 234, 212)          # #5eead4 -- hero / headers
_GREEN = (74, 222, 128)         # #4ade80 -- base / labels
_BRIGHT = (187, 247, 208)       # #bbf7d0 -- bright values / body
_SUB = (167, 243, 208)          # #a7f3d0 -- sub-headers
_BG_A = (36, 16, 23)            # #241017 radial center (warm)
_BG_B = (10, 13, 10)            # #0a0d0a
_BG_C = (5, 7, 5)               # #050705 outer
_NEON = [(255, 45, 107), (192, 38, 211), (37, 99, 235), (14, 165, 233)]

# alpha tiers
_A_LABEL = 140
_A_TAG = 140
_A_MICRO = 110
_A_FOOTER = 120
_A_RULE = 51

# --------------------------------------------------------------------------- #
# Geometry (1920x1080 reference; scaled by h/1080 for other sizes).
# --------------------------------------------------------------------------- #
_REF_H = 1080
_MARGIN_TOP = 48
_COL1_X, _COL1_W = 56, 598
_COL2_X, _COL2_W = 742, 424
_COL3_X, _COL3_W = 1256, 608
_RULE1_X, _RULE2_X = 698, 1210
_COL3_VIEW_Y = 128
_COL3_VIEW_H = 908

# scroll / hold (seconds)
#: Scroll speed, pixels per second. DOUBLED 60 -> 120 on 2026-08-03 (operator:
#: "we need credits to go faster, twice as fast as now"), then RAISED 50% again
#: 120 -> 180 on 2026-08-05 (operator: "another fifty percent is still seem to
#: take a long time"). Net 3x the original 60.
#:
#: The tail duration is `_LEAD_HOLD_S + roll_px / pps + _TAIL_HOLD_S`, and the
#: scroll dominates it: a measured 49.2 s roll was 42.2 s of travel against 7 s
#: of holds, so this one constant owns 86% of the runtime. Doubling it takes a
#: 49.2 s tail to ~28.1 s. It is deliberately the ONLY change -- the holds are
#: left alone because `_FADE_IN_S` / `_FADE_OUT_S` live inside them, and one
#: number is easy to re-tune after watching an episode.
#:
#: Legibility is the only reason to scroll slowly, so this is a LOOK decision:
#: every line is on screen half as long as before.
_SCROLL_PPS = 180.0
_LEAD_HOLD_S = 3.0
_TAIL_HOLD_S = 4.0
_MAX_HOLD_S = 120.0             # ceiling -> speed up, never truncate
_FADE_IN_S = 0.6
_FADE_OUT_S = 0.8

# font point sizes @1080 (tiers). Auto-scaled by h.
_PT_HERO_MAX = 76
_PT_HERO_MIN = 48
_PT_H1 = 28
_PT_H2 = 22
_PT_SUBHEAD = 18
_PT_NAME = 22
_PT_SPEAKER = 19
_PT_BODY = 20
_PT_GRID = 16
#: The smallest a long model id shrinks to before it is broken.
_PT_GRID_MIN = 12
_PT_TAG = 15
_PT_MICRO = 14
_PT_FOOTER = 15

#: Most lines a cast member's voice note may take in the fixed middle column.
_SIG_LINES_MAX = 3


class CreditsDataError(RuntimeError):
    """A required credits receipt is missing / unrenderable. LOUD by design --
    the no-fallback contract forbids a quiet placeholder."""


def _require(container, key, source):
    v = (container or {}).get(key)
    if v is None or v == "" or v == {} or v == []:
        raise CreditsDataError(
            f"required credits receipt missing: {source}.{key} -- the durable "
            f"stamp for it never landed (no-fallback: refusing a placeholder)")
    return v


def _credits_chrome(meta) -> dict:
    """The audience-facing credits chrome in the episode's language.

    Degrades to the English row rather than failing the card: the credits roll
    is the last thing between a finished episode and `otr/obs/`, and a LABEL may
    never be the reason an episode does not publish. `_require` above still
    fails loud for a missing RECEIPT, which is a different thing -- a missing
    number is a broken ledger, a missing header is a missing translation.
    """
    try:
        from . import _otr_episode_languages as _EPLANG
    except ImportError:  # pragma: no cover -- flat/standalone load
        import _otr_episode_languages as _EPLANG  # type: ignore
    try:
        return {
            key: _EPLANG.credits_text(meta, key)
            for key in _EPLANG._REQUIRED_CREDITS
        }
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "[OTR_CreditsRoll] episode-language chrome unavailable (%s); "
            "printing the English headers", exc,
        )
    try:
        english = _EPLANG.row_by_label(_EPLANG.ENGLISH_LABEL)
        return {key: english.credits[key] for key in _EPLANG._REQUIRED_CREDITS}
    except Exception as exc:  # noqa: BLE001 -- the registry itself is unreadable
        # A LABEL MAY NEVER BLOCK A PUBLISH. With no registry at all, print
        # the key names as plain labels rather than refuse the episode.
        log.warning(
            "[OTR_CreditsRoll] language registry unreadable (%s); printing "
            "plain key labels", exc,
        )
        return {
            key: key.replace("_header", "").replace("_label", "")
                    .replace("_", " ").upper()
            for key in _EPLANG._REQUIRED_CREDITS
        }


def _credits_font_policy(meta) -> str:
    """Row-owned face family for the painted card. Latin keeps today's
    monospace walk; Hindi / CJK prepend a script face so the hero title
    does not tofu. Missing row -> latin, never a refused episode."""
    try:
        from . import _otr_episode_languages as _EPLANG
    except ImportError:  # pragma: no cover -- flat/standalone load
        import _otr_episode_languages as _EPLANG  # type: ignore
    try:
        raw = str(
            (_EPLANG.row_from_meta(meta).captions or {}).get("font_policy")
            or "").strip()
        return raw or "latin_arial"
    except Exception:  # noqa: BLE001
        return "latin_arial"


# If archive regeneration is ever built: visual_style falls back to legacy
# meta.style; source_bank has no legacy twin and needs an explicit "legacy"
# placeholder. 676 of 1178 named on-disk episodes predate the new stamps --
# reviving old credits is an OPERATOR decision, never a silent fallback.


# --------------------------------------------------------------------------- #
# Declared sources (date / GPU / git -- each has a declared source, no ad-hoc)
# --------------------------------------------------------------------------- #
def _code_receipt() -> tuple[str, str]:
    """Read code identity from this installed package, never Comfy's parent Git."""
    try:
        from ._otr_code_provenance import code_receipt, CodeProvenanceError
    except ImportError:  # pragma: no cover -- flat test imports
        from _otr_code_provenance import code_receipt, CodeProvenanceError
    from pathlib import Path

    try:
        return code_receipt(Path(os.path.abspath(__file__)).parents[1])
    except CodeProvenanceError as exc:
        raise CreditsDataError(f"code provenance unresolvable: {exc}") from exc


def _sys_specs() -> dict:
    try:
        from ._otr_sys_specs import collect_system_specs
        return collect_system_specs() or {}
    except Exception:  # noqa: BLE001 -- probe block, degrades to "(unknown)"
        return {}


# =========================================================================== #
# DATA -> LAYOUT (the durable-receipt reader). Every block is (label, value,
# tier) tuples the renderers two-tone. No-fallback on receipts.
# =========================================================================== #
_FAMILY_PRETTY = {
    "audio_driven_face": "audio-driven face",
    "text_to_video": "text-to-video",
    "image_to_video": "image-to-video",
    "audio_conditioned_video": "audio-in video",
    "static_image_gen": "still",
}


def _fam(family) -> str:
    f = str(family or "").strip()
    return _FAMILY_PRETTY.get(f, f.replace("_", " ")) if f else ""


def _hist_rows(by_role: dict) -> list:
    """(role, 'eng1, eng2 x2') rows in role order."""
    rows = []
    for role in sorted(by_role or {}):
        engs = by_role[role] or {}
        val = ", ".join("%s%s" % (e, "" if n == 1 else " x%d" % n)
                        for e, n in sorted(engs.items()))
        rows.append((role, val))
    return rows


def _video_role_rows(render_engines: dict) -> list:
    """(role, engine, family-suffix) for the MODELS.VIDEO block. The family
    suffix comes from by_engine[eng]['family'] (S-B stamp).

    When the roll-up lists ``family`` in its ``varied`` the engine has NO
    single family across its clips (2026-07-28), and the row says "mixed". A
    blank suffix there would read as "this engine has no family", which is a
    different statement and an untrue one."""
    by_role = render_engines.get("by_role") or {}
    by_engine = render_engines.get("by_engine") or {}
    rows = []
    for role in sorted(by_role):
        engs = by_role[role] or {}
        eng = sorted(engs)[0] if engs else "?"
        rollup = by_engine.get(eng) or {}
        fam = ("mixed" if "family" in (rollup.get("varied") or [])
               else _fam(rollup.get("family")))
        rows.append((role, eng, fam))
    return rows


def _recipe_suffix(render_engines: dict, eng: str) -> str:
    """The recipe line a MODELS.VIDEO row carries for one engine.

    Reads the PER-FIELD by_engine roll-up: a field the engine did NOT hold to
    one value across its clips is absent from the row and named in ``varied``,
    so the card reports ``mixed <fields>`` rather than dropping the fact
    silently or printing one clip's value as though it were the engine's.
    Pre-2026-07-28 ledgers carry no ``varied`` key and read exactly as before."""
    r = (render_engines.get("by_engine") or {}).get(eng) or {}
    bits = []
    if r.get("recipe"):
        bits.append(str(r["recipe"]))
    if r.get("quant"):
        bits.append(str(r["quant"]))
    if r.get("use_lora"):
        bits.append("lora")
    if r.get("render_canvas"):
        bits.append(str(r["render_canvas"]))
    # family has its OWN slot on the row (_video_role_rows), so naming it here
    # too would print the same fact twice; this line reports only its own.
    mixed = [f for f in (r.get("varied") or []) if f != "family"]
    if mixed:
        bits.append("mixed " + ", ".join(mixed))
    return " · ".join(bits)


def _fmt_gib(mb) -> str:
    try:
        return "%.1f GiB" % (float(mb) / 1024.0)
    except (TypeError, ValueError):
        return "(unknown)"


_DIAGNOSTICS = [
    ">> DIAGNOSTIC: CARRIER RE-ACQUIRED. {vram} PEAK CONTAINED. RESIDUAL HUM WITHIN TOLERANCE.",
    ">> DIAGNOSTIC: TRANSCRIPT SEALED. {ncast} VOICES ACCOUNTED FOR. NO UNLISTED SPEAKERS DETECTED.",
    ">> DIAGNOSTIC: SIGNAL DEGRADED GRACEFULLY. NOTHING FOLLOWED US OUT.",
    ">> DIAGNOSTIC: PLAYBACK COMPLETE. THE FREQUENCY REMEMBERS.",
    ">> DIAGNOSTIC: TAPE ENDS. THE HISS KEEPS TALKING.",
]


def _viewer_name(led, name: str) -> str:
    """The announcer as the captions name them in the episode's language
    ("ANNOUNCER" in English); every other name as it is. The cast row keeps
    its identity name -- this is only what the card paints."""
    if name.upper() != "ANNOUNCER":
        return name
    return _CAP._reserved_announcer_label(led, name)


def build_credits_layout(led: dict, *, w: int, h: int, manifest: dict) -> dict:
    """The console layout from the DURABLE ledger (S2 stamps). Returns a dict
    with hero/subtitle + col1_blocks + col2_blocks + col3_flow. RAISES on any
    missing receipt (no-fallback)."""
    if not isinstance(led, dict) or not led:
        raise CreditsDataError("durable ledger missing/empty at credits time")
    meta = led.get("meta")
    if not isinstance(meta, dict) or not meta:
        raise CreditsDataError("durable ledger has no meta at credits time")
    manifest = manifest if isinstance(manifest, dict) else {}

    # --- hero / subtitle (title tweak: episode title is the HERO) -----------
    title = str(_require(meta, "episode_title", "meta")).strip()
    # THE META STRIP SHOWS THE LOOK, NOT THE DICE (operator ruling 2026-08-03:
    # "maybe this story scaffold should not be in the credits but something
    # else" / "visual style is more downstream of the story"). meta.style is
    # the PRE-story catalog draw -- two live specimens showed it lying about
    # the episode on screen ('asteroid_mining_labor_dispute' over a
    # cartographer's-guild tale, 'pirate_radio_resistance_drama' over a
    # film-reel story). meta.visual_style is the look that actually governs
    # image work today and becomes story-derived under the dynamic-visual
    # design, so it is truthful in both worlds. The scaffold stays in the
    # ledger (meta.story_contract) as provenance; it just stops being billed
    # as the episode's identity.
    style = str(_require(meta, "visual_style", "meta")).strip()

    # THE MULTILINGUAL ONE-SWITCH (2026-09-18). Every AUDIENCE-FACING header and
    # label below is a row value; the MACHINE RECEIPTS beside them are not.
    #
    # The split is the whole design. `MODELS` and `[ STORY SPINE ]` are the show
    # talking to the person watching, so they speak the episode's language. The
    # values under them -- VRAM, CUDA, torch, model ids, seeds, revisions -- are
    # serial numbers, and a translated serial number is a wrong serial number.
    # `SIGNAL LOST`, `OTR v2` and `CastLock` are brand tokens and stay put.
    #
    # An unstamped ledger (Off, or frozen before this feature) resolves to the
    # English row, whose values are today's literals character for character --
    # so this is a byte-identical change on every English episode.
    chrome = _credits_chrome(meta)

    # --- COL 1 -------------------------------------------------------------
    gp = meta.get("gen_params_initial") or {}
    ren = _require(meta, "render_engines", "meta")
    img = _require(meta, "image_engines", "meta")
    music = _require(meta, "music_engine", "meta")

    col1 = []
    # MODELS
    models = {"header": chrome["models_header"],
              "tag": "GENERATIVE STACK · THIS EPISODE",
              "img_rev": (img.get("image_revision")),
              "vid_rev": (ren.get("video_revision")),
              "image_rows": _hist_rows(img.get("by_role") or {}),
              "video_rows": _video_role_rows(ren),
              "video_suffix": {r[1]: _recipe_suffix(ren, r[1])
                               for r in _video_role_rows(ren)},
              "music": str(music)}
    col1.append(("models", models))

    # [ PRODUCTION LEDGER ]
    sysd = _sys_specs()
    frames = manifest.get("total_target_frames")
    fps = manifest.get("fps")
    # C6 (2026-08-28): KEY PRESENCE, NOT TRUTHINESS.
    #
    # ``or`` treats a legitimate ZERO as "absent" and falls through to the row
    # count -- so an all-refused episode, whose ``clip_count`` is honestly 0,
    # would print "N clips" on its own credits card, counting beats that were
    # never rendered. The fallback exists for OLD manifests that predate the
    # key, so it must test for the key rather than for a truthy value.
    if "clip_count" in (manifest or {}):
        clip_count = manifest.get("clip_count")
    else:
        clip_count = len(manifest.get("clips") or [])
    seed = (meta.get("cast_contract") or {}).get("cast_seed",
                                                 meta.get("episode_seed"))
    if seed is None:
        raise CreditsDataError(
            "required credits receipt missing: cast seed "
            "(meta.cast_contract.cast_seed / meta.episode_seed)")
    ledger_grid = []
    ledger_grid.append(("VRAM:", "%s of %s" % (
        _fmt_gib(ren.get("vram_peak_mb")), (sysd.get("vram") or "GPU"))))
    if frames and fps:
        ledger_grid.append(("FRAMES:", "%s @ %s fps · %s clips"
                            % (frames, fps, clip_count)))
    ledger_grid.append(("SEED:", "cast %s%s" % (
        seed, " (%s)" % gp.get("seed_source") if gp.get("seed_source") else "")))
    ledger_grid.append(_code_receipt())
    ledger_grid.append(("REV:", "img %s · vid %s" % (
        img.get("image_revision"), ren.get("video_revision"))))
    col1.append(("grid", {"header": chrome["production_ledger_header"],
                          "rows": ledger_grid}))

    # [ SYSTEM ] -- soft probe block. Operator 2026-07-03 / roundtable R1: SYSTEM
    # moves OUT of static col 1 INTO the TOP of the col-3 scroll (below), so the
    # scroll carries "all the same details as the old right panel". Built here
    # (sysd is in scope), prepended to col3_flow. Col 1 keeps title / MODELS /
    # [PRODUCTION LEDGER] / footer -- it gains room, no duplication.
    _cpu = sysd.get("cpu") or "(unknown)"
    if sysd.get("cpu_cores"):
        _cpu += " (%s)" % sysd["cpu_cores"]
    _ram = sysd.get("ram") or "(unknown)"
    if sysd.get("ram_peak"):
        _ram += " (peak %s)" % sysd["ram_peak"]
    _gpu = sysd.get("gpu") or "(unknown)"
    if sysd.get("vram"):
        _gpu += " (%s)" % sysd["vram"]
    # No machine name: the credits are burned into a video made to be shared
    # (2026-11-10, registry information-disclosure; see _otr_sys_specs).
    sys_grid = [
        ("OS:", sysd.get("os") or "(unknown)"),
        ("CPU:", _cpu),
        ("RAM:", _ram),
        ("GPU:", _gpu),
        ("CUDA:", "%s · torch %s · Python %s" % (
            sysd.get("cuda") or "?", sysd.get("torch") or "?",
            sysd.get("python") or "?")),
    ]

    # --- COL 2 -------------------------------------------------------------
    cast = _require(led, "cast", "ledger")
    voice_slots = (meta.get("cast_voice_slots")
                   if isinstance(meta.get("cast_voice_slots"), dict) else {})
    cast_rows = []
    for entry in cast:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or entry.get("char_id") or "").strip()
        # CAST & VOICES names the character the way the viewer read it in the
        # captions, with the identity name beside it so the roll still says
        # exactly which cast row each voice belongs to.
        native = str(entry.get("native_display_name") or "").strip()
        if native and name:
            name = "%s (%s)" % (native, name)
        else:
            name = _viewer_name(led, name)
        ref = entry.get("voice_ref_id") or entry.get("voice_preset")
        eng = entry.get("voice_engine") or (
            "bark" if entry.get("voice_preset") else "")
        if not ref or not eng:
            raise CreditsDataError(
                f"cast entry {name or '?'} has no delivered voice stamp "
                f"(voice_ref_id/voice_preset + voice_engine)")
        sig = str(((voice_slots.get(str(entry.get("char_id") or "")) or {})
                   ).get("speech_signature") or "").strip()
        cast_rows.append({"name": name, "line": "%s · %s" % (eng, ref),
                          "sig": sig})
    if not cast_rows:
        raise CreditsDataError("cast is empty at credits time")

    creative = gp.get("creative_writing_model") or meta.get("creative_writing_model")
    technical = gp.get("technical_model") or meta.get("technical_model")
    if not creative or not technical:
        raise CreditsDataError(
            "required credits receipt missing: writer models "
            "(meta.gen_params_initial.creative_writing_model / technical_model)")
    writer_grid = [("Creative (A):", str(creative)),
                   ("Technical (B):", str(technical))]
    if meta.get("slot_transitions") is not None:
        writer_grid.append(("Slot routing:", "%s A<->B transition(s)"
                            % meta.get("slot_transitions")))
    creative_sampling = (gp.get("sampling") or {}).get("creative")
    if creative_sampling:
        # The creative model's own baseline (temperature, top_p, top_k); a
        # cloud slot stamps None and gets no row (provider default).
        writer_grid.append(("Sampling:", "temp %s / top_p %s / top_k %s" % tuple(
            "-" if v is None else v for v in creative_sampling)))
    if gp.get("num_characters") is not None:
        # A first-order dropdown (recipe card): how many characters were asked.
        writer_grid.append(("Characters:", str(gp.get("num_characters"))))
    # This row is not gated on a requested target: length is an observation, so
    # it reports what the episode actually was, unconditionally.
    if meta.get("total_word_count") is not None:
        writer_grid.append(("Words:", "%s (char %s / ann %s)" % (
            meta.get("total_word_count"),
            meta.get("character_word_count"),
            meta.get("announcer_word_count"))))
    col2 = {"cast_rows": cast_rows, "writer_grid": writer_grid}

    # --- COL 3 (scrolls) ---------------------------------------------------
    # Order: [ SYSTEM ] -> [ STORY SPINE ] -> full [ CLASSIFIED TRANSCRIPT ] ->
    # >> SOURCE INTERCEPT -> >> DIAGNOSTIC. SYSTEM leads (operator/R1: the scroll
    # carries all the same details as the old right panel).
    flow = []
    flow.append(("system", {"header": chrome["system_header"], "rows": sys_grid}))
    # STORY SPINE
    spine = []
    news = meta.get("news") if isinstance(meta.get("news"), dict) else {}
    ds = (meta.get("dramatic_state")
          if isinstance(meta.get("dramatic_state"), dict) else {})
    # Meta split (2026-07-09): the premise line is the PRODUCED story's
    # logline (K.5.6 post-composition summary) -- the actual episode, not
    # the pre-generation source digest. Old ledgers without the field keep
    # the legacy news read. The SOURCE INTERCEPT block below stays on
    # meta["news"] deliberately: that label IS the source.
    produced = (meta.get("produced_story")
                if isinstance(meta.get("produced_story"), dict) else {})
    if produced.get("logline"):
        spine.append((chrome["premise_label"], str(produced["logline"])))
    elif news.get("script_brief"):
        spine.append((chrome["premise_label"], str(news["script_brief"])))
    if produced.get("subject"):
        spine.append((chrome["subject_label"], str(produced["subject"])))
    # CONTENT PASS (operator ruling 2026-08-03: keep the UI, improve what it
    # says). The four dramatic_state rows (Question / A wants / B wants /
    # Ending) are NOT in the scroll: they are derived BEFORE any dialogue
    # exists, from the pre-generation brief, so they can name characters who are
    # not in the delivered episode. They live in the treatment file, which is a
    # production document. The scroll shows instead the fields the post-script
    # reflection derives FROM the aired story:
    if meta.get("story_brief"):
        spine.append(("Brief:", str(meta["story_brief"])))
    if meta.get("arc_shape"):
        spine.append(("Arc:", str(meta["arc_shape"]).replace("_", " ")))
    _palette = meta.get("visual_palette")
    if isinstance(_palette, (list, tuple)) and _palette:
        spine.append(("Palette:", " · ".join(str(p) for p in _palette[:6])))
    _terms = (meta.get("story_brief_terms")
              if isinstance(meta.get("story_brief_terms"), dict) else {})
    _atmo = list(_terms.get("atmosphere") or []) + list(_terms.get("lighting") or [])
    if _atmo:
        spine.append(("Atmosphere:", " · ".join(str(a) for a in _atmo[:6])))
    # The credits are the RECIPE CARD (operator, 2026-08-03: "we should see
    # the major things a user may tune -- 'oh, what if I change this
    # dropdown'"). When a surface was ROLLED rather than picked, say so: that
    # is precisely the dropdown a viewer could set differently next run. The
    # roll receipts are stamped only when the sentinel actually rolled.
    _rolled = [label for label, key in (("source bank", "bank_roll"),
                                        ("visual style", "style_roll"))
               if isinstance(meta.get(key), dict)]
    # The model rolls (2026-09-28) stamp a receipt even when they drew nothing
    # (a replay, no still in use), so only a receipt that SELECTED counts.
    _rolled += [label for label, key in (("video lane", "video_lane_roll"),
                                         ("stills", "still_model_roll"),
                                         ("voices", "voice_engine_roll"),
                                         ("music", "music_engine_roll"))
                if isinstance(meta.get(key), dict) and meta[key].get("selected")]
    if _rolled:
        spine.append(("Rolled:", " · ".join(_rolled)))
    if spine:
        flow.append(("spine", {"header": chrome["story_spine_header"],
                               "rows": spine}))

    # CLASSIFIED TRANSCRIPT (full)
    dialog = []
    try:
        from . import _otr_ledger_consumers as _OTRLC
        for line in _OTRLC.iter_lines(led):
            role = line.get("speaker_role") or ""
            text = (line.get("text") or "").strip()
            if not text or role not in ("character", "announcer"):
                continue
            spk = _OTRLC.speaker_name(led, line)
            # Use the same alias-aware cast join as the display speaker. A
            # content-owned announcer line may carry the role tag
            # char_id="announcer" while the delivered cast row is keyed c01.
            cast_row = _OTRLC.cast_lookup(
                led, str(line.get("char_id") or "")
            )
            # The transcript reads like the captions: the name in the
            # episode's own script when one was accepted.
            spk = str(cast_row.get("native_display_name")
                      or _viewer_name(led, spk))
            voice = (
                cast_row.get("voice_ref_id")
                or cast_row.get("voice_preset")
                or ""
            )
            dialog.append({"speaker": spk, "voice": voice, "text": text})
    except Exception as exc:  # noqa: BLE001 -- transcript is a durable-ledger read
        raise CreditsDataError(
            "transcript unreadable from durable ledger lines: %s" % exc) from exc
    flow.append(("transcript",
                 {"header": chrome["classified_transcript_header"],
                  "tag": "EPISODE // %s · SCENE 1" % title.upper(),
                  "lines": dialog}))

    # SOURCE INTERCEPT (optional). CONTENT PASS 2026-08-03: the intercept
    # carries the source's KEY TERMS -- the true atoms the story was actually
    # built from (for the original bank, the spark nouns; for source banks, the
    # interpreter's extraction) -- not news.script_brief, the PRE-generation
    # brief, which can still name a pitch cast the episode replaced. Compact,
    # truthful, and it reads like an intercept rather than a paragraph of stale
    # prose.
    _key_terms = news.get("key_terms")
    if isinstance(_key_terms, (list, tuple)) and _key_terms:
        flow.append(("intercept",
                     {"text": ">> %s: %s" % (
                         chrome["source_intercept_label"],
                         " · ".join(str(t) for t in _key_terms[:8]))}))
    elif news.get("script_brief"):
        # Legacy ledgers without key_terms keep the old read.
        flow.append(("intercept",
                     {"text": ">> %s: %s" % (chrome["source_intercept_label"],
                                              news["script_brief"])}))

    # SOURCE line (kibitz r2-r4, printed-layer provenance): rendered when
    # the writer stamped meta["credits_source_line"] from the bank row's
    # defaults. Data-driven -- no bank branch here: original_radio's
    # machine-generation disclosure is unconditional for that lane because
    # its bank row always defines the default; banks without the default
    # (science et al.) are byte-identical.
    _src_line = str(meta.get("credits_source_line") or "")
    if _src_line:
        flow.append(("intercept", {"text": ">> %s: %s" % (chrome["source_label"], _src_line)}))

    # NON-COMMERCIAL NOTICE (2026-08-07). The writer has stamped
    # meta["noncommercial_notice"] since the provenance work
    # (OTR_LedgerScriptWriter.py:3632-3634, via _otr_provenance.noncommercial_notice)
    # and until now NOTHING RENDERED IT -- a rights warning that reached no human
    # surface at all. It is the one line an operator must see before publishing.
    #
    # A SEPARATE `if`, DELIBERATELY -- never an `elif` and never nested under the
    # SOURCE block above. A malformed legacy ledger can carry the notice with no
    # credits_source_line, and the rights warning is precisely the one that must
    # not be lost when the other field is missing. Adjacency (SOURCE immediately
    # followed by the notice) falls out of appending here, and applies only when
    # both actually exist.
    #
    # NO PREFIX OF OUR OWN. The notice string already begins "NON-COMMERCIAL
    # SOURCE:", so wrapping it in a second label would stutter
    # ("NON-COMMERCIAL NOTICE: NON-COMMERCIAL SOURCE: ..."). ">> %s" renders
    # ">> NON-COMMERCIAL SOURCE: ..." -- consistent with ">> SOURCE:" above and
    # no new vocabulary.
    #
    # .strip() so a whitespace-only field cannot emit a bare ">>" intercept,
    # matching how credits_source_line is read.
    _nc_notice = str(meta.get("noncommercial_notice") or "").strip()
    if _nc_notice:
        flow.append(("intercept", {"text": ">> %s" % _nc_notice}))

    # DIAGNOSTIC (seeded, no fabricated numbers)
    try:
        idx = int(seed) % len(_DIAGNOSTICS)
    except (TypeError, ValueError):
        idx = 0
    diag = _DIAGNOSTICS[idx].format(
        vram=_fmt_gib(ren.get("vram_peak_mb")), ncast=len(cast_rows))
    flow.append(("diagnostic", {"text": diag}))

    return {
        "hero": title.upper(),
        "subtitle": "SIGNAL LOST",
        "subtitle_tag": "EPISODE TREATMENT",
        # Operator ruling 2026-08-03: "the credits should show the source bank,
        # definitely" -- the bank leads the strip, then the look. The fuller
        # story block (brief / arc / source headline / key terms) is the scoped
        # credits increment, not this line.
        "meta_strip": "%s · %s · %dx%d · %s" % (
            str(_require(meta, "source_bank", "meta")).strip(),
            style, w, h, _today()),
        "col1": col1,
        "col2": col2,
        "col3_flow": flow,
        # THE MULTILINGUAL ONE-SWITCH (2026-09-18). The chrome table travels ON
        # the layout so the DRAWERS never resolve a language themselves: they
        # receive a layout, not a ledger, and a second reader is a second answer
        # waiting to disagree with this one. `_draw_col2` reads it for its own
        # header; every other header was already resolved above.
        "chrome": dict(chrome),
        # The native language name, printed as the show's gratitude to the
        # audience watching in it. Absent -- Off, or a pre-feature ledger -- and
        # the card prints nothing extra, exactly as it always did.
        "language_header": str(meta.get("language_header") or ""),
        "font_policy": _credits_font_policy(meta),
        "footer_l": "Made with OTR v2 — 100%% generated",
        "footer_c": ">> voices from the CastLock final stamp — "
                    "delivered, not planned.",
    }


def _today() -> str:
    import time
    return time.strftime("%Y-%m-%d")


# =========================================================================== #
# PIL rendering
# =========================================================================== #
_FONT_CACHE: dict = {}
_ACTIVE_FONT_POLICY = "latin_arial"


#: The word shaper of the render in progress, or None (measurement outside a
#: render, and every layout test, draws with PIL alone).
_SHAPED_WORDS = None


def _draw_on(image):
    """The drawing surface for credit text on ``image``."""
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    if _SHAPED_WORDS is None:
        return draw
    return _SHAPE.ShapedDraw(draw, _SHAPED_WORDS)


def _layout_strings(value):
    """Every string the layout carries, so the shaper draws them in one batch."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _layout_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _layout_strings(item)


def _use_credits_font_policy(layout) -> str:
    """Pin the face walk for one render. Latin is the default so a
    caller that never stamps ``font_policy`` stays on today's walk."""
    global _ACTIVE_FONT_POLICY
    raw = ""
    if isinstance(layout, dict):
        raw = str(layout.get("font_policy") or "").strip()
    _ACTIVE_FONT_POLICY = raw or "latin_arial"
    return _ACTIVE_FONT_POLICY


def _credits_script_font_paths(fd: str, policy: str) -> list:
    """Faces that can actually paint the row's script: the one the pack ships
    (``_otr_script_fonts``) FIRST, then the OS's own for an install missing it.
    Tried BEFORE the English monospace list so Hindi / CJK titles do not tofu,
    and AFTER ``OTR_CREDITS_FONT`` so the operator override still wins.

    SHIPPED FIRST ON EVERY OS (2026-11-20). The caption and title styles now
    name the shipped face everywhere (``_otr_captions._script_family``), so the
    title card is measured, and the credits drawn, in the same file the burn
    hands libass. The shipped Devanagari face is a merge with Noto Sans Latin,
    so a credits line mixing a Hindi heading with names stays whole."""
    os_faces = _os_script_font_paths(fd, policy)
    try:
        from . import _otr_script_fonts as _SF
    except ImportError:  # pragma: no cover -- flat/standalone load
        import _otr_script_fonts as _SF  # type: ignore
    shipped = _SF.bundled_path(policy)
    if not shipped:
        return os_faces
    return [shipped] + os_faces


def _shipped_latin_mono() -> "str | None":
    """The pack's DejaVu Sans Mono (``_otr_script_fonts.LATIN``), or None."""
    try:
        from . import _otr_script_fonts as _SF
    except ImportError:  # pragma: no cover -- flat/standalone load
        import _otr_script_fonts as _SF  # type: ignore
    return _SF.bundled_path("latin_mono")


def _os_script_font_paths(fd: str, policy: str) -> list:
    """The operating systems' own faces for the row's script, in order."""
    if policy == "devanagari":
        return [
            # Windows 10/11 ship Nirmala UI as a COLLECTION (Nirmala.ttc,
            # index 0 = Regular); the .ttf spellings are older installs.
            # Measured 2026-09-18: without the .ttc the walk missed the
            # face and the hero measured in Consolas while ASS burned
            # Nirmala UI.
            os.path.join(fd, "Nirmala.ttc"),
            os.path.join(fd, "nirmala.ttc"),
            os.path.join(fd, "NirmalaUI.ttc"),
            os.path.join(fd, "Nirmala.ttf"),
            os.path.join(fd, "nirmala.ttf"),
            os.path.join(fd, "NirmalaUI.ttf"),
            os.path.join(fd, "mangal.ttf"),
            "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
        ]
    if policy == "cjk":
        return [
            os.path.join(fd, "msyh.ttc"),
            os.path.join(fd, "msyhl.ttc"),
            os.path.join(fd, "msyhbd.ttc"),
            os.path.join(fd, "simhei.ttf"),
            os.path.join(fd, "simsun.ttc"),
            os.path.join(fd, "YuGothM.ttc"),
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ]
    return []


def _load_font(pt: int):
    """Resolve a truetype at ``pt`` via absolute font paths (bare
    names do not resolve reliably). Cached. Latin keeps the historical
    monospace walk so an English card is byte-identical.

    DEGRADES rather than raising when nothing resolves (operator ruling
    2026-09-11): *"don't assume people have fonts installed. I'm open to some
    bad formatting as long as it doesn't crash."*

    This is deliberate: the operator's standing rule is that a leg which does
    not reach ``otr/obs/`` did not pass, and today's bar is "as long as it
    doesn't crash when it's not supposed to". On a machine with no matching
    font, raising would kill a FULLY RENDERED episode at the credits -- the
    script, cast, voices, audio master and every clip already paid for -- rather
    than publishing it with an ugly title card. An ugly card ships; a
    CreditsDataError ships nothing.

    The fallback is PIL's built-in bitmap font. It ignores ``pt``, so the hero
    line will be small and the layout will look wrong. That is the accepted
    cost, and it is logged at WARNING with the remedy so the operator can fix
    the box rather than discover it silently.
    """
    from PIL import ImageFont
    policy = str(_ACTIVE_FONT_POLICY or "latin_arial").strip() or "latin_arial"
    size = int(pt)
    key = (size, policy)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    fd = os.path.join(otr_env.get("WINDIR", r"C:\Windows"), "Fonts")
    # OTR_CREDITS_FONT (2026-09-01 ship audit, hardcoded-paths-01): an explicit
    # path wins outright. It is tried FIRST and only when set, so a box that
    # never sets it resolves exactly as before. The macOS candidates sit AFTER
    # the Windows and Linux ones for the same reason: unreachable on the boxes
    # that already resolve, and the difference between a credits tail and a
    # CreditsDataError on Apple Silicon, which ships no DejaVu and no consola.
    explicit = otr_env.get("OTR_CREDITS_FONT", "").strip()
    candidates = (
        ([explicit] if explicit else [])
        + _credits_script_font_paths(fd, policy)
        + [
            os.path.join(fd, "JetBrainsMono-Bold.ttf"),
            os.path.join(fd, "consola.ttf"),
            os.path.join(fd, "cour.ttf"),
            os.path.join(fd, "lucon.ttf"),
            "JetBrainsMono-Bold.ttf", "consola.ttf", "cour.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "DejaVuSansMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Monaco.ttf",
            "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
            "/Library/Fonts/Courier New Bold.ttf",
        ]
        # LAST: the pack's own DejaVu Sans Mono. Comfy Cloud's image carries no
        # fonts at all (2026-10-31) and its credits drew in the bitmap face,
        # squashed, the third column off the frame; every box with a face of
        # its own resolves above and never reaches this.
        + [p for p in [_shipped_latin_mono()] if p]
    )
    for path in candidates:
        try:
            f = ImageFont.truetype(path, size)
            _FONT_CACHE[key] = f
            return f
        except Exception:  # noqa: BLE001
            continue
    # NOTHING RESOLVED -- publish an ugly card rather than no episode.
    log.warning(
        "[OTR_CreditsRoll] no monospace truetype font resolved on this machine; "
        "falling back to PIL's bitmap font. The credits will be SMALL and the "
        "layout will look wrong -- the episode still publishes. Set "
        "OTR_CREDITS_FONT to the absolute path of any monospace .ttf/.ttc to "
        "fix the look%s",
        (f" (OTR_CREDITS_FONT={explicit!r} did not load)" if explicit else ""))
    fallback = ImageFont.load_default()
    _FONT_CACHE[key] = fallback
    return fallback


def _fw(draw, s, font) -> int:
    try:
        return int(draw.textlength(s, font=font))
    except Exception:  # noqa: BLE001
        return len(s) * font.size


def _fit_text(d, s, font, max_w):
    """Trim ``s`` to ``max_w`` pixels, ending in a visible "...".

    HOISTED module-level 2026-08-03 (QA): the meta strip gained a source_bank
    prefix and, measured with the real font, overflowed its column at three
    shipped canvases (720p was -22px on media_archive + shakespeare_stage_
    realism; 832x480 and 2160p worst pairs also spilled). The same binary
    search `_draw_models` already used now serves both sites -- a cut is
    always MARKED, because a value silently shortened to fit reads as the
    whole value.
    """
    if max_w <= 0:
        return ""
    if _fw(d, s, font) <= max_w:
        return s
    lo, hi = 0, len(s)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _fw(d, s[:mid] + "...", font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return (s[:lo] + "...") if _fw(d, "...", font) <= max_w else ""


def _fh(font) -> int:
    return int(font.size * 1.28)


def _sc(pt: int, h: int) -> int:
    return max(8, int(round(pt * h / _REF_H)))


def _rgba(rgb, a=255):
    return (rgb[0], rgb[1], rgb[2], a)


def _wrap(draw, text, font, max_w, *, split_words=True):
    """Greedy wrap to ``max_w`` pixels. Lines break at spaces; Chinese and
    Japanese, written without them, also break between characters (the caption
    kinsoku rules); a single word wider than the column breaks between glyph
    clusters instead of running off the frame, unless ``split_words`` is off
    (a caller that ellipsizes an over-wide token itself)."""
    lines, cur = [], ""
    for wd in text.split():
        t = (cur + " " + wd).strip()
        if _fw(draw, t, font) <= max_w or (not split_words and not cur):
            cur = t
            continue
        if not split_words:
            lines.append(cur)
            cur = wd
            continue
        if any(_CAP._is_wide(ch) for ch in wd):
            units, joiner = _CAP.cjk_break_units(wd), " "
        else:
            if cur:
                lines.append(cur)
                cur = ""
            if _fw(draw, wd, font) <= max_w:
                cur = wd
                continue
            units, joiner = [wd], ""
        for unit in units:
            t = cur + joiner + unit if cur else unit
            joiner = ""
            if _fw(draw, t, font) <= max_w:
                cur = t
                continue
            if cur:
                lines.append(cur)
                cur = ""
            if _fw(draw, unit, font) <= max_w:
                cur = unit
                continue
            for cluster in _CAP._grapheme_clusters(unit):
                if cur and _fw(draw, cur + cluster, font) > max_w:
                    lines.append(cur)
                    cur = ""
                cur += cluster
    if cur:
        lines.append(cur)
    return lines or [""]


def _autoshrink_pt(draw, text, max_w, hi, lo, mkfont):
    pt = hi
    while pt > lo and _fw(draw, text, mkfont(pt)) > max_w:
        pt -= 2
    return max(lo, pt)


def _hero_clusters(text):
    """Keep base/mark and joined glyph sequences intact when breaking a token."""
    import unicodedata
    cluster = ""
    for char in text:
        modifier = "\U0001f3fb" <= char <= "\U0001f3ff"
        flag_pair = (len(cluster) == 1 and "\U0001f1e6" <= cluster <= "\U0001f1ff"
                     and "\U0001f1e6" <= char <= "\U0001f1ff")
        if cluster and (unicodedata.category(char).startswith("M")
                        or modifier or flag_pair
                        or char == "\u200d" or cluster.endswith("\u200d")):
            cluster += char
        else:
            if cluster:
                yield cluster
            cluster = char
    if cluster:
        yield cluster


def _hero_lines(draw, text, font, max_w):
    """Wrap the complete title using drawn bounds, including font overhang."""
    def fits(value):
        left, _, right, _ = draw.textbbox((0, 0), value, font=font)
        return max(0, right) - min(0, left) <= max_w

    if fits(text):
        return [text]
    lines, current = [], ""
    for word in text.split():
        candidate = current + " " + word if current else word
        if fits(candidate):
            current = candidate
            continue
        if current:
            lines.append(current)
            current = ""
        # A word can be wider than the column by itself. Break between glyph
        # clusters, without losing letters or emitting an ellipsis.
        for cluster in _hero_clusters(word):
            if current and not fits(current + cluster):
                lines.append(current)
                current = ""
            current += cluster
        # An indivisible glyph always advances the loop, even on a canvas too
        # narrow to display it at the existing legibility floor.
    if current:
        lines.append(current)
    return lines or [""]


def _draw_grid(draw, x, y, header, rows, h, *, label_w=None, gaps=1.0):
    """Bracket header + dim-label/bright-value rows. Returns new y."""
    from PIL import ImageFont  # noqa: F401

    def _gap(pt):
        """Spacing only -- see _flow_col1._gap. Type stays on `_sc`."""
        return max(1, int(_sc(pt, h) * gaps))

    fh = _load_font(_sc(_PT_H2, h))
    draw.text((x, y), header, fill=_rgba(_TEAL), font=fh)
    y += _fh(fh) + _gap(6)
    fg = _load_font(_sc(_PT_GRID, h))
    lw = label_w if label_w is not None else _sc(96, h)
    for label, value in rows:
        draw.text((x, y), label, fill=_rgba(_GREEN, _A_LABEL), font=fg)
        value = str(value)
        col_w = _COL_W_FOR(x, h)
        value_x, width, font = x + lw, col_w - lw, fg
        long_words = [
            word for word in value.split()
            if not any(_CAP._is_wide(ch) for ch in word)
            and _fw(draw, word, fg) > width]
        if long_words:
            # A long model id stays in one piece inside the column: smaller
            # beside its label if that is enough, which costs the column no
            # height, else on the next line across the whole column.
            longest = max(long_words, key=lambda word: _fw(draw, word, fg))

            def _shrunk(room):
                return _load_font(_autoshrink_pt(
                    draw, longest, room, _sc(_PT_GRID, h),
                    _sc(_PT_GRID_MIN, h), _load_font))

            font = _shrunk(width)
            if _fw(draw, longest, font) > width:
                y += _fh(fg)
                value_x, width, font = x, col_w, _shrunk(col_w)
        lines = _wrap(draw, value, font, width)
        for i, ln in enumerate(lines):
            draw.text((value_x, y + i * _fh(font)), ln, fill=_rgba(_BRIGHT),
                      font=font)
        y += _fh(font) * len(lines) + _gap(4)
    return y + _gap(14)


def _COL_W_FOR(x, h):
    sx = h / _REF_H
    if x < _RULE1_X * sx:
        return int(_COL1_W * sx)
    if x < _RULE2_X * sx:
        return int(_COL2_W * sx)
    return int(_COL3_W * sx)


def render_static_base(layout: dict, w: int, h: int):
    """The full static console frame (bg + neon + cols 1-2 + footers +
    scanlines). Column 3 is left as background; the scroll canvas overlays it.
    Returns a PIL RGBA image (w x h)."""
    from PIL import Image, ImageDraw, ImageFilter
    _use_credits_font_policy(layout)
    sx = h / _REF_H

    # --- radial background ---
    base = _radial_bg(w, h)

    # --- neon accent bar ---
    bar = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bar)
    bx, bw = int(1832 * sx), int(30 * sx)
    by, bh = int(54 * sx), int(520 * sx)
    for i in range(bh):
        t = i / max(1, bh - 1)
        col = _neon_lerp(t)
        bd.line([(bx, by + i), (bx + bw, by + i)], fill=col + (200,))
    bar = bar.filter(ImageFilter.GaussianBlur(int(26 * sx)))
    base = Image.alpha_composite(base, Image.blend(
        Image.new("RGBA", (w, h), (0, 0, 0, 0)), bar, 0.5))

    # --- text layer (cols 1-2 + footers) ---
    txt = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = _draw_on(txt)

    x1, top = int(_COL1_X * sx), int(_MARGIN_TOP * sx)
    # The return is deliberately unused: col1 measures itself and REPORTS its
    # own overflow (warning when it abridges, error when even that is not
    # enough), so a second check here would only duplicate the log one frame
    # further from the measurement.
    _draw_col1(d, x1, top, layout, w, h)
    # col1 footer (bottom)
    ff = _load_font(_sc(_PT_FOOTER, h))
    d.text((x1, h - int(56 * sx)), layout["footer_l"] % (), fill=_rgba(_TEAL, 200),
           font=ff)

    x2 = int(_COL2_X * sx)
    _draw_col2(d, x2, top, layout, w, h)
    d.text((x2, h - int(56 * sx)), layout["footer_c"], fill=_rgba(_GREEN, _A_FOOTER),
           font=ff)

    # column rules
    for rx in (_RULE1_X, _RULE2_X):
        d.line([(int(rx * sx), top), (int(rx * sx), h - int(40 * sx))],
               fill=_rgba(_GREEN, _A_RULE), width=1)

    base = _compose_glow(base, txt)
    base = _scanlines(base)
    return base


def _draw_col1(d, x, top, layout, w, h):
    """Column 1, with the recipe notes sized to what the column can AFFORD.

    Col1 flows its blocks downward and has no backstop -- whatever it draws
    past ``h - 56*sx`` lands in the footer band or off the canvas entirely,
    and PIL clips it silently. The per-engine recipe note (2026-07-28) is the
    only OPTIONAL content here, so it is measured first: draw the whole column
    onto a scratch canvas at the largest note allowance, and step down until
    the column ends above the footer. At 1280x720 -- the size this repo's own
    render tests use -- the full-length allowance overruns by 27px, which is
    exactly the regression this pass exists to not ship.

    THE LADDER (policy ruled 2026-07-28; do not re-litigate it, extend it).
    The card is a VIEW of the durable ledger, not the ledger. A record may
    never elide; a view may elide WITH NOTICE. So the column gives up, in this
    order, the cheapest honest thing first:

      1. the OPTIONAL recipe note, spent down 2 -> 0. Unmarked, because a
         gloss's absence asserts nothing.
      2. INTER-BLOCK WHITESPACE, tightened to 1/2 then 1/4. Unmarked, because
         whitespace is not a claim. Type is NEVER shrunk past `_sc`: a receipt
         in unreadable type is a receipt-shaped object claiming credit for a
         disclosure that never happened, and that is a worse lie than a
         missing row -- it performs disclosure while delivering texture.
      3. LEDGER ROWS, dropped by the declared priority below and MARKED on the
         card. Fine print goes before marquee; the reproducibility stamps
         (SEED, COMMIT) are never dropped.

    It NEVER RAISES. This node is step 21 of 22 -- everything here fails after
    the whole episode has rendered -- and `54b3626b` already settled that a
    terminal node is the sanity ceiling, not the correctness guard. Missing
    TRUTH is still structural and still raises `CreditsDataError`; insufficient
    GLASS is presentational and degrades with marks. Do not soften that guard
    on the strength of this one.

    Why the whitespace rung exists at all: the canonical workflow renders
    832x480 and the ltx_8gb tier 512x288, and `roll()` sizes the card from the
    FINISHED VIDEO -- so this is the shipped path, not a latent one. At 832x480
    the shortfall is a couple of pixels, and dropping a row to buy them would
    net nothing once the cut marker takes a row back. Whitespace pays for that
    case without spending any information at all."""
    floor_y = h - int(56 * (h / _REF_H))
    for allowance in range(_NOTE_LINES_MAX, -1, -1):
        for gaps in _GAP_TIERS:
            if _flow_col1(_scratch_draw(w, h), x, top, layout, w, h,
                          allowance, gaps=gaps) <= floor_y:
                return _flow_col1(d, x, top, layout, w, h, allowance,
                                  gaps=gaps)
    return _draw_col1_abridged(d, x, top, layout, w, h, floor_y)


#: Inter-block whitespace multipliers, tried in order. Whitespace only -- no
#: font size is ever touched by this ladder.
_GAP_TIERS = (1.0, 0.5, 0.25)

#: The order ledger rows are given up in, by label. FINE PRINT FIRST: a frame
#: budget and a VRAM peak are telemetry, a revision pair is a footnote. SEED
#: and COMMIT are the reproducibility stamps and are deliberately ABSENT from
#: this tuple -- they are never dropped, because they are the two rows that
#: make the episode findable again.
_LEDGER_DROP_ORDER = ("FRAMES:", "VRAM:", "REV:")

#: What an abridged ledger says about itself. The mark has to be legible at
#: the size that FORCED the cut -- a cut marked in type too small to read is
#: not marked -- so the disclosure rides the grid HEADER, and the tail row
#: carries the detail.
_ABRIDGED_HEADER = "[ PRODUCTION LEDGER -- ABRIDGED ]"
_ABRIDGED_TAIL = ("+%d CUT", "FOR SPACE -- FULL LEDGER ON FILE")

#: How the abridged mark is grafted onto the row's own ledger header. Bracket
#: form, so a language whose header is `[ LIBRO DE PRODUCCIÓN ]` becomes
#: `[ LIBRO DE PRODUCCIÓN -- ABRIDGED ]` rather than losing its own words.
_ABRIDGED_SUFFIX = " -- ABRIDGED"


def _abridged_header(layout) -> str:
    """The episode language's ledger header, marked as abridged."""
    header = (layout.get("chrome") or {}).get("production_ledger_header", "")
    if not header:
        return _ABRIDGED_HEADER
    if header.endswith(" ]"):
        return header[:-2] + _ABRIDGED_SUFFIX + " ]"
    return header + _ABRIDGED_SUFFIX


def _abridge(layout, dropped):
    """A COPY of ``layout`` with ``dropped`` ledger labels removed and the cut
    declared on the card. Never mutates the caller's layout."""
    out = dict(layout)
    col1 = []
    for kind, block in layout["col1"]:
        if kind != "grid" or not dropped:
            col1.append((kind, block))
            continue
        rows = [r for r in block["rows"] if r[0] not in dropped]
        rows.append((_ABRIDGED_TAIL[0] % len(dropped), _ABRIDGED_TAIL[1]))
        # THE ABRIDGED MARK KEEPS THE EPISODE'S LANGUAGE. The space ladder is
        # the one path that REPLACES a header it did not author, so an English
        # constant here would put an English ledger heading on a native card
        # precisely on the crowded renders nobody screenshots.
        col1.append((kind, {"header": _abridged_header(layout), "rows": rows}))
    out["col1"] = col1
    return out


def _draw_col1_abridged(d, x, top, layout, w, h, floor_y):
    """The last rung: give up ledger ROWS, and say so on the card.

    Measured WITH the marker included, because the tail row costs a row back
    -- dropping one row to buy two pixels nets nothing, and a ladder that did
    not account for its own mark would report a fit it does not have."""
    dropped = []
    for label in _LEDGER_DROP_ORDER:
        dropped.append(label)
        trimmed = _abridge(layout, dropped)
        if _flow_col1(_scratch_draw(w, h), x, top, trimmed, w, h, 0,
                      gaps=_GAP_TIERS[-1]) <= floor_y:
            log.warning(
                "[CreditsRoll] col1 ABRIDGED at %dx%d: dropped %s to clear the "
                "footer. The cut is marked on the card; the durable ledger "
                "keeps every row -- nothing left the record.",
                w, h, ", ".join(r.rstrip(":") for r in dropped))
            return _flow_col1(d, x, top, trimmed, w, h, 0,
                              gaps=_GAP_TIERS[-1])
    # Every rung spent and it still does not fit. Draw it -- this node runs
    # after the whole episode has rendered and refusing would destroy it -- but
    # NEVER silently: an unmeasured draw is the actual defect this file is a
    # response to, and PIL clips without a word.
    trimmed = _abridge(layout, list(_LEDGER_DROP_ORDER))
    y = _flow_col1(d, x, top, trimmed, w, h, 0, gaps=_GAP_TIERS[-1])
    log.error(
        "[CreditsRoll] col1 OVERFLOWS its footer by %dpx at %dx%d even with "
        "every ledger row this policy may drop already dropped. The card is "
        "drawn anyway (a terminal node never destroys a finished episode) and "
        "PIL will clip the tail. This canvas is too small for the card as "
        "designed -- it needs a small-canvas variant, not more ladder.",
        y - floor_y, w, h)
    return y


def _scratch_draw(w, h):
    """A throwaway ImageDraw for MEASUREMENT passes. Real fonts and real
    textlength, nothing kept."""
    from PIL import Image
    return _draw_on(Image.new("RGBA", (max(1, w), max(1, h)), (0, 0, 0, 0)))


def _flow_col1(d, x, top, layout, w, h, note_lines, gaps=1.0):
    sx = h / _REF_H

    def _gap(pt):
        """A SPACING step, scaled by the whitespace tier. Never used for a
        font size -- `_sc` alone owns type, so no tier can push text below
        the legibility floor."""
        return max(1, int(_sc(pt, h) * gaps))

    y = top
    # Preserve the old short-title size, then wrap at the same legibility floor.
    # The measurement and paint passes both use this exact glyph layout.
    hero = layout["hero"]
    hero_width = int(_COL1_W * sx)
    hero_pt = _autoshrink_pt(d, hero, hero_width,
                             _sc(_PT_HERO_MAX, h), _sc(_PT_HERO_MIN, h),
                             lambda p: _load_font(p))
    fh = _load_font(hero_pt)
    while hero_pt > _sc(_PT_HERO_MIN, h):
        left, _, right, _ = d.textbbox((0, 0), hero, font=fh)
        if max(0, right) - min(0, left) <= hero_width:
            break
        hero_pt = max(_sc(_PT_HERO_MIN, h), hero_pt - 2)
        fh = _load_font(hero_pt)
    for line in _hero_lines(d, hero, fh, hero_width):
        left, top_ink, right, bottom = d.textbbox((0, 0), line, font=fh)
        # Positive bearings already fit and keep their original position.
        draw_y = y - min(0, top_ink)
        d.text((x - min(0, left), draw_y), line, fill=_rgba(_TEAL), font=fh)
        y = max(y + _fh(fh), draw_y + bottom)
    # subtitle "SIGNAL LOST" at 50%
    fs = _load_font(max(8, hero_pt // 2))
    d.text((x, y), layout["subtitle"], fill=_rgba(_TEAL), font=fs)
    ft = _load_font(_sc(_PT_TAG, h))
    d.text((x + _fw(d, layout["subtitle"], fs) + _sc(16, h),
            y + (_fh(fs) - _fh(ft))), layout["subtitle_tag"],
           fill=_rgba(_GREEN, _A_TAG), font=ft)
    y += _fh(fs) + _gap(6)
    lang_header = str(layout.get("language_header") or "").strip()
    if lang_header:
        flh = _load_font(_sc(_PT_TAG, h))
        d.text((x, y), lang_header, fill=_rgba(_GREEN, _A_TAG), font=flh)
        y += _fh(flh) + _gap(6)
    ffine = _load_font(_sc(_PT_FOOTER, h))
    # Clamped: bank + style + resolution + date can exceed the column on the
    # narrow shipped canvases (QA-measured overflow at 720p/480p worst pairs).
    d.text((x, y), _fit_text(d, layout["meta_strip"], ffine, int(_COL1_W * sx)),
           fill=_rgba(_BRIGHT, 150), font=ffine)
    y += _fh(ffine) + _gap(24)

    for kind, block in layout["col1"]:
        if kind == "models":
            y = _draw_models(d, x, y, block, w, h, note_lines=note_lines,
                             gaps=gaps)
        elif kind == "grid":
            y = _draw_grid(d, x, y, block["header"], block["rows"], h,
                           gaps=gaps)
    return y


# How many wrapped lines a per-engine recipe note may occupy at most. The
# column's own measurement pass (_draw_col1) spends DOWN from here; two lines
# holds a full LANE 2 receipt with its departure list at 1080.
_NOTE_LINES_MAX = 2


def _draw_models(d, x, y, m, w, h, note_lines=_NOTE_LINES_MAX, gaps=1.0):
    sx = h / _REF_H

    def _gap(pt):
        """Spacing only -- see _flow_col1._gap. Type stays on `_sc`."""
        return max(1, int(_sc(pt, h) * gaps))

    fh1 = _load_font(_sc(_PT_H1, h))
    d.text((x, y), m["header"], fill=_rgba(_TEAL), font=fh1)
    y += _fh(fh1)
    ftag = _load_font(_sc(_PT_TAG, h))
    d.text((x, y), m["tag"], fill=_rgba(_GREEN, _A_TAG), font=ftag)
    y += _fh(ftag) + _gap(14)
    fsub = _load_font(_sc(_PT_SUBHEAD, h))
    fbody = _load_font(_sc(_PT_BODY, h))
    fmicro = _load_font(_sc(_PT_MICRO, h))
    colw = int(_COL1_W * sx)

    gap = _gap(12)

    def _fit(s, font, max_w):
        """Delegates to the module-level :func:`_fit_text` (hoisted 2026-08-03
        so the meta strip shares the same marked-cut clamp)."""
        return _fit_text(d, s, font, max_w)

    def _row(label, value, suffix=""):
        d.text((x, cur_y[0]), label, fill=_rgba(_GREEN, _A_LABEL), font=fbody)
        # CLAMP (2026-07-28, the LANE 2 fan-out rider). This right-aligned block
        # must not start at ``x + colw - width`` unbounded: a value wider than
        # the column would begin LEFT of the label and draw straight over it --
        # and a LANE 2 recipe receipt is ~90 characters against a layout sized
        # for short engine ids. The annotation gives way first: an engine id
        # that cannot be read is worse than a missing family suffix.
        avail = colw - _fw(d, label, fbody) - gap
        if _fw(d, value + (("  " + suffix) if suffix else ""), fbody) > avail:
            if suffix:
                suffix = _fit(suffix, fbody,
                              avail - _fw(d, value + "  ", fbody))
            if not suffix:
                value = _fit(value, fbody, avail)
        vx = x + colw - _fw(d, value + (("  " + suffix) if suffix else ""), fbody)
        d.text((vx, cur_y[0]), value, fill=_rgba(_BRIGHT), font=fbody)
        if suffix:
            d.text((vx + _fw(d, value + "  ", fbody), cur_y[0] + _sc(3, h)),
                   suffix, fill=_rgba(_GREEN, _A_MICRO), font=fmicro)
        cur_y[0] += _fh(fbody) + _sc(3, h)

    def _micro_note(text, max_lines=note_lines):
        """A wrapped continuation note under a row, in micro type.

        The recipe receipt does NOT go in ``_row``'s suffix slot: it is ~90
        characters since LANE 2, so the clamp above would cut it to nothing
        and the row would say less than saying nothing. It gets its own
        indented lines, wrapped to the column.

        ``max_lines`` comes from the COLUMN, which measured what it can afford
        (see _draw_col1) -- col1 flows downward with no backstop, and a fixed
        two-line allowance overruns the footer at 720p. Overflow is folded into
        the last line and ellipsized rather than dropped, because a silently
        truncated recipe reads as the whole recipe; at an allowance of zero the
        note is absent entirely, which is honest -- there is no room for it."""
        if not text or max_lines <= 0:
            return
        ix = x + _sc(10, h)
        room = colw - (ix - x)
        lines = _wrap(d, text, fmicro, room, split_words=False)
        if not lines:
            return
        shown = lines[:max_lines]
        if len(lines) > max_lines:
            shown[-1] = " ".join(lines[max_lines - 1:])
        # EVERY line goes through the clamp, not just the folded one: _wrap
        # splits on whitespace and cannot break a single long token, and a
        # departure list like
        # RECIPE_LTX8_I2V_v2+prequalification[tiled_vae=off,t5_device=cpu]
        # is exactly that -- one token wider than the column, which _wrap
        # returns intact and which would otherwise draw straight off the edge.
        shown = [_fit(ln, fmicro, room) for ln in shown]
        for ln in shown:
            if not ln:
                continue
            d.text((ix, cur_y[0]), ln, fill=_rgba(_GREEN, _A_MICRO),
                   font=fmicro)
            cur_y[0] += _fh(fmicro)
        # No trailing pad. _sc() floors at 8 because it scales FONT sizes, so
        # a nominal "2px" gap would silently be 8px at EVERY canvas height --
        # 24px of invisible drift across three video rows, spent out of the
        # same budget the note itself is competing for. The micro line advance
        # already separates the note from the row below it.

    cur_y = [y]
    # IMAGE
    d.text((x, cur_y[0]), "IMAGE", fill=_rgba(_SUB), font=fsub)
    if m.get("img_rev") is not None:
        d.text((x + _fw(d, "IMAGE  ", fsub), cur_y[0] + _sc(3, h)),
               "REV %s" % m["img_rev"], fill=_rgba(_GREEN, _A_MICRO), font=fmicro)
    cur_y[0] += _fh(fsub) + _sc(4, h)
    for role, val in (m["image_rows"] or [("stills", "(none)")]):
        _row(role, val)
    cur_y[0] += _sc(8, h)
    # VIDEO
    d.text((x, cur_y[0]), "VIDEO", fill=_rgba(_SUB), font=fsub)
    d.text((x + _fw(d, "VIDEO  ", fsub), cur_y[0] + _sc(3, h)),
           "%d RENDER ROLES" % len(m["video_rows"]),
           fill=_rgba(_GREEN, _A_MICRO), font=fmicro)
    cur_y[0] += _fh(fsub) + _sc(4, h)
    # The recipe receipt finally reaches the CARD (2026-07-28). It has been
    # written into ``video_suffix`` since the S-E5 stamp and read by nobody --
    # one write, zero readers -- so the ledger knew what rendered each beat and
    # the credits sheet did not. It draws UNDER its engine row rather than
    # beside it; see _micro_note for why the suffix slot cannot hold it.
    suffixes = m.get("video_suffix") or {}
    for role, eng, fam in m["video_rows"]:
        _row(role, eng, ("· " + fam) if fam else "")
        _micro_note(suffixes.get(eng) or "")
    cur_y[0] += _sc(8, h)
    # MUSIC
    d.text((x, cur_y[0]), "MUSIC", fill=_rgba(_SUB), font=fsub)
    cur_y[0] += _fh(fsub) + _sc(4, h)
    _row("theme", m["music"], "· closing cue looped")
    return cur_y[0] + _sc(16, h)


def _draw_col2(d, x, top, layout, w, h):
    sx = h / _REF_H
    col2 = layout["col2"]
    y = top
    fh1 = _load_font(_sc(_PT_H1, h))
    # The episode language's own header, carried on the layout by
    # `build_credits_layout`. The English default keeps every legacy layout
    # dict -- including the ones in the credits self-tests -- rendering exactly
    # as it did.
    d.text((x, y), (layout.get("chrome") or {}).get(
        "cast_voices_header", "CAST & VOICES"),
        fill=_rgba(_TEAL), font=fh1)
    y += _fh(fh1)
    ftag = _load_font(_sc(_PT_TAG, h))
    d.text((x, y), _fit_text(d, "DELIVERED VOICE · PERSISTENT", ftag,
                             int(_COL2_W * sx)),
           fill=_rgba(_GREEN, _A_TAG), font=ftag)
    y += _fh(ftag) + _sc(18, h)
    # This column never scrolls, so the voice notes get as many lines as leave
    # room for the writer grid above the footer.
    floor_y = h - _sc(72, h)
    # -1 is the last resort for a large cast or a tiny canvas: one line each.
    # A canvas still too small after that (512x288 pads every gap to 8px) gives
    # up the whitespace too, as column 1 does, and never any type.
    rungs = [(n, 1.0) for n in range(_SIG_LINES_MAX, -2, -1)]
    rungs += [(-1, gaps) for gaps in _GAP_TIERS[1:]]
    for sig_lines, gaps in rungs:
        scratch = _scratch_draw(w, h)
        cast_end = _draw_cast_rows(scratch, x, y, col2["cast_rows"], h,
                                   sig_lines, gaps=gaps)
        end = _draw_writer_block(scratch, x, cast_end, layout, h, gaps=gaps)
        if end <= floor_y:
            break
    else:
        log.warning(
            "[CreditsRoll] col2 runs %dpx past its footer at %dx%d with %d cast "
            "rows", end - floor_y, w, h, len(col2["cast_rows"]))
    y = _draw_cast_rows(d, x, y, col2["cast_rows"], h, sig_lines, gaps=gaps)
    return _draw_writer_block(d, x, y, layout, h, gaps=gaps)


def _clip_lines(d, text, font, max_w, limit):
    """At most ``limit`` wrapped lines; a cut is marked with "..."."""
    if limit < 1:
        return []
    lines = _wrap(d, text, font, max_w)
    if len(lines) <= limit:
        return lines
    kept = list(_CAP._grapheme_clusters(lines[limit - 1]))
    while kept and _fw(d, "".join(kept) + "...", font) > max_w:
        kept.pop()
    return lines[:limit - 1] + ["".join(kept) + "..."]


def _draw_cast_rows(d, x, y, cast_rows, h, sig_lines, gaps=1.0):
    col_w = int(_COL2_W * h / _REF_H)
    fname = _load_font(_sc(_PT_NAME, h))
    fline = _load_font(_sc(_PT_SPEAKER, h))
    for c in cast_rows:
        if sig_lines < 0:
            d.text((x, y), _fit_text(d, "%s · %s" % (c["name"], c["line"]),
                                     fline, col_w),
                   fill=_rgba(_BRIGHT), font=fline)
            y += _fh(fline)
            continue
        for ln in _clip_lines(d, c["name"], fname, col_w, 2):
            d.text((x, y), ln, fill=_rgba(_BRIGHT), font=fname)
            y += _fh(fname)
        sig = ('"%s"' % c["sig"]) if c["sig"] else ""
        one_line = c["line"] + (("  " + sig) if sig else "")
        if _fw(d, one_line, fline) <= col_w:
            rows = [one_line]
        else:
            rows = _clip_lines(d, c["line"], fline, col_w, 2)
            if sig:
                rows += _clip_lines(d, sig, fline, col_w, sig_lines)
        for ln in rows:
            d.text((x, y), ln, fill=_rgba(_GREEN, 150), font=fline)
            y += _fh(fline)
        y += max(1, int(_sc(14, h) * gaps))
    return y


def _draw_writer_block(d, x, y, layout, h, gaps=1.0):
    sx = h / _REF_H
    col2 = layout["col2"]
    y += max(1, int(_sc(12, h) * gaps))
    d.line([(x, y), (x + int(_COL2_W * sx), y)], fill=_rgba(_GREEN, 40), width=1)
    y += max(1, int(_sc(18, h) * gaps))
    y = _draw_grid(
        d, x, y,
        (layout.get("chrome") or {}).get(
            "writer_llm_header", "[ WRITER / LLM CONFIG ]"),
        col2["writer_grid"], h, label_w=_sc(150, h), gaps=gaps)
    return y


def render_scroll_canvas(flow: list, col_w: int, h: int):
    """The tall col-3 content strip (STORY SPINE -> full transcript -> intercept
    -> diagnostic). Returns a PIL RGBA image (col_w x content_h)."""
    from PIL import Image
    # measure by drawing to a throwaway, then render for real
    tmp = Image.new("RGBA", (col_w, 8), (0, 0, 0, 0))
    md = _draw_on(tmp)
    total = _scroll_height(md, flow, col_w, h)
    img = Image.new("RGBA", (col_w, max(total, 8)), (0, 0, 0, 0))
    d = _draw_on(img)
    _scroll_draw(d, flow, col_w, h)
    return _compose_glow(Image.new("RGBA", img.size, (0, 0, 0, 0)), img)


def _scroll_render_ops(d, flow, col_w, h, *, measure):
    """Shared walk; when measure=True only advances y (draw is a no-op)."""
    sx = h / _REF_H
    y = 0
    fh1 = _load_font(_sc(_PT_H1, h))
    ftag = _load_font(_sc(_PT_TAG, h))
    fspk = _load_font(_sc(_PT_SPEAKER, h))
    fbody = _load_font(_sc(_PT_BODY, h))
    fgrid = _load_font(_sc(_PT_GRID, h))
    ffoot = _load_font(_sc(_PT_FOOTER, h))

    def T(x, yy, s, font, fill):
        if not measure:
            d.text((x, yy), s, fill=fill, font=font)

    for kind, block in flow:
        if kind in ("system", "spine"):
            # bracket header + dim-label / bright-value grid (SYSTEM leads the
            # scroll; STORY SPINE follows -- same shape).
            # 120 not 110 (QA): "Atmosphere:" at 11 monospace chars measured
            # within a few px of the old 110 budget at 1080p.
            _lw = _sc(120, h) if kind == "spine" else _sc(72, h)
            T(0, y, block["header"], fh1, _rgba(_TEAL))
            y += _fh(fh1) + _sc(8, h)
            for label, val in block["rows"]:
                T(0, y, label, fgrid, _rgba(_GREEN, _A_LABEL))
                lines = _wrap(d, val, fgrid, col_w - _lw)
                for i, ln in enumerate(lines):
                    T(_lw, y + i * _fh(fgrid), ln, fgrid, _rgba(_BRIGHT))
                y += _fh(fgrid) * len(lines) + _sc(6, h)
            y += _sc(24, h)
        elif kind == "transcript":
            T(0, y, block["header"], fh1, _rgba(_TEAL))
            y += _fh(fh1)
            for tl in ([block["tag"]]
                       if _fw(d, block["tag"], ftag) <= col_w
                       else _wrap(d, block["tag"], ftag, col_w)):
                T(0, y, tl, ftag, _rgba(_GREEN, _A_TAG))
                y += _fh(ftag)
            y += _sc(18, h)
            for ln in block["lines"]:
                head = ln["speaker"] + (
                    "  [%s]" % ln["voice"] if ln["voice"] else "")
                for hl in ([head] if _fw(d, head, fspk) <= col_w
                           else _wrap(d, head, fspk, col_w)):
                    T(0, y, hl, fspk, _rgba(_TEAL))
                    y += _fh(fspk)
                y += _sc(2, h)
                for wl in _wrap(d, ln["text"], fbody, col_w):
                    T(0, y, wl, fbody, _rgba(_BRIGHT))
                    y += _fh(fbody)
                y += _sc(14, h)
            y += _sc(18, h)
        elif kind in ("intercept", "diagnostic"):
            for wl in _wrap(d, block["text"], ffoot, col_w):
                T(0, y, wl, ffoot, _rgba(_GREEN, _A_FOOTER))
                y += _fh(ffoot)
            y += _sc(16, h)
    return y


def _scroll_height(d, flow, col_w, h):
    return _scroll_render_ops(d, flow, col_w, h, measure=True)


def _scroll_draw(d, flow, col_w, h):
    _scroll_render_ops(d, flow, col_w, h, measure=False)


# --------------------------------------------------------------------------- #
# compositing primitives
# --------------------------------------------------------------------------- #
def _radial_bg(w, h):
    from PIL import Image
    import numpy as np
    sw, sh = 480, 270
    yy, xx = np.mgrid[0:sh, 0:sw].astype("float32")
    cx, cy = sw * 0.82, sh * 0.42
    r = np.sqrt(((xx - cx) / (sw * 1.2)) ** 2 + ((yy - cy) / (sh * 0.9)) ** 2)
    r = np.clip(r / 0.62, 0.0, 1.0)
    a, b, c = (np.array(_BG_A, "float32"), np.array(_BG_B, "float32"),
               np.array(_BG_C, "float32"))
    t1 = np.clip(r / 0.44, 0, 1)[..., None]
    mid = a * (1 - t1) + b * t1
    t2 = np.clip((r - 0.44) / 0.56, 0, 1)[..., None]
    out = mid * (1 - t2) + c * t2
    arr = np.dstack([out.astype("uint8"),
                     np.full((sh, sw, 1), 255, "uint8")])
    small = Image.fromarray(arr, "RGBA")
    return small.resize((w, h), Image.BILINEAR)


def _neon_lerp(t):
    stops = [(0.0, _NEON[0]), (0.38, _NEON[1]), (0.72, _NEON[2]), (1.0, _NEON[3])]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            f = (t - t0) / max(1e-6, t1 - t0)
            return tuple(int(c0[j] + (c1[j] - c0[j]) * f) for j in range(3))
    return _NEON[-1]


def _compose_glow(base, text_layer):
    from PIL import Image, ImageFilter
    glow = text_layer.filter(ImageFilter.GaussianBlur(6))
    out = Image.alpha_composite(base, Image.blend(
        Image.new("RGBA", base.size, (0, 0, 0, 0)), glow, 0.45))
    return Image.alpha_composite(out, text_layer)


def _scanlines(base):
    from PIL import Image, ImageDraw
    sl = Image.new("RGBA", base.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sl)
    for y in range(0, base.size[1], 4):
        sd.line([(0, y), (base.size[0], y)], fill=(0, 0, 0, 66))
    return Image.alpha_composite(base, sl)


# =========================================================================== #
# Duration + backdrop
# =========================================================================== #
def _credits_artifact_paths(video_path: str) -> tuple[str, str, str]:
    """Keep ordinary names; bound Windows credits suffix growth when possible.

    FFmpeg can write a >260-character path which the bundled Python cannot
    stat, open or remove. Compact the generated paths, not the input or the
    episode identity. No long-path registry setting or extended-prefix argv is
    required. Non-Windows and already-short paths retain their existing names.
    """
    base, ext = os.path.splitext(video_path)
    ext = ext or ".mp4"
    legacy = (base + "_credits" + ext, base + "_credits_backdrop.png",
              base + "_with_credits" + ext)
    if os.name != "nt":
        return legacy

    def fits(paths):
        # PBUG-20260907-01. `joined + ".concat.txt"` and the mux's `_final.mp4`
        # are NOT checked here: the compacted tuple keeps `joined` (only the
        # scratch files shrink), so whenever the overflow came from a
        # joined-derived path, `fits(compact)` would fail for exactly the same
        # reason `fits(legacy)` does and the function would silently return the
        # long names it was built to avoid.
        #
        # Both own their own budget -- `append_credits` builds the concat list
        # through `compact_scratch`, and the mux compacts `_final.mp4` through
        # `compact_artifact` -- so checking them here only forces this function
        # to give up on paths it could otherwise fix.
        clip, backdrop, joined = paths
        generated = (clip, backdrop, joined, clip + ".base.png",
                     clip + ".scroll.png")
        return all(path_fits(p) for p in generated)

    if fits(legacy):
        return legacy

    parent = os.path.dirname(video_path)
    stem = os.path.basename(base)
    captioned = stem.endswith("_captioned")
    # Outermost-first, once each: these are graph stages, not title words.
    for suffix in ("_captioned", "_procgen_blended", "_silent"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
    # Mux publication matches the FULL episode id on a name boundary. Never
    # shorten a title/id or guess which ledger owns an arbitrary input video.
    episode_id = os.path.basename(os.path.abspath(parent))
    if not stem or stem.casefold() != episode_id.casefold():
        return legacy

    scratch = os.path.join(parent, "credits_" + uuid.uuid4().hex[:16])
    # `_captioned` is DROPPED from the compacted joined name, and that is the
    # difference between this branch working and not. It is a STAGE suffix, not
    # identity: the folder already carries the episode id, and both
    # `otr_master_audio_mux._PIPELINE_SUFFIXES` and its `_default_out` strip
    # `_with_credits` to recover that id, so `<id>_with_credits.mp4` is a name
    # they already understand. Keeping it put joined at 254 units -- over
    # budget on its own -- so the compacted tuple failed its own check and fell
    # back to the long names. Dropping it lands joined at 245.
    joined = os.path.join(parent, stem + "_with_credits" + ext)
    compact = (scratch + ext, scratch + ".png", joined)
    # An exceptionally deep output root may still be too long. Preserve the
    # existing honest presentation failure rather than truncate episode identity
    # or move outputs outside their confined directory.
    return compact if fits(compact) else legacy


def compute_credits_duration_s(roll_px: int, view_h: int,
                               pps: float = _SCROLL_PPS) -> tuple:
    """Returns (dur_s, effective_pps) for the CLASSIC credits roll.

    ``roll_px`` = the full travel distance of the col-3 canvas (content_h +
    view_h): the content enters from BELOW the viewport and fully exits above
    it, so EVERY line passes through the viewport -- nothing is ever clipped,
    and it ALWAYS rolls regardless of transcript length (roundtable R1: the old
    overflow-only ``content_h - view_h`` model left short episodes static +
    clipped). Over the ceiling -> SPEED UP (never truncate)."""
    if pps <= 0:
        raise CreditsDataError(f"pps must be > 0 (got {pps})")
    roll_px = max(1, int(roll_px))
    dur = _LEAD_HOLD_S + roll_px / pps + _TAIL_HOLD_S
    eff = pps
    if dur > _MAX_HOLD_S:
        eff = roll_px / max(1.0, _MAX_HOLD_S - _LEAD_HOLD_S - _TAIL_HOLD_S)
        dur = _MAX_HOLD_S
    return (round(dur, 3), eff)


def extract_final_frame(video_path: str, out_png: str) -> str:
    """The backdrop: the BODY VIDEO's own final frame, frozen.

    Uses the body video's own final frame instead of hunting the clip manifest
    for a loopable FILE clip (``mesh_stage`` writes a frame directory rather
    than an mp4, and ffmpeg ``-stream_loop -1 -i <dir>`` crashes, so an episode
    rendered ENTIRELY by mesh_stage has no file clip at all and the terminal
    node would refuse a whole finished episode).

    ``otr_silent_composite`` has ALREADY flattened every directory clip into the
    assembled body video by the time this node runs, so the body video is a
    complete, always-present, always-mp4 record of the same pixels -- and it is
    already this node's own input. One source instead of two. CreditsRoll does
    not know what a directory clip is, and cannot be broken by a new clip KIND
    it has never heard of.

    LOOK DELTA, STATED PLAINLY BECAUSE IT IS VISIBLE: the operator's 2026-06-17
    contract said the console rides over the last drama clip LOOPED. It now
    rides over that clip's final frame HELD. Still drama, still darkened, still
    never black -- but motionless for the length of the roll. Ratified in the
    2026-07-28 wiring arc (r3, unamended by r4); flagged here for an eyeball
    because a panel cannot judge how a 52-second held frame reads.

    ``-sseof -3`` seeks three seconds from the END and ``-update 1`` keeps
    overwriting the one output image until the last frame that decodes, which
    is robust on a container whose duration metadata is approximate. The
    primary command must NOT cap output at one frame: ``-frames:v 1`` stopped
    at the first frame after the seek point, so the held backdrop was the
    picture three seconds before the end, not the end (measured with this
    exact command, plan item 16, 2026-10-14). RAISES: a body video whose final
    frame cannot be read is not a presentation problem, it is an unreadable
    body.
    """
    # Accurate yuv420p -> RGB (an OUTPUT option): the default flags return the
    # frame ~1.3 luma darker (2026-09-28, wrapper_bridge.ffmpeg_terminal_frame_cmd).
    accurate = ["-sws_flags", "accurate_rnd+full_chroma_int"]
    cmd = [_ffmpeg_bin(), "-y", "-sseof", "-3", "-i", video_path] + accurate + [
           "-update", "1", "-q:v", "2", out_png]
    r = otr_proc.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_png) \
            or os.path.getsize(out_png) == 0:
        # A very short body may have nothing 3s from the end; take frame 0.
        r = otr_proc.run(
            [_ffmpeg_bin(), "-y", "-i", video_path] + accurate + [
             "-update", "1", "-frames:v", "1", "-q:v", "2", out_png],
            capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_png) \
            or os.path.getsize(out_png) == 0:
        raise CreditsDataError(
            "could not extract a backdrop frame from the body video %r "
            "(rc=%s): %s" % (video_path, r.returncode, (r.stderr or "")[-500:]))
    return out_png


# =========================================================================== #
# ffmpeg render + append (every failure RAISES; no source-copy)
# =========================================================================== #
def _ffmpeg_bin() -> str:
    # OTR_FFMPEG before PATH, through the pack's one owner, so credits never
    # fail on a box where ffmpeg is configured but not on PATH.
    try:
        from ._otr_shared.ffmpeg import resolve_ffmpeg
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        from _otr_shared.ffmpeg import resolve_ffmpeg  # type: ignore
    p = resolve_ffmpeg()
    if not p:
        raise CreditsDataError(
            "ffmpeg not found (OTR_FFMPEG / PATH) -- cannot render credits")
    return p


def _probe_video(path: str) -> dict:
    """The source's dimensions, rate and duration, or CreditsDataError by name.

    No measurement means no credits, but the measurement does not insist on the
    ffprobe BINARY: raising on a missing `_ffprobe_bin()` before the boundary is
    even asked would lose a fully rendered episode at its LAST node on a cold
    install (ffmpeg from the imageio wheel, no ffprobe). The boundary reads the
    file through PyAV when no binary resolves, and refuses by name only when
    nothing can measure it.
    """
    try:
        data = _ffp.probe_json(
            path, ["stream=width,height,r_frame_rate", "format=duration"],
            select_streams="v:0")
    except _ffp.FFprobeError as exc:
        raise CreditsDataError(f"ffprobe failed on {path!r}: {exc}")
    st = (data.get("streams") or [{}])[0]
    # A rate of "0/0" parses as unknown (no ZeroDivisionError), and the
    # canonical 25 stands in -- the same rate every other credits surface
    # already assumes.
    fps = _ffp.parse_rate(st.get("r_frame_rate")) or 25.0
    try:
        dur = float((data.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    return {"w": int(st.get("width") or 0), "h": int(st.get("height") or 0),
            "fps": fps, "duration": dur}


def _credits_shaper(layout: dict, out_path: str):
    """A word shaper for a layout holding complex-script text, else None."""
    strings = list(_layout_strings(layout))
    if not any(_SHAPE.needs_shaping(s) for s in strings):
        return None
    try:
        from ._otr_paths import confine_to_output_tree
        from ._otr_shared.ffmpeg import resolve_caption_ffmpeg
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        from _otr_paths import confine_to_output_tree  # type: ignore
        from _otr_shared.ffmpeg import resolve_caption_ffmpeg  # type: ignore
    # Only libass is needed here (no video encoder), so the shaper is simply
    # tried; it warns and falls back if this ffmpeg cannot draw.
    ffmpeg = resolve_caption_ffmpeg()
    if not ffmpeg:
        log.warning("[OTR_CreditsRoll] complex-script text draws letter by "
                    "letter on this machine: ffmpeg not found")
        return None
    work = confine_to_output_tree(
        os.path.join(os.path.dirname(os.path.abspath(out_path)),
                     "shape_" + uuid.uuid4().hex[:8]),
        "credits shaping folder")
    os.makedirs(work, exist_ok=True)
    return _SHAPE.ShapedWords(work, ffmpeg, corpus=strings,
                              headline=str(layout.get("hero") or ""))


def render_credits_clip(layout: dict, backdrop_path: str, out_path: str,
                        *, w: int, h: int, fps: float) -> float:
    """Render the SILENT credits console clip: static base (cols 1-2) + the
    scrolling col-3 canvas, over the LOOPED darkened backdrop, with a fade in/out.
    Returns the clip duration (== declared credits tail). RAISES on any failure."""
    _use_credits_font_policy(layout)
    global _SHAPED_WORDS
    shaper = _credits_shaper(layout, out_path)
    _SHAPED_WORDS = shaper
    try:
        base_img = render_static_base(layout, w, h)
        scroll_img = render_scroll_canvas(layout["col3_flow"],
                                          _sc(_COL3_W, h), h)
    finally:
        _SHAPED_WORDS = None
        if shaper is not None:
            shaper.close()
    col3_x = _sc(_COL3_X, h)
    col3_y = _sc(_COL3_VIEW_Y, h)
    view_h = min(_sc(_COL3_VIEW_H, h), h - col3_y - _sc(40, h))
    # CLASSIC ROLL (roundtable R1 fix): pad the scroll canvas view_h transparent
    # at TOP and BOTTOM so the content ENTERS from below the viewport and EXITS
    # above the top -- EVERY line passes through the viewport, nothing is ever
    # clipped, and it ALWAYS rolls regardless of transcript length. The crop
    # window travels y = 0 .. roll_px where roll_px = content_h + view_h.
    from PIL import Image as _Image
    _padded = _Image.new(
        "RGBA", (scroll_img.width, scroll_img.height + 2 * view_h), (0, 0, 0, 0))
    _padded.paste(scroll_img, (0, view_h))
    scroll_img = _padded
    roll_px = scroll_img.height - view_h            # = content_h + view_h
    dur, eff_pps = compute_credits_duration_s(roll_px, view_h)

    try:
        from ._otr_paths import confine_to_output_tree as _confine_frame
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        from _otr_paths import confine_to_output_tree as _confine_frame  # type: ignore
    # Each derived leaf is its own name (registry review, 2026-10-30): the
    # clip's directory was proven, a link planted at `.base.png` was not.
    base_png = _confine_frame(out_path + ".base.png", "credits base frame")
    scroll_png = _confine_frame(out_path + ".scroll.png", "credits scroll frame")
    base_img.convert("RGBA").save(base_png)
    scroll_img.convert("RGBA").save(scroll_png)
    try:
        yexpr = "clip((t-%.3f)*%.4f\\,0\\,%d)" % (_LEAD_HOLD_S, eff_pps, roll_px)
        fade_out_st = max(0.0, dur - _FADE_OUT_S)
        cmd = [
            _ffmpeg_bin(), "-y",
            # The backdrop is a STILL (the body video's frozen final frame --
            # see `extract_final_frame`), so it is looped like the other two
            # image inputs rather than `-stream_loop`ed like a clip. It still
            # feeds the same scale/crop/darken chain below, so the console's
            # look is unchanged apart from the frame being held.
            "-loop", "1", "-framerate", f"{fps}", "-i", backdrop_path,
            # base + scroll are STILLS: they MUST be looped image inputs at the clip
            # fps so each carries an advancing per-frame timestamp. Fed as a plain
            # `-i <png>` they are a SINGLE frame at t=0, so the col-3 crop y-expr
            # (which scrolls on `t`) is frozen at y=0 -> the blank top pad, and the
            # whole scroll column renders empty for the entire roll (the shipped bug).
            "-loop", "1", "-framerate", f"{fps}", "-i", base_png,
            "-loop", "1", "-framerate", f"{fps}", "-i", scroll_png,
            "-filter_complex",
            (f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
             f"crop={w}:{h},eq=brightness=-0.32,fps={fps}[bg];"
             f"[bg][1:v]overlay=0:0[b1];"
             # The crop y-expr scrolls per-frame (this ffmpeg evaluates crop x/y
             # per frame; proven by the text-scroll test). The classic-roll
             # model above (roll_px = content_h + view_h) gives a large,
             # length-independent travel so col 3 ALWAYS visibly rolls and
             # nothing is clipped.
             f"[2:v]crop=w={_sc(_COL3_W, h)}:h={view_h}:x=0:y='{yexpr}'[sc];"
             f"[b1][sc]overlay={col3_x}:{col3_y}[cv];"
             f"[cv]fade=t=in:st=0:d={_FADE_IN_S:.2f},"
             f"fade=t=out:st={fade_out_st:.2f}:d={_FADE_OUT_S:.2f}[v]"),
            "-map", "[v]", "-an",
            "-t", f"{dur:.3f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
            "-crf", "18", out_path,
        ]
        r = otr_proc.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out_path) \
                or os.path.getsize(out_path) == 0:
            raise CreditsDataError(
                f"credits console render failed (rc={r.returncode}): "
                f"{(r.stderr or '')[-1000:]}")
    finally:
        for p in (base_png, scroll_png):
            try:
                os.remove(p)
            except OSError:
                pass
    return dur


def append_credits(body_path: str, credits_path: str, out_path: str) -> str:
    """Concat body + credits (both silent, matching params) via the concat
    demuxer, stream-copy. NO source-copy fallback: any failure RAISES."""
    if not os.path.exists(body_path):
        raise CreditsDataError(f"body video missing: {body_path!r}")
    if not os.path.exists(credits_path):
        raise CreditsDataError(f"credits clip missing: {credits_path!r}")
    # PBUG-20260907-01. Not `out_path + ".concat.txt"`: that adds 11 characters
    # to an already-suffixed name and reaches 265 units on a deep ComfyUI
    # Desktop install -- past MAX_PATH, so the open() below raises
    # FileNotFoundError naming a directory that exists. Pure scratch: written
    # here, handed to ffmpeg's concat demuxer, deleted below, and identified by
    # nothing. Keeps its ordinary name wherever that fits.
    try:
        from ._otr_paths import confine_to_output_tree as _confine_list
    except ImportError:  # pragma: no cover -- flat (sys.path) load
        from _otr_paths import confine_to_output_tree as _confine_list  # type: ignore
    # Its own leaf (registry review, 2026-10-30): a link planted at the concat
    # list's name redirected this write while the joined output still passed.
    lst = _confine_list(compact_scratch(os.path.dirname(os.path.abspath(out_path)),
                                        os.path.basename(out_path) + ".concat", ".txt"),
                        "credits concat list")
    with open(lst, "w", encoding="utf-8") as f:
        for p in (body_path, credits_path):
            f.write("file '%s'\n" % p.replace("\\", "/").replace("'", r"'\''"))
    try:
        r = otr_proc.run(
            [_ffmpeg_bin(), "-y", "-f", "concat", "-safe", "0", "-i", lst,
             "-c", "copy", out_path],
            capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out_path) \
                or os.path.getsize(out_path) == 0:
            raise CreditsDataError(
                f"credits append (concat) failed (rc={r.returncode}): "
                f"{(r.stderr or '')[-800:]}")
    finally:
        try:
            os.remove(lst)
        except OSError:
            pass
    return out_path


# =========================================================================== #
# The terminal node (wired 86 -> OTR_CreditsRoll -> 85)
# =========================================================================== #
class OTRCreditsRoll:
    """Registered as ``OTR_CreditsRoll``. Appends the late SIGNAL LOST console
    to node 86's output (the caption burn) and hands the mux (85) the video path + the DECLARED
    credits-tail duration (credits-aware guard)."""

    DESCRIPTION = (
        "Renders and appends a late retro sci-fi console credits sequence to the tail "
        "of the video before final audio muxing. Displays episode metadata, AI model "
        "receipts, ledger statistics, cast assignments, and the full scrolling transcript "
        "over a held final video frame. Outputs the extended silent video along with the "
        "declared credits duration so downstream mux timing guards remain aligned."
    )

    CATEGORY = "OldTimeRadio/video"
    FUNCTION = "roll"
    RETURN_TYPES = ("STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("video_with_credits_path", "declared_credits_tail_s",
                    "report")
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video_path": ("STRING", {
                "forceInput": True,
                "tooltip": "The finished video, with captions already burned in. "
                           "Comes from Captions."}),
            "clip_manifest_json": ("STRING", {
                "forceInput": True,
                "tooltip": "The list of rendered clips, from Video Render. The "
                           "credits name the engines it records."}),
        }}

    def roll(self, video_path, clip_manifest_json):
        from .production_ledger import get_ledger

        # video_path arrives from the workflow; refuse a remote one before
        # the first stat (2026-09-05).
        try:
            from ._otr_paths import (
                confine_to_output_tree, confine_to_read_roots, reject_remote_paths)
        except ImportError:  # pragma: no cover -- flat (sys.path) load
            from _otr_paths import (  # type: ignore
                confine_to_output_tree, confine_to_read_roots, reject_remote_paths)
        reject_remote_paths(video_path=video_path)
        # THE READ IS CONFINED TOO (2026-10-18), before the existence check and
        # the probe: registry review flagged "arbitrary-file-read".
        video_path = confine_to_read_roots(video_path, "video_path")
        if not video_path or not os.path.exists(video_path):
            log.warning("[OTR_CreditsRoll] credits input video missing: %r",
                        video_path)
            raise CreditsDataError(
                "credits input video missing: "
                f"{os.path.basename(video_path or '') or '(none)'}")
        try:
            manifest = json.loads(clip_manifest_json or "")
        except (TypeError, ValueError) as exc:
            raise CreditsDataError(
                f"clip_manifest_json unparseable: {exc}") from exc

        # ---- TERMINAL: the body, and the TRUTH the card is a view of ------ #
        #
        # THE BOUNDARY (wiring arc r4/A7, 2026-07-29). This node is the LAST
        # one in the graph, so everything it raises costs a whole rendered
        # episode. But it may not simply never fail, because the standing
        # policy is that the card is a VIEW OF THE DURABLE LEDGER, not the
        # ledger: a record may never elide. So the two halves are split.
        #
        # Above this line is TRUTH. An unreadable body, a malformed manifest,
        # a ledger missing a receipt the card is obliged to show -- these stay
        # terminal, and `build_credits_layout` keeps raising exactly as it did.
        # Degrading here would publish an episode whose credits silently claim
        # less than the build actually knows, which is the one failure this
        # card exists to prevent.
        led = get_ledger()
        vp = _probe_video(video_path)
        w = vp["w"] or 1920
        h = vp["h"] or 1080
        layout = build_credits_layout(led.data, w=w, h=h, manifest=manifest)

        credits_clip, backdrop_png, out = _credits_artifact_paths(video_path)
        # AND THE DESTINATIONS MUST LAND IN THE OUTPUT TREE (2026-09-05).
        # This node has no destination widget either: all six writes are
        # siblings of `video_path` (backdrop png, credits clip, concat list,
        # the joined episode), so confining the computed `out` confines the
        # directory they all share. Checked here, past the TERMINAL exits, so a
        # call that will never write is never refused.
        confine_to_output_tree(out, "video_path")
        # EVERY SIBLING TOO (registry review, 2026-10-30): the shared directory
        # is proven by `out`, but each derived leaf is its own name, and a link
        # planted at one of them redirected that write while `out` still passed.
        credits_clip = confine_to_output_tree(credits_clip, "credits clip")
        backdrop_png = confine_to_output_tree(backdrop_png, "credits backdrop")

        # ---- PRESENTATION-ONLY: everything that makes GLASS ---------------- #
        #
        # Below this line is glass. Frame extraction, the dim/overlay, the
        # console composition and its encode all produce a PICTURE of truth
        # already established above. If any of them fails, the honest outcome
        # is the finished episode WITHOUT a credits tail plus a receipt saying
        # so -- never the loss of the episode. `declared_credits_tail_s` goes
        # to 0.0 so the downstream mux's credits-aware guard is told the truth
        # about what it is receiving, and the report carries ok=False with the
        # reason rather than a cheerful default.
        try:
            extract_final_frame(video_path, backdrop_png)
            tail_s = render_credits_clip(
                layout, backdrop_png, credits_clip, w=w, h=h, fps=vp["fps"])
            append_credits(video_path, credits_clip, out)
        except Exception as exc:                      # noqa: BLE001 -- see above
            log.error(
                "[OTR_CreditsRoll] PRESENTATION FAILURE -- returning the "
                "finished body with NO credits tail rather than losing the "
                "episode: %s", exc)
            return (video_path, 0.0, json.dumps({
                "ok": False, "declared_credits_tail_s": 0.0,
                "credits_rendered": False,
                "reason": "presentation_failure",
                "error": _redact_paths(str(exc))[:500],
                "hero": layout["hero"], "output": os.path.basename(video_path)},
                ensure_ascii=True))
        finally:
            try:
                os.remove(backdrop_png)
            except OSError:
                pass

        report = json.dumps({
            "ok": True, "declared_credits_tail_s": round(tail_s, 3),
            "credits_rendered": True,
            "hero": layout["hero"], "cols": [len(layout["col1"]),
                                             len(layout["col3_flow"])],
            "backdrop_source": "body_final_frame", "output": os.path.basename(out)},
            ensure_ascii=True)
        log.info("[OTR_CreditsRoll] appended %.1fs console (hero=%r backdrop="
                 "body final frame) -> %s", tail_s, layout["hero"], out)
        return (out, float(tail_s), report)


__all__ = [
    "OTRCreditsRoll", "CreditsDataError", "build_credits_layout",
    "compute_credits_duration_s", "extract_final_frame", "render_static_base",
    "render_scroll_canvas", "render_credits_clip", "append_credits",
]
