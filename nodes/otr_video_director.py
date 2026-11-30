"""OTR_VideoDirector -- the per-role model-selection UI (A-S1/W1).

Captures POLICY only (V-6): per-role video model + per-role image model,
canvas/fps, seed mode. It emits ONE ``video_policy_json`` STRING that
``OTR_ShotLock`` consumes -- an explicit string socket (testable, no hidden
coupling).

Model-agnostic, no "primary": each per-role COMBO is the FULL static video
registry + a ``+ Add Custom Model`` sentinel (V-6: the enum is the full list;
role compatibility is filtered at execute time via the shared
``role_compat.py``, NEVER by mutating the COMBO). A role's pick that does not fit
the role fails closed at execute (named error), never a silent swap.

Determinism (V-7): there is NO widget named ``seed`` (a literal ``seed`` widget
is the dynamic-mutation trap); the seed knob is ``request_seed`` + a
``seed_mode``. No ``model_id`` widget (V-11). Import-time is side-effect-free;
module scope imports only stdlib + the dep-free registry / role_compat. UTF-8,
no BOM, ASCII source.
"""
from __future__ import annotations

import json
import logging

log = logging.getLogger("OTR")

from ._otr_video_engines import registry as _vreg
from ._otr_image_engines import registry as _ireg
from ._otr_shared import role_compat as _rc
from ._otr_shared import role_slots as _role_slots
from ._otr_shared import device_options as _devopts


def _resolve_device_policy(device_policy) -> str:
    """The v2 policy's device, as a CONCRETE name. Never "default", never blank.

    Total on purpose: this sits on the render path and a resolver that can raise
    would turn a portability convenience into a dead episode.
    """
    try:
        return _devopts.resolve_device(device_policy or _devopts.DEFAULT_DEVICE_OPTION,
                                       fallback="cuda")
    except Exception:  # noqa: BLE001 -- never fail a render on device naming
        # NOT `str(device_policy)`: on the one path this function exists to
        # protect, that would put the literal word "default" into the policy
        # dict and then into the receipt -- exactly what the module promises
        # never to emit (Fable review, 2026-09-12).
        raw = str(device_policy or "cuda")
        return "cuda" if raw == _devopts.DEFAULT_DEVICE_OPTION else raw


def _engine_for_role(resolved_video, effective_by_role, role):
    """The engine a per-role derivation should read (2026-07-25, chunk 1b).

    When the caller supplies the FROZEN route map, that map wins -- a derived
    value (still aspect) must describe the engine that actually
    renders, not the one the operator picked, or a redirected beat gets a still
    sized for an engine that never runs. When it is absent, this falls back to
    the picked slot map, which preserves every pre-1b caller's meaning exactly.
    """
    if effective_by_role:
        eid = str((effective_by_role or {}).get(role) or "")
        if eid:
            return eid
    return _role_slots.engine_id_for_role(resolved_video, role)


# Video-tiers (2026-07-20): the public-name resolver is the SINGLE source of
# truth for the menu id <-> internal id mapping AND the legacy-alias table.
# Dep-free / cold-import clean.
from ._otr_shared.public_engines import (
    _INTERNAL_TO_PUBLIC,
    _LEGACY_ENGINE_ALIASES,
    check_retired_engine,
    resolve_engine_id,
)

#: Sentinel COMBO entry that opens the "declare a custom model" path. When a role
#: is set to this, its real engine id is read from the ``custom_models_json``
#: widget (role_key -> engine_id). The custom adapter itself loads in CW-4+.
ADD_CUSTOM = "+ Add Custom Model"

#: Default image sources until the image registry lands (C1). Flux = "gen 1"
#: (the spine's default image source); swapping it never touches video models.
IMAGE_DEFAULTS = ("Flux (gen 1)",)

#: render_aspect -> the human suffix shown after the engine id in the dropdown.
#: The label is DERIVED from each engine's render_aspect, never a hand-maintained
#: map -- it can never drift and it auto-labels every engine (portrait HuMo vs
#: 16:9 HuMo at a glance). An engine with no/unknown render_aspect gets NO suffix
#: (the bare id), so the saved value is unchanged.
_ASPECT_SUFFIX = {"portrait": " (portrait)", "wide": " (16:9)"}


def _aspect_suffix(engine_id) -> str:
    """The display suffix for ``engine_id`` derived from its ``render_aspect``
    (portrait -> ' (portrait)', wide -> ' (16:9)'). Unknown engine / unknown
    aspect -> '' (bare id). Resolves a public / legacy id to its internal id
    first so the registry read hits the concrete engine. Pure, never raises."""
    try:
        eng = _vreg.get_engine(resolve_engine_id(engine_id))
        aspect = getattr(eng, "render_aspect", None)
    except Exception:  # noqa: BLE001 -- unknown engine -> no suffix
        aspect = None
    return _ASPECT_SUFFIX.get(aspect, "")


#: Plain-language behaviour caveat shown AFTER the id+aspect+VRAM suffixes for an
#: audio-reactive visualizer -- a family ``"abstract"`` engine that mints NO scene
#: image (``accepts_still is False``). Makes it obvious in the dropdown that a
#: music/announcer/scene pick of one of these IGNORES the scene still and reacts
#: to audio instead (the operator's "abstract/viz_green = audio-reactive, no scene
#: image" label ask, 2026-07-01 E4). Starts with ``' ('`` so
#: :func:`_engine_id_from_pick` strips it with the other suffixes.
_DESCRIPTOR_ABSTRACT = " (audio-reactive, no scene image)"


def _descriptor_suffix(engine_id) -> str:
    """The behaviour-descriptor suffix for ``engine_id``, DERIVED from registry
    attributes (never a hand-maintained per-engine map -- same no-drift contract
    as the aspect + VRAM suffixes). Today only the audio-reactive visualizers
    (family ``"abstract"`` that mint no still) carry one; every other engine ->
    ``''`` (bare label unchanged). Pure registry read, never raises."""
    try:
        eng = _vreg.get_engine(resolve_engine_id(engine_id))
        family = getattr(eng, "family", None)
        accepts_still = getattr(eng, "accepts_still", None)
    except Exception:  # noqa: BLE001 -- unknown engine -> no descriptor
        return ""
    if family == "abstract" and accepts_still is False:
        return _DESCRIPTOR_ABSTRACT
    return ""


def _label_for(engine_id) -> str:
    """The dropdown LABEL for an INTERNAL engine id:
    ``'<public-or-internal id><aspect suffix><descriptor suffix>'`` (e.g.
    ``'ltx098_low_video (16:9)'`` for internal ``ltx_8gb``,
    ``'humo_1.7B (portrait)'``, or
    ``'viz_green (16:9) (audio-reactive, no scene image)'``).

    The visible token is the PUBLIC menu id when the engine has one
    (``_INTERNAL_TO_PUBLIC``), else the bare internal id. The suffixes are
    still DERIVED from the engine's own ``render_aspect`` / family (passed the
    INTERNAL id). Every suffix starts with ``' ('`` so
    :func:`_engine_id_from_pick`'s resolver strips them all and round-trips the label
    back to the internal id (``_engine_id_from_pick(_label_for('ltx_8gb'))=='ltx_8gb'``)."""
    public = _INTERNAL_TO_PUBLIC.get(engine_id, engine_id)
    return "%s%s%s" % (public, _aspect_suffix(engine_id),
                       _descriptor_suffix(engine_id))


# _LEGACY_ENGINE_ALIASES now lives in _otr_shared.public_engines (the SINGLE source
# of truth for the menu-id <-> internal-id + legacy-alias mapping) and is imported
# above; every boundary reads that one table. (2026-06-29 flat_still/flux_still/
# still_kenburns renames + 2026-06-30 visualizer->viz_green are preserved there.)


def _engine_id_from_pick(pick) -> str:
    """Parse a dropdown pick back to the concrete internal engine id (the
    saved/looked-up VALUE) via the shared resolver: strip the ' (' suffix, map a
    PUBLIC menu id (``'ltx098_low_video (16:9)'`` -> ``'ltx_8gb'``) then a LEGACY id
    (``'visualizer'`` -> ``'viz_green'``) to the current internal id. A bare
    internal value (old saved graphs) and the ADD_CUSTOM sentinel pass through
    unchanged -- fully back-compatible."""
    return resolve_engine_id(pick)

#: Which role(s) each video slot must be compatible with (fail-closed filter).
#: The ONE shared map (nodes/_otr_shared/role_slots.py). Three first-class video
#: slots -- announcer / music / character (character is its own slot; there is
#: no catch-all slot).
VIDEO_SLOT_ROLES = _role_slots.VIDEO_SLOT_ROLES


def _video_model_combo() -> list:
    """Every REGISTERED video engine + the custom sentinel (registry IS the menu).

    Built from ``registry.all_engine_names()`` -- there is NO validated-subset
    filter (C4, 2026-06-29): a registered engine is SELECTABLE and renders (it may
    hard-fail LOUD; validation is the operator's MANUAL process, never a code gate).
    ``+ Add Custom Model`` stays the escape hatch for an explicitly-declared engine.

    Each entry is the engine's PUBLIC-or-internal label (``ltx098_low_video (16:9)``
    for internal ``ltx_8gb``, ``humo (portrait)``, ...) so the tier rows read by their
    public name; the SAVED value is that same label (``direct()`` resolves it back
    to the internal id via :func:`_engine_id_from_pick`). Deduped by PUBLIC id so a
    public row can never appear twice (a defensive no-op given the bijection)."""
    seen: set = set()
    out: list = []
    for internal in _vreg.all_engine_names():
        public = _INTERNAL_TO_PUBLIC.get(internal, internal)
        if public in seen:
            continue
        seen.add(public)
        out.append(_label_for(internal))
    return out + [ADD_CUSTOM]


def exact_menu_option_for(internal_id) -> str:
    """The UNIQUE live-combo option (menu label) that resolves to ``internal_id``.

    Used by the applier + build_variants to write the EXACT string the UI would save
    for a given internal engine (e.g. ``ltx_8gb`` -> ``'ltx098_low_video (16:9)'``), so a
    generated variant stores a real, round-trippable menu value rather than a bare
    internal id. Fails LOUD on 0 or >1 matches (a menu/registry inconsistency)."""
    opts = [o for o in _video_model_combo()
            if o != ADD_CUSTOM and _engine_id_from_pick(o) == internal_id]
    if len(opts) != 1:
        raise ValueError(
            "exact_menu_option_for(%r): expected exactly ONE live combo option "
            "resolving to it, found %d: %r" % (internal_id, len(opts), opts))
    return opts[0]


def _image_model_combo() -> list:
    """Every REGISTERED image engine + the custom sentinel (registry IS the menu).

    Built from ``image_registry.all_engine_names()`` -- there is NO validated-subset
    filter (C4, 2026-06-29): every registered image engine is SELECTABLE (validation
    is the operator's MANUAL process, never a code gate). Falls back to
    ``IMAGE_DEFAULTS`` only if the registry is somehow empty so a box-fresh graph
    still validates. ``+ Add Custom Model`` is the escape hatch."""
    names = list(_ireg.all_engine_names()) or list(IMAGE_DEFAULTS)
    return names + [ADD_CUSTOM]


def _lane_roll_choices(kind) -> tuple:
    """The rolls' checklist choices (``_otr_lane_rolls``). INPUT_TYPES must
    never crash, so a registry that cannot be read offers an empty list -- the
    typed pool still works, and the run judges it."""
    try:
        from . import _otr_lane_rolls as _lane_rolls
        return (_lane_rolls.video_roll_choices() if kind == "video"
                else _lane_rolls.still_roll_choices())
    except Exception:  # noqa: BLE001 -- INPUT_TYPES must never crash
        log.warning("[OTR_VideoDirector] %s roll checklist unavailable", kind)
        return ()


def _registry_descriptors() -> list:
    """role_compat descriptors for every registered video engine."""
    descs = []
    for name in _vreg.all_engine_names():
        eng = _vreg.get_engine(name)
        descs.append({
            "engine_id": name,
            "roles": tuple(getattr(eng, "roles", ())),
            "required_inputs": tuple(getattr(eng, "required_inputs", ())),
        })
    return descs


class OTRVideoDirector:
    """Registered as ``OTR_VideoDirector``. Per-role model-selection policy."""

    DESCRIPTION = (
        "Configures visual model selections and rendering policies across announcer, music, "
        "and character roles. Sets per-role video models, source still-image models, canvas "
        "dimensions, frame rates, and render length ceilings before emitting the video policy. "
        "Change video or still model dropdowns for any role, adjust canvas resolution, or cap "
        "per-clip render frames."
    )

    CATEGORY = "OldTimeRadio/video"
    FUNCTION = "direct"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_policy_json",)
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        video = _video_model_combo()
        image = _image_model_combo()
        return {
            "required": {
                "announcer_video_model": (video, {
                    "tooltip": "Video model for ANNOUNCER beats (role A).",
                }),
                "music_video_model": (video, {
                    "tooltip": "Video model for MUSIC beats (role B).",
                }),
                "character_video_model": (video, {
                    "tooltip": (
                        "Video model for CHARACTER beats (face + audio, role C). "
                        "Uses the saved dropdown value; profiles only retarget "
                        "this when explicitly applied."
                    ),
                }),
                "announcer_image_model": (image, {
                    "tooltip": "The still the announcer's video is built from. "
                               "Nothing downloads while this role's video lane "
                               "is procedural; z_image_turbo is about 19 GB the "
                               "first time a lane actually needs it.",
                }),
                "music_image_model": (image, {
                    "tooltip": "The still music beats are built from. Nothing "
                               "downloads while this role's video lane is "
                               "procedural; z_image_turbo is about 19 GB the "
                               "first time a lane actually needs it.",
                }),
                "character_image_model": (image, {
                    "tooltip": "The still character beats are built from -- the "
                               "shots that carry a face. Nothing downloads while "
                               "this role's video lane is procedural; "
                               "z_image_turbo is about 19 GB the first time a "
                               "lane actually needs it.",
                }),
                "fps": ("INT", {
                    "default": 25, "min": 1, "max": 60,
                    "tooltip": "Frame rate the video plan budgets beats at. "
                               "Profile/platform-owned; downstream stages read "
                               "it from the plan, so change it via profile, "
                               "not per-episode.",
                }),
                "canvas_w": ("INT", {
                    "default": 832, "min": 16, "max": 7680,
                    "tooltip": "Video plan canvas width (px). "
                               "Profile/platform-owned per hardware tier; "
                               "engines may declare their own native canvas "
                               "that supersedes this at render.",
                }),
                "canvas_h": ("INT", {
                    "default": 480, "min": 16, "max": 4320,
                    "tooltip": "Video plan canvas height (px). "
                               "Profile/platform-owned -- see canvas_w.",
                }),
                # `seed_mode` and `request_seed` stood here until 2026-09-13.
                # Their own tooltips said what they were: "Recorded on the
                # receipt. The video seed is derived per shot from its request
                # hash, so changing this does not change the picture." Two
                # controls that a user could turn and watch nothing happen.
                #
                # They were WRITE-ONLY, which had to be measured rather than
                # assumed -- they were not inert, they were stamped into the
                # emitted policy under "seed". Nothing read it back: no module
                # under nodes/ reads video_policy["seed"], and OTR_ImageDirector
                # (the live image dispatcher, whose OWN seed widgets stay)
                # reads image_models, device_policy, aspects,
                # video_models and effective_video_models -- not seed. Every
                # ["seed"] read in the engines comes from ImageDirector's own
                # params.
            },
            "optional": {
                "custom_models_json": ("STRING", {
                    "multiline": True,
                    "default": "{}",
                    "tooltip": (
                        "When a role is set to '+ Add Custom Model', map the "
                        "role key to a custom engine id here -- video AND image "
                        "roles, e.g. "
                        '{"character_video_model": "my_engine", '
                        '"music_image_model": "my_image_engine"}. This is the '
                        "one declaration the queue check and the render both read."
                    ),
                }),
                "gate_in": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "forceInput": True,
                    "tooltip": "Optional ordering signal (opaque STRING).",
                }),
                # S5 platform-portability (2026-07-10): explicit device/dtype
                # policy widgets (append-only; widget slots 12-13). Defaults
                # = nv50 baseline; emitted in the v2 policy and enforced at
                # the adapter boundary (S4).
                # Core's own host-detected vocabulary, plus the legacy names so
                # every saved graph stays loadable. See
                # nodes/_otr_shared/device_options.py for why both halves exist.
                "device_policy": (_devopts.device_options(), {
                    "default": _devopts.DEFAULT_DEVICE_OPTION,
                    "tooltip": "Recorded on the episode receipt only. It does "
                               "not choose the device -- each engine resolves "
                               "that itself at render time.",
                }),
                "dtype_policy": (["fp8_ok", "no_fp8", "no_fp8_no_fp4"], {
                    "default": "fp8_ok",
                    "tooltip": "Recorded on the episode receipt only. No video "
                               "engine currently reads it to choose a "
                               "precision.",
                }),
                # WAN 8GB launch contract (2026-07-24): the low-VRAM tier's
                # render-length ceiling, appended LAST (widget slot 14) so no
                # saved positional widget vector shifts (BUG-LOCAL-097).
                "max_render_frames": ("INT", {
                    "default": 0, "min": 0, "max": 240,
                    "tooltip": (
                        "Absolute per-clip RENDER-length ceiling in frames for "
                        "local video engines (0 = unpinned = the engine's own "
                        "maximum). Beat LENGTH is never changed by it -- this "
                        "caps what an engine renders, never what the episode "
                        "plays. TWO LANES CONSUME IT DIFFERENTLY. ltx_8gb "
                        "takes it as a COVERAGE-PLANNING cap: the beat is "
                        "partitioned into real clips of at most this many "
                        "frames and chained, so the ceiling decides how many "
                        "clips cover the beat. The 8GB Wan tier takes it as an "
                        "adapter-side NATIVE cap: it pins 17, renders 17 real "
                        "frames, and ping-pong-extends them to the beat's "
                        "audio length rather than requesting the whole "
                        "177-frame span and dying in the VRAM cost model. A "
                        "value at or above an engine's own maximum has no "
                        "effect on that engine."
                    ),
                }),
                # THE MODEL ROLLS (operator, 2026-09-28), appended LAST so no
                # saved value moves. The roll itself happens at the queue-time
                # gate (_otr_lane_rolls), before any download, which writes the
                # drawn id into this node's own pickers.
                "roll_video_lanes": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Yes: one local video lane, drawn at random, "
                               "renders the whole episode, in place of all three "
                               "video pickers. Cloud lanes "
                               "are never drawn, nor a lane this machine "
                               "cannot run. A lane it draws downloads its "
                               "models the first time, as if picked by hand. "
                               "Suggested for 16 GB cards and up.",
                }),
                "roll_still_models": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Yes: one local image model, drawn at random, "
                               "makes every still in the episode, in place of all "
                               "three still pickers. Cloud "
                               "models are never drawn. Nothing is drawn when "
                               "no video lane in the episode uses a still. "
                               "Suggested for 16 GB cards and up.",
                }),
                # The rolls' checklists (operator, 2026-09-28), appended LAST.
                # The saved value is a typed list; js/roll_pickers.js draws it
                # as clickable boxes from `otr_choices`.
                "video_roll_pool": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Read only when Randomize video is on. Tick the "
                               "lanes to roll among (or type them, separated "
                               "by commas); none rolls among every local lane "
                               "that can run on this machine, one is simply "
                               "that lane. A ticked lane this machine cannot "
                               "run is left out. Recorded at "
                               "meta.video_lane_roll.",
                    "otr_choices": list(_lane_roll_choices("video")),
                }),
                "still_roll_pool": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Read only when Randomize stills is on. Tick "
                               "the image models to roll among (or type them, "
                               "separated by commas); none rolls among every "
                               "local model that can run on this machine, one "
                               "is simply that model. Recorded at "
                               "meta.still_model_roll.",
                    "otr_choices": list(_lane_roll_choices("still")),
                }),
            },
            # This run's prompt and this node's id: where the gate left the
            # roll's receipt. Hidden inputs add no widget and no link.
            "hidden": {"queued_prompt": "PROMPT", "node_id": "UNIQUE_ID"},
        }

    @classmethod
    def VALIDATE_INPUTS(cls, announcer_video_model=None, music_video_model=None,
                        character_video_model=None, announcer_image_model=None,
                        music_image_model=None, character_image_model=None,
                        device_policy=None):
        # Fail-closed role/engine validation runs on the direct() path so a
        # box-fresh graph (empty registry) validates clean here.
        # Only the inputs named here skip ComfyUI's own list check: their
        # lists depend on what this machine has installed, and the run path
        # checks them. Every other widget is checked when the run is queued.
        # (**kwargs would switch the check off for every input.)
        return True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """Re-run whenever the ROUTING ENVIRONMENT changes (2026-07-25, 1b).

        This node is where effective routing is FROZEN, and it freezes state
        that lives outside its inputs: ``OTR_FORCE_ENGINE_MAP``. Without this, ComfyUI would serve a cached
        policy across an env change and every downstream consumer -- MetaBrief,
        ShotLock, the dispatcher -- would plan against a route the operator has
        already changed. Widget-only changes are still handled by ComfyUI's
        ordinary input hashing; this covers ONLY the ambient state.
        """
        from ._otr_shared import route_freeze as _rf
        return _rf.snapshot_fingerprint(_rf.routing_env_snapshot())

    # ------------------------------------------------------------------ #
    def direct(self, announcer_video_model, music_video_model,
               character_video_model, announcer_image_model,
               music_image_model, character_image_model,
               fps, canvas_w, canvas_h,
               custom_models_json="{}",
               gate_in="",
               device_policy="cuda", dtype_policy="fp8_ok",
               max_render_frames=0,
               roll_video_lanes=False, roll_still_models=False,
               video_roll_pool="", still_roll_pool="",
               queued_prompt=None, node_id=None):
        # A switch that is on must have been rolled at the gate, or the pickers
        # below are the saved ones while the switch says otherwise.
        from . import _otr_lane_rolls as _lane_rolls
        _lane_rolls.assert_rolled(
            queued_prompt, node_id,
            [surface for surface, on in (("video_lane", roll_video_lanes),
                                         ("still_model", roll_still_models)) if on],
            "OTR_VideoDirector")
        warnings: list = []
        custom = self._parse_custom(custom_models_json, warnings)
        descriptors = _registry_descriptors()

        # Parse each dropdown pick (an aspect-labelled string like
        # "humo (portrait)") back to its bare engine id BEFORE resolve/validate.
        # A bare legacy value (old saved graph) and the ADD_CUSTOM sentinel pass
        # through unchanged, so this is fully back-compatible.
        video_models = {
            "announcer_video_model": _engine_id_from_pick(announcer_video_model),
            "music_video_model": _engine_id_from_pick(music_video_model),
            "character_video_model": _engine_id_from_pick(character_video_model),
        }
        resolved_video = {}
        for slot, picked in video_models.items():
            resolved_video[slot] = self._resolve_and_validate(
                slot, picked, custom, descriptors, warnings
            )
        # NO FALLBACKS (operator 2026-07-03): every video role must resolve to a
        # real engine. An empty NON-custom slot fails LOUD here (never a silent
        # lane); an '+ Add Custom Model' pick stays a warning (declare-later).
        for role, slot in _role_slots.ROLE_TO_VIDEO_SLOT.items():
            rv = resolved_video.get(slot, {})
            if not rv.get("engine_id") and not rv.get("custom"):
                raise ValueError(
                    "OTR_VideoDirector: video role %r (slot %r) resolved to an "
                    "EMPTY engine. Pick a model -- NO FALLBACK." % (role, slot))

        # THE ROUTE FREEZE (2026-07-25, multi-clip coverage chunk 1b; kibitz r4
        # codex gpt-5.6-sol high + agy, then a six-way grounded Sonnet fan-out).
        # This node is where the route is frozen, once, for every consumer.
        # When this was written, node 89 (MetaBrief) and node 90 (ShotLock)
        # were independent branches. Since the still-spine fix MetaBrief reads
        # ShotLock's patched ledger (link 90->89, pinned by
        # tests/test_canonical_still_spine_wiring.py), so ShotLock's drift
        # guard -- which compares this snapshot with the live env -- now runs
        # BEFORE the image phase, and render has a second guard. That is why
        # the image consumers' own route lookups were left alone (plan item 8,
        # 2026-10-14: nothing in the pack mutates the routing env in-process,
        # so a drifted route is refused before an image is planned).
        # Everything downstream consumes THIS map instead of re-deriving the
        # route from ambient env.
        from ._otr_shared import route_freeze as _rf
        routing_snapshot = _rf.routing_env_snapshot()
        effective_video = _rf.freeze_role_engines(
            resolved_video, snapshot=routing_snapshot)
        for _role, _eff in sorted(effective_video.items()):
            _picked = _role_slots.engine_id_for_role(resolved_video, _role)
            if _eff != _picked:
                log.warning(
                    "[OTR_VideoDirector] ROUTE FREEZE: role=%s picked=%s -> "
                    "EFFECTIVE=%s (force map); "
                    "stills, prompts and shots all plan against %s",
                    _role, _picked, _eff, _eff)

        # THE MEMBERSHIP BOUNDARY (lean-mean order 3, 2026-08-23). Every
        # non-empty engine id this node hands downstream -- the per-slot PICKS
        # and the post-freeze EFFECTIVE map -- must be a REGISTERED video
        # engine, proven HERE, at the unique common ancestor, seconds into the
        # graph. ShotLock / MetaBrief / the dispatcher tolerate unknown ids by
        # design, so a stale saved pick or a typo'd custom id would otherwise
        # plan portraits and mint stills for minutes and then die mid-render at
        # assert_usable -- the forbidden failure shape.
        #
        # Scope, deliberately the UNION of picked and effective: a pick that
        # only renders because a force map happens to mask it is a booby trap
        # that detonates the day the env var is unset, so it fails here too,
        # with a message that names both knobs. Unresolved custom slots
        # ({"engine_id": "", "custom": True}) stay a WARNING (declare-later,
        # the carve-out above). RETIRED ids never reach this check, though the
        # two paths fail with DIFFERENT named errors (QA-verified, not
        # assumed): a retired PICK raises RetiredEngineError from
        # _resolve_and_validate, while a retired FORCE-MAP value raises
        # RouteFreezeError from parse_force_map -- which catches everything
        # except its own type and re-wraps, embedding the retired message in
        # its text. Both fire inside/before freeze_role_engines above, so
        # neither can fall through to the generic message below.
        _unregistered = []
        for _slot, _rv in sorted(resolved_video.items()):
            _eid = str(_rv.get("engine_id") or "")
            if _eid and not _vreg.is_registered(resolve_engine_id(_eid)):
                _unregistered.append(f"slot {_slot!r} picked {_eid!r}")
        for _role, _eff_id in sorted(effective_video.items()):
            _eid = str(_eff_id or "")
            if _eid and not _vreg.is_registered(resolve_engine_id(_eid)):
                _unregistered.append(f"role {_role!r} effective {_eid!r}")
        if _unregistered:
            _fmap = str(routing_snapshot.get("force_engine_map", "") or "")
            raise ValueError(
                "OTR_VideoDirector: %s -- not a registered video engine "
                "(registered: %s). A stale saved workflow, a typo'd "
                "custom_models_json entry, or a force-map value names an "
                "engine this build does not register; fix the pick or re-save "
                "the workflow.%s NO FALLBACK -- failing here, seconds in, "
                "instead of mid-render at assert_usable." % (
                    "; ".join(_unregistered),
                    ", ".join(sorted(_vreg.all_engine_names())),
                    (" OTR_FORCE_ENGINE_MAP is active (%r) -- the map or the "
                     "pick it masks may be the stale half." % _fmap)
                    if _fmap else ""))

        policy = {
            # S4 platform-portability (2026-07-10): version 2 adds the
            # explicit device/dtype policy fields (defaults = nv50
            # baseline; the S5 widgets feed them 1:1). Every consumer
            # (ImageDirector, ShotLock, dispatcher, render_driver)
            # asserts policy_version == 2.
            "policy_version": 2,
            # RESOLVED SO THE RECORD IS HONEST -- and note what this is NOT.
            #
            # CORRECTION (2026-09-12, Fable design review). An earlier version
            # of this comment claimed the value was "forwarded into torch" and
            # that resolving it closed a validation gap. BOTH HALVES WERE
            # FALSE, and README:840 says so plainly: `device_policy` is
            # DECORATIVE -- it is carried in the v2 policy dict and no video or
            # image adapter ever consumes it as a device. The video lanes pick
            # their own. Setting it buys nothing at render time.
            #
            # It is resolved anyway for ONE honest reason: the widget is now
            # "default" in the shipped canonical, and a policy dict that
            # recorded the literal string "default" would be a receipt nobody
            # can interpret later. So this turns it into a concrete name for
            # the RECORD, and makes no claim about behaviour.
            #
            # THE REAL GAP HERE IS STILL OPEN: this node declares
            # `VALIDATE_INPUTS` returning True, which makes ComfyUI skip its
            # combo membership check entirely (core execution.py guards that
            # check on the absence of a kwargs-taking validator), and nothing
            # in this file checks the value either. That is a separate fix and
            # it is not made here.
            "device_policy": _resolve_device_policy(device_policy),
            "dtype_policy": str(dtype_policy or "fp8_ok"),
            # WAN 8GB launch contract (2026-07-24): the per-tier render-length
            # ceiling rides the SAME v2 policy channel as device/dtype, so a
            # production episode leg carries it without depending on the
            # server's boot environment. 0 = unpinned (every shipped tier).
            "max_render_frames": max(0, int(max_render_frames or 0)),
            "video_models": resolved_video,
            # THE FROZEN ROUTE (chunk 1b): role -> the engine that will ACTUALLY
            # render the beat, force map already applied. ``video_models`` above stays the PICKED map -- both are
            # stamped so an equality failure downstream can be replayed and
            # audited rather than guessed at.
            "effective_video_models": effective_video,
            # The exact routing environment this policy was frozen from.
            # ShotLock rejects a mismatch against the live environment.
            "routing_env_snapshot": routing_snapshot,
            # Per-role still aspect, resolved from each role's EFFECTIVE engine, so
            # the image node mints character stills to MATCH the engine that
            # actually renders (portrait humo_1.7B vs wide humo_1.7B_169).
            # Opaque to everyone who does not size stills.
            #
            # EFFECTIVE, NOT PICKED (2026-07-25, chunk 1b) -- this was a LIVE
            # DEFAULT-ENV BUG, not a latent one. When a role was rerouted, the
            # aspect map was derived from the PICKED engine -- so a 832x1216
            # portrait still was minted and the wide render centre-cropped it,
            # lopping the subject's head off. The force map is the one reroute
            # left, and it is honoured here.
            "aspects": self._role_aspects(resolved_video, effective_video),
            # A '+ Add Custom Model' image pick is resolved HERE, from this
            # node's custom_models_json, and leaves as the bare engine id
            # (plan item 9, 2026-10-14). This node owns the selections, and the
            # queue-time planners already resolve image customs with this
            # declaration -- so the engine admitted is the engine generated.
            # ImageDirector used to resolve the raw sentinel from its OWN map,
            # so one declaration could pass the queue and fail at run time,
            # and two different ones could plan one engine and run another.
            # An undeclared sentinel still passes through unchanged.
            "image_models": self._image_picks(custom_models_json, {
                "announcer_image_model": announcer_image_model,
                "music_image_model": music_image_model,
                "character_image_model": character_image_model,
            }),
            "canvas": {"w": int(canvas_w), "h": int(canvas_h), "fps": int(fps)},
            "warnings": warnings,
        }
        for w in warnings:
            log.warning("[OTR_VideoDirector] %s", w)
        return (json.dumps(policy, ensure_ascii=True, separators=(",", ":")),)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _image_picks(custom_models_json, picks) -> dict:
        """The three image picks with any declared custom sentinel resolved.

        Uses the queue-time admission's own reading of the declaration
        (``_otr_visual_assets._custom_models``: stripped scalars, blanks
        dropped; a pick that starts with "+ Add Custom") so the engine this
        emits is exactly the one admission checked."""
        from ._otr_visual_assets import _ADD_CUSTOM, _custom_models
        custom = _custom_models({"custom_models_json": custom_models_json})
        out = {}
        for slot, picked in picks.items():
            # Stripped first, as admission's _literal strips it, so an
            # API-built pick with stray spaces resolves on both sides.
            bare = picked.strip() if isinstance(picked, str) else picked
            declared = (custom.get(slot, "")
                        if isinstance(bare, str) and bare.startswith(_ADD_CUSTOM)
                        else "")
            out[slot] = declared or bare
        return out

    @staticmethod
    def _parse_custom(custom_models_json, warnings) -> dict:
        try:
            data = json.loads(custom_models_json or "{}")
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
            warnings.append("custom_models_json is not a JSON object; ignored")
        except (ValueError, TypeError):
            warnings.append("custom_models_json is not valid JSON; ignored")
        return {}

    @staticmethod
    def _role_aspects(resolved_video, effective_by_role=None):
        """Map each video ROLE to its EFFECTIVE engine's ``render_aspect`` so
        stills match the engine that actually renders. One entry PER ROLE
        (announcer_visual / music_visual / character_video). Unknown / custom /
        unresolved picks -> 'portrait' (the safe legacy look). Pure registry
        read, no side effects.

        ``effective_by_role`` is the frozen route map (chunk 1b). It is
        OPTIONAL so the many existing callers that pass only the slot map keep
        their meaning -- without it this resolves the PICKED engine exactly as
        before, which is correct for any caller that has no route to freeze."""
        def _asp_for_role(role):
            eid = _engine_for_role(resolved_video, effective_by_role, role)
            try:
                eng = _vreg.get_engine(eid)
                if getattr(eng, "render_aspect", "portrait") == "wide":
                    return "wide"
            except Exception:  # noqa: BLE001 -- unknown engine -> portrait
                pass
            return "portrait"
        return {
            "announcer_visual": _asp_for_role("announcer_visual"),
            "music_visual": _asp_for_role("music_visual"),
            "character_video": _asp_for_role("character_video"),
        }

    @staticmethod
    def _resolve_and_validate(slot, picked, custom, descriptors, warnings):
        """Resolve the sentinel + fail-closed role/engine compatibility check."""
        engine_id = picked
        is_custom = picked == ADD_CUSTOM
        if is_custom:
            engine_id = custom.get(slot, "")
            if not engine_id:
                warnings.append(
                    f"{slot} is '+ Add Custom Model' but custom_models_json has "
                    f"no '{slot}' entry; left unresolved"
                )
                return {"engine_id": "", "custom": True, "unresolved": True}

        # A RETIRED id (a stale saved graph / custom_models_json entry) fails
        # with the NAMED policy error -- never a silent resolve to another
        # engine. Runs AFTER pick/custom resolution (the pick was already
        # public/legacy-resolved by _engine_id_from_pick).
        check_retired_engine(resolve_engine_id(engine_id))

        # Validate only against engines the registry actually knows about
        # (CW-1 registry is empty -> nothing to validate; correct once adapters
        # land). A known engine that fits NONE of the slot's roles fails closed.
        known = {d["engine_id"] for d in descriptors}
        if engine_id in known:
            if _vreg.is_registered(engine_id):
                eng = _vreg.get_engine(engine_id)
                if not getattr(eng, "invocable", True):
                    reason = getattr(eng, "invocability_reason", "not runnable")
                    raise _vreg.EngineNotRunnableError(engine_id, reason, slot)

            roles = VIDEO_SLOT_ROLES[slot]
            fits_any = any(
                _rc.engine_fits_role(
                    next(d for d in descriptors if d["engine_id"] == engine_id),
                    role,
                )
                for role in roles
            )
            if not fits_any:
                raise ValueError(
                    f"OTR_VideoDirector: engine '{engine_id}' does not fit any "
                    f"role for slot '{slot}' {roles} (incompatible required "
                    f"inputs). Pick a compatible model -- no silent swap."
                )
        return {"engine_id": engine_id, "custom": is_custom}
