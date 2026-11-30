"""OTR_StableAudioTheme -- model-agnostic music-theme node (Wave 1 / 1c).

The generic theme-music surface for the opt-in v2 audio lane. It emits the three
fixed cues (opening / closing / interstitial) the EpisodeAssembler consumes, and
picks its engine from the shared audio-engine registry, dispatching FAIL-CLOSED:

Every music engine is a self-contained ``clip`` engine:

  * ``musicgen`` (``clip``; NOT the default -- see below) -> a per-cue prompt from the Meta brief
    (``_otr_music_prompt.compose_music_prompt``), a per-cue external seed
    (``_seed_to_int64(music_rng_seed, slot)``, G1), the adapter ``generate_clip``
    call, and ``pack_audio_batch`` into the AUDIO-batch contract (C-4).

Unlike the voice nodes this node has THREE AUDIO outputs, so it is self-contained
rather than built on the voice-node base; it reuses the shared
``coerce_int_seed`` / ``build_engine_combo`` helpers plus the
``compose_music_prompt`` composer. Engine libraries are lazy-imported inside
``generate``. Teardown runs in ``finally`` BEFORE the ``done`` signal (I-7).
UTF-8, no BOM, ASCII-only source.
"""
from __future__ import annotations

import gc
import logging

from ._otr_voice_node_common import build_engine_combo, coerce_int_seed
import math

from ._otr_music_prompt import (compose_brief_engine_prompt,
                                compose_music_prompt, cue_story_flavour)

#: Where a music cue's peak is allowed to sit. The same -1 dBFS the
#: delivery master uses, and the level `eng_musicgen` has always
#: peak-normalised to ("to match the legacy bus"); every other music engine
#: had no ceiling at all until 2026-09-12.
_CUE_CEILING_DBFS = -1.0
_CUE_CEILING = 10.0 ** (_CUE_CEILING_DBFS / 20.0)

log = logging.getLogger("OTR")

ROLE = "music"
# The list INPUT_TYPES shows ONLY if `_otr_engine_profiles` cannot import. Its
# index 0 is the dropdown default there, so it leads with the same shipped
# default as `_LEGACY_FIRST_ENGINES["music"]` (OTR-F003, 2026-10-15): it used to
# lead with musicgen -- the CC-BY-NC engine PBUG-20260907-04 removed as the
# default -- on exactly the broken install least able to notice.
# It is the WHOLE registry list, like the voice nodes' fallbacks (P1.1 in
# apple/TTS_VOICE_PREFLIGHT.md), so a saved sonilo / google_lyria pick still
# has its value in a degraded boot.
_LEGACY_FIRST_FALLBACK = ("stable_audio_3", "musicgen", "sonilo", "google_lyria")

# The three fixed theme cues. Durations + the per-cue prompt are composed by the
# single-source Meta-brief composer (nodes/_otr_music_prompt.compose_music_prompt),
# so music pulls period/setting/mood from the same propagating creative brief as
# every other downstream creative call -- not a local template.
_CUE_SLOTS = ("opening", "closing")


def cloud_cue_floor_reason(exc):
    """The job-scoped cloud code behind a failed cue, or "".

    Same rule as the voice, still and video funnels: only a STAMPED
    job-scoped ``CloudErrorCode`` floors. An unstamped exception is an
    ordinary crash and keeps failing LOUD.
    """
    try:
        from ._otr_shared.cloud_media_backend import cloud_job_failure_code
    except Exception:  # noqa: BLE001 -- classification is never fatal
        return ""
    code = cloud_job_failure_code(exc)
    return code.value if code is not None else ""


def floored_cue_silence(duration_s, rate):
    """Silence the LENGTH the cue was asked for.

    A music bed is the mildest of the four floors: unlike a voice line it
    carries no words, and unlike a video beat it is not what the picture is
    cut against. The cue keeps its requested duration so every downstream
    placement, caption span and assembly offset lands exactly where it would
    have -- the episode simply plays that stretch dry.

    MODULE SCOPE ON PURPOSE: a closure inside ``_render_clips`` cannot be
    imported by a test, which would have to reimplement its arithmetic inline
    and assert that against itself -- a tautology that would pass with the
    floor deleted. A helper that cannot be reached by a test is a helper
    with no coverage.
    """
    import torch
    n = max(1, int(round(float(duration_s) * float(rate))))
    return {"waveform": torch.zeros(1, 1, n), "sample_rate": int(rate)}


class StableAudioTheme:
    """Generic theme-music node. Registered as ``OTR_StableAudioTheme``.

    Engine order: ``_LEGACY_FIRST_ENGINES['music']``, whose index 0 -- the
    ``INPUT_TYPES`` default -- is ``stable_audio_3``, NOT musicgen.
    Corrected 2026-09-07 (alpha.28): this line had said "musicgen (legacy
    byte-identical default)" long after the registry order moved, and the
    SHIPPED canonical graph was still pinning musicgen to match a sentence
    rather than the code. MusicGen is CC-BY-NC, so that stale default put a
    non-commercial music bed under every episode a new user rendered.
    See PBUG-20260907-04. musicgen remains fully selectable.
    """

    DESCRIPTION = (
        "Generates opening and closing musical theme cues tailored to the episode's setting, "
        "mood, and genre from the creative brief. Dispatches cue generation to the selected audio "
        "model and outputs a batched audio tensor with a manifest for the episode assembler. "
        "Change the music engine dropdown, specify a custom music style prompt, or connect "
        "execution gates."
    )

    CATEGORY = "OldTimeRadio/audio"
    FUNCTION = "generate"
    # 720-bakeoff C3: ONE padded AUDIO batch of ALL cues + the manifest that
    # maps each batch row back to a cue (opening / closing / interstitial,
    # scifi_news_pro authored cues included). Consumers slice by manifest
    # sample_count.
    RETURN_TYPES = ("AUDIO", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("cue_audio_clips", "cue_manifest_json", "render_log", "done")
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        engines = build_engine_combo(ROLE, _LEGACY_FIRST_FALLBACK)
        return {
            "required": {
                "script_json": ("STRING", {
                    "multiline": True,
                    "default": "{}",
                    "forceInput": True,
                    "tooltip": (
                        "Frozen v2 ledger JSON from OTR_LedgerFreezeCascade. "
                        "Passed VERBATIM to the legacy engine on the batch "
                        "path; read for cue mood on the clip path."
                    ),
                }),
                "engine": (engines, {
                    "default": engines[0],
                    "tooltip": (
                        # PBUG-20260907-04 lived in THIS STRING: it kept
                        # saying MusicGen was the default for six days after
                        # the default became stable_audio_3, because the fix
                        # changed the value and not the sentence describing it.
                        "Theme-music engine. `stable_audio_3` is the shipped "
                        "default and is ungated; `musicgen` is selectable and "
                        "is noncommercial. No choice needs a Hugging Face "
                        "login. Unusable selections fail closed with a named "
                        "error."
                    ),
                }),
            },
            "optional": {
                "ledger_json": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "forceInput": True,
                    "tooltip": (
                        "Cast-locked ledger from OTR_CastLock (carries "
                        "episode_seed). Read on the clip path for the per-cue "
                        "seed; the batch path delegates the raw script_json."
                    ),
                }),
                "gate_in": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "forceInput": True,
                    "tooltip": (
                        "Optional ordering signal. Wire an upstream 'done' "
                        "here to force this node to run after it."
                    ),
                }),
                # APPENDED AT THE END ON PURPOSE (CLAUDE.md section 0):
                # `widgets_values` is positional, so a new widget may only
                # ever be added last or every saved graph silently shifts.
                "music_style": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "tooltip": (
                        "Your own music, in your own words -- 'gamelan "
                        "orchestra', 'surf rock', 'solo cello'. Applies to "
                        "every generated cue in the episode -- opening, "
                        "act-break interstitials and closing -- and only "
                        "on the listener-authored My Story bank. Blank "
                        "uses the bank's own genre: sci-fi news is Detroit "
                        "techno, media archive a jazz quartet, the "
                        "LLM-written Original Radio Drama bank salsa, "
                        "public domain Chicago house, Shakespeare an "
                        "Elizabethan consort."
                    ),
                }),
            },
            # The cloud music rows spend with the key OTR_ComfyCredential
            # stashed for this prompt (plan 0k: no V1 hidden key here).
        }

    @classmethod
    def VALIDATE_INPUTS(cls, engine=None):
        # D: local-disk only; engine/token/model checks are fail-closed on the
        # generate() path, not here, so a box-fresh graph validates clean.
        # Only the inputs named here skip ComfyUI's own list check: their
        # lists depend on what this machine has installed, and the run path
        # checks them. Every other widget is checked when the run is queued.
        # (**kwargs would switch the check off for every input.)
        return True

    # ------------------------------------------------------------------ #
    def generate(self, script_json, engine, ledger_json="", gate_in="",
                 music_style="", stereo_policy="mono_safe"):
        # CANONICAL REPLAY (campaign item 0): the cues are inside the frozen
        # master; no music model loads. The manifest is "" on purpose -- node 7
        # takes its replay branch BEFORE the cue-pair check.
        try:
            import json as _json
            from .production_ledger import replay_descriptor as _replay_descriptor
            from ._otr_resolved_request import empty_audio_batch as _empty_audio
            _rmeta = (_json.loads(ledger_json or script_json or "{}") or {}).get("meta") or {}
        except (ValueError, TypeError, ImportError, AttributeError):
            # AttributeError: a non-dict wire (the legacy parser LIST) is not a replay
            _rmeta = {}
        if _rmeta and _replay_descriptor(_rmeta):
            log.warning("[OTR_StableAudioTheme] REPLAY: pass-through, no music model")
            return (_empty_audio(), "", "replay: pass-through (frozen master)",
                    "replay:passthrough")
        from ._otr_audio_engines import (
            EngineUnusable, EngineUsabilityReason, assert_usable, get_engine,
            pack_audio_batch,
        )
        from ._otr_audio_engines.base import canonical_audio, mono_safe
        from . import _otr_cue_manifest as _CM

        render_log: list = []
        cue_rows = None   # list of per-cue dicts (clip + authored metadata)
        adapter = None
        sr = 44100
        try:
            engine = assert_usable(engine, ROLE)  # FAIL CLOSED (6-class)
            adapter = get_engine(engine)
            # S4 platform-portability (2026-07-10): theme music reads the
            # SAME CastLock ledger stamp (meta.voice_device) the voice nodes
            # do -- ONE explicit device truth per episode. Adapters without
            # a local device (sonilo/google/comfy-native SA3) ignore it.
            from ._otr_voice_node_common import _voice_device_from_ledger
            adapter.requested_device = _voice_device_from_ledger(
                ledger_json, script_json)
            interface = getattr(adapter, "interface", "clip")

            if interface == "clip":
                cue_rows, sr, lines = self._render_clips(
                    adapter, engine, script_json, ledger_json, music_style,
                )
                render_log.extend(lines)
            else:
                raise EngineUnusable(
                    engine, ROLE, EngineUsabilityReason.MALFORMED_CONFIG,
                    f"engine {engine!r} declares unsupported interface "
                    f"{interface!r} for role {ROLE!r}",
                )
        finally:
            # I-7: free single-engine residency in finally, BEFORE 'done'.
            self._teardown(adapter)

        mono = (stereo_policy == "mono_safe")
        canon = mono_safe if mono else canonical_audio

        if not cue_rows:
            # Engine produced nothing (fail-closed already raised for a bad
            # engine; this is the empty-ledger / no-cue floor). Emit the
            # canonical empty batch + an empty (but valid) manifest.
            srx = int(sr or getattr(adapter, "sample_rate", 44100) or 44100)
            cue_audio = pack_audio_batch([], sample_rate=srx, mono=mono)
            manifest_json = _CM.dumps(_CM.build_manifest(srx, []))
            n_cues = 0
        else:
            clips = [row["clip"] for row in cue_rows]
            # Exact per-cue length AFTER channel canonicalization AND the
            # batch's resample to `sr`, but BEFORE the right-pad, so a
            # consumer's [bi, :, :sample_count] slice recovers the cue with
            # ZERO padding (MF-G: no silence trim). Counting before the
            # resample was wrong for a cue at another rate: a 24 kHz cue packed
            # at 48 kHz is twice as long, and its old count cut it in half.
            from ._otr_audio_engines.base import resample_to_rate

            def _packed_length(clip):
                a = canon(clip)
                wave, rate = a["waveform"], int(a["sample_rate"])
                if rate != int(sr):
                    wave = resample_to_rate(wave, rate, int(sr))
                return int(wave.shape[-1])

            sample_counts = [_packed_length(clip) for clip in clips]
            cue_audio = pack_audio_batch(clips, sample_rate=int(sr), mono=mono)
            packed = cue_audio["waveform"]  # [B, C, max_T]

            audio_dir = self._episode_audio_dir()
            manifest_rows = []
            for bi, row in enumerate(cue_rows):
                sample_count = sample_counts[bi]
                # Slice the exact (unpadded) cue out of the packed batch and
                # persist it to the episode audio dir (canonical path first,
                # never tmp -- CLAUDE.md section 6). Byte-identical to what the
                # consumer slices at [bi, :, :sample_count].
                cue_slice = packed[bi, :, :sample_count]
                output_path = ""
                if audio_dir is not None:
                    output_path = self._write_cue_wav(
                        audio_dir, row["cue_id"], cue_slice, int(sr))
                manifest_rows.append({
                    "cue_id": row["cue_id"],
                    "batch_index": bi,
                    "sample_count": sample_count,
                    "sample_rate": int(sr),
                    "prompt": row["prompt"],
                    "prompt_sha256": _CM.prompt_sha256(row["prompt"]),
                    "cue_spec_sha256": row.get("cue_spec_sha256"),
                    "placement": row["placement"],
                    "anchor_line_id": row.get("anchor_line_id"),
                    "render_receipt": self._render_receipt(row, cue_slice, int(sr)),
                    "seed": int(row["seed"]),
                    "requested_duration_s": float(row["requested_duration_s"]),
                    "actual_duration_s": float(sample_count) / float(sr),
                    "output_path": output_path,
                })
            manifest_json = _CM.dumps(_CM.build_manifest(int(sr), manifest_rows))
            n_cues = len(manifest_rows)

        # S2 durable persistence (credits enrichment 2026-07-03): the music
        # engine had NO durable provenance path -- node 83's ``done`` output
        # is unlinked in the workflow JSON, so ``music:done:engine=...`` died
        # on the wire and the credits roll had nothing to read. Stamp the
        # delivered engine into the singleton meta and save LOUDLY (raises
        # LedgerStampError on save failure; test-mode injects in-memory only).
        from .production_ledger import stamp_durable
        stamp_durable(
            meta_updates={"music_engine": str(engine)},
            source="music_theme",
        )

        done = f"music:done:engine={engine}:cues={int(n_cues)}"
        return (cue_audio, manifest_json, "\n".join(render_log), done)

    # ------------------------------------------------------------------ #
    def _render_clips(self, adapter, engine, script_json, ledger_json,
                      music_style=""):
        """Render every cue for this episode into raw clips + metadata.

        scifi_news_pro / my_story: one clip per authored ``ledger.music[]``
        row, plus a synthesized interstitial for every ``music_inter`` line
        that no authored row anchors. Legacy lane (no ledger.music[]):
        synthesize opening, closing, and one interstitial per music_inter
        line.
        """
        from ._otr_engine_profiles import (
            assert_model_available, assert_token_for_profile, require_resolver,
        )
        from ._otr_determinism import deterministic_inference
        from ._otr_resolved_request import _seed_to_int64

        resolver = require_resolver()
        profile = resolver.resolve_casting_plan(role=ROLE, engine=engine)
        assert_token_for_profile(profile)   # MISSING_HF_TOKEN if HF-gated
        assert_model_available(profile)
        sr = int(profile.sample_rate or getattr(adapter, "sample_rate", 44100))

        led = self._load_ledger(ledger_json, script_json)
        meta = (led.get("meta") or {}) if isinstance(led, dict) else {}
        # THE TYPED STYLE RIDES ON META so it reaches `story_palette` by the one
        # route every composer already uses, rather than a second argument
        # threaded through four call sites. Blank changes nothing, which is the
        # widget's default and means "use the bank's genre".
        if str(music_style or "").strip():
            meta = dict(meta, music_style=str(music_style).strip())
        music_rows = (led.get("music") or []) if isinstance(led, dict) else []
        ledger_lines = (led.get("lines") or []) if isinstance(led, dict) else []
        music_seed_base = _seed_to_int64(
            "music_rng_seed_v1", coerce_int_seed(meta.get("episode_seed")),
        )

        cue_specs = self._resolve_cue_specs(meta, music_rows, ledger_lines)
        cue_rows = []
        log_lines = [
            f"music: rendering {len(cue_specs)} cue(s) on '{engine}' "
            f"(profile {profile.profile_id})"
        ]
        from ._otr_shared.cloud_fanout import (
            adapter_is_cloud_side, cloud_fanout_workers, run_cloud_fanout,
            snapshot_prompt_id,
        )
        cue_jobs = []
        for spec in cue_specs:
            prompt = spec["prompt"]
            duration_s = spec["requested_duration_s"]
            engine_seed = _seed_to_int64(music_seed_base, spec["seed_key"])  # G1
            # The ROW text stays the cue's identity (ledger generation_prompt,
            # cue_spec_sha256). The ENGINE hears the short form, and EVERY
            # engine hears the same one (operator, 2026-09-13: "everyone gets
            # brief" / "I want the same prompts, the same story meta brief
            # etc for each").
            #
            # There used to be a `wants_brief_prompt` fork here, and the two
            # forms had drifted in what they SAY rather than only in length:
            # the long form was built from `palette.instruments` and never
            # read `palette.idiom`, so the engines taking it never heard the
            # genre name or the tempo. Stable Audio 3, which 16 of the 17
            # shipped graphs actually run, was one of them -- it got "Roland
            # TR-909 drum machine, deep analog sub bass, ..." with no "Detroit
            # techno at 128 BPM" anywhere in it, while MusicGen (not the
            # shipped default) was the only engine receiving the two strongest
            # genre signals. That inverted the palette file's own 2026-09-12
            # measurement, which found a named BPM is answered accurately.
            #
            # An AUTHORED row is still the operator's own words and is carried
            # verbatim; only the derived form is composed.
            # The placement is passed so the three cues do not collapse into
            # one identical string: an AUTHORED row is already per-cue, but a
            # DERIVED one reads nothing else that varies by cue.
            engine_prompt = compose_brief_engine_prompt(
                meta, prompt if spec.get("authored") else "",
                cue_id=spec["placement"],
                story_flavour=cue_story_flavour(led, spec))
            cue_jobs.append({
                "job_id": str(spec.get("cue_id") or spec.get("placement") or ""),
                "spec": spec,
                "prompt": prompt,
                "duration_s": duration_s,
                "engine_seed": engine_seed,
                "engine_prompt": engine_prompt,
            })

        def _forward_one_music_cue(job):
            # G1: scope determinism + seed/restore around the single forward
            # (non-strict; bit_exact is gated on the F pilot -- see voice path).
            engine_seed = job["engine_seed"]
            engine_prompt = job["engine_prompt"]
            spec = job["spec"]
            with deterministic_inference(engine_seed, warn_only=True):
                return adapter.generate_clip(
                    engine_prompt.text, job["duration_s"], engine_seed,
                    placement=spec["placement"],
                    negative_prompt=engine_prompt.negative)

        workers = cloud_fanout_workers()
        fan_ok = (
            adapter_is_cloud_side(adapter)
            and workers > 1
            and len(cue_jobs) > 1
        )
        clips_by_id = {}
        floored_cues = []
        if fan_ok:
            log_lines.append(
                "music: cloud fan-out %d cue(s), workers=%d; assemble stays cue order"
                % (len(cue_jobs), min(workers, len(cue_jobs))))
            outcome = run_cloud_fanout(
                cue_jobs,
                item_id=lambda j: j["job_id"],
                execute=_forward_one_music_cue,
                workers=min(workers, len(cue_jobs)),
                prompt_id=snapshot_prompt_id())
            for job in cue_jobs:
                jid = job["job_id"]
                if jid in outcome.errors:
                    # A FAILED CUE COSTS ONE CUE, NOT THE EPISODE (operator
                    # 2026-09-16). Every other cue in this wave is already
                    # requested and already PAID FOR, and music has no cache at
                    # all, so raising here re-bought every one on the next run
                    # -- on top of every TTS line before it. Only a stamped
                    # job-scoped verdict floors; an ordinary crash still fails
                    # loud below.
                    _why = cloud_cue_floor_reason(outcome.errors[jid])
                    if _why:
                        clips_by_id[jid] = floored_cue_silence(
                            job["duration_s"], sr)
                        floored_cues.append((jid, _why))
                        log.error(
                            "[OTR music] CUE FLOOR %s [%s] -- the provider "
                            "returned no bed for this cue; %.2fs of silence "
                            "holds its place so the episode still assembles. "
                            "%s", jid, _why, float(job["duration_s"]),
                            outcome.errors[jid])
                        continue
                    raise outcome.errors[jid]
                if jid not in outcome.results:
                    raise RuntimeError(
                        "cloud music fan-out never rendered cue %s" % jid)
                clips_by_id[jid] = outcome.results[jid]
        else:
            # THE SERIAL PATH FLOORS TOO (2026-09-16 review). `fan_ok` requires
            # more than one cue, so an episode with a SINGLE cue -- an ordinary
            # shape, not an edge case -- always comes through here, and
            # `generate()` has only a `finally`: without this try/except one
            # refused bed would kill the whole render, TTS and all, on exactly
            # the lane this work exists to protect.
            for job in cue_jobs:
                jid = job["job_id"]
                try:
                    clips_by_id[jid] = _forward_one_music_cue(job)
                except Exception as exc:  # noqa: BLE001 -- split verdict/crash
                    _why = cloud_cue_floor_reason(exc)
                    if not _why:
                        raise
                    clips_by_id[jid] = floored_cue_silence(
                        job["duration_s"], sr)
                    floored_cues.append((jid, _why))
                    log.error(
                        "[OTR music] CUE FLOOR %s [%s] -- the provider "
                        "returned no bed for this cue; %.2fs of silence holds "
                        "its place so the episode still assembles. %s",
                        jid, _why, float(job["duration_s"]), exc)

        if floored_cues:
            log.error(
                "[OTR music] %d of %d cue(s) FLOORED -- silence holds their "
                "place and the episode still assembles. These cues have no "
                "bed: %s", len(floored_cues), len(cue_jobs),
                ", ".join("%s[%s]" % (cid, why) for cid, why in floored_cues))
        for job in cue_jobs:
            spec = job["spec"]
            engine_prompt = job["engine_prompt"]
            duration_s = job["duration_s"]
            clip = clips_by_id[job["job_id"]]
            clip, ceiling = self._ceiling_the_cue(clip, spec["cue_id"])
            cue_rows.append({
                "cue_id": spec["cue_id"],
                "placement": spec["placement"],
                "engine_prompt": engine_prompt.text,
                "negative_prompt": engine_prompt.negative,
                "palette_key": engine_prompt.palette_key,
                "engine_receipt": (
                    dict(clip.get("receipt") or {})
                    if isinstance(clip, dict) and isinstance(clip.get("receipt"), dict)
                    else {}),
                "prompt": job["prompt"],
                "seed": int(job["engine_seed"]),
                "requested_duration_s": float(duration_s),
                "anchor_line_id": spec.get("anchor_line_id"),
                "cue_spec_sha256": spec.get("cue_spec_sha256"),
                "clip": clip,
            })
            log_lines.append(
                f"  [{spec['cue_id']}/{spec['placement']}] "
                f"{duration_s:.0f}s at {sr} Hz")
        return cue_rows, sr, log_lines

    # ------------------------------------------------------------------ #
    def _resolve_cue_specs(self, meta, music_rows, ledger_lines=None):
        """Build the ordered cue-spec list. scifi_news_pro (authored music[]) vs legacy
        (synthesize opening/closing plus one interstitial per music_inter line)."""
        from ._otr_music_prompt import CUE_DURATIONS, compose_music_prompt
        from .production_ledger import music_cue_spec_sha256

        specs: list = []
        if music_rows:
            for row in music_rows:
                cue_id = str(row.get("cue_id") or "").strip()
                if not cue_id:
                    continue
                placement = self._canonical_placement(row.get("placement"), cue_id)
                prompt = row.get("generation_prompt") or row.get("description") or ""
                # WHOSE WORDS ARE THESE. Recorded here because this is the only
                # place that can still tell: below, an authored prompt and a
                # composed one are both just `spec["prompt"]`. The brief form
                # for MusicGen has to keep an author's line and must not keep a
                # composed row, which is 300+ characters of the thing it exists
                # to shorten.
                authored = bool(str(prompt).strip())
                if authored:
                    dur = row.get("target_duration_s")
                    duration_s = (
                        float(dur)
                        if isinstance(dur, (int, float)) and float(dur) > 0.0
                        else float(CUE_DURATIONS[placement])
                    )
                else:
                    # Authored row with no prompt: compose from the brief by
                    # placement (MF-B: map placement -> canonical cue so
                    # compose_music_prompt never KeyErrors on inter_NN).
                    prompt, duration_s = compose_music_prompt(meta, placement)
                specs.append({
                    "cue_id": cue_id,
                    "placement": placement,
                    "prompt": str(prompt),
                    "authored": authored,
                    "requested_duration_s": float(duration_s),
                    "seed_key": cue_id,
                    "anchor_line_id": row.get("anchor_line_id"),
                    "cue_spec_sha256": (
                        row.get("cue_spec_sha256")
                        or music_cue_spec_sha256(row)
                    ),
                })
            anchored = {
                str(row.get("anchor_line_id") or "")
                for row in music_rows
                if (
                    self._canonical_placement(
                        row.get("placement"), row.get("cue_id"),
                    ) == "interstitial"
                    and row.get("anchor_line_id")
                )
            }
            unmatched = [
                line_id for line_id in self._music_inter_line_ids(ledger_lines)
                if line_id not in anchored
            ]
            self._append_interstitial_specs(specs, meta, unmatched)
        else:
            role_lines: dict[str, list[str]] = {
                "music_open": [], "music_inter": [], "music_close": [],
            }
            for line in ledger_lines or []:
                if not isinstance(line, dict):
                    continue
                role = str(line.get("speaker_role") or "")
                line_id = str(line.get("line_id") or "")
                if role in role_lines and line_id:
                    role_lines[role].append(line_id)
            # Bookend anchors only: _CUE_SLOTS is opening/closing, and the
            # music_inter lines become cues in _append_interstitial_specs below.
            anchor_by_slot = {
                "opening": (
                    role_lines["music_open"][0]
                    if role_lines["music_open"] else None
                ),
                "closing": (
                    role_lines["music_close"][-1]
                    if role_lines["music_close"] else None
                ),
            }
            for slot in _CUE_SLOTS:
                prompt, duration_s = compose_music_prompt(meta, slot)
                anchor_line_id = anchor_by_slot[slot]
                cue_spec_sha256 = music_cue_spec_sha256({
                    "generation_prompt": prompt,
                    "target_duration_s": float(duration_s),
                    "placement": slot,
                    "anchor_line_id": anchor_line_id,
                })
                specs.append({
                    "cue_id": slot,
                    "placement": slot,
                    "prompt": prompt,
                    "requested_duration_s": float(duration_s),
                    "seed_key": slot,
                    "anchor_line_id": anchor_line_id,
                    "cue_spec_sha256": cue_spec_sha256,
                })
            self._append_interstitial_specs(
                specs, meta, role_lines["music_inter"],
            )
        return specs

    @staticmethod
    def _music_inter_line_ids(ledger_lines):
        ids = []
        for line in ledger_lines or []:
            if not isinstance(line, dict):
                continue
            if str(line.get("speaker_role") or "") != "music_inter":
                continue
            line_id = str(line.get("line_id") or "")
            if line_id:
                ids.append(line_id)
        return ids

    def _append_interstitial_specs(self, specs, meta, line_ids):
        """Synthesize one interstitial cue per unanchored music_inter line."""
        from ._otr_music_prompt import compose_music_prompt
        from .production_ledger import music_cue_spec_sha256

        existing_ids = {str(spec.get("cue_id") or "") for spec in specs}
        n = 1
        for line_id in line_ids:
            while f"inter_{n:02d}" in existing_ids:
                n += 1
            cue_id = f"inter_{n:02d}"
            slot = "interstitial"
            prompt, duration_s = compose_music_prompt(meta, slot)
            cue_spec_sha256 = music_cue_spec_sha256({
                "generation_prompt": prompt,
                "target_duration_s": float(duration_s),
                "placement": slot,
                "anchor_line_id": line_id,
            })
            specs.append({
                "cue_id": cue_id,
                "placement": slot,
                "prompt": prompt,
                "requested_duration_s": float(duration_s),
                "seed_key": cue_id,
                "anchor_line_id": line_id,
                "cue_spec_sha256": cue_spec_sha256,
            })
            existing_ids.add(cue_id)
            n += 1

    @staticmethod
    def _canonical_placement(placement, cue_id):
        """Map an authored placement / cue_id to one of opening/closing/
        interstitial (MF-B: the composer + CUE_DURATIONS tables are keyed on
        these, so inter_NN must resolve to 'interstitial')."""
        from ._otr_cue_manifest import canonical_placement
        return canonical_placement(placement, cue_id)

    # ------------------------------------------------------------------ #
    def _load_ledger(self, *sources):
        """Full ledger dict from the first parseable source (empty on miss)."""
        from . import _otr_ledger_consumers as _OTRLC

        for src in sources:
            if not (src or "").strip():
                continue
            try:
                return _OTRLC.load_ledger(src)
            except Exception:  # noqa: BLE001 -- fall back to the neutral default
                continue
        return {}

    @staticmethod
    def _episode_audio_dir():
        """The in-flight episode audio dir (the ledger's parent), created if
        needed. None when headless / no ledger is in flight."""
        import pathlib

        try:
            from . import _otr_ledger as _OTRL  # type: ignore
            lp = _OTRL.in_flight_ledger_path()
            if lp is not None:
                d = pathlib.Path(lp).parent
                d.mkdir(parents=True, exist_ok=True)
                return d
        except Exception:  # noqa: BLE001
            return None
        return None

    @staticmethod
    def _ceiling_the_cue(clip, cue_id):
        """Take a cue's overshoot out before anything downstream sees it.

        THE ONE OWNER OF THE MUSIC BUS'S CEILING, and it had none until
        2026-09-12. ComfyUI's `VAEDecodeAudio` pins a Stable Audio render's
        RMS near -14 dBFS but says nothing about its PEAK, `eng_musicgen`
        peak-normalises to -1 dBFS while no other music engine does, and
        `_write_cue_wav` below casts to int16 with a hard clip. Measured on
        this box: 280 of 1,984 cue wavs (14%) carry more than four clipped
        samples, worst 4,710 -- audible distortion in one episode in seven.

        A CEILING, NOT A NORMALISATION: a cue already under the ceiling is
        returned untouched, so the music's level against the dialogue is
        unchanged and no quiet cue is made loud. A LIMITER, not a whole-cue
        scale, so one spike cannot drag ten seconds of music down with it --
        `scene_sequencer._limit_peaks` is the same tool the delivery master
        uses, imported rather than re-implemented (the master mux sets the
        precedent for reaching into the sequencer for its audio helpers).

        Returns ``(clip, info)``; a failure to limit returns the clip
        untouched, because a ceiling is worth having and never worth an
        episode.
"""
        import torch

        waveform = clip.get("waveform") if isinstance(clip, dict) else None
        if waveform is None:
            return clip, {"engaged": False}
        try:
            try:
                from .scene_sequencer import _limit_peaks
            except ImportError:  # pragma: no cover -- flat (sys.path) load
                from scene_sequencer import _limit_peaks  # type: ignore
            sample_rate = int(clip.get("sample_rate") or 44100)
            before = float(torch.nan_to_num(
                waveform, nan=0.0, posinf=0.0, neginf=0.0).abs().max())
            limited, info = _limit_peaks(waveform, _CUE_CEILING, sample_rate)
        except Exception as exc:  # noqa: BLE001 -- never cost a cue
            log.warning("[OTR.music] cue %s: the ceiling could not be applied "
                        "(%s); shipping the cue as the engine returned it", cue_id, exc)
            return clip, {"engaged": False}
        if not info.get("engaged"):
            return clip, info
        log.info("[OTR.music] cue %s peaked %+.2f dBFS -- limited to %.1f dBFS "
                 "(max reduction %.1f dB, engaged %.1f%%). The engine sets no "
                 "ceiling and the wav writer clips; this is where that stops.",
                 cue_id, 20.0 * math.log10(max(before, 1e-12)), _CUE_CEILING_DBFS,
                 info.get("max_reduction_db", 0.0),
                 100.0 * float(info.get("engaged_fraction", 0.0)))
        out = dict(clip)
        out["waveform"] = limited
        return out, info

    @staticmethod
    def _render_receipt(row, waveform, sample_rate):
        """What the engine actually heard and did for this cue, plus the peak
        facts of what came back -- the receipt the ledger carries so a
        listening verdict can be traced to a prompt, a seed and a window
        (operator 2026-09-11: "the music needs to be improved"). Best-effort:
        a failure to measure is a receipt with nulls, never a lost cue."""
        receipt = {
            "engine_prompt": str(row.get("engine_prompt") or ""),
            "negative_prompt": str(row.get("negative_prompt") or ""),
            "palette_key": str(row.get("palette_key") or ""),
            "params": dict(row.get("engine_receipt") or {}),
            "sample_rate": int(sample_rate),
            "peak_dbfs": None,
            "clipped_samples": None,
        }
        try:
            import math
            import numpy as np
            arr = (waveform.detach().cpu().numpy()
                   if hasattr(waveform, "detach") else np.asarray(waveform))
            arr = np.nan_to_num(np.asarray(arr, dtype=np.float64),
                                nan=0.0, posinf=0.0, neginf=0.0)
            peak = float(np.max(np.abs(arr))) if arr.size else 0.0
            receipt["peak_dbfs"] = (round(20.0 * math.log10(peak), 2)
                                    if peak > 0.0 else None)
            receipt["clipped_samples"] = int(np.count_nonzero(np.abs(arr) >= 1.0))
        except Exception:  # noqa: BLE001 -- a receipt never costs a cue
            pass
        return receipt

    @staticmethod
    def _write_cue_wav(audio_dir, cue_id, waveform, sample_rate):
        """Write one cue's (unpadded) waveform to a 16-bit PCM wav in the
        episode audio dir. Returns the path, or "" on failure (best-effort --
        the manifest still carries the in-memory batch)."""
        import pathlib
        import wave

        import numpy as np

        try:
            arr = (
                waveform.detach().cpu().numpy()
                if hasattr(waveform, "detach") else np.asarray(waveform)
            )
            arr = np.atleast_2d(arr)          # [C, T]
            if arr.ndim > 2:
                arr = arr.reshape(arr.shape[-2], arr.shape[-1])
            # NON-FINITE GUARD, and it is the source-most point OTR owns.
            #
            # 2026-09-07, Mac mini M4: Stable Audio 3 running on `mps` returned
            # a waveform containing NaN. Cast straight to int16 that is silent
            # garbage -- numpy only mutters `RuntimeWarning: invalid value
            # encountered in cast` -- and the NaN then travelled the whole
            # chain: music cue WAV -> EpisodeAssembler -> master WAV ->
            # video_engine, where the CRT visualizer derives `vol`/`signal`
            # from the audio and died on
            #     grid_alpha = max(6, int((15 + vol * 25) * ...))
            #     ValueError: cannot convert float NaN to integer
            # A single bad sample thereby destroyed a 14-minute render at its
            # final step, and blamed the video engine for an audio fault.
            #
            # Sanitising HERE keeps every downstream consumer clean with one
            # guard, and matches what scene_sequencer.py already does at its own
            # boundaries (np.isfinite checks at :491, :503, :520).
            #
            # It is deliberately LOUD: a non-finite sample means generation
            # misbehaved upstream of this writer. On Apple Silicon a 100% NaN
            # cue was traced to OTR's own determinism wrapper meeting an MPS
            # `baddbmm` bug, not to the model (PBUG-20260907-09b). Silence
            # would hide a fault behind slightly-wrong audio, which is the
            # worst shape this can take.
            _nonfinite = int(np.count_nonzero(~np.isfinite(arr)))
            if _nonfinite:
                log.warning(
                    "[OTR.sa3] cue %s: %d non-finite sample(s) of %d (%.4f%%) "
                    "from the generator -- replaced with silence. The audio is "
                    "usable but WRONG at those samples; the fault is upstream "
                    "of this writer. On Apple Silicon see "
                    "https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/"
                    "main/apple/MAC_LESSONS_LEARNED.md.",
                    cue_id, _nonfinite, int(arr.size),
                    100.0 * _nonfinite / max(1, int(arr.size)),
                )
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            pcm = (arr * 32767.0).clip(-32768, 32767).astype(np.int16)
            n_ch = int(pcm.shape[0])
            interleaved = pcm.T.copy(order="C")   # (T, C) for WAV
            safe = "".join(
                c if (c.isalnum() or c in "._-") else "_" for c in str(cue_id)
            )
            path = str(pathlib.Path(audio_dir) / f"music_cue_{safe}.wav")
            with wave.open(path, "wb") as wav_f:
                wav_f.setnchannels(n_ch)
                wav_f.setsampwidth(2)             # 16-bit
                wav_f.setframerate(int(sample_rate))
                wav_f.writeframes(interleaved.tobytes())
            return path
        except Exception:  # noqa: BLE001
            return ""

    # ------------------------------------------------------------------ #
    @staticmethod
    def _teardown(adapter):
        """I-7 teardown: unload local engines + free VRAM. Best-effort.

        Cloud music adapters declare ``native=False`` and have no local model
        residency, so do not import torch / touch CUDA for those routes.
        """
        try:
            if adapter is not None and hasattr(adapter, "unload"):
                adapter.unload()
        except Exception:  # noqa: BLE001
            pass
        try:
            gc.collect()
            if adapter is not None and getattr(adapter, "native", True) is False:
                return
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
