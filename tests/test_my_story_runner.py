"""The My Story runner: the pass graph, and the ledger it hands downstream.

Driven by canned slot functions rather than a model, so what is under test is
the LANE -- pass order and slot routing, whether the person's requirements
survive into the finished rows, and whether the ledger it produces satisfies
the contracts the freeze and the voice bus already enforce.

It uses the REAL production ledger against a tmp output root: a fake ledger
would happily accept rows the real one normalizes away, and the row shape is
most of what this runner is responsible for.

CPU only, no model, no network. UTF-8 no BOM.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nodes import _otr_my_story as MS  # noqa: E402
from nodes import _otr_story_input as SI  # noqa: E402
from nodes import _otr_story_routing as RT  # noqa: E402


@pytest.fixture(autouse=True)
def _tmp_output(tmp_path, monkeypatch):
    monkeypatch.setenv("OTR_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("OTR_EPISODE_SEED", "12345")
    yield


# ---------------------------------------------------------------------------
# canned artifacts
# ---------------------------------------------------------------------------

def _interpretation(planned=2, exclusive=False, named=("Ada", "Tom")):
    return {
        "requirements": [
            {"id": "r1", "text": "Ada is the keeper", "kind": "cast",
             "source_field": "characters", "strength": "required"},
        ],
        "named_cast": [
            {"name": n, "notes": "", "stated_gender": "female" if n == "Ada" else "",
             "speaking": True, "required": True} for n in named
        ],
        "cast_plan": {"requested": 2, "planned": planned,
                      "exclusive": exclusive, "reason": "as asked"},
        "setting_brief": "a rock light",
        "assumptions": ["the year is unstated; the story reads as 1890s"],
        "conflicts": [],
    }


def _treatment(acts=1, cast=("Ada", "Tom")):
    return {
        "title": "The Fog Bell",
        "logline": "A keeper hears a voice in the fog.",
        "dramatic_question": "Is anyone out there?",
        "setting": "a rock lighthouse",
        "time_of_day": "midnight",
        "cast": [
            {"name": n, "role": "lead", "appearance": "%s, at the light" % n,
             "gender": "female" if n == "Ada" else "male",
             "age_band": "30s", "register": "plain", "timbre": "warm"}
            for n in cast
        ],
        "acts": [
            {"n": i + 1, "purpose": "turn %d" % (i + 1),
             "scene_setting": "the lamp room", "turns": ["a", "b"],
             "ending_state": "unresolved"} for i in range(acts)
        ],
        "ending": "the bell answers",
    }


def _act(n=1, speakers=("Ada", "Tom")):
    lines = []
    for i, s in enumerate(speakers):
        lines.append({"speaker": s, "text": "Line %d from %s." % (i + 1, s)})
    lines.append({"speaker": speakers[0], "text": "And one more."})
    return {"n": n, "scene_setting": "the lamp room", "lines": lines}


def _frame(attribution, inter=0):
    return {
        "announcer_intro": ["Good evening.", attribution],
        "announcer_outro": ["That was our story."],
        "coda": "Until next time.",
        "music_open": "low strings over a foghorn",
        "music_close": "a single bell, fading",
        "music_inter": ["a held note" for _ in range(inter)],
    }


class Slots:
    """Canned slot functions that record which slot each pass used."""

    def __init__(self, author="A. Listener", acts=1, cast=("Ada", "Tom"),
                 inter=0, interpretation=None):
        self.calls = []
        self.prompts = []
        self._acts = acts
        self._cast = cast
        self._inter = inter
        self._attr = SI.attribution_sentence(author)
        self._interp = interpretation or _interpretation()
        self._act_seen = 0

    def _answer(self, messages):
        system = messages[0]["content"] if messages else ""
        if "Check and rewrite the supplied draft" in system:
            return json.dumps(json.loads(messages[1]["content"])["draft"])
        if "work out what they actually want" in system:
            return json.dumps(self._interp)
        if "radio dramatist" in system:
            return json.dumps(_treatment(self._acts, self._cast))
        if "one act of a radio drama" in system:
            self._act_seen += 1
            return json.dumps(_act(self._act_seen, self._cast))
        if "announcer's frame" in system:
            return json.dumps(_frame(self._attr, self._inter))
        raise AssertionError("unexpected system prompt: %r" % system[:80])

    def creative(self, messages, *, temperature=0.0, max_new_tokens=None, **kw):
        self.calls.append(("creative", messages[0]["content"][:40]))
        self.prompts.append(messages)
        return self._answer(messages)

    def technical(self, messages, *, temperature=0.0, max_new_tokens=None, **kw):
        self.calls.append(("technical", messages[0]["content"][:40]))
        self.prompts.append(messages)
        return self._answer(messages)


def _run(slots, *, author="A. Listener", act_count=1, num_characters=2,
         include_act_breaks=True, idea="a keeper hears a voice",
         characters="Ada, the keeper. Tom.", raw_num_characters=None,
         house_source=False, episode_language=None):
    from nodes import production_ledger as PL

    raw_requested = num_characters if raw_num_characters is None else raw_num_characters
    fields = SI.capture_raw(idea=idea, characters=characters, author=author)
    if house_source:
        policy = SI.StoryInputPolicy(
            mode=SI.INPUT_MODE_USER_FIELDS, bank_id="my_story")
        assert SI.would_apply_default_story(fields, policy)
        fields = SI.with_default_story(fields, policy)
    bundle = SI.build_bundle(
        fields,
        SI.StoryRequest(num_characters=raw_requested, act_count=str(act_count),
                        include_act_breaks=include_act_breaks,
                        source_bank_requested="my_story",
                        visual_style_requested="viz_camera"),
    )
    resolved = {
        "act_count": act_count,
        "include_act_breaks": include_act_breaks,
        "num_characters": num_characters,
        "creative_writing_model": "test-creative",
        "technical_model": "test-technical",
        "lemmy_force": None,
        "source_meta": {
            "kind": "user_story",
            "story_input": bundle.as_dict(),
            "draft_digest": bundle.digest,
            "requested_num_characters": raw_requested,
            "story_author": bundle.normalized.author,
            "house_source": house_source,
        },
    }
    led = PL.new_ledger(episode_id=None)
    if episode_language is not None:
        led.data.setdefault("meta", {})["episode_language"] = episode_language
    parts = MS.run_my_story_episode(
        payload={}, pack=RT.resolve_story_pack("my_story"), resolved=resolved,
        led=led, meta=led.data.setdefault("meta", {}),
        creative_fn=slots.creative, technical_fn=slots.technical,
        slot_scheduler=None,
        source_bank_row=RT.require_runnable_bank("my_story"),
        episode_root=None, episode_id=led.episode_id,
    )
    return led, parts


# ---------------------------------------------------------------------------
# the pass graph
# ---------------------------------------------------------------------------

def test_the_passes_run_in_order_on_the_declared_slots():
    """Interpretation is TECHNICAL (extraction); the writing is CREATIVE."""
    slots = Slots()
    _run(slots)
    kinds = [slot for slot, _ in slots.calls]
    assert kinds[:2] == ["technical", "technical"]  # interpretation and its correction
    assert kinds[2:] == ["creative"] * (len(kinds) - 2)


def test_one_call_per_act():
    slots = Slots(acts=3, inter=2)
    _run(slots, act_count=3)
    act_calls = [c for c in slots.calls if "one act of a radio drama" in c[1]
                 or "act" in c[1].lower()]
    # interpretation + treatment + 3 acts + frame
    assert len(slots.calls) == 12, slots.calls  # six author calls, six combined corrections


def test_the_house_story_keeps_every_source_rewrite_and_fills_the_ledger():
    """A blank roll tells the author's own story (DEFAULT_STORY), and it is
    held to its source exactly like typed fields (operator, 2026-10-20: the
    approved demo of it ran with the rewrites on)."""
    slots = Slots()
    led, _ = _run(slots, idea="", characters="", author="", house_source=True)
    story = led.data["meta"]["my_story"]
    assert story["house_source"] is True
    assert led.data["meta"]["source_meta"]["house_source"] is True
    assert story["source_rewrites"]
    assert any("Check and rewrite" in prompt[0]["content"] for prompt in slots.prompts)
    assert len(slots.calls) == 8, slots.calls  # four author calls, four corrections
    assert story["notes"][0].startswith("House DEFAULT_STORY")
    assert "no creative fields were typed" in story["notes"][0]
    assert led.data["lines"]
    assert led.data["cast"]
    assert led.data["beats"]


def test_no_source_is_fetched_and_no_spark_is_drawn():
    """The person's words are the whole source. Nothing else is consulted."""
    slots = Slots()
    led, _ = _run(slots)
    meta = led.data["meta"]
    assert meta.get("news") is None
    assert "spark_atoms" not in json.dumps(meta)
    assert meta["my_story"]["draft_digest"]


# ---------------------------------------------------------------------------
# what the person asked for survives
# ---------------------------------------------------------------------------

def test_the_named_cast_reaches_the_finished_cast_rows():
    slots = Slots()
    led, _ = _run(slots)
    names = {r["name"] for r in led.data["cast"]}
    assert {"Ada", "Tom"} <= names


def test_a_stated_gender_is_carried_and_never_guessed_from_a_name():
    slots = Slots()
    led, _ = _run(slots)
    ada = next(r for r in led.data["cast"] if r["name"] == "Ada")
    assert ada["gender"] == "female"


def test_selected_and_delivered_counts_match_while_plan_remains_evidence():
    slots = Slots(cast=("Ada", "Tom", "Mabel"),
                  interpretation=_interpretation(planned=2, exclusive=True))
    led, _ = _run(slots, num_characters=3)
    counts = led.data["meta"]["my_story"]["counts"]
    assert counts["planned_characters"] == 2
    assert counts["requested_characters"] == counts["actual_characters"] == 3
    assert led.data["meta"]["cast_contract"]["num_characters_locked"] == 3


def test_the_assumptions_the_model_made_are_kept_on_the_ledger():
    slots = Slots()
    led, _ = _run(slots)
    interp = led.data["meta"]["my_story"]["interpretation"]
    assert interp["assumptions"], "a material assumption must be recorded"


# ---------------------------------------------------------------------------
# attribution
# ---------------------------------------------------------------------------

def test_the_attribution_sentence_is_spoken_verbatim():
    slots = Slots(author="Jeffrey Brick")
    led, _ = _run(slots, author="Jeffrey Brick")
    spoken = " ".join(r["text"] for r in led.data["lines"]
                      if r.get("speaker_role") == "announcer")
    assert "Tonight's story is by Jeffrey Brick." in spoken


def test_an_unattributed_story_says_a_listener_and_names_nobody():
    slots = Slots(author="")
    led, _ = _run(slots, author="")
    spoken = " ".join(r["text"] for r in led.data["lines"]
                      if r.get("speaker_role") == "announcer")
    assert SI.ANONYMOUS_ATTRIBUTION in spoken
    receipt = led.data["meta"]["my_story"]["attribution"]
    assert receipt["author"] == ""


def test_missing_frame_credit_is_appended_once_without_retry():
    from nodes._otr_content_authorship import validate_receipt
    class MissingCredit(Slots):
        def _answer(self, messages):
            if "announcer's frame" in messages[0]["content"]:
                return json.dumps({"announcer_outro": ["Good night."]})
            return super()._answer(messages)
    slots = MissingCredit()
    led, _ = _run(slots)
    text = " ".join(row.get("text", "") for row in led.data["lines"])
    assert text.count(slots._attr) == 1
    assert len(slots.calls) == 8  # four author calls and four source operations
    assert slots._attr not in str(led.data["meta"]["my_story"]["frame_proposal"])
    validate_receipt(led.data)


def test_every_line_carries_a_role_the_freeze_accepts():
    from nodes._otr_ledger_freeze import ALLOWED_SPEAKER_ROLES

    slots = Slots(acts=2, inter=1)
    led, _ = _run(slots, act_count=2)
    for row in led.data["lines"]:
        assert row["speaker_role"] in ALLOWED_SPEAKER_ROLES, row


@pytest.mark.parametrize("acts", [1, 2, 3, 6])
@pytest.mark.parametrize("breaks", [True, False])
def test_the_music_cues_anchor_to_real_sentinel_rows(acts, breaks):
    from nodes import _otr_freeze_cascade as LFC
    from nodes._otr_writer_tail import _stamp_story_style_receipt

    slots = Slots(acts=acts, inter=acts - 1)
    led, parts = _run(slots, act_count=acts, include_act_breaks=breaks)
    wanted = acts - 1 if breaks else 0
    authored_prompts = [p for p in slots.prompts if not p[0]["content"].startswith("Check and rewrite")]
    for messages in authored_prompts[:2]:
        assert "music cues between acts: %d" % wanted in messages[1]["content"].lower()
    assert "Interstitial cues wanted: %d." % wanted in slots.prompts[-1][1]["content"]
    interstitials = [c for c in led.data["music"] if c["placement"] == "interstitial"]
    assert len(interstitials) == wanted
    assert [c["anchor_line_id"].split("_music")[0] for c in interstitials] == [
        "shot_%03d" % n for n in range(1, wanted + 1)
    ]
    # Normal metadata supplied by the writer tail at this component boundary.
    led.data["meta"]["episode_title"] = parts.final_title_override
    _stamp_story_style_receipt(led.data["meta"], contract=None, scaffold_enabled=False)
    line_ids = {r["line_id"] for r in led.data["lines"]}
    by_id = {r["line_id"]: r for r in led.data["lines"]}
    placements = set()
    for cue in led.data["music"]:
        assert cue["anchor_line_id"] in line_ids, cue
        assert by_id[cue["anchor_line_id"]]["beat_id"] is None
        placements.add(cue["placement"])
    expected = {"opening", "closing"}
    if breaks and acts > 1:
        expected.add("interstitial")
    assert expected == placements
    before_lines = json.loads(json.dumps(led.data["lines"]))
    before_cues = json.loads(json.dumps(led.data["music"]))
    def no_model(*args, **kwargs):
        pytest.fail("read-only freeze must not acquire a model")
    disposition = LFC.run_freeze_cascade(no_model, led)
    assert disposition.verdict in ("frozen_clean", "frozen_with_warns"), (
        disposition.gap_audit_pre)
    assert disposition.gap_audit_pre.errors == []
    leftover = [
        w for w in disposition.gap_audit_pre.warnings
        if "assigned by OTR_CastLock post-freeze" not in w
    ]
    assert leftover == []
    assert led.data["lines"] == before_lines
    assert led.data["music"] == before_cues
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    assert saved["meta"]["freeze_verdict"] in (
        "frozen_clean", "frozen_with_warns")


def test_no_interstitial_cue_when_act_breaks_are_off():
    slots = Slots(acts=2, inter=0)
    led, _ = _run(slots, act_count=2, include_act_breaks=False)
    placements = {c["placement"] for c in led.data["music"]}
    assert "interstitial" not in placements


def test_consecutive_lines_from_one_speaker_become_one_turn():
    """A beat is a continuous turn; splitting it would hand the voice bus two
    clips where the audience hears one person still talking."""
    slots = Slots()
    led, _ = _run(slots)
    for beat in led.data["beats"]:
        assert len(beat["line_ids"]) == 1
    character_rows = [r for r in led.data["lines"]
                      if r.get("speaker_role") == "character"]
    speakers = [r["speaker"] for r in character_rows]
    assert all(a != b for a, b in zip(speakers, speakers[1:])), speakers


def test_writer_leaves_character_voice_identity_empty():
    """CastLock owns the larynx. A pending My Story ledger must not already
    credit Bark -- that leftover is what lime Stomp/Tiptoe/Whiskers showed."""
    slots = Slots()
    led, _ = _run(slots)
    spoken = [r for r in led.data["cast"] if r.get("name") != "ANNOUNCER"]
    assert spoken
    for row in spoken:
        assert not str(row.get("voice_preset") or "").startswith("v2/"), row
        assert row.get("tts_model") != "bark", row


def test_the_authorship_receipt_validates_against_the_finished_rows():
    """This is what the read-only freeze re-verifies instead of rewriting."""
    from nodes._otr_content_authorship import validate_receipt

    slots = Slots()
    led, _ = _run(slots)
    validate_receipt(led.data)


def test_the_readonly_freeze_accepts_the_assembled_ledger():
    from nodes import _otr_freeze_cascade as LFC

    slots = Slots()
    led, _ = _run(slots)
    policy = LFC.resolve_freeze_policy(led.data["meta"])
    assert policy.name == "content_owned_readonly"
    assert LFC._readonly_structural_validation(led.data) == []


def test_the_word_counts_are_stamped_as_telemetry_only():
    slots = Slots()
    led, _ = _run(slots)
    budget = led.data["meta"]["word_budget"]
    assert budget["owner"] == "my_story"
    assert budget["policy"] == "actual_count_only"
    assert budget["target_status"] == "not_requested"


# ---------------------------------------------------------------------------
# the cameo this lane never rolls
# ---------------------------------------------------------------------------

def test_no_cameo_roll_happens_and_the_decision_is_recorded():
    from nodes._otr_casting import CONTENT_OWNED_NO_CAMEO_ROLL

    slots = Slots()
    led, _ = _run(slots)
    contract = led.data["meta"]["cast_contract"]
    assert contract["lemmy_hit"] is False
    assert contract["lemmy_policy"] == CONTENT_OWNED_NO_CAMEO_ROLL


def test_a_forced_cameo_knob_is_recorded_as_not_applicable_not_obeyed():
    """The cast belongs to the person who described it."""
    from nodes import production_ledger as PL

    slots = Slots(author="")
    bundle = SI.build_bundle(
        SI.capture_raw(idea="x", characters="Ada. Tom."),
        SI.StoryRequest(num_characters=2, act_count="1"))
    led = PL.new_ledger(episode_id=None)
    MS.run_my_story_episode(
        payload={}, pack=RT.resolve_story_pack("my_story"),
        resolved={"act_count": 1, "include_act_breaks": True,
                  "num_characters": 2, "creative_writing_model": "c",
                  "technical_model": "t", "lemmy_force": True,
                  "source_meta": {"story_input": bundle.as_dict(),
                                  "requested_num_characters": 2,
                                  "story_author": ""}},
        led=led, meta=led.data.setdefault("meta", {}),
        creative_fn=slots.creative, technical_fn=slots.technical,
        slot_scheduler=None,
        source_bank_row=RT.require_runnable_bank("my_story"),
        episode_root=None, episode_id=led.episode_id)
    assert led.data["meta"]["my_story"]["lemmy_knob_ignored"] is True
    assert not any(r["name"].upper() == "LEMMY" for r in led.data["cast"])


# ---------------------------------------------------------------------------
# the tail handoff
# ---------------------------------------------------------------------------

def test_the_tail_parts_carry_what_the_writer_tail_reads():
    slots = Slots()
    _, parts = _run(slots)
    assert parts.outline_view.title == "The Fog Bell"
    assert parts.outline_view.premise == "Is anyone out there?"
    assert parts.final_title_override == "The Fog Bell"
    assert parts.run_story_spine is False
    assert parts.canon.title == "The Fog Bell"


# ---------------------------------------------------------------------------
# cast coverage, before the freeze rather than after it
# ---------------------------------------------------------------------------

def test_the_last_act_must_give_every_unheard_character_a_line():
    """A cast of three where only two are heard: the act is otherwise legal,
    so the ONLY thing wrong with it is the character who never speaks."""
    validator = MS._make_act_validator(
        MS.StoryTreatment(**_treatment(1, ("Ada", "Tom", "Mabel"))),
        1, ("Tom",))
    silent = MS.ActScript(**{"n": 1, "scene_setting": "x", "lines": [
        {"speaker": "Ada", "text": "one"}, {"speaker": "Mabel", "text": "two"}]})
    problem = validator(silent)
    assert problem and "Tom" in problem and "last act" in problem


def test_a_one_letter_slip_in_a_speaker_name_is_that_cast_member():
    """Live 2026-09-28 (overnight leg 04): a sound act spelled Stomp as 'Storp';
    the full-rewrite repair then came back as unbalanced JSON twice and the
    episode died. The slip is read as the cast member it is."""
    check = MS._make_act_validator(
        MS.StoryTreatment(**_treatment(1, ("Stomp", "Tiptoe", "Whiskers"))), 1, ())
    act = MS.ActScript(**_act(speakers=("Storp", "Tiptoe", "Whiskers")))
    assert check(act) is None
    assert [line.speaker for line in act.lines] == ["Stomp", "Tiptoe", "Whiskers", "Stomp"]


def test_a_name_as_close_to_two_cast_members_is_not_guessed():
    check = MS._make_act_validator(
        MS.StoryTreatment(**_treatment(1, ("Anna", "Anne"))), 1, ())
    act = MS.ActScript(**_act(speakers=("Ann", "Anne")))
    problem = check(act)
    assert problem and "'Ann' is not in the cast" in problem


def test_a_speaker_outside_the_cast_is_refused():
    validator = MS._make_act_validator(
        MS.StoryTreatment(**_treatment(1, ("Ada", "Tom"))), 1, ())
    stranger = MS.ActScript(**{"n": 1, "scene_setting": "x", "lines": [
        {"speaker": "Ada", "text": "one"}, {"speaker": "Mabel", "text": "two"}]})
    problem = validator(stranger)
    assert problem and "Mabel" in problem


@pytest.mark.parametrize("planned", [2, 9])
def test_cast_plan_estimates_do_not_reject_a_usable_selected_cast(planned):
    slots = Slots(interpretation=_interpretation(planned=planned, named=tuple("ABCDEFGHI")))
    led, _ = _run(slots)
    story = led.data["meta"]["my_story"]
    assert story["counts"]["actual_characters"] == 2
    assert story["counts"]["planned_characters"] == planned
    assert story["fidelity_discrepancies"]


@pytest.mark.parametrize("failed_save,checkpoint", [(1, "preamble"), (2, "act 1")])
def test_assembly_stops_when_an_incremental_save_fails(monkeypatch, failed_save, checkpoint):
    import random
    from nodes import production_ledger as PL
    led = PL.new_ledger(episode_id=None)
    save = led.save
    calls = []
    def fail_checkpoint():
        calls.append(True)
        return None if len(calls) == failed_save else save()
    monkeypatch.setattr(led, "save", fail_checkpoint)
    treatment = MS.StoryTreatment(**_treatment())
    with pytest.raises(MS.MyStoryError, match=checkpoint):
        MS._assemble(led, treatment, [MS.ActScript(**_act())],
                     MS.StoryFrame(**_frame(SI.attribution_sentence("A. Listener"))),
                     MS._assign_voices(treatment, random.Random(123)),
                     owner_bank="my_story", include_act_breaks=True,
                     interpretation=MS.StoryInterpretation(**_interpretation()))
    assert len(calls) == failed_save


def test_writer_does_not_need_the_bark_pool_to_lock_a_cast(monkeypatch):
    """CastLock owns larynx assignment. An empty Bark stock must not refuse
    a My Story cast -- a kokoro graph never draws from that pool at the writer."""
    import random
    monkeypatch.setattr(MS._POOLS, "open_voice_pool", lambda taken: [])
    rows = MS._assign_voices(MS.StoryTreatment(**_treatment()), random.Random(123))
    spoken = [r for r in rows if r["name"] != "ANNOUNCER"]
    assert spoken
    assert all(not r.get("voice_preset") for r in spoken)
    assert all(r.get("tts_model") in ("", None) for r in spoken)


def test_a_padded_name_is_cast_under_its_one_spelling():
    """2026-09-29: the treatment pass wrote ten of thirteen names padded
    (" Giraffe", " Meerkats") and the cast rows carried the padding into the
    ledger and the credits. A name is normalized where it enters; a name that
    is only whitespace is refused, so the treatment is repaired, never cast
    nameless."""
    import random

    from pydantic import ValidationError

    raw = _treatment(cast=("Ada", "Tom"))
    raw["cast"][0]["name"] = "  Ada "
    raw["cast"][1]["name"] = " Tom\tSawyer"
    rows = MS._assign_voices(MS.StoryTreatment(**raw), random.Random(1))
    assert [r["name"] for r in rows[1:]] == ["Ada", "Tom Sawyer"]
    assert MS.NamedCast(name="  Ada ").name == "Ada"
    with pytest.raises(ValidationError):
        MS.CastMember(name="   ")


def test_exclusive_named_cast_can_exceed_the_requested_character_count():
    slots = Slots(interpretation=_interpretation(planned=2, exclusive=True))
    led, _ = _run(slots, num_characters=1)
    assert len(led.data["cast"]) == 3  # two story characters plus announcer
    assert led.data["meta"]["my_story"]["fidelity_discrepancies"] == []
    assert len(slots.calls) == 8  # no cast-count retry; one source operation per artifact


@pytest.mark.parametrize("requested,cast", [
    (1, ("Ada", "Tom", "Mabel")),
    (4, ("Ada", "Tom")),
])
@pytest.mark.parametrize("acts", [1, 3, 6])
def test_flexible_cast_records_requested_and_actual_counts_without_retry(requested, cast, acts):
    from nodes._otr_content_authorship import validate_receipt
    from nodes import _otr_freeze_cascade as FC
    slots = Slots(acts=acts, cast=cast)
    led, _ = _run(slots, act_count=acts, num_characters=requested)
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    counts = saved["meta"]["my_story"]["counts"]
    assert counts["requested_characters"] == requested
    assert counts["accepted_characters"] == counts["actual_characters"] == len(cast)
    assert counts["requested_acts"] == counts["actual_acts"] == acts
    assert len(slots.calls) == 2 * (acts + 3)
    assert FC._readonly_structural_validation(saved) == []
    validate_receipt(saved)


@pytest.mark.parametrize("raw_request", [-1, 0, 12])
def test_character_receipts_keep_raw_api_request_after_hint_normalization(raw_request):
    class ObservedSlots(Slots):
        def _answer(self, messages):
            if "work out what they actually want" in messages[0]["content"]:
                assert "distinct voices available" not in messages[-1]["content"]
            return super()._answer(messages)
    led, _ = _run(ObservedSlots(), num_characters=max(1, min(10, raw_request)),
                  raw_num_characters=raw_request)
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    assert saved["meta"]["my_story"]["counts"]["requested_characters"] == raw_request
    assert saved["meta"]["cast_contract"]["num_characters_request"] == raw_request
    assert saved["meta"]["my_story"]["counts"]["actual_characters"] == 2


@pytest.mark.parametrize("names", [("Ada", "Ada"), ("ANNOUNCER", "Tom")])
def test_treatment_rejects_ambiguous_or_reserved_cast_identities(names):
    check = MS._make_treatment_validator(1)
    assert check(MS.StoryTreatment(**_treatment(cast=names)))


@pytest.mark.parametrize("key", ["tex", "line", "dialogue", "speech", "content", "Text"])
def test_spoken_line_accepts_the_truncated_tex_key_from_the_runpod_act(key):
    """Live 2026-09-14 my_story_act_2: lines[10] parsed as JSON with
    speaker plus ``tex`` (truncated ``text``). Schema rejected it, then
    the repair fence miss killed the episode. The words are already in
    the leftover string; mapping the key is not new dialogue."""
    line = MS.SpokenLine.model_validate({
        "speaker": "Stomp",
        key: "It's glowing like a tiny star.",
    })
    assert line.speaker == "Stomp"
    assert line.text == "It's glowing like a tiny star."


def test_spoken_line_accepts_speaker_key_with_trailing_space():
    """Live 2026-09-14 1-act Foley: Gemma wrote ``"speaker "`` on three
    lines. Schema said Field required and the episode died in the
    writer. Mapping the leftover name is not new dialogue."""
    line = MS.SpokenLine.model_validate({
        "speaker ": "Stomp",
        "text": "It's glowing like a tiny star.",
    })
    assert line.speaker == "Stomp"
    assert line.text == "It's glowing like a tiny star."


def test_cast_member_accepts_padded_name_key_via_parse():
    from nodes import _otr_json as OJ
    member = MS.CastMember.model_validate(OJ.parse_first_json_object(
        '{"name ": "Ada", "role": "lead", "register ": "plain"}'
    ))
    assert member.name == "Ada"
    assert member.role == "lead"
    assert member.speech_register == "plain"


def test_story_treatment_accepts_padded_cast_and_acts_keys_via_parse():
    from nodes import _otr_json as OJ
    body = _treatment()
    raw = json.dumps({
        "title ": body["title"],
        "logline": body["logline"],
        "dramatic_question": body["dramatic_question"],
        "setting": body["setting"],
        "time_of_day": body["time_of_day"],
        "cast ": [
            {"name ": row["name"], "role": row["role"],
             "appearance": row["appearance"],
             "gender": row["gender"], "age_band": row["age_band"],
             "register ": row["register"], "timbre": row["timbre"]}
            for row in body["cast"]
        ],
        "acts ": body["acts"],
        "ending": body["ending"],
    })
    treatment = MS.StoryTreatment.model_validate(OJ.parse_first_json_object(raw))
    assert treatment.title == "The Fog Bell"
    assert treatment.names() == ["Ada", "Tom"]
    assert len(treatment.acts) == 1
    assert treatment.cast[0].speech_register == "plain"


def test_act_script_accepts_padded_lines_key_via_parse():
    from nodes import _otr_json as OJ
    raw = json.dumps({
        "n ": 1,
        "scene_setting ": "the lamp room",
        "lines ": [{"speaker ": "Ada", "text": "Line 1 from Ada."}],
    })
    act = MS.ActScript.model_validate(OJ.parse_first_json_object(raw))
    assert act.n == 1
    assert act.scene_setting == "the lamp room"
    assert act.lines[0].speaker == "Ada"
    assert act.lines[0].text == "Line 1 from Ada."


def test_spoken_line_still_refuses_a_speaker_with_no_spoken_words():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        MS.SpokenLine.model_validate({"speaker": "Stomp"})


def test_act_speaker_spelling_normalizes_to_the_accepted_cast():
    check = MS._make_act_validator(MS.StoryTreatment(**_treatment()), 1, ())
    act = MS.ActScript(**_act(speakers=("  ADA  ", "tom")))
    assert check(act) is None
    assert [line.speaker for line in act.lines] == ["Ada", "Tom", "Ada"]


def test_cast_pool_import_is_relative_first_for_comfy_package_loading():
    import ast
    tree = ast.parse(Path(MS.__file__).read_text(encoding="utf-8"))
    assert any(isinstance(node, ast.ImportFrom) and node.level == 2
               and node.module == "config" and any(a.name == "cast_pools" for a in node.names)
               for node in ast.walk(tree))


def test_all_user_fields_reach_treatment_and_the_full_plan_reaches_acts():
    bundle = SI.build_bundle(SI.capture_raw(idea="IDEA-A", characters="CAST-B",
                             plot="PLOT-C", setting="SETTING-D"), SI.StoryRequest())
    captured = []
    def treatment_slot(messages, **kw):
        captured.append(messages[-1]["content"])
        return json.dumps(_treatment())
    treatment = MS._pass_treatment(treatment_slot, RT.resolve_story_pack("my_story"),
        bundle, MS.StoryInterpretation(**_interpretation()), act_count=1,
        requested_characters=2, include_act_breaks=True)
    assert all(value in captured[0] for value in ("IDEA-A", "CAST-B", "PLOT-C", "SETTING-D"))
    def act_slot(messages, **kw):
        captured.append(messages[-1]["content"])
        return json.dumps(_act())
    MS._pass_act(act_slot, RT.resolve_story_pack("my_story"), bundle, treatment,
                 treatment.acts[0], None, None, must_speak=("Ada", "Tom"), is_last=True)
    assert treatment.ending in captured[1] and treatment.dramatic_question in captured[1]
    assert "NOT YET HEARD" in captured[1]


def test_a_failed_act_retries_only_that_act():
    class RetryingSlots(Slots):
        def _answer(self, messages):
            if "one act of a radio drama" in messages[0]["content"]:
                self._act_seen += 1
                if self._act_seen == 2:
                    return "{broken JSON"
                return json.dumps(_act(1 if self._act_seen == 1 else 2, self._cast))
            return super()._answer(messages)
    slots = RetryingSlots(acts=2, inter=1)
    led, _ = _run(slots, act_count=2)
    assert slots._act_seen == 3  # accepted act 1 was not regenerated
    assert led.data["meta"]["my_story"]["acts_accepted"] == 2
    assert len(led.data["meta"]["my_story"]["pass_receipts"]) == 7


def test_capacity_failure_keeps_shared_facts_without_input_field_blame():
    from nodes._otr_generation_budget import GenerationContextOverflowError
    calls = []
    error = GenerationContextOverflowError("prompt 2048 exceeds context 2048", phase="prompt_no_room")
    def slot(*a, **kw):
        calls.append(True)
        raise error
    bundle = SI.build_bundle(SI.capture_raw(idea="x", plot="long plot " * 50), SI.StoryRequest())
    with pytest.raises(GenerationContextOverflowError) as caught:
        MS._pass_interpret(slot, RT.resolve_story_pack("my_story"), bundle,
                          requested=2, act_count=1, include_act_breaks=True)
    assert caught.value is error
    assert calls == [True]


def test_consecutive_speaker_lines_are_merged_without_losing_words():
    class SameSpeakerSlots(Slots):
        def _answer(self, messages):
            if "one act of a radio drama" in messages[0]["content"]:
                return json.dumps(_act(speakers=("Ada", "Ada", "Tom")))
            return super()._answer(messages)
    led, _ = _run(SameSpeakerSlots())
    rows = [r for r in led.data["lines"] if r.get("speaker_role") == "character"]
    assert rows[0]["text"] == "Line 1 from Ada. Line 2 from Ada."


def test_writer_does_not_preassign_bark_voices(monkeypatch):
    import random
    def boom(*a, **kw):
        raise AssertionError("writer must not assign bark presets")
    monkeypatch.setattr(MS._OTRCAST, "python_assign_voice_preset", boom)
    rows = MS._assign_voices(MS.StoryTreatment(**_treatment()), random.Random(123))
    spoken = [r for r in rows if r["name"] != "ANNOUNCER"]
    assert spoken
    assert all(not r.get("voice_preset") for r in spoken)
    assert all(r.get("tts_model") in ("", None) for r in spoken)


def test_real_writer_routes_user_fields_to_a_clean_ledger_and_shared_tail(monkeypatch):
    import importlib
    from nodes import _otr_story_drafts as DR, _otr_freeze_cascade as FC
    from nodes._otr_workflow_validator import WorkflowValidator
    writer = importlib.import_module("nodes.OTR_LedgerScriptWriter")
    slots = Slots()
    monkeypatch.setattr(writer._SlotScheduler, "for_slot",
                        lambda self, name: slots.technical if name == "technical" else slots.creative)
    captured = {}
    def tail(self, ctx, **kw):
        captured["ctx"] = ctx
        return ctx.led.data
    monkeypatch.setattr(writer.OTR_LedgerScriptWriter, "_run_writer_tail", tail)
    inputs = dict(
        source_bank="my_story", custom_premise="a keeper hears a voice",
        story_characters="Ada, the keeper. Tom.", story_plot="The bell answers.",
        story_setting="A rock lighthouse", story_author="A. Listener", act_count="1",
        num_characters=2, include_act_breaks=True, visual_style="roll (any style)")
    monkeypatch.delenv("OTR_SOURCE_SNAPSHOT_MANIFEST", raising=False)
    monkeypatch.setattr(DR, "_executing_context", lambda: DR.SubmissionContext(
        prompt_id="same-prompt", node_id="94"))
    WorkflowValidator._admit_story_input({"1": {
        "class_type": "OTR_LedgerScriptWriter", "inputs": {**inputs, "gate_in": ["94", 0]}
    }}, "94")
    draft_path, = DR.drafts_root().glob("*/input.json")
    queued_draft = json.loads(draft_path.read_text(encoding="utf-8"))
    monkeypatch.setattr(DR, "_executing_context", lambda: DR.SubmissionContext(
        prompt_id="same-prompt", node_id="1"))
    data = writer.OTR_LedgerScriptWriter().run(**inputs)
    meta = data["meta"]
    assert meta["delivery_intent"]["publication_required"] is True
    assert meta["delivery_intent"]["draft_digest"] == meta["source_meta"]["draft_digest"]
    assert meta["story_draft"]["path"] == draft_path.parent.name + "/" + draft_path.name
    saved = json.loads(draft_path.read_text(encoding="utf-8"))
    assert saved["request"]["visual_style_requested"] == "roll (any style)"
    assert saved["digest"] == meta["source_meta"]["draft_digest"]
    assert saved == queued_draft
    assert meta["credits_source_line"] == SI.credits_source_line("A. Listener")
    assert meta["story_attribution"]["author"] == "A. Listener"
    assert FC._readonly_structural_validation(data) == []
    assert captured["ctx"].run_story_spine is False
    assert len(list(DR.drafts_root().glob("*/input.json"))) == 1


def test_the_runner_refuses_a_run_that_never_went_through_admission():
    from nodes import production_ledger as PL

    led = PL.new_ledger(episode_id=None)
    with pytest.raises(MS.MyStoryError) as caught:
        MS.run_my_story_episode(
            payload={}, pack=RT.resolve_story_pack("my_story"),
            resolved={"source_meta": {}}, led=led, meta={},
            creative_fn=None, technical_fn=None, slot_scheduler=None,
            source_bank_row=RT.require_runnable_bank("my_story"),
            episode_root=None, episode_id=led.episode_id)
    assert "admission step did not execute" in str(caught.value)


def test_errors_name_this_lane_and_not_a_sibling():
    """A message reading '[scifi_news_pro] ...' on a listener's own story
    would send the next reader to the wrong module."""
    error = MS.MyStoryError("interpret", "something went wrong")
    assert str(error).startswith("[my_story] pass 'interpret'")


@pytest.mark.parametrize("acts,characters", [(1, 1), (3, 2), (6, 4)])
def test_full_treatment_repair_preserves_material_and_matches_variable_controls(acts, characters):
    from nodes._otr_content_authorship import validate_receipt
    cast = ("Ada", "Tom", "Mabel", "Ruth")[:characters]
    marker = "THE BELL SOUNDS AND THE FERRY TURNS AWAY"
    class CountRepair(Slots):
        repairs = 0
        def _answer(self, messages):
            if "radio dramatist" in messages[0]["content"]:
                prior = [m for m in messages if m["role"] == "assistant"]
                if prior:
                    self.repairs += 1
                    assert prior[-1]["content"] == self.failed_raw
                    assert marker in prior[-1]["content"]
                    assert prior[-1]["content"].index(marker) > 400
                    assert "a keeper hears a voice" in messages[1]["content"]
                    assert f"exactly {acts} acts" in messages[-1]["content"]
                    assert "character count is flexible" in messages[-1]["content"]
                    result = _treatment(acts, cast)
                else:
                    result = _treatment(acts + 1, (*cast, "Extra"))
                result["ending"] = marker
                result["acts"][-1]["ending_state"] = marker
                raw = "```json\n" + json.dumps(result) + "\n```"
                if not prior:
                    self.failed_raw = raw
                return raw
            return super()._answer(messages)
    slots = CountRepair(acts=acts, cast=cast)
    led, _ = _run(slots, act_count=acts, num_characters=characters)
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    story = saved["meta"]["my_story"]
    assert slots.repairs == 1
    assert story["counts"]["proposed_acts"] == acts + 1
    assert story["counts"]["proposed_characters"] == characters + 1
    assert story["counts"]["actual_acts"] == acts
    assert story["counts"]["actual_characters"] == characters
    assert story["treatment"]["ending"] == marker
    assert len(saved["scenes"]) == acts
    assert len([c for c in saved["music"] if c["placement"] == "interstitial"]) == acts - 1
    assert len({r["shot_id"] for r in saved["shots"]}) == len(saved["shots"])
    assert saved["meta"]["my_story"] == led.data["meta"]["my_story"]
    validate_receipt(saved)


def test_count_repair_exhaustion_remains_an_honest_failed_ledger(tmp_path):
    from nodes._otr_structured_call import StructuredCallFailedError
    class FencedSlots(Slots):
        def _answer(self, messages):
            return "```json\n" + super()._answer(messages) + "\n```"
    slots = FencedSlots(acts=2)
    with pytest.raises(StructuredCallFailedError, match="selected count is 1"):
        _run(slots, act_count=1)
    assert len(slots.calls) == 4  # interpretation + source correction, treatment + typed repair
    path, = tmp_path.rglob("*_ledger.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    story = saved["meta"]["my_story"]
    assert story["counts"]["actual_acts"] is None
    assert story["counts"]["proposed_acts"] == 2
    assert [a["status"] for a in story["attempts"] if a["pass_id"] == "treatment"] == ["failed", "failed"]


@pytest.mark.parametrize("error", [RuntimeError("provider interrupted"), KeyboardInterrupt()])
@pytest.mark.parametrize("raise_on_save", [False, True])
def test_failed_receipt_save_preserves_the_original_failure(monkeypatch, caplog, error, raise_on_save):
    from nodes import production_ledger as PL
    class FailingSlot(Slots):
        def _answer(self, messages):
            def fail_save(self):
                if raise_on_save:
                    raise OSError("storage unavailable")
                return None
            monkeypatch.setattr(PL.Ledger, "save", fail_save)
            raise error
    with pytest.raises(type(error)) as caught:
        _run(FailingSlot())
    assert caught.value is error
    assert "attempt history did not persist" in caplog.text


def test_successful_story_cannot_hide_a_failed_final_receipt_save(monkeypatch):
    from nodes import production_ledger as PL
    real_save = PL.Ledger.save
    def fail_final(self):
        story = self.data.get("meta", {}).get("my_story", {})
        counts = story.get("counts", {})
        if counts.get("actual_acts") and counts.get("proposed_acts"):
            return None
        return real_save(self)
    monkeypatch.setattr(PL.Ledger, "save", fail_final)
    # A caller may already be handling an unrelated error: it must not make a
    # successful runner suppress its own failed save via inherited exc_info().
    try:
        raise ValueError("an earlier caller operation failed")
    except ValueError:
        with pytest.raises(MS.MyStoryError, match="attempt history"):
            _run(Slots())


def test_attribution_already_in_the_coda_is_not_appended_again():
    class CodaCredit(Slots):
        def _answer(self, messages):
            if "announcer's frame" in messages[0]["content"]:
                frame = _frame(self._attr)
                frame["announcer_intro"] = ["Good evening."]
                frame["coda"] = self._attr
                return json.dumps(frame)
            return super()._answer(messages)
    slots = CodaCredit()
    led, _ = _run(slots)
    assert sum(slots._attr in row.get("text", "") for row in led.data["lines"]) == 1


def test_missing_metadata_optional_frame_and_numbering_reach_readonly_freeze():
    from nodes import _otr_freeze_cascade as FC
    class Sparse(Slots):
        def _answer(self, messages):
            system = messages[0]["content"]
            if "radio dramatist" in system:
                return json.dumps({"cast": [{"name": "Ada"}, {"name": "Tom", "gender": "other"}],
                                   "acts": [{"n": 2}, {"n": 3}]})
            if "one act of a radio drama" in system:
                self._act_seen += 1
                return json.dumps(_act(90, ("Ada",) if self._act_seen == 1 else ("Tom",)))
            if "announcer's frame" in system:
                return json.dumps({"announcer_intro": ["", "Hello."],
                                   "announcer_outro": [""], "music_inter": ["", "unused cue"]})
            return super()._answer(messages)
    led, parts = _run(Sparse(acts=2), act_count=2)
    assert parts.final_title_override is None
    # PBUG-20261017-03: the model's empty gender stays in the proposal as
    # evidence, and the role is settled before any voice is chosen.
    assert next(c for c in led.data["cast"] if c["name"] == "Ada")["gender"] in ("male", "female")
    assert led.data["meta"]["my_story"]["treatment_proposal"]["cast"][0]["gender"] == ""
    assert [r["name"] for r in led.data["meta"]["my_story"]["gender_settlement"]] == ["Ada", "Tom"]
    story = led.data["meta"]["my_story"]
    assert story["act_number_normalization"]["replies"] == [{"original": 90, "slot": 1}, {"original": 90, "slot": 2}]
    assert story["music_cue_disposition"] == [{"proposal_index": 1, "description": "unused cue", "disposition": "unused_surplus"}]
    intro = next(r for r in led.data["lines"] if r.get("text") == "Hello.")
    assert intro["boundary"] == "shot_start"
    assert FC._readonly_structural_validation(led.data) == []


@pytest.mark.parametrize("acts,breaks,reason", [
    (3, False, "act_breaks_disabled"),
    (1, True, "unused_surplus"),
])
def test_zero_boundaries_preserves_all_unused_cue_proposals(acts, breaks, reason):
    led, _ = _run(Slots(acts=acts, inter=4), act_count=acts, include_act_breaks=breaks)
    assert all(c["placement"] != "interstitial" for c in led.data["music"])
    disposition = led.data["meta"]["my_story"]["music_cue_disposition"]
    assert len(disposition) == 4
    assert all(cue["disposition"] == reason for cue in disposition)


def test_speakable_coverage_repairs_only_last_act_with_full_dialogue():
    class CoverageRepair(Slots):
        second_calls = 0
        def _answer(self, messages):
            if "one act of a radio drama" in messages[0]["content"]:
                prior = [m for m in messages if m["role"] == "assistant"]
                if prior:
                    assert "ENDING MARKER" in prior[-1]["content"]
                    assert "Tom" in messages[-1]["content"]
                    self.second_calls += 1
                    return json.dumps(_act(2))
                self._act_seen += 1
                result = _act(self._act_seen, ("Ada",))
                result["lines"][0]["text"] = "The bell is waiting. " * 40 + "ENDING MARKER"
                result["lines"].append({"speaker": "Tom", "text": "(pauses)"})
                return json.dumps(result)
            return super()._answer(messages)
    slots = CoverageRepair(acts=2)
    led, _ = _run(slots, act_count=2)
    assert slots._act_seen == 2 and slots.second_calls == 1
    assert [a["status"] for a in led.data["meta"]["my_story"]["attempts"] if a["pass_id"] == "act_2"] == ["failed", "accepted"]


def test_provider_capacity_contract_reaches_every_slot_and_typed_repair():
    class CapacitySlots(Slots):
        def creative(self, messages, *, max_new_tokens, **kw):
            assert max_new_tokens is None
            assert messages._otr_output_budget_mode == "provider_capacity"
            assert messages._otr_prompt_must_fit is True
            return super().creative(messages, max_new_tokens=max_new_tokens, **kw)
        technical = creative
        def _answer(self, messages):
            if "radio dramatist" in messages[0]["content"]:
                return json.dumps(_treatment(1 if any(m["role"] == "assistant" for m in messages) else 2))
            return super()._answer(messages)
    led, _ = _run(CapacitySlots())
    assert all(p["budget_mode"] == "provider_capacity" and p["max_new_tokens"] is None
               for p in led.data["meta"]["my_story"]["pass_receipts"] if p["model_id"] != "python")


@pytest.mark.parametrize("succeeds", [True, False])
def test_author_p1_reuses_its_binding_and_source_corrections_bind_their_own_schemas(succeeds, tmp_path):
    from nodes._otr_structured_call import StructuredCallFailedError
    slots = Slots()
    original = slots.creative
    bindings, bound_calls, unbound_calls = [], [], []

    def unbound(messages, **kwargs):
        assert "radio dramatist" not in messages[0]["content"]
        unbound_calls.append(messages)
        return original(messages, **kwargs)

    def bind(schema):
        bindings.append(schema)
        if schema is not MS.StoryTreatment:
            return original

        def bound(messages, **kwargs):
            assert messages._otr_unbounded_json_field is True
            assert kwargs["max_new_tokens"] is None
            bound_calls.append(messages)
            if succeeds and len(bound_calls) >= 3:
                return original(messages, **kwargs)
            return '{"incomplete":'
        bound._otr_bind_schema = bind
        return bound

    unbound._otr_bind_schema = bind
    slots.creative = unbound
    if succeeds:
        led, _ = _run(slots)
        story = led.data["meta"]["my_story"]
        assert len(unbound_calls) == 2  # act and frame retain the original route
        assert [a["status"] for a in story["attempts"] if a["pass_id"] == "treatment"] == ["failed", "failed", "accepted"]
    else:
        with pytest.raises(StructuredCallFailedError):
            _run(slots)
        assert not unbound_calls
        path, = tmp_path.rglob("*_ledger.json")
        story = json.loads(path.read_text(encoding="utf-8"))["meta"]["my_story"]
        assert story["counts"]["actual_acts"] is None
    assert bindings == ([MS.StoryTreatment, MS.StoryTreatment, MS.ActScript, MS.StoryFrame]
                        if succeeds else [MS.StoryTreatment])
    assert len(bound_calls) == (4 if succeeds else 3)


def test_raised_completion_is_durable_evidence_not_a_completed_proposal(tmp_path):
    from nodes._otr_generation_budget import PromptContextOverflowError, CAPACITY_PHASE_OUTPUT_LIMIT
    from nodes._otr_structured_call import StructuredCallFailedError
    completion = json.dumps(_treatment(acts=9, cast=("Ada", "Tom", "Never accepted")))

    class CapacityFailure(Slots):
        def _answer(self, messages):
            if "radio dramatist" in messages[0]["content"]:
                raise PromptContextOverflowError(
                    "The actual output allowance was exhausted.",
                    phase=CAPACITY_PHASE_OUTPUT_LIMIT, raw_completion=completion,
                )
            return super()._answer(messages)

    with pytest.raises(StructuredCallFailedError):
        _run(CapacityFailure())
    path, = tmp_path.rglob("*_ledger.json")
    story = json.loads(path.read_text(encoding="utf-8"))["meta"]["my_story"]
    failed = [a for a in story["attempts"] if a["pass_id"] == "treatment"]
    assert len(failed) == 3
    assert all(a["raw_output"] == "" and a["raw_completion"] == completion for a in failed)
    assert story["counts"]["proposed_acts"] is None
    assert story["counts"]["proposed_characters"] is None
    assert story["counts"]["actual_acts"] is None


def test_halted_treatment_repair_receives_the_latest_full_completion_and_rewrites():
    from nodes._otr_generation_budget import GenerationDegeneracyError
    from nodes._otr_content_authorship import validate_receipt
    first = '{"title":"Harbor","logline":"' + "first interrupted fragment " * 30
    last = '{"title":"Harbor","logline":"' + "second interrupted fragment " * 30
    last += "THE FERRY TURNS AWAY"

    class HaltThenRepair(Slots):
        treatment_calls = 0

        def _answer(self, messages):
            if "radio dramatist" in messages[0]["content"]:
                self.treatment_calls += 1
                if self.treatment_calls < 3:
                    raise GenerationDegeneracyError(
                        "the output repeated a run of tokens verbatim",
                        halt_reason="verbatim_cycle",
                        raw_completion=first if self.treatment_calls == 1 else last,
                    )
                assert self.treatment_calls == 3
                prior = [m for m in messages if m["role"] == "assistant"]
                assert prior[-1]["content"] == last
                assert prior[-1]["content"].index("THE FERRY TURNS AWAY") > 400
                assert "a keeper hears a voice" in messages[1]["content"]
                result = _treatment()
                result["ending"] = "THE FERRY TURNS AWAY"
                return json.dumps(result)
            return super()._answer(messages)

    slots = HaltThenRepair()
    led, _ = _run(slots)
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    story = saved["meta"]["my_story"]
    attempts = [a for a in story["attempts"] if a["pass_id"] == "treatment"]
    assert slots.treatment_calls == 3
    assert [a["status"] for a in attempts] == ["failed", "failed", "accepted"]
    assert [a["raw_completion"] for a in attempts[:2]] == [first, last]
    assert all(a["raw_output"] == "" for a in attempts[:2])
    assert story["counts"]["proposed_acts"] == 1  # the returned repair, not either raised fragment
    assert story["counts"]["actual_acts"] == 1
    assert story["treatment"]["ending"] == "THE FERRY TURNS AWAY"
    validate_receipt(saved)


@pytest.mark.parametrize("returned,completion,expected", [
    ('{"returned":true}', '{"older":true}', '{"returned":true}'),
    ("", "  complete interrupted bytes\n", "  complete interrupted bytes\n"),
    ("", None, ""),
    ("", {"not": "text"}, ""),
])
def test_full_repair_keeps_returned_text_precedence_and_never_invents_a_draft(returned, completion, expected):
    error = ValueError("failed")
    error.raw_completion = completion
    messages = MS._full_artifact_repair("Repair the treatment.")(
        original_prompt=[{"role": "user", "content": "original source"}],
        failed_output=returned, error=error,
    )
    assert messages[-2] == {"role": "assistant", "content": expected}
    assert messages[0]["content"] == "original source"


def test_combined_corrections_reach_the_saved_artifacts_and_spoken_ledger():
    from nodes._otr_content_authorship import validate_receipt

    class Correcting(Slots):
        def _answer(self, messages):
            if messages[0]["content"].startswith("Check and rewrite"):
                draft = json.loads(messages[1]["content"])["draft"]
                if "setting_brief" in draft:
                    draft["setting_brief"] = "Mother joins the living family."
                elif "ending" in draft:
                    draft["ending"] = "Mother takes her chair."
                elif "lines" in draft:
                    draft["lines"][0]["text"] = "Mother, your chair is beside mine."
                elif "coda" in draft:
                    draft["coda"] = "Mother and daughter stayed together."
                return json.dumps(draft)
            return super()._answer(messages)

    led, _ = _run(Correcting(), idea="Mother is alive and joins her daughter at dinner.")
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    story = saved["meta"]["my_story"]
    assert story["interpretation"]["setting_brief"] == "Mother joins the living family."
    assert story["treatment"]["ending"] == "Mother takes her chair."
    assert story["frame"]["coda"] == "Mother and daughter stayed together."
    assert any(row.get("text") == "Mother, your chair is beside mine." for row in saved["lines"])
    assert all(row["status"] == "rewritten" and row["applied"] for row in story["source_rewrites"])
    assert len(story["source_rewrites"]) == 4
    validate_receipt(saved)


def test_unusable_source_rewrites_stop_at_two_and_keep_a_usable_saved_ledger():
    from nodes._otr_content_authorship import validate_receipt

    class Unusable(Slots):
        def _answer(self, messages):
            if messages[0]["content"].startswith("Check and rewrite"):
                return "incomplete"
            return super()._answer(messages)

    slots = Unusable()
    led, _ = _run(slots)
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    history = saved["meta"]["my_story"]["source_rewrites"]
    assert len(history) == 4
    assert all(row["status"] == "unresolved" and len(row["attempts"]) == 2 for row in history)
    assert all(not row["applied"] for row in history)
    assert len(slots.calls) == 12  # four author calls plus eight source attempts, no fourth/fifth retry
    validate_receipt(saved)


def test_sparse_p0_source_reply_keeps_saved_metadata_and_records_unchanged():
    from nodes._otr_content_authorship import validate_receipt

    class Sparse(Slots):
        def _answer(self, messages):
            if messages[0]["content"].startswith("Check and rewrite"):
                draft = json.loads(messages[1]["content"])["draft"]
                if "setting_brief" in draft:
                    return json.dumps({
                        "requirements": [{"id": r["id"], "text": r["text"]}
                                         for r in draft["requirements"]],
                        "named_cast": [{"name": r["name"], "notes": r["notes"]}
                                       for r in draft["named_cast"]]})
            return super()._answer(messages)

    slots = Sparse()
    led, _ = _run(slots)
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    story = saved["meta"]["my_story"]
    assert story["interpretation"] == MS.StoryInterpretation.model_validate(_interpretation()).model_dump()
    receipt = story["source_rewrites"][0]
    assert receipt["status"] == "unchanged" and not receipt["applied"]
    assert receipt["input_sha256"] == receipt["output_sha256"]
    assert receipt["returned_artifact"] == story["interpretation"]
    assert len(receipt["attempts"]) == 1 and len(slots.calls) == 8
    validate_receipt(saved)


def test_source_failure_history_survives_a_provider_exception_after_a_checkpoint(tmp_path):
    class Failed(Slots):
        def _answer(self, messages):
            if messages[0]["content"].startswith("Check and rewrite"):
                draft = json.loads(messages[1]["content"])["draft"]
                if "ending" in draft:
                    raise RuntimeError("source rewrite provider stopped")
            return super()._answer(messages)

    with pytest.raises(RuntimeError, match="source rewrite provider stopped"):
        _run(Failed())
    path, = tmp_path.rglob("*_ledger.json")
    story = json.loads(path.read_text(encoding="utf-8"))["meta"]["my_story"]
    assert [row["pass_id"] for row in story["source_rewrites"]] == ["interpret", "treatment"]
    assert story["source_rewrites"][-1]["status"] == "provider_error"
    assert len(story["source_rewrites"][-1]["attempts"]) == 1


def test_all_author_and_correction_prompts_receive_the_exact_raw_story():
    idea = "  RAW PREFIX\nMother is alive.\t RAW END  "
    slots = Slots()
    led, _ = _run(slots, idea=idea)
    for prompt in slots.prompts:
        if prompt[0]["content"].startswith("Check and rewrite"):
            assert json.loads(prompt[1]["content"])["source"]["idea"] == idea
        else:
            assert idea in prompt[1]["content"]
    assert led.data["meta"]["source_meta"]["story_input"]["fields"]["idea"] == idea


@pytest.mark.parametrize("act_count,is_last", [(1, True), (3, False), (3, True),
                                                (6, False), (6, True)])
@pytest.mark.parametrize("ending,local", [
    ("GLOBAL RESOLUTION", "LOCAL UNRESOLVED TURN"),
    (" \n\t", "LOCAL FALLBACK"),
    ("", ""),
    ("  GLOBAL 100%\nACT SCOPE: quoted story text\n- where it should leave the story: END  ",
     "LOCAL 50%\ncontinues"),
])
@pytest.mark.parametrize("rewrite", [False, True])
def test_act_endpoint_and_scope_reach_both_owners_independent_of_unheard_cast(
        monkeypatch, act_count, is_last, ending, local, rewrite):
    """Actual prompts/returned objects, including a conflicting final plan.

    Fixtures prove delivery and application, not a model's semantic fidelity.
    Exact suffixes avoid false passes from endpoints inside treatment JSON.
    """
    real_call = MS.structured_call

    def strict_call(**kwargs):
        assert "source_rewrite_instruction" not in kwargs
        return real_call(**kwargs)

    monkeypatch.setattr(MS, "structured_call", strict_call)
    treatment = MS.StoryTreatment.model_validate(_treatment(act_count))
    treatment.ending = ending
    number = act_count if is_last else 1
    plan = treatment.acts[number - 1]
    plan.ending_state = local
    before = treatment.model_dump()
    bundle = SI.build_bundle(SI.capture_raw(idea="  RAW SOURCE\nEnd at the bell.  "),
                             SI.StoryRequest())
    scopes = []
    for must_speak in ((), ("Ada", "Tom")):
        captured, journal = [], []
        authored = _act(number)
        replacement = "The bell answers us."

        def slot(messages, **kwargs):
            assert "source_rewrite_instruction" not in kwargs
            captured.append([dict(m) for m in messages])
            if messages[0]["content"].startswith("Check and rewrite"):
                payload = json.loads(messages[1]["content"])
                assert payload["source"]["idea"] == bundle.fields.idea
                draft = payload["draft"]
                if rewrite:
                    draft["lines"][-1]["text"] = replacement
                return json.dumps(draft)
            return json.dumps(authored)

        result = MS._pass_act(slot, RT.resolve_story_pack("my_story"), bundle,
            treatment, plan, None, None, must_speak=must_speak, is_last=is_last,
            source_rewrite_receipts=journal)
        assert len(captured) == 2 and len(journal) == 1
        author, correction = captured
        target_area, scope_tail = author[1]["content"].rsplit("\nACT SCOPE: ", 1)
        scope, tail = scope_tail.split("\n\n", 1)
        # The act prompt ends on the spoken-only rule (2026-10-18).
        assert tail.startswith("Write act %d now." % number)
        assert "nothing in parentheses or brackets" in tail
        expected = ending if is_last and ending.strip() else local
        assert target_area.endswith("\n- where it should leave the story: " + expected)
        assert ("NOT YET HEARD IN THIS STORY" in target_area) == bool(must_speak)
        assert ("This is the LAST act, so they must speak here." in target_area) == bool(
            is_last and must_speak)
        assert ("This is the final act." in scope) == is_last
        assert ("supersedes" in scope) == bool(is_last and ending.strip())
        if is_last:
            assert "Earlier events need not be repeated" in scope
            assert "beyond this act" in scope
        else:
            assert "planned for later acts may remain there" in scope
            assert "Do not end the episode early" in scope
        assert "GLOBAL" not in scope  # model-derived ending is data, not system text
        scopes.append(scope)
        # The shared structured owner appends its schema contract afterward.
        assert correction[0]["content"].count(scope) == 1
        context = json.loads(correction[1]["content"])["authoring_context"]
        assert context[1]["content"].endswith("\nACT SCOPE: " + scope + "\n\n" + tail)
        raw_block = MS._SOURCE.raw_source_block(bundle.fields)
        assert author[1]["content"] == raw_block + "\n\n" + context[1]["content"]
        assert result.lines[-1].text == (replacement if rewrite else authored["lines"][-1]["text"])
        assert result.model_dump()["lines"][:-1] == authored["lines"][:-1]
        assert journal[0]["applied"] is rewrite
        assert len(journal[0]["attempts"]) == 1
        assert journal[0]["attempt_limit"] == 2 and not journal[0]["qualified"]
    assert scopes[0] == scopes[1]
    assert treatment.model_dump() == before


@pytest.mark.parametrize("act_count", [1, 3, 6])
def test_act_scope_without_a_source_journal_still_reaches_the_author(act_count):
    treatment = MS.StoryTreatment.model_validate(_treatment(act_count))
    bundle = SI.build_bundle(SI.capture_raw(idea="A bell answers."), SI.StoryRequest())
    captured = []

    def slot(messages, **kwargs):
        assert "source_rewrite_instruction" not in kwargs
        captured.append(messages)
        return json.dumps(_act(act_count))

    result = MS._pass_act(slot, RT.resolve_story_pack("my_story"), bundle,
        treatment, treatment.acts[-1], None, None, must_speak=(), is_last=True)
    assert len(captured) == 1 and result.n == act_count
    user = captured[0][1]["content"]
    assert "\n- where it should leave the story: the bell answers\nACT SCOPE: " in user
    assert "This is the final act." in user and "supersedes" in user


def test_act_scope_does_not_leak_to_other_phases_of_the_real_runner():
    slots = Slots(acts=6, inter=5)
    led, _ = _run(slots, act_count=6)
    corrections = [p for p in slots.prompts if p[0]["content"].startswith("Check and rewrite")]
    assert len(corrections) == 9 and len(slots.calls) == 18
    act_scopes = []
    for messages in corrections:
        payload = json.loads(messages[1]["content"])
        context = payload["authoring_context"]
        if "one act of a radio drama" in context[0]["content"]:
            scope = context[1]["content"].rsplit("\nACT SCOPE: ", 1)[1].split("\n\n", 1)[0]
            act_scopes.append(scope)
            assert messages[0]["content"].count(scope) == 1
        else:
            assert "ACT SCOPE:" not in context[1]["content"]
            assert "This is the final act." not in messages[0]["content"]
            assert "This is an intermediate act." not in messages[0]["content"]
    assert len(act_scopes) == 6
    assert all("intermediate act" in scope for scope in act_scopes[:-1])
    assert "episode conclusion" in act_scopes[-1]
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    assert saved["meta"]["my_story"]["acts_accepted"] == 6


@pytest.mark.parametrize("acts,extra_acts", [(1, 0), (3, 0), (6, 0), (1, 1)])
def test_treatment_frame_repair_replaces_owned_fields_in_the_saved_ledger(acts, extra_acts):
    """Canned returns prove repair delivery/application, not model fidelity."""
    from nodes._otr_content_authorship import validate_receipt

    cast = ("Ada", "Tom", "Mabel")
    idea = ("Ada, Tom and Mabel hear the bell together. Mabel is a station announcer "
            "by profession, speaking here as their friend. The house announcer "
            "opens and closes the show separately. End with all three answering the bell.")
    fixed = _treatment(acts, cast)
    fixed["cast"][-1]["role"] = "station announcer and friend"
    fixed["acts"][0]["turns"] = ["Ada hears the bell.", "Mabel, an announcer, calls Tom over."]
    fixed["ending"] = "Ada, Tom and Mabel answer the bell together."
    fixed["acts"][-1]["ending_state"] = fixed["ending"]
    failed = _treatment(acts + extra_acts, (*cast, "ANNOUNCER"))
    failed["acts"][0]["turns"] = ["ANNOUNCER introduces the show.", "Ada hears the bell."]
    failed["ending"] = "ANNOUNCER closes the show."
    failed_raw = json.dumps(failed)

    class FrameRepair(Slots):
        treatment_calls = 0

        def _answer(self, messages):
            if "radio dramatist" in messages[0]["content"]:
                self.treatment_calls += 1
                if self.treatment_calls == 1:
                    return failed_raw
                assert self.treatment_calls == 2
                assert messages[-2] == {"role": "assistant", "content": failed_raw}
                assert idea in messages[1]["content"]
                direction = messages[-1]["content"]
                assert "If house-frame openings or closings" in direction
                assert "act turns or ending" in direction
                assert "keep already-correct dramatic material" in direction
                assert direction.index("within this artifact's scope") < direction.index("validation problem")
                assert f"exactly {acts} acts" in direction
                if extra_acts:
                    assert f"acts has {acts + extra_acts} entries; the selected count is {acts}" in direction
                return json.dumps(fixed)
            return super()._answer(messages)

    slots = FrameRepair(acts=acts, cast=cast, inter=acts - 1,
                        interpretation=_interpretation(planned=3, named=cast))
    led, _ = _run(slots, act_count=acts, num_characters=2, idea=idea)
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    story = saved["meta"]["my_story"]
    assert slots.treatment_calls == 2
    assert len(slots.calls) == 2 * (acts + 3) + 1
    assert story["treatment"] == MS.StoryTreatment.model_validate(fixed).model_dump()
    assert story["counts"]["requested_characters"] == 2
    assert story["counts"]["actual_characters"] == 3
    assert story["counts"]["actual_acts"] == acts
    attempts = [a for a in story["attempts"] if a["pass_id"] == "treatment"]
    assert [a["status"] for a in attempts] == ["failed", "accepted"]
    assert attempts[0]["raw_output"] == failed_raw
    act_prompts = [p for p in slots.prompts if "one act of a radio drama" in p[0]["content"]]
    target_area = act_prompts[-1][1]["content"].rsplit("\nACT SCOPE: ", 1)[0]
    assert target_area.endswith("\n- where it should leave the story: " + fixed["ending"])
    assert story["frame"] == MS.StoryFrame.model_validate(_frame(slots._attr, acts - 1)).model_dump()
    announcers = [c for c in saved["cast"] if c["name"] == "ANNOUNCER"]
    assert len(announcers) == 1
    assert any(c["name"] == "Mabel" for c in saved["cast"])
    assert saved["meta"]["source_meta"]["story_input"]["fields"]["idea"] == idea
    validate_receipt(saved)


def test_stubborn_frame_treatment_uses_one_typed_repair_and_saves_failure(tmp_path):
    from nodes._otr_structured_call import StructuredCallFailedError

    class Stubborn(Slots):
        treatment_calls = 0

        def _answer(self, messages):
            if "radio dramatist" in messages[0]["content"]:
                self.treatment_calls += 1
                if self.treatment_calls == 2:
                    assert "If house-frame openings or closings" in messages[-1]["content"]
                return json.dumps(_treatment(cast=("Ada", "Tom", "ANNOUNCER")))
            return super()._answer(messages)

    slots = Stubborn()
    with pytest.raises(StructuredCallFailedError) as caught:
        _run(slots)
    assert caught.value.terminal_disposition == "primary_ladder_exhausted"
    assert slots.treatment_calls == 2  # valid JSON skips the structural retry rung
    assert len(slots.calls) == 4  # P0 author/correction, then two P1 calls
    path, = tmp_path.rglob("*_ledger.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    story = saved["meta"]["my_story"]
    assert story["counts"]["accepted_acts"] is None
    assert story["counts"]["actual_characters"] is None
    assert "treatment" not in story
    assert [a["status"] for a in story["attempts"] if a["pass_id"] == "treatment"] == ["failed", "failed"]
    assert len(story["source_rewrites"]) == 1  # no source rescue of rejected P1
    assert not saved.get("lines") and not saved.get("cast")


def test_p0_frame_correction_explicitly_replaces_cast_and_preserves_frame_request():
    from nodes._otr_content_authorship import validate_receipt

    idea = "Ada and Tom speak in the drama, apart from the house announcer who opens and closes it."
    original = _interpretation(planned=3, named=("Ada", "Tom", "Announcer"))
    original["requirements"].append({"id": "house_frame", "text": "The announcer opens and closes.",
                                      "kind": "frame", "source_field": "idea", "strength": "required"})

    class CorrectingFrame(Slots):
        def _answer(self, messages):
            if messages[0]["content"].startswith("Check and rewrite"):
                payload = json.loads(messages[1]["content"])
                draft = payload["draft"]
                if "setting_brief" in draft:
                    assert payload["source"]["idea"] == idea
                    assert "complete named_cast and cast_plan" in messages[0]["content"]
                    assert "separate frame" in payload["authoring_context"][0]["content"]
                    assert draft == MS.StoryInterpretation.model_validate(original).model_dump()
                    draft["named_cast"] = draft["named_cast"][:2]
                    draft["cast_plan"]["planned"] = 2
                    draft["cast_plan"]["reason"] = "Ada and Tom speak in the drama; the house frame is separate."
                    draft["requirements"][-1]["text"] = "The separate frame pass supplies the announcer's opening and closing."
                    return json.dumps(draft)
            return super()._answer(messages)

    slots = CorrectingFrame(interpretation=original)
    led, _ = _run(slots, idea=idea)
    saved = json.loads(Path(led.path).read_text(encoding="utf-8"))
    story = saved["meta"]["my_story"]
    result = story["interpretation"]
    assert [c["name"] for c in result["named_cast"]] == ["Ada", "Tom"]
    assert result["cast_plan"]["planned"] == story["counts"]["planned_characters"] == 2
    assert result["requirements"][-1]["id"] == "house_frame"
    assert result["requirements"][-1]["kind"] == "frame"
    assert "separate frame pass" in result["requirements"][-1]["text"]
    assert result["named_cast"] == original["named_cast"][:2]
    assert original["cast_plan"]["planned"] == 3 and len(original["named_cast"]) == 3
    rewrite = story["source_rewrites"][0]
    assert rewrite["applied"] and rewrite["returned_artifact"] == result
    assert len(rewrite["attempts"]) == 1 and not rewrite["qualified"]
    assert len(slots.calls) == 8
    validate_receipt(saved)


def test_p0_p1_scope_stays_local_and_reaches_existing_source_owner(monkeypatch):
    real_call = MS.structured_call

    def strict_call(**kwargs):
        assert "source_rewrite_instruction" not in kwargs
        return real_call(**kwargs)

    monkeypatch.setattr(MS, "structured_call", strict_call)
    source = "  Ada and Tom answer the bell.\nThe house announcer frames their story.  "
    bundle = SI.build_bundle(SI.capture_raw(idea=source), SI.StoryRequest())
    journal = []
    caller_kwargs = {"source_rewrite_receipts": journal, "source_rewrite_instruction": "CALLER SENTINEL"}
    slots = Slots()
    pack = RT.resolve_story_pack("my_story")
    interpretation = MS._pass_interpret(slots.technical, pack, bundle, requested=2,
                                       act_count=1, include_act_breaks=False, **caller_kwargs)
    MS._pass_treatment(slots.creative, pack, bundle, interpretation, act_count=1,
                       requested_characters=2, include_act_breaks=False, **caller_kwargs)
    assert caller_kwargs["source_rewrite_instruction"] == "CALLER SENTINEL"
    assert len(slots.calls) == 4 and len(journal) == 2
    for author, correction in ((slots.prompts[0], slots.prompts[1]), (slots.prompts[2], slots.prompts[3])):
        payload = json.loads(correction[1]["content"])
        assert payload["source"]["idea"] == source
        assert source in author[1]["content"]
        assert "separate frame" in author[0]["content"]
        assert "separate frame" in correction[0]["content"]
        assert "CALLER SENTINEL" not in correction[0]["content"]
        assert "This is the final act." not in correction[0]["content"]
    assert "complete named_cast and cast_plan" in slots.prompts[1][0]["content"]
    assert "cast, acts and ending" in slots.prompts[3][0]["content"]
    assert "complete named_cast and cast_plan" not in slots.prompts[3][0]["content"]


# ---------------------------------------------------------------------------
# native authoring: the listener types in any language, the episode is
# authored in the selected one
# ---------------------------------------------------------------------------

def _spanish_rule():
    from nodes import _otr_episode_languages as EL
    rule = EL.native_authoring_instruction({"episode_language": "es"})
    assert rule.strip()
    return rule.strip()


def test_a_native_episode_leads_every_authoring_prompt_with_the_row_rule():
    rule = _spanish_rule()
    slots = Slots(acts=2, inter=1)
    _run(slots, act_count=2, episode_language="es")
    authoring = [m for m in slots.prompts
                 if "Check and rewrite the supplied draft" not in m[0]["content"]]
    interpret = [m for m in authoring
                 if "work out what they actually want" in m[0]["content"]]
    spoken = [m for m in authoring if m not in interpret]
    # treatment + two acts + frame
    assert len(spoken) == 4, [m[0]["content"][:40] for m in spoken]
    for messages in spoken:
        assert messages[0]["content"].startswith(rule + "\n\n")
        assert messages[-1]["content"].endswith(rule)
    # Interpretation is an internal receipt and stays as it was.
    assert len(interpret) == 1
    assert not interpret[0][0]["content"].startswith(rule)


def test_a_native_episode_carries_the_rule_into_every_spoken_source_rewrite():
    rule = _spanish_rule()
    slots = Slots()
    _run(slots, episode_language="es")
    rewrites = [m for m in slots.prompts
                if "Check and rewrite the supplied draft" in m[0]["content"]]
    # interpretation + treatment + act + frame each get one correction
    assert len(rewrites) == 4
    spoken = [m for m in rewrites
              if "authoring_context" in m[1]["content"]
              and "work out what they actually want" not in m[1]["content"]]
    assert len(spoken) == 3
    for messages in spoken:
        # The slot appends its schema contract after the instruction, so the
        # rule sits inside the system text rather than at its very end.
        assert (" " + rule) in messages[0]["content"]
    interpret = [m for m in rewrites if m not in spoken]
    assert len(interpret) == 1
    assert rule not in interpret[0][0]["content"]


def test_an_english_episode_never_sees_a_native_rule():
    rule = _spanish_rule()
    slots = Slots()
    _run(slots, episode_language="en")
    for messages in slots.prompts:
        for message in messages:
            assert rule not in message["content"]


def test_an_unstamped_ledger_authors_exactly_as_before():
    stamped = Slots()
    _run(stamped, episode_language="en")
    legacy = Slots()
    _run(legacy)
    assert legacy.prompts == stamped.prompts


def test_the_runner_hands_the_rule_to_the_spoken_passes_only():
    import inspect
    src = inspect.getsource(MS.run_my_story_episode)
    assert "language_instruction = _EPLANG.native_authoring_instruction(meta)" in src
    assert src.count("language_instruction=language_instruction") == 3
    assert "language_instruction" not in inspect.getsource(MS._pass_interpret)


def test_a_native_episode_speaks_its_attribution_in_the_episode_language():
    """The Python-owned credit is row data: the frame fallback appends the
    Spanish sentence, never the English one, on a Spanish episode."""
    slots = Slots(author="Ada Byron")
    led, _ = _run(slots, author="Ada Byron", episode_language="es")
    spanish = "La historia de esta noche es de Ada Byron."
    story = led.data["meta"]["my_story"]
    # The canned frame carries the English sentence as MODEL text, so the
    # Python fallback fires and appends the row's own sentence to the outro.
    assert story["frame"]["announcer_outro"][-1] == spanish
    assert story["attribution"]["sentence"] == spanish
    spoken = [row["text"] for row in led.data["lines"]]
    assert spanish in spoken
    assert spoken.count(spanish) == 1


# ---------------------------------------------------------------------------
# MS-03 (story-path, 2026-10-14): a defaulted cast plan is not the model's plan
# ---------------------------------------------------------------------------
def _interpretation_without(*keys, plan_keys=()):
    data = _interpretation()
    for key in keys:
        data.pop(key)
    for key in plan_keys:
        data["cast_plan"].pop(key)
    return data


@pytest.mark.parametrize("house_source", [True, False], ids=["house_story", "typed_story"])
def test_an_omitted_cast_plan_is_recorded_as_default_not_as_planned(house_source):
    """CastPlan defaults planned to 2. When the interpretation omits cast_plan,
    that 2 is a schema default, not a decision -- and the source rewrite
    re-fills omitted fields from model_dump(), which would launder it into an
    explicit-looking value. Provenance is read from the author pass."""
    slots = Slots(interpretation=_interpretation_without("cast_plan"))
    kwargs = ({"idea": "", "characters": "", "author": "", "house_source": True}
              if house_source else {})
    led, _ = _run(slots, **kwargs)
    story = led.data["meta"]["my_story"]
    assert story["cast_plan_source"] == "default"
    assert story["counts"]["planned_characters"] is None


def test_a_cast_plan_without_planned_is_default_too():
    slots = Slots(interpretation=_interpretation_without(plan_keys=("planned",)))
    led, _ = _run(slots)
    story = led.data["meta"]["my_story"]
    assert story["cast_plan_source"] == "default"
    assert story["counts"]["planned_characters"] is None


def test_an_explicit_cast_plan_is_recorded_as_the_models():
    slots = Slots(interpretation=_interpretation(planned=2))
    led, _ = _run(slots)
    story = led.data["meta"]["my_story"]
    assert story["cast_plan_source"] == "model"
    assert story["counts"]["planned_characters"] == 2
